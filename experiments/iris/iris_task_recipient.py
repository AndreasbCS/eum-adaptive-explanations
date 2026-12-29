"""Public-information-only knowledge recipient and independent feedback."""
from dataclasses import dataclass
from fractions import Fraction

from experiments.iris.iris_benchmark_user import success_draw
from experiments.iris.iris_task_bank import FEATURES, decode_presentation, public_knowledge, solve
from adaptive_explanations.core.dialogue import Agent, Kind, Move


@dataclass(frozen=True)
class RecipientParameters:
    acquisition: str
    noise: str

    def __post_init__(self):
        if not all(0<=Fraction(v)<=1 for v in (self.acquisition,self.noise)):
            raise ValueError("Invalid acquisition/response noise")

    @property
    def level(self):return f"acq={self.acquisition},noise={self.noise}"


def parameters(stream):
    return (RecipientParameters("7/20","0"),RecipientParameters("7/20","1/10"),
            RecipientParameters("13/20","0"),RecipientParameters("13/20","1/10"))[stream%4]


def public_checks(spec):
    """Public bank and declarative readiness requirements, not task answers.

    Requirements reflect meanings of the existing confirmation prompts. This
    is a specified model of feedback; never use external evaluation marks.
    """
    checks={}
    for t in spec.topics:
        if t.id=="reference":
            requirements=(("target","prediction"),("baseline","reference_training"),
                          ("baseline","additive_rule",*("phi:"+n for n in FEATURES)))
        elif t.id=="counterfactual":
            requirements=(("cf_edits",),("prediction","cf_probability"),("cf_noncausal",))
        elif t.id.startswith("feature_"):
            feature=FEATURES[int(t.id.split("_")[-1])]
            requirements=(("phi:"+feature,),("phi:"+feature,),("attribution_noncausal",))
        else:raise ValueError("Unrecognized confirmation topic")
        if len(t.assessments)!=len(requirements):raise ValueError("Changed check bank")
        for a,req in zip(t.assessments,requirements):checks[t.id,a.question]=(a.positive,a.negative,req)
    return checks


class KnowledgeRecipient:
    """No spec, model, answer bank, claims mapping, EUM or strategy access.

    Only delivered utterances and their public confirmation prompts enter.
    Learns facts rather than topic-specific Bernoulli mastery flags. Shared
    facts learned once are reusable across topics. Acquisition opportunities
    are keyed by fact and ordinal exposure, matched across treatments.
    A noisy confirmation is distinct from knowledge acquisition; it cannot
    change the retained facts. Evaluator questions never change recipient.
    """
    def __init__(self, checks, key, params):
        self.checks=dict(checks)
        self.key=tuple(key)
        self.params=params
        self.facts={}
        self.exposures={}
        self.confirmations={}

    def present(self, text):
        for name,value in decode_presentation(text).items():
            ordinal=self.exposures.get(name,0)
            self.exposures[name]=ordinal+1
            if name in self.facts:
                if self.facts[name]!=value:raise ValueError("Contradictory disclosed fact")
                continue
            if success_draw(self.params.acquisition,self.key,"fact",name,ordinal):
                self.facts[name]=value

    def answer(self, check):
        if check.agent!=Agent.XA or check.kind!=Kind.CHECK:raise ValueError("Expected CHECK")
        key=(check.topic,check.utterance)
        yes,no,required=self.checks[key]
        ready=all(x in self.facts for x in required)
        i=self.confirmations.get(key,0);self.confirmations[key]=i+1
        flipped=success_draw(self.params.noise,self.key,"confirmation",*key,i)
        positive=ready!=flipped
        return Move(Agent.UA,Kind.ANSWER,check.topic,yes if positive else no),positive

    def external_answers(self, queries):
        knowledge=public_knowledge(self.facts)
        return {q.id:solve(q,knowledge) for q in queries}

    def fingerprint(self):
        return frozenset(self.facts.items())
