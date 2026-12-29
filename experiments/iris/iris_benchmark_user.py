"""Deterministic paired synthetic feedback. No access to EUM strengths/policy."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from fractions import Fraction

from adaptive_explanations.core.dialogue import Kind, Agent, Move

REGIMES = ("exogenous", "evidence_conditioned")


def draw(key, *parts):
    """Counter-keyed uniform in [0,1), treatment independent, platform stable."""
    return int.from_bytes(sha256(("iris_cv_user_v1:" + ":".join(map(str, (*key,*parts)))).encode()).digest()[:8], "big")


def success_draw(probability, key, *parts):
    p = Fraction(str(probability))
    if not 0 <= p <= 1:
        raise ValueError("probability outside [0,1]")
    return draw(key,*parts)*p.denominator < p.numerator*2**64


@dataclass(frozen=True)
class UserParameters:
    regime: str
    positive_probability: str | None = None
    prior: str | None = None
    acquisition: str | None = None

    def __post_init__(self):
        if self.regime not in REGIMES:
            raise ValueError("Unknown feedback regime")
        values = (self.positive_probability,) if self.regime=="exogenous" else (self.prior,self.acquisition)
        if any(v is None or not 0<=Fraction(v)<=1 for v in values):
            raise ValueError("Invalid simulator probabilities")

    @property
    def level(self):
        return ("p="+self.positive_probability if self.regime=="exogenous"
                else "prior="+self.prior+",acq="+self.acquisition)


# Equal counts in each family: 25 streams per setting under default 100.
def parameters(stream_id):
    return (
        UserParameters("exogenous", positive_probability="4/5"),
        UserParameters("exogenous", positive_probability="9/10"),
        UserParameters("evidence_conditioned", prior="1/4", acquisition="7/20"),
        UserParameters("evidence_conditioned", prior="1/4", acquisition="13/20"),
    )[stream_id % 4]


class SimulatedUser:
    """Item-level binary mastery, independent of EUM and treatment identifiers.

    A complete same-topic presentation gives each not-yet-mastered item one
    acquisition opportunity. Ordinary and remedial presentations have the
    SAME per-exposure probability. No forgetting, cross-topic transfer, answer
    noise or learning from a CHECK or its own ANSWER. Deliberate controlled
    sensitivity regimes, not a fitted human-learning model.
    """

    def __init__(self, spec, key, params):
        self.spec, self.key, self.params = spec, tuple(key), params
        self.mastery = ({c: [success_draw(params.prior,self.key,"prior",c,j)
                              for j in range(len(spec.topic(c).assessments))]
                         for c in spec.topic_ids} if params.regime=="evidence_conditioned" else None)
        self.counts = dict.fromkeys(spec.topic_ids, 0)
        self.exposures = dict.fromkeys(spec.topic_ids, 0)

    def present(self, move, conveyed_claims):
        if move.agent != Agent.XA or move.kind != Kind.PRESENT:
            raise ValueError("Exposure must be an actual explainer PRESENT")
        if frozenset(conveyed_claims) != self.spec.topic(move.topic).target_claims:
            raise ValueError("Presentation does not convey declared complete topic claims")
        c = move.topic
        k = self.exposures[c]
        self.exposures[c] += 1
        if self.mastery is not None:
            for j,known in enumerate(self.mastery[c]):
                if not known and success_draw(self.params.acquisition,self.key,"acquire",c,j,k):
                    self.mastery[c][j] = True

    def answer(self, check):
        if check.agent != Agent.XA or check.kind != Kind.CHECK:
            raise ValueError("Expected CHECK")
        c=check.topic
        items=self.spec.topic(c).assessments
        j=next((i for i,a in enumerate(items) if a.question==check.utterance),None)
        if j is None:
            raise ValueError("Selected check outside declared assessment bank")
        k=self.counts[c]
        self.counts[c]+=1
        positive = (success_draw(self.params.positive_probability,self.key,"answer",c,k)
                    if self.mastery is None else self.mastery[c][j])
        return Move(Agent.UA,Kind.ANSWER,c,items[j].positive if positive else items[j].negative), positive

    def latent_scores(self):
        if self.mastery is None:
            return None
        return {c: sum(v)/len(v) for c,v in self.mastery.items()}
