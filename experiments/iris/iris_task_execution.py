"""Actual dialogue executions with independently graded public-information tasks."""
from __future__ import annotations
from collections import Counter, OrderedDict
from time import perf_counter

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.engine import Status
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.xai.evidence import digest
from experiments.diagnostics.dialogue_evaluation import wants_user
from experiments.iris.iris_benchmark_engine import CaseEngineFactory, TREATMENTS
from experiments.iris.iris_task_bank import score
from experiments.iris.iris_task_policies import CONTROLS, ControlPolicy, estimate
from experiments.iris.iris_task_recipient import KnowledgeRecipient, public_checks

TREATMENT_NAMES=tuple(TREATMENTS)+CONTROLS
# Fixed prefixes, not reruns with smaller horizons. Terminal outcomes are
# carried forward; word and PRESENT budgets give sensitivity to bookkeeping.
MOVE_BUDGETS=tuple(range(0,81))
WORD_BUDGETS=tuple(range(0,1201,20))
PRESENT_BUDGETS=tuple(range(0,25))


class Evaluator:
    """The grader holds the private bank; the recipient sees only queries."""
    def __init__(self,tasks,topics):
        self.tasks=tuple(tasks);self.queries=tuple(t.query for t in tasks)
        self.topics=tuple(topics)
        self.cache=OrderedDict()

    def evaluate(self,user):
        fingerprint=user.fingerprint()
        if fingerprint not in self.cache:
            answers=user.external_answers(self.queries)
            if set(answers)!={q.id for q in self.queries}:raise ValueError("Incomplete external task responses")
            result=score(self.tasks,answers,self.topics)
            self.cache[fingerprint]=result
            if len(self.cache)>4096:self.cache.popitem(last=False)
        else:self.cache.move_to_end(fingerprint)
        return self.cache[fingerprint]


class TaskFactory:
    def __init__(self,spec,tasks):
        self.spec=spec
        self.factory=CaseEngineFactory(spec)
        self.checks=public_checks(spec)
        self.evaluator=Evaluator(tasks,spec.topic_ids)
        self.control_cache={c:{} for c in CONTROLS}

    def create(self,treatment):
        if treatment in TREATMENTS:return self.factory.create(treatment)
        if treatment in CONTROLS:
            e,_=self.factory.create("full")
            control=ControlPolicy(e,self.spec,treatment)
            control.cached=self.control_cache[treatment]
            return e,None
        raise ValueError(f"Unknown treatment {treatment}")

    def scores(self,e,treatment):
        if treatment in CONTROLS:return estimate(self.spec,e.state.D,treatment)
        strengths=e.semantics(e.state.M.q)
        return {c:strengths[e.state.M.und[c]] for c in self.spec.topic_ids}


def execute(factory,treatment,key,params,*,audit=False,capture=False,recipient=None,measure_at=None):
    """External evaluation is observational and never participates in selection.

    For the deterministic knowledge recipient, evaluation is cached by the
    retained public facts. An external recipient may implement the same
    interface, with explicit separate stateless test calls.
    """
    t0=perf_counter();e,selector=factory.create(treatment)
    user=recipient if recipient is not None else KnowledgeRecipient(factory.checks,key,params)
    counts=Counter();attempts=Counter();events=[]
    xa_words=0;ua_words=0;sample=None
    evaluator=factory.evaluator
    setup=perf_counter()-t0;t0=perf_counter()

    def snapshot():
        external=evaluator.evaluate(user)
        scores=factory.scores(e,treatment)
        mae=(sum(abs(float(scores[c])-external["topic_scores"][c]) for c in factory.spec.topic_ids)/len(factory.spec.topic_ids)
             if scores is not None else None)
        # [formal moves, XA spoken words, PRESENTs, accuracy, transfer, MAE, answered]
        v=[len(e.state.D),xa_words,counts["present"],external["accuracy"],external["transfer"],mae,external["answered"]]
        # Retain exact changes and cost-final observation; all non-changing
        # prefixes are equivalent for these outcome metrics.
        if not events or v[3:]!=events[-1][3:]:events.append(v)
        return v,external

    v,ext=snapshot();initial=ext["accuracy"]
    while e.outcome.status==Status.RUNNING:
        D=e.state.D
        if wants_user(e,factory.spec):
            if D and D[-1].kind==Kind.CHECK:
                move,positive=user.answer(D[-1])
                e.advance_user(move)
                expected=ObservationType.POSITIVE if positive else ObservationType.NEGATIVE
                if {o.kind for o in e.gamma.observations[-1]}!={expected}:raise ValueError("Confirmation extraction mismatch")
                counts[expected.value]+=1
            else:
                visited={m.topic for m in D if m.kind==Kind.OPEN}
                c=next((x for x in factory.spec.topic_ids if x not in visited),None)
                if c is None:e.abort();break
                move=Move(Agent.UA,Kind.OPEN,c)
                e.advance_user(move)
        else:
            if audit and selector is not None and sample is None and len(e.state.K)==len(e.vocab.evidence) and not e.protocol.pending_request(D):
                sample=e.state
            move=e.advance_explainer()
            if move is None:break
            if move.kind==Kind.PRESENT:
                # Evidence sets may contain other acquired facts. Only the
                # natural-language utterance is visible to the recipient.
                user.present(move.utterance)
            elif move.kind==Kind.CHECK:
                attempts[move.topic,move.utterance]+=1
                if attempts[move.topic,move.utterance]>factory.spec.max_attempts:raise ValueError("Check cap exceeded")
        counts[move.kind.value]+=1
        if move.utterance:
            if move.agent==Agent.XA:xa_words+=len(move.utterance.split())
            else:ua_words+=len(move.utterance.split())
        if hasattr(user,"observe"):user.observe(move)
        if measure_at is None or len(e.state.D) in measure_at:
            v,ext=snapshot()
    if v[0]!=len(e.state.D):v,ext=snapshot()
    # Do not lose final costs when no external metric changed.
    if events[-1][0]!=v[0]:events.append(v)
    gamma=e.gamma
    if not e.protocol.is_valid_prefix(gamma.D) or not e.strategy.faithfulness(gamma):
        raise ValueError("Formal prefix/faithfulness failed")
    success=e.outcome.status==Status.SUCCESS
    if success!=(e.protocol.is_well_formed(gamma.D) and e.criterion.goal(e.state)
                 and all(f(gamma) for _,f in e.core_properties+e.criterion.properties)):
        raise ValueError("Terminal criterion mismatch")
    if counts["answer"]!=counts["positive"]+counts["negative"]:raise ValueError("Feedback accounting mismatch")
    runtime=perf_counter()-t0
    if audit:
        if any(s.M!=e.global_eum.model.induce(s.M.q.arguments) for s in gamma.states):
            raise ValueError("Induced graph disagreement")
        if selector is not None:
            if sample is None:sample=next((gamma.states[i] for i,m in enumerate(gamma.D) if m.agent==Agent.XA),None)
            if sample is not None:selector.compare_exhaustive(e.strategy,sample)
        # Each actual explainer move is checked against the declared policy
        # and the original admissibility test, including non-EUM controls.
        for i,m in enumerate(gamma.D):
            if m.agent==Agent.XA and (not e.strategy.eligible(gamma.states[i],m) or e.strategy.select(gamma.states[i])!=m):
                raise ValueError("Sampled strategy trace mismatch")
    formal={"moves":[move_json(m) for m in gamma.D],"status":e.outcome.status.value,
            "external_events":events,"terminal_marks":ext["marks"]}
    if treatment in TREATMENTS:formal["final_strengths"]={k:str(v) for k,v in sorted(e.semantics(e.state.M.q).items())}
    result={"treatment":treatment,"status":e.outcome.status.value,
            # Control success is coverage only; NEVER compare it as formal
            # EUM goal attainment with the original treatments.
            "eum_goal_success":int(success) if treatment in TREATMENTS else None,
            "coverage_success":int(set(factory.spec.topic_ids)<={m.topic for m in gamma.D if m.kind==Kind.PRESENT}),
            "moves":len(gamma.D),"xa_words":xa_words,"ua_words":ua_words,"presentations":counts["present"],
            "checks":counts["check"],"positive":counts["positive"],"negative":counts["negative"],
            "operations":counts["compute"],"initial_accuracy":initial,"accuracy":ext["accuracy"],
            "transfer_accuracy":ext["transfer"],"answered":ext["answered"],"mae":v[5],
            "faithful":1,"sampled_audit":int(audit),"trace_sha256":digest(formal),"setup_seconds":setup,"execution_seconds":runtime,
            "events":events,"topic_scores":ext["topic_scores"],
            "task_marks":"b"+"".join(str(ext["marks"][q.id]) for q in evaluator.queries)}
    return (result,formal) if capture else result
