"""Comparator policies isolated from the EUM; the formal engine is a shadow auditor."""
from __future__ import annotations
from collections import Counter
from fractions import Fraction

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.engine import Criterion
from adaptive_explanations.scenarios.factory import chat_remedies

CONTROLS=("static","fixed_no_eum","reactive","numeric")
PRIOR=Fraction(13,25)  # 0.52 = initial U under default EUM.
ALPHA=Fraction(3,5)    # prespecified EWMA, not fitted on held-out outcomes.


def observed(spec,D):
    bank={(t.id,a.question):(a.positive,a.negative) for t in spec.topics for a in t.assessments}
    for q,a in zip(D,D[1:]):
        if q.agent==Agent.XA and q.kind==Kind.CHECK and a.agent==Agent.UA and a.kind==Kind.ANSWER:
            yes,no=bank[q.topic,q.utterance]
            if a.utterance in (yes,no):yield q.topic,q.utterance,int(a.utterance==yes)


def estimate(spec,D,policy):
    if policy not in ("numeric","reactive"):return None
    scores=dict.fromkeys(spec.topic_ids,PRIOR)
    for c,_,y in observed(spec,D):
        scores[c]=ALPHA*y+(1-ALPHA)*scores[c] if policy=="numeric" else Fraction(y)
    return scores


class ControlPolicy:
    """Same public bank, request schedule, evidence and attempt cap.

    No rule reads M, Q, strengths, external tasks, learner state or gold
    answers. The engine's QBAF is updated in the background solely to retain
    the existing transition/audit mechanism; it is not used by a comparator.
    The closure goal is a coverage condition, not the EUM's threshold.
    Static only delivers each ordinary presentation once; fixed executes one
    pass of confirmations; reactive repairs the latest negative then retries;
    numeric uses the same repair/retry tactic and EWMA threshold scheduling.
    """
    def __init__(self,engine,spec,name):
        if name not in CONTROLS:raise ValueError("Unknown control")
        self.engine,self.spec,self.name=engine,spec,name
        self.regular={t.id:next(u for u,cl in spec.claims.items() if cl==t.target_claims) for t in spec.topics}
        self.repairs=chat_remedies(spec)
        self.cached={}
        # Coverage only, common for non-EUM controls. No EUM-based close gate
        # that could artificially block otherwise complete static dialogues.
        engine.criterion=engine.strategy.criterion=Criterion(
            "external_control_coverage",lambda s:self.covered(s.D)==set(spec.topic_ids),
            lambda s,a,b:False,
            (("all_declared_topics_presented",lambda g:self.covered(g.D)==set(spec.topic_ids)),))
        engine.strategy.select=self.select

    def covered(self,D):
        return {m.topic for m in D if m.kind==Kind.PRESENT and m.utterance==self.regular[m.topic]}

    def select(self,s):
        D=s.D
        if D in self.cached:return self.cached[D]
        p=self.engine.protocol
        valid,opened,K=p.inspect(D)
        if not valid or K!=s.K:raise ValueError("Invalid control prefix")
        pending=p.pending_request(D)
        asked=Counter((q.topic,q.utterance) for q in D if q.kind==Kind.CHECK)
        obs=list(observed(self.spec,D))
        covered=self.covered(D)
        scores=estimate(self.spec,D,self.name)
        def present(c,text):
            # Controls receive the exact same evidence from the registry.
            # Only the required supporting facts are included in this move.
            return Move(Agent.XA,Kind.PRESENT,c,text,self.spec.topic(c).target_claims)
        def check(c,u):return Move(Agent.XA,Kind.CHECK,c,u)
        def close(c):return Move(Agent.XA,Kind.CLOSE,c)
        def first(c,passes=1):
            return next((a.question for j in range(passes) for a in self.spec.topic(c).assessments
                         if asked[c,a.question]<=j),None)
        if pending is not None:
            op=next((x for x in self.spec.topic(pending).operations if not self.spec.results[x]<=K),None)
            result=Move(Agent.XA,Kind.COMPUTE,operation=op) if op is not None else present(pending,self.regular[pending])
        else:
            result=None
            # All policies share front-loaded topic scheduling. At this point
            # only opened/covered topics are eligible for checks or closure.
            if self.name in ("reactive","numeric") and len(D)>=2:
                q,a=D[-2:]
                if q.kind==Kind.CHECK and a.kind==Kind.ANSWER and obs and obs[-1]==(q.topic,q.utterance,0) and asked[q.topic,q.utterance]<self.spec.max_attempts:
                    result=present(q.topic,self.repairs[q.topic,q.utterance])
            if result is None and self.name in ("reactive","numeric") and D[-1].kind==Kind.PRESENT and obs:
                c,u,y=obs[-1]
                if not y and D[-1].topic==c and D[-1].utterance==self.repairs.get((c,u)) and asked[c,u]<self.spec.max_attempts:
                    result=check(c,u)
            ordered=[c for c in self.spec.topic_ids if c in opened]
            if self.name=="numeric":ordered.sort(key=lambda c:(scores[c],self.spec.topic_ids.index(c)))
            if result is None:
                for c in ordered:
                    if c not in covered:raise ValueError("Opened topic not presented")
                    u=first(c,2 if self.name=="numeric" else 1)
                    if self.name=="static" or (self.name=="numeric" and scores[c]>=self.spec.threshold) or u is None:
                        # Numeric control's threshold is a stopping rule; cap
                        # exhaustion also closes, without a claim of mastery.
                        result=close(c)
                    else:result=check(c,u)
                    break
        if result is None or not self.engine.strategy.eligible(s,result):
            raise ValueError(f"{self.name} proposed illegal move {result}")
        self.cached[D]=result
        return result
