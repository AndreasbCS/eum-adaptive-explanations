"""Finite move universe and exact dialogue protocol from def:explanation-dialogue."""
from dataclasses import dataclass
from enum import Enum
from itertools import combinations
from types import MappingProxyType
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.core.eum import Observation, ObservationType

class Agent(str, Enum):
    XA = "xa"
    UA = "ua"

class Kind(str, Enum):
    COMPUTE="compute"; PRESENT="present"; CLARIFY="clarify"; CHECK="check"
    CLOSE="close"; OPEN="open"; ASK="ask"; ASSERT="assert"; ANSWER="answer"

XA_KINDS = {Kind.COMPUTE,Kind.PRESENT,Kind.CLARIFY,Kind.CHECK,Kind.CLOSE}
UA_KINDS = {Kind.OPEN,Kind.ASK,Kind.ASSERT,Kind.ANSWER,Kind.CLOSE}
QUESTION_KINDS = {Kind.CLARIFY,Kind.CHECK}
REQUEST_KINDS = {Kind.OPEN,Kind.ASK}
PROTOCOL_VERSION = "request_responsiveness_v1"

@dataclass(frozen=True)
class Move:
    agent: Agent
    kind: Kind
    topic: str | None = None
    utterance: str | None = None
    evidence: frozenset[Literal] = frozenset()
    operation: str | None = None
    def __post_init__(self):
        object.__setattr__(self,"evidence",frozenset(self.evidence))
        if not isinstance(self.agent,Agent) or not isinstance(self.kind,Kind):
            raise ValueError("Invalid move agent/kind")
        if self.kind not in (XA_KINDS if self.agent == Agent.XA else UA_KINDS):
            raise ValueError("Move kind not available to agent")
        if self.kind == Kind.COMPUTE:
            valid = self.operation is not None and self.topic is None and self.utterance is None and not self.evidence
        elif self.kind in {Kind.OPEN,Kind.CLOSE}:
            valid = self.topic is not None and self.utterance is None and self.operation is None and not self.evidence
        else:
            valid = self.topic is not None and self.utterance is not None and self.operation is None and (self.kind == Kind.PRESENT or not self.evidence)
        if not valid:
            raise ValueError("Invalid move payload")

    def key(self):
        return (self.kind.value, self.topic or "", self.utterance or "", self.operation or "", tuple(sorted(map(str,self.evidence))))

@dataclass(frozen=True)
class Vocabulary:
    topics: frozenset[str]
    utterances: frozenset[str]
    results: dict[str, frozenset[Literal]]
    evidence: frozenset[Literal]
    ops: dict[str, frozenset[str]]
    def __post_init__(self):
        for field in ("topics","utterances","evidence"):
            object.__setattr__(self,field,frozenset(getattr(self,field)))
        res = {op:frozenset(s) for op,s in self.results.items()}
        if any(not s <= self.evidence for s in res.values()):
            raise ValueError("res(op) must be a subset of E")
        if any(not isinstance(p,Literal) for p in self.evidence):
            raise ValueError("Evidence must be logical literals")
        object.__setattr__(self,"results",MappingProxyType(res))
        ops = {c:frozenset(operations) for c,operations in self.ops.items()}
        if set(ops) != self.topics or any(not v <= res.keys() for v in ops.values()):
            raise ValueError("ops must map every topic to declared explanation operations")
        object.__setattr__(self,"ops",MappingProxyType(ops))
    def contains(self, m):
        return (m.topic is None or m.topic in self.topics) and (m.utterance is None or m.utterance in self.utterances) and (m.operation is None or m.operation in self.results) and m.evidence <= self.evidence
    def moves(self, agent, obtained=None):
        """All formal moves, or safe restriction of present evidence to K.
        An empty S is formally a move but cannot be admissible.
        """
        kinds = XA_KINDS if agent == Agent.XA else UA_KINDS
        if agent == Agent.XA:
            for op in sorted(self.results):
                yield Move(agent,Kind.COMPUTE,operation=op)
        for c in sorted(self.topics):
            for k in sorted(kinds-{Kind.COMPUTE},key=lambda k:k.value):
                if k in {Kind.OPEN,Kind.CLOSE}:
                    yield Move(agent,k,topic=c)
                    continue
                if k == Kind.PRESENT:
                    values = sorted(self.evidence if obtained is None else frozenset(obtained))
                    subsets = tuple(frozenset(s) for n in range(0 if obtained is None else 1,len(values)+1) for s in combinations(values,n))
                else:
                    subsets = (frozenset(),)
                for v in sorted(self.utterances):
                    for s in subsets:
                        yield Move(agent,k,c,v,s)

class DialogueProtocol:
    def __init__(self,vocabulary):
        self.vocab = vocabulary
    @staticmethod
    def pending_request(moves):
        """The last non-compute move determines an outstanding response obligation."""
        for move in reversed(moves):
            if move.kind != Kind.COMPUTE:
                return move.topic if move.kind in REQUEST_KINDS else None
        return None
    def inspect(self, moves):
        """Exact extendible-prefix check (unbounded completion, not budget-limited).
        An outstanding request can always be completed by CLARIFY and a UA close
        when the vocabulary contains an utterance. Other original rules are unchanged.
        """
        D = tuple(moves)
        opened, evidence = set(), set()
        # Without an utterance, no required PRESENT or CLARIFY is possible.
        if not self.vocab.utterances:
            return False,frozenset(),frozenset()
        if not D:
            return bool(self.vocab.topics),frozenset(),frozenset()
        if D and not (D[0].agent == Agent.UA and D[0].kind == Kind.OPEN):
            return False,frozenset(),frozenset()
        pending = None
        for i,m in enumerate(D):
            if not self.vocab.contains(m):
                return False,frozenset(),frozenset()
            if pending is not None:
                if m.kind == Kind.COMPUTE:
                    if m.operation not in self.vocab.ops[pending]:
                        return False,frozenset(),frozenset()
                elif m.agent == Agent.XA and m.kind in {Kind.PRESENT,Kind.CLARIFY} and m.topic == pending:
                    pending = None
                else:
                    return False,frozenset(),frozenset()
            if m.kind in REQUEST_KINDS:
                pending = m.topic
            prior = D[i-1] if i else None
            if prior and prior.kind in QUESTION_KINDS and m.agent != Agent.UA:
                return False,frozenset(),frozenset()
            if m.kind not in {Kind.COMPUTE,Kind.OPEN,Kind.CLOSE} and m.topic not in opened:
                return False,frozenset(),frozenset()
            if m.kind == Kind.PRESENT and (not m.evidence or not m.evidence <= evidence):
                return False,frozenset(),frozenset()
            if m.kind == Kind.ANSWER and not (prior and prior.agent == Agent.XA and prior.kind in QUESTION_KINDS and prior.topic == m.topic):
                return False,frozenset(),frozenset()
            if m.kind == Kind.OPEN: opened.add(m.topic)
            if m.kind == Kind.CLOSE: opened.discard(m.topic)
            if m.kind == Kind.COMPUTE: evidence.update(self.vocab.results[m.operation])
        return True,frozenset(opened),frozenset(evidence)
    def is_valid_prefix(self, D):
        return self.inspect(D)[0]
    def is_well_formed(self, D):
        D=tuple(D)
        ok, opened, _ = self.inspect(D)
        return bool(ok and D and not opened and D[-1].kind == Kind.CLOSE)


def validate_extraction(D, observations, global_eum, start=1):
    obs = frozenset(observations)
    if not D:
        if obs: raise ValueError("No observations without a move")
        return obs
    t = start+len(D)-1
    last = D[-1]
    if last.agent == Agent.XA and obs:
        raise ValueError("Observations cannot arise from XA moves")
    for o in obs:
        if not isinstance(o,Observation) or o.time != t or o not in global_eum.observations or o not in global_eum.obs:
            raise ValueError("Observation invalid, mapping undefined or time incorrect")
        if o.kind in {ObservationType.POSITIVE,ObservationType.NEGATIVE}:
            if not (len(D)>=2 and D[-2].agent == Agent.XA and D[-2].kind == Kind.CHECK and D[-2].topic == o.topic and last.agent == Agent.UA and last.kind == Kind.ANSWER and last.topic == o.topic):
                raise ValueError("Positive/negative requires immediately preceding same-topic check")
    return obs
