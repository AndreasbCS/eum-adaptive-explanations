"""Definitions: explanation criterion, admissible move, explanation strategy,
    successful dialogue, strategy-induced dialogue; Algorithm Adaptive Explanation Dialogue.
"""
from dataclasses import dataclass
from enum import Enum
from typing import Callable
from adaptive_explanations.core.dialogue import Agent, Kind, Move, Vocabulary, DialogueProtocol, validate_extraction, QUESTION_KINDS
from adaptive_explanations.core.eum import UserModel, dfquad
from adaptive_explanations.core.logic import Literal, satisfiable, entails

@dataclass(frozen=True)
class State:
    D: tuple[Move,...]
    M: UserModel
    K: frozenset[Literal]

@dataclass(frozen=True)
class DialogueSystem:
    states: tuple[State,...]
    observations: tuple[frozenset,...]
    start: int=1
    @property
    def D(self): return self.states[-1].D
    @property
    def final(self): return self.states[-1]
    @property
    def M_sequence(self): return tuple(s.M for s in self.states)
    @property
    def K_sequence(self): return tuple(s.K for s in self.states)

@dataclass(frozen=True)
class Criterion:
    name: str
    goal: Callable[[State],bool]
    prefers: Callable[[State,Move,Move],bool]
    properties: tuple[tuple[str,Callable[[DialogueSystem],bool]],...]=()

class Status(str,Enum):
    RUNNING='running'; SUCCESS='success'; GOAL_OR_PROPERTY_FAILURE='goal_or_property_failure'
    UNDEFINED_STRATEGY='undefined_strategy'; BUDGET_EXHAUSTED='budget_exhausted'; ABORTED='aborted'

@dataclass(frozen=True)
class Outcome:
    status: Status
    goal: bool | None=None
    verification: tuple[tuple[str,bool],...]=()

class FrozenTransformation:
    """Memoization within one instantiation, keyed on the complete immutable prefix.
    For online stochastic providers this enforces repeatability within the run only;
    export the table for exact replay. Errors propagate rather than invent results.
    """
    def __init__(self, transform):
        self.transform=transform
        self._table={}
    def __call__(self,D):
        D=tuple(D)
        if D not in self._table:
            self._table[D]=frozenset(self.transform(D))
        return self._table[D]
    @property
    def recorded(self): return dict(self._table)

class Strategy:
    def __init__(self, vocabulary: Vocabulary, protocol: DialogueProtocol, criterion: Criterion,
                 claims, tie_break=None):
        self.vocab=vocabulary; self.protocol=protocol; self.criterion=criterion; self.claims=claims
        self.tie_break=tie_break or (lambda state,m: m.key())
    def faithful_present(self,D):
        if not D or D[-1].kind!=Kind.PRESENT: return True
        s=D[-1].evidence
        claims=frozenset(self.claims(D))
        if any(not isinstance(p,Literal) for p in claims):
            raise ValueError("claims(D) must return logical literals")
        return satisfiable(s) and bool(claims) and all(entails(s,p) for p in claims)
    def admissible(self,D,m):
        D=tuple(D)
        return m.agent==Agent.XA and self.protocol.is_valid_prefix(D+(m,)) and self.faithful_present(D+(m,))
    def eligible(self,state,m):
        if not self.admissible(state.D,m): return False
        D=state.D+(m,)
        # Precisely the manuscript's pre-move M,K, not the updated state.
        return not self.protocol.is_well_formed(D) or self.criterion.goal(State(D,state.M,state.K))
    def eligible_moves(self,state,exhaustive=False):
        # Nonempty subsets of K are the only admissible presentation evidence.
        return tuple(m for m in self.vocab.moves(Agent.XA,None if exhaustive else state.K) if self.eligible(state,m))
    def maximal(self,state,eligible):
        return tuple(m for m in eligible if not any(self.criterion.prefers(state,o,m) for o in eligible))
    def select(self,state):
        eligible=self.eligible_moves(state)
        maximal=self.maximal(state,eligible)
        return min(maximal,key=lambda m:(self.tie_break(state,m),m.key())) if maximal else None
    def assert_strict_order(self,state, moves=None):
        """Exhaustive relation check on the supplied finite universe; potentially costly."""
        moves=tuple(self.vocab.moves(Agent.XA) if moves is None else moves)
        rows={a:{b for b in moves if self.criterion.prefers(state,a,b)} for a in moves}
        if any(a in row for a,row in rows.items()): raise ValueError("Pref is not irreflexive")
        if any(not rows[b] <= row for a,row in rows.items() for b in row): raise ValueError("Pref is not transitive")
        return True
    def faithfulness(self,gamma):
        D=gamma.D
        return all(self.faithful_present(D[:i]) for i in range(1,len(D)+1))
    def is_induced(self,gamma):
        return all(m.agent!=Agent.XA or self.select(gamma.states[i])==m for i,m in enumerate(gamma.D))

class Engine:
    def __init__(self, global_eum, initial_arguments, vocabulary, criterion, extract, claims,
                 budget, tie_break=None, semantics=dfquad, core_properties=()):
        if type(budget) is not int or budget<1 or not set(range(1,budget+1))<=global_eum.times:
            raise ValueError("Budget must be positive with {1,...,N} subset I")
        if vocabulary.topics!=global_eum.topics: raise ValueError("Topic universes disagree")
        self.global_eum=global_eum; self.vocab=vocabulary; self.protocol=DialogueProtocol(vocabulary)
        self.criterion=criterion; self.extract=FrozenTransformation(extract); self.claims=FrozenTransformation(claims)
        self.strategy=Strategy(vocabulary,self.protocol,criterion,self.claims,tie_break)
        self.budget=budget; self.semantics=semantics
        self.core_properties=(("faithfulness",self.strategy.faithfulness),)+tuple(core_properties)
        initial=global_eum.initial(initial_arguments)
        self.semantics(initial.q)
        self._states=[State((),initial,frozenset())]; self._observations=[]
        self.outcome=Outcome(Status.RUNNING)
    @property
    def observation_model(self): return self.global_eum.dependency_profile
    @property
    def state(self): return self._states[-1]
    @property
    def gamma(self): return DialogueSystem(tuple(self._states),tuple(self._observations))
    def forced_user(self):
        D=self.state.D
        return not D or D[-1].kind in QUESTION_KINDS
    def legal_user_moves(self):
        if self.outcome.status!=Status.RUNNING: return ()
        return tuple(m for m in self.vocab.moves(Agent.UA) if self.protocol.is_valid_prefix(self.state.D+(m,)))
    def advance_user(self,move):
        if move.agent!=Agent.UA: raise ValueError("Expected user move")
        return self._advance(move)
    def advance_explainer(self):
        self._require_running()
        if self.forced_user(): raise ValueError("Protocol requires user move")
        m=self.strategy.select(self.state)
        if m is None:
            self.outcome=Outcome(Status.UNDEFINED_STRATEGY)
            return None
        self._advance(m)
        return m
    def _require_running(self):
        if self.outcome.status!=Status.RUNNING: raise ValueError("Dialogue already terminated")
    def _advance(self,move):
        self._require_running()
        prev=self.state
        D=prev.D+(move,)
        if not self.protocol.is_valid_prefix(D): raise ValueError("Move violates formal protocol")
        if len(D)>self.budget: raise ValueError("Dialogue budget exhausted")
        # Extract, validate, activate, evaluate, then collect evidence (algorithm order).
        observations=validate_extraction(D,self.extract(D),self.global_eum)
        current=self.global_eum.apply(prev.M,observations)
        self.semantics(current.q)
        K=prev.K | self.vocab.results[move.operation] if move.kind==Kind.COMPUTE else prev.K
        s=State(D,current,K)
        self._states.append(s); self._observations.append(observations)
        if self.protocol.is_well_formed(D):
            gamma=self.gamma
            goal=bool(self.criterion.goal(s))
            verification=tuple((name,bool(phi(gamma))) for name,phi in self.core_properties+self.criterion.properties)
            self.outcome=Outcome(Status.SUCCESS if goal and all(v for _,v in verification) else Status.GOAL_OR_PROPERTY_FAILURE,goal,verification)
        elif len(D)==self.budget:
            self.outcome=Outcome(Status.BUDGET_EXHAUSTED)
        return s
    def abort(self):
        self._require_running(); self.outcome=Outcome(Status.ABORTED)
    def run(self, user_policy, turn_policy):
        """Scheduling is an explicit instantiation parameter, not an extra protocol rule."""
        while self.outcome.status==Status.RUNNING:
            if self.forced_user() or (turn_policy(self.state)==Agent.UA and self.legal_user_moves()):
                move=user_policy(self.state,self.legal_user_moves())
                if move is None: self.abort()
                else: self.advance_user(move)
            else: self.advance_explainer()
        return self.outcome


def audit_trace(engine):
    """Replay invariants independent of mutating the engine. Raises on mismatch."""
    gamma=engine.gamma; G=engine.global_eum
    active=gamma.states[0].M.q.arguments; evidence=frozenset()
    assert G.conforms_to_profile()
    assert gamma.states[0].M == G.induce(active)
    assert gamma.states[0].M.conforms_to_profile()
    assert not gamma.states[0].K and not gamma.states[0].D
    for i,move in enumerate(gamma.D):
        prev,after=gamma.states[i:i+2]; D=gamma.D[:i+1]
        assert after.D==D and engine.protocol.is_valid_prefix(D)
        O=validate_extraction(D,gamma.observations[i],G)
        assert O==engine.extract(D)
        active=active|{G.obs[o] for o in O}
        assert after.M==G.induce(active) and after.M.conforms_to_profile()
        if move.kind==Kind.COMPUTE: evidence=evidence|engine.vocab.results[move.operation]
        assert after.K==evidence
        if move.agent==Agent.XA:
            assert engine.strategy.eligible(prev,move)
            assert move==engine.strategy.select(prev)
            assert not any(engine.criterion.prefers(prev,other,move) for other in engine.strategy.eligible_moves(prev,exhaustive=True))
    if engine.outcome.status in {Status.SUCCESS,Status.GOAL_OR_PROPERTY_FAILURE}:
        assert engine.protocol.is_well_formed(gamma.D)
        goal=bool(engine.criterion.goal(gamma.final))
        ver=tuple((name,bool(phi(gamma))) for name,phi in engine.core_properties+engine.criterion.properties)
        assert engine.outcome.goal==goal and engine.outcome.verification==ver
        assert (engine.outcome.status==Status.SUCCESS)==(goal and all(v for _,v in ver))
    assert len(gamma.D)<=engine.budget
    if engine.outcome.status==Status.BUDGET_EXHAUSTED: assert len(gamma.D)==engine.budget
    assert engine.strategy.faithfulness(gamma)
    return True
