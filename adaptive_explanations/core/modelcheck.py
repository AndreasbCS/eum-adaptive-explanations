"""Bounded exhaustive exploration of a small explicitly finite instantiation.
Explore every legal UA move and possible permitted speaker schedule; XA follows pi.
No claim of exhaustive verification for unbounded or other instantiations.
"""
from collections import Counter
from adaptive_explanations.core.eum import full_minimal_eum,Observation,ObservationType,NORMATIVE_PROFILE
from adaptive_explanations.core.dialogue import Agent,Kind,Move,Vocabulary
from adaptive_explanations.core.logic import Literal
from adaptive_explanations.core.criteria import completeness
from adaptive_explanations.core.engine import Engine,Status,audit_trace


def tiny_factory(budget,observation_model=NORMATIVE_PROFILE):
    p=Literal('p'); G=full_minimal_eum({'c'},range(1,budget+1),observation_model=observation_model)
    V=Vocabulary({'c'},{'v'},{'op':{p}},{p},{'c':{'op'}})
    criterion=completeness({'c'},'.7',V.results)
    def extract(D):
        if D and D[-1].agent==Agent.UA:
            if D[-1].kind in {Kind.OPEN,Kind.ASK}: return {Observation(ObservationType.REQUEST,'c',len(D))}
            if D[-1].kind==Kind.ANSWER and len(D)>1 and D[-2].kind==Kind.CHECK: return {Observation(ObservationType.POSITIVE,'c',len(D))}
        return set()
    def claims(D): return {p} if D and D[-1].kind==Kind.PRESENT else set()
    def tie(s,m):
        kinds={z.kind for z in s.D}
        wanted=Kind.CLOSE if criterion.goal(s) and Kind.PRESENT in kinds else Kind.COMPUTE if Kind.COMPUTE not in kinds else Kind.PRESENT if Kind.PRESENT not in kinds else Kind.CHECK
        return m.kind!=wanted
    initial=set(G.know.values())|set(G.und.values())|set(G.need.values())
    return Engine(G,initial,V,criterion,extract,claims,budget,tie)


def bounded_check(budget=6,observation_model=NORMATIVE_PROFILE):
    if not 1<=budget<=8: raise ValueError('This exhaustive demonstrator supports N=1..8')
    counts=Counter(); terminal=Counter(); max_depth=0
    def replay(D):
        engine=tiny_factory(budget,observation_model)
        for move in D:
            if move.agent==Agent.UA: engine.advance_user(move)
            else: assert engine.advance_explainer()==move
        return engine
    pending=[()]
    while pending:
        D=pending.pop(); engine=replay(D); counts['prefixes']+=1; max_depth=max(max_depth,len(D))
        assert audit_trace(engine)
        if engine.outcome.status!=Status.RUNNING:
            terminal[engine.outcome.status.value]+=1
            continue
        state=engine.state
        assert engine.strategy.assert_strict_order(state)
        for m in engine.legal_user_moves():
            counts['user_edges']+=1; pending.append(D+(m,))
        if not engine.forced_user():
            selected=engine.strategy.select(state)
            if selected is None:
                engine.advance_explainer(); assert engine.outcome.status==Status.UNDEFINED_STRATEGY
                terminal[engine.outcome.status.value]+=1; counts['undefined_strategy_edges']+=1
            else:
                counts['explainer_edges']+=1; pending.append(D+(selected,))
    return {'scope':'one topic, one utterance, one result atom, all legal UA moves, both permitted speaker choices, fixed strategy and positive-only rubric (no live PEN/NEP activation)','budget':budget,'observation_model':observation_model,'prefixes':counts['prefixes'],'user_edges':counts['user_edges'],'explainer_edges':counts['explainer_edges'],'max_depth':max_depth,'terminal_branches':dict(terminal),'violations':0}
