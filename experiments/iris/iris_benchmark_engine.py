"""Actual Engine executions with an experiment-only exact finite selector.

No changes to the protocol, production strategy definitions, state transitions,
or original scenario builders. This adapter does NOT compose local outcomes.
All selected moves pass the original eligibility and Engine.advance methods.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from functools import lru_cache
from time import perf_counter

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.engine import Engine, Status, Strategy, audit_trace
from adaptive_explanations.core.eum import QBAF, UserModel, full_minimal_eum, dfquad, ObservationType
from adaptive_explanations.scenarios.factory import build_scenario, configure_chat, CHAT_REVIEW, CHAT_FOLLOWUP, chat_remedies
from experiments.diagnostics.dialogue_evaluation import fixed_strategy, wants_user
from experiments.ablation.dialogue_ablation_reference import install_control
from experiments.ablation.dialogue_ablation_comparison import TREATMENTS
from adaptive_explanations.core.logic import satisfiable
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.xai.evidence import digest

# Generous finite move horizon: per topic OPEN/PRESENT/CLOSE + at most 6
# CHECK/ANSWER pairs + at most 6 remedies, two COMPUTEs, one CLARIFY.
def horizon(spec):
    return 3+21*len(spec.topics)


class IndexedGlobal:
    """Immutable original minimal global model, exact indexed restrictions.

    The materialized global graph and all induced models still use the original
    classes. Only the implementation of relation restriction is indexed and
    memoized. Original induce() is used in reference checks.
    """
    def __init__(self, model):
        if not model.conforms_to_profile():
            raise ValueError("Invalid global EUM profile")
        self.model = model
        self.maps = tuple({v:k for k,v in m.items()} for m in (model.know,model.und,model.need,model.obs))
        self.edges = []
        for relation in (model.q.attacks, model.q.supports):
            index = {}
            for x,y in relation:
                index.setdefault(x,set()).add(y)
            self.edges.append(index)
        self._induce = lru_cache(maxsize=2048)(self._restrict)
        self._initial = None

    def __getattr__(self, key):
        return getattr(self.model,key)

    def _restrict(self, active):
        g=self.model
        if not active <= g.q.arguments:
            raise ValueError("Unknown argument in restriction")
        maps=[{inverse[x]:x for x in active if x in inverse} for inverse in self.maps]
        relations=[frozenset((x,y) for x in active for y in index.get(x,()) if y in active)
                   for index in self.edges]
        q=QBAF(active, relations[0], relations[1], {x:g.q.base[x] for x in active})
        return UserModel(q,g.topics,g.observations,g.times,*maps,dependency_profile=g.dependency_profile)

    def induce(self, active):
        return self._induce(frozenset(active))

    def initial(self, active, start=1):
        active=frozenset(active)
        if start != 1:
            return self.model.initial(active,start)
        if self._initial is None or self._initial.q.arguments!=active:
            reference=self.model.initial(active,start)
            candidate=self.induce(active)
            if reference!=candidate:
                raise ValueError("Initial indexed model differs from original")
            self._initial=candidate
        return self._initial

    def apply(self, previous, observations):
        # Original UserModel.apply tests a static immutable profile on every
        # invocation; construction already established it for this object.
        if previous != self.induce(previous.q.arguments):
            raise ValueError("Expected induced model")
        obs=frozenset(observations)
        if not obs <= self.model.obs.keys():
            raise ValueError("Observation mapping undefined")
        return self.induce(previous.q.arguments | {self.model.obs[o] for o in obs})


@lru_cache(maxsize=6)
def global_model(topics, budget, profile):
    return IndexedGlobal(full_minimal_eum(topics,range(1,budget+1),observation_model=profile))


class CachedExactSemantics:
    """Cache only equal-by-identity immutable QBAFs; ordinary exact DF-QUAD."""
    def __init__(self, limit=4096):
        self.cache=OrderedDict()
        self.limit=limit

    def __call__(self,q):
        k=id(q)
        hit=self.cache.get(k)
        if hit is not None and hit[0] is q:
            self.cache.move_to_end(k)
            return hit[1]
        scores=dfquad(q)
        self.cache[k]=(q,scores)
        if len(self.cache)>self.limit:
            self.cache.popitem(last=False)
        return scores


def representative(K, claims):
    """Minimum Move.key evidence tuple among all supersets of nonempty claims.

    All benchmark evidence is jointly satisfiable and positive. The minimum
    sorted tuple includes every optional atom before the greatest required atom,
    but no optional atom after it. Neither Pref nor the existing tie ranks
    distinguish evidence supersets except through this lexicographic key.
    """
    if not claims or not claims <= K:
        return None
    cut=max(map(str,claims))
    return frozenset(p for p in K if str(p)<=cut)


def maximal_by_kind(strategy,state,candidates):
    """The reused criteria compare only COMPUTEs and PRESENTs, separately.

    Both group relations are strict total preorders' strict parts, so a linear
    head scan retains every maximal candidate. Other kinds are incomparable.
    """
    other=[]
    for kind in (Kind.COMPUTE,Kind.PRESENT):
        maxima=[]
        for m in candidates:
            if m.kind!=kind:
                continue
            if not maxima or strategy.criterion.prefers(state,m,maxima[0]):
                maxima=[m]
            elif not strategy.criterion.prefers(state,maxima[0],m):
                maxima.append(m)
        other.extend(maxima)
    other.extend(m for m in candidates if m.kind not in (Kind.COMPUTE,Kind.PRESENT))
    return tuple(other)


class ExactSelector:
    """Efficient representative search for the pinned seven policy variants.

    Preserve the original move universe; only remove impossible PRESENTs or
    larger evidence supersets, and defer fallback-rank utterances. If their
    omission could change the winner, call the original exhaustive selector.
    """
    def __init__(self, spec, strategy_name, cache=None):
        self.spec=spec
        self.strategy_name=strategy_name
        self.cache={} if cache is None else cache
        self.presentations={**dict(spec.claims),
                            **{v:spec.topic(c).target_claims for (c,_),v in chat_remedies(spec).items()}}
        if not satisfiable(spec.evidence_registry.evidence) or not all(p.positive for p in spec.evidence_registry.evidence):
            raise ValueError("Selector requires consistent positive scoped evidence")
        self.uncached=0
        self.fallbacks=0

    def candidates(self, strategy,s):
        D=s.D
        valid, opened, K=strategy.protocol.inspect(D)
        if not valid or K!=s.K or not D or D[-1].kind in {Kind.CHECK,Kind.CLARIFY}:
            raise ValueError("Not a valid state for explainer selection")
        pending=strategy.protocol.pending_request(D)
        possible=[]
        for op in sorted(strategy.vocab.results):
            if pending is None or op in strategy.vocab.ops[pending]:
                possible.append(Move(Agent.XA,Kind.COMPUTE,operation=op))
        if pending is None:
            for c in sorted(strategy.vocab.topics):
                # Exact terminal-eligibility condition. The completeness goal
                # depends on M only; use the original eligible test if terminal.
                m=Move(Agent.XA,Kind.CLOSE,c)
                if opened-{c} or strategy.eligible(s,m):
                    possible.append(m)
        for c in sorted(opened):
            if pending is not None and pending!=c:
                continue
            for text in (CHAT_REVIEW,CHAT_FOLLOWUP):
                possible.append(Move(Agent.XA,Kind.CLARIFY,c,text))
            if pending is None:
                possible.extend(Move(Agent.XA,Kind.CHECK,c,a.question)
                                for a in self.spec.topic(c).assessments)
            for text, claims in self.presentations.items():
                ev=representative(K,claims)
                if ev is not None:
                    possible.append(Move(Agent.XA,Kind.PRESENT,c,text,ev))
        return possible

    def select(self,strategy,s):
        if s.D in self.cache:
            return self.cache[s.D]
        self.uncached+=1
        possible=self.candidates(strategy,s)
        maximal=maximal_by_kind(strategy,s,possible)
        if not maximal:
            best=Strategy.select(strategy,s)
            self.fallbacks+=1
        else:
            best=min(maximal,key=lambda m:(strategy.tie_break(s,m),m.key()))
            rank=strategy.tie_break(s,best)[0]
            # Arbitrary CHECK / CLARIFY utterances are incomparable; at better
            # ranks they cannot beat the candidate. At the fallback rank they
            # must be included exactly by the original implementation.
            limit=90 if self.strategy_name=="adaptive" else 100
            if rank>=limit:
                best=Strategy.select(strategy,s)
                self.fallbacks+=1
        if best is not None and not strategy.eligible(s,best):
            raise ValueError("Optimized selector returned an ineligible move")
        self.cache[s.D]=best
        return best

    def compare_exhaustive(self,strategy,s):
        # Full original move universe, with no evidence representative reduction.
        # The linear maximal scan is exact for these pinned total preorders.
        candidates=strategy.eligible_moves(s,exhaustive=True)
        maximal=maximal_by_kind(strategy,s,candidates)
        expected=min(maximal,key=lambda m:(strategy.tie_break(s,m),m.key())) if maximal else None
        actual=self.select(strategy,s)
        if actual!=expected:
            raise ValueError(f"Exact-selector/exhaustive disagreement: {actual} != {expected}")
        return True


class CaseEngineFactory:
    """Fresh Engine per run, shared immutable EUM/operations/selection cache.

    The original builder's base tie reads the supplied immutable state, not the
    template's dialogue history. Its sole Engine reference is protocol.pending_request.
    """
    def __init__(self,spec):
        self.spec=spec
        self.budget=horizon(spec)
        self.base,_,self.oracle=build_scenario(spec,condition="full",budget=self.budget)
        self.selector_cache={name:{} for name in TREATMENTS}
        self.sigma=CachedExactSemantics()

    def create(self,treatment,*,optimized=True):
        profile,policy=TREATMENTS[treatment]
        spec=self.spec
        G=global_model(spec.topic_ids,self.budget,profile)
        if not optimized:
            G=G.model
        initial=set(G.know.values())|set(G.und.values())|set(G.need.values())
        e=Engine(G,initial,self.base.vocab,self.base.criterion,self.oracle,
                 self.base.claims.transform,self.budget,self.base.strategy.tie_break,
                 semantics=self.sigma if optimized else dfquad)
        base,tie0=e.criterion,e.strategy.tie_break
        configure_chat(e,spec)
        if policy=="fixed_twice":
            fixed_strategy(e,spec,base,2)
        elif policy!="adaptive":
            install_control(e,spec,base,tie0,policy)
        selector=None
        if optimized:
            selector=ExactSelector(spec,policy,self.selector_cache[treatment])
            e.strategy.select=lambda s:selector.select(e.strategy,s)
        return e,selector


def mae(engine, user):
    latent=user.latent_scores()
    if latent is None:
        return None
    s=engine.state
    strengths=engine.semantics(s.M.q)
    return sum(abs(float(strengths[s.M.und[c]])-v) for c,v in latent.items())/len(latent)


def execute(factory,treatment,user,*,optimized=True,audit=False,capture=False):
    """Each run materializes actual moves, full induced states and acquired K."""
    start=perf_counter()
    e,selector=factory.create(treatment,optimized=optimized)
    setup=perf_counter()-start
    counts=Counter()
    attempted=Counter()
    errors=[mae(e,user)]
    observations=Counter()
    remedies=set(chat_remedies(factory.spec).values())
    audit_prefix=None
    start=perf_counter()
    while e.outcome.status==Status.RUNNING:
        D=e.state.D
        if wants_user(e,factory.spec):
            if D and D[-1].kind==Kind.CHECK:
                last=D[-1]
                move,positive=user.answer(last)
                e.advance_user(move)
                expected=ObservationType.POSITIVE if positive else ObservationType.NEGATIVE
                if {o.kind for o in e.gamma.observations[-1]}!={expected}:
                    raise ValueError("Rubric did not extract the intended observation")
                observations[expected.value]+=1
                errors.append(mae(e,user))
            else:
                visited={m.topic for m in D if m.kind==Kind.OPEN}
                c=next((x for x in factory.spec.topic_ids if x not in visited),None)
                if c is None:
                    e.abort()
                    break
                move=Move(Agent.UA,Kind.OPEN,c)
                e.advance_user(move)
        else:
            if audit and audit_prefix is None and len(e.state.K)==len(e.vocab.evidence) and not e.protocol.pending_request(D):
                audit_prefix=e.state
            move=e.advance_explainer()
            if move is None:
                break
            if move.kind==Kind.PRESENT:
                user.present(move,e.claims((move,)))
                if move.utterance in remedies:
                    counts["remedies"]+=1
            if move.kind==Kind.CHECK:
                attempted[move.topic,move.utterance]+=1
                if attempted[move.topic,move.utterance]>factory.spec.max_attempts:
                    raise ValueError("Strategy exceeded declared attempt cap")
        counts[move.kind.value]+=1
    execution=perf_counter()-start
    # Invariants on ALL runs, no independent-topic outcome composition.
    gamma=e.gamma
    if not e.protocol.is_valid_prefix(gamma.D) or not e.strategy.faithfulness(gamma):
        raise ValueError("Invalid prefix or unfaithful PRESENT")
    success=(e.outcome.status==Status.SUCCESS)
    if success != (e.protocol.is_well_formed(gamma.D) and e.criterion.goal(e.state)
                   and all(phi(gamma) for _,phi in e.core_properties+e.criterion.properties)):
        raise ValueError("Terminal success criterion mismatch")
    if len(errors)!=counts["answer"]+1 or counts["check"]-counts["answer"] not in (0,1):
        raise ValueError("Assessment count mismatch")
    start_audit=perf_counter()
    if audit:
        if selector is not None:
            # Check every materialized induced model against ORIGINAL restriction.
            if any(s.M != e.global_eum.model.induce(s.M.q.arguments) for s in gamma.states):
                raise ValueError("Indexed EUM sequence differs from original")
            # Full exhaustive candidate check at a mid-dialogue state (or first
            # explainer state for a short run); not a proof over all large runs.
            if audit_prefix is None:
                audit_prefix=next((gamma.states[i] for i,m in enumerate(gamma.D) if m.agent==Agent.XA),None)
            if audit_prefix is not None:
                selector.compare_exhaustive(e.strategy,audit_prefix)
        else:
            if not audit_trace(e):
                raise ValueError("Stock-engine audit did not pass")
    audit_s=perf_counter()-start_audit
    latent=user.latent_scores()
    # Assessment-index errors: initial, then after each completed CHECK/ANSWER.
    # After termination, the plotting step carries the last such snapshot forward.
    result={"success":int(success),"status":e.outcome.status.value,
            "moves":len(gamma.D),"checks":counts["check"],"answers":counts["answer"],
            "presentations":counts["present"],"remedies":counts["remedies"],
            "positive":observations["positive"],"negative":observations["negative"],
            "operations":counts["compute"],"faithful":1,
            "latent_all_mastered":None if latent is None else int(all(v==1 for v in latent.values())),
            "latent_mean":None if latent is None else sum(latent.values())/len(latent),
            "terminal_mae":mae(e,user),"mae_prefix":errors if latent is not None else None,
            "setup_seconds":setup,"execution_seconds":execution,"audit_seconds":audit_s,
            "sampled_prefix_audit":int(audit), "selector_fallbacks":0 if selector is None else selector.fallbacks}
    # Hash entire sequence including natural utterances and acquired evidence,
    # and final exact strengths, not wall-clock timings.
    formal={"moves":[move_json(m) for m in gamma.D],
            "final_strengths":{k:str(v) for k,v in sorted(e.semantics(e.state.M.q).items())},
            "status":e.outcome.status.value}
    result["trace_sha256"]=digest(formal)
    return (result,formal) if capture else result
