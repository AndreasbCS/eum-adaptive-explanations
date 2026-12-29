"""Construction and policies for a finite, validated application scenario.
All maximal moves are computed before the tie-break; no semantic filtering of XA candidates.
"""
from fractions import Fraction
from adaptive_explanations.core.eum import (full_minimal_eum, Observation, ObservationType, dfquad, qbaf_py_dfquad,
                  NORMATIVE_PROFILE, OBSERVATION_MODELS)
from adaptive_explanations.core.dialogue import Agent,Kind,Move,Vocabulary
from adaptive_explanations.core.engine import Engine,Criterion,Status,audit_trace
from adaptive_explanations.core.criteria import completeness
from adaptive_explanations.scenarios.specification import ScenarioSpec
from adaptive_explanations.scenarios.registry import load_scenario, DEFAULT_SCENARIO, DEFAULT_VERSION

# Legacy names for callers of the controlled synthetic demo; never used by the builder.
TOPICS=('attribution','counterfactual')
OPS={'attribution':'local_attribution','counterfactual':'counterfactual'}


def measured_quality(m, data):
    """Explicit proxies, NOT a completed or validated Co-12 operationalization.
    Coverage: proportion of predeclared topic-specific target claims.
    Compactness: count of whitespace-delimited tokens, conditional rank after coverage.
    """
    if m.kind!=Kind.PRESENT: return (0,0)
    claims=data.claims.get(m.utterance,frozenset())
    target=data.topic_claims.get(m.topic,frozenset())
    from fractions import Fraction
    return (Fraction(len(claims&target),len(target)) if target else Fraction(0),-len(m.utterance.split()))


def make_scenario(condition='full',budget=24,backend='exact',qbaf_backend='reference',extract_override=None,weights=None,observation_model=NORMATIVE_PROFILE,*,scenario_id=DEFAULT_SCENARIO,scenario_version=None):
    """Stable entry point; instantiate a registered task, then use the generic builder."""
    version=DEFAULT_VERSION if scenario_id==DEFAULT_SCENARIO and scenario_version is None else scenario_version
    data=load_scenario(scenario_id,version=version,backend=backend)
    return build_scenario(data,condition,budget,qbaf_backend,extract_override,weights,observation_model)


def build_scenario(data,condition='full',budget=24,qbaf_backend='reference',extract_override=None,weights=None,observation_model=NORMATIVE_PROFILE):
    """Construct the original formal engine from an explicit finite ScenarioSpec."""
    if not isinstance(data,ScenarioSpec): raise TypeError('Expected a validated ScenarioSpec')
    if condition not in {'fixed','eum','quality','full','manuscript'}: raise ValueError('Unknown condition')
    topics=data.topic_ids
    G=full_minimal_eum(topics,range(1,budget+1),weights=weights,observation_model=observation_model)
    E=frozenset().union(*data.results.values())
    vocab=Vocabulary(frozenset(topics),frozenset(data.texts.values()),data.results,E,{c:data.topic(c).operations for c in topics})
    sigma=dfquad if qbaf_backend=='reference' else qbaf_py_dfquad if qbaf_backend=='qbaf-py' else None
    if sigma is None: raise ValueError('Unknown QBAF backend')
    base=completeness(topics,data.threshold,vocab.results,sigma)
    strength_cache=[None,None]
    def strength(s,c):
        if strength_cache[0] is not s:
            strength_cache[:]=[s,sigma(s.M.q)]
        return strength_cache[1][s.M.need[c]] if c in s.M.need else 0
    def rank(s,m):
        needs=strength(s,m.topic) if condition in {'eum','full'} else 0
        quality=measured_quality(m,data) if condition in {'quality','full'} else (0,0)
        return (needs,*quality)
    def prefers(s,a,b):
        if a.kind==b.kind==Kind.COMPUTE: return base.prefers(s,a,b)
        if a.kind==b.kind==Kind.PRESENT: return rank(s,a)>rank(s,b)
        return False
    P=base if condition=='manuscript' else Criterion(condition,base.goal,prefers,base.properties)
    def oracle_extract(D):
        if not D or D[-1].agent!=Agent.UA: return set()
        m=D[-1]; t=len(D)
        if m.kind==Kind.ASK: return {Observation(ObservationType.REQUEST,m.topic,t)}
        if m.kind==Kind.OPEN: return {Observation(ObservationType.REQUEST,m.topic,t)} # configured reading of user opening
        if m.kind==Kind.ASSERT and m.utterance==data.topic(m.topic).demonstrate:
            if data.unique_demonstrations and any(z.agent==Agent.UA and z.kind==Kind.ASSERT and z.topic==m.topic and z.utterance==m.utterance for z in D[:-1]):
                return set()
            return {Observation(ObservationType.DEMONSTRATE,m.topic,t)}
        if m.kind==Kind.ANSWER and len(D)>1 and D[-2].kind==Kind.CHECK and D[-2].topic==m.topic and D[-2].utterance==data.check_questions[m.topic]:
            if m.utterance==data.positive_answers[m.topic]: return {Observation(ObservationType.POSITIVE,m.topic,t)}
            if m.utterance==data.negative_answers[m.topic]: return {Observation(ObservationType.NEGATIVE,m.topic,t)}
        return set()
    def claims(D):
        if not D or D[-1].kind!=Kind.PRESENT: return frozenset()
        m=D[-1]
        # All claims are represented, including when a user chooses the wrong topic tag.
        return data.claims.get(m.utterance,frozenset())
    def tie(s,m):
        """Transparent deterministic scheduling preference among maximal moves only.
        Not part of Pref. Same policy used across experimental conditions.
        """
        D=s.D
        opened={c for c in topics if any(z.kind==Kind.OPEN and z.topic==c for z in D) and max(i for i,z in enumerate(D) if z.kind==Kind.OPEN and z.topic==c)>max((i for i,z in enumerate(D) if z.kind==Kind.CLOSE and z.topic==c),default=-1)}
        latest_present={c:max((i for i,z in enumerate(D) if z.kind==Kind.PRESENT and z.topic==c and claims(D[:i+1])==data.topic(c).target_claims),default=-1) for c in topics}
        latest_check={c:max((i for i,z in enumerate(D) if z.kind==Kind.CHECK and z.topic==c),default=-1) for c in topics}
        current_strengths=sigma(s.M.q)
        understood={c for c in topics if current_strengths[s.M.und[c]]>=data.threshold}
        if m.kind==Kind.CLOSE and m.topic in opened and m.topic in understood and latest_present[m.topic]>=0:
            priority=0
        elif m.kind==Kind.CHECK and m.topic in opened and m.topic not in understood and m.utterance==data.check_questions[m.topic] and latest_present[m.topic]>latest_check[m.topic]:
            priority=1
        elif m.kind==Kind.COMPUTE and any(c in opened and m.operation in data.topic(c).operations and not data.results[m.operation]<=s.K for c in topics):
            priority=2
        elif m.kind==Kind.PRESENT and m.topic in opened and m.topic not in understood and claims(D+(m,))==data.topic(m.topic).target_claims and (latest_present[m.topic]<=latest_check[m.topic] or engine.protocol.pending_request(D)==m.topic):
            priority=3
        elif m.kind==Kind.CHECK and m.topic in opened and m.topic not in understood and m.utterance==data.check_questions[m.topic]:
            priority=4
        else: priority=10
        return (priority, m.key())
    initial=set(G.know.values())|set(G.und.values())|set(G.need.values())
    engine=Engine(G,initial,vocab,P,extract_override or oracle_extract,claims,budget,tie,semantics=sigma)
    return engine,data,oracle_extract


def user_options(engine,data):
    """UI affordances: a subset of protocol-legal user moves, not a restriction of M_ua."""
    legal=set(engine.legal_user_moves()); D=engine.state.D
    _,opened,_=engine.protocol.inspect(D)
    options=[]
    if not D:
        return tuple(Move(Agent.UA,Kind.OPEN,c) for c in data.topic_ids)
    if D[-1].kind in {Kind.CHECK,Kind.CLARIFY}:
        c=D[-1].topic
        for text in (data.positive_answers[c],data.negative_answers[c],data.texts['uncertain']): options.append(Move(Agent.UA,Kind.ANSWER,c,text))
    for c in data.topic_ids:
        if c not in opened: options.append(Move(Agent.UA,Kind.OPEN,c))
        else:
            options.append(Move(Agent.UA,Kind.ASK,c,data.texts['request']))
            options.append(Move(Agent.UA,Kind.ASSERT,c,data.topic(c).demonstrate))
            options.append(Move(Agent.UA,Kind.CLOSE,c))
    return tuple(m for m in options if m in legal)


def needs_user(engine):
    if engine.outcome.status!=Status.RUNNING: return False
    # Give UA an opportunity to introduce the next audit topic after a presentation.
    # Unlike the old batch-opening scheduler, this never interrupts a response.
    D=engine.state.D
    return engine.forced_user() or (D[-1].kind==Kind.PRESENT and
        len({m.topic for m in D if m.kind==Kind.OPEN})<len(engine.vocab.topics))


def advance_until_user(engine):
    while engine.outcome.status==Status.RUNNING and not needs_user(engine):
        engine.advance_explainer()
    return engine.outcome


def scripted(condition='full',profile='positive',budget=24,backend='exact',qbaf_backend='reference',observation_model=NORMATIVE_PROFILE):
    e,data,_=make_scenario(condition,budget,backend,qbaf_backend,observation_model=observation_model)
    answered=0
    while e.outcome.status==Status.RUNNING:
        D=e.state.D
        if (profile=="counterfactual_request" and D and D[-1].kind==Kind.PRESENT
                and D[-1].topic=="counterfactual" and not any(m.kind==Kind.ASK and m.topic=="counterfactual" for m in D)):
            e.advance_user(Move(Agent.UA,Kind.ASK,"counterfactual",data.texts["request"]))
        elif needs_user(e):
            D=e.state.D
            if D and D[-1].kind==Kind.CHECK:
                c=D[-1].topic
                is_negative=profile=='negative' or (profile=='first_negative' and answered==0)
                utterance=data.negative_answers[c] if is_negative else data.positive_answers[c]
                e.advance_user(Move(Agent.UA,Kind.ANSWER,c,utterance)); answered+=1
            else:
                unvisited=[c for c in data.topic_ids if not any(m.kind==Kind.OPEN and m.topic==c for m in D)]
                if unvisited:
                    e.advance_user(Move(Agent.UA,Kind.OPEN,unvisited[0]))
                else: e.abort()
        else: e.advance_explainer()
    audit_trace(e)
    return e,data

# Chat-only finite assessment bank and strategy. Scripted experiments are unchanged.
CHAT_FOLLOWUP = "What would you like to explore next: more about this topic, or another topic?"
CHAT_REVIEW = "Which part of this explanation would you like to revisit, or would you prefer another topic?"
CHAT_THRESHOLD = Fraction(".8")  # Same threshold as make_scenario's completeness criterion.


def chat_checks(data):
    """Question/answer bank from explicit scenario assessments, in declared order."""
    return {t.id:tuple(a.triple for a in t.assessments) for t in data.topics}


def chat_rubric(data, base):
    checks = chat_checks(data)
    def extract(D):
        if len(D) >= 2:
            q, a = D[-2:]
            if q.agent == Agent.XA and q.kind == Kind.CHECK and a.agent == Agent.UA and a.kind == Kind.ANSWER and q.topic == a.topic:
                for question, positive, negative in checks.get(q.topic, ()):
                    if q.utterance == question:
                        if a.utterance == positive:
                            return frozenset({Observation(ObservationType.POSITIVE, a.topic, len(D))})
                        if a.utterance == negative:
                            return frozenset({Observation(ObservationType.NEGATIVE, a.topic, len(D))})
                        return frozenset()
        return base(D)
    return extract


# Bound explicit remediation to one retry of each item after an observed error.
# A distinct successful item is never repeated just to inflate the strength.
CHAT_MAX_ATTEMPTS = 2


def chat_remedies(data):
    """Optional corrective utterances with the topic's declared target claims."""
    return {(t.id,a.question):a.remedy for t in data.topics for a in t.assessments if a.remedy is not None}


def configure_chat(engine, data):
    """Explicit experimental strategy shared by all observation-model variants.

    Pref is lexicographically extended for PRESENT moves only, prioritizing the
    correction of a just-observed negative answer above ordinary presentations.
    Other moves retain the original Pref. Tie-breaking uses only maximal eligible
    moves and prioritizes a bounded retry of the particular failed assessment.
    No extra moves or observations are inserted by the interface.
    """
    from adaptive_explanations.core.engine import FrozenTransformation
    from collections import Counter
    if engine.state.D:
        raise ValueError("Configure the chat before the first move")
    old = engine.vocab
    checks = chat_checks(data)
    remedies = chat_remedies(data)
    remedy_claims = {text: data.topic(c).target_claims for (c,_), text in remedies.items()}
    words = {v for bank in checks.values() for entry in bank for v in entry}
    vocab = Vocabulary(old.topics,
                       old.utterances | words | set(remedy_claims) | {CHAT_FOLLOWUP, CHAT_REVIEW},
                       old.results, old.evidence, old.ops)
    engine.vocab = engine.protocol.vocab = engine.strategy.vocab = vocab
    engine.extract = FrozenTransformation(chat_rubric(data, engine.extract))
    old_claims = engine.claims
    def claims(D):
        if D and D[-1].kind == Kind.PRESENT and D[-1].utterance in remedy_claims:
            return remedy_claims[D[-1].utterance]
        return old_claims(D)
    engine.claims = engine.strategy.claims = FrozenTransformation(claims)
    base_tie, base_criterion = engine.strategy.tie_break, engine.criterion

    def negative_at(s, t, c):
        kinds = {o.kind for o in s.M.obs if o.time == t and o.topic == c}
        return kinds & {ObservationType.POSITIVE, ObservationType.NEGATIVE} == {ObservationType.NEGATIVE}

    context_cache = [None, None]
    def context(s):
        if context_cache[0] is s:
            return context_cache[1]
        D = s.D
        last = D[-1] if D else None
        _, opened, _ = engine.protocol.inspect(D)
        strengths = engine.semantics(s.M.q)
        understood = {c for c in opened if strengths[s.M.und[c]] >= data.threshold}
        covered = {z.topic for z in D if z.agent == Agent.XA and z.kind == Kind.PRESENT
                   and claims((z,)) == data.topic(z.topic).target_claims}
        asked = Counter((z.topic, z.utterance) for z in D if z.agent == Agent.XA and z.kind == Kind.CHECK)
        # A retry is targeted only at a genuinely negative observation and
        # only after the specific remedial presentation was actually made.
        retries = {}
        for i in range(len(D)-1):
            q,a = D[i:i+2]
            key = (q.topic,q.utterance)
            if (q.kind == Kind.CHECK and key in remedies and q.topic in opened
                    and a.kind == Kind.ANSWER and a.topic == q.topic
                    and asked[key] < data.max_attempts and negative_at(s,i+2,q.topic)
                    and any(z.kind == Kind.PRESENT and z.topic == q.topic and z.utterance == remedies[key]
                            for z in D[i+2:])):
                retries[q.topic] = q.utterance
        remaining = {c: next((q for q, _, _ in checks[c] if not asked[c,q]), None) for c in opened}
        repair = None
        if (last and last.agent == Agent.UA and last.kind == Kind.ANSWER
                and len(D)>=2 and D[-2].kind == Kind.CHECK
                and negative_at(s,len(D),last.topic)):
            key = (last.topic,D[-2].utterance)
            if key in remedies: repair = (last.topic,remedies[key])
        value = (last,opened,understood,covered,retries,remaining,repair)
        context_cache[:] = [s,value]
        return value

    def presentation_class(s,m):
        repair = context(s)[-1]
        if repair == (m.topic,m.utterance): return 2
        if m.utterance in remedy_claims: return 0
        return 1

    def prefers(s,a,b):
        if a.kind == b.kind == Kind.PRESENT:
            x,y = presentation_class(s,a),presentation_class(s,b)
            if x != y: return x > y
        return base_criterion.prefers(s,a,b)

    criterion = Criterion(base_criterion.name, base_criterion.goal, prefers, base_criterion.properties)
    engine.criterion = engine.strategy.criterion = criterion

    def chat_tie(s,m):
        D=s.D
        last,opened,understood,covered,retries,remaining,repair = context(s)
        complete_presentation = m.kind == Kind.PRESENT and claims((m,)) == data.topic(m.topic).target_claims
        if complete_presentation and m.topic == engine.protocol.pending_request(D):
            return (0, base_tie(s,m))
        if complete_presentation and repair == (m.topic,m.utterance):
            return (1,base_tie(s,m))
        # Unclassified answers may need another explanation but do not warrant PEN.
        if (last and last.agent == Agent.UA and last.kind == Kind.ANSWER
                and len(D)>=2 and D[-2].kind == Kind.CHECK and m.topic == last.topic
                and complete_presentation):
            observed = {o.kind for o in s.M.obs if o.time == len(D) and o.topic == last.topic}
            if not observed & {ObservationType.POSITIVE, ObservationType.NEGATIVE}:
                return (1,base_tie(s,m))
        if m.kind == Kind.CHECK and m.topic in retries and retries[m.topic] == m.utterance:
            return (2,base_tie(s,m))
        if m.kind == Kind.CLOSE and m.topic in understood and m.topic in covered:
            if len(opened)>1 or engine.criterion.goal(s):
                return (3,base_tie(s,m))
        if m.kind == Kind.CHECK:
            if m.topic in opened - understood and m.topic in covered and m.utterance == remaining[m.topic]:
                return (4,base_tie(s,m))
            return (100,base_tie(s,m))
        if m.kind == Kind.COMPUTE and any(c in opened and c not in covered and m.operation in data.topic(c).operations
                                         and not data.results[m.operation] <= s.K for c in opened):
            return (5,base_tie(s,m))
        if complete_presentation and m.topic in opened - covered:
            return (6,base_tie(s,m))
        if m.kind == Kind.CLARIFY and m.topic in opened:
            unfinished = opened - understood
            desired = CHAT_REVIEW if unfinished else CHAT_FOLLOWUP
            if m.utterance == desired:
                return (7,(m.topic not in unfinished if unfinished else False,
                           m.topic != (last.topic if last else None),m.key()))
        return (90,base_tie(s,m))

    engine.strategy.tie_break = chat_tie
    engine.chat_policy = 'conversational_v4'
    return engine


def chat_needs_user(engine):
    return engine.outcome.status == Status.RUNNING and engine.forced_user()


def chat_user_options(engine, data):
    options = tuple(m for m in user_options(engine, data) if m.kind != Kind.ANSWER)
    D = engine.state.D
    if D and D[-1].kind == Kind.CHECK:
        q = D[-1]
        entry = next((e for e in chat_checks(data)[q.topic] if e[0] == q.utterance), None)
        if entry:
            legal = set(engine.legal_user_moves())
            answers = tuple(Move(Agent.UA,Kind.ANSWER,q.topic,v)
                            for v in (*entry[1:],data.texts['uncertain']))
            return tuple(m for m in answers if m in legal) + options
    return options


def advance_chat_until_user(engine):
    while engine.outcome.status == Status.RUNNING and not chat_needs_user(engine):
        engine.advance_explainer()
    return engine.outcome
