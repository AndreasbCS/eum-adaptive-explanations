"""Independent full-engine policy definitions and exact comparison for ablations."""
from collections import Counter
from itertools import product
from experiments.scalability.scaled_dialogue import Config, simulate, grade, ABLATION_PROFILES, ABLATION_STRATEGIES
from experiments.diagnostics.dialogue_evaluation import Trial, make_spec, fixed_strategy, wants_user, user_move
from adaptive_explanations.scenarios.factory import build_scenario, configure_chat, CHAT_REVIEW, CHAT_FOLLOWUP, chat_remedies
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.core.dialogue import Kind, Agent, Move
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.language.grounding import move_json
from experiments.diagnostics.eum_structure import require

def install_control(e,spec,base,tie0,strategy):
    """Policies rank only maximal eligible moves of the unchanged formal engine."""
    e.criterion=e.strategy.criterion=base
    cache=[None,None]
    remedies=set(chat_remedies(spec).values())
    def context(s):
        if cache[0] is s:return cache[1]
        D=s.D;_,opened,_=e.protocol.inspect(D);v=e.semantics(s.M.q)
        understood={c for c in opened if v[s.M.und[c]]>=spec.threshold}
        covered={m.topic for m in D if m.kind==Kind.PRESENT and e.claims((m,))==spec.topic(m.topic).target_claims}
        asked=Counter((m.topic,m.utterance) for m in D if m.kind==Kind.CHECK)
        retries={}
        for i in range(len(D)-1):
            q,a=D[i:i+2]
            if q.kind==Kind.CHECK and a.kind==Kind.ANSWER and q.topic in opened and asked[q.topic,q.utterance]<2:
                if any(o.kind==ObservationType.NEGATIVE and o.topic==q.topic and o.time==i+2 for o in s.M.obs):
                    retries[q.topic]=q.utterance
        remaining={}
        for c in opened:
            bank=spec.topic(c).assessments
            passes=2 if strategy=='fixed_threshold' else 1
            remaining[c]=next((a.question for j in range(passes) for a in bank if asked[c,a.question]<=j),None)
        cache[:]=[s,(opened,understood,covered,retries,remaining)]
        return cache[1]
    def tie(s,m):
        opened,understood,covered,retries,remaining=context(s)
        pending=e.protocol.pending_request(s.D)
        complete=m.kind==Kind.PRESENT and m.utterance not in remedies and e.claims((m,))==spec.topic(m.topic).target_claims
        if complete and m.topic==pending:return (0,tie0(s,m))
        if m.kind==Kind.COMPUTE and any(m.operation in spec.topic(c).operations and not spec.results[m.operation]<=s.K for c in opened):
            return (1,tie0(s,m))
        if strategy=='adaptive_no_remedy' and m.kind==Kind.CHECK and m.topic in retries and retries[m.topic]==m.utterance:
            return (2,tie0(s,m))
        if m.kind==Kind.CLOSE and m.topic in understood&covered and (len(opened)>1 or e.criterion.goal(s)):
            return (3,tie0(s,m) if strategy=='adaptive_no_remedy' else m.key())
        if m.kind==Kind.CHECK and m.topic in (opened-understood)&covered and remaining[m.topic]==m.utterance:
            return (4,tie0(s,m) if strategy=='adaptive_no_remedy' else m.key())
        if complete and m.topic in opened-covered:return (6,tie0(s,m))
        if m.kind==Kind.CLARIFY and m.topic in opened and m.utterance==(CHAT_REVIEW if opened-understood else CHAT_FOLLOWUP):
            if strategy=='fixed_threshold':return (7,m.key())
            return (7,(m.topic not in opened-understood if opened-understood else False,m.topic!=s.D[-1].topic,m.key()))
        return (100,tie0(s,m))
    e.strategy.tie_break=tie

def compare(cfg):
    trial=Trial(cfg.topics,cfg.bank,'positive','adaptive','pen_nep',str(cfg.threshold),cfg.budget)
    spec=make_spec(trial)
    weights={ObservationType.REQUEST:'4/5',ObservationType.POSITIVE:cfg.weight_positive,ObservationType.NEGATIVE:cfg.weight_negative,ObservationType.DEMONSTRATE:'3/5'}
    e,_,_=build_scenario(spec,condition='full',budget=cfg.budget,observation_model=cfg.dependency_profile,weights=weights)
    base=e.criterion;tie0=e.strategy.tie_break
    configure_chat(e,spec)
    if cfg.strategy=='fixed_twice':fixed_strategy(e,spec,base,2)
    elif cfg.strategy!='adaptive':install_control(e,spec,base,tie0,cfg.strategy)
    while e.outcome.status==Status.RUNNING:
        if wants_user(e,spec):
            if e.state.D and e.state.D[-1].kind==Kind.CHECK:
                last=e.state.D[-1];i=spec.topic_ids.index(last.topic)
                j=sum(m.kind==Kind.ANSWER and m.topic==last.topic for m in e.state.D)
                m=Move(Agent.UA,Kind.ANSWER,last.topic,{'positive':'Yes.','negative':'No.','unclassified':'I am unsure.'}[grade(cfg,i,j)])
            else:m=user_move(e,spec,trial)
            if m is None:e.abort()
            else:e.advance_user(m)
        else:e.advance_explainer()
    require(audit_trace(e),'Full original-engine audit failed')
    qm,q=simulate(cfg,True)
    require(q['moves']==[move_json(m) for m in e.gamma.D],f'Move mismatch {cfg}\n{q["moves"]}\n{[move_json(m) for m in e.gamma.D]}')
    require(q['status']==e.outcome.status.value,f'Status mismatch {cfg}')
    for i,s in enumerate(e.gamma.states):
        v=e.semantics(s.M.q)
        actual={'t':i,'strengths':{k:str(x) for k,x in sorted(v.items())},'active':sorted(s.M.q.arguments),'evidence':sorted(map(str,s.K)),
                'observations':[] if i==0 else [dict(kind=o.kind.value,topic=o.topic,time=o.time) for o in sorted(e.gamma.observations[i-1])]}
        require(q['states'][i]==actual,f'State mismatch at {i}: {cfg}')
    return {'config':cfg.as_dict(),'moves':qm['moves'],'status':qm['status'],'full_audit_and_exact_equivalence':True}

def cases():
    for k,(profile,strategy) in enumerate(product(ABLATION_PROFILES,ABLATION_STRATEGIES)):
        yield Config(1,3,'alternating',strategy,profile,budget=30)
        yield Config(2,2,'stochastic',strategy,profile,probability='3/4',seed=711+k,budget=40)
        yield Config(1,2,'negative_then_positive',strategy,profile,threshold='9/10',budget=24)
