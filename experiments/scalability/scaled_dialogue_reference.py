"""Small, exhaustive original-engine equivalence checks for the scoped quotient."""
from dataclasses import replace
from experiments.scalability.scaled_dialogue import Config, simulate, grade
from experiments.diagnostics.dialogue_evaluation import Trial, make_spec, fixed_strategy, wants_user, user_move
from adaptive_explanations.scenarios.factory import build_scenario, configure_chat
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.core.dialogue import Kind, Agent, Move
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.language.grounding import move_json
from experiments.common.experiment_metrics import collect_metrics
from experiments.diagnostics.eum_structure import require

def compare(cfg):
    trial=Trial(cfg.topics,cfg.bank,'positive' if cfg.user_profile=='stochastic' else cfg.user_profile,cfg.strategy,cfg.dependency_profile,str(cfg.threshold),cfg.budget)
    spec=make_spec(trial)
    weights={ObservationType.REQUEST:'4/5',ObservationType.POSITIVE:cfg.weight_positive,ObservationType.NEGATIVE:cfg.weight_negative,ObservationType.DEMONSTRATE:'3/5'}
    e,_,_=build_scenario(spec,condition='full',budget=cfg.budget,observation_model=cfg.dependency_profile,weights=weights)
    base=e.criterion
    configure_chat(e,spec)
    if cfg.strategy!='adaptive':fixed_strategy(e,spec,base,1 if cfg.strategy=='fixed_once' else 2)
    while e.outcome.status==Status.RUNNING:
        if wants_user(e,spec):
            if e.state.D and e.state.D[-1].kind==Kind.CHECK:
                last=e.state.D[-1];i=spec.topic_ids.index(last.topic)
                j=sum(m.kind==Kind.ANSWER and m.topic==last.topic for m in e.state.D)
                g=grade(cfg,i,j)
                m=Move(Agent.UA,Kind.ANSWER,last.topic,{'positive':'Yes.','negative':'No.','unclassified':'I am unsure.'}[g])
            else:m=user_move(e,spec,trial)
            if m is None:e.abort()
            else:e.advance_user(m)
        else:e.advance_explainer()
    require(audit_trace(e),'Exhaustive audit failed')
    qm,q=simulate(cfg,True)
    require(q['moves']==[move_json(m) for m in e.gamma.D],f'Move mismatch: {cfg}')
    require(q['status']==e.outcome.status.value,f'Status mismatch: {cfg}')
    for i,s in enumerate(e.gamma.states):
        v=e.semantics(s.M.q)
        actual={'t':i,'strengths':{k:str(x) for k,x in sorted(v.items())},'active':sorted(s.M.q.arguments),'evidence':sorted(map(str,s.K)),
                'observations':[] if i==0 else [dict(kind=o.kind.value,topic=o.topic,time=o.time) for o in sorted(e.gamma.observations[i-1])]}
        require(q['states'][i]==actual,f'State mismatch at {i}: {cfg}')
    m=collect_metrics(e,spec)
    for a,b in [('moves','moves'),('checks','check_moves'),('remedies','remedial_presentations'),('positive','positive_observations'),('negative','negative_observations'),('unclassified','unclassified_answers'),('repeat_checks','repeat_checks')]:
        require(qm[a]==m[b],f'Metric mismatch: {a}')
    return {'config':cfg.as_dict(),'moves':qm['moves'],'status':qm['status'],'full_audit_and_exact_equivalence':True}

def cases():
    from itertools import product
    rows=[]
    for i,(strategy,profile) in enumerate(product(('adaptive','fixed_once','fixed_twice'),('minimal','pen_nep'))):
        rows.extend([
            Config(2,2,'stochastic',strategy,profile,threshold='4/5',probability='13/20',seed=i+17,budget=40),
            Config(1,3,'negative_then_positive',strategy,profile,threshold='9/10',weight_positive='4/5',weight_negative='2/5',budget=32),
            Config(1,2,'uncertain_then_positive',strategy,profile,threshold='7/10',weight_positive='1/2',budget=8),
        ])
    # Check more than one topic at a budget interrupting the immediate request.
    rows.extend([Config(3,2,'positive',s,'pen_nep',budget=6) for s in ('adaptive','fixed_once','fixed_twice')])
    return rows

def verify(pilot_path=None):
    results=[compare(cfg) for cfg in cases()]
    n=0
    if pilot_path:
        import json
        with open(pilot_path,encoding='utf-8') as file:
            for line in file:
                record=json.loads(line);_,trace=simulate(Config(**record['trial']),True)
                require(trace['moves']==record['moves'] and trace['states']==record['states'] and trace['status']==record['metrics']['status'],'Prior pilot mismatch')
                n+=1
    return {'fresh_reference_checks':results,'fresh_reference_count':len(results),'previous_pilot_records_compared':n,
            'scope':'Exact equality of all moves, every active argument/strength, evidence, observations and outcome; fresh runs additionally audit the original exhaustive engine.'}
