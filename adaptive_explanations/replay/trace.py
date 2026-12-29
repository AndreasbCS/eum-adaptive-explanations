"""Export formal trajectories with explicit provenance and failure status."""
import json
from adaptive_explanations.language.grounding import move_json
from adaptive_explanations.core.dialogue import Agent, PROTOCOL_VERSION
from adaptive_explanations.core.eum import profile_dependencies

def export(engine,data=None,condition=None,grounding_records=()):
    G=engine.global_eum
    def observation(o): return {'kind':o.kind.value,'topic':o.topic,'time':o.time}
    def model(s):
        q=s.M.q
        return {'active':sorted(q.arguments),'attacks':sorted(q.attacks),'supports':sorted(q.supports),
                'base':{a:str(v) for a,v in sorted(q.base.items())},'strengths':{a:str(v) for a,v in sorted(engine.semantics(q).items())},
                'evidence':sorted(map(str,s.K))}
    def decision(i,m):
        if m.agent!=Agent.XA: return None
        before=engine.gamma.states[i]
        eligible=engine.strategy.eligible_moves(before)
        maximal=engine.strategy.maximal(before,eligible)
        return {'eligible_count':len(eligible),'maximal_count':len(maximal),'selected_maximal':m in maximal}
    record = {'condition':condition or engine.criterion.name,'budget':engine.budget,
            'semantics':engine.semantics.__name__,'vocabulary':sorted(engine.vocab.utterances),'evidence_universe':sorted(map(str,engine.vocab.evidence)),'model_metadata':data.metadata if data else None,
            'result_function':{op:sorted(map(str,s)) for op,s in engine.vocab.results.items()},
            'global':{'topics':sorted(G.topics),'times':sorted(G.times),'arguments':sorted(G.q.arguments),
                      'attacks':sorted(G.q.attacks),'supports':sorted(G.q.supports),'base':{a:str(v) for a,v in sorted(G.q.base.items())},
                      'know':dict(G.know),'und':dict(G.und),'need':dict(G.need),'obs':[dict(observation(o),argument=a) for o,a in sorted(G.obs.items())]},
            'initial':model(engine.gamma.states[0]),
            'turns':[{'t':i+1,'move':move_json(m),'strategy_decision':decision(i,m),'observations':[observation(o) for o in sorted(engine.gamma.observations[i])],
                      'claims':sorted(map(str,engine.claims(engine.gamma.states[i+1].D))) if m.kind.value=='present' else [],
                      **model(engine.gamma.states[i+1])} for i,m in enumerate(engine.gamma.D)],
            'outcome':{'status':engine.outcome.status.value,'goal':engine.outcome.goal,'verification':dict(engine.outcome.verification)},
            'grounding_records':list(grounding_records)}
    record['dialogue_protocol'] = PROTOCOL_VERSION
    record['operation_mapping'] = {c:sorted(ops) for c,ops in engine.vocab.ops.items()}
    record['trace_schema_version'] = 3
    record['observation_model'] = G.dependency_profile
    record['dependency_validation'] = {
        'profile': G.dependency_profile,
        'required_dependencies': list(profile_dependencies(G.dependency_profile)),
        'profile_valid': G.conforms_to_profile(),
        'normative_global_eum': G.is_eum(),
        'missing_profile_dependencies': {d:sorted(edges) for d,edges in G.missing_dependencies(G.dependency_profile).items()},
        'missing_normative_counts': {d:len(edges) for d,edges in G.missing_dependencies().items()},
        'unexpected_temporal_counts': {d:len(edges) for d,edges in G.unexpected_temporal_dependencies().items()},
        'all_induced_states_conform': all(s.M.conforms_to_profile() for s in engine.gamma.states),
    }
    if hasattr(engine, 'chat_policy'):
        record['interface_policy'] = engine.chat_policy
    return record


def write_trace(path,engine,data=None,**kwargs):
    with open(path,'w',encoding='utf-8') as f: json.dump(export(engine,data,**kwargs),f,indent=2,ensure_ascii=False)


def replay_controlled_trace(record):
    """Replay the deterministic scenario and compare its full canonical serialized trace.
    Only the declared default task/weights and recorded reference/QBAF-Py + XAI backend
    choices are supported; live LLM transformations require a recorded-table replay.
    """
    from adaptive_explanations.scenarios.factory import make_scenario
    from adaptive_explanations.core.engine import Status,audit_trace
    from adaptive_explanations.core.dialogue import Agent
    if record.get('dialogue_protocol') != PROTOCOL_VERSION:
        raise ValueError('Trace uses a different dialogue protocol; replay with its original project version.')
    if record.get('grounding_records') or record.get('interface_policy'):
        raise ValueError('Replay supports controlled scripted traces only')
    if record.get('trace_schema_version') in (None,2):
        from adaptive_explanations.replay.terminology import migrate_trace
        record = migrate_trace(record)
    e,data,_=make_scenario('manuscript' if record['condition']=='completeness' else record['condition'],record['budget'],
        record['model_metadata']['xai_backend'],
        'reference' if record['semantics']=='dfquad' else 'qbaf-py',
        observation_model=record.get('observation_model','minimal'))
    for t in record['turns']:
        if t['move']['agent']=='ua':
            matches=[m for m in e.legal_user_moves() if move_json(m)==t['move']]
            if len(matches)!=1: raise ValueError('Recorded user move is invalid or ambiguous')
            e.advance_user(matches[0])
        else:
            selected=e.advance_explainer()
            if selected is None or move_json(selected)!=t['move']: raise ValueError('Recorded explainer move differs from pi')
    if record['outcome']['status']=='aborted' and e.outcome.status==Status.RUNNING: e.abort()
    if record['outcome']['status']=='undefined_strategy' and e.outcome.status==Status.RUNNING: e.advance_explainer()
    audit_trace(e)
    reconstructed=json.loads(json.dumps(export(e,data),ensure_ascii=False))
    # Older deterministic traces predate explicit validation metadata and in the
    # original baseline omitted the observation model. Reconstruct their exact
    # original schema; compare every field they actually carried.
    if 'trace_schema_version' not in record and 'dependency_validation' not in record:
        reconstructed.pop('trace_schema_version',None)
        reconstructed.pop('dependency_validation',None)
        if 'observation_model' not in record:
            reconstructed.pop('observation_model',None)
    if reconstructed!=record: raise ValueError('Trace differs from reconstructed formal system or provenance')
    return True
