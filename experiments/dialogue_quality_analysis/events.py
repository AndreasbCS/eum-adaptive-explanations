"""Event extraction. Raw trace mode and explicitly restricted prefix mode."""
from collections import Counter
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=16384)
def decode(text):
    from experiments.iris.iris_task_bank import decode_presentation
    return decode_presentation(text)


def requirements(topic, question, target):
    """Existing public_checks requirements, keyed by the exact published prompt.

    This is not a new annotation of presentation prerequisites. Unknown wording
    fails closed so a changed benchmark cannot silently reuse the mapping.
    """
    from experiments.iris.iris_task_bank import FEATURES
    if topic == 'reference':
        mapping = {f'Is the model probability for {target} clear?': ('target','prediction'),
                   'Is the meaning of the training-reference probability clear?': ('baseline','reference_training'),
                   'Is the additive reconstruction of the case probability clear?': ('baseline','additive_rule',*('phi:'+f for f in FEATURES))}
    elif topic == 'counterfactual':
        mapping = {'Is it clear which measurements are changed and which remain fixed?': ('cf_edits',),
                   f'Is the change in the model probability of {target} clear?': ('prediction','cf_probability'),
                   'Is the distinction between a model-input counterfactual and a causal intervention clear?': ('cf_noncausal',)}
    elif topic.startswith('feature_'):
        f = FEATURES[int(topic.split('_')[-1])]
        mapping = {f'Is the direction (sign) of the {f} contribution clear?': ('phi:'+f,),
                   f'Is the magnitude of the {f} contribution clear?': ('phi:'+f,),
                   f'Is the noncausal interpretation of the {f} attribution clear?': ('attribution_noncausal',)}
    else:
        raise ValueError(f'Unknown assessment topic {topic}')
    if question not in mapping:
        raise ValueError(f'Unknown assessment prompt {topic}: {question}')
    return mapping[question]


def raw_events(case, profile, body, base):
    from experiments.iris.iris_task_recipient import KnowledgeRecipient, RecipientParameters
    from experiments.iris.iris_task_evaluation import jsonable
    from experiments.iris.iris_benchmark_user import success_draw
    from adaptive_explanations.core.dialogue import Move,Agent,Kind
    moves=[x['move'] for x in body['trace']]
    snaps=body['snapshots']; feedback={f['t']:f for f in body['feedback']}
    if len(feedback)!=len(body['feedback']):raise ValueError('Duplicate feedback times')
    keys=tuple(profile['key']); target=case['metadata']['target_class_name']
    pool={}
    for txt in case['presentations']:
        for k,v in decode(txt).items():
            if k in pool and pool[k]!=v: raise ValueError('Inconsistent public case bank')
            pool[k]=v
    prior={k:v for k,v in sorted(pool.items()) if success_draw(profile['prior'],keys,'prior',k)}
    if jsonable(prior)!=body['prior_facts']: raise ValueError('Prior knowledge reconstruction mismatch')
    checkmap={(m['topic'],m['utterance']): ('Yes','No',requirements(m['topic'],m['utterance'],target)) for m in moves if m['kind']=='check'}
    user=KnowledgeRecipient(checkmap,keys,RecipientParameters(profile['acquisition'],profile['noise']))
    user.facts.update(prior); disclosed={}; previous_topic={}; previous_item={}; counts=Counter()
    reqs=[]; signals=[]; facts=[]; checks=[]; state_before_check={}
    prior_overlap=prior_conflicts=0
    for i,m in enumerate(moves,1):
        kind=m['kind']; topic=m.get('topic'); utterance=m.get('utterance')
        if m['agent']=='ua' and kind in ('open','ask'):
            # First subsequent non-compute action, excluding later user requests.
            k=next((j for j in range(i+1,len(moves)+1) if moves[j-1]['kind']!='compute'),None)
            n=moves[k-1] if k else {}
            addressed=bool(n.get('agent')=='xa' and n.get('topic')==topic and n.get('kind') in ('present','clarify'))
            fulfilled=bool(k and addressed and snaps[k]['request_fulfilment']>snaps[k-1]['request_fulfilment'])
            counts['request']+=1
            reqs.append(dict(**base,t=i,topic=topic,request_kind=kind,ordinal=counts['request'],
                latency=k-i if addressed else None,addressed=addressed,fulfilled=fulfilled,next_kind=n.get('kind'),next_topic=n.get('topic')))
        elif kind=='present':
            counts['present']+=1; f=decode(utterance); before=set(user.facts)
            po=set(f)&set(prior); ho=set(f)&set(disclosed)
            pc=sum(f[k]!=prior[k] for k in po); hc=sum(f[k]!=disclosed[k] for k in ho)
            prior_overlap+=len(po);prior_conflicts+=pc
            if prior_overlap!=snaps[i]['prior_overlap'] or prior_conflicts!=snaps[i]['prior_conflicts']:
                raise ValueError('Prior agreement counter mismatch')
            user.present(utterance); acquired=set(user.facts)-before
            facts.append(dict(**base,t=i,topic=topic,ordinal=counts['present'],fact_count=len(f),
                prior_overlap=len(po),prior_conflicts=pc,history_overlap=len(ho),history_conflicts=hc,
                known_before=len(set(f)&before),missing_before=len(set(f)-before),acquired=len(acquired),
                new_to_dialogue=len(set(f)-set(disclosed)),
                topic_score_before=snaps[i-1]['topic_scores'][topic],topic_score_after=snaps[i]['topic_scores'][topic],
                repeated=int(snaps[i]['repeat_presentations']>snaps[i-1]['repeat_presentations']),
                unneeded=int(snaps[i]['unneeded_presentations']>snaps[i-1]['unneeded_presentations'])))
            disclosed.update(f)
        elif kind=='check':
            counts['check']+=1; r=set(checkmap[(topic,utterance)][2]); known=set(user.facts); exposed=set(prior)|set(disclosed)
            checks.append(dict(**base,t=i,topic=topic,question=utterance,ordinal=counts['check'],required=len(r),
                grounded=len(r&exposed),retained=len(r&known),fully_grounded=int(r<=exposed),fully_retained=int(r<=known),
                prior_only=len((r&set(prior))-set(disclosed))))
            state_before_check[i]=(topic,utterance)
        elif kind=='answer':
            f=feedback.get(i); prev=state_before_check.get(i-1)
            if f is None or prev!=(topic,f['question']): raise ValueError('Unlinked CHECK/ANSWER')
            _,positive=user.answer(Move(Agent.XA,Kind.CHECK,topic,f['question']))
            if bool(f['would_be_positive'])!=positive: raise ValueError('Feedback replay mismatch')
            observations=body['trace'][i-1]['observations']
            sig='positive' if positive else 'negative'
            if body['condition']=='withheld':
                if observations: raise ValueError('Unexpected withheld observation')
                continue
            if not any(o['kind']==sig and o['topic']==topic and o['time']==i for o in observations):
                raise ValueError('Unlinked observation')
            # Response window ends at next user move or same-topic closure.
            # Compute moves are retained in counting latency, not treated as content.
            direct=None; first=None; other_before=False; next_check=None
            for j in range(i+1,len(moves)+1):
                n=moves[j-1]; nk=n['kind']; nt=n.get('topic')
                if n['agent']=='ua':break
                if nk=='compute':continue
                if direct is None:direct=n
                if nk=='close' and nt==topic:break
                if nk=='check':
                    next_check=nt;break
                if nk in ('present','clarify'):
                    if nt==topic:
                        first=j;break
                    other_before=True
            n=direct or {}
            direct_same=bool(n.get('topic')==topic and n.get('kind') in ('present','clarify'))
            direct_present=bool(n.get('topic')==topic and n.get('kind')=='present')
            item=(topic,f['question']);pt=previous_topic.get(topic);pi=previous_item.get(item)
            previous_topic[topic]=previous_item[item]=sig
            signals.append(dict(**base,t=i,topic=topic,question=f['question'],signal=sig,
                previous_topic_signal=pt,previous_item_signal=pi,topic_reversal=bool(pt and pt!=sig),item_reversal=bool(pi and pi!=sig),
                direct_same_topic_explanation=direct_same,direct_same_topic_presentation=direct_present,
                immediate_presentation=bool(i<len(moves) and moves[i]['kind']=='present' and moves[i].get('topic')==topic),
                repair_latency=first-i if first is not None else None,other_topic_before_repair=other_before,
                next_kind=n.get('kind'),next_topic=n.get('topic'),next_check_topic=next_check,
                score_before=snaps[i]['topic_scores'][topic],score_after_immediate=(snaps[i+1]['topic_scores'][topic] if i<len(moves) else snaps[i]['topic_scores'][topic])))
    if len(reqs)!=len(profile['requested'])+int(profile['revisit'] is not None):
        # An interrupted/aborted trial may not deliver all planned requests; keep missing separately.
        if snaps[-1]['request_fulfilment']>=1:raise ValueError('Missing recorded requests')
    if counts['present']!=snaps[-1]['present_effort'] or counts['check']!=snaps[-1]['check_effort']:
        raise ValueError('Move count mismatch')
    return reqs, signals, facts, checks


def prefix_events(x, base):
    """Only infer events supported by the CSV. No move labels/utterances available."""
    t=x.t.to_numpy(); f=x.request_fulfilment.to_numpy();p=x.present_effort.to_numpy();
    if not np.array_equal(t,np.arange(len(t))):raise ValueError('Noncontiguous prefixes')
    nreq=int(x.requested_topics.iloc[0]+x.revisit.iloc[0]);positions=np.flatnonzero(np.diff(f,prepend=0)>1e-8)
    reqs=[];signals=[];facts=[]
    # The pinned scheduling code issues each new request one step after prior fulfilled
    # PRESENT. Only reconstruct complete satisfaction schedules; otherwise raw trace needed.
    if len(positions)==nreq and abs(f[-1]-1)<1e-9:
        start=np.r_[1,t[positions[:-1]]+1]
        if np.any(t[positions]-start<1):raise ValueError('Invalid reconstructed request latency')
        reqs=[dict(**base,t=int(s),ordinal=j+1,latency=int(t[k]-s),addressed=True,fulfilled=True) for j,(s,k) in enumerate(zip(start,positions))]
    for j in np.flatnonzero(np.diff(p,prepend=0)>0):
        if j==0:raise ValueError('PRESENT before initial state')
        facts.append(dict(**base,t=int(t[j]),ordinal=int(p[j]),prior_overlap=int(x.prior_overlap.iloc[j]-x.prior_overlap.iloc[j-1]),
             prior_conflicts=int(x.prior_conflicts.iloc[j]-x.prior_conflicts.iloc[j-1]),
             repeated=int(x.repeat_presentations.iloc[j]>x.repeat_presentations.iloc[j-1]),
             unneeded=int(x.unneeded_presentations.iloc[j]>x.unneeded_presentations.iloc[j-1])))
    if base['condition']!='informative' or int(x.requested_topics.iloc[0])!=1:return reqs,signals,facts,[]
    fp=x.feedback_positive.to_numpy();fn=x.feedback_negative.to_numpy();ch=x.check_effort.to_numpy();q=x.context_utility.to_numpy()
    previous=None
    for j in np.flatnonzero(np.diff(fp+fn,prepend=0)>0):
        sig='positive' if fp[j]>fp[j-1] else 'negative'
        immediate=bool(j+1<len(p) and p[j+1]>p[j]);lat=None
        # First presentation prior to next check. Exact window cannot identify UA/CLARIFY/CLOSE
        # without the trace; store separately, never call this the raw repair metric.
        for k in range(j+1,len(t)):
            if ch[k]>ch[j]:break
            if p[k]>p[j]:lat=k-j;break
        signals.append(dict(**base,t=int(t[j]),signal=sig,previous_topic_signal=previous,
            topic_reversal=bool(previous and previous!=sig),immediate_presentation=immediate,
            presentation_latency=lat,score_before=q[j],score_after_immediate=q[j+1] if j+1<len(q) else q[j]))
        previous=sig
    return reqs,signals,facts,[]
