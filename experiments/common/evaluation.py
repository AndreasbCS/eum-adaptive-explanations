"""Small evaluation utilities for future human-coded datasets; no fabricated data."""
from collections import Counter
from random import Random
import json
from pathlib import Path


def set_metrics(pairs):
    """Micro P/R/F1, exact-set match. Undefined ratios are None, not zero."""
    tp=fp=fn=exact=n=0
    for gold,pred in pairs:
        gold,pred=set(gold),set(pred);n+=1
        tp+=len(gold&pred);fp+=len(pred-gold);fn+=len(gold-pred);exact+=gold==pred
    div=lambda a,b:a/b if b else None
    return {'n':n,'tp':tp,'fp':fp,'fn':fn,'precision':div(tp,tp+fp),'recall':div(tp,tp+fn),'f1':div(2*tp,2*tp+fp+fn),'exact_match':div(exact,n)}


def observation_report(records):
    """Each record has independently adjudicated gold/predicted triples.
    Abstentions are explicit: they produce an empty prediction and are also counted.
    """
    records=list(records)
    def parse(r,k): return {tuple(o) for o in r[k]}
    pairs=[(parse(r,'gold'),parse(r,'predicted')) for r in records]
    result=set_metrics(pairs)
    result['abstentions']=sum(bool(r.get('abstained')) for r in records)
    types=('request','positive','negative','demonstrate')
    result['by_type']={k:set_metrics([({o for o in a if o[0]==k},{o for o in b if o[0]==k}) for a,b in pairs]) for k in types}
    return result


def blocked_assignment(participant_ids,seed,conditions=('fixed','eum','quality','full')):
    """Reproducible balanced blocks of size number of conditions. Use externally
    pseudonymized IDs and conceal the assignment from participants.
    """
    ids=list(participant_ids)
    if len(set(ids))!=len(ids) or not conditions or len(set(conditions))!=len(conditions): raise ValueError('IDs and conditions must be unique')
    rng=Random(seed); assignments={}
    for i in range(0,len(ids),len(conditions)):
        block=list(conditions);rng.shuffle(block)
        assignments.update(zip(ids[i:i+len(block)],block))
    return assignments
