"""Dense matched 2×2 dependency and strategy-control study.

Composition is confined to the independent, binary, front-loaded generated
fixture. Each local history is an actual audited formal dialogue; large
vectors evaluate the exact success composition, not full dialogue runs.
"""
from __future__ import annotations
from adaptive_explanations.compatibility.sources import source_path
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import platform
import random
import sys
from time import perf_counter

import numpy as np
from experiments.scalability.scaled_dialogue import Config, simulate, scores, _uniform, ABLATION_PROFILES as PROFILES, ABLATION_STRATEGIES as STRATEGIES
from experiments.diagnostics.eum_structure import ROOT, require, write_csv, write_json
from experiments.scalability.scaled_dialogue_plots import wilson
from experiments.ablation.dialogue_ablation_reference import compare, cases

PLAN=ROOT/'configs/experiments/dialogue_ablations.json'
SCOPE=('Exact composition for independent generated topics only, exogenous binary grades, fixed weights, one shared consistent operation. '
       'Matched seeds are synthetic response processes, not people; bands are pointwise Monte Carlo uncertainty or explicitly labelled IQR. '
       'Dependency profiles other than pen_nep are experimental non-normative ablations. Success composition is empirically checked against actual multi-topic dialogues. '
       'No claim of general engine equivalence, actual learning, or causal effect of remedial text.')

CONTRASTS=(
    ('PEN | NEP off','pen','minimal'),
    ('PEN | NEP on','pen_nep','nep'),
    ('NEP | PEN off','nep','minimal'),
    ('NEP | PEN on','pen_nep','pen'),
)
STRATEGY_CONTRASTS=(
    ('Early stopping','fixed_threshold','fixed_twice'),
    ('Targeted allocation','adaptive_no_remedy','fixed_threshold'),
    ('Remedial presentation','adaptive','adaptive_no_remedy'),
)

def normalize(raw):
    p=dict(raw);require(set(p)=={'schema_version','probability_denominator','replicates','thresholds','bank','topics','scale_max_topics','scale_probability','runtime_repetitions','reference_samples_per_condition'} and p['schema_version']==1,'Unknown or missing plan field')
    require(type(p['replicates']) is int and 100<=p['replicates']<=20000,'Require 100..20000 seeds')
    require(type(p['probability_denominator']) is int and 2<=p['probability_denominator']<=1000,'Require 2..1000 grid intervals')
    require(type(p['bank']) is int and 1<=p['bank']<=4,'Bank guard')
    require(type(p['topics']) is int and 1<=p['topics']<=p['scale_max_topics']<=100,'Topic guard')
    require(type(p['runtime_repetitions']) is int and 3<=p['runtime_repetitions']<=30,'Timing repeat guard')
    require(type(p['reference_samples_per_condition']) is int and 1<=p['reference_samples_per_condition']<=512,'Reference sample guard')
    p['thresholds']=sorted({str(Fraction(t)) for t in p['thresholds']},key=Fraction)
    require(p['thresholds'] and all(Fraction(13,25)<Fraction(t)<=1 for t in p['thresholds']),'Threshold above initial U=13/25 required')
    p['scale_probability']=str(Fraction(p['scale_probability']));require(0<=Fraction(p['scale_probability'])<=1,'Invalid scale probability')
    require(p['replicates']*p['scale_max_topics']*2*p['bank']<=16_000_000,'Limit uniform matrix memory')
    return p

def history(mask,h):
    return tuple('positive' if mask>>j&1 else 'negative' for j in range(h))

def local_tables(p):
    rows=[];tables={};b=p['bank'];h=2*b;size=1<<h
    for theta,d,s in product(p['thresholds'],PROFILES,STRATEGIES):
        ok=np.zeros(size,dtype=bool);cap=np.zeros(size,dtype=bool);moves=np.zeros(size,dtype=np.int16);checks=np.zeros(size,dtype=np.int16);remedies=np.zeros(size,dtype=np.int16)
        cfg=Config(1,b,'stochastic',s,d,threshold=theta)
        for mask in range(size):
            seq=history(mask,h)
            r=simulate(cfg,response=lambda _,i,j:seq[j])
            ok[mask]=r['success'];cap[mask]=r['capacity_feasible'];moves[mask]=r['moves'];checks[mask]=r['checks'];remedies[mask]=r['remedies']
            if s=='fixed_threshold':require(r['success']==r['capacity_feasible'],'Fixed threshold did not witness conditional capacity')
            rows.append({'threshold':theta,'profile':d,'strategy':s,'mask':mask,'history':''.join('P' if g=='positive' else 'N' for g in seq),'positive_count':mask.bit_count(),**r})
        tables[theta,d,s]={'ok':ok,'cap':cap,'moves':moves,'checks':checks,'remedies':remedies}
    # Negative control: in an exogenous response-indexed fixture, a remedial
    # PRESENT does not change grade, EUM or per-topic success; it costs a move.
    for theta,d in product(p['thresholds'],PROFILES):
        a=tables[theta,d,'adaptive'];b_=tables[theta,d,'adaptive_no_remedy']
        require(np.array_equal(a['ok'],b_['ok']) and np.array_equal(a['checks'],b_['checks']),'Remediation negative control changed exogenous outcomes')
        require(np.array_equal(a['moves']-b_['moves'],a['remedies']),'Incorrect cost of remedial presentations')
    return rows,tables

def uniforms(n,c,h):
    # Same SHA-256 counter key as the prior scaled study, but populate a dense
    # matrix once, without the large LRU cache. Reusing seeds pairs all cells.
    a=np.fromiter((int.from_bytes(sha256(f'generated_user_v1:{seed}:{i}:{j}'.encode()).digest()[:8],'big')
                   for seed in range(n) for i in range(c) for j in range(h)),dtype=np.uint64,count=n*c*h).reshape(n,c,h)
    for seed,i,j in [(0,0,0),(n-1,c-1,h-1),(n//2,c//2,h//2)]:
        require(int(a[seed,i,j])==_uniform(seed,i,j),'Counter RNG mismatch')
    return a

def masks(u,p):
    p=Fraction(p);cut=(p.numerator*2**64+p.denominator-1)//p.denominator
    if cut==2**64:return np.full(u.shape[:2],(1<<u.shape[-1])-1,dtype=np.uint16)
    return ((u<np.uint64(cut))*(1<<np.arange(u.shape[-1],dtype=np.uint16))).sum(axis=-1,dtype=np.uint16)

def compose(t,ms):
    ok=t['ok'][ms].all(axis=1);cap=t['cap'][ms].all(axis=1)
    # A successful dialogue shares one COMPUTE, and each local successful
    # dialogue includes that same COMPUTE. No CLARIFY or abort on these paths.
    moves=1+(t['moves'][ms].astype(np.int32)-1).sum(axis=1)
    checks=t['checks'][ms].sum(axis=1)
    remedies=t['remedies'][ms].sum(axis=1)
    return ok,cap,moves,checks,remedies

def validate_composition(p,tables,u):
    rng=random.Random(582126);rows=[];n=p['replicates'];h=2*p['bank']
    for (theta,d,s),table in tables.items():
        for i in range(p['reference_samples_per_condition']):
            c=(1,2,min(5,p['scale_max_topics']),min(10,p['scale_max_topics']))[i%4]
            c=min(c,p['scale_max_topics']);pr=Fraction(rng.randrange(201),200);seed=rng.randrange(n)
            cfg=Config(c,p['bank'],'stochastic',s,d,threshold=theta,probability=pr,seed=seed)
            expected=compose(table,masks(u[seed:seed+1,:c],pr))
            actual=simulate(cfg)
            require(bool(expected[0][0])==actual['success'] and bool(expected[1][0])==actual['capacity_feasible'],f'Composition mismatch: {cfg}')
            if actual['success']:require(int(expected[2][0])==actual['moves'] and int(expected[3][0])==actual['checks'] and int(expected[4][0])==actual['remedies'],f'Success cost mismatch {cfg}')
            rows.append({'config':cfg.as_dict(),'success':actual['success'],'capacity_feasible':actual['capacity_feasible'],'actual_moves':actual['moves'],'trace_sha256':actual['trace_sha256'],'exact_composition_agreement':True})
    return rows

def probability_weights(h,p):
    p=float(p);k=np.array([i.bit_count() for i in range(1<<h)])
    return p**k*(1-p)**(h-k)

def interval(k,n):
    l,r=wilson(int(k),int(n));return (0.0 if k==0 else l,1.0 if k==n else r)

def qstats(x):
    if not len(x):return None,None,None
    return tuple(float(v) for v in np.quantile(x,[.5,.25,.75]))

def summarize(ok,cap,moves,checks,remedies,exact):
    n=len(ok);k=int(ok.sum());lo,hi=interval(k,n);med,q1,q3=qstats(moves[ok])
    return {'n':n,'successes':k,'rate':k/n,'ci_low':lo,'ci_high':hi,'exact_rate':float(exact),'capacity_excluded':int((~cap).sum()),
            'feasible_unwitnessed':int((cap&~ok).sum()),'median_moves_success':med,'q25_moves_success':q1,'q75_moves_success':q3,
            'mean_checks_success':float(checks[ok].mean()) if k else None,'mean_remedies_success':float(remedies[ok].mean()) if k else None}

def contrast(a,b):
    x,_,am,*_=a;y,_,bm,*_=b;n=len(x);ao=int((x&~y).sum());bo=int((~x&y).sum());both=x&y
    al,ah=wilson(ao,n,2.241402727604947);bl,bh=wilson(bo,n,2.241402727604947)
    md,q1,q3=qstats(am[both]-bm[both])
    return {'n':n,'a_only':ao,'b_only':bo,'both_success':int(both.sum()),'neither':int((~x&~y).sum()),'difference':(ao-bo)/n,
            'ci_low':max(-1,al-bh),'ci_high':min(1,ah-bl),'median_move_difference':md,'q25':q1,'q75':q3}

def reversals(p):
    b=p['bank'];size=1<<(2*b);result={}
    # Forced complete sequence, irrespective of stopping: within-topic diagnostic.
    for theta,d in product(p['thresholds'],PROFILES):
        recover=np.zeros(size,dtype=bool);loss=np.zeros(size,dtype=bool)
        for mask in range(size):
            seq=history(mask,2*b);v=[scores(d,Fraction(3,5),Fraction(3,5),True,seq[:j])[1] for j in range(2*b+1)];th=Fraction(theta)
            for j,g in enumerate(seq):
                if g=='positive' and 'negative' in seq[:j] and v[j]<th<=v[j+1]:recover[mask]=True
                if g=='negative' and 'positive' in seq[:j] and v[j]>=th>v[j+1]:loss[mask]=True
        result[theta,d]=(recover,loss)
    return result

def sweep(p,tables,u):
    summary=[];contrasts=[];diagnostics=[];scale=[];h=2*p['bank'];c=p['topics'];n=p['replicates'];diag=reversals(p);maxerr=0.
    for j in range(p['probability_denominator']+1):
        pr=Fraction(j,p['probability_denominator']);ms=masks(u[:,:c],pr);weights=probability_weights(h,pr)
        values={}
        for (theta,d,s),t in tables.items():
            val=compose(t,ms);values[theta,d,s]=val;exact=float(weights@t['ok'])**c
            row={'probability':float(pr),'threshold':theta,'profile':d,'strategy':s,**summarize(*val,exact)}
            maxerr=max(maxerr,abs(row['rate']-exact));summary.append(row)
        for theta,s in product(p['thresholds'],STRATEGIES):
            for name,a,b in CONTRASTS:
                contrasts.append({'family':'dependency','probability':float(pr),'threshold':theta,'context':s,'contrast':name,'a':a,'b':b,**contrast(values[theta,a,s],values[theta,b,s])})
        for theta,d in product(p['thresholds'],PROFILES):
            for name,a,b in STRATEGY_CONTRASTS:
                contrasts.append({'family':'strategy','probability':float(pr),'threshold':theta,'context':d,'contrast':name,'a':a,'b':b,**contrast(values[theta,d,a],values[theta,d,b])})
            for name,events in zip(('recovery_after_negative','loss_after_positive'),diag[theta,d]):
                k=int(events[ms[:,0]].sum());lo,hi=interval(k,n)
                diagnostics.append({'probability':float(pr),'threshold':theta,'profile':d,'event':name,'n':n,'count':k,'rate':k/n,'ci_low':lo,'ci_high':hi,'exact_rate':float(weights@events)})
        if j%25==0:print(f'Probability grid {j}/{p["probability_denominator"]}',flush=True)
    pr=Fraction(p['scale_probability']);ms=masks(u,pr);weights=probability_weights(h,pr)
    for (theta,d,s),t in tables.items():
        prefix=np.logical_and.accumulate(t['ok'][ms],axis=1);local=float(weights@t['ok'])
        for c,k in enumerate(prefix.sum(axis=0),1):
            lo,hi=interval(k,n);scale.append({'topics':c,'probability':float(pr),'threshold':theta,'profile':d,'strategy':s,'n':n,'successes':int(k),'rate':int(k)/n,'ci_low':lo,'ci_high':hi,'exact_rate':local**c})
    return summary,contrasts,diagnostics,scale,maxerr

def sha(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def run(p,out):
    p=normalize(p);out.mkdir(parents=True,exist_ok=False);write_json(out/'plan.json',p);start=perf_counter()
    refs=[]
    for cfg in cases():refs.append(compare(cfg))
    write_json(out/'exhaustive_reference.json',refs);print(f'{len(refs)} original-engine full audits passed',flush=True)
    rows,tables=local_tables(p);write_csv(out/'local_histories.csv',rows);print(f'{len(rows)} exact local history dialogues',flush=True)
    u=uniforms(p['replicates'],p['scale_max_topics'],2*p['bank'])
    composition=validate_composition(p,tables,u);write_json(out/'composition_validation.json',composition)
    print(f'{len(composition)} complete multi-topic re-executions matched composition',flush=True)
    st,contr,diag,scale,error=sweep(p,tables,u)
    for name,value in [('probability_summary.csv',st),('paired_contrasts.csv',contr),('recency_diagnostics.csv',diag),('topic_scale_summary.csv',scale)]:write_csv(out/name,value)
    configs=len(tables);cells=len(st);scale_cells=len(scale)
    summary={'scope':SCOPE,'local_history_dialogues':len(rows),'full_engine_audits':len(refs),'complete_multi_topic_composition_checks':len(composition),
             'probability_cells':cells,'probability_matched_classifications':cells*p['replicates'],'scale_cells':scale_cells,'scale_matched_classifications':scale_cells*p['replicates'],
             'distinct_seed_ids_per_cell':p['replicates'],'distinct_temporal_policy_threshold_conditions':configs,'max_abs_sample_minus_exact_probability':error,'seconds':perf_counter()-start}
    write_json(out/'summary.json',summary)
    names=['scaled_dialogue.py','eum.py','eum_structure.py','engine.py','dialogue.py','scenario.py','dialogue_evaluation.py','dialogue_ablation_reference.py','dialogue_ablation_study.py','dialogue_ablation_plots.py','dialogue_ablation_runtime.py']
    write_json(out/'manifest.json',{'complete':True,'python':sys.version,'platform':platform.platform(),'scope':SCOPE,'source_sha256':{k:sha(source_path(k)) for k in names},
        'data_sha256':{f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!='manifest.json'}})
    print(json.dumps(summary,indent=2),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,default=PLAN);parser.add_argument('--replicates',type=int)
    parser.add_argument('--output',type=Path,default=ROOT/'results'/'dialogue_ablations')
    parser.add_argument('--plot-existing',type=Path);parser.add_argument('--skip-runtime',action='store_true')
    a=parser.parse_args()
    if a.plot_existing:out=a.plot_existing
    else:
        p=json.loads(a.plan.read_text(encoding='utf-8'))
        if a.replicates is not None:p['replicates']=a.replicates
        out=a.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run(p,out)
        if not a.skip_runtime:
            from experiments.ablation.dialogue_ablation_runtime import benchmark
            benchmark(out)
    from experiments.ablation.dialogue_ablation_strengths import diagnostics
    if not (out/'strength_reversal_magnitude.csv').exists():diagnostics(out)
    from experiments.ablation.dialogue_ablation_plots import plot
    plot(out);print('Results:',out)
