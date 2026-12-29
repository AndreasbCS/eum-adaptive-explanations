"""Unified matched ablation analysis; adds sweeps, never changes the engine."""
from __future__ import annotations
from adaptive_explanations.compatibility.sources import source_path
import argparse
from datetime import datetime, timezone
from fractions import Fraction
from itertools import product
from pathlib import Path
import json
import random
from collections import Counter
import numpy as np
import pandas as pd
from experiments.scalability.scaled_dialogue import Config, simulate, scores, ABLATION_PROFILES, ABLATION_STRATEGIES
from experiments.ablation.dialogue_ablation_study import (history, uniforms, masks, compose, summarize,
    contrast, interval, probability_weights, sha, normalize)
from experiments.diagnostics.eum_structure import ROOT, require, write_json

TREATMENTS = {
    'full': ('pen_nep','adaptive'),
    'without_pen': ('nep','adaptive'),
    'without_nep': ('pen','adaptive'),
    'without_both': ('minimal','adaptive'),
    'without_remedy': ('pen_nep','adaptive_no_remedy'),
    'fixed_threshold': ('pen_nep','fixed_threshold'),
    'fixed_twice': ('pen_nep','fixed_twice'),
}
WP = WN = Fraction(3,5)
SCOPE = ("Generated independent-topic fixture, binary exogenous responses. Paired "
         "seed-based classifications, not independent human observations or actual "
         "execution of all composed dialogues. All bands pointwise; cost conditional "
         "on success except explicitly labelled restricted completion effort.")

def check_source(source):
    source=Path(source)
    m=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    require(m['complete'],'Incomplete source manifest')
    for name in ('plan.json','local_histories.csv','probability_summary.csv','topic_scale_summary.csv'):
        require(sha(source/name)==m['data_sha256'][name],f'Source integrity: {name}')
    if (source/'runtime_repetitions.csv').exists():
        rm=json.loads((source/'runtime_manifest.json').read_text(encoding='utf-8'))
        require(sha(source/'runtime_repetitions.csv')==rm['csv_sha256'],'Runtime integrity')
    return normalize(json.loads((source/'plan.json').read_text(encoding='utf-8')))

def read_tables(source,p):
    d=pd.read_csv(source/'local_histories.csv',dtype={'threshold':str})
    result={}
    for (theta,profile,strategy),g in d.groupby(['threshold','profile','strategy']):
        g=g.sort_values('mask')
        require(g['mask'].tolist()==list(range(1<<(2*p['bank']))),'Incomplete local histories')
        result[theta,profile,strategy]={'ok':g.success.to_numpy(bool),'cap':g.capacity_feasible.to_numpy(bool),
             **{k:g[k].to_numpy(np.int16) for k in ('moves','checks','remedies')}}
    require(len(result)==len(p['thresholds'])*16,'Incomplete factorial data')
    return result

def local_table(bank,theta,wp,profile,strategy):
    """Actual audited one-topic dialogue for every supplied binary history."""
    h=2*bank; out={k:np.empty(1<<h,dtype=bool if k in ('ok','cap') else np.int16)
                   for k in ('ok','cap','moves','checks','remedies')}
    cfg=Config(1,bank,'stochastic',strategy,profile,threshold=theta,weight_positive=wp)
    for mask in range(1<<h):
        seq=history(mask,h)
        r=simulate(cfg,response=lambda _,i,j:seq[j])
        for a,b in [('ok','success'),('cap','capacity_feasible'),('moves','moves'),('checks','checks'),('remedies','remedies')]:
            out[a][mask]=r[b]
    return out

class LocalCache:
    """For one topic and binary grades, only U>=theta predicates affect choices.
    Cache exact local outcomes on complete binary prefix predicate vectors.
    """
    def __init__(self,bank,tables):
        self.bank=bank;self.cache={};self.generated=0
        self.signatures={}
        for (t,d,s),table in tables.items():
            self.cache[d,s,self.signature(Fraction(t),WP,d)]=table
    def signature(self,theta,wp,d):
        key=theta,wp,d
        if key not in self.signatures:
            self.signatures[key]=tuple(scores(d,wp,WN,True,history(m,j))[1]>=theta
                for j in range(2*self.bank+1) for m in range(1<<j))
        return self.signatures[key]
    def get(self,theta,wp,d,s):
        key=d,s,self.signature(theta,wp,d)
        if key not in self.cache:
            self.cache[key]=local_table(self.bank,theta,wp,d,s)
            self.generated+=1<<(2*self.bank)
        return self.cache[key]

def configs(tables,theta):
    return {name:tables[str(theta),d,s] for name,(d,s) in TREATMENTS.items()}

def markov_masks(u,q):
    # First response fair; subsequent responses flip independently with q.
    q=Fraction(q);cut=(q.numerator*2**64+q.denominator-1)//q.denominator
    flip=np.ones_like(u,dtype=bool) if cut==2**64 else u<np.uint64(cut)
    flip[:,:,0]=u[:,:,0]<np.uint64(2**63)
    g=np.logical_xor.accumulate(flip,axis=-1)
    return (g*(1<<np.arange(u.shape[-1],dtype=np.uint16))).sum(axis=-1,dtype=np.uint16)

def markov_weights(h,q):
    q=float(q);changes=np.array([sum(((m>>j)^(m>>(j-1)))&1 for j in range(1,h))
                                    for m in range(1<<h)])
    return .5*q**changes*(1-q)**(h-1-changes)

def add_cell(rows,rels,family,x,theta,probability,wp,ts,ms,w):
    c=ms.shape[1];values={}
    for name,t in ts.items():
        val=compose(t,ms);values[name]=val
        rows.append(dict(family=family,x=float(x),threshold=str(theta),probability=float(probability),
                         weight_positive=float(wp),treatment=name,**summarize(*val,float(w@t['ok'])**c)))
    for name,v in values.items():
        if name=='full':continue
        rels.append(dict(family=family,x=float(x),threshold=str(theta),treatment=name,**contrast(v,values['full'])))
    return values

def topic_sweep(rows,rels,theta,probability,ts,ms,w):
    # Prefix sums retain paired nested topic samples without recomposing every prefix.
    values={}
    for name,t in ts.items():
        values[name]=(np.logical_and.accumulate(t['ok'][ms],axis=1),
            np.logical_and.accumulate(t['cap'][ms],axis=1),
            1+np.cumsum(t['moves'][ms].astype(np.int32)-1,axis=1),
            np.cumsum(t['checks'][ms],axis=1),np.cumsum(t['remedies'][ms],axis=1))
    for j in range(ms.shape[1]):
        a={name:tuple(v[:,j] for v in x) for name,x in values.items()}
        for name,val in a.items():
            rows.append(dict(family='topics',x=j+1,threshold=str(theta),probability=float(probability),
                weight_positive=float(WP),treatment=name,**summarize(*val,float(w@ts[name]['ok'])**(j+1))))
            if name!='full':rels.append(dict(family='topics',x=j+1,threshold=str(theta),treatment=name,**contrast(val,a['full'])))

def budget_rows(theta,pr,values,last_budget):
    rows=[]
    for name,(ok,_,moves,*_) in values.items():
        # Completion time = infinity for a trajectory that never succeeds.
        # Restricted effort charges full budget to such trajectories, NOT actual abort length.
        completion=np.where(ok,moves,np.inf)
        for b in range(1,last_budget+1):
            success=completion<=b;k=int(success.sum());lo,hi=interval(k,len(ok))
            restricted=np.minimum(completion,b)
            rows.append(dict(threshold=str(theta),probability=float(pr),budget=b,treatment=name,
                n=len(ok),successes=k,rate=k/len(ok),ci_low=lo,ci_high=hi,
                mean_restricted_effort=float(restricted.mean())))
    return rows

def audit_case(cfg,ts,ms,budget=None):
    val=compose(ts,ms)
    pred=bool(val[0][0])
    if budget is not None:pred=pred and int(val[2][0])<=budget
    r=simulate(cfg,response=lambda _,i,j:history(int(ms[0,i]),2*cfg.bank)[j])
    require(pred==r['success'],f'Goal composition/budget mismatch: {cfg}')
    if pred:require(int(val[2][0])==r['moves'],f'Completion cost mismatch: {cfg}')
    return 1

def run(source,out,denominator=200):
    source=Path(source);out=Path(out);p=check_source(source);out.mkdir(parents=True,exist_ok=False)
    require(20<=denominator<=400 and denominator%20==0,'Grid denominator: multiple of 20, 20..400')
    tables=read_tables(source,p);cache=LocalCache(p['bank'],tables)
    n,c,h=p['replicates'],p['topics'],2*p['bank'];scale=Fraction(p['scale_probability'])
    u=uniforms(n,p['scale_max_topics'],h);us=u[:,:c]
    rows=[];rels=[];budgets=[];audit=Counter();rng=random.Random(1651)
    source_prob=pd.read_csv(source/'probability_summary.csv',dtype={'threshold':str})
    source_scale=pd.read_csv(source/'topic_scale_summary.csv',dtype={'threshold':str})
    # Preserve the historical probability grid, including all 16 factorial configurations.
    for theta in map(Fraction,p['thresholds']):
        ts=configs(tables,theta)
        for j in range(p['probability_denominator']+1):
            pr=Fraction(j,p['probability_denominator'])
            add_cell(rows,rels,'probability',pr,theta,pr,WP,ts,masks(us,pr),probability_weights(h,pr))
        topic_sweep(rows,rels,theta,scale,ts,masks(u,scale),probability_weights(h,scale))
        print(f'Unified probability and topic sweeps, threshold {theta}',flush=True)
        pr=scale;ms=masks(us,pr);values={k:compose(t,ms) for k,t in ts.items()}
        B=Config(c,p['bank'],'stochastic','adaptive','pen_nep').budget
        budgets+=budget_rows(theta,pr,values,B)
        for name,(d,s) in TREATMENTS.items():
            t=ts[name]
            for i in range(24):
                seed=rng.randrange(n);b=rng.randrange(1,B+1)
                cfg=Config(c,p['bank'],'stochastic',s,d,threshold=theta,probability=pr,seed=seed,budget=b)
                audit['finite_budget']+=audit_case(cfg,t,ms[seed:seed+1],b)
    # Independent sweep at the lower threshold (normally .80), p=.90.
    theta0=Fraction(p['thresholds'][0]);ms=masks(us,scale);w=probability_weights(h,scale)
    thresholds=sorted(set(Fraction(i,denominator) for i in range(denominator+1) if Fraction(i,denominator)>Fraction(13,25))|set(map(Fraction,p['thresholds'])))
    weights=[Fraction(i,denominator) for i in range(denominator+1)]
    for family,grid in [('threshold',thresholds),('positive_weight',weights)]:
        for i,x in enumerate(grid):
            theta=x if family=='threshold' else theta0
            wp=x if family=='positive_weight' else WP
            ts={k:cache.get(theta,wp,d,s) for k,(d,s) in TREATMENTS.items()}
            add_cell(rows,rels,family,x,theta,scale,wp,ts,ms,w)
            # Sample actual complete multi-topic dialogues and local cache equivalence.
            if i%max(1,len(grid)//25)==0 or i==len(grid)-1:
                for name,(d,s) in TREATMENTS.items():
                    seed=rng.randrange(n)
                    cfg=Config(c,p['bank'],'stochastic',s,d,threshold=theta,weight_positive=wp,
                               probability=scale,seed=seed)
                    audit[family]+=audit_case(cfg,ts[name],ms[seed:seed+1])
                    seq=history(rng.randrange(1<<h),h);mask=sum((v=='positive')<<j for j,v in enumerate(seq))
                    rr=simulate(Config(1,p['bank'],'stochastic',s,d,threshold=theta,weight_positive=wp),
                                response=lambda _,i,j:seq[j])
                    t=ts[name]
                    require(bool(t['ok'][mask])==rr['success'] and int(t['moves'][mask])==rr['moves'] and int(t['checks'][mask])==rr['checks'] and int(t['remedies'][mask])==rr['remedies'],'Local cache audit failed')
                    audit['local_cache']+=1
            if i%40==0:print(f'{family} grid {i}/{len(grid)-1}, new local executions {cache.generated}',flush=True)
    # Vary dependence/contradiction without changing marginal grade balance (P=.5).
    ts=configs(tables,theta0)
    for i in range(denominator+1):
        q=Fraction(i,denominator);m=markov_masks(us,q);wq=markov_weights(h,q)
        add_cell(rows,rels,'reversal',q,theta0,Fraction(1,2),WP,ts,m,wq)
        if i%max(1,denominator//20)==0:
            for name,(d,s) in TREATMENTS.items():
                seed=rng.randrange(n)
                cfg=Config(c,p['bank'],'stochastic',s,d,threshold=theta0,seed=seed)
                audit['reversal']+=audit_case(cfg,ts[name],m[seed:seed+1])
    df=pd.DataFrame(rows);rel=pd.DataFrame(rels)
    # Exact replay of all shared probability/topic cells, not merely an approximate match.
    for family,old,col in [('probability',source_prob,'probability'),('topics',source_scale,'topics')]:
        a=df[df.family==family].copy()
        a['profile']=a.treatment.map(lambda k:TREATMENTS[k][0]);a['strategy']=a.treatment.map(lambda k:TREATMENTS[k][1])
        z=a.merge(old,left_on=['x','threshold','profile','strategy'],right_on=[col,'threshold','profile','strategy'],suffixes=('_new','_old'),validate='one_to_one')
        require(len(z)==len(a) and (z.successes_new==z.successes_old).all() and np.allclose(z.exact_rate_new,z.exact_rate_old,atol=1e-12),'Existing curve replay mismatch')
        audit['replayed_'+family]=len(a)
    for name,data in [('unified_summary.csv',df),('relative_summary.csv',rel),('budget_summary.csv',pd.DataFrame(budgets)),
                      ('factorial_probability.csv',source_prob)]:
        data.to_csv(out/name,index=False)
    for name in ('runtime_repetitions.csv','runtime_manifest.json','strength_reversal_magnitude.csv'):
        if (source/name).exists():
            import shutil
            shutil.copyfile(source/name,out/name)
    info={'source':source.name,'source_manifest_sha256':sha(source/'manifest.json'),'plan':p,
          'additional_grid_denominator':denominator,'threshold_points':len(thresholds),'weight_points':len(weights),
          'reversal_points':denominator+1,'new_local_trajectory_executions':cache.generated,
          'verification':dict(audit),'composed_classifications':len(df)*n,'scope':SCOPE}
    write_json(out/'comparison_summary.json',info)
    print(json.dumps(info,indent=2),flush=True)
    return info

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path);parser.add_argument('--output',type=Path,default=ROOT/'results'/'dialogue_ablation_comparisons')
    parser.add_argument('--grid-denominator',type=int,default=200);parser.add_argument('--plot-existing',type=Path)
    a=parser.parse_args()
    if a.plot_existing:out=a.plot_existing
    else:
        source=a.source
        if source is None:
            options=sorted(x for x in (ROOT/'results/dialogue_ablations').glob('*') if (x/'manifest.json').exists())
            require(options,'Run run_dialogue_ablations.py first, or pass --source <result directory>')
            source=options[-1]
        out=a.output/datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ');run(source,out,a.grid_denominator)
    from experiments.ablation.dialogue_ablation_comparison_plots import plot
    plot(out)
    write_json(out/'comparison_manifest.json',{'complete':True,'source_sha256':{k:sha(source_path(k)) for k in
       ('dialogue_ablation_comparison.py','dialogue_ablation_comparison_plots.py','scaled_dialogue.py','dialogue_ablation_study.py')},
        'data_sha256':{str(f.relative_to(out)):sha(f) for f in out.rglob('*') if f.is_file() and f.name!='comparison_manifest.json'}})
    print('Results:',out,flush=True)
