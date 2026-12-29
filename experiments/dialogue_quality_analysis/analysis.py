"""Read-only, matched-case post-hoc analysis of explanation-quality results."""
from pathlib import Path
from datetime import datetime, timezone
from zipfile import ZipFile, ZIP_DEFLATED
import argparse, json, numpy as np, pandas as pd
from fractions import Fraction
from .events import raw_events, prefix_events

ROOT=Path(__file__).resolve().parents[2]
SCHEMA='iris_explanation_quality_v1'
POLICIES=['adaptive','check_and_retry','ewma','llm_selector','fixed_single_pass','static']
LABEL={'adaptive':'Adaptive','check_and_retry':'Check-and-retry','ewma':'EWMA','llm_selector':'LLM selector','fixed_single_pass':'Fixed single-pass','static':'Static'}
COLORS={'adaptive':'#007D79','check_and_retry':'#7863A4','ewma':'#C78827','llm_selector':'#C45159','fixed_single_pass':'#346A9C','static':'#9299A0'}
SCOPE=('Exploratory post-hoc event analysis. Resample whole original Iris cases, retaining all profiles and policies. '
       'Event ratios are pooled conditional on observed qualifying events; different policies can induce different event sets. '
       'Intervals are pointwise percentile case-cluster bootstrap, not human or population inference. '
       'Positive feedback need not imply no further explanation is desirable. Immediate response is a behavioural proxy, not a normative success criterion. '
       'Same-topic sign reversals can concern different items. Same-item reversals may be due to confirmation noise. '
       'No PEN/NEP ablation or counterfactual branches are present in this dataset. '
       'Prior and history agreement concern decoded template facts; the common grounded bank makes contradictions unlikely by design. '
       'Assessment grounding uses the existing public confirmation requirements, not independent utterance prerequisites. '
       'Knowledge coverage/novelty are simulator diagnostics, not human coherence or independent domain alignment.')

def read_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def latest_source():
    root=ROOT/'results'/'explanation_quality'; choices=[]
    if root.exists():
        for p in root.iterdir():
            if (p/'plan.json').is_file() and (p/'cases').is_dir():
                plan=read_json(p/'plan.json')
                if plan.get('schema')==SCHEMA and any((p/'cases').glob('*/complete.json')):choices.append(p)
    if not choices:raise ValueError('No committed explanation-quality run found; pass --source <run folder or results ZIP>.')
    return max(choices,key=lambda p:(p/'plan.json').stat().st_mtime)


def base_fields(case_id,profile,policy,condition):
    return dict(case_id=case_id,profile_id=profile['id'],policy=policy,condition=condition,goal_style=profile['goal_style'], **{k:float(Fraction(profile[k])) for k in ('acquisition','noise','prior')})


def raw_source(source):
    from adaptive_explanations.xai.evidence import digest
    from experiments.explanation_quality.runner import validate_case_marker,read_trial,trial_name
    plan=read_json(source/'plan.json')
    if plan.get('schema')!=SCHEMA:raise ValueError('Wrong raw run schema')
    out=[[],[],[],[]];ids=[];ntrial=0
    for case in plan['cases']:
        cp=source/'cases'/case['id']
        if not validate_case_marker(cp,case,plan):continue
        obj=read_json(cp/'case.json');h=digest(obj)
        if obj['case_id']!=case['id'] or len(obj['profiles'])!=plan['profiles_per_case']:raise ValueError('Case/profile mismatch')
        for profile in obj['profiles']:
            for policy in plan['policies']:
                for cond in plan['conditions']:
                    body=read_trial(cp/trial_name(profile['id'],policy,cond),h,profile['id'],policy,cond,plan)
                    groups=raw_events(obj,profile,body,base_fields(case['id'],profile,policy,cond))
                    for d,s in zip(out,groups):d.extend(s)
                    ntrial+=1
        ids.append(case['id'])
        if len(ids)%15==0:print(f'Verified {len(ids)} matched cases ({ntrial} dialogues)',flush=True)
    return plan,ids,ntrial,out,'full_traces'


def prefix_source(source):
    if source.is_file():
        with ZipFile(source) as z:
            plan=json.load(z.open('plan.json'));summary=json.load(z.open('summary.json'))
            data=pd.read_csv(z.open('actual_prefix_metrics.csv.gz'),compression='gzip')
            term=pd.read_csv(z.open('profile_terminal_metrics.csv.gz'),compression='gzip')
    else:
        plan=read_json(source/'plan.json');summary=read_json(source/'summary.json')
        data=pd.read_csv(source/'actual_prefix_metrics.csv.gz');term=pd.read_csv(source/'profile_terminal_metrics.csv.gz')
    if plan.get('schema')!=SCHEMA or summary.get('schema')!=SCHEMA:raise ValueError('Wrong prefix archive schema')
    ids=sorted(summary['source_case_markers']); keys=['case_id','profile_id','policy','condition'];out=[[],[],[],[]];ntrial=0
    if not ids:raise ValueError('No committed cases in archive')
    expected={(c,f'p{j:03d}',p,d) for c in ids for j in range(plan['profiles_per_case']) for p in plan['policies'] for d in plan['conditions']}
    if term.duplicated(keys).any() or set(term[keys].itertuples(index=False,name=None))!=expected:raise ValueError('Incomplete/duplicate terminal trial set')
    totals=term.set_index(keys);observed=set()
    for key,x in data.sort_values('t').groupby(keys,sort=False):
        if key not in expected or key in observed:raise ValueError('Unexpected trial key')
        observed.add(key);e=totals.loc[key]
        if len(x)!=int(e.formal_moves)+1 or not np.array_equal(x.t.to_numpy(),np.arange(len(x))):raise ValueError('Prefix count mismatch')
        for k in ('context_utility','present_effort','feedback_positive','feedback_negative','check_effort','request_fulfilment'):
            if not np.isclose(float(x[k].iloc[-1]),float(e[k]),atol=1e-10):raise ValueError('Terminal/prefix mismatch')
        c,pid,pol,cond=key;base=dict(case_id=c,profile_id=pid,policy=pol,condition=cond,goal_style=x.goal_style.iloc[0],**{k:float(x[k].iloc[0]) for k in ('acquisition','noise','prior')})
        groups=prefix_events(x,base)
        for d,s in zip(out,groups):d.extend(s)
        ntrial+=1
    if expected!=observed or ntrial!=summary['matched_trials']:raise ValueError('Unmatched archive trials')
    return plan,ids,ntrial,out,'prefix_only'


class Aggregator:
    def __init__(self,ids,reps,seed):
        self.ids=list(ids);self.boot=np.random.default_rng(seed).multinomial(len(ids),np.ones(len(ids))/len(ids),size=reps);self.rows=[];self.samples={}
    def measure(self,df,condition,policy,metric,num,den=None,*,axis='terminal',budget=0):
        """Ratio of event sums, cluster bootstrap. Undefined denominator stays NaN."""
        n=np.asarray(num,dtype=float);d=np.ones(len(df)) if den is None else np.asarray(den,dtype=float)
        ok=np.isfinite(n)&np.isfinite(d)&(d>0);x=pd.DataFrame({'case_id':df.case_id.to_numpy()[ok],'n':n[ok],'d':d[ok]})
        sums=x.groupby('case_id')[['n','d']].sum().reindex(self.ids,fill_value=0);a,b=sums.n.to_numpy(),sums.d.to_numpy()
        bs=np.einsum("ij,j->i",self.boot,b,optimize=False); num_bs=np.einsum("ij,j->i",self.boot,a,optimize=False)
        rat=np.divide(num_bs,bs,out=np.full(len(bs),np.nan),where=bs>0)
        total=b.sum();lo,hi=np.nanpercentile(rat,[2.5,97.5]) if np.isfinite(rat).any() else (np.nan,np.nan)
        row=dict(condition=condition,policy=policy,metric=metric,axis=axis,budget=budget,mean=a.sum()/total if total else np.nan,lo=lo,hi=hi,numerator=a.sum(),denominator=total,events=int(ok.sum()),case_clusters=int((b>0).sum()))
        self.rows.append(row);self.samples[(condition,policy,metric,axis,budget)]=rat
    def differences(self):
        out=[];by={(x['condition'],x['policy'],x['metric'],x['axis'],x['budget']):x for x in self.rows}
        for k,b in by.items():
            cond,pol,m,axis,step=k;a=by.get((cond,'adaptive',m,axis,step))
            if pol=='adaptive' or a is None:continue
            v=self.samples[(cond,'adaptive',m,axis,step)]-self.samples[k];good=np.isfinite(v)
            lo,hi=np.percentile(v[good],[2.5,97.5]) if good.any() else (np.nan,np.nan)
            out.append(dict(condition=cond,comparator=pol,metric=m,axis=axis,budget=step,adaptive_minus_comparator=a['mean']-b['mean'],lo=lo,hi=hi,adaptive_events=a['events'],comparator_events=b['events']))
        return out


def aggregate(plan,ids,groups,mode,reps):
    requests,feedback,facts,checks=groups;A=Aggregator(ids,reps,plan['seed']+18423)
    raw=mode=='full_traces';policies=[p for p in POLICIES if p in plan['policies']]
    for cond in plan['conditions']:
        for policy in policies:
            def pick(g):return g[(g.policy==policy)&(g.condition==cond)] if len(g) else g
            r,s,f,c=map(pick,groups)
            def add(df,m,n,d=None,axis='terminal',b=0):
                if len(df):A.measure(df,cond,policy,m,n,d,axis=axis,budget=b)
            if len(r):
                add(r,'requests_fulfilled',r.fulfilled);add(r,'request_addressed',r.addressed)
                add(r,'request_latency',r.latency)
                for h in range(1,11):add(r,'request_response_cdf',r.latency.le(h),axis='latency',b=h)
            if len(s):
                for sig in ('negative','positive'):
                    x=s[s.signal==sig];add(x,'immediate_presentation_'+sig,x.immediate_presentation)
                    col='repair_latency' if raw else 'presentation_latency'
                    if raw:add(x,'next_explanation_same_topic_'+sig,x.direct_same_topic_explanation)
                    y=x[x.immediate_presentation & (x.score_before<1-1e-12)]
                    add(y,'immediate_presentation_gain_'+sig,y.score_after_immediate-y.score_before)
                    if sig=='negative':
                        for h in range(1,11):add(x,'negative_response_cdf',x[col].le(h),axis='latency',b=h)
                        if raw:add(x,'other_topic_before_repair',x.other_topic_before_repair)
                    for scope in (('topic','item') if raw else ('topic',)):
                        y=x[x[scope+'_reversal']]
                        # Positive reversals: absence of immediate same-topic presentation is descriptive.
                        add(y,scope+'_reversal_'+sig,y.immediate_presentation if sig=='negative' else ~y.immediate_presentation)
                        if sig=='negative':
                            # Non-response remains in the CDF denominator, mean latency is conditional on a response.
                            add(y,scope+'_negative_reversal_latency_given_response',y[col])
                            for h in range(1,11):add(y,scope+'_negative_reversal_cdf',y[col].le(h),axis='latency',b=h)
                    if raw:
                        for k in ('present','clarify','check','close'):
                            add(x,'next_'+k+'_'+sig,x.next_kind.eq(k))
                        add(x,'next_undefined_'+sig,x.next_kind.isna())
            if len(f):
                add(f,'prior_fact_agreement',f.prior_overlap-f.prior_conflicts,f.prior_overlap)
                add(f,'repeat_presentation_rate',f.repeated);add(f,'unneeded_presentation_rate',f.unneeded)
                if raw:
                    add(f,'dialogue_fact_agreement',f.history_overlap-f.history_conflicts,f.history_overlap)
                    add(f,'presented_missing_fact_share',f.missing_before,f.fact_count)
                    add(f,'acquisition_of_missing_facts',f.acquired,f.missing_before)
                for k,x in f.groupby('ordinal'):
                    for m,col in [('repeat_rate_by_ordinal','repeated'),('unneeded_rate_by_ordinal','unneeded')]:add(x,m,x[col],axis='presentation',b=int(k))
                    if raw:
                        add(x,'missing_fact_share_by_ordinal',x.missing_before,x.fact_count,axis='presentation',b=int(k))
                        add(x,'acquired_share_by_ordinal',x.acquired,x.missing_before,axis='presentation',b=int(k))
            if len(c):
                add(c,'assessment_grounding',c.grounded,c.required);add(c,'assessment_retained',c.retained,c.required)
                add(c,'fully_grounded_check_rate',c.fully_grounded);add(c,'fully_retained_check_rate',c.fully_retained)
                for k,x in c.groupby('ordinal'):
                    add(x,'assessment_grounding_by_ordinal',x.grounded,x.required,axis='check',b=int(k))
                    add(x,'assessment_retained_by_ordinal',x.retained,x.required,axis='check',b=int(k))
            # Prespecified 12 equal-width bins on the experiment's design ranges.
            # Binned event rates are descriptive, not isolated causal effects.
            for factor,(low,high) in plan['design_ranges'].items():
                edges=np.linspace(low,high,13)
                for j,(left,right) in enumerate(zip(edges[:-1],edges[1:])):
                    def binpick(df):
                        if df.empty:return df
                        return df[(df[factor]>=left)&((df[factor]<right) if j<11 else (df[factor]<=right))]
                    x=binpick(s);y=binpick(f);w=binpick(c);mid=float((left+right)/2)
                    if len(x):
                        neg=x[x.signal=='negative'];add(neg,'negative_immediate_by_profile',neg.immediate_presentation,axis=factor,b=mid)
                    if len(y):add(y,'unneeded_by_profile',y.unneeded,axis=factor,b=mid)
                    if len(w):add(w,'assessment_retained_by_profile',w.retained,w.required,axis=factor,b=mid)
    return pd.DataFrame(A.rows),pd.DataFrame(A.differences())


def analyze(source,output=None,reps=None):
    source=Path(source).resolve();raw=source.is_dir() and (source/'cases').is_dir()
    print('Analyzing:',source,flush=True)
    plan,ids,ntrial,out,mode=raw_source(source) if raw else prefix_source(source)
    if not ids:raise ValueError('No complete matched cases')
    reps=int(reps if reps is not None else plan['bootstrap_reps'])
    if reps<50:raise ValueError('At least 50 bootstrap replicates')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder=Path(output).resolve() if output else (source/'dialogue_quality_analysis'/stamp if raw else source.parent/'dialogue_quality_analysis'/stamp)
    folder.mkdir(parents=True,exist_ok=False)
    groups=[pd.DataFrame(x) for x in out];names=('request_events','feedback_events','presentation_events','assessment_events')
    for name,table in zip(names,groups):table.to_csv(folder/(name+'.csv.gz'),index=False,compression='gzip')
    summary,diffs=aggregate(plan,ids,groups,mode,reps)
    summary.to_csv(folder/'submetric_summary.csv',index=False);diffs.to_csv(folder/'adaptive_paired_differences.csv',index=False)
    from .plots import make_plots
    plots=make_plots(summary,folder,mode,len(ids))
    info=dict(schema='dialogue_quality_posthoc_v1',source_mode=mode,matched_cases=len(ids),planned_cases=len(plan['cases']),matched_trials=ntrial,bootstrap_reps=reps,
              bootstrap_seed=plan['seed']+18423,case_ids=ids,counts=dict(zip(names,map(len,groups))),figures=plots,scope=SCOPE,
              unavailable=['independent domain-knowledge alignment','human coherence','presentation-specific prerequisite satisfaction','causal effect of PEN/NEP','counterfactual feedback branches','changing-goal intervention']+([] if raw else ['item-level reversals','multi-topic feedback response','explicit clarification/closure events','dialogue-fact consistency','assessment grounding','retained-fact reconstruction']))
    (folder/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf-8');(folder/'README.txt').write_text(SCOPE+'\n\n'+json.dumps(info,indent=2),encoding='utf-8')
    archive=folder/'dialogue_quality_results.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for p in sorted(folder.iterdir()):
            if p!=archive and p.is_file():z.write(p,p.name)
    print(json.dumps({k:v for k,v in info.items() if k!='case_ids'},indent=2),flush=True);print('Results:',folder,flush=True)
    return folder


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,help='Existing run folder, analysis folder, or original exported ZIP; default latest committed run');p.add_argument('--output',type=Path,help='New output directory');p.add_argument('--bootstrap',type=int,help='Override original plan bootstrap repetitions');a=p.parse_args(argv);analyze(a.source or latest_source(),a.output,a.bootstrap)
