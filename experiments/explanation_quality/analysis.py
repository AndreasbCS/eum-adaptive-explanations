"""Partial-safe aggregation, case-cluster uncertainty, and reproducible plots."""
from pathlib import Path
from datetime import datetime,timezone
from fractions import Fraction
from zipfile import ZipFile,ZIP_DEFLATED
import csv,gzip,json
import numpy as np
import pandas as pd
from experiments.iris.iris_benchmark import file_sha,write_json
from .design import LABELS,SCHEMA,SCOPE
from .execution import METRICS
from .runner import read,read_trial,validate_case_marker,trial_name
from adaptive_explanations.xai.evidence import digest

PRIMARY=("context_utility","context_gain","worst_topic","all_requested_80","all_task_accuracy","transfer",
         "request_fulfilment","topic_coverage","topic_csr","present_effort","check_effort","repeat_presentations",
         "feedback_positive","feedback_negative","feedback_withheld","prior_overlap","prior_conflicts",
         "known_api_calls","known_api_cost_usd","topic_precision","prior_compatibility","need_targeting",
         "discretionary_presentations","unneeded_presentations","wrong_topic_presentations")
COLORS={"adaptive":"#007D79","static":"#9299A0","fixed_single_pass":"#346A9C","ewma":"#C78827",
        "check_and_retry":"#7863A4","llm_selector":"#C45159"}

def interval(a,boot):
    """Case means and pointwise percentile intervals, NaN only for undefined metrics."""
    a=np.asarray(a,dtype=float);ok=np.isfinite(a)
    numerator=np.where(ok,a,0)
    denom=ok.sum(0)
    mean=np.divide(numerator.sum(0),denom,out=np.full_like(denom,np.nan,dtype=float),where=denom>0)
    n=boot@numerator.reshape(len(a),-1)
    d=boot@ok.reshape(len(a),-1).astype(float)
    v=np.divide(n,d,out=np.full_like(n,np.nan),where=d>0)
    lo=np.full(v.shape[1],np.nan);hi=lo.copy()
    valid=np.any(np.isfinite(v),axis=0)
    if valid.any():
        lo[valid],hi[valid]=np.nanpercentile(v[:,valid],[2.5,97.5],axis=0)
    return mean,lo.reshape(mean.shape),hi.reshape(mean.shape)

def average(a,axis=0):
    a=np.asarray(a,dtype=float);ok=np.isfinite(a);n=ok.sum(axis)
    return np.divide(np.where(ok,a,0).sum(axis),n,out=np.full_like(n,np.nan,dtype=float),where=n>0)

def bootstrap(n,reps,seed):
    return np.random.default_rng(seed).multinomial(n,np.full(n,1/n),reps)/n

def curve_block(snapshots,budget):
    """Fine-grained actual prefix scores; carry terminal state forward."""
    a=np.asarray([[np.nan if s[k] is None else float(s[k]) for k in PRIMARY] for s in snapshots])
    return a[np.minimum(np.arange(budget+1),len(a)-1)]

def presentation_block(snapshots,max_presentation):
    """Measure immediately after k-th PRESENT; hold terminal state if fewer."""
    a=np.asarray([[np.nan if s[k] is None else float(s[k]) for k in PRIMARY] for s in snapshots])
    first={0:0}
    for i,s in enumerate(snapshots):first.setdefault(s["present_effort"],i)
    return a[[first.get(j,len(a)-1) for j in range(max_presentation+1)]]

def profile_fields(p):
    return dict(profile_id=p["id"],acquisition=float(Fraction(p["acquisition"])),
        noise=float(Fraction(p["noise"])),prior=float(Fraction(p["prior"])),goal_style=p["goal_style"],
        requested_topics=len(p["requested"]),omitted_topics=len(p["omitted"]),revisit=int(p["revisit"] is not None))

def analyze(out):
    out=Path(out).resolve();plan=read(out/"plan.json")
    if plan["schema"]!=SCHEMA:raise ValueError("Wrong result schema")
    folder=out/"analysis"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder.mkdir(parents=True)
    policies=plan["policies"];conditions=plan["conditions"];B=plan["budget"];K=len(PRIMARY)
    n_p=plan["profiles_per_case"];reps=plan["bootstrap_reps"];seed=plan["seed"]+778
    ledger=None
    if plan["model"]:
        from experiments.iris_llm.api import Ledger
        meter=read(out/"pricing.json")
        ledger=Ledger(out/"api_attempts.jsonl",10**12,meter["rates_per_million"])
    terminals=[];case_curves=[];case_present=[];markers={};case_ids=[]
    # Load and verify only completely committed matched case blocks. Unfinished
    # individual trial caches never enter a comparison or denominator.
    with gzip.open(folder/"actual_prefix_metrics.csv.gz","wt",encoding="utf-8",newline="") as stream, \
         gzip.open(folder/"matched_case_specs.jsonl.gz","wt",encoding="utf-8") as specs:
        writer=None
        for case in plan["cases"]:
            cp=out/"cases"/case["id"]
            if not validate_case_marker(cp,case,plan):continue
            obj=read(cp/"case.json");ch=digest(obj)
            specs.write(json.dumps(obj,ensure_ascii=False,allow_nan=False)+"\n")
            if len(obj["profiles"])!=n_p or obj["case_id"]!=case["id"]:raise ValueError("Invalid profile manifest")
            cb=np.empty((n_p,len(policies),2,B+1,K));pb=np.empty_like(cb)
            for j,p in enumerate(obj["profiles"]):
                if p["id"]!=f"p{j:03d}":raise ValueError("Profile mismatch")
                f=profile_fields(p)
                for k,pol in enumerate(policies):
                    for l,cond in enumerate(conditions):
                        b=read_trial(cp/trial_name(p["id"],pol,cond),ch,p["id"],pol,cond,plan,ledger)
                        snaps=b["snapshots"];base=dict(case_id=case["id"],case_index=case["case_index"],fold=case["fold"],
                            actual_class=case["actual_class"],policy=pol,condition=cond,**f)
                        for s in snaps:
                            record={**base,**s,"topic_scores":json.dumps(s["topic_scores"],separators=(",",":"))}
                            if writer is None:
                                writer=csv.DictWriter(stream,fieldnames=list(record));writer.writeheader()
                            writer.writerow(record)
                        a=curve_block(snaps,B);cb[j,k,l]=a;pb[j,k,l]=presentation_block(snaps,B)
                        z=snaps[-1]
                        terminals.append(dict(**base,**{m:z[m] for m in PRIMARY},initial_context=snaps[0]["context_utility"],
                            context_quality_auc=float(np.mean(a[1:,PRIMARY.index("context_utility")])),
                            context_gain_auc=float(np.mean(a[1:,PRIMARY.index("context_gain")])),
                            presentation_quality_auc=float(np.mean(pb[j,k,l,1:,PRIMARY.index("context_utility")])),
                            formal_moves=b["moves"],formal_success=b["formal_success"],coverage_success=b["coverage_success"],
                            status=b["status"],stop_reason=b["stop_reason"],execution_seconds=b["execution_seconds"],
                            setup_seconds=b["setup_seconds"],graph_audit=b["sampled_graph_audit"],
                            trace_sha256=b["trace_sha256"]))
            case_curves.append(average(cb));case_present.append(average(pb))
            case_ids.append(case["id"]);markers[case["id"]]=file_sha(cp/"complete.json")
    n=len(case_ids)
    summary=dict(schema=SCHEMA,matched_cases=n,planned_cases=len(plan["cases"]),matched_trials=len(terminals),
                 complete=n==len(plan["cases"]),source_case_markers=markers,scope=SCOPE,
                 note="Pointwise 95% case-cluster percentile intervals; no human or model-population inference.")
    write_json(folder/"summary.json",summary);write_json(folder/"plan.json",plan)
    if (out/"progress.json").exists():write_json(folder/"source_progress.json",read(out/"progress.json"))
    if not n:
        print("No completed matched cases. Resume the run before plotting.",flush=True);return folder
    term=pd.DataFrame(terminals);term.to_csv(folder/"profile_terminal_metrics.csv.gz",index=False,compression="gzip")
    boot=bootstrap(n,reps,seed);arrs={"moves":np.asarray(case_curves),"presentations":np.asarray(case_present)}
    curves=[];effects=[];hfi=[];paired_hfi=[]
    for axis,arr in arrs.items():
        limit=B if axis=="moves" else min(B,int(term.present_effort.max()))
        arr=arr[:,:,:,:limit+1,:]
        for k,pol in enumerate(policies):
            for l,cond in enumerate(conditions):
                mean,lo,hi=interval(arr[:,k,l],boot)
                for j,m in enumerate(PRIMARY):
                    curves.extend(dict(axis=axis,policy=pol,condition=cond,metric=m,budget=b,mean=mean[b,j],
                               lo=lo[b,j],hi=hi[b,j],case_clusters=n) for b in range(limit+1))
                if pol!="adaptive":
                    mean,lo,hi=interval(arr[:,0,l]-arr[:,k,l],boot)
                    for j,m in enumerate(PRIMARY):
                        effects.extend(dict(axis=axis,comparator=pol,condition=cond,metric=m,budget=b,
                            adaptive_minus_comparator=mean[b,j],lo=lo[b,j],hi=hi[b,j],case_clusters=n) for b in range(limit+1))
            mean,lo,hi=interval(arr[:,k,0]-arr[:,k,1],boot)
            if pol!="adaptive":
                dm,dl,dh=interval((arr[:,0,0]-arr[:,0,1])-(arr[:,k,0]-arr[:,k,1]),boot)
                for j,m in enumerate(PRIMARY):
                    paired_hfi.extend(dict(axis=axis,comparator=pol,metric=m,budget=b,
                        adaptive_hfi_minus_comparator=dm[b,j],lo=dl[b,j],hi=dh[b,j],case_clusters=n) for b in range(limit+1))
            for j,m in enumerate(PRIMARY):
                hfi.extend(dict(axis=axis,policy=pol,metric=m,budget=b,informative_minus_withheld=mean[b,j],
                                lo=lo[b,j],hi=hi[b,j],case_clusters=n) for b in range(limit+1))
    cv=pd.DataFrame(curves);ef=pd.DataFrame(effects);hf=pd.DataFrame(hfi)
    cv.to_csv(folder/"budget_curves.csv",index=False);ef.to_csv(folder/"paired_policy_budget_effects.csv",index=False)
    hf.to_csv(folder/"feedback_impact_curves.csv",index=False)
    pd.DataFrame(paired_hfi).to_csv(folder/"paired_feedback_impact_effects.csv",index=False)
    # User profile is the experimental block within each case; the bootstrap
    # resampling unit is the original held-out Iris row, not a trial or stream.
    numeric=[*PRIMARY,"formal_moves","context_quality_auc","context_gain_auc","presentation_quality_auc","coverage_success"]
    cm=term.groupby(["case_id","policy","condition"],sort=False)[numeric].mean().reset_index()
    terminal_summary=[];terminal_pairs=[];terminal_hfi=[]
    for pol in policies:
        for cond in conditions:
            q=cm[(cm.policy==pol)&(cm.condition==cond)].set_index("case_id").loc[case_ids]
            mean,lo,hi=interval(q[numeric].to_numpy(),boot)
            for j,m in enumerate(numeric):
                terminal_summary.append(dict(policy=pol,condition=cond,metric=m,mean=mean[j],lo=lo[j],hi=hi[j],case_clusters=n))
            if pol!="adaptive":
                ref=cm[(cm.policy=="adaptive")&(cm.condition==cond)].set_index("case_id").loc[case_ids]
                mean,lo,hi=interval(ref[numeric].to_numpy()-q[numeric].to_numpy(),boot)
                for j,m in enumerate(numeric):terminal_pairs.append(dict(comparator=pol,condition=cond,metric=m,
                         adaptive_minus_comparator=mean[j],lo=lo[j],hi=hi[j],case_clusters=n))
        inf=cm[(cm.policy==pol)&(cm.condition=="informative")].set_index("case_id").loc[case_ids]
        mask=cm[(cm.policy==pol)&(cm.condition=="withheld")].set_index("case_id").loc[case_ids]
        mean,lo,hi=interval(inf[numeric].to_numpy()-mask[numeric].to_numpy(),boot)
        for j,m in enumerate(numeric):terminal_hfi.append(dict(policy=pol,metric=m,informative_minus_withheld=mean[j],lo=lo[j],hi=hi[j],case_clusters=n))
    pd.DataFrame(terminal_hfi).to_csv(folder/"feedback_impact_terminal.csv",index=False)
    pd.DataFrame(terminal_summary).to_csv(folder/"terminal_summary.csv",index=False)
    pd.DataFrame(terminal_pairs).to_csv(folder/"terminal_paired_effects.csv",index=False)
    # Continuous heterogeneity: predefined 12 equal-width bins, with exact
    # individual parameter values preserved in profile_terminal_metrics.csv.gz.
    sensitivity=[]
    for factor,low,high in [("acquisition",.2,.85),("noise",0,.25),("prior",0,.75)]:
        bins=np.linspace(low,high,13)
        x=term.copy();x["bin"]=np.clip(np.searchsorted(bins,x[factor],side="right")-1,0,11)
        for (pol,cond,i),q in x.groupby(["policy","condition","bin"]):
            case=q.groupby("case_id")[numeric].mean()
            bb=bootstrap(len(case),reps,seed+int(i))
            mean,lo,hi=interval(case[numeric].to_numpy(),bb)
            for j,m in enumerate(numeric):sensitivity.append(dict(factor=factor,bin=int(i),
                midpoint=(bins[i]+bins[i+1])/2,bin_low=bins[i],bin_high=bins[i+1],policy=pol,condition=cond,
                metric=m,mean=mean[j],lo=lo[j],hi=hi[j],case_clusters=len(case),profiles=len(q)))
    sen=pd.DataFrame(sensitivity);sen.to_csv(folder/"profile_sensitivity.csv",index=False)
    styles=term.groupby(["case_id","policy","condition","goal_style"])[numeric].mean().reset_index()
    styles.groupby(["policy","condition","goal_style"])[numeric].mean().reset_index().to_csv(folder/"goal_style_summary.csv",index=False)
    term.groupby(["policy","condition","status"]).size().rename("count").reset_index().to_csv(folder/"outcomes.csv",index=False)
    plot(folder,cv,ef,hf,sen,policies)
    # Small self-contained analysis archive, including actual prefix rows
    # and all exact plotting inputs. Original per-trial traces stay in cases.
    bundle=folder/"explanation_quality_results.zip"
    with ZipFile(bundle,"w",ZIP_DEFLATED) as z:
        for f in sorted(folder.iterdir()):
            if f.is_file() and f!=bundle:z.write(f,f.name)
    print(json.dumps({k:v for k,v in summary.items() if k!="source_case_markers"},indent=2),flush=True)
    print("Analysis:",folder,flush=True)
    return folder

def plot(folder,cv,ef,hf,sen,policies):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.spines.top":False,
        "axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42,"ps.fonttype":42})
    def line(ax,d,pol,y="mean",scale=1):
        if d.empty:return
        x=d.iloc[:,d.columns.get_loc("budget" if "budget" in d.columns else "midpoint")].to_numpy(dtype=float)
        ax.fill_between(x,d.lo.to_numpy(dtype=float)*scale,d.hi.to_numpy(dtype=float)*scale,color=COLORS[pol],alpha=.14,lw=0)
        ax.plot(x,d[y].to_numpy(dtype=float)*scale,color=COLORS[pol],label=LABELS[pol],lw=2 if pol=="adaptive" else 1.2)
    def finish(fig,axs,name):
        h,l=axs[0].get_legend_handles_labels()
        if h:fig.legend(h,l,loc="lower center",ncol=3,bbox_to_anchor=(.5,-.025))
        for ax in axs:ax.grid(axis="y",alpha=.22)
        fig.subplots_adjust(bottom=.24,wspace=.27)
        for ext in ("pdf","png"):fig.savefig(folder/(name+"."+ext),bbox_inches="tight",dpi=300)
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.55),sharey=True)
    for ax,cond in zip(axs,("informative","withheld")):
        for pol in policies:line(ax,cv[(cv.axis=="moves")&(cv.policy==pol)&(cv.condition==cond)&(cv.metric=="context_utility")],pol,scale=100)
        ax.set(title=cond.capitalize()+" confirmations",xlabel="Formal move budget",ylabel="Context-specific task utility (%)" if ax==axs[0] else "")
    finish(fig,axs,"01_context_utility_by_budget")
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.55))
    for pol in policies:
        line(axs[0],hf[(hf.axis=="moves")&(hf.policy==pol)&(hf.metric=="context_utility")],pol,"informative_minus_withheld",100)
        line(axs[1],cv[(cv.axis=="moves")&(cv.policy==pol)&(cv.condition=="informative")&(cv.metric=="request_fulfilment")],pol,scale=100)
    axs[0].axhline(0,color="gray",lw=.8);axs[0].set(xlabel="Formal move budget",ylabel="Feedback impact (pp)",title="Value of informative feedback")
    axs[1].set(xlabel="Formal move budget",ylabel="Requests fulfilled (%)",title="Response fulfilment")
    finish(fig,axs,"02_feedback_and_request_fulfilment")
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.5),sharey=True)
    for ax,factor in zip(axs,("acquisition","noise","prior")):
        for pol in policies:line(ax,sen[(sen.factor==factor)&(sen.policy==pol)&(sen.condition=="informative")&(sen.metric=="context_utility")].sort_values("midpoint"),pol,scale=100)
        ax.set(xlabel=factor.capitalize()+" probability",title=factor.capitalize(),ylabel="Terminal context utility (%)" if ax==axs[0] else "")
    finish(fig,axs,"03_recipient_sensitivity")
    fig,axs=plt.subplots(1,2,figsize=(8.7,3.55))
    for pol in policies:
        line(axs[0],cv[(cv.axis=="presentations")&(cv.policy==pol)&(cv.condition=="informative")&(cv.metric=="context_gain")],pol,scale=100)
        line(axs[1],cv[(cv.axis=="moves")&(cv.policy==pol)&(cv.condition=="informative")&(cv.metric=="worst_topic")],pol,scale=100)
    axs[0].set(xlabel="Presentation budget",ylabel="Context utility gain (pp)",title="Utility gained per presentation")
    axs[1].set(xlabel="Formal move budget",ylabel="Lowest requested-topic score (%)",title="Weakest requested topic")
    finish(fig,axs,"04_utility_and_weakest_topic")

    fig,axs=plt.subplots(1,2,figsize=(8.7,3.55))
    for pol in policies:
        line(axs[0],cv[(cv.axis=="moves")&(cv.policy==pol)&(cv.condition=="informative")&(cv.metric=="need_targeting")],pol,scale=100)
        line(axs[1],cv[(cv.axis=="moves")&(cv.policy==pol)&(cv.condition=="informative")&(cv.metric=="unneeded_presentations")],pol)
    axs[0].set(xlabel="Formal move budget",ylabel="Need-targeting score (%)",title="Discretionary presentations with unmet needs",ylim=(0,105))
    axs[1].set(xlabel="Formal move budget",ylabel="Mean number of presentations",title="Already-mastered topic presentations")
    finish(fig,axs,"05_need_targeting_and_redundancy")
