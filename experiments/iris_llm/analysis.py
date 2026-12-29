"""Partial-safe matched summaries, paired inference and publication plots."""
from pathlib import Path
import json
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
import pandas as pd
from experiments.iris.iris_benchmark import write_json
from .api import Ledger
from .runner import TREATMENTS,SCHEMA,CHECKPOINTS,validate_trial

LABELS=dict(full="Adaptive QBAF",static="Static",reactive="Reactive",numeric="EWMA")
COLORS=dict(full="#087d85",static="#777777",reactive="#a04569",numeric="#476ca5")
METRICS=("accuracy","transfer_accuracy","accuracy_at_20_moves","accuracy_at_40_moves","mae","moves","xa_words",
         "checks","positive","negative","presentations","eum_goal_success")


def checkpoint(events,budget):
    # The original evaluator records changed measured prefixes and the
    # terminal prefix. Identical measurements were omitted, not interpolated.
    return next(e for e in reversed(events) if e[0]<=budget)


def boot(v,W):
    x=np.asarray(v,float);b=W@x/len(x)
    return float(x.mean()),float(np.quantile(b,.025)),float(np.quantile(b,.975))


def holm(pvals,total=3):
    """Adjustment for all predeclared primary contrasts, including any undefined ones."""
    valid=sorted(((i,p) for i,p in enumerate(pvals) if p is not None),key=lambda x:x[1])
    out=[None]*len(pvals);prev=0
    for j,(i,p) in enumerate(valid):
        prev=max(prev,min(1,(total-j)*p));out[i]=prev
    return out


def paired_stats(df,complete,seed=20261226,reps=2000):
    """One row per original case/treatment. All primary comparisons matched."""
    n=df.case_index.nunique()
    if not n:return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    from scipy.stats import ttest_1samp
    rng=np.random.default_rng(seed);W=rng.multinomial(n,np.full(n,1/n),size=reps)
    terminal=[];contrasts=[];case_diffs=[]
    for metric in METRICS:
        wide=df.pivot(index="case_index",columns="treatment",values=metric).sort_index()
        for t in TREATMENTS:
            v=wide[t].to_numpy(float)
            if np.isnan(v).all():continue
            if not np.isfinite(v).all():raise ValueError("Partially absent metric")
            a,l,h=boot(v,W)
            terminal.append(dict(treatment=t,metric=metric,cases=n,estimate=a,ci_low=l,ci_high=h))
        for t in TREATMENTS[1:]:
            v=(wide["full"]-wide[t]).to_numpy(float)
            if np.isnan(v).all():continue
            if not np.isfinite(v).all():raise ValueError("Partially absent contrast")
            a,l,h=boot(v,W)
            p=None
            if complete and metric=="accuracy" and n>=2:
                sd=float(np.std(v,ddof=1))
                if sd>1e-14:p=float(ttest_1samp(v,0).pvalue)
                elif np.allclose(v,0):p=1.0
                # Nonzero constant differences have no estimated sampling variance.
            contrasts.append(dict(treatment="full",reference=t,metric=metric,cases=n,difference=a,ci_low=l,ci_high=h,
                                  wins=int((v>1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),losses=int((v< -1e-12).sum()),
                                  p_paired_t=p,p_holm=None))
            case_diffs.extend(dict(case_index=int(i),reference=t,metric=metric,difference=float(d)) for i,d in zip(wide.index,v))
    prim=[r for r in contrasts if r["metric"]=="accuracy"]
    for r,p in zip(prim,holm([r["p_paired_t"] for r in prim])):r["p_holm"]=p
    return pd.DataFrame(terminal),pd.DataFrame(contrasts),pd.DataFrame(case_diffs)


def figures(out,terminal,contrasts,curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,
        "axes.spines.right":False,"axes.linewidth":.6,"grid.linewidth":.5,"legend.fontsize":7})
    fig,ax=plt.subplots(2,1,figsize=(3.45,3.8),sharex=True)
    for a,m,title in zip(ax,("accuracy","transfer_accuracy"),("All tasks","Compositional tasks")):
        for t in TREATMENTS:
            d=curves[(curves.treatment==t)&(curves.metric==m)]
            a.errorbar(d.move_budget,d.estimate,yerr=[np.maximum(d.estimate-d.ci_low,0),np.maximum(d.ci_high-d.estimate,0)],
                color=COLORS[t],marker="o",ms=3,linestyle="none",capsize=2,label=LABELS[t])
        a.set_title(title,loc="left");a.set_ylabel("Accuracy");a.set_ylim(-.03,1.05);a.yaxis.set_major_formatter(PercentFormatter(1));a.grid(axis="y",alpha=.4)
    ax[1].set_xticks(CHECKPOINTS);ax[1].set_xlabel("Formal move budget (observed checkpoints)")
    fig.legend(*ax[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.18,right=.98,bottom=.18,top=.95,hspace=.35)
    save(fig,out/"llm_prefix_accuracy");plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(6.9,1.75),sharey=True)
    for a,m,title in zip(axs,("accuracy","transfer_accuracy"),("All tasks","Compositional tasks")):
        d=contrasts[contrasts.metric==m].set_index("reference").loc[list(TREATMENTS[1:])]
        v=d.difference.to_numpy()*100;lo=d.ci_low.to_numpy()*100;hi=d.ci_high.to_numpy()*100
        a.errorbar(v,np.arange(3),xerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt="o",color=COLORS["full"],capsize=2)
        a.axvline(0,color="#999",lw=.8);a.set_yticks(range(3),[LABELS[t] for t in TREATMENTS[1:]])
        a.set_title(title,loc="left");a.set_xlabel("QBAF − comparator (pp)");a.grid(axis="x",alpha=.4)
    axs[0].invert_yaxis()
    fig.subplots_adjust(left=.16,right=.98,bottom=.31,top=.85,wspace=.15)
    save(fig,out/"llm_paired_contrasts");plt.close(fig)
    fig,a=plt.subplots(figsize=(3.45,2.4))
    for t in TREATMENTS:
        q=terminal[terminal.treatment==t].set_index("metric")
        x=q.loc["xa_words"];y=q.loc["accuracy"]
        a.errorbar(x.estimate,y.estimate,xerr=[[max(0,x.estimate-x.ci_low)],[max(0,x.ci_high-x.estimate)]],
                   yerr=[[max(0,y.estimate-y.ci_low)],[max(0,y.ci_high-y.estimate)]],fmt="o",color=COLORS[t],capsize=2,label=LABELS[t])
    a.set_xlabel("Terminal explainer words");a.set_ylabel("Terminal task accuracy");a.yaxis.set_major_formatter(PercentFormatter(1))
    a.grid(alpha=.3);a.legend(frameon=False,fontsize=6.5,ncol=2,loc="upper center",bbox_to_anchor=(.5,-.21))
    fig.subplots_adjust(bottom=.32,left=.18,right=.98,top=.96)
    save(fig,out/"llm_accuracy_cost");plt.close(fig)


def save(fig,path):
    for suffix in (".pdf",".png"):fig.savefig(path.with_suffix(suffix),bbox_inches="tight",dpi=300)


def analyze(out):
    out=Path(out).resolve()
    plan=json.loads((out/"plan.json").read_text(encoding="utf-8"))
    if plan["schema"]!=SCHEMA or plan["treatments"]!=list(TREATMENTS):raise ValueError("Unrecognized study design")
    pricing=json.loads((out/"pricing.json").read_text(encoding="utf-8"))
    ledger=Ledger(out/"api_attempts.jsonl",10**12,pricing["rates_per_million"])
    analysis=out/"analysis";analysis.mkdir(exist_ok=True)
    rows=[];coverage=[];prefix=[]
    for c in plan["cases"]:
        cp=out/"cases"/c["id"];status={}
        for t in TREATMENTS:
            p=cp/t/"complete.json";status[t]=p.exists()
            if not p.exists():continue
            case=json.loads((cp/"case.json").read_text(encoding="utf-8"))
            b=validate_trial(p,case,t,plan["model"],ledger);r=b["result"]
            md=case["metadata"]
            if md["case_actual_class"]!=c["actual_class"] or (md["case_index"],md["repeat"],md["fold"])!=(c["case_index"],c["repeat"],c["fold"]) or md["provenance"]["train_indices"]!=c["train"] or md["provenance"]["test_indices"]!=c["test"]:
                raise ValueError("Case identity does not match planned fold")
            row=dict(case_index=c["case_index"],fold=c["fold"],actual_class=md["case_actual_class"],scope=b["scope"],
                     replay_verified=b["replay_verified"],**{k:v for k,v in r.items() if k not in ("events","task_marks","topic_scores")})
            for k in (20,40):row[f"accuracy_at_{k}_moves"]=checkpoint(r["events"],k)[3]
            rows.append(row)
            for k in CHECKPOINTS:
                v=checkpoint(r["events"],k)
                prefix.append(dict(case_index=c["case_index"],treatment=t,move_budget=k,accuracy=v[3],transfer_accuracy=v[4],mae=v[5]))
        coverage.append(dict(case_index=c["case_index"],fold=c["fold"],**status,matched=all(status.values())))
    cov=pd.DataFrame(coverage);cov.to_csv(analysis/"coverage.csv",index=False)
    ids=set(cov[cov.matched].case_index);n=len(ids)
    complete=n==len(plan["cases"]);df=pd.DataFrame(rows)
    df.to_csv(analysis/"completed_trials.csv",index=False)
    report=dict(schema=SCHEMA,model=plan["model"],planned_cases=len(plan["cases"]),matched_cases=n,
                expected_trials=plan["expected_trials"],completed_trials=len(rows),complete=complete,
                primary_p_values_enabled=complete,usage=ledger.summary(),
                scope="Only complete four-treatment cases enter comparisons, including formal aborts. Case bootstrap, conditional on observed held-out predictions and model snapshot. "
                "Paired two-sided t tests only on completed planned terminal primary accuracy; Holm across three contrasts. Shared trained folds and single stochastic realization limit generalization. "
                "Checkpoint values are measured or a carried-forward terminal/unchanged measurement, not interpolation. No human comprehension inference.")
    if n:
        paired=df[df.case_index.isin(ids)].copy()
        if len(paired)!=n*len(TREATMENTS):raise ValueError("Incomplete pairing")
        paired.to_csv(analysis/"matched_trials.csv",index=False)
        terminal,contrasts,case_diffs=paired_stats(paired,complete,plan["analysis_seed"],plan["bootstrap_reps"])
        terminal.to_csv(analysis/"terminal_summary.csv",index=False);contrasts.to_csv(analysis/"paired_contrasts.csv",index=False)
        case_diffs.to_csv(analysis/"case_differences.csv",index=False)
        P=pd.DataFrame(prefix);P=P[P.case_index.isin(ids)]
        rng=np.random.default_rng(plan["analysis_seed"]);W=rng.multinomial(n,np.full(n,1/n),size=plan["bootstrap_reps"])
        curves=[]
        for (t,k),g in P.groupby(["treatment","move_budget"]):
            for m in ("accuracy","transfer_accuracy","mae"):
                v=g.sort_values("case_index")[m].to_numpy(float)
                if np.isnan(v).all():continue
                a,l,h=boot(v,W);curves.append(dict(treatment=t,move_budget=k,metric=m,cases=n,estimate=a,ci_low=l,ci_high=h))
        C=pd.DataFrame(curves);C.to_csv(analysis/"checkpoint_summary.csv",index=False)
        figures(analysis,terminal,contrasts,C)
    write_json(analysis/"summary.json",report)
    # Package exact raw receipts and full traces with analysis; never credentials.
    archive=out/"iris_llm_study_results.zip";tmp=archive.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in (out/"plan.json",out/"provenance.json",out/"pricing.json",out/"progress.json",out/"api_attempts.jsonl"):
            if p.exists():z.write(p,p.relative_to(out))
        for directory in (out/"cases",analysis):
            if directory.exists():
                for p in sorted(directory.rglob("*")):
                    if p.is_file() and p.suffix!=".tmp":z.write(p,p.relative_to(out))
    tmp.replace(archive)
    print(json.dumps(report,indent=2),flush=True)
    return report
