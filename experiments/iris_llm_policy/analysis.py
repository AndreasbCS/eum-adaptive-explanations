"""Partial-safe paired analysis with frozen reference EUM trial records."""
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import numpy as np
import pandas as pd
from experiments.iris.iris_benchmark import write_json
from experiments.iris_llm import runner as original
from experiments.iris_llm.analysis import boot,checkpoint,save
from experiments.iris_llm.api import Ledger,token_usage,usd
from .runner import SCHEMA,TREATMENT,verify_case,verify_reference,validate_policy_trial,read

POLICIES=("full",TREATMENT)
LABELS={"full":"EUM-based",TREATMENT:"LLM-policy"}
COLORS={"full":"#087d85",TREATMENT:"#a04569"}
COMPARABLE=("accuracy","transfer_accuracy","accuracy_at_20_moves","accuracy_at_40_moves","moves","xa_words",
            "checks","positive","negative","presentations","coverage_success","api_attempts","selector_calls",
            "known_input_tokens","known_output_tokens","known_usd")
GROUPS=("Prediction / reference","Feature attribution","Attribution causality","Counterfactual","Compositional")


def task_group(q):
    k=q["id"]
    if q["group"]=="transfer":return GROUPS[4]
    if k=="attribution_causal":return GROUPS[2]
    if k.startswith("cf_"):return GROUPS[3]
    if k.startswith(("value_","sign_","magnitude_")):return GROUPS[1]
    if k in ("class","prediction","reference","reconstruction","total_shift","reference_meaning"):return GROUPS[0]
    raise ValueError(f"Unclassified task: {k}")


def usage_by_trial(ledger):
    by={}
    for i,a in ledger.attempts.items():
        t=a["trial"];z=by.setdefault(t,dict(api_attempts=0,selector_attempts=0,unknown_usage_attempts=0,known_input_tokens=0,known_cached_tokens=0,known_output_tokens=0))
        z["api_attempts"]+=1
        if a["kind"]=="explainer_selection_keyed_v1":z["selector_attempts"]+=1
        u=token_usage(ledger.responses.get(i,{}).get("usage"))
        if u is None:z["unknown_usage_attempts"]+=1
        else:
            for k,v in zip(("known_input_tokens","known_cached_tokens","known_output_tokens"),u):z[k]+=v
    for z in by.values():z["known_usd"]=usd((z["known_input_tokens"],z["known_cached_tokens"],z["known_output_tokens"]),ledger.rates)
    return by


def contrast(v,W,complete=False,primary=False):
    a,l,h=boot(v,W);p=None
    if complete and primary and len(v)>=2:
        from scipy.stats import ttest_1samp
        if np.std(v,ddof=1)>1e-14:p=float(ttest_1samp(v,0).pvalue)
        elif np.allclose(v,0):p=1.
    return dict(difference=a,ci_low=l,ci_high=h,wins=int((v>1e-12).sum()),ties=int((abs(v)<=1e-12).sum()),
                losses=int((v< -1e-12).sum()),p_paired_t=p)


def figures(out,terminal,contrasts,curves,groups):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plt.rcParams.update({"font.size":8,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.linewidth":.6,"grid.linewidth":.5,"legend.fontsize":7})
    fig,ax=plt.subplots(2,1,figsize=(3.45,3.8),sharex=True)
    for a,m,title in zip(ax,("accuracy","transfer_accuracy"),("All tasks","Compositional tasks")):
        for t,offset,marker in (("full",-.32,"o"),(TREATMENT,.32,"s")):
            d=curves[(curves.treatment==t)&(curves.metric==m)]
            a.errorbar(d.move_budget+offset,d.estimate,yerr=[np.maximum(d.estimate-d.ci_low,0),np.maximum(d.ci_high-d.estimate,0)],
                color=COLORS[t],marker=marker,ms=3.5,linestyle="none",capsize=2,label=LABELS[t])
        a.set_title(title,loc="left");a.set_ylabel("Accuracy");a.set_ylim(-.03,1.05);a.yaxis.set_major_formatter(PercentFormatter(1));a.grid(axis="y",alpha=.4)
    ax[1].set_xticks([0,10,20,40]);ax[1].set_xlabel("Formal move budget (observed checkpoints)")
    fig.legend(*ax[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.subplots_adjust(left=.18,right=.98,bottom=.18,top=.95,hspace=.35)
    save(fig,out/"eum_llm_policy_prefix");plt.close(fig)

    fig,axs=plt.subplots(1,2,figsize=(6.95,2.4),gridspec_kw={"width_ratios":[1.25,1]})
    d=groups.set_index("group").loc[list(GROUPS)]
    v=100*d.difference.to_numpy();lo=100*d.ci_low.to_numpy();hi=100*d.ci_high.to_numpy()
    a=axs[0];a.errorbar(v,np.arange(len(d)),xerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt="o",color=COLORS["full"],capsize=2)
    span=max(1.,float(np.max(np.abs(np.r_[lo,hi])))*1.12);a.set_xlim(-span,span)
    a.axvline(0,color="#999",lw=.8);a.set_yticks(range(len(d)),GROUPS);a.invert_yaxis();a.set_xlabel("EUM − LLM-policy (pp)");a.set_title("Task families",loc="left");a.grid(axis="x",alpha=.4)
    a=axs[1]
    for t,marker in (("full","o"),(TREATMENT,"s")):
        q=terminal[terminal.treatment==t].set_index("metric");x=q.loc["xa_words"];y=q.loc["accuracy"]
        a.errorbar(x.estimate,y.estimate,xerr=[[max(0,x.estimate-x.ci_low)],[max(0,x.ci_high-x.estimate)]],yerr=[[max(0,y.estimate-y.ci_low)],[max(0,y.ci_high-y.estimate)]],fmt=marker,color=COLORS[t],capsize=2,label=LABELS[t])
    a.set_xlabel("Terminal explainer words");a.set_ylabel("Task accuracy");a.set_ylim(0,1.03);a.yaxis.set_major_formatter(PercentFormatter(1));a.set_title("Accuracy and verbosity",loc="left");a.grid(alpha=.3);a.legend(frameon=False,fontsize=7)
    fig.subplots_adjust(left=.22,right=.98,bottom=.22,top=.88,wspace=.47)
    save(fig,out/"eum_llm_policy_tasks_cost");plt.close(fig)

    fig,a=plt.subplots(figsize=(3.45,2.3))
    d=contrasts.set_index("metric").loc[["accuracy","transfer_accuracy","accuracy_at_20_moves","accuracy_at_40_moves"]]
    v=d.difference.to_numpy()*100;lo=d.ci_low.to_numpy()*100;hi=d.ci_high.to_numpy()*100
    a.errorbar(v,np.arange(len(d)),xerr=[np.maximum(v-lo,0),np.maximum(hi-v,0)],fmt="o",color=COLORS["full"],capsize=2)
    span=max(1.,float(np.max(np.abs(np.r_[lo,hi])))*1.12);a.set_xlim(-span,span)
    a.axvline(0,color="#999",lw=.8);a.set_yticks(range(len(d)),["Terminal all tasks","Terminal compositional","20 moves","40 moves"]);a.invert_yaxis();a.set_xlabel("EUM − LLM-policy (pp)");a.grid(axis="x",alpha=.4)
    fig.subplots_adjust(left=.40,right=.97,bottom=.24,top=.97)
    save(fig,out/"eum_llm_policy_paired_accuracy");plt.close(fig)


def analyze(reference,out):
    reference=Path(reference).resolve();out=Path(out).resolve()
    if (reference/".run.lock").exists() or (out/".run.lock").exists():raise RuntimeError("Pause both running studies before analyzing")
    plan=read(out/"plan.json")
    if plan["schema"]!=SCHEMA or plan["treatments"]!=list(POLICIES):raise ValueError("Unrecognized policy experiment")
    verify_reference(reference,plan)
    rates=read(out/"pricing.json")["rates_per_million"]
    rl=Ledger(reference/"api_attempts.jsonl",10**12,rates);ll=Ledger(out/"api_attempts.jsonl",10**12,rates)
    meters={"full":usage_by_trial(rl),TREATMENT:usage_by_trial(ll)}
    dirs={"full":reference,TREATMENT:out}
    analysis=out/"analysis";analysis.mkdir(exist_ok=True)
    rows=[];prefix=[];groups=[];coverage=[];ref_files=[]
    for item in plan["cases"]:
        ident=item["id"];i=item["case_index"];done={};cases={}
        for t in POLICIES:
            cp=dirs[t]/"cases"/ident;p=cp/t/"complete.json";done[t]=p.exists()
            if not p.exists():continue
            case=read(cp/"case.json");verify_case(item,case);cases[t]=case
            b=(original.validate_trial(p,case,"full",plan["model"],rl) if t=="full" else validate_policy_trial(p,case,plan["model"],ll));r=b["result"]
            row={k:v for k,v in r.items() if k not in ("events","task_marks","topic_scores")}
            row.update(case_index=i,fold=item["fold"],actual_class=item["actual_class"],scope=b["scope"],
                       replay_verified=b["replay_verified"],selector_calls=b.get("selector_calls",0),**meters[t][b["trial_id"]])
            for k in (20,40):row[f"accuracy_at_{k}_moves"]=checkpoint(r["events"],k)[3]
            rows.append(row)
            for k in plan["checkpoints"]:
                v=checkpoint(r["events"],k);prefix.append(dict(case_index=i,treatment=t,move_budget=k,accuracy=v[3],transfer_accuracy=v[4]))
            marks=b["trace"]["terminal_marks"]
            for q in case["task_bank"]:
                query=q["query"];groups.append(dict(case_index=i,treatment=t,task=query["id"],group=task_group(query),correct=marks[query["id"]]))
            if t=="full":
                ref_files.extend([cp/"case.json",p]+[cp/t/"api_cache"/(key+".json") for key in b["receipts"]])
        if len(cases)==2 and cases["full"]!=cases[TREATMENT]:raise ValueError("Paired case evidence/task bank mismatch")
        coverage.append(dict(case_index=i,fold=item["fold"],**done,matched=all(done.values())))
    cov=pd.DataFrame(coverage);cov.to_csv(analysis/"coverage.csv",index=False);ids=set(cov[cov.matched].case_index);n=len(ids)
    complete=n==len(plan["cases"]);df=pd.DataFrame(rows);df.to_csv(analysis/"completed_trials.csv",index=False)
    report=dict(schema=SCHEMA,model=plan["model"],planned_pairs=len(plan["cases"]),matched_pairs=n,
                complete=complete,completed_reference_trials=int(cov.full.sum()),completed_new_trials=int(cov[TREATMENT].sum()),
                primary_p_values_enabled=complete,new_usage=ll.summary(),
                scope="Only complete matched EUM/LLM-policy pairs are compared. Case-bootstrap intervals are conditional on fixed folds and one stochastic trial per policy. "
                "Primary paired t test only after all planned pairs, one primary contrast; if presented with other study primary contrasts adjust jointly. "
                "Task families and other metrics are secondary descriptive outcomes. No inference about human comprehension. EUM-only metrics undefined for LLM policy.")
    if n:
        paired=df[df.case_index.isin(ids)].copy();paired.to_csv(analysis/"matched_trials.csv",index=False)
        rng=np.random.default_rng(plan["analysis_seed"]);W=rng.multinomial(n,np.full(n,1/n),size=plan["bootstrap_reps"])
        summary=[];contrasts=[];differences=[]
        for m in (*COMPARABLE,"mae","eum_goal_success"):
            wide=paired.pivot(index="case_index",columns="treatment",values=m).sort_index()
            for t in POLICIES:
                v=wide[t].to_numpy(float)
                if np.isnan(v).all():continue
                if not np.isfinite(v).all():raise ValueError("Partially absent metric")
                a,l,h=boot(v,W);summary.append(dict(treatment=t,metric=m,cases=n,estimate=a,ci_low=l,ci_high=h))
            if m not in COMPARABLE or wide.isna().any().any():continue
            v=(wide.full-wide[TREATMENT]).to_numpy(float)
            contrasts.append(dict(metric=m,cases=n,**contrast(v,W,complete,m=="accuracy")))
            differences.extend(dict(case_index=int(i),metric=m,difference=float(d)) for i,d in zip(wide.index,v))
        terminal=pd.DataFrame(summary);C=pd.DataFrame(contrasts);terminal.to_csv(analysis/"terminal_summary.csv",index=False);C.to_csv(analysis/"paired_contrasts.csv",index=False);pd.DataFrame(differences).to_csv(analysis/"case_differences.csv",index=False)
        P=pd.DataFrame(prefix);P=P[P.case_index.isin(ids)];curve=[]
        for (t,k),g in P.groupby(["treatment","move_budget"]):
            for m in ("accuracy","transfer_accuracy"):
                a,l,h=boot(g.sort_values("case_index")[m].to_numpy(float),W);curve.append(dict(treatment=t,move_budget=k,metric=m,cases=n,estimate=a,ci_low=l,ci_high=h))
        curves=pd.DataFrame(curve);curves.to_csv(analysis/"checkpoint_summary.csv",index=False)
        G=pd.DataFrame(groups);G=G[G.case_index.isin(ids)];G.to_csv(analysis/"task_marks.csv",index=False)
        group_rows=[]
        for group,g in G.groupby("group"):
            x=g.groupby(["case_index","treatment"]).correct.mean().unstack().sort_index()
            v=x.full-x[TREATMENT]
            group_rows.append(dict(group=group,cases=n,eum_accuracy=float(x.full.mean()),llm_policy_accuracy=float(x[TREATMENT].mean()),**contrast(v.to_numpy(),W)))
        gr=pd.DataFrame(group_rows);gr.to_csv(analysis/"task_family_contrasts.csv",index=False)
        figures(analysis,terminal,C,curves,gr)
    write_json(analysis/"summary.json",report)
    dest=out/"iris_llm_policy_comparison_results.zip";tmp=dest.with_suffix(".tmp")
    with ZipFile(tmp,"w",ZIP_DEFLATED) as z:
        for p in (out/"plan.json",out/"provenance.json",out/"pricing.json",out/"progress.json",out/"api_attempts.jsonl"):
            if p.exists():z.write(p,p.relative_to(out))
        for d in (out/"cases",analysis):
            if d.exists():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix!=".tmp":z.write(p,p.relative_to(out))
        for p in sorted(set(ref_files+[reference/"plan.json",reference/"provenance.json",reference/"pricing.json",reference/"api_attempts.jsonl"])):
            if p.exists():z.write(p,"reference/"+p.relative_to(reference).as_posix())
    tmp.replace(dest)
    print(json.dumps(report,indent=2),flush=True)
    return report
