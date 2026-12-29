"""Case-paired descriptive results and publication figures for the task benchmark."""
from __future__ import annotations
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from experiments.iris.iris_benchmark import file_sha, write_json
from experiments.iris.iris_benchmark_analysis import intervals, style, save
from experiments.iris.iris_task_evaluation import SCHEMA, validated_marker
from experiments.iris.iris_task_execution import TREATMENT_NAMES, MOVE_BUDGETS, WORD_BUDGETS, PRESENT_BUDGETS
from experiments.iris.iris_benchmark_engine import TREATMENTS
from experiments.iris.iris_task_policies import CONTROLS

AXES={"moves":np.asarray(MOVE_BUDGETS),"xa_words":np.asarray(WORD_BUDGETS),"presentations":np.asarray(PRESENT_BUDGETS)}
CURVE_METRICS=("accuracy","transfer_accuracy","mae","answered")
INDEXES={"accuracy":3,"transfer_accuracy":4,"mae":5,"answered":6}
TERMINAL=("accuracy","transfer_accuracy","answered","mae","initial_accuracy","moves","xa_words","ua_words","presentations","checks",
          "operations","coverage_success","eum_goal_success","execution_seconds","accuracy_at_20_moves","accuracy_at_400_words",
          "transfer_at_400_words","accuracy_auc_moves","accuracy_auc_words","attained_80pct")
SCOPE=("Pointwise 95% case-cluster bootstrap intervals over original Iris row IDs, maintaining matched treatments, folds and streams; "
       "conditional descriptive uncertainty, not human or population inference. Every task counts once in primary accuracy; transfer "
       "accuracy uses the designated compositional-task subset. MAE averages absolute differences between a strategy's topic-level "
       "estimate and independently graded topic-task accuracy; a missing estimate is not assigned zero. Word budgets count XA utterances "
       "including confirmations; zero-word moves at a budget are retained. Completed runs carry forward their terminal scores. "
       "No evaluation is given to the learner; no selection on formal success. AUC is normalized trapezoidal area over the declared prefix grid.")
LABELS={"full":"Adaptive (QBAF)","without_pen":"No PEN","without_nep":"No NEP","without_both":"No PEN/NEP",
        "without_remedy":"No remedy","fixed_threshold":"Fixed + EUM stop","fixed_twice":"Fixed two-pass",
        "static":"Static","fixed_no_eum":"Fixed (no EUM)","reactive":"Reactive","numeric":"EWMA"}
COLORS={"full":"#087d85","without_pen":"#be6947","without_nep":"#6479a8","without_both":"#835058",
        "without_remedy":"#4e8f62","fixed_threshold":"#b58a37","fixed_twice":"#8870a8",
        "static":"#777777","fixed_no_eum":"#bb9040","reactive":"#a04569","numeric":"#476ca5"}
STYLES={"full":"-","without_pen":"--","without_nep":"-.","without_both":":","without_remedy":"--",
        "fixed_threshold":"-","fixed_twice":"-.","static":":","fixed_no_eum":"--","reactive":"-.","numeric":"--"}


def validate(out):
    m=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema")!=SCHEMA or not m.get("complete"):raise ValueError("Only complete experiments may be analyzed")
    for n in ("plan","provenance"):
        if file_sha(out/(n+".json"))!=m[n+"_sha256"]:raise ValueError("Plan/provenance integrity mismatch")
    for n,h in m["fold_hashes"].items():
        if file_sha(out/"folds"/n)!=h:raise ValueError("Fold hash mismatch")
    plan=json.loads((out/"plan.json").read_text(encoding="utf-8"))
    for n,h in m["case_markers"].items():
        path=out/"cases"/n
        if file_sha(path/"complete.json")!=h or not validated_marker(path,plan["streams_per_case"]*len(TREATMENT_NAMES)):raise ValueError("Invalid case")
    if len(m["case_markers"])!=m["expected_cases"]:raise ValueError("Case count mismatch")
    return m,plan


def prefix_curves(events):
    v=np.asarray(events,float)
    if v.ndim!=2 or v.shape[1]!=7 or not np.all(v[0,:3]==0) or (np.diff(v[:,:3],axis=0)<0).any():
        raise ValueError("Malformed prefix sequence")
    if not np.isfinite(v[:,[3,4,6]]).all() or (v[:,3:]>1).any() or (v[:,3:]<0).any():
        raise ValueError("Invalid external accuracy")
    if not (np.isnan(v[:,5]).all() or np.isfinite(v[:,5]).all()):raise ValueError("Partial estimate sequence")
    out={}
    for j,(axis,budget) in enumerate(AXES.items()):
        ix=np.searchsorted(v[:,j],budget,side="right")-1
        for metric,col in INDEXES.items():
            if metric=="mae" and np.isnan(v[:,col]).all():continue
            out[axis,metric]=v[ix,col]
    return out


def add_cell(cells,key,curves,values):
    c=cells.setdefault(key,dict(n=0,curves={},sum={},count={}))
    c["n"]+=1
    for k,v in curves.items():
        if k not in c["curves"]:c["curves"][k]=np.zeros_like(v)
        c["curves"][k]+=v
    for k,v in values.items():
        if pd.notna(v):
            c["sum"][k]=c["sum"].get(k,0)+float(v)
            c["count"][k]=c["count"].get(k,0)+1


def collect(out,m,plan):
    cells={};cases=[];n=0;audits=0;statuses={};n_tasks=0;task_totals={}
    trap=getattr(np,"trapezoid",None) or np.trapz
    for case_name in sorted(m["case_markers"]):
        p=out/"cases"/case_name;case=json.loads((p/"case.json").read_text(encoding="utf-8"))
        md=case["metadata"];df=pd.read_csv(p/"trials.csv.gz")
        expected={(t,s) for t in TREATMENT_NAMES for s in range(plan["streams_per_case"])}
        if len(df)!=len(expected) or set(zip(df.treatment,df.stream))!=expected:raise ValueError("Trial pairing mismatch")
        if (df.groupby("stream").paired_key.nunique()!=1).any() or (df.groupby("stream")["level"].nunique()!=1).any():raise ValueError("Stream mismatch")
        if not (df.faithful==1).all() or not case["all_tasks_answerable"]:raise ValueError("Invalid trial or task bank")
        if not (df.case_index==md["case_index"]).all() or not (df.scope==md["scope"]).all() or not (df.repeat==md["repeat"]).all() or not (df.fold==md["fold"]).all():raise ValueError("Scope mismatch")
        recorded=json.loads((p/"audits.json").read_text(encoding="utf-8"))
        if int(df.sampled_audit.sum())!=len(recorded):raise ValueError("Audit count mismatch")
        for a in recorded:
            it=df[(df.treatment==a["treatment"])&(df.stream==a["stream"])]
            if len(it)!=1 or it.trace_sha256.iloc[0]!=a["trace_sha256"] or not a["replay_verified"]:raise ValueError("Replay integrity mismatch")
        audits+=len(recorded)
        for row in df.itertuples(index=False):
            events=json.loads(row.events);curves=prefix_curves(events)
            bits=row.task_marks
            if not isinstance(bits,str) or not bits.startswith("b") or len(bits)!=len(case["tasks"])+1 or set(bits[1:])-{"0","1"}:
                raise ValueError("Malformed task marks")
            marks=list(map(int,bits[1:]))
            if not np.isclose(np.mean(marks),row.accuracy):raise ValueError("Task marks and external score disagree")
            transfer=[v for task,v in zip(case["tasks"],marks) if task["query"]["group"]=="transfer"]
            if not np.isclose(np.mean(transfer),row.transfer_accuracy):raise ValueError("Transfer marks mismatch")
            for task,v in zip(case["tasks"],marks):
                q=task["query"]
                for lev in ("pooled",row.level):
                    k=(lev,row.treatment,q["id"],q["group"]=="transfer")
                    pair=task_totals.setdefault(k,[0,0]);pair[0]+=v;pair[1]+=1
            end=events[-1]
            if end[:3]!=[row.moves,row.xa_words,row.presentations] or not np.allclose(end[3:5],[row.accuracy,row.transfer_accuracy]):raise ValueError("Terminal results differ")
            if row.treatment in CONTROLS and pd.notna(row.eum_goal_success):raise ValueError("Control must not claim EUM goal")
            if row.treatment not in CONTROLS and pd.isna(row.eum_goal_success):raise ValueError("Missing EUM goal status")
            if row.treatment in ("static","fixed_no_eum") and pd.notna(row.mae):raise ValueError("Non-estimating baseline must not have MAE")
            values={k:getattr(row,k) for k in TERMINAL if hasattr(row,k)}
            values.update(accuracy_at_20_moves=curves["moves","accuracy"][20],
                          accuracy_at_400_words=curves["xa_words","accuracy"][20],
                          transfer_at_400_words=curves["xa_words","transfer_accuracy"][20],
                          accuracy_auc_moves=trap(curves["moves","accuracy"],AXES["moves"])/AXES["moves"][-1],
                          accuracy_auc_words=trap(curves["xa_words","accuracy"],AXES["xa_words"])/AXES["xa_words"][-1],
                          attained_80pct=int(any(e[3]>=.8 for e in events)))
            for level in ("pooled",row.level):
                add_cell(cells,(int(row.case_index),level,row.treatment),curves,values)
            statuses[row.treatment,row.status]=statuses.get((row.treatment,row.status),0)+1
        n+=len(df);n_tasks+=len(case["tasks"])
        cases.append(dict(case_index=md["case_index"],repeat=md["repeat"],fold=md["fold"],actual_class=md["case_actual_class"],
                          predicted_class=md["case_predicted_class"],prediction_correct=md["prediction_correct"],topics=len(case["topic_ids"]),
                          tasks=len(case["tasks"]),transfer_tasks=sum(t["query"]["group"]=="transfer" for t in case["tasks"])))
    if n!=m["expected_rows"]:raise ValueError("Total run count mismatch")
    return cells,pd.DataFrame(cases),pd.DataFrame([dict(level=l,treatment=t,task=q,transfer=tr,correct=v[0],evaluated=v[1],accuracy=v[0]/v[1]) for (l,t,q,tr),v in sorted(task_totals.items())]),dict(runs=n,sampled_replays=audits,task_instances=n_tasks,
                                          statuses=[dict(treatment=t,status=s,count=v) for (t,s),v in sorted(statuses.items())])


def summarize(cells,plan):
    rng=np.random.default_rng(plan["seed"]+214748)
    terminals=[];curves=[];contrasts=[];clusters=[]
    for level in sorted({l for _,l,_ in cells}):
        ids=sorted({i for i,l,t in cells if l==level})
        W=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=plan["bootstrap_reps"])
        means={};curve_mats={}
        for treatment in TREATMENT_NAMES:
            cs=[cells[i,level,treatment] for i in ids];n=sum(c["n"] for c in cs)
            means[treatment]={}
            row_list=[dict(case_index=i,level=level,treatment=treatment,runs=c["n"]) for i,c in zip(ids,cs)]
            for m in TERMINAL:
                if all(m not in c["sum"] for c in cs):continue
                if any(c["count"].get(m)!=c["n"] for c in cs):raise ValueError(f"Partial metric {m}")
                x=np.array([c["sum"][m]/c["n"] for c in cs]);means[treatment][m]=x
                a,b,c=intervals(x,W)
                terminals.append(dict(level=level,treatment=treatment,metric=m,cases=len(ids),runs=n,estimate=a,ci_low=b,ci_high=c,pooled_mean=sum(c["sum"][m] for c in cs)/n))
                for row,value in zip(row_list,x):row[m]=value
            for (axis,metric) in cs[0]["curves"]:
                X=np.array([c["curves"][axis,metric]/c["n"] for c in cs]);curve_mats[treatment,axis,metric]=X
                a,b,c=intervals(X,W)
                for k,v,lo,hi in zip(AXES[axis],a,b,c):
                    curves.append(dict(level=level,treatment=treatment,axis=axis,metric=metric,budget=int(k),cases=len(ids),runs=n,estimate=v,ci_low=lo,ci_high=hi))
                for row,vals in zip(row_list,X):row[axis+"__"+metric]=json.dumps(vals.tolist(),separators=(",",":"))
            clusters.extend(row_list)
        for t in TREATMENT_NAMES:
            if t=="full":continue
            n=sum(cells[i,level,t]["n"] for i in ids)
            for m,x in means[t].items():
                if m not in means["full"]:continue
                a,b,c=intervals(x-means["full"][m],W)
                contrasts.append(dict(level=level,treatment=t,reference="full",metric=m,cases=len(ids),paired_runs=n,difference=a,ci_low=b,ci_high=c))
    return pd.DataFrame(terminals),pd.DataFrame(curves),pd.DataFrame(contrasts),pd.DataFrame(clusters)


def curve(ax,curves,axis,metric,treatments):
    subset=curves[(curves.level=="pooled")&(curves.axis==axis)&(curves.metric==metric)]
    for t in treatments:
        g=subset[subset.treatment==t].sort_values("budget")
        if g.empty:continue
        x=g.budget.to_numpy(float);y=g.estimate.to_numpy(float)
        ax.fill_between(x,g.ci_low.to_numpy(float),g.ci_high.to_numpy(float),color=COLORS[t],alpha=.10,linewidth=0)
        ax.plot(x,y,color=COLORS[t],ls=STYLES[t],lw=1.5 if t=="full" else .85,label=LABELS[t])
    ax.set_ylim(bottom=0);ax.set_xlim(0,AXES[axis][-1]);ax.grid(True)
    if metric!="mae":
        ax.set_ylim(0,1.015);ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.set_ylabel({"accuracy":"Task accuracy","transfer_accuracy":"Transfer accuracy","mae":"Estimation MAE","answered":"Answer rate"}[metric])


def stacked(out,curves,name,treatments,axis1,metric1,axis2,metric2,titles):
    fig,ax=plt.subplots(2,1,figsize=(3.45,4.35 if len(treatments)>5 else 4.0))
    fig.subplots_adjust(left=.18,right=.98,top=.94,bottom=.34 if len(treatments)>5 else .30,hspace=.57)
    for a,axis,metric,title in zip(ax,(axis1,axis2),(metric1,metric2),titles):
        curve(a,curves,axis,metric,treatments)
        a.set_title(title,loc="left");a.set_xlabel({"moves":"Formal moves","xa_words":"Explainer words","presentations":"Presentations"}[axis])
    fig.legend(*ax[0].get_legend_handles_labels(),ncol=2,loc="lower center",bbox_to_anchor=(.5,.015),frameon=False,columnspacing=.8,handlelength=2.3)
    save(fig,out,name)


def plots(out,summary,curves,contrasts):
    style()
    controls=("full",*CONTROLS)
    stacked(out,curves,"iris_task_performance",controls,"xa_words","accuracy","xa_words","mae",
            ("(a) External task accuracy","(b) Understanding estimation error"))
    stacked(out,curves,"iris_task_ablation",tuple(TREATMENTS),"moves","accuracy","xa_words","transfer_accuracy",
            ("(a) External task accuracy","(b) Compositional task accuracy"))
    stacked(out,curves,"iris_task_budget_controls",controls,"moves","accuracy","presentations","transfer_accuracy",
            ("(a) Accuracy by dialogue length","(b) Accuracy by presentations"))
    fig,ax=plt.subplots(1,2,figsize=(7,3.2),sharey=True)
    fig.subplots_adjust(left=.23,right=.98,top=.90,bottom=.16,wspace=.31)
    names=[t for t in TREATMENT_NAMES if t!="full"]
    for a,m,title in zip(ax,("accuracy_at_400_words","transfer_at_400_words"),("All tasks","Compositional tasks")):
        d=contrasts[(contrasts.level=="pooled")&(contrasts.metric==m)].set_index("treatment").loc[names]
        x=d.difference.to_numpy()*100;lo=d.ci_low.to_numpy()*100;hi=d.ci_high.to_numpy()*100
        for j,t in enumerate(names):
            a.errorbar(x[j],j,xerr=[[max(0,x[j]-lo[j])],[max(0,hi[j]-x[j])]],fmt="o",ms=3.6,capsize=2,color=COLORS[t])
        a.axvline(0,color="#777",ls="--",lw=.8);a.grid(axis="x")
        a.set_yticks(range(len(names)),[LABELS[t] for t in names]);a.set_ylim(len(names)-.5,-.5)
        a.set_title(title);a.set_xlabel("Difference vs adaptive (pp)")
    lim=max(1,max(abs(v) for a in ax for v in a.get_xlim()))
    for a in ax:a.set_xlim(-lim,lim)
    save(fig,out,"iris_task_paired")
    fig,ax=plt.subplots(figsize=(3.45,2.65))
    d=summary[(summary.level=="pooled")&summary.metric.isin(["accuracy","xa_words"])].pivot(index="treatment",columns="metric",values="estimate")
    for t in TREATMENT_NAMES:
        ax.scatter(d.loc[t,"xa_words"],d.loc[t,"accuracy"],s=23,color=COLORS[t],label=LABELS[t],marker="o" if t in controls else "x")
    ax.set(xlabel="Mean explainer words",ylabel="Terminal task accuracy",ylim=(0,1.02))
    ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0));ax.grid(True)
    ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False,fontsize=6)
    save(fig,out,"iris_task_efficiency")


def analyze(output):
    out=Path(output).resolve();m,plan=validate(out)
    cells,cases,task_metrics,counts=collect(out,m,plan)
    terminal,curves,contrasts,clusters=summarize(cells,plan)
    d=out/"analysis";d.mkdir(exist_ok=True)
    terminal.to_csv(d/"terminal_summary.csv",index=False);curves.to_csv(d/"prefix_curves.csv",index=False)
    contrasts.to_csv(d/"paired_contrasts.csv",index=False);clusters.to_csv(d/"case_cluster_metrics.csv.gz",index=False,compression="gzip")
    cases.to_csv(d/"cases.csv",index=False);task_metrics.to_csv(d/"task_accuracy.csv",index=False)
    plots(d,terminal,curves,contrasts)
    report=dict(**counts,case_model_pairs=len(cases),distinct_original_rows=int(cases.case_index.nunique()),
                predictive_accuracy=float(cases.prediction_correct.mean()),task_count_range=[int(cases.tasks.min()),int(cases.tasks.max())],
                mode=plan["mode"],scope=SCOPE)
    write_json(d/"summary.json",report)
    write_json(d/"analysis_manifest.json",dict(source_manifest_sha256=file_sha(out/"manifest.json"),sha256={p.name:file_sha(p) for p in d.iterdir() if p.is_file() and p.name!="analysis_manifest.json"}))
    archive=out/"iris_task_paper_results.zip"
    with ZipFile(archive,"w",ZIP_DEFLATED) as z:
        for name in ("plan.json","provenance.json","manifest.json"):z.write(out/name,name)
        for p in sorted(d.iterdir()):
            if p.is_file():z.write(p,"analysis/"+p.name)
    print(json.dumps(report,indent=2),flush=True);print("Upload this for the paper:",archive,flush=True)
    return report
