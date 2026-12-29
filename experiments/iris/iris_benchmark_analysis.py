"""Case-cluster analysis and paper plots from completed Iris benchmark shards."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiments.ablation.dialogue_ablation_comparison import TREATMENTS
from experiments.iris.iris_benchmark import file_sha, write_json, SCHEMA

LABELS={"full":"Adaptive","without_pen":"Without PEN","without_nep":"Without NEP",
        "without_both":"Without both","without_remedy":"No remedy",
        "fixed_threshold":"Fixed + stop","fixed_twice":"Fixed, two passes"}
COLORS={"full":"#087d85","without_pen":"#be6947","without_nep":"#6479a8",
        "without_both":"#835058","without_remedy":"#4e8f62",
        "fixed_threshold":"#b58a37","fixed_twice":"#8870a8"}
STYLES={"full":"-","without_pen":"--","without_nep":"-.","without_both":":",
        "without_remedy":"--","fixed_threshold":"-","fixed_twice":"-."}
SCOPE=("Pointwise descriptive cluster bootstrap (2.5/97.5 percentiles), resampling original Iris "
       "row IDs and retaining all repeats, feedback streams and matched treatments within each row. "
       "Models share training data; these intervals are conditional descriptive uncertainty, not "
       "independent repeated samples of people or externally valid cognitive estimates. Budget "
       "curves count successful terminal runs with at most k completed assessments; not separate "
       "budget interventions. MAE compares EUM topic-understanding scores with simulated item-mastery "
       "fractions, averaged over all required topics; at k=0 use initial model, thereafter just after "
       "the kth answer, carrying the last assessment snapshot forward at termination. "
       "MAE is defined only for the evidence-conditioned regime.")
BUDGETS=np.arange(37)
TERMINAL=("success","moves","checks","presentations","remedies","operations",
          "execution_seconds","setup_seconds","latent_all_mastered","latent_mean","terminal_mae")


def verify_source(out):
    m=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if m.get("schema_version")!=SCHEMA or not m.get("complete"):
        raise ValueError("Analyze only a complete benchmark")
    if file_sha(out/"plan.json")!=m["plan_sha256"] or file_sha(out/"provenance.json")!=m["provenance_sha256"]:
        raise ValueError("Plan/provenance integrity mismatch")
    for n,h in m["fold_sha256"].items():
        if file_sha(out/"folds"/n)!=h:raise ValueError("Fold hash mismatch")
    for n,h in m["case_markers"].items():
        p=out/"cases"/n
        if file_sha(p/"complete.json")!=h:raise ValueError("Case marker hash mismatch")
        marker=json.loads((p/"complete.json").read_text(encoding="utf-8"))
        for name,val in marker["sha256"].items():
            if file_sha(p/name)!=val:raise ValueError("Case shard hash mismatch")
    if len(m["case_markers"])!=m["expected_cases"]:
        raise ValueError("Case count mismatch")
    return m,json.loads((out/"plan.json").read_text(encoding="utf-8"))


def trace_curves(g,regime):
    count=len(g)
    succ=g.success.to_numpy(dtype=bool)
    checks=g.answers.to_numpy(dtype=int)
    success=((checks[:,None]<=BUDGETS)&succ[:,None]).sum(axis=0).astype(float)
    if regime=="exogenous":
        if g.mae_prefix.notna().any():raise ValueError("Exogenous run cannot have independent latent MAE")
        return success,None
    errors=np.zeros(len(BUDGETS))
    for k,s in zip(checks,g.mae_prefix):
        prefix=np.asarray(json.loads(s),dtype=float)
        if len(prefix)!=k+1 or not np.isfinite(prefix).all() or np.any((prefix<0)|(prefix>1)) or k>36:
            raise ValueError("Invalid latent-error trajectory")
        errors+=prefix[np.minimum(BUDGETS,k)]
    return success,errors


def collect(out,manifest,plan):
    # Accumulate sums per original row ID rather than loading a million runs.
    cluster={};case_meta=[];total=0;status={};audit_count=0;verified=0
    for case_name in sorted(manifest["case_markers"]):
        path=out/"cases"/case_name
        record=json.loads((path/"evidence.json").read_text(encoding="utf-8"))
        md=record["metadata"]
        df=pd.read_csv(path/"trials.csv.gz",keep_default_na=True)
        expected=plan["streams_per_case"]*len(TREATMENTS)
        keys=set(zip(df.treatment,df.stream))
        if (len(df)!=expected or keys!={(t,s) for t in TREATMENTS for s in range(plan["streams_per_case"])}
                or df.duplicated(["treatment","stream"]).any()):
            raise ValueError(f"Incomplete or duplicated pairing: {case_name}")
        if (df.groupby("stream").paired_key.nunique()!=1).any() or (df.groupby("stream")["level"].nunique()!=1).any():
            raise ValueError("Matched stream identifiers or feedback settings differ")
        if not (df.faithful==1).all() or not (df.success==(df.status=="success").astype(int)).all():
            raise ValueError("Faithfulness/success invariant violated")
        if (df.answers > 6*len(record["topic_ids"])).any():
            raise ValueError("Exceeded distinct item attempt allowance")
        if df.case_index.nunique()!=1 or int(df.case_index.iloc[0])!=md["case_index"] or df.scope.nunique()!=1 or df.scope.iloc[0]!=md["scope"]:
            raise ValueError("Case scope mismatch")
        if (df.repeat!=md["repeat"]).any() or (df.fold!=md["fold"]).any():
            raise ValueError("Fold key mismatch")
        audit=json.loads((path/"audits.json").read_text(encoding="utf-8"))
        for a in audit:
            match=df[(df.treatment==a["treatment"])&(df.stream==a["stream"])]
            if len(match)!=1 or match.trace_sha256.iloc[0]!=a["trace_sha256"] or not a["replay_verified"]:
                raise ValueError("Sampled replay mismatch")
            verified+=1
        audit_count+=int(df.sampled_prefix_audit.sum())
        if int(df.sampled_prefix_audit.sum())!=len(audit):
            raise ValueError("Audit count mismatch")
        for (regime,treatment),g in df.groupby(["regime","treatment"],sort=True):
            for level,g2 in [("pooled",g),*list(g.groupby("level",sort=True))]:
                key=(int(md["case_index"]),regime,level,treatment)
                if key not in cluster:
                    cluster[key]={"n":0,"success_curve":np.zeros(37),"mae_curve":np.zeros(37),
                                  "term_sum":{k:0. for k in TERMINAL},"term_n":{k:0 for k in TERMINAL},
                                  "pair_counts":np.zeros(4,dtype=np.int64)}
                cell=cluster[key]
                success,mae=trace_curves(g2,regime)
                cell["n"]+=len(g2);cell["success_curve"]+=success
                # Pair within the same case/model and random-stream identity.
                baseline=df[df.treatment=="full"].set_index("stream").loc[g2.stream,"success"].to_numpy(bool)
                ablation=g2.success.to_numpy(bool)
                cell["pair_counts"]+=np.array([(ablation&~baseline).sum(),(~ablation&baseline).sum(),
                                                (ablation&baseline).sum(),(~ablation&~baseline).sum()])
                if mae is not None:cell["mae_curve"]+=mae
                for k in TERMINAL:
                    v=g2[k].dropna()
                    cell["term_sum"][k]+=float(v.sum())
                    cell["term_n"][k]+=len(v)
        total+=len(df)
        for k,v in df.status.value_counts().items():status[k]=status.get(k,0)+int(v)
        case_meta.append({"case_index":md["case_index"],"repeat":md["repeat"],"fold":md["fold"],"scope":md["scope"],
                          "actual_class":md["case_actual_class"],"predicted_class":md["case_predicted_class"],
                          "prediction_correct":md["prediction_correct"],"prediction_probability":float(__import__("fractions").Fraction(md["prediction"])),
                          "topics":len(record["topic_ids"]),"counterfactual_changes":md["counterfactual"]["changed_count"],
                          "counterfactual_normalized_l1":md["counterfactual"]["normalized_l1"],
                          "xai_seconds":record["timings"]["xai_seconds"],"cf_search_seconds":record["timings"]["cf_search_seconds"]})
    if total!=manifest["expected_rows"] or verified!=audit_count:
        raise ValueError("Total run or audit count mismatch")
    return cluster,case_meta,{"runs":total,"statuses":status,"sampled_audits":audit_count,"sampled_replays":verified}


def intervals(x,weights):
    # x rows are original case clusters, columns metrics/budget values.
    mean=x.mean(axis=0)
    draws=(weights @ x)/x.shape[0]
    lo,hi=np.quantile(draws,[.025,.975],axis=0)
    return mean,lo,hi


def summarize(cluster,plan):
    summaries=[];curves=[];contrasts=[];cluster_rows=[]
    rng=np.random.default_rng(plan["seed"]+131071)
    rf=sorted({(regime,level) for (_,regime,level,_) in cluster})
    for regime,level in rf:
        ids=sorted({case for case,r,l,t in cluster if r==regime and l==level})
        W=rng.multinomial(len(ids),np.ones(len(ids))/len(ids),size=plan["bootstrap_reps"])
        terminal={};successes={};trial_counts={};curve_mats={}
        for treatment in TREATMENTS:
            cells=[cluster[(i,regime,level,treatment)] for i in ids]
            trial_counts[treatment]=sum(c["n"] for c in cells)
            arr=np.array([c["success_curve"]/c["n"] for c in cells])
            curve_mats[treatment,"success_by_checks"]=arr
            if regime=="evidence_conditioned":
                curve_mats[treatment,"mae_by_checks"]=np.array([c["mae_curve"]/c["n"] for c in cells])
            terminal[treatment]={}
            for k in TERMINAL:
                if all(c["term_n"][k]==0 for c in cells):continue
                if any(c["term_n"][k]!=c["n"] for c in cells):
                    raise ValueError(f"Incomplete terminal metric {k}")
                x=np.array([c["term_sum"][k]/c["term_n"][k] for c in cells])
                terminal[treatment][k]=x
                a,b,c=intervals(x,W)
                summaries.append(dict(regime=regime,level=level,treatment=treatment,metric=k,
                                      cases=len(ids),runs=trial_counts[treatment],estimate=float(a),ci_low=float(b),ci_high=float(c),
                                      pooled_sum=sum(c["term_sum"][k] for c in cells),
                                      pooled_mean=sum(c["term_sum"][k] for c in cells)/trial_counts[treatment]))
            for i,cell in zip(ids,cells):
                row={"case_index":i,"regime":regime,"level":level,"treatment":treatment,"runs":cell["n"]}
                row.update({k:cell["term_sum"][k]/cell["term_n"][k] if cell["term_n"][k] else None for k in TERMINAL})
                row.update(dict(zip(("ablation_only","full_only","both_success","neither_success"),map(int,cell["pair_counts"]))))
                row.update({"success_curve":json.dumps((cell["success_curve"]/cell["n"]).tolist(),separators=(",",":")),
                            "mae_curve":json.dumps((cell["mae_curve"]/cell["n"]).tolist(),separators=(",",":")) if regime=="evidence_conditioned" else ""})
                cluster_rows.append(row)
        for treatment in TREATMENTS:
            for metric in ("success_by_checks","mae_by_checks"):
                if (treatment,metric) not in curve_mats:continue
                mat=curve_mats[treatment,metric];est,lo,hi=intervals(mat,W)
                for k,a,b,c in zip(BUDGETS,est,lo,hi):
                    curves.append(dict(regime=regime,level=level,treatment=treatment,metric=metric,budget=int(k),
                                       cases=len(ids),runs=trial_counts[treatment],estimate=a,ci_low=b,ci_high=c))
            for metric,x in terminal[treatment].items():
                if treatment=="full":continue
                delta=x-terminal["full"][metric]
                a,b,c=intervals(delta,W)
                paired={}
                if metric=="success":
                    counts=sum((cluster[(i,regime,level,treatment)]["pair_counts"] for i in ids),start=np.zeros(4,dtype=np.int64))
                    if counts.sum()!=trial_counts[treatment]:
                        raise ValueError("Invalid paired contingency totals")
                    paired=dict(zip(("ablation_only","full_only","both_success","neither_success"),map(int,counts)))
                contrasts.append(dict(regime=regime,level=level,treatment=treatment,reference="full",metric=metric,
                                      cases=len(ids),paired_runs=trial_counts[treatment],difference=float(a),ci_low=float(b),ci_high=float(c),**paired))
        # Every terminal success must become a budget-curve success at k=36.
        for treatment in TREATMENTS:
            if not np.allclose(curve_mats[treatment,"success_by_checks"][:,-1],terminal[treatment]["success"]):
                raise ValueError("Success curve does not reach terminal success")
    return pd.DataFrame(summaries),pd.DataFrame(curves),pd.DataFrame(contrasts),pd.DataFrame(cluster_rows)


def style():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.titlesize":8.5,
        "axes.labelsize":8,"xtick.labelsize":7,"ytick.labelsize":7,"legend.fontsize":6.6,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,
        "grid.alpha":.25,"grid.linewidth":.45,"pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":300})


def draw_curve(ax,table,regime,metric):
    pooled=table[(table.regime==regime)&(table.metric==metric)&(table.level=="pooled")]
    for t in TREATMENTS:
        g=pooled[pooled.treatment==t].sort_values("budget")
        if len(g)!=37:raise ValueError("Incomplete plotting curve")
        x=g.budget.to_numpy(float)
        y,lo,hi=(g[k].to_numpy(float) for k in ("estimate","ci_low","ci_high"))
        ax.fill_between(x,lo,hi,color=COLORS[t],alpha=.10,linewidth=0,step="post")
        ax.step(x,y,where="post",color=COLORS[t],ls=STYLES[t],lw=1.5 if t=="full" else .85,label=LABELS[t])
    ax.set_xlim(0,36);ax.set_xticks(np.arange(0,37,6));ax.set_ylim(bottom=0)
    ax.grid(True)
    if metric=="success_by_checks":
        from matplotlib.ticker import PercentFormatter
        ax.set_ylim(0,1.015)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_ylabel("Goal attained")
    else:
        ax.set_ylim(0,max(.1,min(1,float(pooled.ci_high.max())*1.08)))
        ax.set_ylabel("Mean absolute error")


def save(fig,out,name):
    fig.savefig(out/(name+".pdf"),facecolor="white",bbox_inches="tight",pad_inches=.05)
    fig.savefig(out/(name+".png"),facecolor="white",bbox_inches="tight",pad_inches=.05)
    plt.close(fig)


def plots(out,curves,contrasts,summary,cases):
    style()
    fig,ax=plt.subplots(2,1,figsize=(3.45,4.0),sharex=True)
    fig.subplots_adjust(left=.18,right=.98,top=.94,bottom=.31,hspace=.34)
    draw_curve(ax[0],curves,"evidence_conditioned","success_by_checks")
    draw_curve(ax[1],curves,"evidence_conditioned","mae_by_checks")
    ax[0].set_title("(a) Goal attainment",loc="left");ax[1].set_title("(b) Understanding estimation error",loc="left")
    ax[1].set_xlabel("Completed assessments")
    handles,labels=ax[0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc="lower center",bbox_to_anchor=(.5,.015),frameon=False,columnspacing=.8,handlelength=2.3)
    save(fig,out,"iris_budget")
    fig,ax=plt.subplots(figsize=(3.45,2.8))
    fig.subplots_adjust(left=.18,right=.98,top=.93,bottom=.40)
    draw_curve(ax,curves,"exogenous","success_by_checks")
    ax.set_title("Exogenous feedback",loc="left");ax.set_xlabel("Completed assessment allowance")
    fig.legend(*ax.get_legend_handles_labels(),ncol=2,loc="lower center",bbox_to_anchor=(.5,.015),frameon=False,columnspacing=.8,handlelength=2.3)
    save(fig,out,"iris_budget_exogenous")
    # Terminal matched effects for all six ablations, with the same cluster draws.
    fig,axs=plt.subplots(1,2,figsize=(7,2.6),sharey=True)
    fig.subplots_adjust(left=.21,right=.98,bottom=.19,top=.86,wspace=.31)
    treat=[x for x in TREATMENTS if x!="full"]
    for ax,reg in zip(axs,("exogenous","evidence_conditioned")):
        d=contrasts[(contrasts.regime==reg)&(contrasts.level=="pooled")&(contrasts.metric=="success")].set_index("treatment").loc[treat]
        y=np.arange(len(treat));x=d.difference.to_numpy()*100;lo=d.ci_low.to_numpy()*100;hi=d.ci_high.to_numpy()*100
        for i,t in enumerate(treat):
            ax.errorbar(x[i],y[i],xerr=[[max(0,x[i]-lo[i])],[max(0,hi[i]-x[i])]],fmt="o",ms=4,capsize=2,color=COLORS[t])
        ax.axvline(0,color="#777",lw=.8,ls="--");ax.grid(axis="x")
        ax.set_yticks(y,[LABELS[t] for t in treat]);ax.set_ylim(len(treat)-.5,-.5)
        ax.set_title(reg.replace("_"," ").capitalize());ax.set_xlabel("Success change (pp)")
    # Shared signed axis for comparison.
    lim=max(abs(x) for a in axs for x in a.get_xlim());lim=max(lim,1)
    for a in axs:a.set_xlim(-lim,lim)
    save(fig,out,"iris_paired_ablation")
    # Data-grounding diagnostic: every model/case is represented once, not once per stream.
    fig,ax=plt.subplots(figsize=(3.45,2.3))
    topic_counts=cases.topics.value_counts().sort_index()
    ax.bar(topic_counts.index,topic_counts.values,color="#087d85",width=.65)
    ax.set(xlabel="Number of required explanatory topics",ylabel="Held-out case/model pairs",
           xticks=np.arange(2,7))
    ax.grid(axis="y")
    save(fig,out,"iris_topic_counts")


def analyze(out):
    out=Path(out).resolve()
    m,plan=verify_source(out)
    cluster,cases,counts=collect(out,m,plan)
    summaries,curves,contrasts,cluster_rows=summarize(cluster,plan)
    output=out/"analysis"
    output.mkdir(exist_ok=True)
    cases=pd.DataFrame(cases)
    summaries.to_csv(output/"terminal_summary.csv",index=False)
    curves.to_csv(output/"budget_curves.csv",index=False)
    contrasts.to_csv(output/"paired_contrasts.csv",index=False)
    cluster_rows.to_csv(output/"case_cluster_metrics.csv.gz",index=False,compression="gzip")
    cases.to_csv(output/"cases.csv",index=False)
    plots(output,curves,contrasts,summaries,cases)
    report={**counts,"case_model_pairs":len(cases),"distinct_original_rows":int(cases.case_index.nunique()),
            "test_accuracy_over_pairs":float(cases.prediction_correct.mean()),
            "counterfactual_class_switches":len(cases),
            "topic_counts":{str(k):int(v) for k,v in cases.topics.value_counts().sort_index().items()},
            "median_xai_seconds":float(cases.xai_seconds.median()),"median_cf_search_seconds":float(cases.cf_search_seconds.median()),
            "scope":SCOPE,"mode":plan["mode"],"bootstrap_reps":plan["bootstrap_reps"]}
    write_json(output/"summary.json",report)
    generated={p.name:file_sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name!="analysis_manifest.json"}
    write_json(output/"analysis_manifest.json",{"source_manifest_sha256":file_sha(out/"manifest.json"),
                                              "analysis_sha256":generated,"scope":SCOPE})
    # Compact upload package for paper writing: independently recomputable
    # aggregate estimates and underlying case clusters, provenance and plot PDFs.
    archive=out/"iris_paper_results.zip"
    with ZipFile(archive,"w",ZIP_DEFLATED) as z:
        for name in ("plan.json","provenance.json","manifest.json"):
            z.write(out/name,name)
        for p in sorted(output.iterdir()):
            if p.is_file():z.write(p,"analysis/"+p.name)
    print(json.dumps(report,indent=2),flush=True)
    print("Upload this for the paper:",archive,flush=True)
    return report
