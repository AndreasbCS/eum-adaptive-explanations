"""Resumable, leakage-controlled task evaluation of Iris explanation dialogues."""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
import json
import multiprocessing

import numpy as np

from experiments.iris.iris_provenance import compatible_provenance
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_benchmark import ROOT, file_sha, write_json, write_rows, jobs, case_name, provenance
from experiments.iris.iris_benchmark_cases import fit_fold, build_case
from experiments.iris.iris_task_bank import task_bank, decode_presentation, public_knowledge, solve, correct
from experiments.iris.iris_task_execution import TaskFactory, execute, TREATMENT_NAMES, MOVE_BUDGETS, WORD_BUDGETS, PRESENT_BUDGETS
from experiments.iris.iris_task_recipient import parameters

SCHEMA="iris_task_evaluation_v1"
SCOPE=("Objective tasks on held-out Iris predictions and XAI results, scored independently of the EUM. "
       "Knowledge-based recipient reads only uttered facts; learning and confidence noise are specified, not fitted human behavior. "
       "No evaluation answers, EUM values or acquired-but-unuttered evidence enter the recipient or non-EUM controls. "
       "Shared counter-keyed response/acquisition streams, same topic scheduling, evidence and attempt cap. "
       "Non-EUM controls use coverage-based closure with a shadow engine solely for bookkeeping/audit; its success is not an EUM-goal metric. "
       "Prefix comparisons include every trial, holding terminal results fixed; not separate reruns under finite budgets. "
       "Case-cluster intervals are descriptive, conditional on overlapping fitted models and synthetic recipient parameters.")


def plan_for(mode,seed,backend,streams=None):
    presets={"smoke":(1,1,1,4,50),"pilot":(1,5,2,8,300),"full":(10,5,None,40,2000)}
    repetitions,n_folds,cases,default_streams,bootstrap=presets[mode]
    streams=default_streams if streams is None else streams
    if streams<4 or streams%4:raise ValueError("streams must be a positive multiple of four")
    return dict(schema=SCHEMA,mode=mode,seed=seed,split_seed=1729,repeats=repetitions,n_splits=5,
                folds_per_repeat=n_folds,cases_per_class_per_fold=cases,streams_per_case=streams,
                xai_backend=backend,threshold="4/5",treatments=list(TREATMENT_NAMES),
                recipient_levels=[asdict(parameters(i)) for i in range(4)],max_attempts=2,
                move_budgets=list(MOVE_BUDGETS),word_budgets=list(WORD_BUDGETS),
                presentation_budgets=list(PRESENT_BUDGETS),bootstrap_reps=bootstrap,scope=SCOPE)


def task_provenance():
    p=provenance()
    # The shared launcher is included in provenance(). The keyed recipient also
    # participates in the task pilot and is outside the core package.
    name = "experiments/iris_llm/keyed.py"
    p["source_sha256"][name] = file_sha(ROOT/name)
    return p


def validated_marker(path,expected):
    marker=path/"complete.json"
    if not marker.exists():return False
    m=json.loads(marker.read_text(encoding="utf-8"))
    if m["schema"]!=SCHEMA or m["rows"]!=expected:raise ValueError("Resume marker mismatch")
    if set(m["sha256"])!={"case.json","trials.csv.gz","audits.json"}:raise ValueError("Incomplete case manifest")
    for n,h in m["sha256"].items():
        if file_sha(path/n)!=h:raise ValueError(f"Shard integrity failed: {path/n}")
    return True


def jsonable(value):
    from fractions import Fraction
    if isinstance(value,Fraction):return str(value)
    if isinstance(value,dict):return {k:jsonable(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [jsonable(v) for v in value]
    return value


def run_fold(output,plan,fold,ids):
    output=Path(output);n=plan["streams_per_case"]*len(TREATMENT_NAMES)
    pending=[i for i in ids if not validated_marker(output/"cases"/case_name(fold,i),n)]
    if not pending:return 0
    fitted=fit_fold(fold)
    ds,model,bg,prov,seconds=fitted
    fold_record=dict(provenance=jsonable(prov),fit_seconds=seconds,
                     predictions=model.predict(ds.data[list(fold.test)]).tolist(),
                     actual=ds.target[list(fold.test)].tolist())
    p=output/"folds"/f"r{fold.repeat:02d}_f{fold.fold:02d}.json"
    if p.exists():
        old=json.loads(p.read_text(encoding="utf-8"))
        if any(old[k]!=fold_record[k] for k in ("provenance","predictions","actual")):raise ValueError("Fitted fold changed")
    else:write_json(p,fold_record)
    for i in pending:
        t0=perf_counter();path=output/"cases"/case_name(fold,i);path.mkdir(parents=True,exist_ok=True)
        spec,xai=build_case(fitted,i,backend=plan["xai_backend"],threshold=plan["threshold"])
        tasks=task_bank(spec,fitted)
        # Identifiability check: lossless recipient sees the complete ordinary
        # presentation bank, learns only the displayed rounded facts, and must
        # be able to solve every graded task. Fail instead of deleting tasks.
        facts={}
        for text in spec.claims:
            for k,v in decode_presentation(text).items():
                if k in facts and facts[k]!=v:raise ValueError("Case discloses inconsistent values")
                facts[k]=v
        facts=public_knowledge(facts)
        if any(not correct(t,solve(t.query,facts)) for t in tasks):
            raise ValueError(f"Task not answerable from displayed evidence: {case_name(fold,i)}")
        write_json(path/"case.json",jsonable({"metadata":spec.metadata,"topic_ids":spec.topic_ids,"xai_seconds":xai,
                                             "tasks":[asdict(t) for t in tasks],"presentations":list(spec.claims),
                                             "all_tasks_answerable":True}))
        factory=TaskFactory(spec,tasks)
        rows=[];audits=[]
        for treatment in TREATMENT_NAMES:
            for stream in range(plan["streams_per_case"]):
                key=(plan["seed"],fold.repeat,fold.fold,i,stream);params=parameters(stream)
                audit=i==ids[0] and stream==(fold.repeat+fold.fold)%4
                result=execute(factory,treatment,key,params,audit=audit,capture=audit)
                if audit:
                    result,formal=result
                    # Reexecute from an empty policy-selection cache.
                    if treatment in factory.factory.selector_cache:
                        factory.factory.selector_cache[treatment]={}
                    else:factory.control_cache[treatment]={}
                    replay=execute(factory,treatment,key,params)
                    if result["trace_sha256"]!=replay["trace_sha256"]:raise ValueError("Sampled replay mismatch")
                    audits.append(dict(treatment=treatment,stream=stream,trace_sha256=result["trace_sha256"],replay_verified=True,trace=formal))
                rows.append(dict(repeat=fold.repeat,fold=fold.fold,case_index=i,scope=spec.evidence_registry.scope,
                                 stream=stream,level=params.level,paired_key=digest(list(key)),topics=len(spec.topics),
                                 **{k:json.dumps(v,separators=(",",":")) if k in ("events","topic_scores") else v for k,v in result.items()}))
        if len(rows)!=n:raise ValueError("Incomplete design")
        write_rows(path/"trials.csv.gz",rows);write_json(path/"audits.json",audits)
        write_json(path/"complete.json",dict(schema=SCHEMA,rows=n,sha256={k:file_sha(path/k) for k in ("case.json","trials.csv.gz","audits.json")}))
        print(f"Repeat {fold.repeat+1}/{plan['repeats']}, fold {fold.fold+1}/5, case {i:03d}: {n} dialogues, {len(tasks)} tasks, {perf_counter()-t0:.1f}s",flush=True)
    return len(pending)


def run(plan,output,workers):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=True)
    (out/"cases").mkdir(exist_ok=True);(out/"folds").mkdir(exist_ok=True)
    prov=task_provenance()
    job_list=jobs(plan)
    expected_cases=sum(len(ids) for f,ids in job_list);n=plan["streams_per_case"]*len(TREATMENT_NAMES)
    if (out/"plan.json").exists():
        if json.loads((out/"plan.json").read_text(encoding="utf-8"))!=plan:raise ValueError("Different plan; choose a fresh directory")
        if not compatible_provenance(json.loads((out/"provenance.json").read_text(encoding="utf-8")), prov):raise ValueError("Source/runtime changed; choose fresh directory")
    else:
        write_json(out/"plan.json",plan);write_json(out/"provenance.json",prov)
    write_json(out/"manifest.json",dict(schema=SCHEMA,complete=False,expected_cases=expected_cases,expected_rows=expected_cases*n))
    print(f"Task evaluation: {expected_cases:,} held-out case/model pairs, {expected_cases*n:,} dialogues, {workers} workers",flush=True)
    start=perf_counter()
    if workers==1:
        for fold,ids in job_list:run_fold(out,plan,fold,ids)
    else:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as ex:
            futures=[ex.submit(run_fold,out,plan,fold,ids) for fold,ids in job_list]
            for f in as_completed(futures):print("Fold completed; new cases:",f.result(),flush=True)
    case_markers={};fold_hashes={}
    for fold,ids in job_list:
        fn=f"r{fold.repeat:02d}_f{fold.fold:02d}.json";fold_hashes[fn]=file_sha(out/"folds"/fn)
        for i in ids:
            p=out/"cases"/case_name(fold,i)
            if not validated_marker(p,n):raise ValueError("Missing complete shard")
            case_markers[p.name]=file_sha(p/"complete.json")
    write_json(out/"manifest.json",dict(schema=SCHEMA,complete=True,expected_cases=expected_cases,expected_rows=expected_cases*n,
                                        case_markers=case_markers,fold_hashes=fold_hashes,
                                        plan_sha256=file_sha(out/"plan.json"),provenance_sha256=file_sha(out/"provenance.json"),
                                        invocation_seconds=perf_counter()-start,scope=SCOPE))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","pilot","full"),default="smoke")
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--streams",type=int,help="Matched streams per case, multiple of four")
    p.add_argument("--seed",type=int,default=20261226)
    p.add_argument("--xai-backend",choices=("exact","shap"),default="exact")
    p.add_argument("--output",type=Path)
    p.add_argument("--analyze-only",type=Path)
    p.add_argument("--skip-analysis",action="store_true")
    a=p.parse_args(argv)
    from experiments.iris.iris_task_analysis import analyze
    if a.analyze_only:analyze(a.analyze_only);return
    if a.workers<1:p.error("workers must be positive")
    plan=plan_for(a.mode,a.seed,a.xai_backend,a.streams)
    out=a.output or ROOT/"results"/"iris_task_evaluation"/(a.mode+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    out=run(plan,out,a.workers)
    if not a.skip_analysis:analyze(out)
    print("Results:",out,flush=True)
