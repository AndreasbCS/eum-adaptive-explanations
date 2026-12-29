"""Resumable, matched cross-validated Iris dialogue experiment.

Run via run_experiments.py iris. The experiment is deliberately separate from
the application and the prior generated-fixture studies.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import csv
import gzip
import json
import multiprocessing
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import sklearn

from experiments.iris.iris_provenance import compatible_provenance
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_benchmark_cases import folds, fit_fold, build_case, MIN_ABS_CONTRIBUTION
from experiments.iris.iris_benchmark_engine import CaseEngineFactory, execute, TREATMENTS
from experiments.iris.iris_benchmark_user import SimulatedUser, parameters

ROOT=Path(__file__).resolve().parents[2]
SCHEMA=1
SCOPE=("Cross-validated Iris model predictions and computed XAI evidence. Actual formal engine runs; "
       "no local-outcome composition. Feedback is synthetic, including independent latent item mastery "
       "under declared learning probabilities, not human understanding. Repeated folds and streams "
       "are dependent; case-cluster resampling is descriptive, conditional on fitted models. "
       "No live LLM or causal intervention. Timing of dialogue includes cached evidence acquisition "
       "through formal COMPUTE moves; model fitting and XAI timings recorded separately.")



def file_sha(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path,obj):
    path=Path(path); tmp=path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def mode_plan(mode, seed, backend):
    # Smoke and pilot cover strata, not independent samples for inference.
    presets={
        "smoke": (1,1,1,4,50),
        "pilot": (1,5,2,8,300),
        "full": (10,5,None,100,2000),
    }
    repeats, fold_limit, per_class, streams, bootstrap=presets[mode]
    return {"schema_version":SCHEMA,"mode":mode,"seed":int(seed),"split_seed":1729,
            "repeats":repeats,"n_splits":5,"folds_per_repeat":fold_limit,
            "cases_per_class_per_fold":per_class,"streams_per_case":streams,
            "threshold":"4/5","xai_backend":backend,"max_items_per_topic":3,
            "max_attempts":2,"treatments":{n:list(v) for n,v in TREATMENTS.items()},
            "min_abs_feature_probability":str(MIN_ABS_CONTRIBUTION),
            "feedback_levels":[asdict(parameters(i)) for i in range(4)],
            "bootstrap_reps":bootstrap,
            "audit_rule":"first selected case per fold; one independently replayed sampled prefix per treatment",
            "scope":SCOPE}


def provenance():
    # The benchmark covers the runtime and research modules moved out of it.
    sources = list((ROOT / "adaptive_explanations").rglob("*.py"))
    for group in ("common", "iris", "attainability", "legacy", "scalability", "diagnostics", "ablation"):
        sources.extend((ROOT / "experiments" / group).rglob("*.py"))
    paths=sorted(sources)+[ROOT/"run_experiments.py",ROOT/"pyproject.toml"]
    return {"source_sha256":{p.relative_to(ROOT).as_posix():file_sha(p) for p in paths},
            "python":sys.version,"platform":platform.platform(),"numpy":np.__version__,
            "sklearn":sklearn.__version__,
            "shap":_version("shap"),"pandas":_version("pandas"),"matplotlib":_version("matplotlib")}


def _version(module):
    from importlib.metadata import version,PackageNotFoundError
    try:return version(module)
    except PackageNotFoundError:return None


def jobs(plan):
    from sklearn.datasets import load_iris
    ds=load_iris()
    out=[]
    for f in folds(plan["repeats"],plan["n_splits"],plan["split_seed"]):
        if f.fold>=plan["folds_per_repeat"]:
            continue
        n=plan["cases_per_class_per_fold"]
        ids=(f.test if n is None else tuple(sorted(j for c in range(len(ds.target_names))
                                                  for j in [i for i in f.test if ds.target[i]==c][:n])))
        out.append((f,ids))
    return out


def case_name(fold,case):
    return f"r{fold.repeat:02d}_f{fold.fold:02d}_i{case:03d}"


def case_path(out,fold,case):
    return out/"cases"/case_name(fold,case)


def done_case(path,expected):
    marker=path/"complete.json"
    if not marker.exists():return False
    m=json.loads(marker.read_text(encoding="utf-8"))
    if m["expected_rows"]!=expected or m.get("schema_version")!=SCHEMA:
        raise ValueError(f"Case manifest mismatch: {path}")
    for name,val in m["sha256"].items():
        if file_sha(path/name)!=val:
            raise ValueError(f"Case shard integrity mismatch: {path/name}")
    return True


def write_rows(path,rows):
    tmp=path.with_name(path.name+".tmp")
    with gzip.open(tmp,"wt",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
    tmp.replace(path)


def run_fold(out_path,plan,fold,case_ids):
    out=Path(out_path)
    expected=plan["streams_per_case"]*len(TREATMENTS)
    pending=[i for i in case_ids if not done_case(case_path(out,fold,i),expected)]
    if not pending:return {"repeat":fold.repeat,"fold":fold.fold,"new_cases":0,"new_rows":0}
    fitted=fit_fold(fold)
    ds,model,bg,prov,fit_s=fitted
    preds=model.predict(ds.data[list(fold.test)])
    fold_file=out/"folds"/f"r{fold.repeat:02d}_f{fold.fold:02d}.json"
    record={"provenance":prov,"fit_seconds":fit_s,
            "test_accuracy":float(np.mean(preds==ds.target[list(fold.test)])),
            "test_predictions":[int(x) for x in preds],"test_actual":[int(ds.target[i]) for i in fold.test]}
    if fold_file.exists():
        previous=json.loads(fold_file.read_text(encoding="utf-8"))
        if previous["provenance"]!=record["provenance"] or previous["test_predictions"]!=record["test_predictions"]:
            raise ValueError("Resumed fold fitted model differs")
    else:write_json(fold_file,record)
    start_fold=perf_counter()
    for case in pending:
        start_case=perf_counter()
        path=case_path(out,fold,case)
        path.mkdir(parents=True,exist_ok=True)
        spec,xai_times=build_case(fitted,case,backend=plan["xai_backend"],threshold=plan["threshold"])
        factory=CaseEngineFactory(spec)
        # Exact raw evidence retained once per case/model pair.
        write_json(path/"evidence.json",{"metadata":spec.metadata,
            "topic_ids":list(spec.topic_ids),"topics":[{"id":t.id,"label":t.label,
                "claim_literals":sorted(map(str,t.target_claims)),"presentation":
                next(text for text,cl in spec.claims.items() if cl==t.target_claims),
                "assessments":[asdict(a) for a in t.assessments]} for t in spec.topics],
            "evidence_registry":spec.evidence_registry.manifest(),"timings":xai_times})
        rows=[];audits=[]
        for treatment in TREATMENTS:
            for stream in range(plan["streams_per_case"]):
                params=parameters(stream)
                key=(plan["seed"],fold.repeat,fold.fold,case,stream)
                user=SimulatedUser(spec,key,params)
                # Select first case of fold and vary the audited stream by fold
                # (cover both regimes). No outcome-dependent selection.
                audit=(case==case_ids[0] and stream==(fold.repeat+fold.fold)%4)
                result=execute(factory,treatment,user,audit=audit,capture=audit)
                if audit:
                    result,formal=result
                    # Reexecute from an empty per-treatment selector cache, with
                    # identical user key and actual Engine transitions.
                    prev=factory.selector_cache[treatment]
                    factory.selector_cache[treatment]={}
                    replay=execute(factory,treatment,SimulatedUser(spec,key,params))
                    factory.selector_cache[treatment]=prev
                    omit={"setup_seconds","execution_seconds","audit_seconds","sampled_prefix_audit","selector_fallbacks"}
                    if {k:v for k,v in result.items() if k not in omit}!={k:v for k,v in replay.items() if k not in omit}:
                        raise ValueError("Sampled deterministic replay mismatch")
                    audits.append({"treatment":treatment,"stream":stream,"key":list(key),"user":asdict(params),
                                   "trace_sha256":result["trace_sha256"],"replay_verified":True,"formal_trace":formal,
                                   "mae_prefix":result["mae_prefix"]})
                prefix=result.pop("mae_prefix")
                rows.append({"repeat":fold.repeat,"fold":fold.fold,"case_index":case,
                             "scope":spec.evidence_registry.scope,"topics":len(spec.topics),
                             "treatment":treatment,"stream":stream,"regime":params.regime,"level":params.level,
                             "paired_key":digest(list(key)),**result,
                             "mae_prefix":"" if prefix is None else json.dumps(prefix,separators=(",",":"))})
        if len(rows)!=expected:
            raise ValueError("Incomplete paired case")
        write_rows(path/"trials.csv.gz",rows)
        write_json(path/"audits.json",audits)
        names=("evidence.json","trials.csv.gz","audits.json")
        write_json(path/"complete.json",{"schema_version":SCHEMA,"expected_rows":expected,
                                        "sha256":{n:file_sha(path/n) for n in names}})
        print(f"Repeat {fold.repeat+1}/{plan['repeats']}, fold {fold.fold+1}/5, case {case:03d}: "
              f"{expected} runs, {len(spec.topics)} topics, {perf_counter()-start_case:.1f}s",flush=True)
    return {"repeat":fold.repeat,"fold":fold.fold,"new_cases":len(pending),
            "new_rows":len(pending)*expected,"seconds":perf_counter()-start_fold}


def run(plan,out,workers=1):
    if not __debug__:
        raise RuntimeError("Run without -O")
    if type(workers) is not int or workers<1:
        raise ValueError("workers must be positive")
    out=Path(out).resolve()
    out.mkdir(parents=True,exist_ok=True)
    (out/"cases").mkdir(exist_ok=True);(out/"folds").mkdir(exist_ok=True)
    p=out/"plan.json"; prov=provenance(); job_list=jobs(plan)
    expected_cases=sum(len(ids) for f,ids in job_list)
    expected_rows=expected_cases*plan["streams_per_case"]*len(TREATMENTS)
    if p.exists():
        if json.loads(p.read_text(encoding="utf-8"))!=plan:
            raise ValueError("Existing plan differs; choose a fresh output directory")
        if not compatible_provenance(json.loads((out/"provenance.json").read_text(encoding="utf-8")), prov):
            raise ValueError("Source or runtime changed; do not merge incompatible results")
    else:
        write_json(p,plan);write_json(out/"provenance.json",prov)
    write_json(out/"manifest.json",{"schema_version":SCHEMA,"complete":False,
                                   "expected_cases":expected_cases,"expected_rows":expected_rows})
    print(f"Benchmark {plan['mode']}: {expected_cases:,} held-out case/model pairs, "
          f"{expected_rows:,} actual formal runs, {workers} workers",flush=True)
    start=perf_counter()
    if workers==1:
        for f,ids in job_list:
            run_fold(str(out),plan,f,ids)
    else:
        # Windows spawn; worker entry point is in this importable module.
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context("spawn")) as ex:
            futures=[ex.submit(run_fold,str(out),plan,f,ids) for f,ids in job_list]
            for future in as_completed(futures):
                print("Fold complete:",future.result(),flush=True)
    case_markers={}
    fold_hashes={}
    for f,ids in job_list:
        fn=f"r{f.repeat:02d}_f{f.fold:02d}.json"
        fold_hashes[fn]=file_sha(out/"folds"/fn)
        for i in ids:
            path=case_path(out,f,i)
            if not done_case(path,plan["streams_per_case"]*len(TREATMENTS)):
                raise ValueError("Missing or incomplete case")
            case_markers[path.name]=file_sha(path/"complete.json")
    write_json(out/"manifest.json",{"schema_version":SCHEMA,"complete":True,"expected_cases":expected_cases,
                                   "expected_rows":expected_rows,"case_markers":case_markers,
                                   "fold_sha256":fold_hashes,"plan_sha256":file_sha(p),
                                   "provenance_sha256":file_sha(out/"provenance.json"),
                                   "invocation_seconds":perf_counter()-start,"scope":SCOPE})
    return out


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("smoke","pilot","full"),default="smoke")
    parser.add_argument("--xai-backend",choices=("exact","shap"),default="exact")
    parser.add_argument("--seed",type=int,default=20261226)
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--output",type=Path,help="Existing directory with SAME plan resumes completed case shards")
    parser.add_argument("--analyze-only",type=Path,help="Analyze a complete existing run without executing dialogues")
    parser.add_argument("--skip-analysis",action="store_true")
    args=parser.parse_args(argv)
    from experiments.iris.iris_benchmark_analysis import analyze
    if args.analyze_only:
        analyze(args.analyze_only)
        return
    plan=mode_plan(args.mode,args.seed,args.xai_backend)
    out=args.output or ROOT/"results"/"iris_cv_benchmark"/(args.mode+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    out=run(plan,out,args.workers)
    if not args.skip_analysis:
        analyze(out)
    print("Results:",out.resolve(),flush=True)
