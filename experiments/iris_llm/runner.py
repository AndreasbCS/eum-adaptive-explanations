"""Matched single-LLM evaluation of fixed out-of-fold Iris cases."""
import argparse
from dataclasses import asdict
from pathlib import Path
from importlib.metadata import version,PackageNotFoundError
import json
import os
from zipfile import ZipFile,ZIP_DEFLATED
from contextlib import contextmanager
import math
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_benchmark import ROOT,write_json,file_sha,jobs,case_name
from experiments.iris.iris_benchmark_cases import fit_fold,build_case
from experiments.iris.iris_task_evaluation import task_provenance,jsonable
from experiments.iris.iris_task_bank import task_bank,decode_presentation,public_knowledge,solve,correct
from experiments.iris.iris_task_execution import TaskFactory,execute
from experiments.iris.iris_task_recipient import parameters
from experiments.iris.iris_task_llm import load_model,CHECK_SYSTEM
from experiments.iris.iris_provenance import compatible_provenance
from .keyed import KeyedTranscriptRecipient,SYSTEM,PROTOCOL
from .api import Ledger,TrialAPI,BudgetReached,PILOT_MODEL,PILOT_RATES

TREATMENTS=("full","static","reactive","numeric")
CHECKPOINTS=(0,10,20,40)
SCHEMA="iris_llm_matched_study_v1"
SCOPE=("Single frozen LLM snapshot, public-transcript recipient, independent structured task scoring; "
       "one out-of-fold model context per original Iris row; all policies paired by case, independent API executions per treatment. "
       "Unchanged formal engine, tasks and policy definitions; no human comprehension claim. "
       "Partial analysis includes only cases with all four treatments complete; no significance tests until full plan complete.")


def make_plan(model=PILOT_MODEL,cases_per_fold_class=10,backend="exact"):
    if not isinstance(model,str) or not model:raise ValueError("Explicit snapshot required")
    if not 1<=cases_per_fold_class<=10:raise ValueError("Select 1–10 cases per fold/class")
    base=dict(repeats=1,n_splits=5,split_seed=1729,folds_per_repeat=5,
              cases_per_class_per_fold=cases_per_fold_class,xai_backend=backend,
              threshold="4/5",max_attempts=2,streams_per_case=1)
    js=jobs(base)
    # Interleave the selected cases across classes and folds. Each complete
    # 15-case round has one instance from each fold/class combination.
    from sklearn.datasets import load_iris
    ds=load_iris()
    strata=[(f,c,[i for i in ids if ds.target[i]==c]) for f,ids in js for c in range(3)]
    cases=[]
    for j in range(cases_per_fold_class):
        for f,c,ids in strata:
            i=ids[j]
            cases.append(dict(repeat=f.repeat,fold=f.fold,case_index=i,id=case_name(f,i),
                              actual_class=str(ds.target_names[c]),train=list(f.train),test=list(f.test),
                              audit=j==0 and c==0))
    if len(cases)!=15*cases_per_fold_class or len({c["case_index"] for c in cases})!=len(cases):
        raise ValueError("Incorrect distinct out-of-fold case coverage")
    return dict(schema=SCHEMA,model=model,design=base,cases=cases,treatments=list(TREATMENTS),
                checkpoints=list(CHECKPOINTS),expected_trials=len(cases)*len(TREATMENTS),
                primary_outcome="terminal external all-task accuracy",primary_comparisons=["full-static","full-reactive","full-numeric"],
                bootstrap_reps=2000,analysis_seed=20261226,alpha=0.05,scope=SCOPE,
                confirmation_system=CHECK_SYSTEM,evaluation_system=SYSTEM,evaluation_protocol=PROTOCOL,
                cache_scope="within case/treatment only; fresh API requests for every other treatment",
                replay_rule="all treatments for first planned case of each fold, no new requests",
                execution_order="rounds of one case per class per fold, fixed before calls")


def fingerprints():
    p=task_provenance()
    extra=Path(__file__).parent.glob("*.py")
    p["study_source_sha256"]={f.relative_to(ROOT).as_posix():file_sha(f) for f in sorted(extra)}
    for pkg in ("openai","pydantic","scipy"):
        try:p[pkg]=version(pkg)
        except PackageNotFoundError:p[pkg]=None
    return p


def match_or_create(p,data):
    if p.exists():
        recorded = json.loads(p.read_text(encoding="utf-8"))
        if p.name == "provenance.json" and compatible_provenance(recorded, data):
            return
        if recorded != data:
            raise ValueError(f"Study identity differs: {p.name}; use a fresh directory")
    else:write_json(p,data)


def make_case(fitted,i,backend):
    spec,_=build_case(fitted,i,backend=backend)
    tasks=task_bank(spec,fitted)
    facts={}
    for text in spec.claims:
        for k,v in decode_presentation(text).items():
            if k in facts and facts[k]!=v:raise ValueError("Conflicting disclosed facts")
            facts[k]=v
    knowledge=public_knowledge(facts)
    if any(not correct(t,solve(t.query,knowledge)) for t in tasks):raise ValueError("Unanswerable external task")
    bank=jsonable([asdict(t) for t in tasks])
    obj=jsonable(dict(metadata=spec.metadata,topic_ids=list(spec.topic_ids),task_bank=bank,
                      presentations=list(spec.claims),all_tasks_answerable=True))
    return spec,tasks,obj


def validate_trial(path,case,treatment,model,ledger=None):
    rec=json.loads(path.read_text(encoding="utf-8"));b=rec["body"]
    if rec["sha256"]!=digest(b):raise ValueError(f"Corrupt completed trial: {path.name}")
    result=b["result"];trace=b["trace"];bank=case["task_bank"]
    if b["trial_id"]!=f"{path.parent.parent.name}/{treatment}" or b["case_sha256"]!=digest(case) or b["treatment"]!=treatment or b["model"]!=model:raise ValueError("Trial identity mismatch")
    if b["scope"]!=case["metadata"]["scope"] or digest(trace)!=result["trace_sha256"] or result["treatment"]!=treatment:
        raise ValueError("Evidence scope or trace hash mismatch")
    marks=trace["terminal_marks"]
    ids=[q["query"]["id"] for q in bank];transfer=[q["query"]["id"] for q in bank if q["query"]["group"]=="transfer"]
    if (set(marks)!=set(ids) or set(marks.values())-{0,1} or
        result["task_marks"]!="b"+"".join(str(marks[k]) for k in ids) or
        not math.isclose(result["accuracy"],sum(marks.values())/len(ids)) or
        not math.isclose(result["transfer_accuracy"],sum(marks[k] for k in transfer)/len(transfer)) or
        result["moves"]!=len(trace["moves"]) or result["faithful"]!=1 or
        trace["status"]!=result["status"] or trace["external_events"]!=result["events"]):
        raise ValueError("Inconsistent external grades or formal trace")
    if (treatment=="full")!=(result["eum_goal_success"] is not None):raise ValueError("EUM/control goal mismatch")
    if (treatment=="static")!=(result["mae"] is None):raise ValueError("Estimate/control mismatch")
    if not b["receipts"]:raise ValueError("No API receipts")
    for key,h in b["receipts"].items():
        p=path.parent/"api_cache"/(key+".json")
        r=json.loads(p.read_text(encoding="utf-8"));body=r["body"];req=body["request"]
        if (r["sha256"]!=h or digest(body)!=h or digest(req)!=key or body["model_resolved"]!=model or
            req["trial"]!=b["trial_id"] or req["model_requested"]!=model):raise ValueError("Receipt linkage failed")
        if ledger is not None:
            a=body["attempt"];start=ledger.attempts.get(a,{});end=ledger.responses.get(a,{})
            if (start.get("key")!=key or start.get("trial")!=b["trial_id"] or
                end.get("model_resolved")!=model or end.get("response_id")!=body["response_id"] or end.get("usage")!=body["usage"]):
                raise ValueError("API receipt not linked to study ledger")
    return b


def execute_trial(factory,spec,case,treatment,api,audit=False):
    factory.evaluator.cache.clear()  # Never share external assessment across treatments.
    if treatment in factory.factory.selector_cache:factory.factory.selector_cache[treatment]={}
    else:factory.control_cache[treatment]={}
    labels={t.id:t.label for t in spec.topics}
    user=KeyedTranscriptRecipient(api,factory.checks,labels)
    return execute(factory,treatment,(case["metadata"]["case_index"],0),parameters(0),
                   recipient=user,measure_at=CHECKPOINTS,capture=True,audit=audit)


@contextmanager
def study_lock(out):
    lock=out/".run.lock"
    try:fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError:raise RuntimeError("Study already locked. If a previous process crashed, confirm it is stopped before removing .run.lock.") from None
    try:
        os.write(fd,str(os.getpid()).encode());os.close(fd);yield
    finally:lock.unlink(missing_ok=True)


def run(out,plan,max_calls,*,client=None,max_new_trials=None,rates=None,soft_usd=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    with study_lock(out):
        match_or_create(out/"plan.json",plan);match_or_create(out/"provenance.json",fingerprints())
        # Fixed pricing assumptions stored separately; subsequent runs can raise
        # limits, but may not silently change the declared pricing basis.
        match_or_create(out/"pricing.json",dict(rates_per_million=list(rates) if rates is not None else None,
                            scope="Known token usage only. Does not include unknown usage, taxes or any other fees. Soft stop is not a spending guarantee."))
        ledger=Ledger(out/"api_attempts.jsonl",max_calls,rates,soft_usd)
        if client is None:
            from openai import OpenAI
            client=OpenAI(max_retries=0)
        new=0;reason="completed";(out/"cases").mkdir(exist_ok=True)
        try:

            fitted_by_fold={}
            folds_by_id={(f.repeat,f.fold):f for f,ids in jobs(plan["design"])}
            for item in plan["cases"]:
                fkey=(item["repeat"],item["fold"])
                if fkey not in fitted_by_fold:fitted_by_fold[fkey]=fit_fold(folds_by_id[fkey])
                fitted=fitted_by_fold[fkey]
                i=item["case_index"];name=item["id"];casepath=out/"cases"/name;casepath.mkdir(exist_ok=True)
                spec,tasks,case=make_case(fitted,i,plan["design"]["xai_backend"])
                match_or_create(casepath/"case.json",case)
                factory=TaskFactory(spec,tasks)
                for t in TREATMENTS:
                    trial=casepath/t;trial.mkdir(exist_ok=True);p=trial/"complete.json"
                    if p.exists():validate_trial(p,case,t,plan["model"],ledger);continue
                    if max_new_trials is not None and new>=max_new_trials:raise BudgetReached("Requested new-trial limit reached")
                    tid=f"{name}/{t}"
                    api=TrialAPI(plan["model"],trial/"api_cache",tid,ledger,client)
                    audit=item["audit"]
                    result,trace=execute_trial(factory,spec,case,t,api,audit)
                    if audit:
                        replay=TrialAPI(plan["model"],trial/"api_cache",tid,ledger,replay=True)
                        r,v=execute_trial(factory,spec,case,t,replay,audit)
                        if digest(v)!=result["trace_sha256"] or api.used!=replay.used:
                            raise ValueError("Cache-only trace replay disagreed")
                    body=dict(trial_id=tid,model=plan["model"],treatment=t,case_sha256=digest(case),
                              scope=spec.evidence_registry.scope,result=result,trace=trace,receipts=api.used,
                              replay_verified=audit)
                    write_json(p,dict(body=body,sha256=digest(body)));validate_trial(p,case,t,plan["model"],ledger)
                    new+=1
                    met=ledger.summary()
                    print(f"{name} {t}: accuracy={result['accuracy']:.3f}, moves={result['moves']}, "
                          f"attempts={met['attempts']}/{max_calls}, known USD={met['known_token_cost_usd']}",flush=True)
        except (BudgetReached,KeyboardInterrupt) as e:
            reason=str(e) or "Interrupted by user";print(reason+"; completed trials retained",flush=True)
        except Exception as e:
            reason=f"Stopped on {type(e).__name__}; see console error. Prior receipts retained."
            raise
        finally:
            write_json(out/"progress.json",dict(stop_reason=reason,expected_trials=plan["expected_trials"],
                       completed_trials=sum(1 for c in plan["cases"] for t in TREATMENTS
                            if (out/"cases"/c["id"]/t/"complete.json").exists()),usage=ledger.summary()))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model",default=PILOT_MODEL,help="Exact resolved model snapshot, not an automatically changing alias")
    p.add_argument("--cases-per-fold-class",type=int,default=10)
    p.add_argument("--max-api-calls",type=int,help="Cumulative attempt limit including failed calls and earlier invocations")
    p.add_argument("--max-new-trials",type=int,help="Optional controlled pause after this many additional trials")
    p.add_argument("--soft-usd-stop",type=float,help="Pause once known recorded token costs reach this threshold; not a hard spend cap")
    p.add_argument("--rates",nargs=3,type=float,metavar=("INPUT","CACHED","OUTPUT"),help="Custom USD per million token rates for another snapshot")
    p.add_argument("--xai-backend",choices=("exact","shap"),default="exact")
    p.add_argument("--output",type=Path,default=ROOT/"results"/"iris_llm_study"/"matched_150")
    p.add_argument("--analyze-only",action="store_true",help="No API key or API requests needed")
    a=p.parse_args(argv);out=a.output.resolve()
    from .analysis import analyze
    if a.analyze_only:analyze(out);return
    if not a.max_api_calls or a.max_api_calls<1:p.error("Explicit positive --max-api-calls required")
    if a.max_new_trials is not None and a.max_new_trials<1:p.error("max-new-trials must be positive")
    if a.soft_usd_stop is not None and (not math.isfinite(a.soft_usd_stop) or a.soft_usd_stop<=0):p.error("Invalid soft USD stop")
    rates=tuple(a.rates) if a.rates is not None else (PILOT_RATES if a.model==PILOT_MODEL else None)
    if rates is not None and any(not math.isfinite(r) or r<0 for r in rates):p.error("Invalid rates")
    if a.soft_usd_stop is not None and rates is None:p.error("Soft USD stop requires known rates")
    model=load_model(a.model)
    plan=make_plan(model,a.cases_per_fold_class,a.xai_backend)
    run(out,plan,a.max_api_calls,max_new_trials=a.max_new_trials,rates=rates,soft_usd=a.soft_usd_stop)
    analyze(out)
    print("Results:",out,flush=True)
