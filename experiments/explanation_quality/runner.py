"""Resumable case-major runner, with verified trial and case commit records."""
from pathlib import Path
from dataclasses import asdict
from time import perf_counter
from datetime import datetime,timezone
import argparse,gzip,json,os,math
from experiments.iris.iris_benchmark import ROOT,file_sha,write_json
from experiments.iris.iris_benchmark_cases import folds,fit_fold
from experiments.iris.iris_benchmark_engine import CaseEngineFactory
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_task_evaluation import jsonable
from experiments.iris.iris_task_llm import load_model
from experiments.iris_llm import runner as original
from experiments.iris_llm.api import TrialAPI,Ledger,BudgetReached,PILOT_MODEL,PILOT_RATES
from experiments.iris_llm_policy import policy as original_policy
from .design import make_plan,profiles_for,SCHEMA,SCOPE,CONDITIONS
from .execution import execute

def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))
def fingerprints():
    p=original.fingerprints()
    paths=[*Path(__file__).parent.glob("*.py"),
           Path(original_policy.__file__).resolve()]
    return dict(base=p,extension={f.relative_to(ROOT).as_posix():file_sha(f) for f in sorted(paths)})

def atomic_gzip(path,body):
    path=Path(path);tmp=path.with_name(path.name+".tmp")
    data=json.dumps(dict(body=body,sha256=digest(body)),sort_keys=True,allow_nan=False).encode("utf-8")
    with tmp.open("wb") as stream:
        with gzip.GzipFile(fileobj=stream,mode="wb",mtime=0) as f:f.write(data)
        stream.flush();os.fsync(stream.fileno())
    tmp.replace(path)

def trial_name(profile,policy,condition):return f"{profile}/{policy}__{condition}.json.gz"

def read_trial(path,case_hash,profile,policy,condition,plan,ledger=None):
    with gzip.open(path,"rt",encoding="utf-8") as f:r=json.load(f)
    b=r["body"]
    if r["sha256"]!=digest(b) or b["case_sha256"]!=case_hash or b["profile_id"]!=profile or b["policy"]!=policy or b["condition"]!=condition:
        raise ValueError(f"Trial identity/integrity mismatch: {path}")
    if b["declared_budget"]!=plan["budget"] or b["moves"]!=len(b["trace"]) or len(b["snapshots"])!=b["moves"]+1 or not b["verified_prefix"] or not b["faithful"]:
        raise ValueError(f"Trial trace mismatch: {path}")
    if b["trace_sha256"]!=digest(dict(trace=b["trace"],status=b["status"],snapshots=b["snapshots"],feedback=b["feedback"])):
        raise ValueError("Trace checksum mismatch")
    if [v["t"] for v in b["snapshots"]]!=list(range(b["moves"]+1)):raise ValueError("Missing prefix")
    if condition=="withheld" and any(v["feedback_positive"] or v["feedback_negative"] for v in b["snapshots"]):
        raise ValueError("Masked feedback leakage")
    if policy=="llm_selector":
        tid=f"{path.parent.parent.name}/{profile}/{policy}/{condition}"
        final=b["snapshots"][-1]
        if len(b["receipts"])!=final["known_api_calls"]:raise ValueError("Receipt count mismatch")
        for key,h in b["receipts"].items():
            rec=read(path.parent.parent/"receipts"/profile/condition/(key+".json"))
            v=rec["body"];r=v["request"]
            if rec["sha256"]!=h or digest(v)!=h or digest(r)!=key or r["trial"]!=tid or r["model_requested"]!=plan["model"] or v["model_resolved"]!=plan["model"]:
                raise ValueError("Unlinked API receipt")
            if ledger is not None:
                a=ledger.attempts.get(v["attempt"],{});z=ledger.responses.get(v["attempt"],{})
                if a.get("trial")!=tid or a.get("key")!=key or z.get("usage")!=v["usage"] or z.get("response_id")!=v["response_id"]:
                    raise ValueError("API receipt/ledger mismatch")
    elif b["receipts"]:raise ValueError("Unexpected API receipts in local policy")
    return b

class TimedLedger(Ledger):
    def __init__(self,*args,deadline,**kw):
        self.deadline=deadline
        super().__init__(*args,**kw)
    def begin(self,trial,key,kind):
        if perf_counter()>=self.deadline:raise BudgetReached("Runtime limit")
        return super().begin(trial,key,kind)

def expected_trials(case,plan):
    return [trial_name(f"p{j:03d}",p,c) for j in range(plan["profiles_per_case"])
            for p in plan["policies"] for c in plan["conditions"]]

def validate_case_marker(path,case,plan):
    p=Path(path);m=p/"complete.json"
    if not m.exists():return False
    v=read(m);names={"case.json",*expected_trials(case,plan)}
    if v["schema"]!=SCHEMA or v["case_id"]!=case["id"] or v["plan_sha256"]!=digest(plan) or set(v["sha256"])!=names:
        raise ValueError("Case commit manifest mismatch")
    for n,h in v["sha256"].items():
        if file_sha(p/n)!=h:raise ValueError(f"Case file changed: {p/n}")
    return True

def progress(out,plan,ledger,reason,started):
    done=0;partial=0
    for case in plan["cases"]:
        cp=out/"cases"/case["id"]
        if (cp/"complete.json").exists():done+=1
        elif cp.exists():partial+=sum((cp/n).exists() for n in expected_trials(case,plan))
    return dict(schema=SCHEMA,complete_cases=done,planned_cases=len(plan["cases"]),
                complete_matched_trials=done*plan["profiles_per_case"]*len(plan["policies"])*2,
                partial_case_trials=partial,planned_trials=plan["planned_trials"],
                complete=done==len(plan["cases"]),stop_reason=reason,invocation_seconds=perf_counter()-started,
                known_api_usage=ledger.summary() if ledger is not None else None)

def run(out,plan,max_calls=None,soft_usd=None,max_hours=9.,max_new_cases=None,client=None):
    out=Path(out).resolve();out.mkdir(parents=True,exist_ok=True)
    (out/"cases").mkdir(exist_ok=True)
    started=perf_counter();deadline=started+max_hours*3600 if max_hours is not None else float("inf")
    model=plan["model"];ledger=None
    with original.study_lock(out):
        original.match_or_create(out/"plan.json",plan)
        original.match_or_create(out/"provenance.json",fingerprints())
        if model:
            if not max_calls or max_calls<=0:raise ValueError("Explicit positive API-call cap required")
            rates=PILOT_RATES if model==PILOT_MODEL else None
            if soft_usd is not None and rates is None:raise ValueError("Soft cost cap requires the pinned model's stored rates")
            original.match_or_create(out/"pricing.json",dict(rates_per_million=list(rates) if rates else None,
                                                             scope="Known token usage, soft cap not a spending guarantee"))
            ledger=TimedLedger(out/"api_attempts.jsonl",max_calls,rates,soft_usd,deadline=deadline)
            if client is None:
                from openai import OpenAI
                client=OpenAI(max_retries=0,timeout=90.)
        fit={};fs={f.fold:f for f in folds(1,5,1729)};new=0;reason="completed"
        expected=len(plan["cases"]);tries=plan["profiles_per_case"]*len(plan["policies"])*2
        print(f"Explanation quality: {expected} cases × {tries} matched trials = {expected*tries:,}; budget {plan['budget']} moves.",flush=True)
        try:
            for i,case in enumerate(plan["cases"]):
                cp=out/"cases"/case["id"]
                if validate_case_marker(cp,case,plan):continue
                if max_new_cases is not None and new>=max_new_cases:raise BudgetReached("Requested new-case limit")
                if perf_counter()>=deadline:raise BudgetReached("Runtime limit")
                t=perf_counter();f=fs[case["fold"]]
                if case["train"]!=list(f.train) or case["test"]!=list(f.test):raise ValueError("Fold changed")
                if f.fold not in fit:fit[f.fold]=fit_fold(f)
                spec,tasks,obj=original.make_case(fit[f.fold],case["case_index"],plan["xai_backend"])
                # make_case checks identifiability of the full task bank.
                profiles=list(profiles_for(spec,case,plan))
                obj=jsonable(dict(**obj,profiles=[asdict(p) for p in profiles],case_id=case["id"]))
                cp.mkdir(exist_ok=True);original.match_or_create(cp/"case.json",obj)
                ch=digest(obj);factory=CaseEngineFactory(spec)
                # Same declared horizon for every case; immutable global model
                # can cover additional times without altering the policy.
                factory.budget=max(factory.budget,plan["budget"])
                for j,p in enumerate(profiles):
                    for pol in plan["policies"]:
                        for condition in plan["conditions"]:
                            n=trial_name(p.id,pol,condition);path=cp/n;path.parent.mkdir(exist_ok=True)
                            if path.exists():read_trial(path,ch,p.id,pol,condition,plan,ledger);continue
                            if perf_counter()>=deadline:raise BudgetReached("Runtime limit")
                            api=None
                            if pol=="llm_selector":
                                tid=f"{case['id']}/{p.id}/{pol}/{condition}"
                                api=TrialAPI(model,cp/"receipts"/p.id/condition,tid,ledger,client)
                            b=execute(factory,spec,tasks,p,pol,condition,plan["budget"],api,
                                      audit=bool(case["audit"] and j==0 and condition=="informative"))
                            b["case_sha256"]=ch
                            atomic_gzip(path,b);read_trial(path,ch,p.id,pol,condition,plan,ledger)
                    print(f"  {case['id']} profile {j+1}/{len(profiles)} complete",flush=True)
                names={"case.json",*expected_trials(case,plan)}
                write_json(cp/"complete.json",dict(schema=SCHEMA,case_id=case["id"],plan_sha256=digest(plan),
                           sha256={n:file_sha(cp/n) for n in sorted(names)}))
                if not validate_case_marker(cp,case,plan):raise ValueError("Missing case commit")
                new+=1
                msg=f"[{i+1}/{expected}] {case['id']}: {tries} matched trials; {perf_counter()-t:.1f}s"
                if ledger is not None:
                    meter=ledger.summary();msg+=f"; API attempts {meter['attempts']}/{max_calls}, known USD {meter['known_token_cost_usd']}"
                print(msg,flush=True)
                write_json(out/"progress.json",progress(out,plan,ledger,"running",started))
        except (KeyboardInterrupt,BudgetReached) as exc:
            reason=str(exc) or "Interrupted by user";print(reason+"; complete cases and partial-trial checkpoints retained.",flush=True)
        except Exception as exc:
            reason=f"Error: {type(exc).__name__}; committed cases retained"
            raise
        finally:
            write_json(out/"progress.json",progress(out,plan,ledger,reason,started))
    return out

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("smoke","pilot","overnight"),default="overnight")
    p.add_argument("--profiles",type=int)
    p.add_argument("--cases-per-stratum",type=int,help="1..10 cases per fold/class (15 strata)")
    p.add_argument("--budget",type=int,default=48)
    p.add_argument("--seed",type=int,default=20261227)
    p.add_argument("--xai-backend",choices=("exact","shap"),default="exact")
    p.add_argument("--model",default=PILOT_MODEL)
    p.add_argument("--no-llm",action="store_true",help="Separate offline plan; omit LLM selector")
    p.add_argument("--max-api-calls",type=int)
    p.add_argument("--soft-usd-stop",type=float)
    p.add_argument("--max-hours",type=float,default=9.)
    p.add_argument("--max-new-cases",type=int)
    p.add_argument("--output",type=Path)
    p.add_argument("--analyze-only",type=Path)
    p.add_argument("--skip-analysis",action="store_true")
    a=p.parse_args(argv)
    from .analysis import analyze
    if a.analyze_only:analyze(a.analyze_only);return
    if not math.isfinite(a.max_hours) or a.max_hours<=0:p.error("Positive max-hours required")
    if a.soft_usd_stop is not None and (not math.isfinite(a.soft_usd_stop) or a.soft_usd_stop<=0):p.error("Invalid soft USD stop")
    if a.max_new_cases is not None and a.max_new_cases<1:p.error("Positive max-new-cases required")
    if not a.no_llm and (a.max_api_calls is None or a.max_api_calls<1):p.error("Specify --max-api-calls, or --no-llm")
    plan=make_plan(a.mode,a.profiles,a.budget,a.seed,a.xai_backend,a.model,not a.no_llm,a.cases_per_stratum)
    out=a.output or ROOT/"results"/"explanation_quality"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    if plan["model"]:load_model(plan["model"])
    out=run(out,plan,a.max_api_calls,a.soft_usd_stop,a.max_hours,a.max_new_cases)
    if not a.skip_analysis:analyze(out)
    print("Results:",out,flush=True)
