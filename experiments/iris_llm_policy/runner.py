"""Add 150 LLM-policy trials paired to the frozen earlier single-LLM study."""
from pathlib import Path
import argparse
import json
import math
from adaptive_explanations.xai.evidence import digest
from experiments.iris.iris_benchmark import ROOT,write_json,file_sha,jobs
from experiments.iris.iris_benchmark_cases import fit_fold
from experiments.iris.iris_task_execution import execute
from experiments.iris.iris_task_recipient import parameters
from experiments.iris.iris_task_llm import load_model
from experiments.iris.iris_provenance import compatible_provenance
from experiments.iris_llm.keyed import KeyedTranscriptRecipient
from experiments.iris_llm import runner as original
from experiments.iris_llm.api import TrialAPI,Ledger,BudgetReached
from .policy import PolicyFactory,TREATMENT,SYSTEM,KIND

SCHEMA="iris_eum_vs_llm_policy_v1"
SCOPE=("Matched EUM-based strategy versus grounded LLM policy; identical fixed model contexts, recipient model and prompts, "
       "XAI evidence, bank, assessment cap, scheduler and formal move horizon; no human comprehension claim. "
       "The LLM policy has coverage-only termination, no EUM estimate or EUM goal, and a formal shadow audit. "
       "Only one new policy arm is executed; the preceding EUM-based trials are reused without new API calls. "
       "Primary terminal external accuracy, comparisons only on completed pairs; no primary inference until all planned pairs complete.")


def read(p):return json.loads(Path(p).read_text(encoding="utf-8"))


def reference_plan(reference):
    reference=Path(reference).resolve()
    p=read(reference/"plan.json")
    expected=original.make_plan(p["model"],p["design"]["cases_per_class_per_fold"],p["design"]["xai_backend"])
    if p!=expected:raise ValueError("Reference must be the unchanged matched single-LLM study plan")
    return p


def make_plan(reference):
    p=reference_plan(reference)
    return dict(schema=SCHEMA,model=p["model"],design=p["design"],cases=p["cases"],
                treatments=["full",TREATMENT],checkpoints=p["checkpoints"],
                expected_new_trials=len(p["cases"]),expected_pairs=len(p["cases"]),
                reference_plan_sha256=file_sha(Path(reference)/"plan.json"),
                reference_provenance_sha256=file_sha(Path(reference)/"provenance.json"),
                reference_pricing_sha256=file_sha(Path(reference)/"pricing.json"),
                confirmation_system=p["confirmation_system"],evaluation_system=p["evaluation_system"],
                evaluation_protocol=p["evaluation_protocol"],selector_system=SYSTEM,selector_kind=KIND,
                candidate_rule="Deterministic pending COMPUTE/PRESENT; afterward topic-correct bank PRESENT/CHECK, CLARIFY and CLOSE, filtered by protocol, evidence, coverage and shared attempt cap; no EUM-derived gate.",
                primary_outcome="terminal external all-task accuracy, full minus llm_policy",
                analysis_seed=p["analysis_seed"],bootstrap_reps=p["bootstrap_reps"],alpha=p["alpha"],scope=SCOPE)


def fingerprints():
    p=original.fingerprints()
    files=Path(__file__).parent.glob("*.py")
    return dict(base=p,extension={f.relative_to(ROOT).as_posix():file_sha(f) for f in sorted(files)})


def verify_reference(reference,plan,*,check_runtime=False):
    reference=Path(reference).resolve()
    for name in ("plan","provenance","pricing"):
        if file_sha(reference/(name+".json"))!=plan["reference_"+name+"_sha256"]:
            raise ValueError(f"Reference {name} changed; refusing mismatched comparison")
    if check_runtime and not compatible_provenance(read(reference/"provenance.json"), original.fingerprints()):
        raise ValueError("Reference source/runtime differs. Run on the same project and interpreter used for the previous study.")
    return reference_plan(reference)


def verify_case(item,case):
    md=case["metadata"]
    if (md["case_index"],md["repeat"],md["fold"],md["case_actual_class"])!=(item["case_index"],item["repeat"],item["fold"],item["actual_class"]):
        raise ValueError("Original Iris case or fold mismatch")
    if md["provenance"]["train_indices"]!=item["train"] or md["provenance"]["test_indices"]!=item["test"]:
        raise ValueError("Fold model context does not match planned split")


def validate_policy_trial(path,case,model,ledger):
    rec=read(path);b=rec["body"];r=b["result"];trace=b["trace"]
    if rec["sha256"]!=digest(b) or b["case_sha256"]!=digest(case):raise ValueError("Corrupt policy trial")
    if (b["trial_id"],b["treatment"],b["model"],b["scope"])!=(f"{path.parent.parent.name}/{TREATMENT}",TREATMENT,model,case["metadata"]["scope"]):
        raise ValueError("Policy trial identity mismatch")
    if r["treatment"]!=TREATMENT or r["mae"] is not None or r["eum_goal_success"] is not None:raise ValueError("Improper LLM policy metrics")
    if trace["status"]!=r["status"] or trace["external_events"]!=r["events"] or digest(trace)!=r["trace_sha256"] or r["moves"]!=len(trace["moves"]) or r["faithful"]!=1:
        raise ValueError("Policy trace mismatch")
    bank=case["task_bank"];ids=[q["query"]["id"] for q in bank];transfer=[q["query"]["id"] for q in bank if q["query"]["group"]=="transfer"];marks=trace["terminal_marks"]
    if (set(marks)!=set(ids) or set(marks.values())-{0,1} or r["task_marks"]!="b"+"".join(str(marks[k]) for k in ids) or
        not math.isclose(r["accuracy"],sum(marks.values())/len(ids)) or not math.isclose(r["transfer_accuracy"],sum(marks[k] for k in transfer)/len(transfer))):
        raise ValueError("Policy grade mismatch")
    if not b["receipts"]:raise ValueError("Missing request receipts")
    decisions=0
    for key,h in b["receipts"].items():
        z=read(path.parent/"api_cache"/(key+".json"));body=z["body"];req=body["request"];a=body["attempt"]
        if z["sha256"]!=h or digest(body)!=h or digest(req)!=key or body["model_resolved"]!=model or req["model_requested"]!=model or req["trial"]!=b["trial_id"]:raise ValueError("Policy receipt integrity mismatch")
        start=ledger.attempts.get(a,{});end=ledger.responses.get(a,{})
        if start.get("key")!=key or start.get("trial")!=b["trial_id"] or end.get("model_resolved")!=model or end.get("response_id")!=body["response_id"] or end.get("usage")!=body["usage"]:raise ValueError("Policy receipt ledger mismatch")
        if req["kind"]==KIND:
            decisions+=1
            if req["system"]!=SYSTEM or body["response"]["option_id"] not in [o["option_id"] for o in req["payload"]["options"]]:
                raise ValueError("Invalid selector receipt")
    if decisions!=b["selector_calls"]:raise ValueError("Selector call accounting mismatch")
    return b


def execute_policy(spec,tasks,case,api,audit=False):
    factory=PolicyFactory(spec,tasks,api);labels={t.id:t.label for t in spec.topics}
    user=KeyedTranscriptRecipient(api,factory.checks,labels)
    result,trace=execute(factory,TREATMENT,(case["metadata"]["case_index"],0),parameters(0),
                         recipient=user,measure_at=original.CHECKPOINTS,capture=True,audit=audit)
    return result,trace,len(factory.policy.selected)


def run(reference,out,plan,max_calls,*,client=None,max_new_trials=None,soft_usd=None):
    reference=Path(reference).resolve();out=Path(out).resolve()
    if reference==out or reference in out.parents or out in reference.parents:raise ValueError("Use a separate sibling study directory")
    if (reference/".run.lock").exists():raise RuntimeError("Wait until the original EUM experiment is stopped or completed")
    verify_reference(reference,plan,check_runtime=True)
    pricing=read(reference/"pricing.json");rates=pricing["rates_per_million"]
    out.mkdir(parents=True,exist_ok=True)
    with original.study_lock(out):
        original.match_or_create(out/"plan.json",plan)
        original.match_or_create(out/"provenance.json",fingerprints())
        original.match_or_create(out/"pricing.json",pricing)
        ledger=Ledger(out/"api_attempts.jsonl",max_calls,rates,soft_usd)
        if client is None:
            from openai import OpenAI
            client=OpenAI(max_retries=0)
        new=0;reason="completed";(out/"cases").mkdir(exist_ok=True)
        try:
            folds={(f.repeat,f.fold):f for f,ids in jobs(plan["design"])};fitted={}
            for item in plan["cases"]:
                fkey=(item["repeat"],item["fold"]);i=item["case_index"];name=item["id"]
                if fkey not in fitted:fitted[fkey]=fit_fold(folds[fkey])
                spec,tasks,case=original.make_case(fitted[fkey],i,plan["design"]["xai_backend"]);verify_case(item,case)
                ref_case=reference/"cases"/name/"case.json"
                if ref_case.exists() and read(ref_case)!=case:raise ValueError("Reference and policy case banks differ")
                cp=out/"cases"/name;cp.mkdir(exist_ok=True);original.match_or_create(cp/"case.json",case)
                tp=cp/TREATMENT;tp.mkdir(exist_ok=True);p=tp/"complete.json"
                if p.exists():validate_policy_trial(p,case,plan["model"],ledger);continue
                if max_new_trials is not None and new>=max_new_trials:raise BudgetReached("Requested new-trial limit reached")
                tid=f"{name}/{TREATMENT}";api=TrialAPI(plan["model"],tp/"api_cache",tid,ledger,client)
                result,trace,count=execute_policy(spec,tasks,case,api,item["audit"])
                if item["audit"]:
                    replay=TrialAPI(plan["model"],tp/"api_cache",tid,ledger,replay=True)
                    r,v,n=execute_policy(spec,tasks,case,replay,True)
                    if digest(v)!=result["trace_sha256"] or replay.used!=api.used or n!=count:raise ValueError("Policy replay disagreement")
                b=dict(trial_id=tid,treatment=TREATMENT,model=plan["model"],case_sha256=digest(case),scope=spec.evidence_registry.scope,
                       result=result,trace=trace,receipts=api.used,selector_calls=count,replay_verified=item["audit"])
                write_json(p,dict(body=b,sha256=digest(b)));validate_policy_trial(p,case,plan["model"],ledger)
                new+=1;meter=ledger.summary()
                print(f"{name} LLM-policy: accuracy={result['accuracy']:.3f}, moves={result['moves']}, "
                      f"selector calls={count}, attempts={meter['attempts']}/{max_calls}, known USD={meter['known_token_cost_usd']}",flush=True)
        except (BudgetReached,KeyboardInterrupt) as e:
            reason=str(e) or "Interrupted by user";print(reason+"; completed trials retained",flush=True)
        except Exception as e:
            reason=f"Stopped on {type(e).__name__}; prior receipts retained; see console error."
            raise
        finally:
            write_json(out/"progress.json",dict(stop_reason=reason,expected_new_trials=plan["expected_new_trials"],
                       completed_new_trials=sum((out/"cases"/c["id"]/TREATMENT/"complete.json").exists() for c in plan["cases"]),
                       usage=ledger.summary()))
    return out


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference",type=Path,default=ROOT/"results/iris_llm_study/matched_150")
    p.add_argument("--output",type=Path,default=ROOT/"results/iris_llm_policy_comparison/matched_150")
    p.add_argument("--max-api-calls",type=int)
    p.add_argument("--max-new-trials",type=int)
    p.add_argument("--soft-usd-stop",type=float)
    p.add_argument("--analyze-only",action="store_true")
    a=p.parse_args(argv);ref=a.reference.resolve();out=a.output.resolve()
    from .analysis import analyze
    if a.analyze_only:analyze(ref,out);return
    if not a.max_api_calls or a.max_api_calls<1:p.error("Explicit positive cumulative request cap required")
    if a.max_new_trials is not None and a.max_new_trials<1:p.error("max-new-trials must be positive")
    if a.soft_usd_stop is not None and (not math.isfinite(a.soft_usd_stop) or a.soft_usd_stop<=0):p.error("Invalid soft USD stop")
    plan=make_plan(ref)
    if a.soft_usd_stop is not None and read(ref/"pricing.json")["rates_per_million"] is None:p.error("Soft USD stop requires reference rates")
    load_model(plan["model"])
    run(ref,out,plan,a.max_api_calls,max_new_trials=a.max_new_trials,soft_usd=a.soft_usd_stop)
    analyze(ref,out)
    print("Results:",out,flush=True)
