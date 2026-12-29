"""Controlled assessment-capacity and knowledge-demonstration study.

A separate user-policy study; never alters an explainer move or fabricates
observations. The ordinary experiment runner and no-DK diagnostic are retained.
"""
from adaptive_explanations.compatibility.sources import study_transition
import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import json

from adaptive_explanations.core.dialogue import Agent, Kind
from adaptive_explanations.core.engine import Status, audit_trace
from adaptive_explanations.core.eum import Observation, ObservationType, dfquad, full_minimal_eum
from experiments.common.experiment_design import Trial, TrialConfig, digest
from experiments.common.experiment_runner import build_trial, response_grade, select_user, provenance
from experiments.common.experiment_metrics import collect_metrics
from adaptive_explanations.scenarios.factory import chat_needs_user, chat_user_options
from adaptive_explanations.replay.trace import export
from adaptive_explanations.replay.verification import canonical

VERSION = "assessment_and_demonstration_v1"
SCENARIOS = ("iris_granular@1", "iris_granular_enriched@1")
MODES = ("checks_only", "offer_one_demonstration")
SCOPE = (
    "Controlled scripted user evidence, not actual human knowledge, self-report validity "
    "or comparative effectiveness. One canonical demonstration per topic at most; "
    "only at an existing CLARIFY user turn following a negative and subsequent positive "
    "assessment on that topic, while its understanding remains below threshold. "
    "The user script provides the assertion; the explainer never fabricates it. "
    "The expanded scenario adds two distinct confirmation items and opts into "
    "duplicate-demonstration abstention. No formal EUM/protocol/strategy changes."
)


def choose_user(engine, spec, cfg, mode):
    if mode not in MODES:
        raise ValueError("Unknown evidence-acquisition policy.")
    D = engine.state.D
    if mode == "offer_one_demonstration" and D and D[-1].kind == Kind.CLARIFY:
        c = D[-1].topic
        hist = [o for obs in engine.gamma.observations for o in obs if o.topic == c]
        observed_recovery = any(p.kind == ObservationType.POSITIVE and
                                any(n.kind == ObservationType.NEGATIVE and n.time < p.time for n in hist)
                                for p in hist)
        asserted = any(m.agent == Agent.UA and m.kind == Kind.ASSERT and m.topic == c for m in D)
        understood = engine.semantics(engine.state.M.q)[engine.state.M.und[c]] >= spec.threshold
        if observed_recovery and not asserted and not understood:
            matches = [m for m in chat_user_options(engine, spec)
                       if m.kind == Kind.ASSERT and m.topic == c and m.utterance == spec.topic(c).demonstrate]
            if len(matches) == 1:
                return matches[0]
    return select_user(engine, spec, cfg)


def exact_strength(cfg, grades, demonstrations=0):
    """Use the existing exact semantics, not an alternative influence formula."""
    if type(demonstrations) is not int or not 0 <= demonstrations <= 1:
        raise ValueError("Study allows zero or one distinct knowledge demonstration.")
    grades = tuple(grades)
    if len(grades)>8 or any(g not in ("positive","negative","unclassified") for g in grades):
        raise ValueError("Outside bounded response history.")
    G = full_minimal_eum(
        ("c",), range(1,max(1,len(grades)+demonstrations)+1),
        priors={"K": cfg.base_k, "U": cfg.base_u, "N": cfg.base_n},
        weights={k:getattr(cfg,"weight_"+k.value) for k in ObservationType},
        observation_model=cfg.observation_model)
    active = set(G.know.values()) | set(G.und.values()) | set(G.need.values())
    for i, g in enumerate(grades,1):
        if g != "unclassified":
            active.add(G.obs[Observation(ObservationType(g),"c",i)])
    if demonstrations:
        active.add(G.obs[Observation(ObservationType.DEMONSTRATE,"c",len(grades)+1)])
    values = dfquad(G.q.restrict(active))
    return values[G.know["c"]], values[G.und["c"]]


def scope_bounds(cfg,spec,mode):
    """Optimistic per-topic bound with 0/1 DK, no scheduling or joint budget.

    The retry-use cap is an assumption, not a hard protocol restriction.
    DK is possible in the relaxation only after a negative then a positive.
    The relaxation ignores its actual CLARIFY timing and threshold-related
    eligibility. All prefixes within the declared cap are evaluated exactly.
    """
    cap_d = int(mode=="offer_one_demonstration")
    rows = {}
    for c in spec.topic_ids:
        cap = len(spec.topic(c).assessments)*cfg.max_attempts
        if cap>8:
            raise ValueError("Bounded diagnostic supports up to 8 assessment responses.")
        grades = [response_grade(cfg.profile,i) for i in range(cap)]
        vals = []
        for n in range(cap+1):
            prefix=grades[:n]
            recovery=any(g=="positive" and "negative" in prefix[:i]
                         for i,g in enumerate(prefix))
            maximum_d=cap_d if recovery else 0
            vals.extend((n,d,exact_strength(cfg,prefix,d)[1]) for d in range(maximum_d+1))
        feasible = [(n,d) for n,d,v in vals if v>=spec.threshold]
        rows[c] = {
            "assessments":len(spec.topic(c).assessments), "assumed_assessment_cap":cap,
            "assumed_distinct_demonstration_cap":cap_d,
            "optimistic_upper_bound":str(max(v for _,_,v in vals)),
            "threshold":str(spec.threshold),
            "can_reach_in_relaxation":bool(feasible),
            "minimum_evidence_moves":min((2*n+d for n,d in feasible),default=None),
        }
    return rows


def study_provenance():
    return {**provenance(),"evidence_acquisition_sha256":sha256(Path(__file__).read_text(encoding="utf-8").encode()).hexdigest()}


def treatment_id(trial,mode):
    return digest({"trial":trial.as_dict(),"mode":mode,"policy":VERSION})


def execute(trial,mode):
    if not __debug__:
        raise RuntimeError("Run with formal audit enabled.")
    cfg = trial.config
    if (cfg.scenario not in SCENARIOS or cfg.qbaf_backend!="reference" or
            cfg.xai_backend!="exact" or mode not in MODES):
        raise ValueError("Study uses registered granular Iris scenarios and exact reference backends.")
    e,spec=build_trial(cfg)
    while e.outcome.status==Status.RUNNING:
        if chat_needs_user(e):
            move=choose_user(e,spec,cfg,mode)
            if move is None:
                e.abort()
            else:
                e.advance_user(move)
        else:
            e.advance_explainer()
    if not audit_trace(e):
        raise RuntimeError("Formal audit did not pass.")
    m=collect_metrics(e,spec)
    G=e.global_eum
    demonstrations=[]
    hist=Counter()
    for i,(move,obs) in enumerate(zip(e.gamma.D,e.gamma.observations),1):
        for o in obs:
            if o.kind!=ObservationType.DEMONSTRATE:
                continue
            if (move.agent!=Agent.UA or move.kind!=Kind.ASSERT or o.topic!=move.topic
                    or move.utterance!=spec.topic(o.topic).demonstrate):
                raise ValueError("Demonstration not justified by the declared assertion.")
            hist[o.topic]+=1
            prev=e.semantics(e.gamma.states[i-1].M.q);after=e.semantics(e.gamma.states[i].M.q)
            demonstrations.append({"t":i,"topic":o.topic,"utterance":move.utterance,
                                   "knowledge_before":str(prev[G.know[o.topic]]),
                                   "knowledge_after":str(after[G.know[o.topic]]),
                                   "understanding_before":str(prev[G.und[o.topic]]),
                                   "understanding_after":str(after[G.und[o.topic]])})
    if any(n>int(mode=="offer_one_demonstration") for n in hist.values()):
        raise ValueError("Undeclared or repeated demonstration.")
    for c in spec.topic_ids:
        grades=[a["observation"] for a in m["assessment_history"] if a["topic"]==c]
        if grades != [response_grade(cfg.profile,i) for i in range(len(grades))]:
            raise ValueError("Assessment response script changed.")
        k,u=exact_strength(cfg,grades,hist[c])
        final=e.semantics(e.state.M.q)
        if (k,u)!=(final[G.know[c]],final[G.und[c]]):
            raise ValueError("Independent reduced EUM disagrees with final state.")
    checks=Counter((move.topic,move.utterance) for move in e.gamma.D if move.kind==Kind.CHECK)
    cap_respected=all(n<=spec.max_attempts for n in checks.values())
    bounds=scope_bounds(cfg,spec,mode)
    excluded=any(not b["can_reach_in_relaxation"] for b in bounds.values())
    if m["success"] and excluded and cap_respected:
        raise ValueError("Observed success contradicts the conditional bound.")
    return canonical({"schema":1,"policy":VERSION,"scope":SCOPE,"mode":mode,
                      "trial":trial.as_dict(),"id":treatment_id(trial,mode),
                      "provenance":study_provenance(),"metrics":m,"demonstrations":demonstrations,
                      "assessment_cap_respected":cap_respected,
                      "conditional_unattainability":excluded,
                      "bounds":bounds,"formal_trace":export(e,spec)})


def _compatible(recorded):
    current = study_provenance()
    return recorded == current or study_transition("evidence", recorded, current)


def verify_record(record):
    if not _compatible(record.get("provenance")):
        raise ValueError("Study source or runtime differs; use the recorded environment.")
    fresh=execute(Trial.from_dict(record["trial"]),record["mode"])
    fresh["provenance"] = record["provenance"]
    if fresh!=record:
        raise ValueError("Evidence-acquisition replay mismatch.")
    return True


def design():
    # Fixed, finite comparison; repetitions are technical, not independent samples.
    return [(Trial(TrialConfig(scenario=s,budget=36,profile=p)),m)
            for s in SCENARIOS for p in ("positive","negative_then_positive") for m in MODES]


def _write(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")


def run(output):
    output=Path(output)
    output.mkdir(parents=True,exist_ok=False)
    (output/"runs").mkdir()
    trials=design()
    manifest={"policy":VERSION,"scope":SCOPE,"status":"running","provenance":study_provenance(),
              "design":[{"trial":t.as_dict(),"mode":m,"id":treatment_id(t,m)} for t,m in trials],
              "completed":[]}
    _write(output/"manifest.json",manifest)
    rows=[]
    for trial,mode in trials:
        record=execute(trial,mode)
        verify_record(record)
        ident=record["id"];metrics=record["metrics"]
        _write(output/"runs"/(ident+".json"),record)
        manifest["completed"].append({"id":ident,"sha256":digest(record)})
        _write(output/"manifest.json",manifest)
        rows.append({"id":ident,"scenario":trial.config.scenario,"profile":trial.config.profile,
                     "mode":mode,"budget":trial.config.budget,"status":metrics["status"],
                     "moves":metrics["moves"],"demonstrations":len(record["demonstrations"]),
                     "conditional_unattainability":record["conditional_unattainability"],
                     "assessment_cap_respected":record["assessment_cap_respected"],
                     "formal_audit_passed":True,"replay_verified":True})
        print(trial.config.scenario,trial.config.profile,mode,metrics["status"],
              "moves",metrics["moves"],"DK",len(record["demonstrations"]),flush=True)
    with (output/"trials.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    summary={"trials":len(rows),"statuses":dict(Counter(r["status"] for r in rows)),
             "formal_audits_passed":len(rows),"replays_verified":len(rows),
             "demonstrations":sum(r["demonstrations"] for r in rows),"scope":SCOPE}
    _write(output/"summary.json",summary)
    manifest["status"]="complete";_write(output/"manifest.json",manifest)
    return summary


def verify_directory(output):
    output=Path(output);manifest=json.loads((output/"manifest.json").read_text(encoding="utf-8"))
    expected=[{"trial":t.as_dict(),"mode":m,"id":treatment_id(t,m)} for t,m in design()]
    if (manifest["status"]!="complete" or manifest["design"]!=expected or
            not _compatible(manifest["provenance"]) or
            [r["id"] for r in manifest["completed"]]!=[r["id"] for r in expected]):
        raise ValueError("Incomplete or incompatible study manifest.")
    for item in manifest["completed"]:
        record=json.loads((output/"runs"/(item["id"]+".json")).read_text(encoding="utf-8"))
        if record["id"]!=item["id"] or digest(record)!=item["sha256"]:
            raise ValueError("Study record integrity mismatch.")
        verify_record(record)
    return {"verified":True,"trials":len(expected)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--verify",type=Path)
    args=parser.parse_args()
    if args.verify:
        print(json.dumps(verify_directory(args.verify),indent=2))
    else:
        folder=args.output or Path("results/evidence_acquisition")/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        print(json.dumps(run(folder),indent=2));print("Results:",folder.resolve())


if __name__=="__main__":
    main()
