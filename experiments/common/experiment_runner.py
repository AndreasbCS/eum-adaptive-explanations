"""Controlled factorial experiment and strict offline reexecution.

This module orchestrates the existing finite dialogue engine and does not
modify its transition, evidence, observation or strategy definitions.
"""
from adaptive_explanations.compatibility.sources import source_path
import argparse
import csv
from dataclasses import replace
from datetime import datetime, timezone
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import platform
from math import isfinite
from collections import Counter
from time import perf_counter

from adaptive_explanations.core.dialogue import Agent, Kind
from adaptive_explanations.core.engine import Engine, Status, audit_trace
from adaptive_explanations.core.eum import ObservationType, full_minimal_eum
from experiments.common.experiment_design import Trial, TrialConfig, expand_plan, digest, canonical_json
from experiments.common.experiment_metrics import collect_metrics
from adaptive_explanations.replay.experiment_replay_compat import source_compatibility
from adaptive_explanations.replay.replay_compat import scenario_existed_at
from adaptive_explanations.replay.verification import formal_source_sha256, runtime_versions, compare, canonical
from adaptive_explanations.scenarios.factory import (build_scenario, configure_chat, chat_user_options,
                       chat_needs_user)
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.replay.trace import export

FORMAT_VERSION = 1
POLICY_VERSION = "scripted_per_topic_v1"
SCOPE = ("Deterministic scripted responses, not human understanding or comparative human effectiveness. "
         "The fixed treatment removes need/quality from PRESENT preference only; "
         "all treatments retain the EUM, shared goal, corrective policy and scheduling. "
         "Repetitions are technical reruns, not independent samples.")


def build_trial(cfg):
    """Use the same builder, then instantiate a pristine Engine with explicit priors.

    The base criterion and tie-break close over the validated spec and the
    supplied semantics, not an old dialogue state. Configure chat only after
    the fresh Engine is constructed. Never replace a live engine's EUM.
    """
    ident, version = cfg.scenario_identity
    original = load_scenario(ident, version=version, backend=cfg.xai_backend)
    spec = replace(original, model_metadata=original.metadata,
                   threshold=Fraction(cfg.threshold), max_attempts=cfg.max_attempts)
    weights = {kind: getattr(cfg, "weight_" + kind.value) for kind in ObservationType}
    base, _, oracle = build_scenario(spec, condition=cfg.condition, budget=cfg.budget,
                                  qbaf_backend=cfg.qbaf_backend, weights=weights,
                                  observation_model=cfg.observation_model)
    G = full_minimal_eum(spec.topic_ids, range(1,cfg.budget+1),
                         priors={"K": cfg.base_k, "U": cfg.base_u, "N": cfg.base_n},
                         weights=weights, observation_model=cfg.observation_model)
    initial = set(G.know.values()) | set(G.und.values()) | set(G.need.values())
    engine = Engine(G, initial, base.vocab, base.criterion, oracle,
                    base.claims.transform, cfg.budget, base.strategy.tie_break,
                    semantics=base.semantics)
    configure_chat(engine, spec)
    return engine, spec


def response_grade(profile, index):
    # The index starts at zero and is specific to the current topic.
    if profile == "positive":
        return "positive"
    if profile == "persistent_negative":
        return "negative"
    if profile == "negative_then_positive":
        return "negative" if index == 0 else "positive"
    if profile == "uncertain_then_positive":
        return "unclassified" if index == 0 else "positive"
    if profile == "alternating":
        return "negative" if index % 2 == 0 else "positive"
    if profile == "positive_then_negative":
        return "positive" if index == 0 else "negative"
    raise ValueError("Unknown profile.")


def select_user(engine, spec, cfg):
    """Choose a displayed legal move by identity and declared assessment rubric.

    Select each topic once in configured order. On a check, answer by the
    topic-specific count of previous CHECK/ANSWER pairs. After no unseen topic
    remains and the engine requests another non-check move, abort the script.
    This is an experimental stopping policy, not a formal terminal success.
    """
    D = engine.state.D
    options = chat_user_options(engine, spec)
    if D and D[-1].kind == Kind.CHECK:
        q = D[-1]
        bank = [a for a in spec.topic(q.topic).assessments if a.question == q.utterance]
        if len(bank) != 1:
            raise RuntimeError("Strategy selected a check outside the declared rubric.")
        n = sum(m.agent == Agent.UA and m.kind == Kind.ANSWER and m.topic == q.topic
                and i > 0 and D[i-1].kind == Kind.CHECK
                for i,m in enumerate(D))
        grade = response_grade(cfg.profile, n)
        a = bank[0]
        text = (a.positive if grade == "positive" else a.negative if grade == "negative"
                else spec.texts["uncertain"])
        matches = [m for m in options if m.agent == Agent.UA and m.kind == Kind.ANSWER
                   and m.topic == q.topic and m.utterance == text]
        if len(matches) != 1:
            raise RuntimeError("Response policy cannot select a unique legal answer.")
        return matches[0]
    visited = {m.topic for m in D if m.kind == Kind.OPEN}
    topics = spec.topic_ids if cfg.topic_order == "declared" else tuple(reversed(spec.topic_ids))
    for topic in topics:
        if topic not in visited:
            matches = [m for m in options if m.kind == Kind.OPEN and m.topic == topic]
            if len(matches) == 1:
                return matches[0]
    return None


def provenance():
    names = ("experiment_design.py", "experiment_runner.py", "experiment_metrics.py",
             "experiment_replay_compat.py", "trace.py", "replay.py")
    source = {n: sha256(source_path(n).read_text(encoding="utf-8").encode("utf-8")).hexdigest()
              for n in names}
    return {"formal_source_sha256": formal_source_sha256(),
            "experiment_source_sha256": source, "runtime_versions": runtime_versions()}


def execute(trial):
    """Run from a fresh registered task, audit, and export a complete record."""
    if not __debug__:
        raise RuntimeError("Run experiments without -O: formal audit uses assertions.")
    if not isinstance(trial, Trial):
        raise TypeError("Expected a resolved Trial.")
    cfg = trial.config
    e, spec = build_trial(cfg)
    while e.outcome.status == Status.RUNNING:
        if chat_needs_user(e):
            move = select_user(e, spec, cfg)
            if move is None:
                e.abort()
            else:
                e.advance_user(move)
        else:
            e.advance_explainer()
    if not audit_trace(e):
        raise RuntimeError("Formal trajectory audit did not pass.")
    metrics = collect_metrics(e, spec)
    # Check that the observed grades agree with the explicit scripted rubric.
    # This is not a measurement of extraction accuracy on independent data.
    for topic in spec.topic_ids:
        replies = [a for a in metrics["assessment_history"] if a["topic"] == topic]
        if any(a["observation"] != response_grade(cfg.profile, i) for i,a in enumerate(replies)):
            raise RuntimeError("Observed assessment grade differs from scripted rubric.")
    return canonical({
        "experiment_schema_version": FORMAT_VERSION, "policy": POLICY_VERSION,
        "trial_id": trial.id, "trial": trial.as_dict(), "provenance": provenance(),
        "operation_evidence": spec.evidence_registry.manifest() if spec.evidence_registry else None,
        "formal_trace": export(e, spec), "metrics": metrics,
    })


def verify_record(record):
    """Reexecute from configuration alone; compare every trajectory and metric.

    The saved user moves, observations, strengths and results are NOT inputs.
    Strict runtime and pinned source compatibility are intentional. This is separate from the
    historical web archive verifier and does not prove implementation correctness.
    """
    if not isinstance(record, dict) or record.get("experiment_schema_version") != FORMAT_VERSION:
        raise ValueError("Unsupported experiment record.")
    trial = Trial.from_dict(record.get("trial"))
    if record.get("trial_id") != trial.id or record.get("policy") != POLICY_VERSION:
        raise ValueError("Trial identity or policy mismatch.")
    compatibility = source_compatibility(record.get("provenance"), provenance())
    if not scenario_existed_at(record["provenance"]["formal_source_sha256"],trial.config.scenario_identity):
        raise ValueError("The recorded source predates the scenario.")
    fresh = execute(trial)
    # The only authorized difference is the pinned runner/compatibility-file
    # fingerprint. The saved record is never modified, and every other field
    # must match the regenerated execution.
    if compatibility != "exact":
        fresh["provenance"] = record["provenance"]
    compare(fresh, record, "experiment",
            approximate_strengths=trial.config.qbaf_backend == "qbaf-py")
    return {"verified": True, "trial_id": trial.id,
            "states": len(fresh["formal_trace"]["turns"]) + 1,
            "source_compatibility": compatibility}


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf-8")


def _write_csv(path, rows):
    if not rows:
        raise ValueError("Cannot write an empty results table.")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


TIMING_FIELDS = (
    "execution_seconds_including_setup_audit_export", "replay_seconds",
)


def _result_rows(record, timings):
    trial = Trial.from_dict(record["trial"])
    m = record["metrics"]
    row = {"trial_id":trial.id, "repetition":trial.repetition, **trial.config.as_dict(),
           **{k:v for k,v in m.items() if k not in
              {"topics","assessment_history","terminal_properties"}},
           "terminal_properties_json":canonical_json(m["terminal_properties"]),
           "replay_verified":True, **dict(zip(TIMING_FIELDS, timings))}
    topics = [{"trial_id":trial.id, "scenario":trial.config.scenario,
               "repetition":trial.repetition, **t} for t in m["topics"]]
    return row, topics


def _summary(rows):
    return {"trials":len(rows), "statuses":dict(Counter(r["status"] for r in rows)),
            "successes": sum(r["success"] for r in rows),
            "formal_audits_passed":sum(r["formal_audit_passed"] for r in rows),
            "replays_verified":sum(r["replay_verified"] for r in rows),
            "scope":SCOPE}


def _verify_csv(path, expected, *, timings=False):
    """Check all deterministic derived values; validate timing format only."""
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(expected[0]):
            raise ValueError(f"{path.name}: field mismatch.")
        rows = list(reader)
    if len(rows) != len(expected):
        raise ValueError(f"{path.name}: row count mismatch.")
    for actual, wanted in zip(rows, expected):
        for key, value in wanted.items():
            if timings and key in TIMING_FIELDS:
                n = float(actual[key])
                if not isfinite(n) or n < 0:
                    raise ValueError(f"{path.name}: invalid timing.")
            elif actual[key] != ("" if value is None else str(value)):
                raise ValueError(f"{path.name}: derived field mismatch: {key}.")


def run_plan(plan, output):
    """Persist all resolved conditions, full records and analysis-ready tables.

    Create a new directory (never overwrite previous runs). On infrastructure
    failure write a failure manifest and stop; do not silently drop trials or
    count execution exceptions as dialogue failures.
    """
    trials = expand_plan(plan)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    (out/"runs").mkdir()
    common = provenance()
    manifest = {"schema_version": FORMAT_VERSION, "scope": SCOPE,
                "policy": POLICY_VERSION, "provenance": common,
                "platform": platform.platform(), "plan": plan,
                "trial_ids": [t.id for t in trials], "completed": [],
                "status": "running"}
    _write_json(out/"manifest.json", manifest)
    rows, topic_rows = [], []
    try:
        for i, trial in enumerate(trials, 1):
            start = perf_counter()
            record = execute(trial)
            execution_seconds = perf_counter()-start
            start = perf_counter()
            report = verify_record(record)
            replay_seconds = perf_counter()-start
            if record["provenance"] != common:
                raise RuntimeError("Execution environment changed during the experiment.")
            filename = trial.id+".json"
            _write_json(out/"runs"/filename, record)
            m = record["metrics"]
            row, topics = _result_rows(record, (execution_seconds, replay_seconds))
            rows.append(row)
            topic_rows.extend(topics)
            manifest["completed"].append({"trial_id": trial.id, "sha256": digest(record)})
            _write_json(out/"manifest.json", manifest)
            print(f"[{i}/{len(trials)}] {trial.config.scenario} {trial.config.condition} "
                  f"{trial.config.observation_model} {trial.config.profile}: {m['status']}", flush=True)
        _write_csv(out/"trials.csv", rows)
        _write_csv(out/"topics.csv", topic_rows)
        summary = _summary(rows)
        _write_json(out/"summary.json", summary)
        manifest["status"] = "complete"
        _write_json(out/"manifest.json", manifest)
        return summary
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["failure"] = {"trial_id": trial.id, "type": type(exc).__name__, "message": str(exc)}
        _write_json(out/"manifest.json", manifest)
        raise


def verify_directory(output):
    """Recheck design, records and deterministic CSV/summary fields."""
    out = Path(output)
    manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    trials = expand_plan(manifest["plan"])
    expected = [t.id for t in trials]
    if (manifest.get("schema_version") != FORMAT_VERSION or manifest.get("policy") != POLICY_VERSION
        or manifest.get("status") != "complete"
        or manifest.get("trial_ids") != expected
        or [r["trial_id"] for r in manifest.get("completed", [])] != expected):
        raise ValueError("Incomplete, incompatible or inconsistent experiment manifest.")
    compatibility = source_compatibility(manifest.get("provenance"), provenance())
    if {p.name for p in (out/"runs").glob("*.json")} != {ident+".json" for ident in expected}:
        raise ValueError("Missing or unexpected run files.")
    reports, rows, topics = [], [], []
    for item in manifest["completed"]:
        record = json.loads((out/"runs"/(item["trial_id"]+".json")).read_text(encoding="utf-8"))
        if record.get("trial_id") != item["trial_id"] or digest(record) != item["sha256"]:
            raise ValueError("Run identity/digest mismatch.")
        if record.get("provenance") != manifest["provenance"]:
            raise ValueError("Run provenance differs from its manifest.")
        reports.append(verify_record(record))
        row, topic_rows = _result_rows(record, (0,0))
        rows.append(row)
        topics.extend(topic_rows)
    _verify_csv(out/"trials.csv", rows, timings=True)
    _verify_csv(out/"topics.csv", topics)
    compare(_summary(rows), json.loads((out/"summary.json").read_text(encoding="utf-8")), "summary")
    return {"verified": True, "trials":len(reports), "states":sum(r["states"] for r in reports),
            "source_compatibility":compatibility,
            "scope":"All canonical trial records and deterministic derived tables verified; wall times are not replayed."}


def main():
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=root/"configs"/"experiments"/"pilot.json")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path, help="Reexecute every canonical record in an existing result directory")
    args = parser.parse_args()
    if args.verify:
        if args.output is not None:
            parser.error("--verify cannot be combined with --output")
        print(json.dumps(verify_directory(args.verify), indent=2))
    else:
        plan = json.loads(args.plan.read_text(encoding="utf-8"))
        output = args.output or root/"results"/"experiments"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        print(json.dumps(run_plan(plan, output), indent=2))
        print("Results:", output)


if __name__ == "__main__":
    main()
