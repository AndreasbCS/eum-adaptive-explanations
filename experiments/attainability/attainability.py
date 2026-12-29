"""Goal reachability diagnostics for the minimal EUM / completeness experiments.

No changes to the protocol, strategy, observations, semantics or goal.
The assessment-cap and move-cost model is a relaxation, not the dialogue engine.
"""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from functools import lru_cache
import argparse
import csv
import json
from pathlib import Path
import zipfile

from adaptive_explanations.core.dialogue import PROTOCOL_VERSION
from adaptive_explanations.core.eum import Observation, ObservationType, dfquad, full_minimal_eum
from experiments.common.experiment_design import Trial, expand_plan, digest
from experiments.common.experiment_runner import FORMAT_VERSION, POLICY_VERSION, provenance, response_grade
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.replay.replay_compat import granular_experiment_compatibility, evidence_experiment_compatibility, scenario_existed_at

# Alternating temporal attacks can produce very large exact fractions.
# Beyond this limit, analytic upper bounds remain valid; no exhaustive claim.
MAX_EXACT_RESPONSES = 8
SCOPE = (
    "Completeness goal, inclusion-minimal declared dependency profile, exact DF-QuAD, "
    "uniform configured priors and observation weights, no demonstrations, "
    "scripted responses per topic or freely favourable positive responses. "
    "Assessment-use cap is a diagnostic assumption, not a protocol restriction. "
    "Budget relaxation counts CHECK/ANSWER and one OPEN per assessed topic, ignoring "
    "required presentations, computations, scheduling and closure. "
    "Attainability in the relaxation is not a legal-dialogue witness. "
    "No claim about human understanding."
)


def ceiling(cfg, positives):
    """Upper bound with at most this many positive observations and no DK.

    Positive strengths cannot exceed their initial strengths; deleting negative
    influence can only raise U. Attained by a purely positive history.
    """
    if type(positives) is not int or positives < 0:
        raise ValueError("Expected a nonnegative positive-observation count.")
    u, k, p = map(Fraction, (cfg.base_u, cfg.base_k, cfg.weight_positive))
    return 1 - (1-u)*(1-k)*(1-p)**positives


def minimum_positives(cfg):
    """Exact minimum for the favourable model; None if no finite count works."""
    theta, p = Fraction(cfg.threshold), Fraction(cfg.weight_positive)
    if ceiling(cfg, 0) >= theta:
        return 0
    if p == 0 or (theta == 1 and p < 1):
        return None
    if p == 1:
        return 1
    # Binary search exact rational comparisons. Avoid unbounded computation
    # for arbitrarily tiny weights; return an explicit resource-limit error.
    hi = 1
    while ceiling(cfg, hi) < theta:
        if hi >= 1024:
            raise ValueError("Minimum favourable count exceeds diagnostic limit 1024.")
        hi *= 2
    lo = 0
    while hi-lo > 1:
        mid = (lo+hi)//2
        if ceiling(cfg, mid) >= theta:
            hi = mid
        else:
            lo = mid
    return hi


def favourable_weight_interval(cfg, positives):
    """Certified enclosure of the minimum favourable positive base weight.

    Exact endpoints (width <= 2**-20). None means no feasible weight.
    """
    theta = Fraction(cfg.threshold)
    if ceiling(cfg, 0) >= theta:
        return [Fraction(0), Fraction(0)]
    if not positives:
        return None
    if theta == 1:
        return [Fraction(1), Fraction(1)]
    residual = (1-Fraction(cfg.base_u))*(1-Fraction(cfg.base_k))
    lo, hi = Fraction(0), Fraction(1)
    for _ in range(20):
        mid = (lo+hi)/2
        if 1-residual*(1-mid)**positives >= theta:
            hi = mid
        else:
            lo = mid
    return [lo, hi]


@lru_cache(maxsize=256)
def _prefix_scores(base_k, base_u, positive, negative, model, grades):
    """Evaluate every prefix with the existing EUM constructor and DF-QuAD."""
    if len(grades) > MAX_EXACT_RESPONSES:
        raise ValueError("Exact mixed-history horizon exceeded.")
    if any(g not in ("positive", "negative", "unclassified") for g in grades):
        raise ValueError("Unknown observation grade.")
    G = full_minimal_eum(
        ("c",), range(1, max(1, len(grades))+1),
        priors={"K": base_k, "U": base_u, "N": "1/2"},
        weights={ObservationType.REQUEST: "0", ObservationType.DEMONSTRATE: "0",
                 ObservationType.POSITIVE: positive, ObservationType.NEGATIVE: negative},
        observation_model=model)
    active = set(G.know.values()) | set(G.und.values()) | set(G.need.values())
    values = [dfquad(G.q.restrict(active))[G.und["c"]]]
    for t, grade in enumerate(grades, 1):
        if grade != "unclassified":
            active.add(G.obs[Observation(ObservationType(grade), "c", t)])
        values.append(dfquad(G.q.restrict(active))[G.und["c"]])
    return tuple(values)


def prefix_scores(cfg, grades):
    return _prefix_scores(cfg.base_k, cfg.base_u, cfg.weight_positive,
                          cfg.weight_negative, cfg.observation_model, tuple(grades))


@lru_cache(maxsize=16)
def assessment_bank(scenario):
    ident, version = scenario.rsplit("@", 1)
    spec = load_scenario(ident, version=int(version), backend="exact")
    return {c: tuple(a.question for a in spec.topic(c).assessments) for c in spec.topic_ids}


def _first_reaching(values, theta):
    return next((n for n, value in enumerate(values) if value >= theta), None)


def _cost(n):
    # At least one OPEN is needed per topic receiving a check response.
    return 2*n + int(n > 0)


def analyse(cfg, banks):
    """Exact bounded relaxation and certificates, independent of strategy."""
    if not banks or any(type(n) is not int or n < 0 for n in banks.values()):
        raise ValueError("Expected assessment counts for each audit topic.")
    theta = Fraction(cfg.threshold)
    possible_positives = minimum_positives(cfg)
    # The per-topic budget bound ignores all other topics and non-check moves.
    budget_responses = (cfg.budget-1)//2
    topics = {}
    for topic, bank in banks.items():
        cap = bank * cfg.max_attempts
        horizon = min(cap, budget_responses)
        grades = tuple(response_grade(cfg.profile, i) for i in range(horizon))
        n_pos = grades.count("positive")
        cap_upper = ceiling(cfg, n_pos)
        uncapped_pos = sum(response_grade(cfg.profile, i) == "positive"
                           for i in range(budget_responses))
        exact = horizon <= MAX_EXACT_RESPONSES
        values = prefix_scores(cfg, grades[:MAX_EXACT_RESPONSES])
        max_seen = max(values)
        crossing = _first_reaching(values, theta)
        upper = max_seen if exact else cap_upper
        # Conditions in a wider, explicitly bounded, otherwise unchanged profile.
        extended = prefix_scores(cfg, tuple(response_grade(cfg.profile,i)
                                             for i in range(MAX_EXACT_RESPONSES)))
        required_response_count = _first_reaching(extended, theta)
        if upper < theta:
            status = "unattainable_in_relaxation"
        elif crossing is not None:
            status = "attainable_in_relaxation"
        else:
            status = "undetermined_exact_horizon"
        topics[topic] = {
            "assessments": bank,
            "assumed_response_cap": cap,
            "budget_response_cap": budget_responses,
            "evaluated_responses": len(values)-1,
            "exact_over_cap": exact,
            "possible_positives_under_profile": n_pos,
            "all_positive_ceiling_at_cap": ceiling(cfg, horizon),
            "profile_positive_only_upper_bound": cap_upper,
            "profile_upper_bound_without_assessment_cap": ceiling(cfg, uncapped_pos),
            "maximum_evaluated_strength": max_seen,
            "certified_upper_bound": upper,
            "threshold": theta,
            "gap_to_upper_bound": max(Fraction(0), theta-upper),
            "minimum_favourable_positives": possible_positives,
            "minimum_responses_at_current_cap": crossing,
            "minimum_profile_responses_within_8": required_response_count,
            "minimum_assessments_if_8_search_finds_crossing": (
                (required_response_count + cfg.max_attempts - 1)//cfg.max_attempts
                if required_response_count is not None else None),
            "minimum_favourable_weight_interval_at_profile_positive_count":
                favourable_weight_interval(cfg, n_pos),
            "prefix_scores": values,
            "prefix_grades": grades[:MAX_EXACT_RESPONSES],
            "status": status,
        }
    crossings = [v["minimum_responses_at_current_cap"] for v in topics.values()]
    # Known first crossings are exact even when the remaining horizon is truncated.
    lower_moves = (sum(_cost(n) for n in crossings)
                   if all(n is not None for n in crossings) else None)
    if any(v["status"] == "unattainable_in_relaxation" for v in topics.values()):
        status = "unattainable_in_relaxation"
        reason = "topic_strength_bound"
    elif lower_moves is not None and lower_moves > cfg.budget:
        status = "unattainable_in_relaxation"
        reason = "joint_move_budget_lower_bound"
    elif lower_moves is not None:
        status = "attainable_in_relaxation"
        reason = "feasible_relaxed_prefixes"
    else:
        status = "undetermined_exact_horizon"
        reason = "exact_horizon_limit"
    # Exact highest simultaneous threshold in the relaxation when all
    # per-topic prefix spaces have been evaluated.
    joint_max = None
    if all(v["exact_over_cap"] for v in topics.values()):
        candidates = sorted({x for v in topics.values() for x in v["prefix_scores"]})
        for candidate in candidates:
            first = [_first_reaching(v["prefix_scores"], candidate) for v in topics.values()]
            if all(n is not None for n in first) and sum(_cost(n) for n in first) <= cfg.budget:
                joint_max = candidate
    # All-positive necessary condition ignoring the assessment caps entirely.
    no_cap_min_moves = (len(topics)*_cost(possible_positives)
                        if possible_positives is not None else None)
    no_cap_impossible = (
        possible_positives is None or no_cap_min_moves > cfg.budget or
        any(v["profile_upper_bound_without_assessment_cap"] < theta
            for v in topics.values()))
    return {
        "status": status, "reason": reason,
        "highest_joint_threshold_in_relaxation": joint_max,
        "minimum_relaxed_moves": lower_moves,
        "minimum_favourable_moves_without_cap": no_cap_min_moves,
        "unattainable_even_without_assessment_cap": no_cap_impossible,
        "topics": topics,
    }


def _same_score(saved, expected, backend):
    saved = Fraction(saved)
    if backend == "reference":
        return saved == expected
    return abs(float(saved-expected)) <= 1e-10


def audit_record(record, trial, banks):
    """Independently check recorded observation histories against the reduction.

    This is not a runtime replay of the prediction or the dialogue engine.
    """
    cfg = trial.config
    trace, metrics = record["formal_trace"], record["metrics"]
    if (trace["dialogue_protocol"] != PROTOCOL_VERSION or
            trace["observation_model"] != cfg.observation_model or trace["budget"] != cfg.budget or
            len(trace["turns"]) > cfg.budget):
        raise ValueError("Recorded protocol, profile or budget mismatch.")
    und = trace["global"]["und"]
    if set(und) != set(banks):
        raise ValueError("Unexpected audit topics.")
    histories = {c: [] for c in banks}
    checks = Counter()
    seen_goal = None
    best_joint = Fraction(0)
    answers = []
    previous = None
    tol = Fraction(0) if cfg.qbaf_backend == "reference" else Fraction(1,10**10)
    for i, state in enumerate([trace["initial"], *trace["turns"]]):
        if i:
            if state["t"] != i:
                raise ValueError("Nonconsecutive trace times.")
            move = state["move"]
            topic = move["topic"]
            obs = state["observations"]
            classified = [o for o in obs if o["kind"] in ("positive", "negative")]
            if any(o["kind"] not in ("request", "positive", "negative") for o in obs):
                raise ValueError("Outside diagnostic scope: non-assessment evidence.")
            if move["kind"] == "check":
                if topic not in banks or move["utterance"] not in banks[topic]:
                    raise ValueError("Undeclared assessment.")
                checks[topic, move["utterance"]] += 1
            if (move["kind"] == "answer" and previous and previous["kind"] == "check"
                    and previous["topic"] == topic):
                if len(classified) > 1 or any(o["topic"] != topic or o["time"] != i for o in classified):
                    raise ValueError("Unexpected classified observation.")
                grade = classified[0]["kind"] if classified else "unclassified"
                if grade != response_grade(cfg.profile, len(histories[topic])):
                    raise ValueError("Script observation mismatch.")
                histories[topic].append(grade)
                answers.append((i, topic, previous["utterance"], grade))
            elif classified:
                raise ValueError("Unexpected evidence outside CHECK/ANSWER.")
            previous = move
        strengths = []
        for c, grades in histories.items():
            value = prefix_scores(cfg, grades)[-1]
            if not _same_score(state["strengths"][und[c]], value, cfg.qbaf_backend):
                raise ValueError("Recorded understanding disagrees with exact diagnostic.")
            strengths.append(value)
        best_joint = max(best_joint, min(strengths))
        if seen_goal is None and all(x >= Fraction(cfg.threshold) for x in strengths):
            seen_goal = i
    if answers != [(a["t"], a["topic"], a["check"], a["observation"])
                   for a in metrics["assessment_history"]]:
        raise ValueError("Assessment history mismatch.")
    last_goal = all(x >= Fraction(cfg.threshold) for x in strengths)
    if last_goal != metrics["goal_at_last_state"] and abs(min(strengths)-Fraction(cfg.threshold)) > tol:
        raise ValueError("Recorded goal mismatch.")
    cap_respected = all(n <= cfg.max_attempts for n in checks.values())
    return {
        "observed_goal_reached": seen_goal is not None,
        "first_goal_time": seen_goal,
        "observed_highest_joint_strength": best_joint,
        "recorded_outcome": metrics["status"],
        "assessment_cap_respected": cap_respected,
        "moves": len(trace["turns"]),
    }


def read_records(manifests, read):
    """Read complete source-matched experiment batches without modifying them."""
    current = provenance()
    for location in manifests:
        manifest = json.loads(read(location))
        common = manifest["provenance"]
        if (any(common[k] != current[k] for k in ("formal_source_sha256", "experiment_source_sha256"))
                and not granular_experiment_compatibility({**common,"runtime_versions":current["runtime_versions"]},current)
                and not evidence_experiment_compatibility({**common,"runtime_versions":current["runtime_versions"]},current)):
            print("Skipping different source version:", location, flush=True)
            continue
        trials = expand_plan(manifest["plan"])
        if any(not scenario_existed_at(common["formal_source_sha256"],t.config.scenario_identity) for t in trials):
            raise ValueError("The recorded source predates the scenario.")
        ids = [t.id for t in trials]
        if (manifest["schema_version"] != FORMAT_VERSION or manifest["policy"] != POLICY_VERSION
                or manifest["status"] != "complete" or manifest["trial_ids"] != ids
                or [r["trial_id"] for r in manifest["completed"]] != ids):
            raise ValueError("Invalid or incomplete manifest: "+location)
        for t, item in zip(trials, manifest["completed"]):
            filename = location.rsplit("/", 1)[0]+"/runs/"+t.id+".json"
            record = json.loads(read(filename))
            if (digest(record) != item["sha256"] or record["trial_id"] != t.id or
                    record["trial"] != t.as_dict() or record["provenance"] != common or
                    record["policy"] != POLICY_VERSION or record["experiment_schema_version"] != FORMAT_VERSION):
                raise ValueError("Run integrity mismatch: "+filename)
            yield location.rsplit("/",1)[0], t, record


def _serial(value):
    if isinstance(value, Fraction):
        return str(value)
    if isinstance(value, dict):
        return {k: _serial(v) for k,v in value.items()}
    if isinstance(value, (tuple,list)):
        return [_serial(v) for v in value]
    return value


def write_report(inputs, output):
    rows, topic_rows, details = [], [], []
    for source, trial, record in inputs:
        cfg = trial.config
        banks = assessment_bank(cfg.scenario)
        report = analyse(cfg, {c: len(b) for c,b in banks.items()})
        observed = audit_record(record, trial, banks) if record is not None else {}
        if observed.get("observed_goal_reached") and (
                report["unattainable_even_without_assessment_cap"] or
                (observed["assessment_cap_respected"] and report["status"] == "unattainable_in_relaxation")):
            raise ValueError("Trajectory contradicts an impossibility certificate.")
        identity = {"source": source, "trial_id":trial.id, "repetition":trial.repetition, **cfg.as_dict()}
        joint = {k:v for k,v in report.items() if k != "topics"}
        rows.append(_serial({**identity, **joint, **observed}))
        for c, result in report["topics"].items():
            topic_rows.append(_serial({**identity, "topic":c, **{k:v for k,v in result.items()
                               if k not in ("prefix_scores", "prefix_grades")}}))
        details.append(_serial({**identity, **report, **observed}))
    if not rows:
        raise ValueError("No compatible complete experiment records or plan trials.")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, table in (("trials.csv",rows), ("topics.csv",topic_rows)):
        with (output/name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    summary = {
        "scope": SCOPE,
        "trials": len(rows),
        "relaxed_statuses": dict(Counter(r["status"] for r in rows)),
        "unattainable_even_without_assessment_cap": sum(r["unattainable_even_without_assessment_cap"] for r in rows),
        "recorded_trajectories_checked": sum("observed_goal_reached" in r for r in rows),
        "observed_goal_reached": sum(r.get("observed_goal_reached",False) for r in rows),
        "recorded_successes": sum(r.get("recorded_outcome") == "success" for r in rows),
        "recorded_cap_violations": sum(r.get("assessment_cap_respected") is False for r in rows),
        "relaxed_feasible_but_no_observed_goal": sum(
            r["status"] == "attainable_in_relaxation" and r.get("observed_goal_reached") is False for r in rows),
    }
    for name, data in (("summary.json",summary),("details.json",details)):
        (output/name).write_text(json.dumps(data,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("Attainability:", output.resolve())
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--results", type=Path, help="Experiment parent directory or individual run directory")
    source.add_argument("--archive", type=Path, help="ZIP of saved experiment directories (read only)")
    source.add_argument("--plan", type=Path, help="Analyse a design without executing dialogue strategy")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path("results/attainability")/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    if args.plan:
        trials = expand_plan(json.loads(args.plan.read_text(encoding="utf-8")))
        write_report(((str(args.plan),t,None) for t in trials), output)
    elif args.archive:
        with zipfile.ZipFile(args.archive) as z:
            manifests = sorted(n for n in z.namelist() if n.endswith("/manifest.json")
                               and "/experiments/" in "/"+n)
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Duplicate archive members.")
            write_report(read_records(manifests,z.read),output)
    else:
        root = args.results or Path("results/experiments")
        manifests = [root/"manifest.json"] if (root/"manifest.json").is_file() else sorted(root.glob("*/manifest.json"))
        write_report(read_records([p.as_posix() for p in manifests], lambda p: Path(p).read_bytes()),output)
