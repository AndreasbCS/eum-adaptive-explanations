"""Offline controlled integration test/experiment for the registered Iris case.

Uses real session endpoints through an in-process HTTP client. There is no
listening server, OpenAI call or human participant. Answer profiles are scripted.
"""
from functools import partial
from fractions import Fraction
from pathlib import Path
import argparse
import json

from adaptive_explanations.scenarios.factory import make_scenario
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.replay.verification import verify_trace
from adaptive_explanations.web.api import create_app

SCENARIO = "iris_classification"
PROFILES = ("positive", "negative_then_positive", "persistent_negative")
# Matched ablation: same task, strategy and answer policy; only EUM dependency profile differs.
CONDITIONS = tuple((p, p, "pen_nep") for p in PROFILES) + (
    ("negative_then_positive_minimal", "negative_then_positive", "minimal"),
)


def _ok(response):
    response.raise_for_status()
    return response.json()


def run_profile(profile="positive", *, backend="exact", qbaf_backend="reference",
                observation_model="pen_nep", scenario_version=2):
    from fastapi.testclient import TestClient

    if profile not in PROFILES:
        raise ValueError(f"Unknown profile: {profile}")
    spec = load_scenario(SCENARIO, version=scenario_version, backend=backend)
    factory = partial(make_scenario, scenario_id=SCENARIO, scenario_version=scenario_version,
                      backend=backend, qbaf_backend=qbaf_backend)
    opened = set()
    answered = 0

    with TestClient(create_app(scenario_factory=factory)) as client:
        state = _ok(client.post("/sessions", json={
            "condition": "full", "observation_model": observation_model,
            "use_openai": False, "llm_observations": False,
        }))
        session = "/sessions/" + state["session_id"]
        # Select only displayed choices. The script represents a controlled
        # response profile, not an unconstrained simulated human.
        while state["status"] == "running":
            options = state["options"]
            if not options:
                raise RuntimeError("Running dialogue without a user choice.")
            first_open = [o for o in options if o["kind"] == "open" and o["topic"] not in opened]
            answers = [o for o in options if o["kind"] == "answer"]
            if answers:
                check = next((m for m in reversed(state["messages"])
                              if m["agent"] == "xa" and m["kind"] == "check"), None)
                if check is None:
                    raise RuntimeError("No reference check for displayed answers.")
                rubric = next(a for a in spec.topic(check["topic"]).assessments
                              if a.question == check["canonical"])
                is_negative = profile == "persistent_negative" or (profile == "negative_then_positive" and answered == 0)
                required = rubric.negative if is_negative else rubric.positive
                chosen = next((a for a in answers if a["label"] == required and a["topic"] == check["topic"]), None)
                if chosen is None:
                    raise RuntimeError("Scripted answer is not a displayed option.")
                answered += 1
            elif first_open:
                chosen = first_open[0]
                opened.add(chosen["topic"])
            else:
                # The policy has exhausted the finite assessment sequence or
                # no unused topic remains. An abort is not success.
                state = _ok(client.post(session + "/abort"))
                break
            state = _ok(client.post(session + "/turn", json={
                "revision": state["revision"], "index": chosen["index"]
            }))
        trace = _ok(client.get(session + "/trace"))
    report = verify_trace(trace)
    if not report["verified"]:
        raise RuntimeError(f"Independent replay failed: {report}")
    return trace, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xai-backend", choices=("exact", "shap"), default="exact")
    parser.add_argument("--qbaf-backend", choices=("reference", "qbaf-py"), default="reference")
    parser.add_argument("--scenario-version", type=int, choices=(1,2), default=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        name = "iris_confirmation_v2" if args.scenario_version == 2 else "iris_factual_v1_rerun"
        args.output = Path(__file__).resolve().parents[2] / "results" / name
    args.output.mkdir(parents=True, exist_ok=True)
    spec = load_scenario(SCENARIO, version=args.scenario_version, backend=args.xai_backend)
    print("Held-out classifier evaluation:")
    print(json.dumps(spec.metadata["held_out_metrics"], indent=2))
    print("Case:", dict(zip(spec.metadata["feature_names"], spec.metadata["instance"])))
    print("Target:", spec.metadata["target_class_name"])
    print("Class probabilities:", spec.metadata["case_class_probabilities"])
    summary = {"scenario": SCENARIO, "scenario_version": args.scenario_version,
               "model_evaluation": spec.metadata["held_out_metrics"],
               "xai_backend": args.xai_backend, "qbaf_backend": args.qbaf_backend,
               "profiles": {}, "scope_note": "Scripted answer profiles, not human comprehension outcomes."}
    for name, profile, dependency_profile in CONDITIONS:
        trace, report = run_profile(profile, backend=args.xai_backend, qbaf_backend=args.qbaf_backend,
                                    observation_model=dependency_profile, scenario_version=args.scenario_version)
        print(f"\n--- {name} ---")
        for t in trace["turns"]:
            m = t["move"]
            print(f"{t['t']:2} {m['agent']} | {m['kind']} | {m.get('utterance') or m.get('topic') or m.get('operation')}")
        print(f"Outcome: {trace['outcome']['status']}; replay: {report['status']}")
        summary["profiles"][name] = {
            "observation_model": dependency_profile,
            "estimated_understanding": {k.removeprefix("U:"): float(Fraction(v))
                                       for k, v in trace["turns"][-1]["strengths"].items() if k.startswith("U:")},
            "outcome": trace["outcome"]["status"], "moves": len(trace["turns"]),
            "verified": report["verified"], "operation_evidence": report["operation_evidence"],
        }
        for kind, data in (("trace", trace), ("replay", report)):
            (args.output / f"{name}_{kind}.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSummary:", args.output / "summary.json")


if __name__ == "__main__":
    main()
