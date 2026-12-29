"""Step 2C real-data validation; no network or human-subject claims."""
from copy import deepcopy
from fractions import Fraction
from functools import partial
from importlib.util import find_spec
from itertools import permutations
import json
from types import SimpleNamespace
import unittest

from adaptive_explanations.xai.evidence import digest
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.scenarios.iris_classification import fit_task, SCENARIO_ID
from adaptive_explanations.replay import verify_trace, formal_source_sha256
from adaptive_explanations.replay.replay_compat import STEP2B_SOURCE_SHA256, STEP2C_SOURCE_SHA256, POS_NEG_SOURCE_SHA256, IRIS_CONFIRMATION_SOURCE_SHA256
from adaptive_explanations.replay.terminology import migrate_trace

HAS_SKLEARN = find_spec("sklearn") is not None
HAS_WEB = all(find_spec(x) for x in ("fastapi", "httpx", "pydantic"))


@unittest.skipUnless(HAS_SKLEARN, "scikit-learn not installed")
class IrisDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = load_scenario(SCENARIO_ID, version=1)
        cls.task, cls.info = fit_task()

    def test_partition_and_reference_no_leakage(self):
        from sklearn.datasets import load_iris
        ds = load_iris()
        p = self.info["provenance"]
        train, test = p["split"]["train_indices"], p["split"]["test_indices"]
        bg = p["background_indices"]
        self.assertEqual((len(train), len(test), len(bg)), (120, 30, 30))
        self.assertEqual(set(train) | set(test), set(range(150)))
        self.assertFalse(set(train) & set(test))
        self.assertTrue(set(bg) <= set(train))
        self.assertEqual(p["case_index"], test[len(test) // 2])
        self.assertIn(p["case_index"], test)
        self.assertEqual([sum(int(ds.target[i]) == c for i in bg) for c in range(3)], [10, 10, 10])
        self.assertEqual(self.task.background, tuple(tuple(map(float, ds.data[i])) for i in bg))
        self.assertEqual(self.task.instance, tuple(map(float, ds.data[p["case_index"]])))

    def test_holdout_metrics_and_case_prediction_independent(self):
        from sklearn.datasets import load_iris
        from sklearn.metrics import confusion_matrix, accuracy_score
        ds = load_iris()
        idx = self.info["provenance"]["split"]["test_indices"]
        y = self.task.model.predict(ds.data[idx])
        m = self.spec.metadata["held_out_metrics"]
        self.assertEqual(m["confusion_matrix"], confusion_matrix(ds.target[idx], y, labels=[0, 1, 2]).tolist())
        self.assertEqual(m["accuracy"], float(accuracy_score(ds.target[idx], y)))
        self.assertEqual(m["correct_predictions"], int(sum(y == ds.target[idx])))
        self.assertEqual(m["sample_count"], 30)
        self.assertEqual(Fraction(self.spec.metadata["prediction"]), Fraction(str(self.task.predict(self.task.instance))))

    def test_provenance_matches_dataset_and_tree(self):
        from sklearn.datasets import load_iris
        ds = load_iris()
        p = self.info["provenance"]
        self.assertEqual(p["dataset_sha256"], digest({
            "features": list(ds.feature_names), "class_names": list(ds.target_names),
            "data": ds.data.tolist(), "labels": ds.target.tolist()}))
        self.assertEqual(p["fitted_tree_sha256"], digest({
            n: getattr(self.task.model.tree_, n).tolist()
            for n in ("children_left", "children_right", "feature", "threshold", "value")}))
        self.assertEqual(self.spec.evidence_registry.manifest()["context"]["model_provenance"], p)

    def test_independent_permutation_shapley_for_real_dataset(self):
        # Independent algorithm: average each feature marginal over all 4! orderings.
        x, bg, model = self.task.instance, self.task.background, self.task.model
        n = len(x)
        idx = list(model.classes_).index(self.task.target_class)
        cache = {}
        def v(coalition):
            key = frozenset(coalition)
            if key not in cache:
                rows = [[x[j] if j in key else row[j] for j in range(n)] for row in bg]
                cache[key] = sum((Fraction(str(float(p[idx]))) for p in model.predict_proba(rows)), Fraction()) / len(bg)
            return cache[key]
        sums = [Fraction()] * n
        for perm in permutations(range(n)):
            S = set()
            for j in perm:
                prev = v(S)
                S.add(j)
                sums[j] += v(S) - prev
        md = self.spec.metadata
        self.assertEqual([s / 24 for s in sums], list(map(Fraction, md["contributions"])))
        self.assertEqual(v(set()), Fraction(md["baseline"]))
        self.assertEqual(v(set(range(n))), Fraction(md["prediction"]))
        self.assertEqual(Fraction(md["baseline"]) + sum(map(Fraction, md["contributions"])), Fraction(md["prediction"]))

    def test_counterfactual_fixed_other_inputs(self):
        reg = self.spec.evidence_registry
        cf = reg.execution("counterfactual")
        data = cf.output.result_data
        edited = tuple(float(Fraction(r["after"])) for r in data["features"])
        changed = [name for name, old, new in zip(self.task.feature_names, self.task.instance, edited) if old != new]
        self.assertEqual(changed, ["petal length (cm)"])
        self.assertEqual(edited[2], 2.0)
        self.assertEqual(Fraction(data["modified_probability"]), Fraction(str(self.task.predict(edited))))
        self.assertEqual(Fraction(data["difference"]), Fraction(data["modified_probability"]) - Fraction(data["original_probability"]))

    def test_claim_annotations_and_rubrics_grounded_in_computed_data(self):
        spec = self.spec
        values = dict(zip(spec.metadata["feature_names"], map(Fraction, spec.metadata["contributions"])))
        largest = max(values, key=values.get)
        a1, a2 = spec.topic("attribution").assessments
        self.assertEqual(a1.positive, largest.removesuffix(" (cm)").capitalize() + ".")
        self.assertEqual(a2.positive, f"{float(values[largest] * 100):+.1f} percentage points.")
        before, after = map(Fraction, (spec.metadata["prediction"], spec.metadata["counterfactual_probability"]))
        c1, c2 = spec.topic("counterfactual").assessments
        direction = "decreases" if after < before else "increases"
        self.assertEqual(c1.positive, f"It {direction} to {float(after * 100):.1f}%.")
        self.assertEqual(c2.positive, "Petal length only.")
        self.assertEqual(set(spec.results), {"local_attribution", "counterfactual"})
        self.assertEqual([len(spec.results[k]) for k in ("local_attribution", "counterfactual")], [4, 1])
        for topic in spec.topics:
            self.assertEqual(topic.target_claims, spec.results[topic.operations[0]])
        self.assertTrue(all(a.atom.startswith("xai:") for a in spec.evidence_registry.evidence))
        self.assertIn("not causal effects", spec.texts["attr_long"])

    def test_repeatable_fresh_tasks(self):
        other = load_scenario(SCENARIO_ID, version=1)
        self.assertEqual(self.spec.metadata, other.metadata)
        self.assertEqual(self.spec.evidence_registry.manifest(), other.evidence_registry.manifest())
        self.assertEqual(self.spec.texts, other.texts)

    @unittest.skipUnless(find_spec("shap"), "SHAP not installed")
    def test_real_tree_shap_verified_against_reference(self):
        other = load_scenario(SCENARIO_ID, version=1, backend="shap")
        self.assertEqual(self.spec.metadata["contributions"], other.metadata["contributions"])
        self.assertEqual(self.spec.metadata["prediction"], other.metadata["prediction"])
        self.assertEqual(other.evidence_registry.execution("local_attribution").output.result_data["verification"],
                         "tree_shap_vs_exact")


@unittest.skipUnless(HAS_SKLEARN and HAS_WEB, "Demo/web dependencies not installed")
class IrisDialogueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from experiments.legacy.iris_experiment import run_profile
        cls.traces = {p: run_profile(p, scenario_version=1) for p in ("positive", "negative_then_positive", "persistent_negative")}
        cls.minimal = run_profile("negative_then_positive", observation_model="minimal", scenario_version=1)

    def test_success_and_recovery_profiles(self):
        positive, recovered = (self.traces[k][0] for k in ("positive", "negative_then_positive"))
        for trace in (positive, recovered):
            self.assertEqual(trace["outcome"]["status"], "success")
            self.assertTrue(trace["outcome"]["verification"]["faithfulness"])
            self.assertTrue(trace["dependency_validation"]["all_induced_states_conform"])
            self.assertEqual({m["move"]["topic"] for m in trace["turns"] if m["move"]["kind"] == "present"},
                             {"attribution", "counterfactual"})
        earlier = next(t for t in recovered["turns"] if any(o["kind"] == "negative" for o in t["observations"]))
        later = next(t for t in recovered["turns"] if t["t"] > earlier["t"] and any(o["kind"] == "positive" for o in t["observations"]))
        self.assertIn([f"obs:positive:attribution:{later['t']}", f"obs:negative:attribution:{earlier['t']}"], later["attacks"])
        check1 = recovered["turns"][earlier["t"]-2]["move"]["utterance"]
        check2 = recovered["turns"][later["t"]-2]["move"]["utterance"]
        self.assertEqual(check1, check2)

    def test_negative_control_and_replay_all_profiles(self):
        self.assertNotEqual(self.traces["persistent_negative"][0]["outcome"]["status"], "success")
        for trace, report in self.traces.values():
            self.assertTrue(report["verified"], report)
            self.assertEqual(report["operation_evidence"], "recomputed_and_matched")
            self.assertEqual(report["states_checked"], len(trace["turns"])+1)
            self.assertEqual(report["scenario_id"], SCENARIO_ID)
            self.assertEqual(report["api_calls_made"], 0)

    def test_matched_recovery_ablation(self):
        normal = self.traces["negative_then_positive"][0]
        minimal, report = self.minimal
        self.assertTrue(report["verified"], report)
        self.assertEqual(normal["model_metadata"], minimal["model_metadata"])
        self.assertEqual(normal["result_function"], minimal["result_function"])
        self.assertEqual(normal["outcome"]["status"], "success")
        self.assertNotEqual(minimal["outcome"]["status"], "success")
        self.assertLess(Fraction(minimal["turns"][-1]["strengths"]["U:attribution"]), Fraction(".8"))
        self.assertGreaterEqual(Fraction(normal["turns"][-1]["strengths"]["U:attribution"]), Fraction(".8"))
        self.assertFalse(any(a.startswith("obs:positive:") and b.startswith("obs:negative:") for a,b in minimal["turns"][-1]["attacks"]))

    def test_formal_evidence_acquired_only_by_compute(self):
        tr = self.traces["positive"][0]
        self.assertEqual(tr["initial"]["evidence"], [])
        prior = set()
        for turn in tr["turns"]:
            move = turn["move"]
            expected = prior | set(tr["result_function"][move["operation"]]) if move["kind"] == "compute" else prior
            self.assertEqual(set(turn["evidence"]), expected)
            if move["kind"] == "present":
                self.assertTrue(set(turn["claims"]) <= set(move["evidence"]) <= prior)
                self.assertTrue(turn["strategy_decision"]["selected_maximal"])
            prior = expected

    def test_tampered_model_case_or_operation_provenance_rejected(self):
        original = self.traces["positive"][0]
        for field in ("case_index", "fitted_tree_sha256"):
            trace = deepcopy(original)
            trace["replay_manifest"]["operation_evidence"]["context"]["model_provenance"][field] = "negative"
            report = verify_trace(trace)
            self.assertFalse(report["verified"], report)
            self.assertIn("operation_evidence", report["mismatch_path"])
        trace = deepcopy(original)
        trace["replay_manifest"]["scenario"] = "synthetic_machine"
        self.assertFalse(verify_trace(trace)["verified"])
        trace = deepcopy(original)
        trace["replay_manifest"]["formal_source_sha256"] = dict(STEP2B_SOURCE_SHA256)
        self.assertEqual(verify_trace(trace)["status"], "unsupported")

    def test_pre_responsiveness_source_rejected(self):
        from adaptive_explanations.web import create_app
        from fastapi.testclient import TestClient
        with TestClient(create_app()) as client:
            start = client.post("/sessions", json={}).json()
            path = "/sessions/" + start["session_id"]
            client.post(path+"/turn", json={"revision": 0, "index": 0}).raise_for_status()
            record = client.get(path+"/trace").json()
        self.assertNotEqual(formal_source_sha256(), IRIS_CONFIRMATION_SOURCE_SHA256)
        record=migrate_trace(record,reverse=True)
        record["replay_manifest"]["version"]=3
        record["replay_manifest"]["formal_source_sha256"] = dict(STEP2B_SOURCE_SHA256)
        report = verify_trace(record)
        self.assertFalse(report["verified"], report)
        self.assertEqual(report["status"], "unsupported")

    def test_mock_natural_language_grounding_uses_new_rubric(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.scenarios.factory import make_scenario
        from adaptive_explanations.web import create_app
        def parse(**kw):
            payload = json.loads(kw["input"][-1]["content"])
            if "options" in payload:
                raw = payload["user_text"]
                options = payload["options"]
                if raw == "What influenced the species probability?":
                    index = next(i for i, o in enumerate(options) if o["kind"] == "open" and o["topic"] == "attribution")
                else:
                    index = next(i for i, o in enumerate(options) if o["kind"] == "answer" and o["utterance"] == self.traces["positive"][0]["turns"][4]["move"]["utterance"])
                out = {"index": index, "reason": "Scripted mock, not real NLP."}
            else:
                out = {"observations": payload["rubric_allowed_observations"]}
            return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out), id="mock-iris", model="mock-iris")
        mock = SimpleNamespace(responses=SimpleNamespace(parse=parse))
        with TestClient(create_app(model="mock-iris", client=mock, scenario_factory=partial(make_scenario, scenario_id=SCENARIO_ID, scenario_version=1))) as client:
            s = client.post("/sessions", json={"use_openai":True, "llm_observations":True}).json()
            path = "/sessions/" + s["session_id"]
            r = client.post(path+"/message", json={"revision":0, "text":"What influenced the species probability?"})
            r.raise_for_status()
            s = r.json()["state"]
            r = client.post(path+"/message", json={"revision":s["revision"], "text":"The length of the petal."})
            r.raise_for_status()
            self.assertTrue(r.json()["accepted"])
            record = client.get(path+"/trace").json()
        report = verify_trace(record)
        self.assertTrue(report["verified"], report)
        self.assertEqual(report["observation_extraction"], "recorded_llm")
        self.assertTrue(any(o["kind"] == "positive" for t in record["turns"] for o in t["observations"]))

    @unittest.skipUnless(find_spec("qbaf"), "QBAF-Py not installed")
    def test_qbaf_backend_replay_of_real_data(self):
        trace = self.traces["negative_then_positive"][0]
        report = verify_trace(trace, qbaf_backend="qbaf-py")
        self.assertTrue(report["verified"], report)


if __name__ == "__main__":
    unittest.main()
