"""Conformance and reproducibility regressions for the controlled experiment layer."""
import copy
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from adaptive_explanations.core.dialogue import Kind
from adaptive_explanations.core.eum import ObservationType
from adaptive_explanations.core.engine import Status, audit_trace
from experiments.common.experiment_design import TrialConfig, Trial, expand_plan, digest
from experiments.common.experiment_runner import (
    build_trial, execute, select_user, verify_record, run_plan, verify_directory, provenance,
)
from adaptive_explanations.replay import ReplayError, canonical
from adaptive_explanations.replay.experiment_replay_compat import PREVIOUS_RUNNER, source_compatibility
from adaptive_explanations.scenarios.factory import make_scenario, configure_chat, chat_needs_user
from adaptive_explanations.replay.trace import export


def plan(**factors):
    return {"schema_version":1, "defaults":{"budget":4}, "factors":factors, "repetitions":1}


class ExperimentDesignTests(unittest.TestCase):
    def test_registered_config_and_exact_rationals(self):
        cfg = TrialConfig.from_dict({"scenario":"iris_classification@2",
                                     "threshold":0.8, "weight_positive":"0.600"})
        self.assertEqual(cfg.scenario_identity, ("iris_classification",2))
        self.assertEqual(cfg.threshold,"4/5")
        self.assertEqual(cfg.weight_positive,"3/5")
        self.assertEqual(Trial(cfg).id, Trial(TrialConfig(scenario="iris_classification@2")).id)
        self.assertEqual(Trial.from_dict(Trial(cfg).as_dict()), Trial(cfg))

    def test_invalid_settings_fail_closed(self):
        cases = [{"scenario":"iris_classification"}, {"scenario":"iris_classification@99"},
                 {"condition":"new_function"}, {"budget":True}, {"budget":0},
                 {"threshold":0}, {"threshold":"nan"}, {"weight_negative":"3/2"},
                 {"base_u":False}, {"qbaf_backend":"automatic"}, {"unknown":1}]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(ValueError):
                TrialConfig.from_dict(data)
        with self.assertRaises(ValueError):
            Trial.from_dict({"config":{}, "repetition":1})

    def test_cartesian_expansion_order_and_repetitions(self):
        p = plan(profile=["positive","negative_then_positive"],
                 observation_model=["minimal","pen_nep"])
        p["repetitions"] = 2
        a = expand_plan(p)
        p["factors"] = dict(reversed(list(p["factors"].items())))
        b = expand_plan(p)
        self.assertEqual(a,b)
        self.assertEqual(len(a),8)
        self.assertEqual(len({t.id for t in a}),8)
        self.assertEqual({t.repetition for t in a},{1,2})

    def test_duplicate_unknown_and_oversized_design_rejected(self):
        for p in (plan(threshold=[".8","4/5"]), plan(missing=[1]),
                  plan(profile=[]), plan(budget=list(range(1,258)))):
            with self.subTest(plan=p), self.assertRaises(ValueError):
                expand_plan(p)


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn not installed")
class ExperimentRunnerTests(unittest.TestCase):
    def test_default_instantiation_matches_existing_engine(self):
        cfg = TrialConfig(budget=9)
        trial = execute(Trial(cfg))
        e,data,_ = make_scenario(condition=cfg.condition,budget=cfg.budget)
        configure_chat(e,data)
        while e.outcome.status == Status.RUNNING:
            if chat_needs_user(e):
                m = select_user(e,data,cfg)
                if m is None: e.abort()
                else: e.advance_user(m)
            else: e.advance_explainer()
        self.assertTrue(audit_trace(e))
        self.assertEqual(trial["formal_trace"],canonical(export(e,data)))

    def test_custom_values_activate_without_mutation(self):
        cfg = TrialConfig(base_k="1/2",base_u="1/4",base_n="1/3",
                          weight_request="1/5",weight_positive="3/4",threshold="7/10",
                          max_attempts=3,budget=8,topic_order="reverse")
        e,spec = build_trial(cfg)
        g = e.global_eum
        self.assertEqual(str(spec.threshold),"7/10")
        self.assertEqual(spec.max_attempts,3)
        self.assertEqual(str(g.q.base[g.know["attribution"]]),"1/2")
        self.assertEqual(str(g.q.base[g.und["attribution"]]),"1/4")
        self.assertEqual(str(g.q.base[g.need["attribution"]]),"1/3")
        self.assertEqual({str(g.q.base[a]) for o,a in g.obs.items()
                          if o.kind==ObservationType.POSITIVE},{"3/4"})
        self.assertEqual(str(e.semantics(e.state.M.q)[g.und["attribution"]]),"5/8")
        self.assertEqual(select_user(e,spec,cfg).topic,"counterfactual")
        initial = e.state.M
        e.advance_user(select_user(e,spec,cfg))
        self.assertEqual(initial.q.arguments, g.initial(initial.q.arguments).q.arguments)
        self.assertEqual({str(e.state.M.q.base[a]) for o,a in g.obs.items()
                          if o.kind==ObservationType.REQUEST and a in e.state.M.q.arguments},{"1/5"})
        self.assertTrue(audit_trace(e))

    def test_pen_matched_recovery_and_non_normative_ablation(self):
        configs = [TrialConfig(profile="negative_then_positive",observation_model=p,budget=12)
                   for p in ("minimal","pen","nep","pen_nep")]
        records = {c.observation_model:execute(Trial(c)) for c in configs}
        for p,r in records.items():
            m = r["metrics"]
            self.assertTrue(m["profile_valid"] and m["formal_audit_passed"])
            self.assertEqual(m["normative_global_eum"],p=="pen_nep")
            self.assertEqual(m["active_pen_attacks"]>0,p in ("pen","pen_nep"))
            a = m["topics"][0]
            self.assertTrue(a["same_check_positive_after_negative"])
            self.assertEqual(a["first_recovery_crossing_time"] is not None,p in ("pen","pen_nep"))

    def test_nep_and_uncertain_are_distinguished(self):
        cfg = TrialConfig(threshold="19/20", profile="positive_then_negative",budget=12)
        r = execute(Trial(cfg))
        self.assertGreater(r["metrics"]["active_nep_attacks"],0)
        self.assertGreater(r["metrics"]["negative_observations"],0)
        u = execute(Trial(TrialConfig(profile="uncertain_then_positive",budget=9)))
        self.assertGreater(u["metrics"]["unclassified_answers"],0)
        self.assertEqual(u["metrics"]["negative_observations"],0)
        self.assertEqual(u["metrics"]["active_pen_attacks"],0)

    def test_registered_iris_confirmation_and_reexecution(self):
        r = execute(Trial(TrialConfig(scenario="iris_classification@2",budget=9,
                                      profile="negative_then_positive")))
        a = r["metrics"]["assessment_history"]
        self.assertEqual(a[0]["response"], "No")
        self.assertEqual(a[1]["response"], "Yes")
        self.assertEqual(a[0]["check"],a[1]["check"])
        self.assertTrue(verify_record(r)["verified"])

    def test_replay_rejects_tampered_config_strength_metric_and_source(self):
        r = execute(Trial(TrialConfig(budget=2)))
        self.assertTrue(verify_record(r)["verified"])
        for field in ("strength","metric","source","config"):
            bad = copy.deepcopy(r)
            if field == "strength": bad["formal_trace"]["turns"][0]["strengths"]["U:attribution"] = "0"
            elif field == "metric": bad["metrics"]["moves"] += 1
            elif field == "source": bad["provenance"]["formal_source_sha256"]["eum.py"] = "bad"
            else: bad["trial"]["config"]["budget"] = 3
            with self.subTest(field=field), self.assertRaises((ValueError,ReplayError)):
                verify_record(bad)

    def test_budget_not_success_and_absent_terminal_goal(self):
        r = execute(Trial(TrialConfig(budget=1)))
        m = r["metrics"]
        self.assertEqual(m["status"],"budget_exhausted")
        self.assertFalse(m["success"])
        self.assertIsNone(m["terminal_goal"])
        self.assertEqual(m["terminal_properties"],{})
        self.assertIsNone(m["topics"][0]["same_check_positive_after_negative"])

    def test_result_directory_verified_and_not_overwritten(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            result = run_plan(plan(observation_model=["minimal","pen_nep"]),out)
            self.assertEqual(result["trials"],2)
            self.assertEqual(verify_directory(out)["trials"],2)
            with self.assertRaises(FileExistsError): run_plan(plan(),out)
            # Deterministic derived fields are independently verified.
            path = out/"trials.csv"
            saved = path.read_text(encoding="utf-8")
            path.write_text(saved.replace("budget_exhausted","success",1),encoding="utf-8")
            with self.assertRaises(ValueError): verify_directory(out)
            path.write_text(saved,encoding="utf-8")
            # Update digest to model intentional record tampering, not only file corruption.
            manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
            item = manifest["completed"][0]
            rec = out/"runs"/(item["trial_id"]+".json")
            record = json.loads(rec.read_text(encoding="utf-8"))
            record["metrics"]["moves"] += 1
            item["sha256"] = digest(record)
            rec.write_text(json.dumps(record),encoding="utf-8")
            (out/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            with self.assertRaises(ValueError): verify_directory(out)

    def test_validation_precedes_output_creation(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"invalid"
            with self.assertRaises(ValueError):run_plan(plan(threshold=[0]),path)
            self.assertFalse(path.exists())


    def test_pinned_launcher_compatibility_and_tamper(self):
        r = execute(Trial(TrialConfig(budget=2)))
        prior = copy.deepcopy(r)
        from adaptive_explanations.replay.replay_compat import PRE_GRANULAR_SOURCES
        prior["provenance"].update(copy.deepcopy(PRE_GRANULAR_SOURCES))
        old_sources = prior["provenance"]["experiment_source_sha256"]
        old_sources["experiment_runner.py"] = PREVIOUS_RUNNER
        del old_sources["experiment_replay_compat.py"]
        self.assertEqual(verify_record(prior)["source_compatibility"],
                         "verified_granular_scenario_registration")
        self.assertEqual(verify_record(r)["source_compatibility"], "exact")
        self.assertNotEqual(prior["provenance"], r["provenance"])
        tampered = copy.deepcopy(prior)
        tampered["metrics"]["moves"] += 1
        with self.assertRaises(ValueError):
            verify_record(tampered)
        incompatible = copy.deepcopy(prior["provenance"])
        incompatible["runtime_versions"]["python"] = "0.0.0"
        with self.assertRaises(ValueError):
            source_compatibility(incompatible, provenance())
        unpinned = copy.deepcopy(provenance())
        unpinned["experiment_source_sha256"]["experiment_runner.py"] = "arbitrary"
        with self.assertRaises(ValueError):
            source_compatibility(prior["provenance"], unpinned)



if __name__ == "__main__":
    unittest.main()
