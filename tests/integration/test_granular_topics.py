"""Granularity is a scenario instantiation, not a new formal mechanism."""
from adaptive_explanations.compatibility.sources import pinned
from copy import deepcopy
from fractions import Fraction
from importlib.util import find_spec
import unittest

from adaptive_explanations.core.engine import State
from adaptive_explanations.core.eum import Observation, ObservationType, dfquad
from experiments.common.experiment_design import Trial, TrialConfig
from experiments.common.experiment_runner import build_trial, execute, provenance, verify_record
from adaptive_explanations.replay.replay_compat import PRE_GRANULAR_SOURCES, POST_EVIDENCE_SOURCES
from adaptive_explanations.scenarios.registry import load_scenario
from experiments.attainability.attainability import analyse, audit_record, assessment_bank

COARSE = "iris_classification@2"
GRANULAR = "iris_granular@1"
TOPICS = ("attribution_reference", "attribution_contributions", "counterfactual")


class GranularTopicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coarse = load_scenario("iris_classification",version=2)
        cls.granular = load_scenario("iris_granular",version=1)
        cls.trial = Trial(TrialConfig(scenario=GRANULAR))
        cls.record = execute(cls.trial)

    def test_controlled_same_prediction_and_evidence(self):
        a,b = self.coarse,self.granular
        self.assertEqual(a.metadata,b.metadata)
        self.assertEqual(a.results,b.results)
        self.assertEqual(a.evidence_registry.manifest(),b.evidence_registry.manifest())
        self.assertEqual(a.threshold,b.threshold)
        self.assertEqual(a.max_attempts,b.max_attempts)
        self.assertEqual(a.topic("counterfactual"),b.topic("counterfactual"))
        self.assertEqual(sum(len(t.assessments) for t in a.topics),4)
        self.assertEqual(sum(len(t.assessments) for t in b.topics),4)
        self.assertEqual(b.topic_ids,TOPICS)
        self.assertEqual(len(set(b.topic_claims.values())),3)
        self.assertEqual(b.topic(TOPICS[0]).operations,b.topic(TOPICS[1]).operations)
        self.assertEqual(b.topic_claims[TOPICS[0]] < b.topic_claims[TOPICS[1]],True)

    def test_existing_goal_is_joint_and_observations_do_not_leak(self):
        engine,_ = build_trial(self.trial.config)
        G=engine.global_eum
        initial=engine.state.M
        self.assertFalse(engine.criterion.goal(engine.state))
        for c in TOPICS:
            o=Observation(ObservationType.POSITIVE,c,1)
            M = G.apply(initial,{o})
            values=dfquad(M.q)
            self.assertEqual(values[G.und[c]],Fraction("0.808"))
            self.assertTrue(all(values[G.und[d]]==Fraction("0.52") for d in TOPICS if d!=c))
            self.assertFalse(engine.criterion.goal(State((),M,frozenset())))
        M=G.apply(initial,{Observation(ObservationType.POSITIVE,c,i+1) for i,c in enumerate(TOPICS)})
        self.assertTrue(engine.criterion.goal(State((),M,frozenset())))
        # A goal-satisfying EUM is not itself a dialogue with coverage.
        self.assertFalse(dict(engine.criterion.properties)["audit_topics_presented"](engine.gamma))

    def test_positive_trace_contains_all_distinct_topics_and_reuses_compute(self):
        r=self.record
        self.assertTrue(r["metrics"]["success"])
        self.assertTrue(r["metrics"]["formal_faithfulness"])
        self.assertTrue(r["metrics"]["terminal_properties"]["audit_topics_presented"])
        self.assertEqual(r["metrics"]["compute_moves"],2)
        moves=[t["move"] for t in r["formal_trace"]["turns"]]
        for c in TOPICS:
            presenters=[m for m in moves if m["kind"]=="present" and m["topic"]==c]
            self.assertTrue(presenters)
            for m in presenters:
                self.assertEqual(self.granular.claims[m["utterance"]],self.granular.topic_claims[c])
            checks=[m for m in moves if m["kind"]=="check" and m["topic"]==c]
            self.assertEqual(len(checks),1)
            self.assertEqual(checks[0]["utterance"],self.granular.topic(c).assessments[0].question)
        self.assertTrue(verify_record(r)["verified"])

    def test_exact_recovery_constraint_not_hidden(self):
        cfg=TrialConfig(scenario=GRANULAR,profile="negative_then_positive")
        report=analyse(cfg,{c:len(b) for c,b in assessment_bank(GRANULAR).items()})
        self.assertEqual(report["status"],"unattainable_in_relaxation")
        for c in TOPICS[:2]:
            self.assertEqual(report["topics"][c]["certified_upper_bound"],Fraction("0.616"))
        self.assertTrue(audit_record(self.record,self.trial,assessment_bank(GRANULAR))["assessment_cap_respected"])

    def test_pinned_previous_experiment_still_reexecutes(self):
        r=execute(Trial(TrialConfig(scenario=COARSE,budget=2)))
        self.assertTrue(pinned("experiment", POST_EVIDENCE_SOURCES,
                               {k: v for k, v in provenance().items() if k != "runtime_versions"}))
        r["provenance"].update(deepcopy(PRE_GRANULAR_SOURCES))
        self.assertEqual(verify_record(r)["source_compatibility"],"verified_granular_scenario_registration")
        bad=deepcopy(r)
        bad["provenance"]["formal_source_sha256"]["scenario.py"]="changed"
        with self.assertRaises(ValueError):
            verify_record(bad)
        bad=deepcopy(self.record);bad["provenance"].update(deepcopy(PRE_GRANULAR_SOURCES))
        with self.assertRaises(ValueError):
            verify_record(bad)

    @unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"),"Web dependencies unavailable")
    def test_existing_web_catalog_and_actual_granular_replay(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        from adaptive_explanations.replay import verify_trace
        with TestClient(create_app()) as client:
            entries=client.get("/config").json()["scenarios"]
            self.assertIn(("iris_granular",1),[(x["id"],x["version"]) for x in entries])
            state=client.post("/sessions",json={"scenario_id":"iris_granular","scenario_version":1}).json()
            url="/sessions/"+state["session_id"]
            self.assertIn("97.4%",state["scenario_view"]["description"])
            for c in TOPICS:
                for kind in ("open","answer"):
                    option=next(o for o in state["options"] if o["kind"]==kind and o["topic"]==c)
                    response=client.post(url+"/turn",json={"revision":state["revision"],"index":option["index"]})
                    response.raise_for_status()
                    state=response.json()
            self.assertEqual(state["status"],"success")
            r=client.get(url+"/trace").json()
            self.assertTrue(verify_trace(r)["verified"])
            self.assertEqual(r["scenario_view"]["id"],"iris_granular")

