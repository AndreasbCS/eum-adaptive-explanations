"""Existing DK and PU pathways, bounded assessment capacity and replay."""
from copy import deepcopy
from fractions import Fraction as F
from importlib.util import find_spec
import unittest

from adaptive_explanations.core.dialogue import Agent, Kind, Move
from adaptive_explanations.core.eum import ObservationType
from experiments.common.experiment_design import Trial, TrialConfig
from experiments.common.experiment_runner import build_trial, execute as baseline_execute, verify_record as baseline_verify
from experiments.attainability.evidence_acquisition import execute, exact_strength, verify_record
from adaptive_explanations.replay.replay_compat import POST_GRANULAR_SOURCES
from adaptive_explanations.scenarios.factory import advance_chat_until_user, chat_user_options
from adaptive_explanations.scenarios.registry import load_scenario

OLD = "iris_granular@1"
NEW = "iris_granular_enriched@1"
C = "attribution_reference"


class EvidenceAcquisitionTests(unittest.TestCase):
    def test_expanded_assessment_bank_preserves_task_and_parameters(self):
        old=load_scenario("iris_granular")
        new=load_scenario("iris_granular_enriched")
        self.assertEqual(old.topic_ids,new.topic_ids)
        self.assertEqual(old.metadata,new.metadata)
        self.assertEqual(old.evidence_registry.manifest(),new.evidence_registry.manifest())
        self.assertEqual(old.topic_claims,new.topic_claims)
        self.assertEqual(old.threshold,new.threshold)
        self.assertEqual(old.max_attempts,new.max_attempts)
        self.assertFalse(old.unique_demonstrations)
        self.assertTrue(new.unique_demonstrations)
        self.assertEqual([len(t.assessments) for t in old.topics],[1,1,2])
        self.assertEqual([len(t.assessments) for t in new.topics],[2,2,2])
        self.assertEqual(old.topic("counterfactual"),new.topic("counterfactual"))
        for c in new.topic_ids[:2]:
            self.assertEqual(old.topic(c).assessments,new.topic(c).assessments[:1])

    def test_launcher_budget_is_explicit_and_validated(self):
        import os
        from unittest.mock import patch
        from run_app import dialogue_budget
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(dialogue_budget(),24)
        with patch.dict(os.environ,{"ADAPTIVE_EXPLANATIONS_BUDGET":"36"}):
            self.assertEqual(dialogue_budget(),36)
        for value in ("0","129","invalid"):
            with patch.dict(os.environ,{"ADAPTIVE_EXPLANATIONS_BUDGET":value}):
                with self.assertRaises(RuntimeError):
                    dialogue_budget()

    def test_exact_direct_and_indirect_evidence(self):
        cfg=TrialConfig(scenario=NEW)
        self.assertEqual(exact_strength(cfg,("negative","positive")), (F(".4"),F(".616")))
        self.assertEqual(exact_strength(cfg,("negative","positive"),1), (F(".76"),F(".7312")))
        self.assertEqual(exact_strength(cfg,("negative","positive","positive")), (F(".4"),F(".8464")))
        self.assertEqual(exact_strength(cfg,(),1), (F(".76"),F(".808")))
        with self.assertRaises(ValueError):
            exact_strength(cfg,(),2)

    def test_repeated_assertion_does_not_activate_new_evidence_in_enriched_scenario(self):
        e,spec=build_trial(TrialConfig(scenario=NEW))
        e.advance_user(Move(Agent.UA,Kind.OPEN,C))
        advance_chat_until_user(e)
        assertion=next(m for m in chat_user_options(e,spec) if m.kind==Kind.ASSERT and m.topic==C)
        e.advance_user(assertion)
        actual=e.gamma.observations[-1]
        self.assertEqual({o.kind for o in actual},{ObservationType.DEMONSTRATE})
        first=e.semantics(e.state.M.q)[e.state.M.und[C]]
        self.assertEqual(first,F(".808"))
        # Optional UA turn is legal in the existing protocol; the scheduler
        # does not need to be changed for the extraction test.
        e.advance_user(assertion)
        self.assertFalse(e.gamma.observations[-1])
        self.assertEqual(e.semantics(e.state.M.q)[e.state.M.und[C]],first)
        # Another topic remains untouched.
        self.assertEqual(e.semantics(e.state.M.q)[e.state.M.und["counterfactual"]],F(".52"))

    def test_distinct_assessments_restore_goal_with_sufficient_budget(self):
        r=baseline_execute(Trial(TrialConfig(scenario=NEW,profile="negative_then_positive",budget=36)))
        self.assertTrue(r["metrics"]["success"])
        self.assertEqual(r["metrics"]["moves"],34)
        for t in r["metrics"]["topics"]:
            self.assertEqual(F(t["final_understanding"]),F(".8464"))
        capped=baseline_execute(Trial(TrialConfig(scenario=NEW,profile="negative_then_positive",budget=24)))
        self.assertFalse(capped["metrics"]["success"])
        self.assertEqual(capped["metrics"]["status"],"budget_exhausted")

    def test_old_bank_one_demonstration_not_sufficient(self):
        t=Trial(TrialConfig(scenario=OLD,profile="negative_then_positive",budget=36))
        r=execute(t,"offer_one_demonstration")
        self.assertFalse(r["metrics"]["success"])
        self.assertTrue(r["conditional_unattainability"])
        self.assertEqual(len(r["demonstrations"]),2)
        self.assertEqual({d["topic"] for d in r["demonstrations"]},{"attribution_reference","attribution_contributions"})
        for d in r["demonstrations"]:
            self.assertEqual(F(d["knowledge_after"]),F(".76"))
            self.assertEqual(F(d["understanding_before"]),F(".616"))
            self.assertEqual(F(d["understanding_after"]),F(".7312"))
        self.assertTrue(verify_record(r))
        bad=deepcopy(r);bad["provenance"]["evidence_acquisition_sha256"]="other"
        with self.assertRaises(ValueError):
            verify_record(bad)

    def test_previous_granular_snapshot_replay_and_new_identity_rejection(self):
        old=baseline_execute(Trial(TrialConfig(scenario=OLD,budget=2)))
        old["provenance"].update(deepcopy(POST_GRANULAR_SOURCES))
        self.assertEqual(baseline_verify(old)["source_compatibility"],"verified_evidence_acquisition_registration")
        bad=baseline_execute(Trial(TrialConfig(scenario=NEW,budget=2)))
        bad["provenance"].update(deepcopy(POST_GRANULAR_SOURCES))
        with self.assertRaises(ValueError):
            baseline_verify(bad)

    @unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"),"Web dependencies unavailable")
    def test_web_demonstration_feedback_and_replay(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        from adaptive_explanations.replay import verify_trace
        with TestClient(create_app()) as client:
            start=client.post("/sessions",json={"scenario_id":"iris_granular_enriched","scenario_version":1})
            start.raise_for_status()
            state=start.json();url="/sessions/"+state["session_id"]
            for kind in ("open","assert"):
                option=next(o for o in state["options"] if o["kind"]==kind and o["topic"]==C)
                resp=client.post(url+"/turn",json={"revision":state["revision"],"index":option["index"]})
                resp.raise_for_status();state=resp.json()
            feedback=[m for m in state["messages"] if m.get("source")=="knowledge_demonstration"]
            self.assertTrue(feedback)
            self.assertIn("0.400",feedback[-1]["text"])
            self.assertIn("0.760",feedback[-1]["text"])
            self.assertIn("0.808",feedback[-1]["text"])
            r=client.get(url+"/trace").json()
            self.assertTrue(verify_trace(r)["verified"])
            demo=[o for t in r["turns"] for o in t["observations"] if o["kind"]=="demonstrate"]
            self.assertEqual(len(demo),1)
