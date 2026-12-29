"""Regression for routing-only natural conversation on the original catalogue."""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.language.scoped import POLICY, make_natural_conversation_v4
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V2_VERIFIER_SHA256
from adaptive_explanations.language.evidence import make_lazy_scenario
from adaptive_explanations.language.evidence_review import make_natural_conversation_v2
from adaptive_explanations.language import OpenAIGrounding

AMBIGUOUS = "What is the relation between length and width?"
CLARIFY = "Do you mean petal or sepal measurements, and their association in the data or their contributions to the prediction?"
CONTRIB = "Petal length and width, their contributions to the prediction."
DATA = "Petal length and width, their correlation in the training data."
REMOVED = {"model_overview", "dataset_overview", "feature_relationships"}


class ScopedMock:
    def __init__(self):
        self.responses = self
        self.calls = []

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"]); self.calls.append(p)
        purpose = p["purpose"]
        if purpose == "natural_move":
            raw = p["user_text"]
            assert not ({t["id"] for t in p["topics"]} & REMOVED)
            assert not ({o["topic"] for o in p["options"]} & REMOVED)
            disposition, clarification, previous = "move", "", False
            topic = None
            if raw == AMBIGUOUS:
                disposition, clarification = "ambiguous", CLARIFY
            elif raw == DATA or "dataset" in raw or "model about" in raw:
                disposition = "unavailable"
            elif "football" in raw:
                disposition = "unrelated"
            elif raw == CONTRIB and p["clarifications"]:
                topic, previous = "attribution_contributions", True
            elif "reference" in raw:
                topic = "attribution_reference"
            elif "contribution" in raw:
                topic = "attribution_contributions"
            else:
                disposition = "unavailable"
            idx = -1 if disposition != "move" else next(
                i for k in ("ask","open") for i,o in enumerate(p["options"])
                if o["topic"] == topic and o["kind"] == k)
            out = {"index":idx,"reason":"scripted mapping","disposition":disposition,
                   "clarification":clarification,"uses_previous":previous}
        elif purpose == "natural_present":
            cards=p["facts"]
            petals=[(k,c) for k,c in cards.items() if c["key"].startswith("petal")]
            if len(petals)==2:
                text="; ".join(f"{c['key']}: {c['readable_values']['contribution_percentage_points']:+.1f} percentage points" for k,c in petals)
                ids=[k for k,c in petals]
            else:
                text="The reference probability is the average predicted probability on the reference inputs."
                ids=list(cards)[:1]
            out={"candidates":[{"text":text,"evidence_ids":ids}]}
        elif purpose == "natural_review":
            out={"supported":True,"relevant":True,"required_evidence_ids":p["proposed_evidence_ids"],"reason":"scripted review"}
        elif purpose == "natural_observation":
            out={"observation":"none"}
        else:
            raise AssertionError(purpose)
        return SimpleNamespace(status="completed",output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned",id=f"mock-{len(self.calls)}")


class ScopedTests(unittest.TestCase):
    def begin(self,client):
        r=client.post("/sessions",json={"use_openai":True,"natural_conversation":True,"natural_policy_version":4,
                                       "scenario_id":"iris_granular","scenario_version":1})
        self.assertEqual(r.status_code,200,r.text)
        s=r.json(); self.assertEqual(s["interface_policy"],POLICY)
        return "/sessions/"+s["session_id"],s

    def app(self,mock):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        return TestClient(create_app(model="mock-pinned",client=mock))

    def message(self,client,url,state,raw,endpoint="message"):
        r=client.post(url+"/"+endpoint,json={"revision":state["revision"],"text":raw})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def trace(self,client,url):
        tr=client.get(url+"/trace").json()
        report=verify_natural(tr)
        self.assertTrue(report["verified"],report)
        return tr

    def test_exact_original_catalogue_goal_and_operation_set(self):
        for scenario in ("iris_granular","synthetic_machine","iris_granular_enriched"):
            with self.subTest(scenario=scenario):
                old=make_natural_conversation_v2(scenario,1,OpenAIGrounding("mock-pinned",ScopedMock()))
                new=make_natural_conversation_v4(scenario,1,OpenAIGrounding("mock-pinned",ScopedMock()))
                self.assertEqual(old.data.topic_ids,new.data.topic_ids)
                self.assertEqual(old.data.topic_catalog(),new.data.topic_catalog())
                self.assertEqual(old.data.results,new.data.results)
                self.assertEqual(old.data.metadata,new.data.metadata)
                self.assertEqual(old.engine.global_eum,new.engine.global_eum)
                self.assertEqual(old.engine.state.M,new.engine.state.M)
                self.assertEqual(old.engine.state.K,new.engine.state.K)
                self.assertEqual(new.engine.criterion.goal(new.engine.state),old.engine.criterion.goal(old.engine.state))
                self.assertFalse(REMOVED & set(new.data.topic_ids))
                self.assertFalse(new.data.evidence.manifest()["executions"])
                self.assertNotIn("audit_topics",new.data.metadata)
        self.assertEqual(source_fingerprint("natural_conversation_v2")["conversational_replay.py"],V2_VERIFIER_SHA256)
        self.assertNotIn("conversational_domains.py",source_fingerprint())
        self.assertNotIn("conversational_routing.py",source_fingerprint())

    def test_clarify_resolve_existing_topic_and_reuse_evidence(self):
        mock=ScopedMock()
        with self.app(mock) as client:
            url,s=self.begin(client); initial=self.trace(client,url)
            first=self.message(client,url,s,AMBIGUOUS)
            self.assertFalse(first["accepted"]); self.assertEqual(first["reply"],CLARIFY)
            s=first["state"]; self.assertEqual(s["revision"],0)
            self.assertEqual(len(s["messages"]),2)
            tr=self.trace(client,url)
            self.assertEqual(tr["initial"],initial["initial"]); self.assertEqual(tr["turns"],[])
            result=self.message(client,url,s,CONTRIB)
            self.assertTrue(result["accepted"],result); s=result["state"]
            tr=self.trace(client,url)
            self.assertEqual(tr["replay_manifest"]["version"],8)
            self.assertEqual([x["move"]["kind"] for x in tr["turns"]],["open","compute","present","check"])
            self.assertEqual(tr["turns"][0]["move"]["topic"],"attribution_contributions")
            self.assertEqual(tr["turns"][1]["move"]["operation"],"local_attribution")
            self.assertIn("petal length",tr["turns"][2]["move"]["utterance"])
            self.assertIn(AMBIGUOUS,tr["replay_manifest"]["resolved_requests"]["1"])
            self.assertIn(CONTRIB,tr["replay_manifest"]["resolved_requests"]["1"])
            with patch("adaptive_explanations.language.evidence.compute_operations",side_effect=AssertionError("unexpected recomputation")):
                r=self.message(client,url,s,"Explain the petal contributions again.")
                self.assertTrue(r["accepted"],r)
            tr=self.trace(client,url)
            self.assertEqual(sum(x["move"]["kind"]=="compute" for x in tr["turns"]),1)
            bad=copy.deepcopy(tr)
            bad["replay_manifest"]["routing_exchanges"][0]["reply"]="Changed"
            self.assertFalse(verify_natural(bad)["verified"])

    def test_unavailable_never_adds_topic_or_move(self):
        with self.app(ScopedMock()) as client:
            url,s=self.begin(client); initial=self.trace(client,url)
            with patch("adaptive_explanations.language.evidence.compute_operations",side_effect=AssertionError("unexpected computation")):
                r=self.message(client,url,s,AMBIGUOUS); s=r["state"]
                for question in (DATA,"Tell me about the dataset.","What is this model about?","Let's discuss football"):
                    r=self.message(client,url,s,question)
                    self.assertFalse(r["accepted"],r)
                    s=r["state"]; self.assertEqual(s["revision"],0)
                    if "football" not in question:
                        self.assertIn("do not cover",r["reply"])
                        self.assertNotIn("Dataset overview",r["reply"])
            tr=self.trace(client,url)
            self.assertEqual(tr["initial"],initial["initial"])
            self.assertEqual(tr["turns"],[])
            self.assertEqual(tr["result_function"],initial["result_function"])
            self.assertEqual(tr["replay_manifest"]["resolved_requests"],{})
            self.assertEqual(tr["replay_manifest"]["operation_evidence"]["executions"],[])
            self.assertEqual(len(tr["replay_manifest"]["routing_exchanges"]),5)

    def test_review_first_keeps_formal_state_until_confirmation(self):
        with self.app(ScopedMock()) as client:
            url,s=self.begin(client)
            r=self.message(client,url,s,AMBIGUOUS,"interpret")
            self.assertEqual(r["index"],-1); self.assertTrue(r["routing_exchange"])
            s=r["state"]
            p=self.message(client,url,s,CONTRIB,"interpret")
            self.assertGreaterEqual(p["index"],0)
            self.assertEqual(client.get(url).json()["revision"],0)
            result=client.post(url+"/turn",json={"revision":0,"index":p["index"],"confirm":True})
            self.assertEqual(result.status_code,200,result.text)
            tr=self.trace(client,url)
            self.assertEqual(tr["turns"][0]["move"]["topic"],"attribution_contributions")
            self.assertIn(AMBIGUOUS,tr["replay_manifest"]["resolved_requests"]["1"])


if __name__=="__main__":
    unittest.main()
