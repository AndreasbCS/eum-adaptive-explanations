"""Offline regression and conformance tests for the opt-in natural mode."""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.language.conversation import NaturalConversation, POLICY, CHECK
from adaptive_explanations.language.evidence import make_lazy_scenario
from adaptive_explanations.core.dialogue import Kind, Agent, Move
from adaptive_explanations.core.engine import audit_trace
from adaptive_explanations.language import OpenAIGrounding
from adaptive_explanations.replay.natural import verify_natural as verify_trace


class MockLLM:
    """Schema-valid scripted outputs; exercises control flow, not linguistic quality."""
    def __init__(self):
        self.responses = self
        self.calls = []
        self.reject = False
        self.bad_ids = False
        self.review_wrong = False
        self.empty = False

    def parse(self, **kw):
        assert kw["store"] is False
        payload = json.loads(kw["input"][1]["content"])
        self.calls.append(payload)
        purpose = payload["purpose"]
        if purpose == "natural_move":
            raw = payload["user_text"].lower()
            opts = payload["options"]
            if "unrelated" in raw:
                idx = -1
            elif raw.startswith("no") or raw.startswith("yes"):
                idx = next(i for i,o in enumerate(opts) if o["kind"] == "answer"
                           and o["utterance"] == ("No" if raw.startswith("no") else "Yes"))
            else:
                topic = "counterfactual" if "change" in raw or "low" in raw else "attribution"
                idx = next(i for k in ("ask","open") for i,o in enumerate(opts)
                           if o["topic"] == topic and o["kind"] == k)
            out = {"index": idx, "reason": "scripted test mapping"}
        elif purpose == "natural_present":
            ids = list(payload["facts"])
            topic = payload["topic"]
            question = payload["request"]
            # Use a distinct natural answer for two questions concerning the same topic.
            if "counterfactual" in topic.lower() or "substitution" in topic:
                text = "Setting temperature low while vibration stays high changes the flag probability from 1 to 0."
            elif "vibration" in question.lower():
                text = "Vibration contributes +0.375 relative to the reference."
                ids = [i for i in ids if "vibration_high" in i]
            elif any(z["user_text"] and z["user_text"].lower().startswith("no") for z in payload["history"]):
                text = "Put differently, each feature adds 0.375 to the reference probability."
            else:
                text = "Both temperature and vibration contribute +0.375 relative to the reference."
            if self.bad_ids:
                ids = ["invented"]
            out = {"candidates": [] if self.empty else [{"text":text,"evidence_ids":ids}]}
        elif purpose == "natural_review":
            ids = list(payload["facts"])
            if payload["candidate"].startswith("Vibration"):
                ids = [i for i in ids if "vibration_high" in i]
            out = {"supported": not self.reject, "relevant": True,
                   "claims": ["invented"] if self.review_wrong else ids}
        elif purpose == "natural_observation":
            text = payload["history"][-1]["utterance"].lower()
            out = {"observation": "negative" if text.startswith("no") else "positive" if text.startswith("yes") else "none"}
        else:
            raise AssertionError(purpose)
        return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned", id=f"mock-{len(self.calls)}")


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.mock = MockLLM()
        self.grounding = OpenAIGrounding("mock-pinned", self.mock)

    def app(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        return TestClient(create_app(model="mock-pinned", client=self.mock))

    def start(self, client, **kwargs):
        r = client.post("/sessions",json={"use_openai":True,"natural_conversation":True,"natural_policy_version":1,**kwargs})
        self.assertEqual(r.status_code,200,r.text)
        s = r.json()
        return "/sessions/"+s["session_id"],s

    def message(self, client, url, s, text):
        r = client.post(url+"/message",json={"revision":s["revision"],"text":text})
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()["accepted"],r.text)
        return r.json()["state"]

    def trace(self, client, url):
        r=client.get(url+"/trace")
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def test_lazy_start_and_single_execution_cache(self):
        with patch("adaptive_explanations.language.evidence.compute_operations",
                   wraps=__import__("adaptive_explanations.xai.operations",fromlist=["compute_operations"]).compute_operations) as compute:
            data = make_lazy_scenario("synthetic_machine",1)
            conv = NaturalConversation(data,self.grounding)
            self.assertEqual(compute.call_count,0)
            self.assertFalse(data.evidence.manifest()["executions"])
            self.assertFalse(conv.engine.state.K)
            conv.advance_user(conv.options()[0],"Why?"); conv.advance_until_user()
            self.assertEqual(compute.call_count,1)
            self.assertEqual(len(conv.engine.state.K),2)
            self.assertEqual(set(x["id"] for x in data.evidence.manifest()["executions"]),{"local_attribution"})
            hit = data.evidence.materialize("local_attribution")
            self.assertEqual(compute.call_count,1)
            self.assertEqual(hit.evidence,data.results["local_attribution"])
            self.assertTrue(data.evidence.events[-1]["cache_hit"])
            self.assertTrue(audit_trace(conv.engine))

    def test_http_raw_followups_and_evidence_selection(self):
        with self.app() as client:
            url,s = self.start(client)
            self.assertEqual(s["interface_policy"],POLICY)
            tr=self.trace(client,url)
            self.assertFalse(tr["replay_manifest"]["operation_evidence"]["executions"])
            s = self.message(client,url,s,"Which features influenced the prediction?")
            self.assertEqual(s["messages"][-1]["kind"],"check")
            s = self.message(client,url,s,"What about vibration specifically?")
            tr=self.trace(client,url)
            moves=[t["move"] for t in tr["turns"]]
            self.assertEqual(sum(m["kind"]=="compute" for m in moves),1)
            self.assertTrue(any(m["kind"]=="ask" and m["utterance"]=="What about vibration specifically?" for m in moves))
            self.assertEqual([m for m in moves if m["kind"]=="present"][-1]["utterance"],
                             "Vibration contributes +0.375 relative to the reference.")
            self.assertEqual(len([m for m in moves if m["kind"]=="present"][-1]["evidence"]),1)
            self.assertTrue(any(p.get("request")=="What about vibration specifically?" for p in self.mock.calls))
            self.assertTrue(verify_trace(tr)["verified"],verify_trace(tr))
            self.assertTrue(client.post("/replay/verify",json={"trace":tr}).json()["verified"])

    def test_negative_positive_recovery_and_other_topic(self):
        with self.app() as client:
            url,s=self.start(client)
            s=self.message(client,url,s,"Which features influenced the prediction?")
            s=self.message(client,url,s,"No, I did not understand")
            self.assertEqual(s["messages"][-1]["kind"],"check")
            self.assertTrue(any("Put differently" in m["text"] for m in s["messages"]))
            s=self.message(client,url,s,"Yes, I understand now")
            tr=self.trace(client,url)
            O=[o for t in tr["turns"] for o in t["observations"]]
            self.assertIn("negative",{o["kind"] for o in O})
            self.assertIn("positive",{o["kind"] for o in O})
            self.assertTrue(any(f.get("temporal_effects") for f in tr["interface_feedback"]))
            # PEN attenuates the earlier negative; a single positive does not
            # necessarily attain theta. Revisit with a genuine further request.
            self.assertEqual(s["messages"][-1]["kind"],"clarify")
            s=self.message(client,url,s,"Explain the influence of the features again")
            s=self.message(client,url,s,"Yes")
            s=self.message(client,url,s,"What would change the prediction?")
            s=self.message(client,url,s,"Yes")
            self.assertEqual(s["status"],"success")
            tr=self.trace(client,url)
            self.assertEqual(len(tr["replay_manifest"]["operation_evidence"]["executions"]),2)
            report=verify_trace(tr)
            self.assertTrue(report["verified"],report)
            self.assertEqual(report["api_calls_made"],0)
            corrupted=copy.deepcopy(tr)
            review=next(r for r in corrupted["grounding_records"] if r.get("input",{}).get("purpose")=="natural_review")
            review["output"]["supported"]=False
            self.assertFalse(verify_trace(corrupted)["verified"])
            altered=copy.deepcopy(tr)
            altered["turns"][2]["strengths"]["U:attribution"]="0"
            self.assertFalse(verify_trace(altered)["verified"])
            altered=copy.deepcopy(tr)
            altered["replay_manifest"]["operation_evidence"]["executions"][0]["result"]["prediction"]="999"
            self.assertFalse(verify_trace(altered)["verified"])

    def test_review_and_confirmation(self):
        with self.app() as client:
            url,s=self.start(client)
            p=client.post(url+"/interpret",json={"revision":0,"text":"Which features influenced the prediction?"}).json()
            self.assertEqual(client.get(url).json()["revision"],0)
            self.assertFalse(self.trace(client,url)["replay_manifest"]["operation_evidence"]["executions"])
            s=client.post(url+"/turn",json={"revision":0,"index":p["index"],"confirm":True}).json()
            self.assertTrue(any(m["text"]=="Which features influenced the prediction?" for m in s["messages"]))
            self.assertTrue(verify_trace(self.trace(client,url))["verified"])

    def test_bad_evidence_or_review_never_presented(self):
        for flag in ("bad_ids","reject","review_wrong","empty"):
            with self.subTest(flag=flag), self.app() as client:
                setattr(self.mock,flag,True)
                url,s=self.start(client)
                s=self.message(client,url,s,"Which features influenced the prediction?")
                self.assertEqual(s["messages"][-1]["kind"],"clarify")
                self.assertFalse(any(m["kind"]=="present" for m in s["messages"]))
                self.assertTrue(verify_trace(self.trace(client,url))["verified"])
                setattr(self.mock,flag,False)

    def test_failed_computation_no_acquisition(self):
        conv=NaturalConversation(make_lazy_scenario("synthetic_machine",1),self.grounding)
        with patch("adaptive_explanations.language.evidence.compute_operations",side_effect=RuntimeError("test")):
            conv.advance_user(conv.options()[0],"Which features?")
            conv.advance_until_user()
        self.assertFalse(conv.engine.state.K)
        self.assertEqual(len(conv.engine.state.D),1)
        self.assertEqual(conv.engine.outcome.status.value,"aborted")
        self.assertTrue(conv.failure)
        self.assertFalse(conv.data.evidence.manifest()["executions"])

    def test_all_registered_lazy_variants_match_prediction(self):
        from adaptive_explanations.scenarios.registry import available_scenarios,load_scenario
        for r in available_scenarios():
            with self.subTest(scenario=r.id,version=r.version):
                d=make_lazy_scenario(r.id,r.version)
                self.assertFalse(d.evidence.manifest()["executions"])
                expected=load_scenario(r.id,version=r.version)
                self.assertEqual(d.topic_ids,expected.topic_ids)
                self.assertEqual(d.metadata["prediction"],expected.metadata["prediction"])
                for op in d.results:
                    got=d.evidence.materialize(op)
                    self.assertEqual(got.output.result_data,expected.evidence_registry.execution(op).output.result_data)

    def test_opt_in_and_abstention(self):
        with self.app() as client:
            r=client.post("/sessions",json={"natural_conversation":True})
            self.assertEqual(r.status_code,400)
            url,s=self.start(client)
            r=client.post(url+"/message",json={"revision":0,"text":"unrelated question"})
            self.assertFalse(r.json()["accepted"])
            self.assertEqual(r.json()["state"]["revision"],0)
            self.assertFalse(self.trace(client,url)["replay_manifest"]["operation_evidence"]["executions"])

if __name__=="__main__":
    unittest.main()
