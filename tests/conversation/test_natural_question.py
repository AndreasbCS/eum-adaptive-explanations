"""Question-driven formal routing and grounded generation, using structured mocks."""
import copy
import json
from types import SimpleNamespace
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from adaptive_explanations.language.question import POLICY
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V7_VERIFIER_SHA256
from adaptive_explanations.language.route_choice import route_schema
from adaptive_explanations.xai.model_metadata import OP, TOPIC


class QuestionMock:
    def __init__(self):
        self.responses = self
        self.calls = []
        self.reject = False
        self.empty = False

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        self.calls.append(p)
        purpose = p["purpose"]
        if purpose == "natural_move":
            raw = p["user_text"].casefold()
            if raw == "what is an explanation?":
                out = {"selection": "ambiguous", "reason": "not a model-specific question",
                       "clarification": "Do you mean an explanation of the model itself or of its prediction?"}
            elif "correlation" in raw or "weather" in raw:
                out = {"selection": "unavailable", "reason": "not supported", "clarification": ""}
            else:
                topic = "attribution" if "petal" in raw and "contribution" in raw else TOPIC
                idx = next(i for i,o in enumerate(p["options"]) if o["topic"] == topic and o["kind"] in {"open", "ask"})
                prefix = "resolve" if raw.startswith("i mean") else "move"
                out = {"selection": f"{prefix}_{idx}", "reason": "scripted supported question", "clarification": ""}
        elif purpose == "natural_present":
            q = p["request"].casefold()
            kind = "classes" if "classes" in q else "training" if "training" in q else "purpose"
            if "contribution" in q:
                match = next((i,f) for i,f in p["facts"].items() if f["operation"] == "local_attribution" and "petal" in f["key"])
                idx, f = match
                text = f"For this case, {f['key']} contributes {f['readable_values']['contribution_percentage_points']:+.1f} percentage points."
            else:
                idx, f = next((i,f) for i,f in p["facts"].items() if f["operation"] == OP and f["key"] == kind)
                text = {"purpose": "It identifies an Iris flower's species from its measurements.",
                        "classes": "It can predict setosa, versicolor, or virginica.",
                        "training": f"It was fitted on {f['fact'].get('training_count')} training flowers."}[kind]
            out = {"candidates": [] if self.empty else [{"text": text, "evidence_ids": [idx]}]}
        elif purpose == "natural_review":
            out = {"supported": True, "relevant": not self.reject,
                   "required_evidence_ids": p["proposed_evidence_ids"],
                   "reason": "scripted independent review"}
        elif purpose == "natural_observation":
            out = {"observation": "none"}
        else:
            raise AssertionError(purpose)
        return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned", id=f"mock-{len(self.calls)}")


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "Web dependencies unavailable")
class QuestionTests(unittest.TestCase):
    def begin(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        mock = QuestionMock()
        client = self.enterContext(TestClient(create_app(model="mock-pinned", client=mock)))
        r = client.post("/sessions", json={"use_openai": True, "natural_conversation": True, "natural_policy_version": 8,
                                          "scenario_id": "iris_classification", "scenario_version": 2})
        self.assertEqual(r.status_code, 200, r.text)
        state = r.json()
        self.assertEqual(state["interface_policy"], POLICY)
        self.assertIn(TOPIC, state["scenario_view"]["topic_labels"])
        return client, "/sessions/" + state["session_id"], state, mock

    def send(self,c,u,s,raw, endpoint="message"):
        r = c.post(u+"/"+endpoint, json={"revision":s["revision"], "text":raw})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def trace(self,c,u):
        r=c.get(u+"/trace")
        self.assertEqual(r.status_code,200)
        return r.json()

    def verify(self,trace):
        result=verify_natural(trace)
        self.assertTrue(result["verified"],result)

    def test_screenshot_question_clarifies_then_overview_enters_formal_dialogue(self):
        c,u,s,mock = self.begin()
        initial = self.trace(c,u)["initial"]
        with patch("adaptive_explanations.xai.model_metadata.retrieve_metadata", side_effect=AssertionError("nonformal reply must not compute")):
            r=self.send(c,u,s,"What is an explanation?")
        self.assertFalse(r["accepted"])
        self.assertTrue(r["routing_exchange"])
        self.assertTrue(r["reply"].endswith("?"))
        self.assertNotIn("Iris flower",r["reply"])
        s=r["state"]
        self.assertEqual(s["revision"],0)
        trace=self.trace(c,u)
        self.assertEqual(trace["initial"],initial)
        self.assertEqual(trace["turns"],[])
        self.assertEqual(trace["replay_manifest"]["operation_evidence"]["executions"],[])
        self.verify(trace)
        # A fresh ordinary question does not require the word 'formal'.
        r=self.send(c,u,s,"What is the model about?")
        self.assertTrue(r["accepted"],r)
        s=r["state"]
        trace=self.trace(c,u)
        self.assertEqual(trace["replay_manifest"]["version"],12)
        self.assertEqual([x["move"]["kind"] for x in trace["turns"]],["open","compute","present","check"])
        self.assertEqual(trace["turns"][0]["move"]["topic"],TOPIC)
        self.assertEqual(trace["turns"][1]["move"]["operation"],OP)
        self.assertEqual(trace["turns"][2]["move"]["utterance"],"It identifies an Iris flower's species from its measurements.")
        self.assertEqual(len(trace["turns"][2]["claims"]),1)
        self.assertLess(len(trace["turns"][2]["claims"]),len(trace["result_function"][OP]))
        history=next(p["chat_history"] for p in mock.calls if p["purpose"]=="natural_present")
        self.assertEqual(history[0]["text"],"What is an explanation?")
        for p in mock.calls:
            if p["purpose"]=="natural_move":
                self.assertFalse(any(x.startswith("background_") for x in p["allowed_routes"]))
                self.assertIn("overview",p["background_metadata"])
            if p["purpose"] in {"natural_present","natural_review"}:
                self.assertIn("overview",p["background_metadata"])
                self.assertIn("chat_history",p)
        self.verify(trace)
        # Different question in same open topic -> ASK and different answer;
        # metadata remains in K, no second COMPUTE.
        r=self.send(c,u,s,"Which classes can it predict?")
        self.assertTrue(r["accepted"],r)
        trace=self.trace(c,u)
        self.assertEqual([x["move"]["kind"] for x in trace["turns"][4:]],["ask","present","check"])
        self.assertEqual(trace["turns"][4]["move"]["topic"],TOPIC)
        self.assertEqual(trace["turns"][5]["move"]["utterance"],"It can predict setosa, versicolor, or virginica.")
        self.assertNotEqual(trace["turns"][2]["claims"],trace["turns"][5]["claims"])
        self.assertEqual(sum(t["move"]["operation"]==OP for t in trace["turns"]),1)
        self.assertTrue(all(x["origin"]=="llm_review" for b in trace["replay_manifest"]["candidate_batches"]
                            for x in b["candidates"] if x["move"]["kind"]=="present"))
        self.verify(trace)
        self.assertTrue(c.post("/replay/verify",json={"trace":trace}).json()["verified"])
        # A new XAI request maps to its own topic, using cached metadata and
        # acquiring the actual requested operation, not a metadata-only answer.
        r=self.send(c,u,r["state"],"What is the petal contribution?")
        self.assertTrue(r["accepted"],r)
        trace=self.trace(c,u)
        self.assertEqual([x["move"]["kind"] for x in trace["turns"][7:]],["open","compute","present","check"])
        self.assertEqual(trace["turns"][7]["move"]["topic"],"attribution")
        self.assertEqual(trace["turns"][8]["move"]["operation"],"local_attribution")
        self.assertIn("percentage points",trace["turns"][9]["move"]["utterance"])
        self.assertEqual(sum(t["move"]["operation"]==OP for t in trace["turns"]),1)
        self.verify(trace)
        # The new context is not unchecked replay data.
        for purpose,key in (("natural_move","background_metadata"),("natural_present","chat_history"),("natural_review","background_metadata")):
            bad=copy.deepcopy(trace)
            entry=next(x for x in bad["grounding_records"] if x.get("input",{}).get("purpose")==purpose)
            entry["input"][key]={"tampered":True}
            self.assertFalse(verify_natural(bad)["verified"],(purpose,key))

    def test_outside_question_clarification_resolution_and_confirmation(self):
        c,u,s,mock=self.begin()
        r=self.send(c,u,s,"What is the correlation between the measurements?","interpret")
        self.assertEqual(r["index"],-1)
        self.assertTrue(r["reply"].endswith("?"))
        self.assertIn("Model overview",r["reply"])
        s=r["state"]
        self.assertEqual(s["revision"],0)
        r=self.send(c,u,s,"I mean the model's training dataset.","interpret")
        self.assertGreaterEqual(r["index"],0)
        self.assertEqual(self.trace(c,u)["turns"],[])
        r=c.post(u+"/turn",json={"revision":0,"index":r["index"],"confirm":True})
        self.assertEqual(r.status_code,200,r.text)
        trace=self.trace(c,u)
        self.assertEqual(trace["turns"][0]["move"]["topic"],TOPIC)
        self.assertIn("I mean the model's training dataset.",trace["replay_manifest"]["resolved_requests"]["1"])
        self.assertIn("It was fitted on",trace["turns"][2]["move"]["utterance"])
        self.verify(trace)

    def test_no_fixed_fallback_if_generation_missing_or_irrelevant(self):
        for mode in ("reject","empty"):
            with self.subTest(mode=mode):
                c,u,s,mock=self.begin()
                setattr(mock,mode,True)
                r=self.send(c,u,s,"Explain the model overview.")
                self.assertTrue(r["accepted"])
                trace=self.trace(c,u)
                self.assertEqual([x["move"]["kind"] for x in trace["turns"]],["open","compute","clarify"])
                self.assertTrue(trace["turns"][-1]["move"]["utterance"].endswith("?"))
                self.assertFalse(any(x["claims"] for x in trace["turns"]))
                self.verify(trace)

    def test_route_schema_excludes_background_and_previous_fingerprint(self):
        from pydantic import ValidationError
        self.assertEqual(source_fingerprint("natural_conversation_v7")["conversational_replay.py"],V7_VERIFIER_SHA256)
        schema=route_schema([{"kind":"open"}],[])
        with self.assertRaises(ValidationError):
            schema.model_validate({"selection":"background_overview","reason":"wrong","clarification":""})


if __name__=="__main__":
    unittest.main()
