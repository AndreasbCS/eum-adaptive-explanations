"""Generated guidance is an audited interface exchange, never a formal request."""
import copy
import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.language.guidance import POLICY as LEGACY_POLICY, ROBUST_POLICY as V10_POLICY, canonical_guidance_route
from adaptive_explanations.language.feedback import POLICY
from adaptive_explanations.replay.natural import (verify_natural, source_fingerprint, V8_VERIFIER_SHA256,
                                                           V9_VERIFIER_SHA256, V9_GUIDANCE_SHA256)
from adaptive_explanations.xai.model_metadata import OP, TOPIC
from .test_natural_question import QuestionMock


class GuidanceMock(QuestionMock):
    def __init__(self):
        super().__init__()
        self.invalid = None

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        if p["purpose"] == "natural_present" and ("features influence" in p["request"].casefold()
                                                    or "role of the sepal features" in p["request"].casefold()):
            self.calls.append(p)
            wanted = "sepal" if "role of the sepal features" in p["request"].casefold() else "petal"
            facts = [(i,f) for i,f in p["facts"].items()
                     if f["operation"] == "local_attribution" and wanted in f["key"]]
            assert facts, (wanted, p["facts"])
            text = "; ".join(f"{f['key']} contributes {f['readable_values']['contribution_percentage_points']:+.1f} percentage points"
                             for i,f in facts) + "."
            out = {"candidates": [{"text":text, "evidence_ids":[i for i,f in facts]}]}
            return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out),
                                   model="mock-pinned", id=f"mock-{len(self.calls)}")
        if p["purpose"] != "natural_move":
            return super().parse(**kw)
        self.calls.append(p)
        raw = p["user_text"].casefold()
        topics = p["guidance_topics"]
        ids = [t["id"] for t in topics]
        labels = [t["label"] for t in topics]
        if "help me with" in raw or "can i ask" in raw:
            # Distinct output for distinct input, based on the actual catalogue.
            text = ("You can ask about " if "can i ask" in raw else "I can help you understand ") + "; ".join(labels) + ". Where shall we start?"
            out = {"selection": "guidance", "reason": "navigation", "clarification": text, "topic_ids": ids}
            if self.invalid == "empty":
                out["clarification"] = ""
            if self.invalid == "unknown":
                out["topic_ids"] += ["invented"]
            if self.invalid == "missing":
                out["topic_ids"] = ids[:-1]
        elif "potatoes" in raw:
            out = {"selection": "unrelated", "reason": "outside scope",
                   "clarification": "Potatoes are outside this model's scope. Would you like to explore " + labels[0] + "?",
                   "topic_ids": ids[:1]}
        elif "correlation" in raw:
            out = {"selection": "unavailable", "reason": "no correlation operation",
                   "clarification": "The data correlation itself is not covered. Would you like to explore the model's feature contributions instead?",
                   "topic_ids": [t["id"] for t in topics if t["id"] == "attribution"]}
        else:
            topic = "attribution" if any(x in raw for x in ("contribution", "features influence", "role of the sepal features")) else TOPIC
            idx = next(i for i,o in enumerate(p["options"]) if o["topic"] == topic and o["kind"] in {"open","ask"})
            prefix = "resolve" if raw.startswith("the ") else "move"
            out = {"selection": f"{prefix}_{idx}", "reason": "supported request", "clarification": "", "topic_ids": []}
            if "role of the sepal features" in raw:
                # The exact real failure: valid ASK plus superfluous prose.
                out["clarification"] = "UNREVIEWED ROUTER TEXT: sepal features have an invented effect."
                out["topic_ids"] = (["invented", "invented"] if self.invalid == "extraneous_ids"
                                    else ["attribution"])
        return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned", id=f"mock-{len(self.calls)}")


@unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "Web dependencies unavailable")
class GuidanceTests(unittest.TestCase):
    def begin(self, scenario="iris_classification", version=2, policy=None):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        mock = GuidanceMock()
        c = self.enterContext(TestClient(create_app(model="mock-pinned", client=mock)))
        r = c.post("/sessions", json={"use_openai":True, "natural_conversation":True,
                                      "scenario_id":scenario,"scenario_version":version,
                                      "natural_policy_version": policy if policy is not None else 11})
        self.assertEqual(r.status_code,200,r.text)
        s=r.json()
        self.assertEqual(s["interface_policy"],LEGACY_POLICY if policy==9 else V10_POLICY if policy==10 else POLICY)
        return c, "/sessions/"+s["session_id"],s,mock

    def send(self,c,u,s,raw,endpoint="message"):
        r=c.post(u+"/"+endpoint,json={"revision":s["revision"],"text":raw})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def trace(self,c,u):
        r=c.get(u+"/trace")
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def verify(self,tr):
        r=verify_natural(tr)
        self.assertTrue(r["verified"],r)
        self.assertEqual(r["api_calls_made"],0)

    def test_guidance_keeps_formal_state_then_selected_topic_is_explained(self):
        c,u,s,m=self.begin()
        before=self.trace(c,u)
        with patch("adaptive_explanations.xai.model_metadata.retrieve_metadata", side_effect=AssertionError("guidance must not compute")):
            r=self.send(c,u,s,"What can you help me with?")
            self.assertFalse(r["accepted"])
            self.assertTrue(r["routing_exchange"])
            self.assertEqual(r["state"]["revision"],0)
            first_reply=r["reply"]
            r=self.send(c,u,r["state"],"What can I ask you?","interpret")
        self.assertEqual(r["index"],-1)
        self.assertNotEqual(first_reply,r["reply"])
        self.assertEqual(len(m.calls),2)
        tr=self.trace(c,u)
        self.assertEqual(tr["initial"],before["initial"])
        self.assertEqual(tr["turns"],[])
        self.assertEqual(tr["replay_manifest"]["operation_evidence"]["executions"],[])
        for record,exchange in zip(tr["grounding_records"],tr["replay_manifest"]["routing_exchanges"]):
            self.assertEqual(exchange["reply"],record["raw_route_output"]["clarification"])
            self.assertEqual(exchange["disposition"],"guidance")
            self.assertEqual(set(exchange["topic_ids"]),set(t["id"] for t in record["input"]["guidance_topics"]))
            self.assertTrue(all(t["label"] in exchange["reply"] for t in record["input"]["guidance_topics"]))
        self.verify(tr)
        r=self.send(c,u,r["state"],"The model overview, please.")
        self.assertTrue(r["accepted"],r)
        tr=self.trace(c,u)
        self.assertEqual(tr["replay_manifest"]["version"],15)
        self.assertEqual([x["move"]["kind"] for x in tr["turns"]],["open","compute","present","check"])
        self.assertEqual(tr["turns"][0]["move"]["topic"],TOPIC)
        self.assertEqual(tr["turns"][1]["move"]["operation"],OP)
        self.assertIn("The model overview, please.",tr["replay_manifest"]["resolved_requests"]["1"])
        self.verify(tr)
        self.assertTrue(c.post("/replay/verify",json={"trace":tr}).json()["verified"])
        for key in ("reply","topic_ids"):
            altered=copy.deepcopy(tr)
            altered["replay_manifest"]["routing_exchanges"][0][key]="tampered"
            self.assertFalse(verify_natural(altered)["verified"],key)
        altered=copy.deepcopy(tr)
        altered["grounding_records"][0]["input"]["guidance_topics"].pop()
        self.assertFalse(verify_natural(altered)["verified"])
        self.assertEqual(source_fingerprint("natural_conversation_v8")["conversational_replay.py"],V8_VERIFIER_SHA256)

    def test_direct_supported_question_and_generated_redirect_keep_pending_check(self):
        c,u,s,m=self.begin()
        r=self.send(c,u,s,"What is the model about?")
        self.assertTrue(r["accepted"])
        before=self.trace(c,u)
        s=r["state"]
        self.assertEqual(s["revision"],4)
        r=self.send(c,u,s,"I like potatoes")
        self.assertFalse(r["accepted"])
        self.assertIn("Potatoes",r["reply"])
        self.assertEqual(r["state"]["revision"],4)
        tr=self.trace(c,u)
        self.assertEqual(tr["turns"],before["turns"])
        self.assertEqual(tr["replay_manifest"]["operation_evidence"],before["replay_manifest"]["operation_evidence"])
        self.verify(tr)
        r=self.send(c,u,r["state"],"What is the correlation between the measurements?")
        self.assertFalse(r["accepted"])
        self.assertIn("data correlation",r["reply"])
        self.assertEqual(r["state"]["revision"],4)
        tr=self.trace(c,u)
        self.verify(tr)
        # An independent specific question is still handled normally.
        r=self.send(c,u,r["state"],"Which classes can it predict?")
        self.assertTrue(r["accepted"])
        tr=self.trace(c,u)
        self.assertEqual([t["move"]["kind"] for t in tr["turns"][4:]],["ask","present","check"])
        self.assertEqual(sum(t["move"]["operation"]==OP for t in tr["turns"]),1)
        self.verify(tr)

    def test_guidance_uses_current_scenario_catalogue(self):
        c,u,s,m=self.begin("iris_granular",1)
        r=self.send(c,u,s,"What can you help me with?")
        p=m.calls[-1]
        self.assertEqual({t["id"] for t in p["guidance_topics"]},
                         {o["topic"] for o in p["options"] if o["kind"] in {"open","ask"}})
        self.assertTrue(all(t["label"] in r["reply"] for t in p["guidance_topics"]))
        self.assertGreater(len(p["guidance_topics"]),3)
        self.verify(self.trace(c,u))

    def test_bad_guidance_fails_without_template_or_move(self):
        for fault in ("empty","unknown","missing"):
            with self.subTest(fault=fault):
                c,u,s,m=self.begin()
                m.invalid=fault
                response=c.post(u+"/message",json={"revision":0,"text":"What can you help me with?"})
                self.assertEqual(response.status_code,422,response.text)
                tr=self.trace(c,u)
                self.assertEqual(tr["turns"],[])
                self.assertEqual(tr["replay_manifest"]["routing_exchanges"],[])
                self.assertEqual(tr["replay_manifest"]["operation_evidence"]["executions"],[])

    def test_followup_with_superfluous_guidance_reproduces_old_error_then_succeeds(self):
        for version in (9, 10, None):
            with self.subTest(version=version):
                c,u,s,m=self.begin(policy=version)
                r=self.send(c,u,s,"so which features influence its predictions")
                self.assertTrue(r["accepted"])
                s=r["state"]
                before=self.trace(c,u)
                self.assertEqual([x["move"]["kind"] for x in before["turns"]],
                                 ["open","compute","compute","present","check"])
                self.assertEqual(s["revision"],5)
                out=c.post(u+"/message",json={"revision":5,"text":"so what is the role of the sepal features?"})
                if version==9:
                    self.assertEqual(out.status_code,422,out.text)
                    self.assertEqual(out.json()["detail"],"A formal move must not include a guidance reply")
                    self.assertEqual(self.trace(c,u)["turns"],before["turns"])
                    self.verify(before)
                    fp=source_fingerprint(LEGACY_POLICY)
                    self.assertEqual(fp["conversational_replay.py"],V9_VERIFIER_SHA256)
                    self.assertEqual(fp["conversational_guidance.py"],V9_GUIDANCE_SHA256)
                    continue
                self.assertEqual(out.status_code,200,out.text)
                self.assertTrue(out.json()["accepted"])
                tr=self.trace(c,u)
                self.assertEqual([t["move"]["kind"] for t in tr["turns"][5:]],["ask","present","check"])
                self.assertEqual(tr["turns"][5]["move"]["topic"],"attribution")
                self.assertIn("sepal",tr["turns"][6]["move"]["utterance"])
                self.assertNotIn("UNREVIEWED ROUTER TEXT",json.dumps(out.json()["state"]["messages"]))
                self.assertEqual(tr["replay_manifest"]["routing_exchanges"],[])
                self.assertEqual(tr["replay_manifest"]["operation_evidence"]["executions"],
                                 before["replay_manifest"]["operation_evidence"]["executions"])
                record=next(x for x in tr["grounding_records"]
                            if x.get("input",{}).get("user_text")=="so what is the role of the sepal features?")
                self.assertTrue(record["raw_route_output"]["clarification"])
                self.assertEqual(record["output"]["clarification"],"")
                self.assertEqual(record["output"]["topic_ids"],[])
                self.verify(tr)
                bad=copy.deepcopy(tr)
                entry=next(x for x in bad["grounding_records"]
                           if x.get("input",{}).get("user_text")=="so what is the role of the sepal features?")
                entry["output"]["clarification"]="UNREVIEWED ROUTER TEXT"
                self.assertFalse(verify_natural(bad)["verified"])

    def test_review_first_discards_even_invalid_ancillary_topic_ids(self):
        c,u,s,m=self.begin()
        s=self.send(c,u,s,"so which features influence its predictions")["state"]
        m.invalid="extraneous_ids"
        r=self.send(c,u,s,"so what is the role of the sepal features?","interpret")
        self.assertGreaterEqual(r["index"],0)
        self.assertEqual(len(self.trace(c,u)["turns"]),5)
        out=c.post(u+"/turn",json={"revision":5,"index":r["index"],"confirm":True})
        self.assertEqual(out.status_code,200,out.text)
        tr=self.trace(c,u)
        self.assertEqual([x["move"]["kind"] for x in tr["turns"][5:]],["ask","present","check"])
        self.assertEqual(tr["replay_manifest"]["routing_exchanges"],[])
        self.verify(tr)
