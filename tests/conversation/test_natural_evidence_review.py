"""Regression for the evidence-reference mismatch in the initial natural mode."""
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_explanations.language.evidence_review import (
    POLICY, NaturalConversationV2, evidence_cards, proposal_schema, review_schema,
)
from adaptive_explanations.language.evidence import make_lazy_scenario
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V1_VERIFIER_SHA256
from adaptive_explanations.language import OpenAIGrounding
from adaptive_explanations.core.dialogue import Kind


QUESTION = "Which flower measurements contributed most to the prediction of versicolor, and why?"


class AliasMock:
    def __init__(self, mode="reviewed"):
        self.responses = self
        self.mode = mode
        self.calls = []

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        self.calls.append(p)
        purpose = p["purpose"]
        if purpose == "natural_move":
            if "model about" in p["user_text"]:
                out = {"index": -1, "reason": "Model overview is outside the registered topics"}
            else:
                topic = "attribution_reference" if "reference" in p["user_text"] else "attribution_contributions"
                opts = p["options"]
                chosen = next((i for k in ("ask","open") for i,o in enumerate(opts)
                               if o["topic"] == topic and o["kind"] == k), -1)
                out = {"index": chosen, "reason": "matching attribution topic"}
        elif purpose == "natural_present":
            keys = list(p["facts"])
            assert all(k.startswith("F") and k[1:].isdigit() for k in keys)
            # Reproduce the actual problem: generator cites only petals while
            # its answer discusses all four features.
            if "reference" in p["request"]:
                text = "The reference probability is the average predicted probability on the selected reference inputs."
                ids = keys[:1]
            else:
                text = "Petal length and petal width have positive contributions, while both sepal measurements have zero attribution for this case."
                ids = [k for k in keys if p["facts"][k]["key"].startswith("petal")]
            if self.mode == "generation_error":
                raise RuntimeError("unavailable")
            if self.mode == "empty":
                out = {"candidates": []}
            else:
                out = {"candidates": [{"text":text, "evidence_ids":ids}]}
        elif purpose == "natural_review":
            keys = list(p["facts"])
            if self.mode == "prose":
                # Literal regression: a schema-violating prose citation has to
                # fail closed, then a trusted ranking renderer can answer.
                required = ["petal length contributes positively"]
            elif self.mode == "feature_names":
                required = [p["facts"][k]["key"] for k in keys]
            elif self.mode == "unknown":
                required = ["F999"]
            else:
                required = keys
            out = {"supported":self.mode != "rejected","relevant":True,
                   "required_evidence_ids":required,"reason":"scripted evidence review"}
        elif purpose == "natural_observation":
            out = {"observation":"none"}
        else:
            raise AssertionError(purpose)
        return SimpleNamespace(status="completed",output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned",id=f"mock-{len(self.calls)}")


class EvidenceReviewTests(unittest.TestCase):
    def begin(self, client):
        r = client.post("/sessions",json={"use_openai":True,"natural_conversation":True,"natural_policy_version":2,
            "scenario_id":"iris_granular","scenario_version":1})
        self.assertEqual(r.status_code,200,r.text)
        s = r.json()
        self.assertEqual(s["interface_policy"],POLICY)
        return "/sessions/"+s["session_id"],s

    def send(self, client, url, s, q):
        r = client.post(url+"/message",json={"revision":s["revision"],"text":q})
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()["accepted"],r.text)
        return r.json()["state"]

    def app(self, mock):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        return TestClient(create_app(model="mock-pinned",client=mock))

    def test_strict_ids_and_readable_values(self):
        data = make_lazy_scenario("iris_granular",1)
        data.evidence.materialize("local_attribution")
        facts = data.evidence.facts(data.results["local_attribution"])
        aliases,cards=evidence_cards(facts)
        self.assertEqual(len(cards),4)
        self.assertEqual(set(aliases.values()),set(facts))
        self.assertTrue(all("contribution_percentage_points" in c["readable_values"] for c in cards.values()))
        with self.assertRaises(ValueError):
            review_schema(aliases).model_validate({"supported":True,"relevant":True,
                "required_evidence_ids":["petal length (cm)"],"reason":"wrong"})
        with self.assertRaises(ValueError):
            proposal_schema(aliases).model_validate({"candidates":[{"text":"example","evidence_ids":["bad"]}]})

    def test_review_can_repair_missing_citations_and_reuse_compute(self):
        mock=AliasMock()
        with self.app(mock) as client:
            url,s=self.begin(client)
            s=self.send(client,url,s,"What does the reference probability mean?")
            s=self.send(client,url,s,QUESTION)
            self.assertEqual(s["messages"][-2]["kind"],"present")
            tr=client.get(url+"/trace").json()
            moves=[t["move"] for t in tr["turns"]]
            self.assertEqual(sum(m["kind"]=="compute" for m in moves),1)
            final=[m for m in moves if m["kind"]=="present"][-1]
            self.assertEqual(len(final["evidence"]),4)
            self.assertEqual(tr["turns"][-2]["claims"],final["evidence"])
            review=[p for p in mock.calls if p["purpose"]=="natural_review"][-1]
            self.assertEqual(len(review["proposed_evidence_ids"]),2)
            self.assertEqual(len(review["facts"]),4)
            self.assertEqual(tr["replay_manifest"]["version"],6)
            report=verify_natural(tr)
            self.assertTrue(report["verified"],report)
            alter=copy.deepcopy(tr)
            entry=[r for r in alter["grounding_records"] if r.get("input",{}).get("purpose")=="natural_review"][-1]
            entry["output"]["required_evidence_ids"]=["F1"]
            self.assertFalse(verify_natural(alter)["verified"])

    def test_typed_fallback_for_original_failure_modes(self):
        for mode in ("prose","feature_names","unknown","rejected","generation_error","empty"):
            with self.subTest(mode=mode),self.app(AliasMock(mode)) as client:
                url,s=self.begin(client)
                s=self.send(client,url,s,QUESTION)
                tr=client.get(url+"/trace").json()
                present=next(m["move"] for m in tr["turns"] if m["move"]["kind"]=="present")
                self.assertIn("petal length: +42.1",present["utterance"])
                self.assertIn("petal width: +19.6",present["utterance"])
                self.assertIn("sepal length: 0.0",present["utterance"])
                self.assertEqual(len(present["evidence"]),4)
                self.assertTrue(any(c["origin"]=="typed_fallback" for batch in tr["replay_manifest"]["candidate_batches"] for c in batch["candidates"]))
                report=verify_natural(tr)
                self.assertTrue(report["verified"],report)
                altered=copy.deepcopy(tr)
                p=next(t["move"] for t in altered["turns"] if t["move"]["kind"]=="present")
                p["utterance"]=p["utterance"].replace("42.1","52.1")
                self.assertFalse(verify_natural(altered)["verified"])

    def test_previous_question_reference_and_unknown_topic(self):
        mock=AliasMock()
        with self.app(mock) as client:
            url,s=self.begin(client)
            r=client.post(url+"/message",json={"revision":0,"text":"what is this model about really?"}).json()
            self.assertFalse(r["accepted"])
            self.assertEqual(r["state"]["revision"],0)
            s=self.send(client,url,s,QUESTION)
            s=self.send(client,url,s,"Can you answer my previous question now?")
            last_gen=[p for p in mock.calls if p["purpose"]=="natural_present"][-1]
            self.assertEqual(last_gen["request"],QUESTION)
            tr=client.get(url+"/trace").json()
            self.assertTrue(any(t["move"]["utterance"]=="Can you answer my previous question now?" for t in tr["turns"]))
            self.assertTrue(verify_natural(tr)["verified"])

    def test_v1_fingerprint_compatibility(self):
        self.assertEqual(source_fingerprint("natural_conversation_v1")["conversational_replay.py"],V1_VERIFIER_SHA256)
        self.assertNotEqual(source_fingerprint()["conversational_replay.py"],V1_VERIFIER_SHA256)


if __name__=="__main__":
    unittest.main()
