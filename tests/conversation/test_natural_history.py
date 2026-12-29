"""Chronological language context is independent of the formal move sequence."""
import copy
import unittest

from adaptive_explanations.language.history import POLICY
from adaptive_explanations.replay.natural import verify_natural
from .test_natural_scoped import ScopedMock, AMBIGUOUS, CLARIFY, CONTRIB


class HistoryTests(unittest.TestCase):
    def begin(self, mock):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        client = self.enterContext(TestClient(create_app(model="mock-pinned", client=mock)))
        r = client.post("/sessions", json={"use_openai":True, "natural_conversation":True, "natural_policy_version":5,
                                         "scenario_id":"iris_granular", "scenario_version":1})
        self.assertEqual(r.status_code, 200, r.text)
        s = r.json()
        self.assertEqual(s["interface_policy"], POLICY)
        return client, "/sessions/" + s["session_id"], s

    def send(self, client, url, s, msg, endpoint="message"):
        r = client.post(url+"/"+endpoint, json={"revision":s["revision"], "text":msg})
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def compare_visible(self, payload, previous):
        history = payload["chat_history"]
        self.assertEqual([(h["text"], h["revision"], h["formal"], h["role"]) for h in history],
                         [(m["text"], m["t"], m["formal"], {"ua":"user","xa":"assistant","interface":"interface"}[m["agent"]])
                          for m in previous["messages"]])
        self.assertNotIn("compute", [m["kind"] for m in history])
        return history

    def test_complete_prior_history_after_resolution_and_feedback(self):
        mock=ScopedMock()
        client,url,s=self.begin(mock)
        first=self.send(client,url,s,AMBIGUOUS)
        self.assertFalse(first["accepted"])
        self.assertEqual(mock.calls[-1]["chat_history"], [])
        s=first["state"]
        result=self.send(client,url,s,CONTRIB)
        self.assertTrue(result["accepted"],result)
        route=[p for p in mock.calls if p["purpose"]=="natural_move"][-1]
        self.assertEqual([x["text"] for x in self.compare_visible(route,s)], [AMBIGUOUS, CLARIFY])
        s=result["state"]
        self.assertTrue(any("Yes" in o["label"] for o in s["options"] if o["kind"]=="answer"),s["options"])
        yes=next(o["index"] for o in s["options"] if o["kind"]=="answer" and "Yes" in o["label"])
        turn=client.post(url+"/turn",json={"revision":s["revision"],"index":yes})
        self.assertEqual(turn.status_code,200,turn.text)
        s=turn.json()
        self.assertTrue(any(m["kind"]=="feedback" for m in s["messages"]))
        result=self.send(client,url,s,"What is this model about?")
        self.assertFalse(result["accepted"])
        route=[p for p in mock.calls if p["purpose"]=="natural_move"][-1]
        history=self.compare_visible(route,s)
        self.assertTrue(any(h["kind"]=="feedback" for h in history))
        self.assertEqual(route["clarifications"],[])
        self.assertEqual(history[0]["text"],AMBIGUOUS)
        self.assertTrue(any(m["kind"]=="compute" for m in route["history"]))
        s=result["state"]
        result=self.send(client,url,s,"Explain the petal contributions again.")
        self.assertTrue(result["accepted"], result)
        route=[p for p in mock.calls if p["purpose"]=="natural_move"][-1]
        self.compare_visible(route,s)
        self.assertEqual(route["clarifications"],[])
        trace=client.get(url+"/trace").json()
        self.assertEqual(trace["replay_manifest"]["version"],9)
        report=verify_natural(trace)
        self.assertTrue(report["verified"],report)
        self.assertEqual(report["api_calls_made"],0)
        bad=copy.deepcopy(trace)
        p=next(r for r in bad["grounding_records"] if r.get("input",{}).get("chat_history"))
        p["input"]["chat_history"][0]["text"]="Changed prior user message"
        report=verify_natural(bad)
        self.assertFalse(report["verified"], report)
        self.assertIn("history mismatch",str(report))

    def test_uncommitted_review_is_not_part_of_history(self):
        mock=ScopedMock()
        client,url,s=self.begin(mock)
        result=self.send(client,url,s,"Explain the reference probability.","interpret")
        self.assertGreaterEqual(result["index"],0)
        # An interpretation which was not confirmed must not enter the dialogue.
        result=self.send(client,url,s,AMBIGUOUS,"interpret")
        self.assertEqual(result["index"],-1)
        self.assertEqual(mock.calls[-1]["chat_history"],[])
        self.assertEqual(result["state"]["revision"],0)
        self.assertEqual(len(result["state"]["messages"]),2)


if __name__=="__main__":
    unittest.main()
