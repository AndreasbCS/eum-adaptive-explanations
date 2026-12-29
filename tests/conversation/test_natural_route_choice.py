"""Regression for inconsistent route disposition and index."""
import copy
import json
import unittest
from types import SimpleNamespace
from pydantic import ValidationError

from adaptive_explanations.language.route_choice import (
    POLICY, allowed_routes, canonical_route, route_schema)
from adaptive_explanations.language.scoped import RouteChoice, validate_route
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V5_VERIFIER_SHA256
from .test_natural_scoped import ScopedMock, AMBIGUOUS, CONTRIB


class SingleChoiceMock(ScopedMock):
    def parse(self, **kw):
        payload=json.loads(kw["input"][1]["content"])
        if payload["purpose"] != "natural_move":
            return super().parse(**kw)
        # Reuse the earlier scripted semantics, with the new single selector.
        if payload["user_text"] == "Which measurements explain this prediction?":
            self.calls.append(payload)
            idx=next(i for i,o in enumerate(payload["options"])
                     if o["topic"]=="attribution" and o["kind"]=="open")
            old=RouteChoice(index=idx,disposition="move",uses_previous=False,
                            reason="scripted mapping",clarification="")
        else:
            old=super().parse(**{**kw,"text_format":RouteChoice}).output_parsed
        select=(("resolve_" if old.uses_previous else "move_")+str(old.index)
                if old.disposition=="move" else old.disposition)
        self.assert_choice_schema(kw["text_format"], payload)
        output=kw["text_format"].model_validate(
            {"selection":select,"reason":old.reason,"clarification":old.clarification})
        return SimpleNamespace(status="completed",output_parsed=output,
                               model="mock-pinned",id=f"mock-{len(self.calls)}")

    @staticmethod
    def assert_choice_schema(schema,payload):
        properties=schema.model_json_schema()["properties"]
        assert set(properties)=={"selection","reason","clarification"}
        assert properties["selection"]["enum"]==payload["allowed_routes"]


class InconsistentOldMock(ScopedMock):
    def parse(self, **kw):
        p=json.loads(kw["input"][1]["content"])
        if p["purpose"]!="natural_move":
            return super().parse(**kw)
        self.calls.append(p)
        out=kw["text_format"].model_validate(
            {"index":0,"disposition":"unavailable","reason":"general model question",
             "clarification":"","uses_previous":False})
        return SimpleNamespace(status="completed",output_parsed=out,
                               model="mock-pinned",id="mock-conflict")


class SingleRouteTests(unittest.TestCase):
    def app(self,mock,scenario="iris_classification",version=2,policy=6):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        client=self.enterContext(TestClient(create_app(model="mock-pinned",client=mock)))
        request={"use_openai":True,"natural_conversation":True,"scenario_id":scenario,"scenario_version":version}
        if policy is not None:
            request["natural_policy_version"]=policy
        r=client.post("/sessions",json=request)
        self.assertEqual(r.status_code,200,r.text)
        s=r.json()
        self.assertEqual(s["interface_policy"],POLICY if policy is None else f"natural_conversation_v{policy}")
        return client, "/sessions/"+s["session_id"],s

    def send(self,client,url,s,text,endpoint="message"):
        r=client.post(url+"/"+endpoint,json={"revision":s["revision"],"text":text})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def test_exact_v5_error_reproduced(self):
        client,url,s=self.app(InconsistentOldMock(),policy=5)
        r=client.post(url+"/message",json={"revision":0,"text":"what is this model about?"})
        self.assertEqual(r.status_code,422)
        self.assertEqual(r.json()["detail"],"Inconsistent route disposition")
        self.assertEqual(client.get(url).json()["revision"],0)
        self.assertEqual(source_fingerprint("natural_conversation_v5")["conversational_replay.py"],V5_VERIFIER_SHA256)

    def test_selector_is_structurally_consistent(self):
        options=[{"kind":"open"},{"kind":"answer"},{"kind":"ask"}]
        previous=[{"user_text":"question","clarification":"which one?"}]
        for pending in ([],previous):
            schema=route_schema(options,pending)
            expected=allowed_routes(options,pending)
            self.assertEqual(schema.model_json_schema()["properties"]["selection"]["enum"],expected)
            for sel in expected:
                out=canonical_route({"selection":sel,"reason":"test","clarification":"Which one?"},options,pending)
                validate_route(out,options,pending)
                self.assertEqual(out["index"]>=0,out["disposition"]=="move")
            for sel in ("move_100","resolve_1","resolve_999"):
                with self.assertRaises(ValidationError):
                    canonical_route({"selection":sel,"reason":"","clarification":""},options,pending)
            with self.assertRaises(ValidationError):
                schema.model_validate({"selection":"unavailable","index":0,"reason":"","clarification":""})
        self.assertNotIn("resolve_0",allowed_routes(options,[]))
        self.assertIn("resolve_0",allowed_routes(options,previous))

    def test_general_question_is_visible_nonmove_and_next_supported_request_works(self):
        client,url,s=self.app(SingleChoiceMock())
        original=client.get(url+"/trace").json()
        result=self.send(client,url,s,"what is this model about?")
        self.assertFalse(result["accepted"])
        self.assertEqual(result["state"]["revision"],0)
        self.assertEqual(len(result["state"]["messages"]),2)
        self.assertIn("do not cover",result["reply"])
        trace=client.get(url+"/trace").json()
        self.assertEqual(trace["initial"],original["initial"])
        self.assertEqual(trace["turns"],[])
        self.assertEqual(trace["replay_manifest"]["operation_evidence"]["executions"],[])
        self.assertTrue(verify_natural(trace)["verified"],verify_natural(trace))
        result=self.send(client,url,result["state"],"Which measurements explain this prediction?")
        self.assertTrue(result["accepted"],result)
        trace=client.get(url+"/trace").json()
        self.assertEqual(trace["replay_manifest"]["version"],10)
        self.assertEqual(trace["turns"][0]["move"]["topic"],"attribution")
        self.assertIn("compute",[t["move"]["kind"] for t in trace["turns"]])
        report=verify_natural(trace)
        self.assertTrue(report["verified"],report)
        self.assertEqual(report["api_calls_made"],0)
        first=next(r for r in trace["grounding_records"] if "raw_route_output" in r)
        self.assertEqual(first["raw_route_output"]["selection"],"unavailable")
        self.assertEqual(first["output"]["index"],-1)
        altered=copy.deepcopy(trace)
        next(r for r in altered["grounding_records"] if "raw_route_output" in r)["raw_route_output"]["selection"]="move_0"
        self.assertFalse(verify_natural(altered)["verified"])

    def test_clarification_resolution_and_confirmation(self):
        client,url,s=self.app(SingleChoiceMock(),scenario="iris_granular",version=1)
        r=self.send(client,url,s,AMBIGUOUS,"interpret")
        self.assertEqual(r["index"],-1)
        s=r["state"]
        proposal=self.send(client,url,s,CONTRIB,"interpret")
        self.assertGreaterEqual(proposal["index"],0)
        self.assertEqual(client.get(url).json()["revision"],0)
        r=client.post(url+"/turn",json={"revision":0,"index":proposal["index"],"confirm":True})
        self.assertEqual(r.status_code,200,r.text)
        trace=client.get(url+"/trace").json()
        route=next(r for r in trace["grounding_records"] if r.get("raw_route_output",{}).get("selection","").startswith("resolve_"))
        self.assertEqual(route["input"]["chat_history"][0]["text"],AMBIGUOUS)
        self.assertTrue(route["output"]["uses_previous"])
        self.assertIn(AMBIGUOUS,trace["replay_manifest"]["resolved_requests"]["1"])
        self.assertTrue(verify_natural(trace)["verified"],verify_natural(trace))


if __name__=="__main__":
    unittest.main()
