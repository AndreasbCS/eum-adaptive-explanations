"""Semantic routing regressions, including the reported wrong-topic ASSERT.

Deterministic mocked language outputs exercise the actual web API, protocol,
operations, EUM induction, strategy and replay, not live model accuracy.
"""
import copy
import json
import unittest
from importlib.util import find_spec
from fractions import Fraction as F

from adaptive_explanations.language.intent import (POLICY, MAPPING_SOURCE, decide_route)
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V11_VERIFIER_SHA256
from adaptive_explanations.xai.model_metadata import TOPIC
from . import test_natural_feedback as previous

ATTR = "attribution"
FIRST = "what features affect the prediction?"
FOLLOWUP = "what features are most important?"
SEMANTICS = {
    "what is the model about": f"request:{TOPIC}",
    FIRST: f"request:{ATTR}",
    FOLLOWUP: f"request:{ATTR}",
    "which feature contributed more": f"request:{ATTR}",
    "tell me more about their contributions": f"request:{ATTR}",
    "yes, but which features influence its predictions?": f"request:{ATTR}",
    "the explanation is clear enough now.": f"feedback_positive:{TOPIC}",
    "i cannot follow the explanation.": f"feedback_negative:{TOPIC}",
    "could you explain it again?": f"request:{TOPIC}",
    "please explain the model once more.": f"request:{TOPIC}",
    "the model predicts whether a machine should receive an inspection flag.": f"statement:{TOPIC}",
    "close the model overview topic": f"closure:{TOPIC}",
    "what can you help me with?": "guidance",
    "i mean the model itself": f"resolve_request:{TOPIC}",
    "what is the correlation between the measurements?": "unavailable",
    "i like potatoes": "unrelated",
}


class IntentMock(previous.FeedbackMock):
    def __init__(self):
        super().__init__()
        self.override = {}
        self.reject_clarification = False

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        purpose = p["purpose"]
        if purpose in {"natural_intent", "natural_intent_review"}:
            self.calls.append(p)
            # Intent classifications see the conversation, but neither a
            # formal option list nor the other classification.
            assert not ({"options", "allowed_routes", "intent_candidates", "guidance_topics"} & p.keys())
            raw = p["user_text"].casefold()
            label = self.override.get((purpose, raw), SEMANTICS.get(raw, "ambiguous"))
            return self.reply(kw, {"intent": label, "reason": "Scripted contextual interpretation"})
        if purpose == "natural_intent_clarification":
            self.calls.append(p)
            if p["disposition"] == "guidance":
                labels = [t["label"] for t in p["guidance_topics"]]
                ids = [t["id"] for t in p["guidance_topics"]]
                text = "I can explain " + ", ".join(labels) + ". Which interests you?"
            elif p["disposition"] == "ambiguous" and "features" in p["user_text"]:
                text = "Are you asking which features have the greatest contribution to this prediction?"
                ids = [t["id"] for t in p["guidance_topics"] if t["id"] == ATTR]
            else:
                text = "Could you clarify which part of this model you want to understand?"
                ids = []
            if self.reject_clarification:
                ids.append("invented")
            return self.reply(kw, {"clarification": text, "topic_ids": ids})
        if purpose == "natural_move" and p["user_text"].casefold() in {FIRST, FOLLOWUP}:
            # Deliberately reproduce the exact former failure, once all relevant
            # options are legal: the flat selector can choose old-topic ASSERT.
            self.calls.append(p)
            kind, topic = ("open", ATTR) if p["user_text"].casefold() == FIRST else ("assert", TOPIC)
            i = next(i for i, o in enumerate(p["options"]) if (o["kind"],o["topic"]) == (kind,topic))
            return self.reply(kw, {"selection":f"move_{i}", "reason":"old flat selection",
                                  "clarification":"", "topic_ids":[]})
        if purpose == "natural_present":
            # Use precisely the facts acquired for the requested topic.
            attrs = [(i,f) for i,f in p["facts"].items()
                     if f["operation"] == "local_attribution" and "contribution" in f["fact"]]
            request = p["request"].casefold()
            if attrs and ("features" in request or "contribut" in request):
                self.calls.append(p)
                text = "; ".join(f"{f['key']}: {f['readable_values']['contribution_percentage_points']:+.1f} percentage points"
                                 for i,f in attrs) + "."
                return self.reply(kw, {"candidates":[{"text":text,"evidence_ids":[i for i,f in attrs]}]})
        return super().parse(**kw)


@unittest.skipUnless(all(find_spec(x) for x in ("fastapi", "httpx", "sklearn")), "Web dependencies unavailable")
class IntentTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        self.mock = IntentMock()
        self.c = self.enterContext(TestClient(create_app(model="mock-pinned",client=self.mock)))

    def begin(self, policy=None, profile="pen_nep", scenario="synthetic_machine", version=1, condition="full"):
        r = self.c.post("/sessions",json={"use_openai":True,"natural_conversation":True,
            "scenario_id":scenario,"scenario_version":version,
            "condition":condition,"observation_model":profile, **({"natural_policy_version":policy} if policy else {})})
        self.assertEqual(r.status_code,200,r.text)
        s = r.json()
        self.assertEqual(s["interface_policy"],POLICY if policy is None else f"natural_conversation_v{policy}")
        return "/sessions/"+s["session_id"],s

    def send(self,u,s,raw,expect=True,endpoint="message"):
        r = self.c.post(u+"/"+endpoint,json={"revision":s["revision"],"text":raw})
        self.assertEqual(r.status_code,200,r.text)
        result = r.json()
        if endpoint=="message":
            self.assertEqual(result["accepted"],expect,result)
            return result["state"]
        return result

    def trace(self,u):
        r=self.c.get(u+"/trace")
        self.assertEqual(r.status_code,200,r.text)
        t=r.json()
        v=self.c.post("/replay/verify",json={"trace":t})
        self.assertEqual(v.status_code,200,v.text)
        self.assertTrue(v.json()["verified"],v.json())
        self.assertTrue(v.json()["formal_audit"])
        return t

    def to_screenshot(self, policy=None):
        u,s=self.begin(policy)
        s=self.send(u,s,"what is the model about")
        self.assertEqual(s["revision"],4)
        n=len(self.mock.calls)
        s=self.send(u,s,"yes")
        self.assertEqual(len(self.mock.calls),n)
        self.assertEqual(s["revision"],6)
        s=self.send(u,s,FIRST)
        self.assertEqual(s["revision"],10)
        return u,s

    def test_exact_reported_regression_and_same_topic_response(self):
        u,s=self.to_screenshot(11)
        s=self.send(u,s,FOLLOWUP)
        t=self.trace(u)
        self.assertEqual([x["move"]["kind"] for x in t["turns"][10:]],["assert","close","clarify"])
        self.assertEqual(t["turns"][10]["move"]["topic"],TOPIC)
        self.assertEqual(t["turns"][10]["observations"],[])
        self.assertEqual(source_fingerprint("natural_conversation_v11")["conversational_replay.py"],V11_VERIFIER_SHA256)

        u,s=self.to_screenshot()
        before=self.trace(u)
        s=self.send(u,s,FOLLOWUP)
        t=self.trace(u)
        self.assertEqual(t["replay_manifest"]["version"],16)
        self.assertEqual([x["move"]["kind"] for x in t["turns"][10:]],["ask","present","check"])
        self.assertTrue(all(x["move"]["topic"]==ATTR for x in t["turns"][10:]))
        self.assertEqual(t["turns"][10]["observations"],[{"kind":"request","topic":ATTR,"time":11}])
        self.assertEqual(F(t["turns"][10]["strengths"]["N:attribution"]),F(".72"))
        self.assertEqual(F(t["turns"][10]["strengths"]["U:attribution"]),F(".52"))
        self.assertEqual(before["replay_manifest"]["operation_evidence"],t["replay_manifest"]["operation_evidence"])
        self.assertIn("+37.5",t["turns"][11]["move"]["utterance"])
        self.assertEqual(t["turns"][11]["move"]["utterance"].count("+37.5"),2)
        self.assertEqual(t["turns"][10]["move"]["utterance"],FOLLOWUP)
        self.assertTrue(any(x.get("request")==FOLLOWUP for x in self.mock.calls))
        previous.FeedbackTests.independent_eum(self,t)

    def test_disagreeing_semantic_classifications_cannot_commit(self):
        u,s=self.to_screenshot()
        before=self.trace(u)
        self.mock.override["natural_intent",FOLLOWUP]=f"statement:{TOPIC}"
        s=self.send(u,s,FOLLOWUP,expect=False)
        after=self.trace(u)
        self.assertEqual(after["turns"],before["turns"])
        self.assertEqual(after["replay_manifest"]["operation_evidence"],before["replay_manifest"]["operation_evidence"])
        self.assertEqual(after["replay_manifest"]["routing_exchanges"][-1]["disposition"],"ambiguous")
        self.assertIn("greatest contribution",after["replay_manifest"]["routing_exchanges"][-1]["reply"])
        self.mock.override.clear()
        s=self.send(u,s,FOLLOWUP)
        t=self.trace(u)
        self.assertEqual(t["turns"][10]["move"]["kind"],"ask")

    def test_legal_match_does_not_substitute_other_topic_or_kind(self):
        u,s=self.begin()
        self.mock.override["natural_intent",FOLLOWUP]=f"statement:{TOPIC}"
        self.mock.override["natural_intent_review",FOLLOWUP]=f"statement:{TOPIC}"
        # A statement cannot be converted to an OPEN, even if OPEN overview is legal.
        s=self.send(u,s,FOLLOWUP,expect=False)
        self.assertEqual(s["revision"],0)
        self.assertEqual(self.trace(u)["turns"],[])
        self.mock.override.clear()
        s=self.send(u,s,"what is the model about")
        initial=s["revision"]
        self.mock.override["natural_intent",FOLLOWUP]=f"feedback_positive:{ATTR}"
        self.mock.override["natural_intent_review",FOLLOWUP]=f"feedback_positive:{ATTR}"
        s=self.send(u,s,FOLLOWUP,expect=False)
        self.assertEqual(s["revision"],initial)
        self.assertFalse(any(o["kind"]=="positive" for t in self.trace(u)["turns"] for o in t["observations"]))

    def test_indirect_requests_review_first_and_tamper_detection(self):
        u,s=self.to_screenshot()
        r=self.send(u,s,"tell me more about their contributions",endpoint="interpret")
        self.assertEqual(s["revision"],r["revision"])
        self.assertEqual(len(self.trace(u)["turns"]),10)
        c=self.c.post(u+"/turn",json={"revision":s["revision"],"index":r["index"],"confirm":True})
        self.assertEqual(c.status_code,200,c.text)
        t=self.trace(u)
        self.assertEqual(t["turns"][10]["move"]["kind"],"ask")
        for fault in ("classification","record_position","context","canonical_route"):
            bad=copy.deepcopy(t)
            records=bad["grounding_records"]
            route=[x for x in records if x.get("source")==MAPPING_SOURCE][-1]
            a,b=route["intent_records"]
            if fault=="classification": records[a]["output"]["intent"]=f"statement:{TOPIC}"
            elif fault=="record_position": route["intent_records"]=[a,a]
            elif fault=="context": records[b]["input"]["user_text"]="different question"
            else: route["raw_route_output"]["selection"]="guidance"
            self.assertFalse(verify_natural(bad)["verified"],fault)

    def test_navigation_resolution_and_unsupported_question(self):
        u,s=self.begin()
        s=self.send(u,s,"what can you help me with?",expect=False)
        self.assertEqual(s["revision"],0)
        s=self.send(u,s,"i mean the model itself")
        t=self.trace(u)
        self.assertEqual(t["turns"][0]["move"]["topic"],TOPIC)
        self.assertIn("i mean the model itself",t["replay_manifest"]["resolved_requests"]["1"])
        rev=s["revision"]
        s=self.send(u,s,"what is the correlation between the measurements?",expect=False)
        self.assertEqual(s["revision"],rev)
        s=self.send(u,s,"i like potatoes",expect=False)
        self.assertEqual(s["revision"],rev)
        self.trace(u)

    def test_all_dependencies_on_new_default_and_four_profiles(self):
        for profile in previous.PROFILES:
            with self.subTest(profile=profile):
                u,s=self.begin(profile=profile)
                s=self.send(u,s,"what is the model about")
                s=self.send(u,s,"yes")
                s=self.send(u,s,"Could you explain it again?")
                s=self.send(u,s,"No.")
                s=self.send(u,s,"Please explain the model once more.")
                s=self.send(u,s,"Yes, I understand.")
                s=self.send(u,s,"The model predicts whether a machine should receive an inspection flag.")
                t=self.trace(u)
                self.assertEqual(previous.FeedbackTests.independent_eum(self,t),previous.BASE | previous.PROFILES[profile])

    def test_paraphrased_feedback_request_and_explicit_closure(self):
        u,s=self.begin()
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,"the explanation is clear enough now.")
        t=self.trace(u)
        self.assertEqual(t["turns"][4]["observations"],[{"kind":"positive","topic":TOPIC,"time":5}])
        s=self.send(u,s,"could you explain it again?")
        rev=s["revision"]
        s=self.send(u,s,"i cannot follow the explanation.")
        t=self.trace(u)
        self.assertEqual(t["turns"][rev]["observations"],[{"kind":"negative","topic":TOPIC,"time":rev+1}])
        s=self.send(u,s,"yes, but which features influence its predictions?")
        t=self.trace(u)
        self.assertEqual([o["kind"] for o in t["turns"][-4]["observations"]],["request"])
        rev=s["revision"]
        s=self.send(u,s,"close the model overview topic")
        t=self.trace(u)
        self.assertEqual((t["turns"][rev]["move"]["kind"],t["turns"][rev]["move"]["topic"]),("close",TOPIC))

    def test_granular_iris_semantic_topic_not_generic_topic(self):
        u,s=self.begin(scenario="iris_granular",version=1)
        topic="attribution_contributions"
        for purpose in ("natural_intent","natural_intent_review"):
            self.mock.override[purpose,FIRST]=f"request:{topic}"
            self.mock.override[purpose,"which feature contributed more"]=f"request:{topic}"
        s=self.send(u,s,FIRST)
        t=self.trace(u)
        self.assertEqual(t["turns"][0]["move"]["topic"],topic)
        rev=s["revision"]
        s=self.send(u,s,"which feature contributed more")
        newer=self.trace(u)
        self.assertEqual([x["move"]["kind"] for x in newer["turns"][rev:]],["ask","present","check"])
        self.assertTrue(all(x["move"]["topic"]==topic for x in newer["turns"][rev:]))
        self.assertEqual(t["replay_manifest"]["operation_evidence"],newer["replay_manifest"]["operation_evidence"])
        self.assertEqual(newer["turns"][rev]["observations"],[{"kind":"request","topic":topic,"time":rev+1}])

    def test_mapping_is_independent_of_option_order(self):
        u,s=self.to_screenshot()
        s=self.send(u,s,FOLLOWUP)
        t=self.trace(u)
        route=[r for r in t["grounding_records"] if r.get("source")==MAPPING_SOURCE][-1]
        a,b=[t["grounding_records"][i]["output"] for i in route["intent_records"]]
        p=copy.deepcopy(route["input"])
        for options in (p["options"],list(reversed(p["options"]))):
            p["options"]=options
            chosen=decide_route(p,a,b)["selection"]
            self.assertTrue(chosen.startswith("move_"))
            move=options[int(chosen.split("_")[1])]
            self.assertEqual((move["kind"],move["topic"]),("ask",ATTR))
        p["options"]=[o for o in p["options"] if not (o["kind"]=="ask" and o["topic"]==ATTR)]
        self.assertEqual(decide_route(p,a,b)["selection"],"ambiguous")

    def test_natural_text_advanced_strategy_and_dependency_matrix(self):
        for condition in ("full","eum","quality","fixed","manuscript"):
            for profile in previous.PROFILES:
                with self.subTest(condition=condition,profile=profile):
                    u,s=self.begin(condition=condition,profile=profile)
                    s=self.send(u,s,"what is the model about")
                    self.assertEqual(s["revision"],4)
                    s=self.send(u,s,"yes")
                    t=self.trace(u)
                    self.assertEqual(t["turns"][0]["move"]["topic"],TOPIC)
                    self.assertEqual(t["turns"][4]["observations"],[{"kind":"positive","topic":TOPIC,"time":5}])
                    self.assertEqual(t["observation_model"],profile)
                    self.assertEqual(t["condition"],"completeness" if condition=="manuscript" else condition)

    def test_invalid_guidance_fails_without_advance(self):
        u,s=self.begin()
        self.mock.reject_clarification=True
        r=self.c.post(u+"/message",json={"revision":0,"text":"what can you help me with?"})
        self.assertEqual(r.status_code,422,r.text)
        self.assertEqual(self.trace(u)["turns"],[])

if __name__=="__main__":
    unittest.main()
