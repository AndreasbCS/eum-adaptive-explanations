"""Both interactive realizations; real protocol and EUM, mocked LLM only."""
import copy
import json
import unittest
from fractions import Fraction
from importlib.util import find_spec

from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V12_VERIFIER_SHA256
from adaptive_explanations.strategies.natural_adaptive import POLICY as NATURAL
from adaptive_explanations.strategies.controlled_adaptive import POLICY as CONTROLLED
from adaptive_explanations.xai.model_metadata import TOPIC, OP
from .test_natural_intent import IntentMock, FIRST

ATTR = "attribution"
CF = "counterfactual"


class ProgressMock(IntentMock):
    def __init__(self):
        super().__init__()
        self.repeat = False

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        if p["purpose"] == "natural_present" and "[Explainer scheduling instruction:" in p["request"]:
            self.calls.append(p)
            cards = p["facts"]
            last_answer = next((z for z in reversed(p["history"])
                                if z["kind"] == "answer"), {})
            key = "purpose" if self.repeat or last_answer.get("utterance") == "no" else "classes"
            i, card = next((i,f) for i,f in cards.items() if f["operation"] == OP and f["key"] == key)
            text = card["fact"]["text"]
            if not self.repeat and key == "purpose":
                text = "Put differently: " + text
            return self.reply(kw, {"candidates": [{"text": text, "evidence_ids": [i]}]})
        return super().parse(**kw)


@unittest.skipUnless(all(find_spec(x) for x in ("fastapi", "httpx", "sklearn")), "Web dependencies unavailable")
class SharedTopicPolicyTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        self.mock = ProgressMock()
        self.c = self.enterContext(TestClient(create_app(model="mock-pinned", client=self.mock)))

    def begin(self, natural=False, **kw):
        r = self.c.post("/sessions", json={"natural_conversation": natural,
                        "use_openai": natural, "natural_policy_version":13,
                        "controlled_policy_version":5, "interactive_metadata":True,
                        "scenario_id":"synthetic_machine","scenario_version":1, **kw})
        self.assertEqual(r.status_code,200,r.text)
        s = r.json()
        self.assertEqual(s["interface_policy"], NATURAL if natural else CONTROLLED)
        return "/sessions/" + s["session_id"], s

    def choose(self,u,s,kind,topic,phrase=""):
        o = next(o for o in s["options"] if o["kind"] == kind and o["topic"] == topic
                 and phrase in o["label"])
        r = self.c.post(u+"/turn",json={"revision":s["revision"],"index":o["index"]})
        self.assertEqual(r.status_code,200,r.text)
        return r.json()

    def send(self,u,s,text):
        r=self.c.post(u+"/message",json={"revision":s["revision"],"text":text})
        self.assertEqual(r.status_code,200,r.text)
        self.assertTrue(r.json()["accepted"],r.json())
        return r.json()["state"]

    def trace(self,u,verify=True):
        t=self.c.get(u+"/trace").json()
        if verify:
            v=self.c.post("/replay/verify",json={"trace":t}).json()
            self.assertTrue(v["verified"],v)
            self.assertTrue(v["formal_audit"])
            self.assertEqual(v["api_calls_made"],0)
        return t

    def last(self,u,kind,topic):
        t=self.trace(u,False)
        self.assertEqual((t["turns"][-1]["move"]["kind"],t["turns"][-1]["move"]["topic"]),(kind,topic))
        return t

    def test_controlled_threshold_repair_and_new_assessment(self):
        u,s=self.begin()
        s=self.choose(u,s,"open",ATTR)
        first=self.last(u,"check",ATTR)["turns"][-1]["move"]["utterance"]
        s=self.choose(u,s,"answer",ATTR,"Neither")
        t=self.last(u,"check",ATTR)
        self.assertEqual(t["turns"][-1]["move"]["utterance"],first)
        self.assertEqual(t["turns"][-2]["move"]["kind"],"present")
        s=self.choose(u,s,"answer",ATTR,"Both")
        t=self.last(u,"check",ATTR)
        self.assertLess(Fraction(t["turns"][-1]["strengths"]["U:"+ATTR]),Fraction(".8"))
        self.assertNotEqual(t["turns"][-1]["move"]["utterance"],first)
        self.assertIn(["obs:positive:attribution:8", "obs:negative:attribution:5"],
                      t["turns"][-1]["attacks"])
        s=self.choose(u,s,"answer",ATTR,"+0.375")
        t=self.last(u,"clarify",ATTR)
        self.assertGreaterEqual(Fraction(t["turns"][-1]["strengths"]["U:"+ATTR]),Fraction(".8"))
        self.assertIn("suggest exploring",t["turns"][-1]["move"]["utterance"])
        self.trace(u)

    def test_natural_threshold_repair_then_new_fact(self):
        u,s=self.begin(True)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,"no")
        t=self.last(u,"check",TOPIC)
        self.assertEqual(t["turns"][-2]["move"]["kind"],"present")
        self.assertTrue(t["turns"][-2]["move"]["utterance"].startswith("Put differently:"))
        s=self.send(u,s,"yes")
        t=self.last(u,"check",TOPIC)
        self.assertEqual(Fraction(t["turns"][-1]["strengths"]["U:"+TOPIC]),Fraction(".616"))
        self.assertNotEqual(t["turns"][-2]["move"]["evidence"],t["turns"][2]["move"]["evidence"])
        self.assertTrue(any("scheduling instruction" in p.get("request","") for p in self.mock.calls))
        s=self.send(u,s,"yes")
        t=self.last(u,"clarify",TOPIC)
        self.assertGreaterEqual(Fraction(t["turns"][-1]["strengths"]["U:"+TOPIC]),Fraction(".8"))
        self.trace(u)

    def test_duplicate_natural_remedy_does_not_create_new_check(self):
        self.mock.repeat=True
        u,s=self.begin(True)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,"no")
        t=self.last(u,"clarify",TOPIC)
        self.assertEqual(sum(turn["move"]["kind"]=="check" for turn in t["turns"]),1)
        self.assertNotIn("reached the threshold",t["turns"][-1]["move"]["utterance"])
        self.trace(u)

    def test_natural_switch_and_resume_unanswered_assessment(self):
        u,s=self.begin(True)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,FIRST)
        self.last(u,"check",ATTR)
        s=self.send(u,s,"yes")
        t=self.last(u,"check",TOPIC)
        self.assertEqual(t["turns"][-2]["move"]["kind"],"close")
        self.assertEqual(t["turns"][-2]["move"]["topic"],ATTR)
        s=self.send(u,s,"yes")
        t=self.last(u,"clarify",TOPIC)
        self.assertIn("Model counterfactual",t["turns"][-1]["move"]["utterance"])
        self.trace(u)

    def test_controlled_highest_need_not_topic_order(self):
        u,s=self.begin()
        s=self.choose(u,s,"open",CF)
        s=self.choose(u,s,"ask",CF)  # second RN, stronger need than attribution
        s=self.choose(u,s,"open",ATTR)
        s=self.choose(u,s,"open",TOPIC)
        s=self.choose(u,s,"answer",TOPIC,"Yes")
        t=self.last(u,"check",CF)
        before=t["turns"][-2]["strengths"]
        self.assertGreater(Fraction(before["N:"+CF]),Fraction(before["N:"+ATTR]))
        self.trace(u)

    def test_explicit_close_never_auto_reopens_or_suggests(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s=self.begin(natural)
                s=self.choose(u,s,"open",TOPIC) if not natural else self.send(u,s,"what is the model about")
                s=self.choose(u,s,"open",ATTR) if not natural else self.send(u,s,FIRST)
                s=self.choose(u,s,"close",TOPIC)
                self.last(u,"check",ATTR)
                s=self.choose(u,s,"answer",ATTR,"Both") if not natural else self.send(u,s,"yes")
                t=self.last(u,"clarify",ATTR)
                self.assertIn("Model counterfactual",t["turns"][-1]["move"]["utterance"])
                self.assertNotIn("Model overview",t["turns"][-1]["move"]["utterance"])
                self.trace(u)

    def test_controlled_exhaustion_stops_without_false_threshold(self):
        u,s=self.begin()
        s=self.choose(u,s,"open",TOPIC)
        s=self.choose(u,s,"answer",TOPIC,"No")
        s=self.choose(u,s,"answer",TOPIC,"Yes")
        t=self.last(u,"clarify",TOPIC)
        self.assertEqual(Fraction(t["turns"][-1]["strengths"]["U:"+TOPIC]),Fraction(".616"))
        self.assertEqual(sum(turn["move"]["kind"]=="check" for turn in t["turns"]),2)
        self.assertNotIn("reached the threshold",t["turns"][-1]["move"]["utterance"])
        self.trace(u)

    def test_controlled_complete_and_without_metadata(self):
        u,s=self.begin(interactive_metadata=False)
        s=self.choose(u,s,"open",ATTR)
        s=self.choose(u,s,"answer",ATTR,"Both")
        s=self.choose(u,s,"open",CF)
        s=self.choose(u,s,"answer",CF,"changes to 0")
        self.assertEqual(s["status"],"success")
        t=self.trace(u)
        self.assertEqual(t["replay_manifest"]["version"],6)
        self.assertNotIn("interaction_profile",t["replay_manifest"])

    def test_source_pins_and_tampered_suggestion(self):
        self.assertEqual(source_fingerprint("natural_conversation_v12")["conversational_replay.py"],V12_VERIFIER_SHA256)
        u,s=self.begin(True)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,"yes")
        t=self.trace(u)
        bad=copy.deepcopy(t)
        batch=bad["replay_manifest"]["candidate_batches"][-1]
        batch["candidates"][0]["move"]["utterance"]="Choose another topic."
        self.assertFalse(verify_natural(bad)["verified"])

    def test_iris_granular_switch_and_cached_attribution(self):
        for purpose in ("natural_intent", "natural_intent_review"):
            self.mock.override[purpose,FIRST]="request:attribution_contributions"
        u,s=self.begin(True,scenario_id="iris_granular",scenario_version=1)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,FIRST)
        s=self.send(u,s,"yes")
        self.last(u,"check",TOPIC)
        s=self.send(u,s,"yes")
        self.trace(u)
        u,s=self.begin(scenario_id="iris_granular",scenario_version=1)
        s=self.choose(u,s,"open","attribution_reference")
        s=self.choose(u,s,"open","attribution_contributions")
        s=self.choose(u,s,"answer","attribution_contributions","Yes")
        self.last(u,"check","attribution_reference")
        s=self.choose(u,s,"answer","attribution_reference","Yes")
        t=self.trace(u)
        self.assertEqual(sum(turn["move"]["operation"]=="local_attribution" for turn in t["turns"]),1)

    def test_all_advanced_profiles_and_conditions_both_modes(self):
        for natural in (False,True):
            for condition in ("full","fixed","quality","eum","manuscript"):
                for profile in ("pen_nep","pen","nep","minimal"):
                    with self.subTest(natural=natural,condition=condition,profile=profile):
                        u,s=self.begin(natural,condition=condition,observation_model=profile)
                        s=self.send(u,s,"what is the model about") if natural else self.choose(u,s,"open",TOPIC)
                        s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",TOPIC,"Yes")
                        t=self.last(u,"clarify",TOPIC)
                        self.assertEqual(t["observation_model"],profile)
                        self.trace(u)
