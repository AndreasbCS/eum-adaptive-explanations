"""Focused assessment, interruption, EUM updates and offline replay."""
import json
import unittest
from fractions import Fraction as F
from importlib.util import find_spec

from adaptive_explanations.strategies.natural_assessment import POLICY as NATURAL
from adaptive_explanations.strategies.controlled_assessment import POLICY as CONTROLLED
from adaptive_explanations.xai.model_metadata import TOPIC
from .test_natural_intent import IntentMock, FIRST, FOLLOWUP
from . import test_interactive_topic_strategy as previous

ATTR = "attribution"
STATEMENT = "Both temperature and vibration contribute positively."


class FocusMock(IntentMock):
    def __init__(self):
        super().__init__()
        for purpose in ("natural_intent", "natural_intent_review"):
            self.override[purpose, STATEMENT.casefold()] = f"statement:{ATTR}"

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        if p["purpose"] == "natural_observation" and p["history"][-1]["utterance"] == STATEMENT:
            self.calls.append(p)
            return self.reply(kw, {"observation": "demonstrate"})
        if p["purpose"] == "natural_present" and "[Explainer scheduling instruction:" in p["request"]:
            attrs = [(i,f) for i,f in p["facts"].items()
                     if f["operation"] == "local_attribution" and "contribution" in f["fact"]]
            if attrs:
                self.calls.append(p)
                text = "Relative to the reference, " + "; ".join(
                    f"{f['key']}: {f['readable_values']['contribution_percentage_points']:+.1f} percentage points"
                    for i,f in attrs) + "."
                return self.reply(kw, {"candidates": [{"text": text, "evidence_ids": [i for i,f in attrs]}]})
        return super().parse(**kw)


@unittest.skipUnless(all(find_spec(x) for x in ("fastapi", "httpx", "sklearn")), "Web dependencies unavailable")
class FocusedAssessmentTests(unittest.TestCase):
    # Reuse HTTP helpers, not the historical policy test cases.
    choose = previous.SharedTopicPolicyTests.choose
    send = previous.SharedTopicPolicyTests.send
    trace = previous.SharedTopicPolicyTests.trace
    last = previous.SharedTopicPolicyTests.last

    def setUp(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        self.mock=FocusMock()
        self.c=self.enterContext(TestClient(create_app(model="mock-pinned",client=self.mock)))

    def begin(self, natural, **kw):
        r=self.c.post("/sessions",json={"natural_conversation":natural,"use_openai":natural,
            "natural_policy_version":14,"controlled_policy_version":6,"interactive_metadata":True,
            "scenario_id":"synthetic_machine","scenario_version":1, **kw})
        self.assertEqual(r.status_code,200,r.text)
        s=r.json()
        self.assertEqual(s["interface_policy"],NATURAL if natural else CONTROLLED)
        return "/sessions/"+s["session_id"],s

    def negative_positive(self,natural):
        u,s=self.begin(natural)
        s=self.send(u,s,FIRST) if natural else self.choose(u,s,"open",ATTR)
        first=self.last(u,"check",ATTR)["turns"][-1]["move"]["utterance"]
        s=self.send(u,s,"no") if natural else self.choose(u,s,"answer",ATTR,"Neither")
        self.last(u,"check",ATTR)
        s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",ATTR,"Both")
        t=self.last(u,"clarify",ATTR)
        self.assertIn("your own words",t["turns"][-1]["move"]["utterance"])
        self.assertEqual(F(t["turns"][-1]["strengths"]["U:"+ATTR]),F(".616"))
        self.assertFalse(any(o["kind"]=="demonstrate" for turn in t["turns"] for o in turn["observations"]))
        return u,s,first

    def test_demonstration_then_distinct_check_both_modes(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s,first=self.negative_positive(natural)
                s=self.send(u,s,STATEMENT) if natural else self.choose(u,s,"assert",ATTR)
                t=self.last(u,"check",ATTR)
                self.assertEqual(F(t["turns"][-1]["strengths"]["U:"+ATTR]),F(".7312"))
                self.assertNotEqual(t["turns"][-1]["move"]["utterance"],first)
                self.assertEqual(t["turns"][-2]["move"]["kind"],"assert")
                self.assertEqual([o["kind"] for o in t["turns"][-2]["observations"]],["demonstrate"])
                self.assertEqual(sum(turn["move"]["operation"]=="local_attribution" for turn in t["turns"]),1)
                s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",ATTR,"+0.375")
                t=self.last(u,"clarify",ATTR)
                self.assertEqual(F(t["turns"][-1]["strengths"]["U:"+ATTR]),F(".89248"))
                self.assertIn("reached the threshold",t["turns"][-1]["move"]["utterance"])
                self.trace(u)

    def test_ask_interrupts_demonstration_and_is_answered_both_modes(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s,first=self.negative_positive(natural)
                rev=s["revision"]
                s=self.send(u,s,FOLLOWUP) if natural else self.choose(u,s,"ask",ATTR)
                t=self.trace(u)
                self.assertEqual([z["move"]["kind"] for z in t["turns"][rev:]],["ask","present","check"])
                self.assertTrue(all(z["move"]["topic"]==ATTR for z in t["turns"][rev:]))
                self.assertEqual([o["kind"] for o in t["turns"][rev]["observations"]],["request"])
                self.assertNotEqual(t["turns"][-1]["move"]["utterance"],first)
                self.assertEqual(sum(z["move"]["operation"]=="local_attribution" for z in t["turns"]),1)

    def test_open_interrupts_check_and_resumes_it_both_modes(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s,first=self.negative_positive(natural)
                s=self.send(u,s,STATEMENT) if natural else self.choose(u,s,"assert",ATTR)
                prior=self.last(u,"check",ATTR)["turns"][-1]["move"]
                rev=s["revision"]
                s=self.send(u,s,"what is the model about") if natural else self.choose(u,s,"open",TOPIC)
                t=self.last(u,"check",TOPIC)
                self.assertEqual([z["move"]["kind"] for z in t["turns"][rev:] if z["move"]["kind"]!="compute"],["open","present","check"])
                self.assertEqual(sum(z["move"]["operation"]=="model_metadata" for z in t["turns"]),1)
                s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",TOPIC,"Yes")
                t=self.last(u,"check",ATTR)
                self.assertEqual(t["turns"][-1]["move"],prior)
                self.assertEqual(t["turns"][-2]["move"]["kind"],"close")
                self.assertEqual(t["turns"][-2]["move"]["topic"],TOPIC)
                s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",ATTR,"+0.375")
                t=self.trace(u)
                self.assertEqual(F(t["turns"][-1]["strengths"]["U:"+ATTR]),F(".89248"))

    def test_open_interrupts_demonstration_and_resumes_it_both_modes(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s,_=self.negative_positive(natural)
                prior=self.last(u,"clarify",ATTR)["turns"][-1]["move"]
                s=self.send(u,s,"what is the model about") if natural else self.choose(u,s,"open",TOPIC)
                self.last(u,"check",TOPIC)
                s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",TOPIC,"Yes")
                t=self.last(u,"clarify",ATTR)
                self.assertEqual(t["turns"][-1]["move"],prior)
                self.assertEqual(t["turns"][-2]["move"]["kind"],"close")
                self.assertEqual(t["turns"][-2]["move"]["topic"],TOPIC)
                s=self.send(u,s,STATEMENT) if natural else self.choose(u,s,"assert",ATTR)
                self.last(u,"check",ATTR)
                self.trace(u)

    def test_exhaustion_does_not_repeat_positive_checks_or_demonstrations(self):
        for natural in (False,True):
            with self.subTest(natural=natural):
                u,s=self.begin(natural,observation_model="minimal")
                s=self.send(u,s,FIRST) if natural else self.choose(u,s,"open",ATTR)
                s=self.send(u,s,"no") if natural else self.choose(u,s,"answer",ATTR,"Neither")
                s=self.send(u,s,"yes") if natural else self.choose(u,s,"answer",ATTR,"Both")
                self.last(u,"clarify",ATTR)
                s=self.send(u,s,STATEMENT) if natural else self.choose(u,s,"assert",ATTR)
                for _ in range(5):
                    t=self.trace(u,False)
                    last=t["turns"][-1]["move"]
                    if last["kind"]!="check":
                        break
                    s=(self.send(u,s,"yes") if natural else self.choose(
                        u,s,"answer",ATTR,"+0.375" if "What is the temperature" in last["utterance"] else "Yes"))
                t=self.last(u,"clarify",ATTR)
                self.assertIn("no further distinct assessment",t["turns"][-1]["move"]["utterance"])
                checks=[z["move"]["utterance"] for z in t["turns"] if z["move"]["kind"]=="check"]
                self.assertEqual(len(checks),len(set(checks))+1) # one negative retry only
                self.assertEqual(sum(o["kind"]=="demonstrate" for z in t["turns"] for o in z["observations"]),1)
                self.assertLess(F(t["turns"][-1]["strengths"]["U:"+ATTR]),F(".8"))
                self.trace(u)

    def test_supplemental_controlled_overview_check(self):
        u,s=self.begin(False)
        s=self.choose(u,s,"open",TOPIC)
        s=self.choose(u,s,"answer",TOPIC,"No")
        s=self.choose(u,s,"answer",TOPIC,"Yes")
        self.last(u,"clarify",TOPIC)
        s=self.choose(u,s,"assert",TOPIC)
        check=self.last(u,"check",TOPIC)["turns"][-1]["move"]["utterance"]
        self.assertTrue(check.startswith("Is it clear"))
        s=self.choose(u,s,"answer",TOPIC,"Yes")
        self.assertEqual(F(self.trace(u)["turns"][-1]["strengths"]["U:"+TOPIC]),F(".89248"))


if __name__=="__main__":
    unittest.main()
