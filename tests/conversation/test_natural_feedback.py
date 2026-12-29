"""Reproduce the reported lost ANSWER, and independently check all eight edges.

Structured mocks deliberately misroute yes in the old router. No live API.
"""
import copy
import json
from fractions import Fraction as F
from math import prod
from types import SimpleNamespace
import unittest
from importlib.util import find_spec

from adaptive_explanations.language.feedback import POLICY, LOCAL_SOURCE, explicit_feedback
from adaptive_explanations.replay.natural import verify_natural, source_fingerprint, V10_VERIFIER_SHA256
from adaptive_explanations.xai.model_metadata import TOPIC, OP
from .test_natural_guidance import GuidanceMock

PROFILES = {"pen_nep": {"PEN", "NEP"}, "minimal": set(),
            "pen": {"PEN"}, "nep": {"NEP"}}
BASE = {"KU", "UN", "RN", "PU", "NU", "DK"}
ATTACK = {"UN", "NU", "PEN", "NEP"}


class FeedbackMock(GuidanceMock):
    def reply(self, kw, out):
        return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(out),
                               model="mock-pinned", id=f"mock-{len(self.calls)}")

    def parse(self, **kw):
        p = json.loads(kw["input"][1]["content"])
        purpose = p["purpose"]
        if purpose == "natural_present":
            self.calls.append(p)
            cards = p["facts"]
            if "features influence" not in p["request"].casefold() and any(f["operation"] == OP and f["key"] == "purpose" for f in cards.values()):
                i, card = next((i,f) for i,f in cards.items() if f["operation"] == OP and f["key"] == "purpose")
                text = card["fact"]["text"]
            else:
                i, card = next((i,f) for i,f in cards.items()
                               if f["operation"] == "local_attribution" and "contribution" in f["fact"])
                text = f"The contribution is {card['fact']['contribution']} relative to the reference."
            return self.reply(kw, {"candidates": [{"text": text, "evidence_ids": [i]}]})
        if purpose == "natural_move":
            raw = p["user_text"].casefold()
            if raw in {"yes", "yes!", "no"}:
                self.calls.append(p)
                # Reproduce the original schema-valid yet semantically wrong
                # guidance route even when a legal ANSWER is available.
                topics = p["guidance_topics"]
                return self.reply(kw, {"selection": "guidance", "reason": "incorrect routing",
                                      "clarification": "Which topic next?",
                                      "topic_ids": [t["id"] for t in topics]})
            if raw.startswith("the model predicts whether") or raw.startswith("the model predicts the species"):
                kind, phrase = "assert", None
            elif raw == "the explanation is clear enough now.":
                kind, phrase = "answer", "Yes"
            elif raw == "i cannot follow the explanation.":
                kind, phrase = "answer", "No"
            elif raw.startswith("yes, but which features"):
                kind, phrase = "open", None
            else:
                return super().parse(**kw)
            self.calls.append(p)
            topic = "attribution" if kind == "open" else TOPIC
            idx = next(i for i, o in enumerate(p["options"])
                       if o["topic"] == topic and o["kind"] == kind and
                       (phrase is None or o["utterance"] == phrase))
            return self.reply(kw, {"selection": f"move_{idx}", "reason": "contextual mock",
                                  "clarification": "", "topic_ids": []})
        if purpose == "natural_observation":
            self.calls.append(p)
            raw = p["history"][-1]["utterance"].casefold()
            tag = ("demonstrate" if raw.startswith("the model predicts") else
                   "positive" if raw == "the explanation is clear enough now." else
                   "negative" if raw == "i cannot follow the explanation." else "none")
            return self.reply(kw, {"observation": tag})
        return super().parse(**kw)


@unittest.skipUnless(all(find_spec(x) for x in ("fastapi", "httpx", "sklearn")), "Web dependencies unavailable")
class FeedbackTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        self.mock = FeedbackMock()
        self.c = self.enterContext(TestClient(create_app(model="mock-pinned", client=self.mock)))

    def begin(self, scenario="synthetic_machine", version=1, **kwargs):
        kwargs.setdefault("natural_policy_version", 11)
        r = self.c.post("/sessions", json={"use_openai":True, "natural_conversation":True,
                                           "scenario_id":scenario, "scenario_version":version, **kwargs})
        self.assertEqual(r.status_code, 200, r.text)
        s = r.json()
        self.assertEqual(s["interface_policy"], "natural_conversation_v10" if kwargs.get("natural_policy_version") == 10 else POLICY)
        return "/sessions/" + s["session_id"], s

    def send(self, u, s, text, expect=True, endpoint="message"):
        r = self.c.post(u + "/" + endpoint, json={"revision":s["revision"], "text":text})
        self.assertEqual(r.status_code, 200, r.text)
        out = r.json()
        if endpoint == "message":
            self.assertEqual(out["accepted"], expect, out)
            return out["state"]
        return out

    def trace(self, u, verify=True):
        r = self.c.get(u + "/trace")
        self.assertEqual(r.status_code, 200, r.text)
        tr = r.json()
        if verify:
            result = self.c.post("/replay/verify", json={"trace":tr})
            self.assertEqual(result.status_code, 200, result.text)
            self.assertTrue(result.json()["verified"], result.json())
            self.assertTrue(result.json()["formal_audit"])
        return tr

    def answer_turn(self, tr, prior_revision, kind=None):
        turn = tr["turns"][prior_revision]
        self.assertEqual(turn["move"]["agent"], "ua")
        self.assertEqual(turn["move"]["kind"], "answer")
        self.assertEqual(tr["turns"][prior_revision-1]["move"]["kind"], "check")
        self.assertEqual(turn["move"]["topic"], tr["turns"][prior_revision-1]["move"]["topic"])
        expected = [] if kind is None else [{"time":prior_revision+1, "topic":turn["move"]["topic"], "kind":kind}]
        self.assertEqual(turn["observations"], expected)
        return turn

    def independent_eum(self, tr):
        """Derive exact induced relation sets from the formal typed observations,
        independent of EUM.dependency_edges and the implementation of DF-QuAD."""
        g, profile = tr["global"], tr["observation_model"]
        active = set(g["know"].values()) | set(g["und"].values()) | set(g["need"].values())
        keyed = {(o["kind"],o["topic"],o["time"]):o["argument"] for o in g["obs"]}
        seen_obs = []
        witnessed = set()
        K = set()
        for state in [tr["initial"], *tr["turns"]]:
            for o in state.get("observations", []):
                key = (o["kind"],o["topic"],o["time"])
                seen_obs.append(key)
                active.add(keyed[key])
            edges = {d:set() for d in BASE | {"PEN", "NEP"}}
            for c in g["topics"]:
                edges["KU"].add((g["know"][c],g["und"][c]))
                edges["UN"].add((g["und"][c],g["need"][c]))
            for k,c,t in seen_obs:
                d, dest = {"request":("RN","need"), "positive":("PU","und"),
                           "negative":("NU","und"), "demonstrate":("DK","know")}[k]
                edges[d].add((keyed[k,c,t],g[dest][c]))
                for l,b,u in seen_obs:
                    if b == c and u < t:
                        if k == "positive" and l == "negative": edges["PEN"].add((keyed[k,c,t],keyed[l,b,u]))
                        if k == "negative" and l == "positive": edges["NEP"].add((keyed[k,c,t],keyed[l,b,u]))
            enabled = BASE | PROFILES[profile]
            attack = set().union(*(edges[d] for d in enabled & ATTACK))
            support = set().union(*(edges[d] for d in enabled - ATTACK))
            self.assertEqual(set(state["active"]), active)
            self.assertEqual(set(map(tuple,state["attacks"])), attack)
            self.assertEqual(set(map(tuple,state["supports"])), support)
            self.assertEqual(state["base"], {a:g["base"][a] for a in active})
            for d in enabled:
                if edges[d]: witnessed.add(d)
            # Direct independent recursive evaluation and exact check.
            cache = {}
            def strength(a):
                if a not in cache:
                    w = F(state["base"][a])
                    agg = prod(1-strength(x) for x,y in attack if y == a) - prod(1-strength(x) for x,y in support if y == a)
                    cache[a] = w + ((1-w) if agg >= 0 else w)*agg
                return cache[a]
            self.assertEqual({a:strength(a) for a in active}, {a:F(v) for a,v in state["strengths"].items()})
            if state.get("move",{}).get("kind") == "compute":
                K |= set(tr["result_function"][state["move"]["operation"]])
            self.assertEqual(set(state["evidence"]), K)
        return witnessed

    def test_screenshot_reproduction_and_local_answer(self):
        u, s = self.begin(natural_policy_version=10)
        s = self.send(u,s,"what is the model about")
        self.assertEqual(s["revision"],4)
        s = self.send(u,s,"yes",expect=False)
        self.assertEqual(s["revision"],4)
        old = self.trace(u)
        self.assertEqual(F(old["turns"][-1]["strengths"]["U:model_overview"]), F(".52"))
        self.assertEqual(source_fingerprint("natural_conversation_v10")["conversational_replay.py"], V10_VERIFIER_SHA256)

        u,s = self.begin()
        s = self.send(u,s,"what is the model about")
        self.assertEqual(s["revision"],4)
        n = len(self.mock.calls)
        s = self.send(u,s,"yes")
        tr = self.trace(u)
        self.assertEqual(len(self.mock.calls),n, "No model call for unambiguous feedback")
        self.assertEqual(tr["replay_manifest"]["routing_exchanges"],[])
        turn = self.answer_turn(tr,4,"positive")
        self.assertEqual(F(turn["strengths"]["U:model_overview"]),F(".808"))
        self.assertEqual(F(turn["strengths"]["N:model_overview"]),F(".496"))
        self.assertTrue(any("positive evidence" in m["text"] for m in s["messages"]))
        self.assertEqual(tr["replay_manifest"]["version"],15)
        local = next(r for r in tr["grounding_records"] if r.get("source") == LOCAL_SOURCE)
        self.assertIsNone(local["response_id"])
        self.assertEqual(F(tr["turns"][3]["strengths"]["U:model_overview"]),F(".52"))
        self.independent_eum(tr)
        for key,value in (("source","fake"),("raw_route_output",{"selection":"guidance"})):
            bad=copy.deepcopy(tr)
            entry=next(r for r in bad["grounding_records"] if r.get("source") == LOCAL_SOURCE)
            entry[key]=value
            self.assertFalse(verify_natural(bad)["verified"])

    def test_all_eight_active_dependencies_and_ablations(self):
        for profile in PROFILES:
            with self.subTest(profile=profile):
                u,s = self.begin(observation_model=profile)
                s = self.send(u,s,"what is the model about")
                p = s["revision"]
                s = self.send(u,s,"yes")
                # A new explicit question after reaching the threshold must
                # receive a fresh assessment opportunity.
                s = self.send(u,s,"Could you explain it again?")
                tr = self.trace(u,verify=False)
                self.assertEqual(tr["turns"][-1]["move"]["kind"],"check")
                n = s["revision"]
                s = self.send(u,s,"No.")
                # Ask again after the second check; re-evaluation is per
                # explicit request even when automatic retry cap was reached.
                s = self.send(u,s,"Please explain the model once more.")
                pos = s["revision"]
                s = self.send(u,s,"Yes, I understand.")
                s = self.send(u,s,"The model predicts whether a machine should receive an inspection flag.")
                tr = self.trace(u)
                a = self.answer_turn(tr,p,"positive")
                b = self.answer_turn(tr,n,"negative")
                z = self.answer_turn(tr,pos,"positive")
                self.assertEqual(F(a["strengths"]["U:model_overview"]), F(".808"))
                self.assertEqual(F(b["strengths"]["U:model_overview"]), F(".1888") if "NEP" in PROFILES[profile] else F(".328"))
                self.assertEqual(self.independent_eum(tr), BASE | PROFILES[profile])
                self.assertTrue(any(o["kind"]=="demonstrate" for v in tr["turns"] for o in v["observations"]))
                if profile == "pen_nep":
                    self.assertEqual(F(z["strengths"]["U:model_overview"]), F(".703552"))
                self.assertEqual(sum(m["move"]["operation"] == OP for m in tr["turns"]),1)

    def test_negative_then_corrective_presentation_and_review_first(self):
        u,s=self.begin("iris_classification",2)
        s=self.send(u,s,"what is the model about")
        rev=s["revision"]
        before=self.trace(u)
        r=self.send(u,s,"No!",endpoint="interpret")
        self.assertEqual(r["revision"],rev)
        self.assertEqual(self.trace(u)["turns"],before["turns"])
        out=self.c.post(u+"/turn",json={"revision":rev,"index":r["index"],"confirm":True})
        self.assertEqual(out.status_code,200,out.text)
        s=out.json()
        tr=self.trace(u)
        first=self.answer_turn(tr,rev,"negative")
        self.assertEqual(F(first["strengths"]["U:model_overview"]),F(".16"))
        self.assertEqual([x["move"]["kind"] for x in tr["turns"][rev:]],["answer","present","check"])
        rev=s["revision"]
        s=self.send(u,s,"Yes, I understand.")
        last=self.answer_turn(self.trace(u),rev,"positive")
        self.assertEqual(F(last["strengths"]["U:model_overview"]),F(".616"))

    def test_uncertainty_paraphrase_and_followup_not_fabricated_feedback(self):
        u,s=self.begin()
        s=self.send(u,s,"what is the model about")
        rev=s["revision"]
        s=self.send(u,s,"I'm not sure.")
        turn=self.answer_turn(self.trace(u),rev)
        self.assertEqual(F(turn["strengths"]["U:model_overview"]),F(".52"))
        s=self.send(u,s,"Could you explain it again?")
        rev=s["revision"]
        s=self.send(u,s,"The explanation is clear enough now.")
        self.answer_turn(self.trace(u),rev,"positive")
        s=self.send(u,s,"Could you explain it again?")
        rev=s["revision"]
        s=self.send(u,s,"yes, but which features influence its predictions?")
        tr=self.trace(u)
        self.assertEqual(tr["turns"][rev]["move"]["kind"],"open")
        self.assertEqual(tr["turns"][rev]["move"]["topic"],"attribution")
        self.assertEqual([o["kind"] for o in tr["turns"][rev]["observations"]],["request"])
        self.assertEqual(tr["turns"][-1]["move"]["kind"],"check")
        rev=s["revision"]
        s=self.send(u,s,"no")
        tr=self.trace(u)
        self.answer_turn(tr,rev,"negative")
        self.independent_eum(tr)

    def test_interface_clarification_not_mistaken_for_check_answer(self):
        u,s=self.begin()
        # At time zero a standalone 'yes' cannot be an ANSWER.
        s=self.send(u,s,"yes",expect=False)
        self.assertEqual(s["revision"],0)
        s=self.send(u,s,"what is the model about")
        s=self.send(u,s,"I like potatoes",expect=False)
        rev=s["revision"]
        s=self.send(u,s,"yes",expect=False)
        self.assertEqual(s["revision"],rev)
        t=self.trace(u)
        self.assertFalse(any(o["kind"]=="positive" for v in t["turns"] for o in v["observations"]))

    def test_explicit_feedback_is_not_substring_matching(self):
        for text, value in ((" YES! ","positive"),("No.","negative"),("I don’t understand.","negative"),
                            ("I'm not sure.","none"),("Yes, but why? ",None),("no, open a different topic",None),
                            ("not a yes or no question",None),("yes?",None)):
            self.assertEqual(explicit_feedback(text),value)

    def test_interactive_extraction_rejects_contradictory_feedback(self):
        from adaptive_explanations.web import guard_feedback_extraction
        from adaptive_explanations.core.eum import Observation, ObservationType
        a = Observation(ObservationType.POSITIVE, TOPIC, 5)
        b = Observation(ObservationType.NEGATIVE, TOPIC, 5)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            guard_feedback_extraction(lambda D: {a,b})(())
        self.assertEqual(guard_feedback_extraction(lambda D: {a})(()), {a})
