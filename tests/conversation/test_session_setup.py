"""Integration checks for every selectable advanced setting, without live API calls."""
import json
import unittest
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import patch

from .test_natural_guidance import GuidanceMock

CONDITIONS = ("full", "eum", "quality", "fixed", "manuscript")
PROFILES = {"pen_nep": {"PEN", "NEP"}, "minimal": set(),
            "pen": {"PEN"}, "nep": {"NEP"}}


class SetupMock(GuidanceMock):
    def parse(self, **kw):
        payload = json.loads(kw["input"][1]["content"])
        if "rubric_allowed_observations" in payload:
            self.calls.append(payload)
            output = {"observations": payload["rubric_allowed_observations"]}
        elif "options" in payload and "purpose" not in payload:
            self.calls.append(payload)
            i = next(i for i, o in enumerate(payload["options"])
                     if o["topic"] == "model_overview" and o["kind"] == "open")
            output = {"index": i, "reason": "Mocked overview interpretation"}
        else:
            return super().parse(**kw)
        return SimpleNamespace(status="completed", model="mock-pinned",
                               id=f"mock-{len(self.calls)}",
                               output_parsed=kw["text_format"].model_validate(output))


@unittest.skipUnless(all(find_spec(x) for x in ("fastapi", "httpx", "sklearn")), "Web dependencies unavailable")
class SessionSetupTests(unittest.TestCase):
    def begin(self, client, **params):
        response = client.post("/sessions", json={
            "scenario_id": "iris_classification", "scenario_version": 2,
            "interactive_metadata": True, **params})
        self.assertEqual(response.status_code, 200, response.text)
        s = response.json()
        return "/sessions/" + s["session_id"], s

    def trace(self, client, url):
        response = client.get(url + "/trace")
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def exercise(self, c, u, s):
        opt = next(o for o in s["options"] if o["kind"] == "open" and o["topic"] == "model_overview")
        r = c.post(u + "/turn", json={"revision": s["revision"], "index": opt["index"]})
        self.assertEqual(r.status_code, 200, r.text)
        s = r.json()
        t = self.trace(c, u)
        self.assertEqual(t["turns"][0]["move"]["topic"], "model_overview")
        self.assertTrue(any(x["move"]["operation"] == "model_metadata" for x in t["turns"]))
        self.assertTrue(any(x["move"]["kind"] == "present" for x in t["turns"]), t["outcome"])
        report = c.post("/replay/verify", json={"trace": t})
        self.assertEqual(report.status_code, 200, report.text)
        self.assertTrue(report.json()["verified"], report.json())
        return t

    def test_strategy_and_dependency_matrix(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        mock = SetupMock()
        with TestClient(create_app(model="mock-pinned", client=mock)) as c:
            for natural in (False, True):
                for condition in CONDITIONS:
                    for profile, temporal in PROFILES.items():
                        with self.subTest(natural=natural, condition=condition, profile=profile):
                            before = len(mock.calls)
                            u, s = self.begin(c, condition=condition, observation_model=profile,
                                              natural_conversation=natural, use_openai=natural)
                            self.assertEqual(len(mock.calls), before, "Starting must not call the API")
                            self.assertEqual(s["natural_conversation"], natural)
                            self.assertEqual(s["openai"], natural)
                            self.assertTrue(s["profile_valid"])
                            t = self.exercise(c, u, s)
                            self.assertEqual(t["condition"], "completeness" if condition == "manuscript" else condition)
                            self.assertEqual(t["observation_model"], profile)
                            dv = t["dependency_validation"]
                            self.assertTrue(dv["profile_valid"])
                            self.assertTrue(dv["all_induced_states_conform"])
                            self.assertEqual(set(dv["required_dependencies"]) & {"PEN", "NEP"}, temporal)
                            self.assertEqual(dv["normative_global_eum"], profile == "pen_nep")
                            self.assertEqual(t["replay_manifest"]["observation_extraction"],
                                             "recorded_natural" if natural else "rubric")
                            if not natural:
                                self.assertEqual(len(mock.calls), before)
                            else:
                                self.assertGreater(len(mock.calls), before)

    def test_controlled_openai_and_rubric_toggles(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        mock = SetupMock()
        with TestClient(create_app(model="mock-pinned", client=mock)) as c:
            for rubric in (False, True):
                with self.subTest(rubric=rubric):
                    before = len(mock.calls)
                    u, s = self.begin(c, use_openai=True, llm_observations=rubric)
                    self.assertEqual(len(mock.calls), before)
                    r = c.post(u + "/message", json={"revision": s["revision"], "text": "What does this model predict?"})
                    self.assertEqual(r.status_code, 200, r.text)
                    self.assertTrue(r.json()["accepted"], r.json())
                    t = self.trace(c, u)
                    self.assertEqual(t["replay_manifest"]["observation_extraction"],
                                     "recorded_llm" if rubric else "rubric")
                    self.assertTrue(t["replay_manifest"]["natural_language_enabled"])
                    calls = mock.calls[before:]
                    self.assertTrue(any("user_text" in x for x in calls))
                    self.assertEqual(any("rubric_allowed_observations" in x for x in calls), rubric)
                    self.assertTrue(c.post("/replay/verify", json={"trace": t}).json()["verified"])
            self.assertEqual(c.post("/sessions", json={"llm_observations": True}).status_code, 400)
            self.assertEqual(c.post("/sessions", json={"natural_conversation": True}).status_code, 400)

    def test_shared_script_and_inspector_routes(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        with patch.dict("os.environ", {}, clear=True), TestClient(create_app()) as c:
            self.assertFalse(c.get("/config").json()["openai_available"])
            for page in ("/", "/workspace"):
                r = c.get(page)
                self.assertEqual(r.status_code, 200)
                self.assertIn('src="/session-setup.js"', r.text)
                self.assertIn('id="advancedSettings"', r.text)
            r = c.get("/session-setup.js")
            self.assertEqual(r.status_code, 200)
            self.assertIn("javascript", r.headers["content-type"])
            self.assertIn("createDialogueSetup", r.text)
            r = c.get("/inspector")
            self.assertEqual(r.status_code, 200)
            self.assertIn('id="sessionSettings"', r.text)
            self.assertIn('href="/"', r.text)
