"""Contract between live natural conversation, historical factories and replay."""
import unittest
from importlib import import_module

from fastapi.testclient import TestClient

from adaptive_explanations.language.policies import BY_NAME, BY_VERSION, factory_for
from adaptive_explanations.web.api import create_app
from .test_focused_assessment import FocusMock


class PolicyCatalogueTests(unittest.TestCase):
    def test_recorded_identifiers_and_factories(self):
        self.assertEqual(set(BY_VERSION), set(range(1, 15)))
        for version, profile in BY_VERSION.items():
            with self.subTest(version=version):
                self.assertIs(BY_NAME[f"natural_conversation_v{version}"], profile)
                self.assertEqual(profile.manifest, version + 4)
                if version >= 9:
                    self.assertEqual(profile.conversation.strict_formal_route, version == 9)
                if version == 3:
                    continue  # Expanded-domain implementation is an optional historical file.
                cls = profile.conversation
                self.assertFalse(any(base.__name__.startswith("NaturalConversationV")
                                     for base in cls.__mro__[1:]))
                name = "make_natural_conversation" + (f"_v{version}" if version > 1 else "")
                factory = getattr(import_module(profile.module), name)
                self.assertIsInstance(factory("synthetic_machine", 1, None), cls)

    def test_live_and_replay_match_for_every_bundled_policy(self):
        with TestClient(create_app(model="mock-pinned", client=FocusMock())) as client:
            for version, profile in BY_VERSION.items():
                if version == 3:
                    continue
                with self.subTest(version=version):
                    response = client.post("/sessions", json={
                        "use_openai": True, "natural_conversation": True,
                        "natural_policy_version": version, "scenario_id": "synthetic_machine",
                        "scenario_version": 1,
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    state = response.json()
                    self.assertEqual(state["interface_policy"], profile.name)
                    path = "/sessions/" + state["session_id"]
                    option = next(o for o in state["options"]
                                  if o["kind"] == "open" and o["topic"] == "attribution")
                    turn = client.post(path + "/turn", json={"revision": state["revision"],
                                                             "index": option["index"]})
                    self.assertEqual(turn.status_code, 200, turn.text)
                    trace = client.get(path + "/trace").json()
                    self.assertEqual(trace["replay_manifest"]["version"], profile.manifest)
                    report = client.post("/replay/verify", json={"trace": trace}).json()
                    self.assertTrue(report["verified"], report)
                    self.assertTrue(report["formal_audit"])
                    self.assertEqual(report["api_calls_made"], 0)
                    trace["replay_manifest"]["version"] += 1
                    self.assertFalse(client.post("/replay/verify", json={"trace": trace}).json()["verified"])

    def test_unknown_version_is_rejected(self):
        with self.assertRaises(KeyError):
            factory_for(999)
        with TestClient(create_app(model="mock-pinned", client=FocusMock())) as client:
            result = client.post("/sessions", json={
                "use_openai": True, "natural_conversation": True, "natural_policy_version": 999})
            self.assertEqual(result.status_code, 400)
