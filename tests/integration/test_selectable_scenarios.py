"""Step 2D: explicit registered application selection, isolation and replay."""
from copy import deepcopy
from functools import partial
from importlib.util import find_spec
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

from adaptive_explanations.scenarios.factory import make_scenario
from adaptive_explanations.scenarios.registry import load_scenario
from adaptive_explanations.replay import verify_trace, formal_source_sha256
from adaptive_explanations.replay.replay_compat import STEP2C_SOURCE_SHA256, POS_NEG_SOURCE_SHA256, IRIS_CONFIRMATION_SOURCE_SHA256
from adaptive_explanations.replay.terminology import migrate_trace

HAS_WEB = all(find_spec(x) for x in ("fastapi", "httpx", "pydantic", "sklearn"))
SYNTHETIC = "synthetic_machine"
IRIS = "iris_classification"


def begin(client, scenario_id=None, **extra):
    body = dict(extra)
    if scenario_id is not None:
        body.update(scenario_id=scenario_id, scenario_version=1)
    response = client.post("/sessions", json=body)
    response.raise_for_status()
    state = response.json()
    return "/sessions/" + state["session_id"], state


def choose(client, url, state, kind, topic=None, index=0):
    options = [o for o in state["options"] if o["kind"] == kind and
               (topic is None or o["topic"] == topic)]
    response = client.post(url+"/turn", json={"revision": state["revision"], "index": options[index]["index"]})
    response.raise_for_status()
    result = response.json()
    assert result["scenario_view"] == state["scenario_view"]
    return result


@unittest.skipUnless(HAS_WEB, "Demo/web dependencies not installed")
class SelectionTests(unittest.TestCase):
    def app(self, **kwargs):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        return TestClient(create_app(**kwargs))

    def test_catalog_is_explicit_versioned_and_lazy(self):
        with patch("adaptive_explanations.scenarios.factory.load_scenario", side_effect=AssertionError("Catalog trained a model")):
            with self.app() as client:
                config = client.get("/config").json()
        self.assertEqual(config["default_scenario"], {"id": SYNTHETIC, "version": 1})
        self.assertEqual([(r["id"], r["version"]) for r in config["scenarios"]], [(SYNTHETIC, 1), (IRIS, 2), ("iris_granular", 1), ("iris_granular_enriched", 1)])
        self.assertTrue(all(r["label"] and r["preview"] for r in config["scenarios"]))

    def test_invalid_or_partial_selection_creates_no_session(self):
        with self.app() as client:
            for body in [
                {"scenario_id": IRIS}, {"scenario_version": 1},
                {"scenario_id": IRIS, "scenario_version": 99},
                {"scenario_id": "arbitrary.module", "scenario_version": 1},
                {"scenario_id": IRIS, "scenario_version": True},
                {"scenario_id": IRIS, "scenario_version": "1"},
                {"scenario_id": IRIS, "scenario_version": 1, "scenario_view": {}},
            ]:
                with self.subTest(body=body):
                    response = client.post("/sessions", json=body)
                    self.assertIn(response.status_code, (400, 422), response.text)
                    self.assertEqual(client.get("/inspector/sessions").json()["sessions"], [])

    def test_legacy_requests_and_preserved_page_layout(self):
        with self.app() as client:
            # Both entry points intentionally share the revised setup.
            # Check the stable functional contract rather than a historical HTML hash.
            for page in ("/", "/workspace"):
                html = client.get(page).text
                for element in ("scenario", "dialogueMode", "advancedSettings",
                                "condition", "observationModel", "messages", "review", "start"):
                    self.assertIn(f'id="{element}"', html)
                self.assertIn('src="/session-setup.js"', html)
            url, s = begin(client)
            self.assertEqual(s["scenario_view"]["id"], SYNTHETIC)
            self.assertIn("100%", s["scenario_view"]["description"])
            self.assertEqual(client.get(url+"/trace").json()["replay_manifest"]["scenario"], SYNTHETIC)

    def test_existing_integrated_factory_and_pinned_factory_catalogs(self):
        integrated = partial(make_scenario, backend="shap", qbaf_backend="qbaf-py")
        with self.app(scenario_factory=integrated) as client:
            self.assertEqual([x["id"] for x in client.get("/config").json()["scenarios"]], [SYNTHETIC, IRIS, "iris_granular", "iris_granular_enriched"])
        pinned = partial(make_scenario, scenario_id=IRIS, scenario_version=1)
        with self.app(scenario_factory=pinned) as client:
            self.assertEqual([x["id"] for x in client.get("/config").json()["scenarios"]], [IRIS])
            self.assertEqual(client.post("/sessions", json={"scenario_id":SYNTHETIC,"scenario_version":1}).status_code, 400)
            _, s = begin(client)
            self.assertEqual(s["scenario_view"]["id"], IRIS)

    def test_custom_legacy_factory_contract_is_not_overridden(self):
        calls = []
        def fixed(condition, **kwargs):
            calls.append(dict(kwargs))
            return make_scenario(condition, scenario_id=IRIS, **kwargs)
        with self.app(scenario_factory=fixed) as client:
            self.assertEqual(client.get("/config").json()["scenarios"], [])
            self.assertEqual(client.post("/sessions", json={"scenario_id":SYNTHETIC,"scenario_version":1}).status_code, 400)
            self.assertEqual(calls, [])
            _, s = begin(client)
            self.assertEqual(s["scenario_view"]["id"], IRIS)
            self.assertEqual(calls, [{"observation_model": "pen_nep"}])

    def test_open_sessions_are_isolated_and_inspector_labeled(self):
        with self.app() as client:
            a, sa = begin(client, SYNTHETIC)
            b, sb = begin(client, IRIS)
            self.assertNotEqual(sa["session_id"], sb["session_id"])
            self.assertIn("petal length: 4.4 cm", sb["scenario_view"]["description"])
            self.assertIn("97.4%", sb["scenario_view"]["description"])
            self.assertEqual(sb["scenario_view"]["topic_labels"], dict(load_scenario(IRIS).topic_labels))
            sa2 = choose(client, a, sa, "open", "attribution")
            read_b = client.get(b).json()
            self.assertEqual(read_b, {k:v for k,v in sb.items() if k != "session_id"})
            sb2 = choose(client, b, sb, "open", "attribution")
            self.assertEqual(client.get(a).json(), sa2)
            self.assertIn("temperature", " ".join(m["text"].lower() for m in sa2["messages"]))
            self.assertIn("petal length", " ".join(m["text"].lower() for m in sb2["messages"]))
            ta, tb = (client.get(url+"/trace").json() for url in (a,b))
            self.assertFalse(set(ta["evidence_universe"]) & set(tb["evidence_universe"]))
            heads = client.get("/inspector/sessions").json()["heads"]
            self.assertEqual(heads[sa["session_id"]]["scenario_view"]["id"], SYNTHETIC)
            self.assertEqual(heads[sb["session_id"]]["scenario_view"]["id"], IRIS)
            self.assertEqual(client.post(a+"/turn", json={"revision":sa2["revision"],"index":0,
                             "scenario_id":IRIS,"scenario_version":1}).status_code, 422)


@unittest.skipUnless(HAS_WEB, "Demo/web dependencies not installed")
class SelectedReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        cls.traces = {}
        with TestClient(create_app()) as client:
            for identity in (SYNTHETIC, IRIS):
                url, s = begin(client, identity)
                s = choose(client, url, s, "open", "attribution")
                if identity == IRIS:
                    s = choose(client, url, s, "answer", "attribution", index=1)
                    s = choose(client, url, s, "answer", "attribution")
                s = choose(client, url, s, "answer", "attribution")
                s = choose(client, url, s, "open", "counterfactual")
                s = choose(client, url, s, "answer", "counterfactual")
                cls.traces[identity] = client.get(url+"/trace").json()

    def test_explicit_choices_run_complete_dialogues(self):
        for identity, trace in self.traces.items():
            with self.subTest(identity=identity):
                self.assertEqual(trace["outcome"]["status"], "success")
                self.assertTrue(trace["outcome"]["verification"]["faithfulness"])
                self.assertEqual(trace["scenario_view"]["id"], identity)
                self.assertEqual(trace["replay_manifest"]["scenario"], identity)
                self.assertEqual(trace["replay_manifest"]["scenario_version"], 1)
                self.assertEqual(trace["scenario_view"]["version"], 1)
                self.assertTrue(verify_trace(trace)["verified"])
                self.assertEqual(verify_trace(trace)["scenario_view"], "recomputed_and_matched")
        self.assertTrue(any("obs:negative:attribution:" in b and "obs:positive:attribution:" in a
                            for a,b in self.traces[IRIS]["turns"][-1]["attacks"]))

    def test_view_tampering_and_cross_scenario_trace_rejected(self):
        for key in ("id","version","label","description","topic_labels"):
            bad = deepcopy(self.traces[IRIS])
            bad["scenario_view"][key] = "tampered"
            result = verify_trace(bad)
            self.assertFalse(result["verified"], result)
            self.assertIn("scenario_view", result["mismatch_path"])
        bad = deepcopy(self.traces[IRIS])
        bad["replay_manifest"]["scenario"] = SYNTHETIC
        self.assertFalse(verify_trace(bad)["verified"])

    def test_older_trace_without_view_still_replays(self):
        for trace in self.traces.values():
            old = deepcopy(trace)
            del old["scenario_view"]
            report = verify_trace(old)
            self.assertTrue(report["verified"], report)
            self.assertEqual(report["scenario_view"], "not_recorded_legacy")
            self.assertEqual(report["source_compatibility"], "exact_source_match")
            self.assertEqual(report["operation_evidence"], "recomputed_and_matched")

    def test_read_only_other_application_replay_does_not_change_live_session(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        with TestClient(create_app()) as client:
            url, state = begin(client, SYNTHETIC)
            before = client.get(url+"/trace").json()
            report = client.post("/replay/verify", json={"trace":self.traces[IRIS]}).json()
            self.assertTrue(report["verified"], report)
            self.assertEqual(report["scenario_id"], IRIS)
            self.assertEqual(client.get(url+"/trace").json(), before)
            self.assertEqual(len(client.get("/inspector/sessions").json()["sessions"]), 1)

    def test_selected_iris_natural_language_confirmation_and_direct_reply(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        def parse(**kw):
            payload = json.loads(kw["input"][-1]["content"])
            if "options" in payload:
                if payload["user_text"] == "Why did it predict versicolor?":
                    index = next(i for i,o in enumerate(payload["options"]) if o["kind"]=="open" and o["topic"]=="attribution")
                else:
                    index = next(i for i,o in enumerate(payload["options"]) if o["kind"]=="answer" and o["utterance"]=="Petal length.")
                output = {"index":index,"reason":"Mock interpretation"}
            else:
                output = {"observations":payload["rubric_allowed_observations"]}
            return SimpleNamespace(status="completed", output_parsed=kw["text_format"].model_validate(output),id="mock",model="mock")
        mock = SimpleNamespace(responses=SimpleNamespace(parse=parse))
        with TestClient(create_app(model="mock",client=mock)) as client:
            url, s = begin(client, IRIS, use_openai=True, llm_observations=True)
            p = client.post(url+"/interpret", json={"revision":0,"text":"Why did it predict versicolor?"}).json()
            self.assertEqual(client.get(url).json()["revision"], 0)
            s = client.post(url+"/turn",json={"revision":0,"index":p["index"],"confirm":True}).json()
            self.assertEqual(s["scenario_view"]["id"], IRIS)
            self.assertIn("petal length", " ".join(m["text"].lower() for m in s["messages"]))
            answer=client.post(url+"/message",json={"revision":s["revision"],"text":"The length of the petal."}).json()
            self.assertTrue(answer["accepted"])
            self.assertTrue(any(m["text"].startswith("Your response provides positive evidence") for m in answer["state"]["messages"] if m["agent"]=="interface"))
            report=verify_trace(client.get(url+"/trace").json())
            self.assertTrue(report["verified"],report)
            self.assertEqual(report["observation_extraction"], "recorded_llm")

    @unittest.skipUnless(find_spec("qbaf") and find_spec("shap"), "QBAF-Py/SHAP not installed")
    def test_integrated_launcher_selection_of_both_scenarios(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app
        factory=partial(make_scenario,backend="shap",qbaf_backend="qbaf-py")
        with TestClient(create_app(scenario_factory=factory)) as client:
            for identity in (SYNTHETIC,IRIS):
                url,s=begin(client,identity)
                s=choose(client,url,s,"open","attribution")
                s=choose(client,url,s,"answer","attribution")
                s=choose(client,url,s,"open","counterfactual")
                s=choose(client,url,s,"answer","counterfactual")
                self.assertEqual(s["status"],"success")
                record=client.get(url+"/trace").json()
                self.assertEqual(record["model_metadata"]["xai_backend"],"shap")
                self.assertEqual(record["semantics"],"qbaf_py_dfquad")
                self.assertTrue(verify_trace(record)["verified"])


if __name__ == "__main__":
    unittest.main()
