"""Compatibility of imports, source keys and packaged web assets."""
from importlib import import_module
from importlib.resources import files
import subprocess
import sys
from unittest import TestCase

from adaptive_explanations.compatibility.modules import MODULES
from adaptive_explanations.compatibility.sources import pinned, source_path
from adaptive_explanations.replay.replay_compat import POST_EVIDENCE_SOURCES
from adaptive_explanations.replay.verification import formal_source_sha256


class PackageTests(TestCase):
    def test_source_keys_resolve_to_real_modules(self):
        for old, target in MODULES.items():
            with self.subTest(old=old):
                path = source_path(old + ".py")
                self.assertTrue(path.is_file())
                self.assertTrue(path.as_posix().endswith(target.replace(".", "/") + ".py"))

    def test_legacy_imports_share_state(self):
        for name in ("engine", "eum", "dialogue", "scenario", "topic_strategy",
                     "conversational", "experiment_runner", "iris_task_llm"):
            with self.subTest(name=name):
                self.assertIs(import_module("adaptive_explanations." + name),
                              import_module(MODULES[name]))

    def test_package_exports(self):
        for pkg, symbol in (("xai", "synthetic_machine"), ("language", "OpenAIGrounding"),
                            ("web", "create_app"), ("replay", "verify_trace")):
            with self.subTest(pkg=pkg):
                public = import_module("adaptive_explanations." + pkg)
                self.assertIs(getattr(public, symbol), getattr(import_module(MODULES[pkg]), symbol))

    def test_transition_rejects_mixed_and_modified_sources(self):
        old = POST_EVIDENCE_SOURCES["formal_source_sha256"]
        current = formal_source_sha256()
        self.assertTrue(pinned("formal", old, current))
        self.assertFalse(pinned("formal", current, old))
        self.assertFalse(pinned("formal", {**old, "engine.py": current["engine.py"]}, current))
        self.assertFalse(pinned("formal", old, {**current, "logic.py": "changed"}))

    def test_web_assets(self):
        root = files("adaptive_explanations.web") / "static"
        for name in ("index.html", "inspector.html", "workspace.html", "session_setup.js"):
            self.assertTrue((root / name).is_file())

    def test_legacy_replay_entry_points(self):
        for name in ("replay", "metadata_replay", "conversational_replay"):
            with self.subTest(name=name):
                result = subprocess.run(
                    [sys.executable, "-m", "adaptive_explanations." + name, "--help"],
                    text=True, capture_output=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("usage:", result.stdout.lower())

    def test_shared_browser_scripts_are_available_on_each_page(self):
        from fastapi.testclient import TestClient
        from adaptive_explanations.web import create_app

        with TestClient(create_app()) as client:
            for url, pages in (("/chat-view.js", ("/", "/workspace")),
                               ("/trace-view.js", ("/workspace", "/inspector"))):
                response = client.get(url)
                self.assertEqual(response.status_code, 200)
                self.assertIn("javascript", response.headers["content-type"])
                self.assertEqual(response.headers["cache-control"], "no-cache")
                for page in pages:
                    self.assertEqual(client.get(page).text.count(f'src="{url}"'), 1)
