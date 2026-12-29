"""Runtime details, unapproved files and study plans must still match exactly."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from experiments.iris import iris_provenance as compat
from experiments.iris_llm.runner import match_or_create


class LauncherProvenance(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.previous = {"old.py": "one"}
        self.current = {"new.py": "two"}
        pin = self.root / "mapping.json"
        pin.write_text(json.dumps({"test": {"previous": compat.source_digest(self.previous),
                                             "current": compat.source_digest(self.current)}}))
        swap = patch.object(compat, "_TRANSITIONS", pin)
        swap.start()
        self.addCleanup(swap.stop)

    def test_exact_or_pinned_direction_only(self):
        self.assertTrue(compat.compatible_sources(self.current, self.current))
        self.assertTrue(compat.compatible_sources(self.previous, self.current))
        self.assertFalse(compat.compatible_sources(self.current, self.previous))
        self.assertFalse(compat.compatible_sources(self.previous, {"new.py": "other"}))
        self.assertFalse(compat.compatible_sources({**self.previous, "extra.py": "x"}, self.current))

    def test_nested_resume_preserves_original_and_rejects_mixed_versions(self):
        saved = {"base": {"source_sha256": self.previous, "python": "3.12"}, "extension": self.previous}
        current = {"base": {"source_sha256": self.current, "python": "3.12"}, "extension": self.current}
        path = self.root / "provenance.json"
        match_or_create(path, saved)
        before = path.read_bytes()
        with self.assertWarns(UserWarning):
            match_or_create(path, current)
        self.assertEqual(path.read_bytes(), before)
        altered = deepcopy(current)
        altered["base"]["python"] = "3.11"
        for invalid in (altered, dict(current, extension=self.previous), {"base": current["base"]}):
            with self.assertRaises(ValueError):
                match_or_create(path, invalid)

    def test_plan_files_never_accept_a_provenance_transition(self):
        path = self.root / "plan.json"
        match_or_create(path, {"source_sha256": self.previous})
        with self.assertRaises(ValueError):
            match_or_create(path, {"source_sha256": self.current})
