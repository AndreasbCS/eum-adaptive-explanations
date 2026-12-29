"""Run named Python regression suites and optional offline UI contracts."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
SUITES = ("core", "integration", "conversation", "research")


def run_ui() -> bool:
    node = shutil.which("node")
    if node is None:
        print("UI tests require Node.js on PATH.", file=sys.stderr)
        return False

    def run(*args):
        subprocess.run(args, cwd=ROOT, check=True)

    try:
        with tempfile.TemporaryDirectory(prefix="adaptive-explanations-ui-") as tmp:
            workspace_fixture = str(Path(tmp) / "workspace.json")
            feedback_fixture = str(Path(tmp) / "feedback.json")
            run(node, "tests/ui/session_setup.cjs")
            run(node, "tests/ui/pending_messages.cjs")
            run(sys.executable, "-m", "tests.ui.workspace_fixture", workspace_fixture)
            run(node, "tests/ui/workspace_contract.cjs",
                "adaptive_explanations/web/static/workspace.html", workspace_fixture)
            run(sys.executable, "-m", "tests.ui.feedback_fixture", feedback_fixture)
            run(node, "tests/ui/inspector_contract.cjs", feedback_fixture)
    except subprocess.CalledProcessError:
        return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", *SUITES, "ui"), default="all",
                        help="Default: all Python suites. UI is an explicit opt-in.")
    parser.add_argument("--ui", action="store_true", help="Also run the Node.js UI contracts.")
    parser.add_argument("-q", "--quiet", action="store_true")
    args = parser.parse_args(argv)
    # Match the CLI's project-root assumptions even when launched from Spyder.
    os.chdir(ROOT)
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    ok = True
    if args.suite != "ui":
        target = ROOT / "tests" if args.suite == "all" else ROOT / "tests" / args.suite
        suite = unittest.defaultTestLoader.discover(
            str(target), pattern="test*.py", top_level_dir=str(ROOT))
        result = unittest.TextTestRunner(verbosity=1 if args.quiet else 2).run(suite)
        ok = result.wasSuccessful()
    if args.ui or args.suite == "ui":
        ok = run_ui() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
