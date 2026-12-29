"""Contract checks for the checkout launchers. No paid studies are started."""
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import run_app
import run_experiments as cli
from experiments.legacy.launchers import install, scripts


class Launchers(unittest.TestCase):
    def test_all_subcommands_have_working_help(self):
        for command in cli.COMMANDS:
            with self.subTest(command=command), redirect_stdout(StringIO()) as out:
                argv = sys.argv
                with self.assertRaises(SystemExit) as result:
                    cli.main([command, "--help"])
                self.assertEqual(result.exception.code, 0)
                self.assertIn("usage:", out.getvalue().lower())
                self.assertIs(sys.argv, argv)

    def test_default_and_original_plan_syntax(self):
        for args in ([], ["--plan", "a plan.json"], ["--verify", "run"], ["--output", "a/b"]):
            with self.subTest(args=args), patch.object(cli, "import_module") as loader:
                captured = []
                loader.return_value.main.side_effect = lambda: captured.extend(sys.argv[1:])
                cli.main(args)
                loader.assert_called_once_with("experiments.common.experiment_runner")
                self.assertEqual(captured, args)

    def test_bad_command_never_launches_a_study(self):
        with patch.object(cli, "import_module") as loader, redirect_stderr(StringIO()):
            with self.assertRaises(SystemExit) as result:
                cli.main(["typo"])
            self.assertEqual(result.exception.code, 2)
            loader.assert_not_called()

    def test_windows_worker_preparation(self):
        with patch.object(cli, "freeze_support") as freeze, patch.object(cli, "import_module"):
            cli.main(["iris"])
            cli.main(["iris-tasks"])
            cli.main(["analyze"])
            self.assertEqual(freeze.call_count, 2)

    def test_application_routing(self):
        with patch.object(run_app, "port_in_use", return_value=False), \
             patch.object(run_app, "serve") as serve, \
             patch("adaptive_explanations.__main__.main") as project:
            with patch.object(sys, "argv", ["run_app.py", "--serve"]):
                run_app.main()
            with patch.object(sys, "argv", ["run_app.py", "demo"]):
                run_app.main()
            serve.assert_called_once_with()
            project.assert_called_once_with()

    def test_optional_shims_are_idempotent_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(install(root), len(dict(scripts())))
            self.assertEqual(install(root), 0)
            for path in root.glob("*.py"):
                compile(path.read_text(encoding="utf-8"), str(path), "exec")
            existing = root / "run_project.py"
            existing.write_text("# local edits", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                install(root)
            self.assertEqual(existing.read_text(encoding="utf-8"), "# local edits")
