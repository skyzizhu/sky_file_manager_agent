import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from folder_agent.runner import FolderAgentRunner, infer_intent
from folder_core.operations import create_folder


class IntentInferenceTests(unittest.TestCase):
    def test_infers_rename_request(self) -> None:
        intent = infer_intent("Rename folder demo to archive")

        self.assertEqual(intent.action, "rename")
        self.assertEqual(intent.target, "demo")
        self.assertEqual(intent.new_target, "archive")

    def test_preserves_target_name_case(self) -> None:
        intent = infer_intent("Create folder Demo-App")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.target, "Demo-App")

    def test_unknown_request_stays_unknown(self) -> None:
        intent = infer_intent("Compress all folders from last week")

        self.assertEqual(intent.action, "unknown")


class RunnerTests(unittest.TestCase):
    def test_dry_run_create_does_not_touch_filesystem(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
            )

            self.assertEqual(result["execution"]["status"], "dry-run")
            self.assertFalse((Path(tmpdir) / "demo").exists())

    def test_execute_create_makes_folder(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_execute_delete_requires_explicit_approval(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")

            result = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                force=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_execute_delete_runs_after_explicit_approval(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")

            result = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                force=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertFalse((Path(tmpdir) / "demo").exists())

    def test_rejects_path_like_folder_name(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder ../escape",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("single directory name", result["execution"]["message"])
            self.assertFalse((Path(tmpdir).parent / "escape").exists())

    def test_cli_outputs_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_agent.runner",
                    "List folders",
                    "--cwd",
                    tmpdir,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            payload = json.loads(completed.stdout)
            self.assertEqual(payload["intent"]["action"], "list")
            self.assertEqual(payload["execution"]["status"], "dry-run")

    def test_cli_blocks_risky_action_without_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_agent.runner",
                    "Delete folder demo",
                    "--cwd",
                    tmpdir,
                    "--execute",
                    "--force",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            payload = json.loads(completed.stdout)
            self.assertEqual(payload["execution"]["status"], "blocked")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_unknown_request_returns_structured_error(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(raw_text="Compress all folders", cwd=".")

        self.assertEqual(result["execution"]["status"], "error")
        self.assertIsNone(result["plan"])


if __name__ == "__main__":
    unittest.main()
