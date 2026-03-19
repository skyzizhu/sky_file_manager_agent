import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from folder_agent.runner import FolderAgentRunner, infer_intent
from folder_core.operations import create_file, create_folder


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
            self.assertTrue((Path(tmpdir) / ".folder_agent_runtime" / "trash").exists())

    def test_rejects_path_like_folder_name(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder ../escape",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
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
            self.assertEqual(payload["policy"]["decision"], "allow")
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

    def test_runner_returns_generic_planner_schema(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(
            raw_text="Create folder demo",
            cwd=".",
        )

        self.assertEqual(result["plan"]["planner_source"], "generic_intent_planner_v1")
        self.assertEqual(result["plan"]["steps"][0]["action"], "create")
        self.assertEqual(result["plan"]["steps"][0]["resource_type"], "folder")
        self.assertEqual(result["policy"]["decision"], "allow")
        self.assertEqual(result["execution"]["status"], "dry-run")

    def test_runner_can_include_understanding_diagnostics(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(
            raw_text="Create folder demo",
            cwd=".",
            debug_understanding=True,
        )

        self.assertIn("understanding", result)
        self.assertIn(result["understanding"]["source"], {"rule", "rule_fallback", "model"})

    def test_unknown_request_returns_structured_error(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(raw_text="Compress all folders", cwd=".")

        self.assertEqual(result["execution"]["status"], "error")
        self.assertIsNone(result["plan"])

    def test_file_intent_is_executed_by_runtime(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["intent"]["resource_type"], "file")
            self.assertEqual(result["policy"]["decision"], "allow")
            self.assertEqual(result["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "notes.txt").exists())

    def test_runner_can_show_delete_and_rename_file(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_result = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            show_result = runner.run(
                raw_text="Show file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            rename_blocked = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
            )
            rename_allowed = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            delete_allowed = runner.run(
                raw_text="Delete file archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(create_result["execution"]["status"], "executed")
            self.assertEqual(show_result["execution"]["status"], "executed")
            self.assertEqual(rename_blocked["execution"]["status"], "blocked")
            self.assertEqual(rename_allowed["execution"]["status"], "executed")
            self.assertEqual(delete_allowed["execution"]["status"], "executed")
            self.assertFalse((Path(tmpdir) / "archive.txt").exists())

    def test_runner_rejects_path_like_file_name(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create file ../escape.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("single entry name", result["execution"]["message"])
            self.assertFalse((Path(tmpdir).parent / "escape.txt").exists())

    def test_runner_copy_and_move_requests_succeed(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            create_folder(Path(tmpdir), "src")

            copied_file = runner.run(
                raw_text="Copy file notes.txt to notes-copy.txt",
                cwd=tmpdir,
                execute=True,
            )
            moved_file_blocked = runner.run(
                raw_text="Move file notes-copy.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
            )
            moved_file_allowed = runner.run(
                raw_text="Move file notes-copy.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            copied_folder = runner.run(
                raw_text="Copy folder src to src-copy",
                cwd=tmpdir,
                execute=True,
            )
            moved_folder_allowed = runner.run(
                raw_text="Move folder src-copy to src-archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied_file["execution"]["status"], "executed")
            self.assertEqual(moved_file_blocked["execution"]["status"], "blocked")
            self.assertEqual(moved_file_allowed["execution"]["status"], "executed")
            self.assertEqual(copied_folder["execution"]["status"], "executed")
            self.assertEqual(moved_folder_allowed["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "archive.txt").exists())
            self.assertTrue((Path(tmpdir) / "src-archive").exists())

    def test_runner_allows_dry_run_preview_for_high_risk_move(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")

            result = runner.run(
                raw_text="Move notes.txt to archive.txt",
                cwd=tmpdir,
                execute=False,
            )

            self.assertEqual(result["policy"]["decision"], "allow")
            self.assertTrue(result["policy"]["requires_confirmation"])
            self.assertEqual(result["execution"]["status"], "dry-run")

    def test_runner_reports_failed_when_target_exists(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            create_file(Path(tmpdir), "notes-copy.txt")

            result = runner.run(
                raw_text="Copy file notes.txt to notes-copy.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("already exists", result["execution"]["message"])

    def test_runner_search_requests_execute_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "demo-archive")

            files_by_name = runner.run(
                raw_text="Search files named report",
                cwd=tmpdir,
                execute=True,
            )
            files_by_suffix = runner.run(
                raw_text="Filter files by suffix txt",
                cwd=tmpdir,
                execute=True,
            )
            folders_by_name = runner.run(
                raw_text="Find folders with demo in the name",
                cwd=tmpdir,
                execute=True,
            )
            empty_result = runner.run(
                raw_text="Find files with .csv",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(files_by_name["intent"]["action"], "search")
            self.assertEqual(files_by_name["execution"]["status"], "executed")
            self.assertEqual(files_by_name["execution"]["result"]["files"], ["report.txt"])
            self.assertEqual(files_by_suffix["execution"]["result"]["files"], ["report.txt"])
            self.assertEqual(folders_by_name["execution"]["result"]["folders"], ["demo-archive"])
            self.assertEqual(empty_result["execution"]["status"], "executed")
            self.assertEqual(empty_result["execution"]["result"]["files"], [])

    def test_runner_content_editing_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_blocked = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
            )
            write_allowed = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            append_allowed = runner.run(
                raw_text='Append " world" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            appended_content = (base / "notes.txt").read_text(encoding="utf-8")
            replace_allowed = runner.run(
                raw_text='Update file notes.txt with "done"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            create_folder(base, "docs")
            edit_directory = runner.run(
                raw_text='Write "hello" to file docs',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            path_escape = runner.run(
                raw_text='Write "hello" to file ../escape.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(write_blocked["execution"]["status"], "blocked")
            self.assertEqual(write_allowed["execution"]["status"], "executed")
            self.assertEqual(append_allowed["execution"]["status"], "executed")
            self.assertEqual(appended_content, "hello world")
            self.assertEqual(replace_allowed["execution"]["status"], "executed")
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "done")
            self.assertEqual(edit_directory["execution"]["status"], "failed")
            self.assertEqual(path_escape["execution"]["status"], "failed")

    def test_runner_delete_to_trash_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "demo")
            create_file(base / "demo", "nested.txt")

            deleted_file = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted_file["execution"]["status"], "executed")
            self.assertFalse((base / "notes.txt").exists())

            undo_file = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_file["execution"]["status"], "executed")
            self.assertTrue((base / "notes.txt").exists())

            deleted_folder = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(deleted_folder["execution"]["status"], "executed")
            self.assertFalse((base / "demo").exists())

            undo_folder = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_folder["execution"]["status"], "executed")
            self.assertTrue((base / "demo" / "nested.txt").exists())

    def test_runner_undo_fails_without_prior_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertIn("No undoable task", result["execution"]["message"])

    def test_runner_batch_delete_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")

            deleted = runner.run(
                raw_text="Batch delete files a.txt, b.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted["execution"]["status"], "completed")
            self.assertEqual(len(deleted["execution"]["item_results"]), 2)
            self.assertFalse((base / "a.txt").exists())
            self.assertFalse((base / "b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

    def test_runner_batch_move_from_search_materialization(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "archive")

            moved = runner.run(
                raw_text="Batch move files by suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(moved["execution"]["status"], "completed")
            self.assertEqual(moved["plan"]["steps"][0]["arguments"]["target_list"], ["report.txt"])
            self.assertTrue((base / "archive" / "report.txt").exists())
            self.assertTrue((base / "notes.md").exists())

    def test_runner_batch_policy_block_is_returned(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")

            blocked = runner.run(
                raw_text="Batch move files by suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(blocked["policy"]["decision"], "block")
            self.assertEqual(blocked["execution"]["status"], "blocked")
            self.assertIn("empty target list", blocked["execution"]["message"])

    def test_runner_blocks_batch_targeting_internal_runtime(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            blocked = runner.run(
                raw_text="Batch delete folders .folder_agent_runtime",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(blocked["policy"]["decision"], "block")
            self.assertEqual(blocked["execution"]["status"], "blocked")
            self.assertIn("internal agent runtime", blocked["execution"]["message"])

    def test_runner_executes_search_then_move_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Search files with .txt then move them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_move")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertTrue((base / "archive" / "report.txt").exists())
            self.assertTrue((base / "notes.md").exists())

    def test_runner_executes_search_then_delete_flow_with_trash_and_undo(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_file(base / "demo-a", "nested.txt")

            deleted = runner.run(
                raw_text="Find folders with demo in the name and delete them",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted["execution"]["status"], "completed")
            self.assertFalse((base / "demo-a").exists())
            self.assertFalse((base / "demo-b").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "demo-a" / "nested.txt").exists())
            self.assertTrue((base / "demo-b").exists())

    def test_runner_returns_completed_noop_when_search_flow_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Search files with .txt then move them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(len(result["execution"]["step_results"]), 1)


if __name__ == "__main__":
    unittest.main()
