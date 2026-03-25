import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from folder_core.operations import (
    JournalError,
    MAX_CONTENT_SEARCH_FILE_SIZE_BYTES,
    TaskRuntimeRecord,
    _move_path,
    _rename_path,
    copy_file,
    copy_file_to_folder,
    copy_folder,
    copy_folder_to_folder,
    create_file,
    create_folder,
    delete_file,
    delete_folder,
    edit_file_content,
    move_file,
    move_file_to_folder,
    move_folder,
    move_folder_to_folder,
    rename_file,
    rename_folder,
    search_files,
    search_folders,
    show_file,
    list_recent_undoable_tasks,
    list_recent_tasks,
    materialize_redo_task_request,
    save_task_runtime,
    show_task_detail,
    undo_task,
    undo_last_task,
)


class FileOperationTests(unittest.TestCase):
    def test_list_recent_undoable_tasks_returns_empty_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = list_recent_undoable_tasks(base)

            self.assertTrue(result.success)
            self.assertEqual(result.metadata["tasks"], [])
            self.assertEqual(result.metadata["task_count"], 0)

    def test_list_recent_undoable_tasks_returns_mixed_recent_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "single.txt")
            create_folder(base, "archive")
            move_file(base, "single.txt", "moved.txt")
            copy_file(base, "moved.txt", "copy.txt")

            result = list_recent_undoable_tasks(base)
            tasks = result.metadata["tasks"]

            self.assertTrue(result.success)
            self.assertGreaterEqual(len(tasks), 3)
            self.assertEqual(tasks[0]["action"], "copy")
            self.assertEqual(tasks[0]["task_kind"], "single")
            self.assertEqual(tasks[1]["action"], "move")
            self.assertEqual(tasks[2]["action"], "create")
            self.assertTrue(all(task["undoable"] for task in tasks))

    def test_list_recent_undoable_tasks_hides_undone_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            undo_last_task(base)

            result = list_recent_undoable_tasks(base)

            self.assertTrue(result.success)
            self.assertEqual(result.metadata["tasks"], [])

    def test_list_recent_undoable_tasks_summarizes_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "grouped-rename-task"
            rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)

            result = list_recent_undoable_tasks(base)

            task = result.metadata["tasks"][0]
            self.assertEqual(task["task_id"], task_id)
            self.assertEqual(task["task_kind"], "grouped")
            self.assertEqual(task["item_count"], 2)
            self.assertIn("2 file item(s)", task["summary"])

    def test_list_recent_undoable_tasks_skips_malformed_journal_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            first = create_file(base, "a.txt")
            second = create_file(base, "b.txt")
            self.assertTrue(first.success)
            self.assertTrue(second.success)

            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = 123
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            result = list_recent_undoable_tasks(base)

            self.assertTrue(result.success)
            tasks = result.metadata["tasks"]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["task_id"], first.task_id)
            self.assertEqual(tasks[0]["action"], "create")

    def test_list_recent_tasks_returns_empty_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = list_recent_tasks(base)

            self.assertTrue(result.success)
            self.assertEqual(result.metadata["tasks"], [])
            self.assertEqual(result.metadata["task_count"], 0)

    def test_list_recent_tasks_includes_undone_and_not_undoable_statuses(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")
            undo_task(base, created.task_id or "")
            create_file(base, "legacy.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["action"] = "legacy"
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            result = list_recent_tasks(base)

            self.assertTrue(result.success)
            tasks = result.metadata["tasks"]
            self.assertEqual(tasks[0]["status"], "not_undoable")
            self.assertFalse(tasks[0]["undoable"])
            self.assertEqual(tasks[1]["status"], "undone")
            self.assertFalse(tasks[1]["undoable"])

    def test_list_recent_tasks_skips_malformed_journal_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            first = create_file(base, "a.txt")
            second = create_file(base, "b.txt")
            self.assertTrue(first.success)
            self.assertTrue(second.success)

            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = 123
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            result = list_recent_tasks(base)

            self.assertTrue(result.success)
            tasks = result.metadata["tasks"]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["task_id"], first.task_id)

    def test_history_and_materialization_work_with_unresolved_base_alias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            resolved_base = Path(tmpdir).resolve()
            alias_base = resolved_base.parent / ".." / resolved_base.parent.name / resolved_base.name
            created = create_file(resolved_base, "notes.txt")
            undo_task(resolved_base, created.task_id or "")

            history = list_recent_tasks(alias_base)
            detail = show_task_detail(alias_base, created.task_id or "")
            materialized, materialize_error = materialize_redo_task_request(
                alias_base,
                task_id=created.task_id,
                explicit=True,
            )

            self.assertTrue(history.success)
            self.assertEqual(history.metadata["tasks"][0]["task_id"], created.task_id)
            self.assertTrue(detail.success)
            self.assertEqual(detail.metadata["task"]["task_id"], created.task_id)
            self.assertIsNone(materialize_error)
            self.assertIsNotNone(materialized)
            self.assertEqual(materialized.target, "notes.txt")

    def test_can_replay_is_consistent_for_metadata_insufficient_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "rename-without-template"
            rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)

            undoable = list_recent_undoable_tasks(base)
            recent = list_recent_tasks(base)
            detail = show_task_detail(base, task_id)

            self.assertTrue(undoable.success)
            self.assertTrue(recent.success)
            self.assertTrue(detail.success)
            self.assertFalse(undoable.metadata["tasks"][0]["can_replay"])
            self.assertFalse(recent.metadata["tasks"][0]["can_replay"])
            self.assertFalse(detail.metadata["task"]["can_replay"])

    def test_show_task_detail_includes_redo_and_replay_capability_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")
            undo_task(base, created.task_id or "")

            result = show_task_detail(base, created.task_id or "")

            self.assertTrue(result.success)
            task = result.metadata["task"]
            self.assertTrue(task["can_redo"])
            self.assertTrue(task["can_replay"])
            self.assertEqual(task["undone_from_task_id"], created.task_id)

    def test_show_task_detail_returns_single_create_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")

            result = show_task_detail(base, created.task_id or "")

            self.assertTrue(result.success)
            task = result.metadata["task"]
            self.assertEqual(task["task_id"], created.task_id)
            self.assertEqual(task["action"], "create")
            self.assertEqual(task["resource_type"], "file")
            self.assertTrue(task["undoable"])
            self.assertEqual(task["items"][0]["created"], "notes.txt")

    def test_show_task_detail_returns_already_undone_task_as_not_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")
            undo_task(base, created.task_id or "")

            result = show_task_detail(base, created.task_id or "")

            self.assertTrue(result.success)
            self.assertFalse(result.metadata["task"]["undoable"])

    def test_show_task_detail_returns_grouped_task_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "rename-detail-task"
            rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)

            result = show_task_detail(base, task_id)

            self.assertTrue(result.success)
            task = result.metadata["task"]
            self.assertEqual(task["task_kind"], "grouped")
            self.assertEqual(task["item_count"], 2)
            self.assertEqual(task["items"][0]["source"], "a.txt")
            self.assertEqual(task["items"][0]["destination"], "doc-1.txt")

    def test_search_files_supports_glob_limit_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-1.txt")
            create_file(base, "report-2.txt")
            create_file(base, "notes.txt")

            result = search_files(base, {"name_glob": "report-*.txt", "limit": "1"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["report-1.txt"])
            self.assertEqual(result.metadata["limit"], 1)
            self.assertTrue(result.metadata["truncated"])
            self.assertEqual(result.metadata["match_count"], 1)
            self.assertEqual(result.metadata["matches"][0]["path"], "report-1.txt")

    def test_search_files_supports_path_glob_and_name_regex(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "reports")
            create_folder(base / "reports", "2026")
            create_file(base / "reports" / "2026", "invoice-01.txt")
            create_file(base / "reports" / "2026", "note.md")

            result = search_files(
                base,
                {
                    "path_glob": "reports/*/*.txt",
                    "name_regex": r"invoice-\d+\.txt",
                },
            )

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["reports/2026/invoice-01.txt"])
            self.assertTrue(result.metadata["recursive"])

    def test_search_files_supports_modified_within_days(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            recent = create_file(base, "recent.txt")
            stale = create_file(base, "stale.txt")
            self.assertTrue(recent.success)
            self.assertTrue(stale.success)
            old_timestamp = 946684800
            os.utime(base / "stale.txt", (old_timestamp, old_timestamp))

            result = search_files(base, {"modified_within_days": "1"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["recent.txt"])

    def test_recursive_search_limit_stops_without_scanning_full_tree(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "a-first")
            create_folder(base, "z-last")
            create_file(base / "a-first", "hit.txt")
            for index in range(20):
                folder_name = f"z-last-{index:02d}"
                create_folder(base, folder_name)
                create_file(base / folder_name, f"extra-{index}.txt")

            result = search_files(
                base,
                {
                    "path_contains": "a-first",
                    "suffix": "txt",
                    "limit": "1",
                },
            )

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["a-first/hit.txt"])
            self.assertEqual(result.metadata["scanned_count"], 23)
            self.assertEqual(result.metadata["evaluated_count"], 1)
            self.assertEqual(result.metadata["walked_directory_count"], 2)
            self.assertTrue(result.metadata["truncated"])

    def test_content_search_skips_large_files_with_explicit_protection(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            payload = "a" * (MAX_CONTENT_SEARCH_FILE_SIZE_BYTES + 1)
            (base / "large.txt").write_text(payload, encoding="utf-8")

            result = search_files(base, {"content_contains": "needle"})

            self.assertTrue(result.success)
            self.assertEqual(result.items, 0)
            self.assertEqual(result.metadata["evaluated_count"], 1)
            self.assertEqual(
                result.metadata["warning_counts"].get("content_too_large"),
                1,
            )

    def test_show_task_detail_returns_edit_item_with_edit_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            edited = edit_file_content(base, "notes.txt", "hello", "replace")

            result = show_task_detail(base, edited.task_id or "")

            self.assertTrue(result.success)
            item = result.metadata["task"]["items"][0]
            self.assertEqual(item["action"], "edit")
            self.assertEqual(item["target"], "notes.txt")
            self.assertEqual(item["edit_mode"], "replace")

    def test_show_task_detail_fails_for_nonexistent_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = show_task_detail(base, "missing-task")

            self.assertFalse(result.success)
            self.assertIn("No task found for task_id missing-task", result.message)

    def test_show_task_detail_fails_for_missing_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = show_task_detail(base, "   ")

            self.assertFalse(result.success)
            self.assertIn("non-empty task_id", result.message)

    def test_create_show_delete_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_file(base, "notes.txt")
            shown = show_file(base, "notes.txt")
            deleted = delete_file(base, "notes.txt")

            self.assertTrue(created.success)
            self.assertTrue(shown.success)
            self.assertTrue(deleted.success)
            self.assertFalse((base / "notes.txt").exists())

    def test_single_file_create_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_file(base, "notes.txt")
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertIsNotNone(created.task_id)
            self.assertTrue(restored.success)
            self.assertFalse((base / "notes.txt").exists())

    def test_single_file_create_is_undoable_by_explicit_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_file(base, "notes.txt")
            restored = undo_task(base, created.task_id or "")

            self.assertTrue(created.success)
            self.assertTrue(restored.success)
            self.assertEqual(restored.task_id, created.task_id)
            self.assertFalse((base / "notes.txt").exists())

    def test_single_folder_create_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_folder(base, "demo")
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertIsNotNone(created.task_id)
            self.assertTrue(restored.success)
            self.assertFalse((base / "demo").exists())

    def test_create_file_undo_blocks_when_created_file_was_modified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_file(base, "notes.txt")
            (base / "notes.txt").write_text("changed", encoding="utf-8")
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertFalse(restored.success)
            self.assertIn("recorded just-created state", restored.message)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "changed")

    def test_create_folder_undo_blocks_when_created_folder_is_no_longer_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_folder(base, "demo")
            create_file(base / "demo", "nested.txt")
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertFalse(restored.success)
            self.assertIn("recorded just-created state", restored.message)
            self.assertTrue((base / "demo" / "nested.txt").exists())

    def test_create_undo_blocks_when_created_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_file(base, "notes.txt")
            (base / "notes.txt").unlink()
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertFalse(restored.success)
            self.assertIn("Created target is missing", restored.message)
            self.assertFalse((base / "notes.txt").exists())

    def test_create_folder_undo_preflight_failure_causes_zero_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = create_folder(base, "demo")
            create_file(base / "demo", "nested.txt")
            restored = undo_last_task(base)

            self.assertTrue(created.success)
            self.assertFalse(restored.success)
            self.assertTrue((base / "demo").exists())
            self.assertTrue((base / "demo" / "nested.txt").exists())

    def test_delete_file_moves_to_trash_and_undo_restores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            deleted = delete_file(base, "notes.txt")

            self.assertTrue(deleted.success)
            self.assertIsNotNone(deleted.task_id)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue((base / ".folder_agent_runtime" / "journal.json").exists())
            restored = undo_last_task(base)
            self.assertTrue(restored.success)
            self.assertTrue((base / "notes.txt").exists())

    def test_delete_rolls_back_when_journal_persist_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            with mock.patch(
                "folder_core.operations._save_journal",
                side_effect=JournalError("disk full"),
            ):
                deleted = delete_file(base, "notes.txt")

            self.assertFalse(deleted.success)
            self.assertIn("rolled back", deleted.message)
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / ".folder_agent_runtime" / "trash" / "notes.txt").exists())

    def test_rename_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "old.txt")

            result = rename_file(base, "old.txt", "new.txt")

            self.assertTrue(result.success)
            self.assertTrue((base / "new.txt").exists())
            self.assertFalse((base / "old.txt").exists())

    def test_single_file_rename_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "old.txt")

            renamed = rename_file(base, "old.txt", "new.txt")
            restored = undo_last_task(base)

            self.assertTrue(renamed.success)
            self.assertIsNotNone(renamed.task_id)
            self.assertTrue(restored.success)
            self.assertTrue((base / "old.txt").exists())
            self.assertFalse((base / "new.txt").exists())

    def test_single_folder_rename_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo")
            create_file(base / "demo", "nested.txt")

            renamed = rename_folder(base, "demo", "archive")
            restored = undo_last_task(base)

            self.assertTrue(renamed.success)
            self.assertTrue(restored.success)
            self.assertTrue((base / "demo" / "nested.txt").exists())
            self.assertFalse((base / "archive").exists())

    def test_grouped_batch_rename_restores_all_items_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "rename-task-1"

            first = rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            second = rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual(restored.items, 2)
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "doc-1.txt").exists())
            self.assertFalse((base / "doc-2.txt").exists())

    def test_grouped_batch_rename_is_undoable_by_explicit_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "rename-task-explicit"

            rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)
            restored = undo_task(base, task_id)

            self.assertTrue(restored.success)
            self.assertEqual(restored.task_id, task_id)
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

    def test_rename_undo_runs_in_reverse_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "rename-task-2"
            rename_file(base, "a.txt", "doc-1.txt", task_id=task_id)
            rename_file(base, "b.txt", "doc-2.txt", task_id=task_id)

            with mock.patch(
                "folder_core.operations._rename_path",
                wraps=_rename_path,
            ) as rename_mock:
                restored = undo_last_task(base)

            self.assertTrue(restored.success)
            reverse_calls = [
                (call.args[0].name, call.args[1].name)
                for call in rename_mock.call_args_list
            ]
            self.assertEqual(reverse_calls[:2], [("doc-2.txt", "b.txt"), ("doc-1.txt", "a.txt")])

    def test_file_path_safety_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            escaped_name = f"{base.name}-escape.txt"

            result = create_file(base, f"../{escaped_name}")

            self.assertFalse(result.success)
            self.assertIn("single entry name", result.message)
            self.assertFalse((base.parent / escaped_name).exists())

    def test_copy_file_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            result = copy_file(base, "notes.txt", "notes-copy.txt")

            self.assertTrue(result.success)
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "notes-copy.txt").exists())

    def test_single_file_copy_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            copied = copy_file(base, "notes.txt", "notes-copy.txt")
            restored = undo_last_task(base)

            self.assertTrue(copied.success)
            self.assertIsNotNone(copied.task_id)
            self.assertTrue(restored.success)
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / "notes-copy.txt").exists())

    def test_move_file_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            result = move_file(base, "notes.txt", "archive.txt")

            self.assertTrue(result.success)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue((base / "archive.txt").exists())

    def test_single_file_move_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            moved = move_file(base, "notes.txt", "archive.txt")
            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertIsNotNone(moved.task_id)
            self.assertTrue(restored.success)
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / "archive.txt").exists())

    def test_move_file_to_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            result = move_file_to_folder(base, "notes.txt", "archive")

            self.assertTrue(result.success)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue((base / "archive" / "notes.txt").exists())

    def test_grouped_batch_move_restores_all_items_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            task_id = "move-task-1"

            first = move_file_to_folder(base, "a.txt", "archive", task_id=task_id)
            second = move_file_to_folder(base, "b.txt", "archive", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual(restored.items, 2)
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertFalse((base / "archive" / "b.txt").exists())

    def test_copy_file_to_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            result = copy_file_to_folder(base, "notes.txt", "archive")

            self.assertTrue(result.success)
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "archive" / "notes.txt").exists())

    def test_grouped_batch_file_copy_restores_all_outputs_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            task_id = "copy-task-1"

            first = copy_file_to_folder(base, "a.txt", "archive", task_id=task_id)
            second = copy_file_to_folder(base, "b.txt", "archive", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual(restored.items, 2)
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertFalse((base / "archive" / "b.txt").exists())

    def test_copy_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            result = copy_folder(base, "src", "backup")

            self.assertTrue(result.success)
            self.assertTrue((base / "src").exists())
            self.assertTrue((base / "backup" / "nested.txt").exists())

    def test_single_folder_copy_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            copied = copy_folder(base, "src", "backup")
            restored = undo_last_task(base)

            self.assertTrue(copied.success)
            self.assertIsNotNone(copied.task_id)
            self.assertTrue(restored.success)
            self.assertTrue((base / "src" / "nested.txt").exists())
            self.assertFalse((base / "backup").exists())

    def test_move_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            result = move_folder(base, "src", "archive")

            self.assertTrue(result.success)
            self.assertFalse((base / "src").exists())
            self.assertTrue((base / "archive" / "nested.txt").exists())

    def test_single_folder_move_is_undoable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            moved = move_folder(base, "src", "archive")
            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertTrue(restored.success)
            self.assertTrue((base / "src" / "nested.txt").exists())
            self.assertFalse((base / "archive").exists())

    def test_move_folder_to_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")
            create_folder(base, "archive")

            result = move_folder_to_folder(base, "src", "archive")

            self.assertTrue(result.success)
            self.assertFalse((base / "src").exists())
            self.assertTrue((base / "archive" / "src" / "nested.txt").exists())

    def test_copy_folder_to_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")
            create_folder(base, "archive")

            result = copy_folder_to_folder(base, "src", "archive")

            self.assertTrue(result.success)
            self.assertTrue((base / "src").exists())
            self.assertTrue((base / "archive" / "src" / "nested.txt").exists())

    def test_grouped_batch_folder_copy_restores_all_outputs_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_file(base / "demo-a", "nested.txt")
            create_file(base / "demo-b", "nested.txt")
            create_folder(base, "archive")
            task_id = "copy-folder-task-1"

            first = copy_folder_to_folder(base, "demo-a", "archive", task_id=task_id)
            second = copy_folder_to_folder(base, "demo-b", "archive", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual(restored.items, 2)
            self.assertTrue((base / "demo-a" / "nested.txt").exists())
            self.assertTrue((base / "demo-b" / "nested.txt").exists())
            self.assertFalse((base / "archive" / "demo-a").exists())
            self.assertFalse((base / "archive" / "demo-b").exists())

    def test_delete_folder_moves_non_empty_folder_to_trash_and_undo_restores(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            deleted = delete_folder(base, "src", force=False)

            self.assertTrue(deleted.success)
            self.assertFalse((base / "src").exists())
            restored = undo_last_task(base)
            self.assertTrue(restored.success)
            self.assertTrue((base / "src" / "nested.txt").exists())

    def test_grouped_batch_delete_restores_all_items_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            task_id = "batch-task-1"

            first = delete_file(base, "a.txt", task_id=task_id)
            second = delete_file(base, "b.txt", task_id=task_id)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            restored = undo_last_task(base)
            self.assertTrue(restored.success)
            self.assertEqual(restored.items, 2)
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

    def test_move_undo_runs_in_reverse_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            task_id = "move-task-2"
            move_file_to_folder(base, "a.txt", "archive", task_id=task_id)
            move_file_to_folder(base, "b.txt", "archive", task_id=task_id)

            with mock.patch(
                "folder_core.operations._move_path",
                wraps=_move_path,
            ) as move_mock:
                restored = undo_last_task(base)

            self.assertTrue(restored.success)
            reverse_calls = [
                (call.args[0].name, call.args[1].name)
                for call in move_mock.call_args_list
            ]
            self.assertEqual(reverse_calls[:2], [("b.txt", "b.txt"), ("a.txt", "a.txt")])

    def test_copy_or_move_fails_when_target_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_file(base, "notes-copy.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "notes.txt")
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")
            create_folder(base / "archive", "src")

            copied = copy_file(base, "notes.txt", "notes-copy.txt")
            moved = move_file(base, "notes.txt", "notes-copy.txt")
            moved_to_folder = move_file_to_folder(base, "notes.txt", "archive")
            copied_to_folder = copy_file_to_folder(base, "notes.txt", "archive")
            copied_folder_to_folder = copy_folder_to_folder(base, "src", "archive")

            self.assertFalse(copied.success)
            self.assertFalse(moved.success)
            self.assertFalse(moved_to_folder.success)
            self.assertFalse(copied_to_folder.success)
            self.assertFalse(copied_folder_to_folder.success)
            self.assertIn("already exists", copied.message)
            self.assertIn("already exists", moved.message)
            self.assertIn("already exists", moved_to_folder.message)
            self.assertIn("already exists", copied_to_folder.message)
            self.assertIn("already exists", copied_folder_to_folder.message)

    def test_copy_or_move_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            escaped_name = f"{base.name}-escape.txt"
            escaped_dir = f"{base.name}-archive"
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            copied = copy_file(base, "notes.txt", f"../{escaped_name}")
            moved = move_file(base, "../notes.txt", "archive.txt")
            moved_to_folder = move_file_to_folder(base, "notes.txt", f"../{escaped_dir}")

            self.assertFalse(copied.success)
            self.assertFalse(moved.success)
            self.assertFalse(moved_to_folder.success)
            self.assertFalse((base.parent / escaped_name).exists())

    def test_copy_folder_to_descendant_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_folder(base / "src", "child")

            result = copy_folder_to_folder(base, "src", "src")

            self.assertFalse(result.success)
            self.assertIn("child folders", result.message)

    def test_search_files_by_name_contains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "summary.txt")

            result = search_files(base, {"name_contains": "report"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["report.txt"])
            self.assertEqual(result.items, 1)

    def test_search_files_by_suffix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "image.png")

            result = search_files(base, {"suffix": "txt"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["report.txt"])

    def test_search_files_by_name_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "summary.txt")

            result = search_files(base, {"name_prefix": "rep"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["report.txt"])

    def test_search_files_supports_recursive_path_content_and_size_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            reports = base / "reports"
            reports.mkdir()
            (reports / "invoice.txt").write_text("invoice content", encoding="utf-8")
            (base / "notes.txt").write_text("note", encoding="utf-8")

            result = search_files(
                base,
                {
                    "path_contains": "reports",
                    "content_contains": "invoice",
                    "min_size_bytes": "10",
                    "depth_lte": "1",
                },
            )

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["reports/invoice.txt"])

    def test_search_folders_by_name_contains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-archive")
            create_folder(base, "scratch")

            result = search_folders(base, {"name_contains": "demo"})

            self.assertTrue(result.success)
            self.assertEqual(result.folders, ["demo-archive"])

    def test_search_folders_by_exact_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-archive")
            create_folder(base, "demo-scratch")

            result = search_folders(base, {"name_equals": "demo-archive"})

            self.assertTrue(result.success)
            self.assertEqual(result.folders, ["demo-archive"])

    def test_search_folders_supports_recursive_path_filters(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "projects")
            create_folder(base / "projects", "demo-archive")

            result = search_folders(
                base,
                {"path_contains": "projects", "name_prefix": "demo", "depth_gte": "1"},
            )

            self.assertTrue(result.success)
            self.assertEqual(result.folders, ["projects/demo-archive"])

    def test_search_empty_result_is_structured(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")

            result = search_files(base, {"suffix": "md"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, [])
            self.assertEqual(result.items, 0)
            self.assertIn("No matching files found", result.message)

    def test_write_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = edit_file_content(base, "notes.txt", "hello", "write")

            self.assertTrue(result.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_undo_after_write_restores_missing_file_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            edited = edit_file_content(base, "notes.txt", "hello", "write")
            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertTrue(restored.success)
            self.assertFalse((base / "notes.txt").exists())

    def test_show_task_detail_uses_runtime_state_when_journal_absent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            save_task_runtime(
                base,
                TaskRuntimeRecord(
                    task_id="paused-flow-task",
                    base_path=str(base),
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_move",
                    summary="search then move",
                    status="paused",
                    message="Task paused before step step-2.",
                    created_at="2026-03-25T00:00:00+00:00",
                    updated_at="2026-03-25T00:00:01+00:00",
                    current_step_index=1,
                    total_steps=2,
                    bindings={"search_results": ["report.txt"]},
                    step_results=[
                        {
                            "step_id": "step-1",
                            "action": "search",
                            "resource_type": "file",
                            "status": "executed",
                            "message": "Found 1 matching file(s).",
                            "summary": "search files",
                            "files": ["report.txt"],
                        }
                    ],
                    serialized_task={"action": "flow", "resource_type": "file", "steps": []},
                ),
            )

            result = show_task_detail(base, "paused-flow-task")

            self.assertTrue(result.success)
            task = result.metadata["task"]
            self.assertEqual(task["status"], "paused")
            self.assertTrue(task["can_resume"])
            self.assertEqual(task["runtime"]["completed_steps"], 1)

    def test_list_recent_tasks_includes_runtime_only_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            save_task_runtime(
                base,
                TaskRuntimeRecord(
                    task_id="paused-flow-task",
                    base_path=str(base),
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_move",
                    summary="search then move",
                    status="paused",
                    message="Task paused before step step-2.",
                    created_at="2026-03-25T00:00:00+00:00",
                    updated_at="2026-03-25T00:00:01+00:00",
                    current_step_index=1,
                    total_steps=2,
                    bindings={"search_results": ["report.txt"]},
                    step_results=[],
                    serialized_task={"action": "flow", "resource_type": "file", "steps": []},
                ),
            )

            result = list_recent_tasks(base)

            self.assertTrue(result.success)
            self.assertEqual(result.metadata["tasks"][0]["task_id"], "paused-flow-task")
            self.assertEqual(result.metadata["tasks"][0]["status"], "paused")
            self.assertTrue(result.metadata["tasks"][0]["can_resume"])

    def test_append_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            result = edit_file_content(base, "notes.txt", " world", "append")

            self.assertTrue(result.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello world")

    def test_undo_after_append_restores_prior_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            edited = edit_file_content(base, "notes.txt", " world", "append")
            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertTrue(restored.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_undo_after_grouped_batch_append_restores_all_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            task_id = "batch-edit-task"
            first = edit_file_content(base, "a.txt", "!", "append", task_id=task_id)
            second = edit_file_content(base, "b.txt", "!", "append", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_undo_after_grouped_batch_write_restores_existing_and_removes_new_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            (base / "a.txt").write_text("A", encoding="utf-8")

            task_id = "batch-write-task"
            first = edit_file_content(base, "a.txt", "hello", "write", task_id=task_id)
            second = edit_file_content(base, "b.txt", "hello", "write", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "b.txt").exists())

    def test_undo_after_grouped_batch_replace_restores_all_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            task_id = "batch-replace-task"
            first = edit_file_content(base, "a.txt", "hello", "replace", task_id=task_id)
            second = edit_file_content(base, "b.txt", "hello", "replace", task_id=task_id)
            restored = undo_last_task(base)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertTrue(restored.success)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_replace_or_update_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            result = edit_file_content(base, "notes.txt", "hello", "replace")

            self.assertTrue(result.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_undo_after_replace_restores_prior_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            edited = edit_file_content(base, "notes.txt", "hello", "replace")
            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertTrue(restored.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "old")

    def test_replace_requires_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = edit_file_content(base, "notes.txt", "hello", "replace")

            self.assertFalse(result.success)
            self.assertIn("requires an existing file", result.message)
            self.assertFalse((base / "notes.txt").exists())

    def test_editing_directory_target_returns_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "notes.txt")

            result = edit_file_content(base, "notes.txt", "hello", "write")

            self.assertFalse(result.success)
            self.assertIn("directory target", result.message)

    def test_editing_file_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            escaped_name = f"{base.name}-escape.txt"

            result = edit_file_content(base, f"../{escaped_name}", "hello", "write")

            self.assertFalse(result.success)
            self.assertIn("single entry name", result.message)
            self.assertFalse((base.parent / escaped_name).exists())

    def test_undo_fails_without_journal_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = undo_last_task(base)

            self.assertFalse(result.success)
            self.assertIn("No undoable task", result.message)

    def test_undo_by_task_id_fails_for_nonexistent_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = undo_task(base, "missing-task")

            self.assertFalse(result.success)
            self.assertIn("No undoable task found for task_id missing-task", result.message)

    def test_undo_by_task_id_fails_for_already_undone_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")
            first_restore = undo_task(base, created.task_id or "")
            second_restore = undo_task(base, created.task_id or "")

            self.assertTrue(first_restore.success)
            self.assertFalse(second_restore.success)
            self.assertIn("no longer undoable", second_restore.message)

    def test_undo_by_task_id_fails_for_malformed_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = undo_task(base, "   ")

            self.assertFalse(result.success)
            self.assertIn("non-empty task_id", result.message)

    def test_undo_fails_when_original_path_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            deleted = delete_file(base, "notes.txt")
            (base / "notes.txt").write_text("", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(deleted.success)
            self.assertFalse(restored.success)
            self.assertIn("already exists", restored.message)

    def test_rename_undo_blocks_when_original_path_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "old.txt")
            renamed = rename_file(base, "old.txt", "new.txt")
            (base / "old.txt").write_text("", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(renamed.success)
            self.assertFalse(restored.success)
            self.assertIn("already exists", restored.message)
            self.assertTrue((base / "old.txt").exists())
            self.assertTrue((base / "new.txt").exists())

    def test_move_undo_blocks_when_original_path_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            (base / "notes.txt").write_text("", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("already exists", restored.message)
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "archive.txt").exists())

    def test_rename_undo_blocks_when_renamed_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "old.txt")
            renamed = rename_file(base, "old.txt", "new.txt")
            (base / "new.txt").unlink()

            restored = undo_last_task(base)

            self.assertTrue(renamed.success)
            self.assertFalse(restored.success)
            self.assertIn("missing", restored.message)
            self.assertFalse((base / "old.txt").exists())
            self.assertFalse((base / "new.txt").exists())

    def test_move_undo_blocks_when_moved_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            (base / "archive.txt").unlink()

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("Moved target is missing", restored.message)
            self.assertFalse((base / "notes.txt").exists())
            self.assertFalse((base / "archive.txt").exists())

    def test_edit_undo_blocks_when_file_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            edited = edit_file_content(base, "notes.txt", "hello", "write")
            (base / "notes.txt").unlink()

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("Edited file is missing", restored.message)

    def test_edit_undo_blocks_when_file_state_has_drifted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            edited = edit_file_content(base, "notes.txt", "hello", "replace")
            (base / "notes.txt").write_text("tampered", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("no longer matches", restored.message)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "tampered")

    def test_edit_undo_blocks_when_journal_metadata_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            edited = edit_file_content(base, "notes.txt", "hello", "write")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["content_after"] = None
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("missing recovery metadata", restored.message)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_edit_undo_blocks_when_file_existed_before_metadata_has_invalid_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            edited = edit_file_content(base, "notes.txt", "hello", "write")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["file_existed_before"] = "false"
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid file_existed_before metadata", restored.message)
            self.assertTrue((base / "notes.txt").exists())
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_edit_undo_blocks_when_content_before_metadata_has_invalid_type(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            edited = edit_file_content(base, "notes.txt", "hello", "replace")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["content_before"] = 123
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid content_before metadata", restored.message)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_edit_undo_blocks_when_content_before_metadata_is_null_for_existing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            edited = edit_file_content(base, "notes.txt", "hello", "replace")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["content_before"] = None
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(edited.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid content_before metadata", restored.message)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_copy_undo_blocks_when_copied_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            copied = copy_file(base, "notes.txt", "notes-copy.txt")
            self.assertTrue(copied.success)
            (base / "notes-copy.txt").unlink()

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("Copied target is missing", restored.message)
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / "notes-copy.txt").exists())

    def test_copy_undo_blocks_when_copied_target_was_modified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            copied = copy_file(base, "notes.txt", "notes-copy.txt")
            self.assertTrue(copied.success)
            (base / "notes-copy.txt").write_text("changed", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("recorded copied-state metadata", restored.message)
            self.assertEqual((base / "notes-copy.txt").read_text(encoding="utf-8"), "changed")

    def test_grouped_copy_undo_blocks_with_zero_mutation_on_preflight_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            task_id = "copy-task-2"

            first = copy_file_to_folder(base, "a.txt", "archive", task_id=task_id)
            second = copy_file_to_folder(base, "b.txt", "archive", task_id=task_id)
            self.assertTrue(first.success)
            self.assertTrue(second.success)
            (base / "archive" / "b.txt").write_text("changed", encoding="utf-8")

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("recorded copied-state metadata", restored.message)
            self.assertTrue((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())

    def test_folder_copy_undo_blocks_when_copied_target_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            copied = copy_folder(base, "src", "backup")
            self.assertTrue(copied.success)
            shutil.rmtree(base / "backup")

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("Copied target is missing", restored.message)
            self.assertTrue((base / "src" / "nested.txt").exists())
            self.assertFalse((base / "backup").exists())

    def test_folder_copy_undo_blocks_when_copied_subtree_was_modified(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            copied = copy_folder(base, "src", "backup")
            self.assertTrue(copied.success)
            create_file(base / "backup", "extra.txt")

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("copied folder subtree no longer matches", restored.message)
            self.assertTrue((base / "backup" / "nested.txt").exists())
            self.assertTrue((base / "backup" / "extra.txt").exists())

    def test_grouped_folder_copy_undo_blocks_with_zero_mutation_on_preflight_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_file(base / "demo-a", "nested.txt")
            create_file(base / "demo-b", "nested.txt")
            create_folder(base, "archive")
            task_id = "copy-folder-task-2"

            first = copy_folder_to_folder(base, "demo-a", "archive", task_id=task_id)
            second = copy_folder_to_folder(base, "demo-b", "archive", task_id=task_id)
            self.assertTrue(first.success)
            self.assertTrue(second.success)
            create_file(base / "archive" / "demo-b", "extra.txt")

            restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("copied folder subtree no longer matches", restored.message)
            self.assertTrue((base / "archive" / "demo-a" / "nested.txt").exists())
            self.assertTrue((base / "archive" / "demo-b" / "nested.txt").exists())

    def test_folder_copy_undo_rolls_back_when_journal_persist_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            (base / "src" / "nested.txt").write_text("hello", encoding="utf-8")

            copied = copy_folder(base, "src", "backup")
            self.assertTrue(copied.success)

            with mock.patch(
                "folder_core.operations._save_journal",
                side_effect=[JournalError("disk full"), None],
            ):
                restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("rolled back", restored.message)
            self.assertTrue((base / "backup" / "nested.txt").exists())
            self.assertEqual(
                (base / "backup" / "nested.txt").read_text(encoding="utf-8"),
                "hello",
            )

    def test_create_file_undo_rolls_back_when_journal_persist_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_file(base, "notes.txt")
            self.assertTrue(created.success)

            with mock.patch(
                "folder_core.operations._save_journal",
                side_effect=[JournalError("disk full"), None],
            ):
                restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("rolled back", restored.message)
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "notes.txt").is_file())
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "")

    def test_create_folder_undo_rolls_back_when_journal_persist_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            created = create_folder(base, "demo")
            self.assertTrue(created.success)

            with mock.patch(
                "folder_core.operations._save_journal",
                side_effect=[JournalError("disk full"), None],
            ):
                restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("rolled back", restored.message)
            self.assertTrue((base / "demo").exists())
            self.assertTrue((base / "demo").is_dir())
            self.assertEqual(list((base / "demo").iterdir()), [])

    def test_rename_undo_blocks_when_journal_source_path_escapes_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            escaped_name = f"{base.name}-escape.txt"
            create_file(base, "old.txt")
            renamed = rename_file(base, "old.txt", "new.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = str(base.parent / escaped_name)
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(renamed.success)
            self.assertFalse(restored.success)
            self.assertIn("escapes the allowed base", restored.message)
            self.assertFalse((base.parent / escaped_name).exists())
            self.assertTrue((base / "new.txt").exists())
            self.assertFalse((base / "old.txt").exists())

    def test_move_undo_blocks_when_journal_targets_internal_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = str(base / ".folder_agent_runtime" / "notes.txt")
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("internal agent runtime", restored.message)
            self.assertTrue((base / "archive.txt").exists())
            self.assertFalse((base / ".folder_agent_runtime" / "notes.txt").exists())

    def test_move_undo_blocks_when_resource_type_metadata_is_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["resource_type"] = "weird"
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid resource_type metadata", restored.message)
            self.assertTrue((base / "archive.txt").exists())
            self.assertFalse((base / "notes.txt").exists())

    def test_move_undo_blocks_when_recovery_path_metadata_is_not_a_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["recovery_path"] = 123
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid recovery_path metadata", restored.message)
            self.assertTrue((base / "archive.txt").exists())
            self.assertFalse((base / "notes.txt").exists())

    def test_move_undo_blocks_when_source_path_metadata_is_not_a_string(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            moved = move_file(base, "notes.txt", "archive.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = 123
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(moved.success)
            self.assertFalse(restored.success)
            self.assertIn("invalid source_path metadata", restored.message)
            self.assertTrue((base / "archive.txt").exists())
            self.assertFalse((base / "notes.txt").exists())

    def test_delete_undo_blocks_when_journal_source_path_escapes_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            escaped_name = f"{base.name}-escape.txt"
            create_file(base, "notes.txt")
            deleted = delete_file(base, "notes.txt")
            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["source_path"] = str(base.parent / escaped_name)
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            restored = undo_last_task(base)

            self.assertTrue(deleted.success)
            self.assertFalse(restored.success)
            self.assertIn("escapes the allowed base", restored.message)
            self.assertFalse((base.parent / escaped_name).exists())
            self.assertFalse((base / "notes.txt").exists())

    def test_undo_reports_corrupted_journal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runtime = base / ".folder_agent_runtime"
            runtime.mkdir()
            (runtime / "journal.json").write_text("{not-json}", encoding="utf-8")

            result = undo_last_task(base)

            self.assertFalse(result.success)
            self.assertIn("corrupted", result.message.lower())

    def test_delete_fails_when_journal_is_corrupted(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            runtime = base / ".folder_agent_runtime"
            runtime.mkdir(exist_ok=True)
            (runtime / "journal.json").write_text("{not-json}", encoding="utf-8")

            result = delete_file(base, "notes.txt")

            self.assertFalse(result.success)
            self.assertIn("corrupted", result.message.lower())
            self.assertTrue((base / "notes.txt").exists())

    def test_undo_rolls_back_when_journal_persist_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            deleted = delete_file(base, "notes.txt")
            trash_path = Path(deleted.metadata["trash_path"])

            with mock.patch(
                "folder_core.operations._save_journal",
                side_effect=JournalError("disk full"),
            ):
                restored = undo_last_task(base)

            self.assertFalse(restored.success)
            self.assertIn("rolled back", restored.message)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue(trash_path.exists())

    def test_editing_binary_file_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "blob.bin").write_bytes(b"\x00\x01\x02")

            result = edit_file_content(base, "blob.bin", "hello", "write")

            self.assertFalse(result.success)
            self.assertIn("binary file content", result.message)

    def test_editing_non_utf8_file_is_blocked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "legacy.txt").write_bytes(b"\xff\xfehello")

            result = edit_file_content(base, "legacy.txt", "hello", "append")

            self.assertFalse(result.success)
            self.assertIn("non-UTF-8", result.message)

    def test_search_rejects_unknown_filter_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")

            result = search_files(base, {"prefix": "rep"})

            self.assertFalse(result.success)
            self.assertIn("Unsupported filter keys", result.message)

    def test_search_requires_directory_base(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")

            result = search_files(base / "report.txt", {"suffix": "txt"})

            self.assertFalse(result.success)
            self.assertIn("not a directory", result.message)

    def test_suffix_filter_does_not_match_plain_name_without_extension(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "txt")

            result = search_files(base, {"suffix": "txt"})

            self.assertTrue(result.success)
            self.assertEqual(result.files, ["report.txt"])


if __name__ == "__main__":
    unittest.main()
