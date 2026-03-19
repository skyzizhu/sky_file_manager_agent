import tempfile
import unittest
from pathlib import Path
from unittest import mock

from folder_core.operations import (
    JournalError,
    copy_file,
    copy_folder,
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
    search_files,
    search_folders,
    show_file,
    undo_last_task,
)


class FileOperationTests(unittest.TestCase):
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

    def test_file_path_safety_rejects_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = create_file(base, "../escape.txt")

            self.assertFalse(result.success)
            self.assertIn("single entry name", result.message)
            self.assertFalse((base.parent / "escape.txt").exists())

    def test_copy_file_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            result = copy_file(base, "notes.txt", "notes-copy.txt")

            self.assertTrue(result.success)
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "notes-copy.txt").exists())

    def test_move_file_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            result = move_file(base, "notes.txt", "archive.txt")

            self.assertTrue(result.success)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue((base / "archive.txt").exists())

    def test_move_file_to_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            result = move_file_to_folder(base, "notes.txt", "archive")

            self.assertTrue(result.success)
            self.assertFalse((base / "notes.txt").exists())
            self.assertTrue((base / "archive" / "notes.txt").exists())

    def test_copy_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            result = copy_folder(base, "src", "backup")

            self.assertTrue(result.success)
            self.assertTrue((base / "src").exists())
            self.assertTrue((base / "backup" / "nested.txt").exists())

    def test_move_folder_success(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            result = move_folder(base, "src", "archive")

            self.assertTrue(result.success)
            self.assertFalse((base / "src").exists())
            self.assertTrue((base / "archive" / "nested.txt").exists())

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

    def test_copy_or_move_fails_when_target_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_file(base, "notes-copy.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "notes.txt")

            copied = copy_file(base, "notes.txt", "notes-copy.txt")
            moved = move_file(base, "notes.txt", "notes-copy.txt")
            moved_to_folder = move_file_to_folder(base, "notes.txt", "archive")

            self.assertFalse(copied.success)
            self.assertFalse(moved.success)
            self.assertFalse(moved_to_folder.success)
            self.assertIn("already exists", copied.message)
            self.assertIn("already exists", moved.message)
            self.assertIn("already exists", moved_to_folder.message)

    def test_copy_or_move_rejects_path_escape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            copied = copy_file(base, "notes.txt", "../escape.txt")
            moved = move_file(base, "../notes.txt", "archive.txt")
            moved_to_folder = move_file_to_folder(base, "notes.txt", "../archive")

            self.assertFalse(copied.success)
            self.assertFalse(moved.success)
            self.assertFalse(moved_to_folder.success)
            self.assertFalse((base.parent / "escape.txt").exists())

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

    def test_search_folders_by_name_contains(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-archive")
            create_folder(base, "scratch")

            result = search_folders(base, {"name_contains": "demo"})

            self.assertTrue(result.success)
            self.assertEqual(result.folders, ["demo-archive"])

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

    def test_append_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            result = edit_file_content(base, "notes.txt", " world", "append")

            self.assertTrue(result.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello world")

    def test_replace_or_update_file_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            result = edit_file_content(base, "notes.txt", "hello", "replace")

            self.assertTrue(result.success)
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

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

            result = edit_file_content(base, "../escape.txt", "hello", "write")

            self.assertFalse(result.success)
            self.assertIn("single entry name", result.message)
            self.assertFalse((base.parent / "escape.txt").exists())

    def test_undo_fails_without_journal_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            result = undo_last_task(base)

            self.assertFalse(result.success)
            self.assertIn("No undoable task", result.message)

    def test_undo_fails_when_original_path_already_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            deleted = delete_file(base, "notes.txt")
            create_file(base, "notes.txt")

            restored = undo_last_task(base)

            self.assertTrue(deleted.success)
            self.assertFalse(restored.success)
            self.assertIn("already exists", restored.message)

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
            runtime.mkdir()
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
