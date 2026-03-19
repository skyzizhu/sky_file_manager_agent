import unittest

from folder_agent.intents import infer_intent


class UnderstandingLayerTests(unittest.TestCase):
    def test_detects_folder_create_intent(self) -> None:
        intent = infer_intent("Create folder Demo-App")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "Demo-App")

    def test_detects_file_create_intent(self) -> None:
        intent = infer_intent("Create file notes.txt")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.target, "notes.txt")

    def test_detects_file_listing_request(self) -> None:
        intent = infer_intent("List files in this directory")

        self.assertEqual(intent.action, "list")
        self.assertEqual(intent.resource_type, "file")

    def test_infers_file_transfer_without_explicit_resource_word(self) -> None:
        intent = infer_intent("Copy notes.txt to notes-copy.txt")

        self.assertEqual(intent.action, "copy")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.target, "notes.txt")
        self.assertEqual(intent.new_target, "notes-copy.txt")

    def test_detects_search_files_by_name_contains(self) -> None:
        intent = infer_intent("Search files named report")

        self.assertEqual(intent.action, "search")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters["name_contains"], "report")

    def test_detects_search_files_by_suffix(self) -> None:
        intent = infer_intent("Find files with .txt")

        self.assertEqual(intent.action, "search")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters["suffix"], "txt")

    def test_detects_search_folders_by_name_filter(self) -> None:
        intent = infer_intent("Filter folders by name demo")

        self.assertEqual(intent.action, "search")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.filters["name_contains"], "demo")

    def test_detects_write_edit_request(self) -> None:
        intent = infer_intent('Write "hello" to file notes.txt')

        self.assertEqual(intent.action, "edit")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.target, "notes.txt")
        self.assertEqual(intent.content, "hello")
        self.assertEqual(intent.edit_mode, "write")

    def test_detects_append_edit_request(self) -> None:
        intent = infer_intent('Append " world" to file notes.txt')

        self.assertEqual(intent.action, "edit")
        self.assertEqual(intent.edit_mode, "append")
        self.assertEqual(intent.content, " world")

    def test_write_request_keeps_unquoted_content_with_to_phrase(self) -> None:
        intent = infer_intent("Write hello to world to file notes.txt")

        self.assertEqual(intent.action, "edit")
        self.assertEqual(intent.target, "notes.txt")
        self.assertEqual(intent.content, "hello to world")

    def test_append_request_keeps_unquoted_content_with_to_phrase(self) -> None:
        intent = infer_intent("Append hello to world to file notes.txt")

        self.assertEqual(intent.action, "edit")
        self.assertEqual(intent.target, "notes.txt")
        self.assertEqual(intent.content, "hello to world")

    def test_detects_replace_edit_request(self) -> None:
        intent = infer_intent('Update file notes.txt with "hello"')

        self.assertEqual(intent.action, "edit")
        self.assertEqual(intent.edit_mode, "replace")
        self.assertEqual(intent.target, "notes.txt")

    def test_detects_undo_last_task_request(self) -> None:
        intent = infer_intent("Undo last task")

        self.assertEqual(intent.action, "undo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "last")

    def test_detects_batch_delete_with_explicit_targets(self) -> None:
        intent = infer_intent("Batch delete files notes.txt, archive.txt")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "delete")
        self.assertEqual(intent.batch_targets, ["notes.txt", "archive.txt"])

    def test_detects_batch_move_with_filter_materialization(self) -> None:
        intent = infer_intent("Batch move files by suffix txt to archive")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "move")
        self.assertEqual(intent.filters, {"suffix": "txt"})
        self.assertEqual(intent.new_target, "archive")

    def test_batch_explicit_targets_preserve_commas_inside_quotes(self) -> None:
        intent = infer_intent('Batch delete files "Q1,final.txt", notes.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_targets, ["Q1,final.txt", "notes.txt"])

    def test_batch_explicit_targets_preserve_and_inside_quotes(self) -> None:
        intent = infer_intent('Batch delete files "A and B.txt", notes.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_targets, ["A and B.txt", "notes.txt"])

    def test_batch_explicit_unquoted_and_splits_file_targets(self) -> None:
        intent = infer_intent("Batch delete files a.txt and b.txt")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])

    def test_detects_search_then_move_flow(self) -> None:
        intent = infer_intent("Search files with .txt then move them to archive")

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_move")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters, {"suffix": "txt"})
        self.assertEqual(intent.new_target, "archive")

    def test_detects_search_then_delete_flow(self) -> None:
        intent = infer_intent("Find folders with demo in the name and delete them")

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_delete")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.filters, {"name_contains": "demo"})

    def test_unknown_request_stays_structured(self) -> None:
        intent = infer_intent("Compress everything from last week")

        self.assertEqual(intent.action, "unknown")
        self.assertIn("Supported actions", intent.reason)


if __name__ == "__main__":
    unittest.main()
