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

    def test_detects_search_files_with_recursive_metadata_filters(self) -> None:
        intent = infer_intent(
            "Search files with path contains reports and content contains invoice and larger than 10"
        )

        self.assertEqual(intent.action, "search")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters["path_contains"], "reports")
        self.assertEqual(intent.filters["content_contains"], "invoice")
        self.assertEqual(intent.filters["min_size_bytes"], "10")

    def test_detects_search_files_with_glob_regex_and_limit_filters(self) -> None:
        intent = infer_intent(
            "Search files with name glob report-*.txt and path glob reports/*/*.txt and name regex ^report and first 5"
        )

        self.assertEqual(intent.action, "search")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters["name_glob"], "report-*.txt")
        self.assertEqual(intent.filters["path_glob"], "reports/*/*.txt")
        self.assertEqual(intent.filters["name_regex"], "^report")
        self.assertEqual(intent.filters["limit"], "5")

    def test_detects_rule_application_request_with_overrides(self) -> None:
        intent = infer_intent("Apply rule archive_txt for files with suffix md to archive")

        self.assertEqual(intent.action, "apply")
        self.assertEqual(intent.resource_type, "rule")
        self.assertEqual(intent.target, "archive_txt")
        self.assertEqual(intent.filters, {"suffix": "md"})
        self.assertEqual(intent.new_target, "archive")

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

    def test_detects_recent_undoable_task_listing_request(self) -> None:
        intent = infer_intent("List recent undoable tasks")

        self.assertEqual(intent.action, "list")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "recent_undoable")

    def test_detects_recent_task_listing_request(self) -> None:
        intent = infer_intent("List recent tasks")

        self.assertEqual(intent.action, "list")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "recent_all")

    def test_detects_explicit_undo_by_task_id_request(self) -> None:
        intent = infer_intent("Undo task batch-write-task")

        self.assertEqual(intent.action, "undo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_detects_redo_last_undone_task_request(self) -> None:
        intent = infer_intent("Redo last undone task")

        self.assertEqual(intent.action, "redo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "last_undone")

    def test_detects_explicit_redo_by_task_id_request(self) -> None:
        intent = infer_intent("Redo task batch-write-task")

        self.assertEqual(intent.action, "redo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_detects_explicit_replay_by_task_id_request(self) -> None:
        intent = infer_intent("Replay task batch-write-task")

        self.assertEqual(intent.action, "replay")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_detects_task_detail_request_by_task_id(self) -> None:
        intent = infer_intent("Show task batch-write-task")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_detects_health_diagnostic_request(self) -> None:
        intent = infer_intent("Show health")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "health")

    def test_detects_metrics_diagnostic_request(self) -> None:
        intent = infer_intent("Show metrics")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "metrics")

    def test_detects_system_dashboard_request(self) -> None:
        intent = infer_intent("Show system dashboard")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "system")

    def test_detects_orchestration_dashboard_request(self) -> None:
        intent = infer_intent("Show orchestration dashboard")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "orchestration")

    def test_detects_retry_orchestration_request(self) -> None:
        intent = infer_intent("Retry orchestration orch-123")

        self.assertEqual(intent.action, "retry")
        self.assertEqual(intent.resource_type, "orchestration")
        self.assertEqual(intent.target, "orch-123")

    def test_detects_compensate_orchestration_request(self) -> None:
        intent = infer_intent("Compensate orchestration orch-456")

        self.assertEqual(intent.action, "compensate")
        self.assertEqual(intent.resource_type, "orchestration")
        self.assertEqual(intent.target, "orch-456")

    def test_detects_confirm_orchestration_receipt_request(self) -> None:
        intent = infer_intent("Confirm receipt for orchestration orch-789")

        self.assertEqual(intent.action, "confirm")
        self.assertEqual(intent.resource_type, "orchestration")
        self.assertEqual(intent.target, "orch-789")

    def test_detects_capacity_report_request(self) -> None:
        intent = infer_intent("Show capacity")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "capacity")

    def test_detects_asset_catalog_request(self) -> None:
        intent = infer_intent("Show asset catalog")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "assets")

    def test_detects_retention_report_request(self) -> None:
        intent = infer_intent("Show retention report")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "retention")

    def test_detects_boundary_report_request(self) -> None:
        intent = infer_intent("Show boundaries")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "boundaries")

    def test_detects_distribution_report_request(self) -> None:
        intent = infer_intent("Show delivery status")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "distribution")

    def test_detects_stability_report_request(self) -> None:
        intent = infer_intent("Show stability report")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "stability")

    def test_detects_task_diagnostics_request(self) -> None:
        intent = infer_intent("Show diagnostics for task batch-write-task")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "batch-write-task")

    def test_detects_workbench_diagnostic_request(self) -> None:
        intent = infer_intent("Show workbench")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "workbench")

    def test_detects_inbox_diagnostic_request(self) -> None:
        intent = infer_intent("Show inbox")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "inbox")

    def test_detects_recovery_center_diagnostic_request(self) -> None:
        intent = infer_intent("Show recovery center")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "recovery")

    def test_detects_schedule_dashboard_diagnostic_request(self) -> None:
        intent = infer_intent("Show schedule dashboard")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "schedule")

    def test_detects_governance_diagnostic_request(self) -> None:
        intent = infer_intent("Show governance")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "governance")

    def test_detects_interop_diagnostic_request(self) -> None:
        intent = infer_intent("Show external connectors")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "interop")

    def test_detects_rule_creation_request(self) -> None:
        intent = infer_intent(
            "Create rule archive_txt as search files with suffix txt then move them to archive"
        )

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "rule")
        self.assertEqual(intent.target, "archive_txt")
        self.assertIn('"action": "flow"', intent.content or "")

    def test_detects_rule_application_request(self) -> None:
        intent = infer_intent("Apply rule archive_txt")

        self.assertEqual(intent.action, "apply")
        self.assertEqual(intent.resource_type, "rule")
        self.assertEqual(intent.target, "archive_txt")

    def test_detects_template_application_request(self) -> None:
        intent = infer_intent(
            "Apply template archive_files_by_suffix for files with suffix txt to archive"
        )

        self.assertEqual(intent.action, "apply")
        self.assertEqual(intent.resource_type, "template")
        self.assertEqual(intent.target, "archive_files_by_suffix")
        self.assertEqual(intent.filters, {"suffix": "txt"})
        self.assertEqual(intent.new_target, "archive")

    def test_detects_recent_move_template_application_request(self) -> None:
        intent = infer_intent(
            "Apply template move_recent_files_to_folder for files modified within 7 days and suffix log to archive"
        )

        self.assertEqual(intent.action, "apply")
        self.assertEqual(intent.resource_type, "template")
        self.assertEqual(intent.target, "move_recent_files_to_folder")
        self.assertEqual(intent.filters["modified_within_days"], "7")
        self.assertEqual(intent.filters["suffix"], "log")
        self.assertEqual(intent.new_target, "archive")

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

    def test_detects_batch_copy_with_explicit_targets(self) -> None:
        intent = infer_intent("Batch copy files notes.txt, report.txt to archive")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "copy")
        self.assertEqual(intent.batch_targets, ["notes.txt", "report.txt"])
        self.assertEqual(intent.new_target, "archive")

    def test_detects_batch_create_with_explicit_targets(self) -> None:
        intent = infer_intent("Batch create files notes.txt, report.txt")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "create")
        self.assertEqual(intent.batch_targets, ["notes.txt", "report.txt"])

    def test_detects_batch_copy_with_filter_materialization(self) -> None:
        intent = infer_intent("Batch copy folders by name demo to archive")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.batch_action, "copy")
        self.assertEqual(intent.filters, {"name_contains": "demo"})
        self.assertEqual(intent.new_target, "archive")

    def test_detects_batch_rename_with_template(self) -> None:
        intent = infer_intent(
            "Batch rename files a.txt, b.txt with template doc-{n}.txt"
        )

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "rename")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.rename_template, "doc-{n}.txt")

    def test_batch_rename_parser_preserves_with_template_inside_quoted_target(self) -> None:
        intent = infer_intent(
            'Batch rename files "a with template b.txt", c.txt with template doc-{n}.txt'
        )

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "rename")
        self.assertEqual(intent.batch_targets, ["a with template b.txt", "c.txt"])
        self.assertEqual(intent.rename_template, "doc-{n}.txt")

    def test_detects_batch_append_with_explicit_targets(self) -> None:
        intent = infer_intent('Batch append " world" to files a.txt, b.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.edit_mode, "append")
        self.assertEqual(intent.content, " world")

    def test_detects_batch_write_with_explicit_targets(self) -> None:
        intent = infer_intent('Batch write "hello" to files a.txt, b.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.edit_mode, "write")
        self.assertEqual(intent.content, "hello")

    def test_detects_batch_replace_with_explicit_targets(self) -> None:
        intent = infer_intent('Batch replace files a.txt, b.txt with "hello"')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.edit_mode, "replace")
        self.assertEqual(intent.content, "hello")

    def test_batch_append_parser_preserves_unquoted_content_with_to_files_phrase(self) -> None:
        intent = infer_intent(
            "Batch append hello to files list to files a.txt, b.txt"
        )

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.content, "hello to files list")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])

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

    def test_detects_search_then_copy_flow(self) -> None:
        intent = infer_intent("Search files with .txt then copy them to archive")

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_copy")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters, {"suffix": "txt"})
        self.assertEqual(intent.new_target, "archive")

    def test_detects_search_then_rename_flow(self) -> None:
        intent = infer_intent(
            "Find folders with demo in the name then rename them with template archive-{n}"
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_rename")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.filters, {"name_contains": "demo"})
        self.assertEqual(intent.rename_template, "archive-{n}")

    def test_detects_search_then_edit_flow(self) -> None:
        intent = infer_intent(
            'Search files named report then append "!" to them'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters, {"name_contains": "report"})
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "append")
        self.assertEqual(intent.content, "!")

    def test_detects_search_then_edit_replace_flow(self) -> None:
        intent = infer_intent(
            'Search files named report then replace them with "hello"'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit_replace")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters, {"name_contains": "report"})
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "replace")
        self.assertEqual(intent.content, "hello")

    def test_detects_search_then_edit_write_flow(self) -> None:
        intent = infer_intent(
            'Search files named report then write "hello" to them'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit_write")
        self.assertEqual(intent.resource_type, "file")
        self.assertEqual(intent.filters, {"name_contains": "report"})
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "write")
        self.assertEqual(intent.content, "hello")

    def test_unknown_request_stays_structured(self) -> None:
        intent = infer_intent("Compress everything from last week")

        self.assertEqual(intent.action, "unknown")
        self.assertIn("Supported actions", intent.reason)


if __name__ == "__main__":
    unittest.main()
