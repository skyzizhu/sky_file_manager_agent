import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from folder_agent.governance import GovernanceConfig
from folder_agent.memory_layer import list_memory_records_by_type
from folder_agent.rule_runtime import list_rule_runs, run_due_rules, run_rule, show_rule_run
from folder_agent.task_catalog import (
    diff_rule_versions,
    disable_rule,
    enable_rule,
    list_rules,
    rollback_rule_version,
    save_rule,
    show_rule,
)
from folder_core.operations import create_file, create_folder


class RuleRuntimeTests(unittest.TestCase):
    def test_rule_lifecycle_supports_versioning_enable_disable_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            first_request = json.dumps(
                {
                    "schema_version": "1.0",
                    "action": "flow",
                    "resource_type": "file",
                    "target": None,
                    "new_target": "archive",
                    "filters": {"suffix": "txt"},
                    "flow_type": "search_then_move",
                    "batch_action": None,
                    "batch_targets": [],
                    "rename_template": None,
                    "content": None,
                    "edit_mode": None,
                }
            )
            second_request = json.dumps(
                {
                    "schema_version": "1.0",
                    "action": "flow",
                    "resource_type": "file",
                    "target": None,
                    "new_target": "archive-md",
                    "filters": {"suffix": "md"},
                    "flow_type": "search_then_move",
                    "batch_action": None,
                    "batch_targets": [],
                    "rename_template": None,
                    "content": None,
                    "edit_mode": None,
                }
            )

            created = save_rule(base, "archive_docs", first_request)
            enabled = enable_rule(base, "archive_docs", schedule={"interval_minutes": 60})
            updated = save_rule(base, "archive_docs", second_request, source_kind="template", source_name="move_recent_files_to_folder")
            diffed = diff_rule_versions(base, "archive_docs", from_version=1, to_version=2)
            rolled_back = rollback_rule_version(base, "archive_docs", 1)
            disabled = disable_rule(base, "archive_docs")
            shown = show_rule(base, "archive_docs")

            self.assertTrue(created.success)
            self.assertTrue(enabled.success)
            self.assertTrue(updated.success)
            self.assertTrue(diffed.success)
            self.assertTrue(rolled_back.success)
            self.assertTrue(disabled.success)
            self.assertTrue(shown.success)
            rule = shown.metadata["rule"]
            self.assertEqual(rule["version_count"], 3)
            self.assertEqual(rule["current_version"], 3)
            self.assertFalse(rule["enabled"])
            self.assertEqual(rule["request"]["filters"], {"suffix": "txt"})
            self.assertEqual(rule["schedule"]["interval_minutes"], 60)
            self.assertEqual(rule["source"]["name"], "move_recent_files_to_folder")
            self.assertIn("filters", diffed.metadata["changed_fields"])
            self.assertIn("new_target", diffed.metadata["changed_fields"])

    def test_run_rule_preserves_target_selection_between_dry_run_and_execute_and_writes_audit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            saved = save_rule(
                base,
                "copy_txt",
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "action": "batch",
                        "resource_type": "file",
                        "target": None,
                        "new_target": "archive",
                        "filters": {"suffix": "txt"},
                        "flow_type": None,
                        "batch_action": "copy",
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                    }
                ),
            )
            self.assertTrue(saved.success)
            self.assertTrue(enable_rule(base, "copy_txt").success)

            preview = run_rule(base, "copy_txt", dry_run=True)
            executed = run_rule(base, "copy_txt", dry_run=False)
            runs = list_rule_runs(base, rule_name="copy_txt")

            self.assertTrue(preview.success)
            self.assertTrue(executed.success)
            self.assertEqual(preview.metadata["report"]["target_count"], 1)
            self.assertEqual(executed.metadata["report"]["target_count"], 1)
            self.assertTrue((base / "archive" / "notes.txt").exists())
            self.assertEqual(runs.metadata["run_count"], 2)
            latest_run = runs.metadata["runs"][0]
            self.assertEqual(latest_run["rule_name"], "copy_txt")
            loaded_run = show_rule_run(base, latest_run["run_id"])
            self.assertTrue(loaded_run.success)
            memory_runs = list_memory_records_by_type(base, "rule_run", limit=5)
            self.assertEqual(len(memory_runs), 2)
            self.assertEqual(memory_runs[0]["payload"]["run_id"], latest_run["run_id"])
            self.assertEqual(memory_runs[0]["payload"]["rule_name"], "copy_txt")
            self.assertIn("execution_summary", memory_runs[0]["payload"])
            shown = show_rule(base, "copy_txt")
            self.assertEqual(shown.metadata["rule"]["last_run"]["rule_name"], "copy_txt")

    def test_run_rule_skips_duplicate_execution_for_idempotent_repeat_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            saved = save_rule(
                base,
                "copy_once",
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "action": "batch",
                        "resource_type": "file",
                        "target": None,
                        "new_target": "archive",
                        "filters": {"name_equals": "notes.txt"},
                        "flow_type": None,
                        "batch_action": "copy",
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                    }
                ),
            )
            self.assertTrue(saved.success)
            self.assertTrue(enable_rule(base, "copy_once").success)

            first = run_rule(base, "copy_once", dry_run=False)
            second = run_rule(base, "copy_once", dry_run=False)

            self.assertTrue(first.success)
            self.assertTrue(second.success)
            self.assertEqual(second.metadata["report"]["status"], "skipped_duplicate")
            self.assertTrue((base / "archive" / "notes.txt").exists())
            runs = list_rule_runs(base, rule_name="copy_once")
            self.assertEqual(runs.metadata["runs"][0]["status"], "skipped_duplicate")

    def test_run_rule_allows_legitimate_reexecution_when_previous_side_effect_is_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            saved = save_rule(
                base,
                "copy_txt",
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "action": "batch",
                        "resource_type": "file",
                        "target": None,
                        "new_target": "archive",
                        "filters": {"name_equals": "notes.txt"},
                        "flow_type": None,
                        "batch_action": "copy",
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                    }
                ),
            )
            self.assertTrue(saved.success)
            self.assertTrue(enable_rule(base, "copy_txt").success)

            first = run_rule(base, "copy_txt", dry_run=False)
            self.assertTrue(first.success)
            (base / "archive" / "notes.txt").unlink()

            rerun = run_rule(base, "copy_txt", dry_run=False)

            self.assertTrue(rerun.success)
            self.assertEqual(rerun.metadata["report"]["status"], "completed")
            self.assertTrue((base / "archive" / "notes.txt").exists())

    def test_scheduler_processes_due_rules_and_still_respects_governance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            saved = save_rule(
                base,
                "move_txt",
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "action": "flow",
                        "resource_type": "file",
                        "target": None,
                        "new_target": "archive",
                        "filters": {"suffix": "txt"},
                        "flow_type": "search_then_move",
                        "batch_action": None,
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                    }
                ),
            )
            self.assertTrue(saved.success)
            self.assertTrue(enable_rule(base, "move_txt", schedule={"interval_minutes": 30}).success)

            scheduled = run_due_rules(
                base,
                governance_config=GovernanceConfig(protected_paths=["archive"]),
                now=datetime.now(timezone.utc),
            )
            shown = show_rule(base, "move_txt")

            self.assertTrue(scheduled.success)
            self.assertEqual(scheduled.metadata["due_count"], 1)
            self.assertEqual(scheduled.metadata["blocked_count"], 1)
            self.assertFalse((base / "archive" / "notes.txt").exists())
            self.assertEqual(shown.metadata["rule"]["last_run"]["status"], "blocked")
            self.assertIn("next_run_at", shown.metadata["rule"]["schedule"])

    def test_scheduler_normalizes_and_accepts_legacy_naive_next_run_at(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            saved = save_rule(
                base,
                "copy_txt",
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "action": "batch",
                        "resource_type": "file",
                        "target": None,
                        "new_target": "archive",
                        "filters": {"name_equals": "notes.txt"},
                        "flow_type": None,
                        "batch_action": "copy",
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                    }
                ),
            )
            self.assertTrue(saved.success)
            self.assertTrue(
                enable_rule(
                    base,
                    "copy_txt",
                    schedule={
                        "interval_minutes": 30,
                        "next_run_at": "2026-03-26T10:00:00",
                    },
                ).success
            )
            shown = show_rule(base, "copy_txt")
            self.assertEqual(
                shown.metadata["rule"]["schedule"]["next_run_at"],
                "2026-03-26T10:00:00+00:00",
            )

            rule_path = Path(shown.path or "")
            payload = json.loads(rule_path.read_text(encoding="utf-8"))
            payload["schedule"]["next_run_at"] = "2026-03-26T10:00:00"
            rule_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

            shown_after_legacy_edit = show_rule(base, "copy_txt")
            listed_after_legacy_edit = list_rules(base)

            self.assertEqual(
                shown_after_legacy_edit.metadata["rule"]["schedule"]["next_run_at"],
                "2026-03-26T10:00:00+00:00",
            )
            self.assertEqual(
                listed_after_legacy_edit.metadata["rules"][0]["schedule"]["next_run_at"],
                "2026-03-26T10:00:00+00:00",
            )

            scheduled = run_due_rules(
                base,
                now=datetime(2026, 3, 26, 10, 0, tzinfo=timezone.utc),
            )

            self.assertTrue(scheduled.success)
            self.assertEqual(scheduled.metadata["due_count"], 1)
            self.assertEqual(scheduled.metadata["executed_count"], 1)


if __name__ == "__main__":
    unittest.main()
