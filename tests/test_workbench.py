import json
import tempfile
import unittest
from pathlib import Path

from folder_core.operations import RUNTIME_DIR_NAME
from folder_agent.external_runtime import export_workspace_bundle, import_external_bundle, register_external_connector
from folder_agent.governance import GovernanceConfig
from folder_agent.orchestration_runtime import register_orchestration_run
from folder_agent.rule_runtime import run_rule
from folder_agent.task_catalog import enable_rule, save_rule
from folder_agent.runner import FolderAgentRunner
from folder_agent.workbench import (
    build_governance_dashboard,
    build_inbox_view,
    build_recovery_center,
    build_schedule_dashboard,
    build_user_report,
    build_workbench_report,
)
from folder_core.operations import create_file, create_folder


class WorkbenchTests(unittest.TestCase):
    def test_workbench_surfaces_orchestration_retry_and_compensation_handoffs(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_drop",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["deliveries"],
                    allow_export=False,
                    allow_receipt=False,
                ).success
            )
            execution = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            orchestration = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-workbench",
                execution_payload=execution,
                delivery_connector="partner_drop",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            self.assertFalse(orchestration.success)

            workbench = build_workbench_report(base)
            inbox = build_inbox_view(base)
            recovery = build_recovery_center(base)

            self.assertTrue(workbench.success)
            self.assertEqual(workbench.metadata["workbench"]["summary"]["orchestration_handoff_count"], 2)
            orchestration_item = next(
                item
                for item in workbench.metadata["workbench"]["orchestration"]["items"]
                if item["entry_type"] == "orchestration_run"
            )
            self.assertEqual(orchestration_item["collaboration"]["handoff"]["queue"], "orchestration_compensation")
            self.assertTrue(any(action["action"] == "retry_orchestration" for action in orchestration_item["available_actions"]))
            self.assertTrue(any(action["action"] == "compensate_orchestration" for action in orchestration_item["available_actions"]))

            self.assertTrue(inbox.success)
            self.assertTrue(
                any(item["entry_type"] == "orchestration_run" for item in inbox.metadata["inbox"]["items"])
            )

            self.assertTrue(recovery.success)
            self.assertTrue(
                any(item["entry_type"] == "orchestration_run" for item in recovery.metadata["recovery"]["items"])
            )

    def test_workbench_surfaces_task_and_orchestration_context(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "callback_connector": "callback_sink",
                    "delivery_connector": "delivery_drop",
                    "bundle_name": "notes-sync",
                },
                execute=True,
            )

            workbench = build_workbench_report(Path(tmpdir))

            self.assertTrue(workbench.success)
            task_item = next(
                item for item in workbench.metadata["workbench"]["activity"]["items"] if item["entry_type"] == "task"
            )
            orchestration_item = next(
                item
                for item in workbench.metadata["workbench"]["orchestration"]["items"]
                if item["entry_type"] == "orchestration_run"
            )
            self.assertEqual(task_item["source"]["context"]["workspace"]["source"], "external")
            self.assertIn("pre_execution_context", task_item["source"])
            self.assertIn(
                task_item["source"]["pre_execution_context"]["status"],
                {"empty", "ready"},
            )
            self.assertEqual(
                task_item["governance"]["pre_execution_context"]["status"],
                task_item["source"]["pre_execution_context"]["status"],
            )
            self.assertIn("post_execution_memory_summary", task_item["source"])
            self.assertIn("follow_up_references", task_item["source"])
            self.assertIn("interaction_affordances", task_item["source"])
            self.assertIn("command_templates", task_item["source"])
            self.assertIn("session_continuity", task_item["source"])
            self.assertIn("shell_handoff_contract", task_item["source"])
            self.assertIn("user_response_context", task_item["source"])
            self.assertIn("primary_result", task_item["source"]["shell_handoff_contract"])
            self.assertEqual(
                task_item["governance"]["post_execution_memory_summary"]["status"],
                task_item["source"]["post_execution_memory_summary"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["follow_up_references"]["status"],
                task_item["source"]["follow_up_references"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["interaction_affordances"]["status"],
                task_item["source"]["interaction_affordances"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["command_templates"]["status"],
                task_item["source"]["command_templates"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["session_continuity"]["status"],
                task_item["source"]["session_continuity"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["user_response_context"]["status"],
                task_item["source"]["user_response_context"]["status"],
            )
            self.assertEqual(
                task_item["governance"]["shell_handoff_contract"]["status"],
                task_item["source"]["shell_handoff_contract"]["status"],
            )
            self.assertEqual(task_item["source"]["user_response_context"]["mode"], "handoff")
            self.assertEqual(
                task_item["recovery"]["post_execution_memory_summary"]["status"],
                task_item["source"]["post_execution_memory_summary"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["follow_up_references"]["status"],
                task_item["source"]["follow_up_references"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["interaction_affordances"]["status"],
                task_item["source"]["interaction_affordances"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["command_templates"]["status"],
                task_item["source"]["command_templates"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["session_continuity"]["status"],
                task_item["source"]["session_continuity"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["user_response_context"]["status"],
                task_item["source"]["user_response_context"]["status"],
            )
            self.assertEqual(
                task_item["recovery"]["shell_handoff_contract"]["status"],
                task_item["source"]["shell_handoff_contract"]["status"],
            )
            self.assertEqual(
                orchestration_item["source"]["context"]["connectors"]["delivery_connector_name"],
                "delivery_drop",
            )
            self.assertIn("pre_execution_context", orchestration_item["source"])
            self.assertEqual(
                orchestration_item["governance"]["pre_execution_context"]["status"],
                orchestration_item["source"]["pre_execution_context"]["status"],
            )
            self.assertIn("post_execution_memory_summary", orchestration_item["source"])
            self.assertIn("follow_up_references", orchestration_item["source"])
            self.assertIn("interaction_affordances", orchestration_item["source"])
            self.assertIn("command_templates", orchestration_item["source"])
            self.assertIn("session_continuity", orchestration_item["source"])
            self.assertIn("shell_handoff_contract", orchestration_item["source"])
            self.assertIn("user_response_context", orchestration_item["source"])
            self.assertIn("primary_result", orchestration_item["source"]["shell_handoff_contract"])
            self.assertEqual(
                orchestration_item["governance"]["post_execution_memory_summary"]["status"],
                orchestration_item["source"]["post_execution_memory_summary"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["follow_up_references"]["status"],
                orchestration_item["source"]["follow_up_references"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["interaction_affordances"]["status"],
                orchestration_item["source"]["interaction_affordances"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["command_templates"]["status"],
                orchestration_item["source"]["command_templates"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["session_continuity"]["status"],
                orchestration_item["source"]["session_continuity"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["user_response_context"]["status"],
                orchestration_item["source"]["user_response_context"]["status"],
            )
            self.assertEqual(
                orchestration_item["governance"]["shell_handoff_contract"]["status"],
                orchestration_item["source"]["shell_handoff_contract"]["status"],
            )
            self.assertEqual(orchestration_item["source"]["user_response_context"]["mode"], "handoff")
            self.assertEqual(
                orchestration_item["recovery"]["post_execution_memory_summary"]["status"],
                orchestration_item["source"]["post_execution_memory_summary"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["follow_up_references"]["status"],
                orchestration_item["source"]["follow_up_references"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["interaction_affordances"]["status"],
                orchestration_item["source"]["interaction_affordances"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["command_templates"]["status"],
                orchestration_item["source"]["command_templates"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["session_continuity"]["status"],
                orchestration_item["source"]["session_continuity"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["user_response_context"]["status"],
                orchestration_item["source"]["user_response_context"]["status"],
            )
            self.assertEqual(
                orchestration_item["recovery"]["shell_handoff_contract"]["status"],
                orchestration_item["source"]["shell_handoff_contract"]["status"],
            )
            self.assertEqual(
                orchestration_item["collaboration"]["handoff"]["primary_channel"],
                orchestration_item["collaboration"]["delivery"]["primary_channel"],
            )
            orchestration_affordance_types = {
                item["affordance_type"] for item in orchestration_item["source"]["interaction_affordances"]["items"]
            }
            self.assertIn("show_orchestration_detail", orchestration_affordance_types)
            orchestration_template_types = {
                item["template_type"] for item in orchestration_item["source"]["command_templates"]["items"]
            }
            self.assertIn("show_orchestration_detail", orchestration_template_types)

    def test_workbench_surfaces_derived_task_context_lineage(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "delivery_connector": "delivery_drop",
                },
                execute=True,
            )
            source_task_id = created["execution"]["result"]["task_id"]
            runner.run(raw_text=f"Undo task {source_task_id}", cwd=tmpdir, execute=True)
            redone = runner.run(
                raw_text=f"Redo task {source_task_id}",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            redone_task_id = redone["execution"]["result"]["task_id"]

            workbench = build_workbench_report(Path(tmpdir))

            self.assertTrue(workbench.success)
            task_item = next(
                item
                for item in workbench.metadata["workbench"]["activity"]["items"]
                if item["entry_type"] == "task" and item["entry_id"] == f"task:{redone_task_id}"
            )
            self.assertEqual(task_item["source"]["context"]["workspace"]["source"], "terminal")
            self.assertEqual(task_item["source"]["context"]["lineage"]["relation_type"], "redo")
            self.assertEqual(task_item["source"]["context"]["lineage"]["source_task_id"], source_task_id)

    def test_workbench_normalizes_legacy_orchestration_collaboration_shape(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runtime_dir = base / RUNTIME_DIR_NAME / "orchestration"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            (runtime_dir / "runs.json").write_text(
                json.dumps(
                    [
                        {
                            "run_id": "orch-legacy",
                            "created_at": "2026-03-27T00:00:00+00:00",
                            "updated_at": "2026-03-27T00:00:00+00:00",
                            "status": "partial_failed",
                            "origin": {
                                "kind": "request",
                                "reference": "legacy-run",
                                "trigger_source": "terminal",
                                "request_id": "req-legacy",
                            },
                            "delivery": {
                                "connector_name": "partner_drop",
                                "callback_connector": "",
                                "bundle_name": "legacy-bundle",
                                "status": "failed",
                                "receipt_status": "",
                            },
                            "retry": {"attempt_count": 0, "max_attempt_count": 2, "retryable": True},
                            "compensation": {"task_id": "task-1", "state": "available", "required": True},
                            "governance": {
                                "risk_level": "high",
                                "approval_required": True,
                                "approval_state": "awaiting_confirmation",
                                "collaboration": {
                                    "workspace_scope": "current_workspace",
                                    "permissions": {
                                        "view_roles": ["workspace_viewer"],
                                        "edit_roles": ["workspace_operator"],
                                        "confirm_roles": ["workspace_owner"],
                                        "recover_roles": ["workspace_operator"],
                                    },
                                    "handoff": {
                                        "queue": "orchestration_compensation",
                                        "required_action": "review_compensation",
                                        "assignee_role": "workspace_operator",
                                    },
                                    "delivery": {
                                        "primary_channel": "recovery_center",
                                        "secondary_channels": ["recovery_center", "workspace_inbox"],
                                    },
                                    "sharing": {
                                        "scope": "workspace_only",
                                        "can_reference": True,
                                    },
                                },
                            },
                            "steps": [],
                            "metadata": {},
                            "summary": {},
                        }
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            workbench = build_workbench_report(base)

            self.assertTrue(workbench.success)
            orchestration_item = next(
                item
                for item in workbench.metadata["workbench"]["orchestration"]["items"]
                if item["entry_id"] == "orchestration:orch-legacy"
            )
            self.assertEqual(
                orchestration_item["collaboration"]["handoff"]["primary_channel"],
                "recovery_center",
            )
            self.assertEqual(
                orchestration_item["collaboration"]["delivery"]["primary_channel"],
                "recovery_center",
            )
            self.assertEqual(
                orchestration_item["collaboration"]["handoff"]["queue"],
                "orchestration_compensation",
            )
            self.assertEqual(
                orchestration_item["source"]["context"]["workspace"]["request_id"],
                "req-legacy",
            )
            self.assertEqual(
                orchestration_item["source"]["context"]["connectors"]["delivery_connector_name"],
                "partner_drop",
            )

    def test_recovery_center_includes_rollback_unavailable_reason(self) -> None:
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
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            recovery = build_recovery_center(base)

            self.assertTrue(recovery.success)
            recoverable_item = next(item for item in recovery.metadata["recovery"]["items"] if item["entry_type"] == "task")
            rollback_action = next(
                action
                for action in recoverable_item["recovery"]["unavailable_actions"]
                if action["action"] == "rollback"
            )
            self.assertEqual(rollback_action["reason"], "restore_available_via_undo")

    def test_workbench_report_aggregates_activity_recovery_and_pending_rules(self) -> None:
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
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            result = build_workbench_report(base)

            self.assertTrue(result.success)
            workbench = result.metadata["workbench"]
            self.assertGreaterEqual(workbench["summary"]["activity_count"], 1)
            self.assertGreaterEqual(workbench["activity"]["filters"]["entry_type_counts"]["rule_run"], 1)
            self.assertTrue(any(item["entry_type"] == "rule_schedule" for item in workbench["inbox"]["items"]))
            self.assertTrue(any(item["entry_type"] == "task" for item in workbench["recovery"]["items"]))
            self.assertGreaterEqual(workbench["summary"]["handoff_count"], 1)
            self.assertGreaterEqual(workbench["summary"]["approval_pending_count"], 0)
            self.assertGreaterEqual(
                workbench["collaboration"]["summary"]["scheduled_delivery_count"],
                1,
            )
            scheduled_rule = next(
                rule for rule in workbench["schedule"]["rules"] if rule["name"] == "copy_txt"
            )
            self.assertEqual(scheduled_rule["state"], "due")
            recoverable_item = next(item for item in workbench["recovery"]["items"] if item["entry_type"] == "task")
            self.assertIn(
                "workspace_operator",
                recoverable_item["collaboration"]["permissions"]["recover_roles"],
            )
            self.assertEqual(
                recoverable_item["collaboration"]["handoff"]["queue"],
                "recovery_ready",
            )

    def test_recovery_schedule_governance_and_user_report_views_share_consistent_state(self) -> None:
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
                        "filters": {"name_equals": "notes.txt"},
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
            self.assertTrue(enable_rule(base, "move_txt", schedule={"interval_minutes": 15}).success)

            blocked = run_rule(
                base,
                "move_txt",
                dry_run=False,
                governance_config=GovernanceConfig(protected_paths=["archive"]),
            )
            self.assertFalse(blocked.success)

            recovery = build_recovery_center(base)
            schedule = build_schedule_dashboard(base)
            governance = build_governance_dashboard(base)
            inbox = build_inbox_view(base)
            report = build_user_report(base)

            self.assertTrue(recovery.success)
            self.assertGreaterEqual(recovery.metadata["recovery"]["recoverable_count"], 1)
            self.assertTrue(
                any(
                    action["label"] == "restore"
                    for item in recovery.metadata["recovery"]["items"]
                    for action in item["available_actions"]
                    if isinstance(action, dict) and "label" in action
                )
            )

            self.assertTrue(schedule.success)
            scheduled_rule = next(
                rule for rule in schedule.metadata["schedule"]["rules"] if rule["name"] == "move_txt"
            )
            self.assertEqual(scheduled_rule["state"], "due")

            self.assertTrue(governance.success)
            governance_payload = governance.metadata["governance"]
            self.assertGreaterEqual(governance_payload["incident_count"], 1)
            self.assertGreaterEqual(governance_payload["blocked_count"], 1)
            self.assertGreaterEqual(governance_payload["protected_constraint_count"], 1)

            self.assertTrue(inbox.success)
            inbox_summary = inbox.metadata["inbox"]["summary"]
            self.assertGreaterEqual(inbox_summary["scheduled_delivery_count"], 1)

            self.assertTrue(report.success)
            report_payload = report.metadata["report"]
            self.assertEqual(len(report_payload["highlights"]), 3)
            self.assertEqual(report_payload["summary"]["due_rule_count"], 1)
            self.assertIn("collaboration", report_payload["sections"])
            self.assertIn("handoffs", report_payload["sections"])

    def test_policy_blocked_item_keeps_governance_review_handoff(self) -> None:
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
                        "filters": {"name_equals": "notes.txt"},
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

            blocked = run_rule(
                base,
                "move_txt",
                dry_run=False,
                governance_config=GovernanceConfig(protected_paths=["archive"]),
            )
            self.assertFalse(blocked.success)

            governance = build_governance_dashboard(base)
            inbox = build_inbox_view(base)

            self.assertTrue(governance.success)
            incident = next(
                item
                for item in governance.metadata["governance"]["incidents"]
                if item["entry_type"] == "rule_run"
            )
            self.assertEqual(incident["governance"]["approval_state"], "policy_blocked")
            self.assertEqual(incident["collaboration"]["handoff"]["queue"], "policy_review")
            self.assertEqual(incident["collaboration"]["handoff"]["required_action"], "review_policy_block")
            self.assertEqual(incident["collaboration"]["delivery"]["primary_channel"], "governance_dashboard")

            self.assertTrue(inbox.success)
            inbox_item = next(
                item
                for item in inbox.metadata["inbox"]["items"]
                if item["entry_id"] == incident["entry_id"]
            )
            self.assertEqual(inbox_item["collaboration"]["handoff"]["queue"], "policy_review")
            self.assertEqual(inbox_item["collaboration"]["delivery"]["primary_channel"], "governance_dashboard")

    def test_governance_dashboard_keeps_confirmation_reasons_for_blocked_rule_run_without_task(self) -> None:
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

            blocked = run_rule(base, "copy_txt", dry_run=False)
            self.assertFalse(blocked.success)

            governance = build_governance_dashboard(base)

            self.assertTrue(governance.success)
            self.assertEqual(governance.metadata["governance"]["confirmation_required_count"], 1)
            incident = next(
                item
                for item in governance.metadata["governance"]["incidents"]
                if item["entry_type"] == "rule_run"
            )
            self.assertIsNone(incident["trace"]["task_id"])
            self.assertTrue(incident["governance"]["confirmation_reasons"])
            self.assertEqual(incident["collaboration"]["handoff"]["queue"], "awaiting_confirmation")
            self.assertEqual(incident["collaboration"]["delivery"]["primary_channel"], "workspace_inbox")
            self.assertIn(
                "workspace_owner",
                incident["collaboration"]["permissions"]["confirm_roles"],
            )

    def test_schedule_dashboard_and_report_expose_unified_schedule_items(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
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
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)

            schedule = build_schedule_dashboard(base)
            report = build_user_report(base)

            self.assertTrue(schedule.success)
            schedule_rule = next(
                rule for rule in schedule.metadata["schedule"]["rules"] if rule["name"] == "copy_txt"
            )
            self.assertEqual(schedule_rule["entry_type"], "rule_schedule")
            self.assertEqual(schedule_rule["status"], schedule_rule["state"])
            self.assertIn("entry_id", schedule_rule)
            self.assertIn("outcome", schedule_rule)
            self.assertIn("trace", schedule_rule)
            self.assertIn("available_actions", schedule_rule)

            self.assertTrue(report.success)
            report_rule = next(
                rule for rule in report.metadata["report"]["sections"]["schedule"]["rules"] if rule["name"] == "copy_txt"
            )
            self.assertEqual(report_rule["entry_type"], "rule_schedule")
            self.assertIn("entry_id", report_rule)
            self.assertIn("trace", report_rule)

    def test_workbench_includes_external_interop_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            self.assertTrue(
                register_external_connector(
                    base,
                    "shared_drop",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["team_a"],
                ).success
            )

            exported = export_workspace_bundle(base, "team-sync", connector_name="shared_drop")
            self.assertTrue(exported.success)
            destination_path = exported.metadata["export"]["destination_path"]
            self.assertTrue(import_external_bundle(base, destination_path, connector_name="shared_drop").success)

            result = build_workbench_report(base)

            self.assertTrue(result.success)
            workbench = result.metadata["workbench"]
            self.assertGreaterEqual(workbench["summary"]["external_handoff_count"], 2)
            self.assertGreaterEqual(workbench["interop"]["summary"]["export_pending_count"], 1)
            self.assertGreaterEqual(workbench["interop"]["summary"]["import_review_count"], 1)
            external_inbox_items = [
                item for item in workbench["inbox"]["items"] if item["entry_type"] in {"external_export", "external_import"}
            ]
            self.assertTrue(external_inbox_items)
            self.assertTrue(
                all(item["collaboration"]["delivery"]["primary_channel"] == "interop_dashboard" for item in external_inbox_items)
            )
