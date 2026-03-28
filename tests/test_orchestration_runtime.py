import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from folder_core.operations import RUNTIME_DIR_NAME
from folder_agent.external_runtime import record_external_receipt, register_external_connector
from folder_agent.memory_layer import get_memory_record, list_memory_for_orchestration
from folder_agent.orchestration_runtime import (
    build_orchestration_report,
    compensate_orchestration_run,
    confirm_orchestration_receipt,
    register_orchestration_run,
    retry_orchestration_run,
    show_orchestration_run,
)
from folder_agent.rule_runtime import run_rule
from folder_agent.runner import FolderAgentRunner
from folder_agent.task_catalog import enable_rule, save_rule
from folder_core.operations import create_file, create_folder


class OrchestrationRuntimeTests(unittest.TestCase):
    def test_register_orchestration_run_can_derive_origin_and_delivery_from_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created = register_orchestration_run(
                base,
                origin_kind="",
                origin_ref="",
                request_id="",
                execution_payload={"status": "executed", "result": {"task_id": "task-1"}},
                runtime_context_summary={
                    "workspace": {
                        "cwd": tmpdir,
                        "source": "external",
                        "request_id": "req-context",
                    },
                    "request": {
                        "action": "apply",
                        "resource_type": "template",
                        "target": "daily_sync",
                        "execute_requested": True,
                        "effective_execute": True,
                    },
                    "connectors": {
                        "delivery_connector_name": "delivery_drop",
                        "receipt_connector_name": "callback_sink",
                        "bundle_name": "context-bundle",
                        "max_retry_attempts": 5,
                    },
                },
            )

            run = created.metadata["run"]
            self.assertEqual(run["origin"]["kind"], "external_request")
            self.assertEqual(run["origin"]["reference"], "daily_sync")
            self.assertEqual(run["origin"]["request_id"], "req-context")
            self.assertEqual(run["delivery"]["connector_name"], "delivery_drop")
            self.assertEqual(run["delivery"]["callback_connector"], "callback_sink")
            self.assertEqual(run["delivery"]["bundle_name"], "context-bundle")
            self.assertEqual(run["retry"]["max_attempt_count"], 5)
            self.assertEqual(run["context"]["workspace"]["request_id"], "req-context")
            memory_record = get_memory_record(base, f"orchestration-{run['run_id']}")
            self.assertIsNotNone(memory_record)
            assert memory_record is not None
            self.assertEqual(memory_record["lineage"]["run_id"], run["run_id"])
            self.assertEqual(memory_record["lineage"]["parent_memory_id"], "task-task-1")
            self.assertIn("request-req-context", memory_record["lineage"]["related_memory_ids"])
            self.assertEqual(
                memory_record["context_summary"]["connectors"]["delivery_connector_name"],
                "delivery_drop",
            )
            self.assertEqual(memory_record["payload"]["origin"]["kind"], "external_request")
            self.assertEqual(memory_record["payload"]["delivery_summary"]["bundle_name"], "context-bundle")
            self.assertEqual(memory_record["payload"]["receipt_summary"]["receipt_status"], "")
            queried = list_memory_for_orchestration(base, run["run_id"], limit=5)
            self.assertEqual(len(queried), 1)
            self.assertEqual(queried[0]["memory_id"], f"orchestration-{run['run_id']}")
            detail = show_orchestration_run(base, run["run_id"])
            self.assertTrue(detail.success)
            related_memory = detail.metadata["related_memory"]
            self.assertEqual(related_memory["status"], "ready")
            self.assertEqual(related_memory["seed_memory_id"], f"orchestration-{run['run_id']}")
            self.assertGreaterEqual(len(related_memory["items"]), 1)
            compact_item = related_memory["items"][0]
            self.assertIn("memory_id", compact_item)
            self.assertIn("relation", compact_item)
            self.assertNotIn("payload", compact_item)
            self.assertIn("post_execution_memory_summary", detail.metadata)
            self.assertIn("follow_up_references", detail.metadata)
            self.assertIn("interaction_affordances", detail.metadata)
            self.assertIn("command_templates", detail.metadata)
            self.assertIn("session_continuity", detail.metadata)
            self.assertIn("shell_handoff_contract", detail.metadata)
            self.assertIn("user_response_context", detail.metadata)
            self.assertIn("primary_result", detail.metadata["shell_handoff_contract"])
            self.assertIn(
                detail.metadata["post_execution_memory_summary"]["status"],
                {"empty", "ready"},
            )
            self.assertIn(detail.metadata["follow_up_references"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["interaction_affordances"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["command_templates"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["session_continuity"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["shell_handoff_contract"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["user_response_context"]["status"], {"empty", "ready"})
            self.assertEqual(detail.metadata["user_response_context"]["mode"], "detailed")
            self.assertEqual(detail.metadata["shell_handoff_contract"]["mode"], "handoff")

    def test_orchestration_run_supports_retry_after_external_delivery_failure(self) -> None:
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
            self.assertEqual(execution["status"], "executed")

            created = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-1",
                execution_payload=execution,
                delivery_connector="partner_drop",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            self.assertFalse(created.success)
            run = created.metadata["run"]
            self.assertEqual(run["status"], "partial_failed")
            self.assertTrue(run["retry"]["retryable"])
            self.assertEqual(run["compensation"]["state"], "available")
            self.assertEqual(
                run["governance"]["collaboration"]["delivery"]["primary_channel"],
                run["governance"]["collaboration"]["handoff"]["primary_channel"],
            )
            self.assertEqual(run["context"]["lineage"]["source_task_id"], "")
            pre_retry_detail = show_orchestration_run(base, run["run_id"])
            self.assertTrue(pre_retry_detail.success)
            pre_retry_affordance_types = {
                item["affordance_type"]
                for item in pre_retry_detail.metadata["interaction_affordances"]["items"]
            }
            self.assertIn("retry_candidate", pre_retry_affordance_types)
            self.assertIn("compensate_candidate", pre_retry_affordance_types)
            pre_retry_template_types = {
                item["template_type"]
                for item in pre_retry_detail.metadata["command_templates"]["items"]
            }
            self.assertIn("retry_orchestration", pre_retry_template_types)
            self.assertIn("compensate_orchestration", pre_retry_template_types)

            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_drop",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["deliveries"],
                    allow_export=True,
                    allow_receipt=False,
                ).success
            )

            retried = retry_orchestration_run(base, run["run_id"])
            self.assertTrue(retried.success)
            retried_run = retried.metadata["run"]
            self.assertEqual(retried_run["status"], "executed")
            self.assertFalse(retried_run["retry"]["retryable"])
            self.assertEqual(retried_run["compensation"]["state"], "not_needed")

            report = build_orchestration_report(base)
            self.assertTrue(report.success)
            self.assertEqual(report.metadata["orchestration"]["summary"]["run_count"], 1)
            self.assertEqual(report.metadata["orchestration"]["summary"]["retry_pending_count"], 0)
            report_run = report.metadata["orchestration"]["runs"][0]
            self.assertIn("related_memory", report_run)
            self.assertEqual(report_run["related_memory"]["status"], "ready")
            self.assertGreaterEqual(len(report_run["related_memory"]["items"]), 1)
            self.assertNotIn("payload", report_run["related_memory"]["items"][0])
            self.assertIn("post_execution_memory_summary", report_run)
            self.assertIn("follow_up_references", report_run)
            self.assertIn("interaction_affordances", report_run)
            self.assertIn("command_templates", report_run)
            self.assertIn("session_continuity", report_run)
            self.assertIn("shell_handoff_contract", report_run)
            self.assertIn("user_response_context", report_run)
            self.assertIn("primary_result", report_run["shell_handoff_contract"])
            self.assertIn(
                report_run["post_execution_memory_summary"]["status"],
                {"empty", "ready"},
            )
            self.assertIn(report_run["follow_up_references"]["status"], {"empty", "ready"})
            self.assertIn(report_run["interaction_affordances"]["status"], {"empty", "ready"})
            self.assertIn(report_run["command_templates"]["status"], {"empty", "ready"})
            self.assertIn(report_run["session_continuity"]["status"], {"empty", "ready"})
            self.assertIn(report_run["shell_handoff_contract"]["status"], {"empty", "ready"})
            self.assertIn(report_run["user_response_context"]["status"], {"empty", "ready"})
            self.assertEqual(report_run["user_response_context"]["mode"], "handoff")
            self.assertEqual(report_run["shell_handoff_contract"]["mode"], "handoff")
            affordance_types = {item["affordance_type"] for item in report_run["interaction_affordances"]["items"]}
            self.assertIn("show_task_detail", affordance_types)
            template_types = {item["template_type"] for item in report_run["command_templates"]["items"]}
            self.assertIn("show_task_detail", template_types)
            memory_record = get_memory_record(base, f"orchestration-{run['run_id']}")
            self.assertIsNotNone(memory_record)
            assert memory_record is not None
            orchestration_task_id = run["local_execution"]["task_ids"][0]
            self.assertEqual(memory_record["lineage"]["parent_memory_id"], f"task-{orchestration_task_id}")

    def test_orchestration_memory_write_failure_does_not_break_run_registration(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            with mock.patch("folder_agent.orchestration_runtime.safe_record_orchestration_memory", return_value=None):
                created = register_orchestration_run(
                    base,
                    origin_kind="request",
                    origin_ref="demo",
                    request_id="req-memory-fail",
                    execution_payload={"status": "executed", "message": "ok", "result": {"task_id": "task-1"}},
                )

            self.assertTrue(created.success)
            run = created.metadata["run"]
            self.assertIsNone(get_memory_record(base, f"orchestration-{run['run_id']}"))
            detail = show_orchestration_run(base, run["run_id"])
            self.assertTrue(detail.success)
            self.assertEqual(detail.metadata["related_memory"]["status"], "empty")
            self.assertEqual(detail.metadata["related_memory"]["items"], [])
            self.assertEqual(detail.metadata["related_memory"]["recent_related"], [])
            self.assertEqual(detail.metadata["post_execution_memory_summary"]["status"], "empty")
            self.assertEqual(detail.metadata["follow_up_references"]["status"], "empty")
            self.assertIn(detail.metadata["interaction_affordances"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["command_templates"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["session_continuity"]["status"], {"empty", "ready"})
            self.assertIn(detail.metadata["shell_handoff_contract"]["status"], {"empty", "ready"})
            self.assertEqual(detail.metadata["user_response_context"]["status"], "empty")
            self.assertEqual(detail.metadata["user_response_context"]["mode"], "detailed")

    def test_orchestration_run_supports_compensation_after_partial_failure(self) -> None:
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
            self.assertTrue((base / "demo").exists())

            created = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-2",
                execution_payload=execution,
                delivery_connector="partner_drop",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            run = created.metadata["run"]

            blocked = compensate_orchestration_run(base, run["run_id"])
            self.assertFalse(blocked.success)
            self.assertIn("requires explicit approval", blocked.message)

            compensated = compensate_orchestration_run(base, run["run_id"], approve=True)
            self.assertTrue(compensated.success)
            compensated_run = compensated.metadata["run"]
            self.assertEqual(compensated_run["status"], "compensated")
            self.assertEqual(compensated_run["compensation"]["state"], "completed")
            self.assertFalse((base / "demo").exists())

    def test_external_receipt_advances_awaiting_receipt_orchestration_run(self) -> None:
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
                    allow_export=True,
                    allow_receipt=True,
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(external_root),
                    scope_paths=["callbacks"],
                    allow_receipt=True,
                ).success
            )
            execution = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            created = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-receipt",
                execution_payload=execution,
                delivery_connector="partner_drop",
                callback_connector="callback_sink",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            self.assertTrue(created.success)
            run = created.metadata["run"]
            self.assertEqual(run["status"], "awaiting_receipt")

            receipt = record_external_receipt(
                base,
                request_id="req-receipt",
                connector_name="callback_sink",
                status="executed",
                execution=execution,
            )
            self.assertIsNotNone(receipt)
            assert receipt is not None

            report = build_orchestration_report(base)
            updated_run = next(
                item for item in report.metadata["orchestration"]["runs"] if item["run_id"] == run["run_id"]
            )
            self.assertNotEqual(updated_run["status"], "awaiting_receipt")
            self.assertEqual(updated_run["delivery"]["receipt_status"], "received")
            memory_record = get_memory_record(base, f"orchestration-{run['run_id']}")
            self.assertIsNotNone(memory_record)
            assert memory_record is not None
            self.assertIn(
                f"external_receipt-{receipt['receipt_id']}",
                memory_record["lineage"]["related_memory_ids"],
            )
            self.assertEqual(updated_run["status"], "executed")

    def test_orchestration_report_normalizes_legacy_governance_collaboration_shape(self) -> None:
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

            report = build_orchestration_report(base)

            self.assertTrue(report.success)
            run = report.metadata["orchestration"]["runs"][0]
            self.assertEqual(
                run["governance"]["collaboration"]["handoff"]["primary_channel"],
                "recovery_center",
            )
            self.assertEqual(
                run["governance"]["collaboration"]["delivery"]["primary_channel"],
                "recovery_center",
            )
            self.assertEqual(
                run["governance"]["collaboration"]["handoff"]["queue"],
                "orchestration_compensation",
            )
            self.assertEqual(run["context"]["workspace"]["request_id"], "req-legacy")
            self.assertEqual(run["context"]["connectors"]["delivery_connector_name"], "partner_drop")
            self.assertEqual(run["context"]["governance"]["effective_risk_level"], "high")

    def test_confirm_receipt_reconciles_matching_receipt(self) -> None:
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
                    allow_export=True,
                    allow_receipt=True,
                ).success
            )
            execution = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            created = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-confirm",
                execution_payload=execution,
                delivery_connector="partner_drop",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            run = created.metadata["run"]
            self.assertEqual(run["status"], "awaiting_receipt")

            self.assertIsNotNone(
                record_external_receipt(
                    base,
                    request_id="req-confirm",
                    connector_name="partner_drop",
                    status="executed",
                    bundle_id=run["delivery"]["export_id"],
                    execution=execution,
                )
            )

            confirmed = confirm_orchestration_receipt(base, run["run_id"])
            self.assertTrue(confirmed.success)
            self.assertEqual(confirmed.metadata["run"]["delivery"]["receipt_status"], "received")

    def test_external_receipt_updates_only_single_best_matching_run(self) -> None:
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
                    allow_export=True,
                    allow_receipt=True,
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(external_root),
                    scope_paths=["callbacks"],
                    allow_receipt=True,
                ).success
            )
            first_execution = runner.run(
                raw_text="Create folder one",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            second_execution = runner.run(
                raw_text="Create folder two",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            first_run = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="sync-one",
                request_id="req-shared",
                execution_payload=first_execution,
                delivery_connector="partner_drop",
                callback_connector="callback_sink",
                bundle_name="sync-one",
                trigger_source="terminal",
            ).metadata["run"]
            second_run = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="sync-two",
                request_id="req-shared",
                execution_payload=second_execution,
                delivery_connector="partner_drop",
                callback_connector="callback_sink",
                bundle_name="sync-two",
                trigger_source="terminal",
            ).metadata["run"]

            self.assertEqual(first_run["status"], "awaiting_receipt")
            self.assertEqual(second_run["status"], "awaiting_receipt")

            self.assertIsNotNone(
                record_external_receipt(
                    base,
                    request_id="req-shared",
                    connector_name="callback_sink",
                    status="executed",
                    bundle_id=first_run["delivery"]["export_id"],
                    execution=first_execution,
                )
            )

            orchestration = build_orchestration_report(base).metadata["orchestration"]["runs"]
            first_updated = next(item for item in orchestration if item["run_id"] == first_run["run_id"])
            second_updated = next(item for item in orchestration if item["run_id"] == second_run["run_id"])
            self.assertEqual(first_updated["delivery"]["receipt_status"], "received")
            self.assertEqual(first_updated["status"], "executed")
            self.assertEqual(second_updated["delivery"]["receipt_status"], "pending")
            self.assertEqual(second_updated["status"], "awaiting_receipt")

    def test_external_receipt_with_ambiguous_request_id_does_not_update_multiple_runs(self) -> None:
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
                    allow_export=True,
                    allow_receipt=True,
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(external_root),
                    scope_paths=["callbacks"],
                    allow_receipt=True,
                ).success
            )

            first_execution = runner.run(
                raw_text="Create folder one",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            second_execution = runner.run(
                raw_text="Create folder two",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            first_run = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="sync-one",
                request_id="req-ambiguous",
                execution_payload=first_execution,
                delivery_connector="partner_drop",
                callback_connector="callback_sink",
                bundle_name="sync-one",
                trigger_source="terminal",
            ).metadata["run"]
            second_run = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="sync-two",
                request_id="req-ambiguous",
                execution_payload=second_execution,
                delivery_connector="partner_drop",
                callback_connector="callback_sink",
                bundle_name="sync-two",
                trigger_source="terminal",
            ).metadata["run"]

            self.assertIsNotNone(
                record_external_receipt(
                    base,
                    request_id="req-ambiguous",
                    connector_name="callback_sink",
                    status="executed",
                    execution=first_execution,
                )
            )

            orchestration_runs = build_orchestration_report(base).metadata["orchestration"]["runs"]
            first_updated = next(item for item in orchestration_runs if item["run_id"] == first_run["run_id"])
            second_updated = next(item for item in orchestration_runs if item["run_id"] == second_run["run_id"])
            self.assertEqual(first_updated["delivery"]["receipt_status"], "pending")
            self.assertEqual(first_updated["status"], "awaiting_receipt")
            self.assertEqual(second_updated["delivery"]["receipt_status"], "pending")
            self.assertEqual(second_updated["status"], "awaiting_receipt")

    def test_runner_and_rule_runtime_feed_shared_orchestration_surface(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            self.assertTrue(
                save_rule(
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
                ).success
            )
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_drop",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["deliveries"],
                    allow_export=True,
                    allow_receipt=False,
                ).success
            )

            runner_result = runner.run(
                raw_text="Create folder synced",
                cwd=tmpdir,
                source="external",
                execute=True,
                metadata={"delivery_connector": "partner_drop", "bundle_name": "sync-bundle"},
            )
            self.assertEqual(runner_result["execution"]["status"], "executed")
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False, trigger="schedule").success)

            report = build_orchestration_report(base)
            self.assertTrue(report.success)
            orchestration = report.metadata["orchestration"]
            self.assertGreaterEqual(orchestration["summary"]["run_count"], 2)
            origin_kinds = {
                run["origin"]["kind"]
                for run in orchestration["runs"]
                if isinstance(run.get("origin"), dict)
            }
            self.assertIn("external_request", origin_kinds)
            self.assertIn("rule", origin_kinds)
