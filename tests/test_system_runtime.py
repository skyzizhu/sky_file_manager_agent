import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from folder_agent.external_runtime import export_workspace_bundle, import_external_bundle, register_external_connector
from folder_agent.governance import GovernanceConfig
from folder_agent.memory_layer import build_memory_record, write_memory_record
from folder_agent.orchestration_runtime import register_orchestration_run
from folder_agent.rule_runtime import run_rule
from folder_agent.runner import FolderAgentRunner
from folder_agent.system_runtime import (
    JOURNAL_SIZE_SOFT_LIMIT_BYTES,
    REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES,
    build_asset_catalog,
    build_boundary_report,
    build_capacity_report,
    build_retention_report,
    build_stability_report,
    build_system_dashboard,
)
from folder_agent.task_catalog import enable_rule, save_rule
from folder_core.operations import create_file, create_folder


class SystemRuntimeTests(unittest.TestCase):
    def test_system_dashboard_reads_memory_via_public_memory_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            with (
                mock.patch(
                    "folder_agent.system_runtime.read_recent_memory_records",
                    return_value=[{"memory_id": "request-1", "memory_type": "request", "payload": {"request_id": "req-1"}}],
                ) as read_recent,
                mock.patch(
                    "folder_agent.system_runtime.read_memory_summary_payload",
                    return_value={
                        "record_count": 1,
                        "type_counts": {"request": 1},
                        "status_counts": {},
                        "outcome_counts": {},
                        "recent_activity": [],
                        "growth": {"index_size_bytes": 0, "records_dir_size_bytes": 0, "total_size_bytes": 0, "index_file_sizes": {}, "largest_file": {"name": "", "size_bytes": 0}, "oversized_files": []},
                    },
                ) as read_summary,
                mock.patch(
                    "folder_agent.system_runtime.read_memory_health_payload",
                    return_value={
                        "status": "ready",
                        "malformed": {"all_index_count": 0, "type_index_count": 0, "record_file_count": 0},
                        "stale_indexes": {"all_index_memory_ids": [], "type_indexes": {}},
                        "orphaned_correlations": {"count": 0, "records": []},
                        "oversized_files": [],
                    },
                ) as read_health,
                mock.patch(
                    "folder_agent.system_runtime.read_memory_retention_payload",
                    return_value={
                        "profiles": {},
                        "archive_candidate_count": 0,
                        "archive_candidates": [],
                        "rotation_candidate_count": 0,
                        "rotation_candidates": [],
                        "recommendations": [],
                    },
                ) as read_retention,
            ):
                result = build_system_dashboard(base)

            self.assertTrue(result.success)
            self.assertEqual(result.metadata["system"]["memory"]["summary"]["record_count"], 1)
            read_recent.assert_called()
            read_summary.assert_called_once()
            read_health.assert_called_once()
            read_retention.assert_called_once()

    def test_system_dashboard_includes_orchestration_summary(self) -> None:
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
            self.assertFalse(
                register_orchestration_run(
                    base,
                    origin_kind="request",
                    origin_ref="create-demo",
                    request_id="req-system",
                    execution_payload=execution,
                    delivery_connector="partner_drop",
                    bundle_name="demo-sync",
                    trigger_source="terminal",
                ).success
            )

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            system = dashboard.metadata["system"]
            self.assertEqual(system["orchestration"]["summary"]["run_count"], 1)
            self.assertEqual(system["orchestration"]["summary"]["compensation_pending_count"], 1)
            self.assertEqual(system["summary"]["orchestration_handoff_count"], 2)
            self.assertGreaterEqual(system["summary"]["memory_record_count"], 2)
            self.assertGreaterEqual(system["memory"]["summary"]["type_counts"]["task"], 1)
            self.assertGreaterEqual(system["memory"]["summary"]["type_counts"]["orchestration"], 1)
            self.assertIn("status_counts", system["memory"]["summary"])
            self.assertIn("outcome_counts", system["memory"]["summary"])
            self.assertIn("growth", system["memory"])
            self.assertIn("health", system["memory"])
            self.assertIn("retention", system["memory"])

    def test_system_reports_use_full_rule_run_totals_above_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runs_dir = base / ".folder_agent_runtime" / "rule_runs"
            runs_dir.mkdir(parents=True, exist_ok=True)
            archived_timestamp = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
            blocked_timestamp = datetime.now(timezone.utc).isoformat()

            for index in range(2005):
                payload = {
                    "run_id": f"run-{index}",
                    "rule_name": "copy_txt",
                    "status": "success",
                    "created_at": archived_timestamp,
                    "completed_at": archived_timestamp,
                    "task_id": f"task-{index}",
                    "trigger": "schedule",
                    "target_count": 1,
                }
                if index == 2004:
                    payload["status"] = "blocked"
                    payload["created_at"] = blocked_timestamp
                    payload["completed_at"] = blocked_timestamp
                (runs_dir / f"run-{index}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            system = dashboard.metadata["system"]
            self.assertEqual(system["capacity"]["rule_run_count"], 2005)
            self.assertEqual(system["assets"]["summary"]["asset_type_counts"]["rule_run"], 2005)
            self.assertEqual(system["retention"]["archive_candidate_count"], 2004)
            self.assertEqual(system["stability"]["rule_run_count"], 2005)
            self.assertEqual(system["stability"]["blocked_rule_run_count"], 1)

    def test_system_dashboard_memory_recent_sanitizes_sensitive_legacy_memory_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-sensitive",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-sensitive"},
                        "request": {"action": "search", "resource_type": "file", "target": ""},
                    },
                    lineage={"request_id": "req-sensitive"},
                    payload={
                        "request_id": "req-sensitive",
                        "structured_request": {
                            "action": "search",
                            "resource_type": "file",
                            "filters": {"content_contains": "secret phrase"},
                            "content": "my secret body",
                        },
                        "plan_summary": {
                            "planner_source": "generic_intent_planner_v1",
                            "action": "search",
                            "resource_type": "file",
                            "summary": "search files with content_contains=secret phrase",
                        },
                        "policy_summary": {
                            "decision": "allow",
                            "confirmation": {
                                "impact_preview": {"preview_targets": ["secret-target.txt"]},
                            },
                        },
                        "execution_summary": {
                            "status": "executed",
                            "message": "Contains secret phrase",
                        },
                    },
                ),
            )

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            recent = dashboard.metadata["system"]["memory"]["recent"]
            self.assertEqual(len(recent), 1)
            recent_json = json.dumps(recent, ensure_ascii=False)
            self.assertNotIn("secret phrase", recent_json)
            self.assertNotIn("my secret body", recent_json)
            self.assertNotIn("secret-target.txt", recent_json)
            self.assertEqual(
                recent[0]["payload"]["structured_request"]["filters"]["content_contains"]["present"],
                True,
            )
            self.assertGreater(
                recent[0]["payload"]["structured_request"]["filters"]["content_contains"]["length"],
                0,
            )
            self.assertTrue(
                recent[0]["payload"]["plan_summary"]["summary"].startswith("redacted_summary(length=")
            )
            self.assertIn(
                "count",
                recent[0]["payload"]["policy_summary"]["confirmation"]["impact_preview"]["preview_targets"],
            )

    def test_system_dashboard_includes_memory_operational_health_and_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-ops",
                    created_at="2026-01-01T00:00:00+00:00",
                    updated_at="2026-01-01T00:00:00+00:00",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-ops"},
                        "request": {"action": "show", "resource_type": "diagnostic", "target": "memory"},
                    },
                    lineage={"request_id": "req-ops", "related_memory_ids": ["task-missing"]},
                    payload={"request_id": "req-ops", "status": "completed"},
                ),
            )
            all_index_path = base / ".folder_agent_runtime" / "memory" / "all.jsonl"
            all_index_path.write_text(all_index_path.read_text(encoding="utf-8") + "{bad\n", encoding="utf-8")

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            memory = dashboard.metadata["system"]["memory"]
            self.assertEqual(memory["summary"]["record_count"], 1)
            self.assertEqual(memory["health"]["status"], "degraded")
            self.assertEqual(memory["health"]["malformed"]["all_index_count"], 1)
            self.assertGreaterEqual(memory["retention"]["archive_candidate_count"], 1)
            self.assertIn("index_size_bytes", memory["growth"])

    def test_system_dashboard_aggregates_health_capacity_assets_and_delivery(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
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
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            result = build_system_dashboard(base)

            self.assertTrue(result.success)
            system = result.metadata["system"]
            self.assertIn("capacity", system)
            self.assertIn("assets", system)
            self.assertIn("distribution", system)
            self.assertGreater(system["summary"]["active_asset_count"], 0)
            self.assertGreaterEqual(system["capacity"]["rule_count"], 1)
            self.assertGreaterEqual(system["assets"]["summary"]["asset_type_counts"]["rule"], 1)
            self.assertGreaterEqual(system["distribution"]["pending_delivery_count"], 1)
            self.assertEqual(system["workbench"]["summary"]["due_rule_count"], 1)
            self.assertIn("capacity_pressure", system["health"])
            self.assertGreaterEqual(
                system["distribution"]["delivery"]["primary_channel_counts"]["workspace_inbox"],
                1,
            )
            self.assertGreaterEqual(
                system["distribution"]["delivery"]["primary_channel_counts"]["recovery_center"],
                1,
            )
            self.assertGreaterEqual(system["distribution"]["delivery"]["shareable_count"], 1)
            self.assertGreaterEqual(system["memory"]["summary"]["record_count"], 1)
            self.assertIn("task", system["memory"]["summary"]["type_counts"])
            self.assertIn("rule_run", system["memory"]["summary"]["type_counts"])

    def test_distribution_pending_count_includes_recovery_center_handoffs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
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
            self.assertTrue(enable_rule(base, "copy_txt").success)
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            distribution = dashboard.metadata["system"]["distribution"]
            self.assertGreaterEqual(distribution["delivery"]["recovery_pending_count"], 1)
            self.assertGreaterEqual(
                distribution["delivery"]["primary_channel_counts"]["recovery_center"],
                1,
            )
            self.assertEqual(
                distribution["pending_delivery_count"],
                distribution["delivery"]["recovery_pending_count"],
            )

    def test_retention_and_capacity_reports_identify_archive_candidates_and_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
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
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            old_timestamp = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
            for path in (base / ".folder_agent_runtime" / "tasks").glob("*.json"):
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["created_at"] = old_timestamp
                payload["updated_at"] = old_timestamp
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            for path in (base / ".folder_agent_runtime" / "rule_runs").glob("*.json"):
                payload = json.loads(path.read_text(encoding="utf-8"))
                payload["created_at"] = old_timestamp
                payload["completed_at"] = old_timestamp
                path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            request_log_path = base / ".folder_agent_runtime" / "request_log.jsonl"
            request_log_path.parent.mkdir(parents=True, exist_ok=True)
            request_log_path.write_text(
                "\n".join(json.dumps({"request_id": str(index)}) for index in range(600)),
                encoding="utf-8",
            )

            retention = build_retention_report(base)
            capacity = build_capacity_report(base)

            self.assertTrue(retention.success)
            self.assertGreaterEqual(retention.metadata["retention"]["archive_candidate_count"], 2)
            self.assertGreaterEqual(retention.metadata["retention"]["rotation_candidate_count"], 1)

            self.assertTrue(capacity.success)
            self.assertTrue(capacity.metadata["capacity"]["cleanup_needed"])
            self.assertIn(capacity.metadata["capacity"]["pressure"]["request_log"], {"medium", "high"})

    def test_large_request_log_and_journal_rotate_even_with_low_entry_counts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runtime_dir = base / ".folder_agent_runtime"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            request_log_path = runtime_dir / "request_log.jsonl"
            journal_path = runtime_dir / "journal.json"

            large_request_payload = "r" * (REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES + 1024)
            request_log_path.write_text(
                json.dumps({"request_id": "req-1", "payload": large_request_payload}) + "\n",
                encoding="utf-8",
            )

            large_journal_payload = "j" * (JOURNAL_SIZE_SOFT_LIMIT_BYTES + 1024)
            journal_path.write_text(
                json.dumps(
                    [
                        {
                            "task_id": "task-1",
                            "action": "copy",
                            "payload": large_journal_payload,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            assets = build_asset_catalog(base)
            capacity = build_capacity_report(base)
            retention = build_retention_report(base)

            self.assertTrue(assets.success)
            asset_items = {
                item["asset_type"]: item
                for item in assets.metadata["assets"]["items"]
                if item["asset_type"] in {"request_log", "journal"}
            }
            self.assertEqual(asset_items["request_log"]["status"], "medium")
            self.assertEqual(asset_items["request_log"]["retention_action"], "rotate")
            self.assertEqual(asset_items["request_log"]["lifecycle_stage"], "attention")
            self.assertEqual(asset_items["journal"]["status"], "medium")
            self.assertEqual(asset_items["journal"]["retention_action"], "rotate")
            self.assertEqual(asset_items["journal"]["lifecycle_stage"], "attention")

            self.assertTrue(capacity.success)
            capacity_payload = capacity.metadata["capacity"]
            self.assertTrue(capacity_payload["cleanup_needed"])
            self.assertEqual(capacity_payload["pressure"]["request_log"], "medium")
            self.assertEqual(capacity_payload["pressure"]["journal"], "medium")
            self.assertEqual(capacity_payload["pressure_detail"]["request_log_count"], "low")
            self.assertEqual(capacity_payload["pressure_detail"]["request_log_size"], "medium")
            self.assertEqual(capacity_payload["pressure_detail"]["journal_count"], "low")
            self.assertEqual(capacity_payload["pressure_detail"]["journal_size"], "medium")

            self.assertTrue(retention.success)
            self.assertEqual(retention.metadata["retention"]["rotation_candidate_count"], 2)
            rotation_asset_types = {
                item["asset_type"] for item in retention.metadata["retention"]["rotation_candidates"]
            }
            self.assertEqual(rotation_asset_types, {"request_log", "journal"})

    def test_system_dashboard_includes_external_interop_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            create_file(base, "notes.txt")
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
            self.assertTrue(
                import_external_bundle(base, exported.metadata["export"]["destination_path"], connector_name="shared_drop").success
            )

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            interop = dashboard.metadata["system"]["interop"]
            self.assertEqual(interop["summary"]["connector_count"], 1)
            self.assertEqual(interop["summary"]["export_count"], 1)
            self.assertEqual(interop["summary"]["import_count"], 1)
            self.assertGreaterEqual(dashboard.metadata["system"]["distribution"]["pending_delivery_count"], 1)

    def test_system_dashboard_exposes_normalized_legacy_interop_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runtime_dir = base / ".folder_agent_runtime" / "external"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            (runtime_dir / "events.jsonl").write_text(
                json.dumps(
                    {
                        "event_id": "event-1",
                        "request_id": "req-legacy",
                        "source": "external",
                        "connector_name": "partner_share",
                        "action": "show",
                        "resource_type": "diagnostic",
                        "target": "system",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            (runtime_dir / "receipts.jsonl").write_text(
                json.dumps(
                    {
                        "receipt_id": "receipt-1",
                        "request_id": "req-legacy",
                        "connector_name": "callback_sink",
                        "status": "executed",
                        "bundle_id": "bundle-1",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            dashboard = build_system_dashboard(base)

            self.assertTrue(dashboard.success)
            interop = dashboard.metadata["system"]["interop"]
            self.assertEqual(interop["recent_triggers"][0]["context"]["workspace"]["source"], "external")
            self.assertEqual(
                interop["recent_receipts"][0]["context"]["connectors"]["receipt_connector_name"],
                "callback_sink",
            )

    def test_boundary_and_stability_reports_surface_unsafe_and_attention_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as otherdir:
            base = Path(tmpdir)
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
            blocked = run_rule(base, "copy_txt", dry_run=False)
            self.assertFalse(blocked.success)

            boundaries = build_boundary_report(
                base,
                governance_config=GovernanceConfig(
                    allowed_roots=[otherdir],
                    protect_hidden_paths=False,
                    protected_names=[],
                ),
            )
            stability = build_stability_report(base)

            self.assertTrue(boundaries.success)
            self.assertFalse(boundaries.metadata["boundaries"]["safe"])
            self.assertTrue(boundaries.metadata["boundaries"]["findings"])

            self.assertTrue(stability.success)
            self.assertEqual(stability.metadata["stability"]["status"], "watch")
            self.assertEqual(stability.metadata["stability"]["blocked_rule_run_count"], 1)
