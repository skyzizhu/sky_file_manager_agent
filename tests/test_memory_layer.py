import tempfile
import unittest
from pathlib import Path
from unittest import mock

from folder_agent import memory_layer
from folder_agent.memory_layer import (
    build_memory_health_report,
    build_memory_lineage,
    build_memory_record,
    build_memory_retention_report,
    build_memory_summary,
    get_memory,
    get_memory_record,
    list_related_memory,
    list_memory_by_type,
    list_memory_for_orchestration,
    list_memory_for_request,
    list_memory_for_task,
    list_memory_records_by_type,
    list_recent_memory,
    list_recent_memory_records,
    read_memory_health_payload,
    read_memory_retention_payload,
    read_memory_summary_payload,
    read_recent_memory_records,
    record_delivery_event_memory,
    record_external_receipt_memory,
    record_external_trigger_memory,
    record_orchestration_memory,
    record_request_memory,
    record_rule_run_memory,
    record_task_memory,
    record_template_run_memory,
    safe_record_request_memory,
    stitch_memory_lineage,
    write_memory_record,
)
from folder_agent.observability import append_request_log


class MemoryLayerTests(unittest.TestCase):
    def test_memory_store_writes_reads_and_lists_latest_records(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            request_record = write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-req-1",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"},
                        "request": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                    },
                    lineage={"request_id": "req-1"},
                    payload={"request_id": "req-1", "status": "accepted"},
                ),
            )
            updated_task_record = write_memory_record(
                base,
                build_memory_record(
                    memory_type="task",
                    memory_id="task-task-1",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-1", "task_id": "task-1"},
                    payload={"task_id": "task-1", "status": "completed"},
                ),
            )
            write_memory_record(
                base,
                {
                    **updated_task_record,
                    "payload": {"task_id": "task-1", "status": "rolled_back"},
                },
            )

            loaded = get_memory_record(base, "task-task-1")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["payload"]["status"], "rolled_back")
            self.assertEqual(loaded["lineage"]["task_id"], "task-1")

            recent = list_recent_memory_records(base, limit=5)
            self.assertEqual([record["memory_id"] for record in recent], ["task-task-1", "request-req-1"])

            request_records = list_memory_records_by_type(base, "request", limit=5)
            self.assertEqual(len(request_records), 1)
            self.assertEqual(request_records[0]["memory_id"], request_record["memory_id"])

            task_records = list_memory_records_by_type(base, "task", limit=5)
            self.assertEqual(len(task_records), 1)
            self.assertEqual(task_records[0]["payload"]["status"], "rolled_back")

    def test_request_memory_adapter_normalizes_legacy_request_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            record = record_request_memory(
                base,
                {
                    "request_id": "req-legacy",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "action": "show",
                    "resource_type": "diagnostic",
                    "input": {
                        "cwd": tmpdir,
                        "source": "terminal",
                        "session_id": "session-1",
                    },
                },
            )

            self.assertEqual(record["memory_type"], "request")
            self.assertEqual(record["lineage"]["request_id"], "req-legacy")
            self.assertEqual(record["context_summary"]["workspace"]["cwd"], tmpdir)
            self.assertEqual(record["context_summary"]["request"]["action"], "show")

    def test_append_request_log_boundary_owns_request_memory_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            append_request_log(
                base,
                {
                    "request_id": "req-boundary",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "action": "show",
                    "resource_type": "diagnostic",
                    "structured_request_summary": {
                        "action": "show",
                        "resource_type": "diagnostic",
                        "target": "system",
                    },
                    "plan_summary": {"planner_source": "generic_intent_planner_v1", "step_count": 1},
                    "policy_summary": {"decision": "allow"},
                    "execution_summary": {"status": "executed", "outcome": "success"},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-boundary"},
                        "request": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                    },
                },
            )

            records = list_memory_records_by_type(base, "request", limit=5)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["memory_id"], "request-req-boundary")
            self.assertEqual(records[0]["payload"]["structured_request"]["target"], "system")

    def test_core_runtime_memory_payloads_use_minimal_type_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            request_record = record_request_memory(
                base,
                {
                    "request_id": "req-minimal",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "structured_request_summary": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                    "plan_summary": {"planner_source": "generic_intent_planner_v1", "step_count": 1},
                    "policy_summary": {"decision": "allow", "effective_risk_level": "low"},
                    "execution_summary": {"status": "executed", "outcome": "success"},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-minimal"},
                        "request": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                    },
                },
            )
            self.assertEqual(
                sorted(request_record["payload"].keys()),
                ["execution_summary", "input_summary", "plan_summary", "policy_summary", "request_id", "structured_request"],
            )

            task_record = record_task_memory(
                base,
                {
                    "task_id": "task-minimal",
                    "status": "completed",
                    "message": "Task finished.",
                    "action": "create",
                    "resource_type": "file",
                    "flow_type": "",
                    "step_results": [{"step_id": "step-1"}],
                    "dry_run": False,
                    "rollback_supported": True,
                    "runtime_context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-minimal"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                        "lineage": {"relation_type": "redo", "source_task_id": "task-old", "source_request_id": "req-old"},
                    },
                },
            )
            self.assertEqual(
                sorted(task_record["payload"].keys()),
                ["action", "execution_summary", "flow_type", "linkage", "message", "resource_type", "runtime_context_summary", "status", "task_id"],
            )

            orchestration_record = record_orchestration_memory(
                base,
                {
                    "run_id": "orch-minimal",
                    "status": "awaiting_receipt",
                    "origin": {"kind": "request", "reference": "demo", "request_id": "req-minimal"},
                    "delivery": {
                        "connector_name": "partner_drop",
                        "callback_connector": "callback_sink",
                        "bundle_name": "bundle-a",
                        "status": "awaiting_receipt",
                        "receipt_status": "pending",
                    },
                    "retry": {"attempt_count": 1, "max_attempt_count": 3, "retryable": True},
                    "compensation": {"task_id": "task-minimal", "state": "available", "required": True},
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-minimal"},
                        "connectors": {"delivery_connector_name": "partner_drop", "receipt_connector_name": "callback_sink"},
                    },
                    "local_execution": {"task_ids": ["task-minimal"]},
                },
            )
            self.assertEqual(
                sorted(orchestration_record["payload"].keys()),
                ["compensation_summary", "delivery_summary", "origin", "receipt_summary", "retry_summary", "run_id", "status"],
            )

    def test_extended_runtime_memory_payloads_use_type_specific_minimal_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            trigger = record_external_trigger_memory(
                base,
                {
                    "event_id": "event-1",
                    "request_id": "req-1",
                    "source": "external",
                    "connector_name": "partner_share",
                    "accepted": True,
                    "action": "show",
                    "resource_type": "diagnostic",
                    "target": "system",
                    "metadata": {"trace": "ok"},
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "external", "request_id": "req-1"},
                        "connectors": {"external_connector_name": "partner_share"},
                    },
                },
            )
            receipt = record_external_receipt_memory(
                base,
                {
                    "receipt_id": "receipt-1",
                    "request_id": "req-1",
                    "connector_name": "callback_sink",
                    "status": "executed",
                    "bundle_id": "bundle-1",
                    "execution_status": "completed",
                    "execution_message": "ok",
                    "metadata": {"attempt": 1},
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "receipt", "request_id": "req-1"},
                        "connectors": {"receipt_connector_name": "callback_sink"},
                    },
                },
            )
            delivery = record_delivery_event_memory(
                base,
                {
                    "export_id": "export-1",
                    "bundle_name": "daily-sync",
                    "connector_name": "partner_share",
                    "status": "delivered",
                    "receipt_status": "pending",
                    "bundle_size_bytes": 128,
                    "destination_path": "/tmp/drop/bundle.json",
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "external", "request_id": "req-1"},
                        "connectors": {"external_connector_name": "partner_share"},
                    },
                },
            )
            rule_run = record_rule_run_memory(
                base,
                {
                    "run_id": "run-1",
                    "rule_name": "copy_txt",
                    "rule_version": 2,
                    "trigger": "manual",
                    "status": "completed",
                    "message": "Rule executed.",
                    "dry_run": False,
                    "target_count": 1,
                    "task_id": "task-1",
                    "execution_summary": {"status": "completed", "task_ids": ["task-1"]},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "rule_runtime", "request_id": "run-1"},
                        "request": {"action": "apply", "resource_type": "rule", "target": "copy_txt"},
                    },
                },
            )
            template_run = record_template_run_memory(
                base,
                {
                    "request_id": "req-template",
                    "template_name": "archive_files_by_suffix",
                    "status": "completed",
                    "message": "Template applied.",
                    "task_id": "task-template",
                    "execution_summary": {"status": "completed", "task_id": "task-template"},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-template"},
                        "request": {"action": "apply", "resource_type": "template", "target": "archive_files_by_suffix"},
                    },
                },
            )

            self.assertEqual(trigger["memory_type"], "external_trigger")
            self.assertEqual(sorted(trigger["payload"].keys()), ["accepted", "action", "connector_name", "event_id", "metadata", "request_id", "resource_type", "source", "target"])
            self.assertEqual(receipt["memory_type"], "external_receipt")
            self.assertEqual(sorted(receipt["payload"].keys()), ["bundle_id", "connector_name", "execution_message", "execution_status", "metadata", "receipt_id", "request_id", "status"])
            self.assertEqual(delivery["memory_type"], "delivery_event")
            self.assertEqual(sorted(delivery["payload"].keys()), ["bundle_name", "bundle_size_bytes", "connector_name", "delivery_id", "destination_path", "direction", "has_recovery", "has_user_report", "receipt_status", "rule_count", "source_path", "status"])
            self.assertEqual(rule_run["memory_type"], "rule_run")
            self.assertEqual(sorted(rule_run["payload"].keys()), ["dry_run", "duplicate_of_run_id", "execution_summary", "message", "plan_summary", "policy_summary", "rule_name", "rule_version", "run_id", "status", "target_count", "task_id", "trigger"])
            self.assertEqual(template_run["memory_type"], "template_run")
            self.assertEqual(sorted(template_run["payload"].keys()), ["execution_summary", "message", "plan_summary", "policy_summary", "request_id", "status", "structured_request", "task_id", "template_name"])

    def test_memory_read_api_supports_query_filters_and_lineage_stitching(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            record_request_memory(
                base,
                {
                    "request_id": "req-1",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "structured_request_summary": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                },
            )
            record_task_memory(
                base,
                {
                    "task_id": "task-1",
                    "status": "completed",
                    "message": "done",
                    "action": "create",
                    "resource_type": "file",
                    "runtime_context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                },
            )
            orchestration = record_orchestration_memory(
                base,
                {
                    "run_id": "run-1",
                    "status": "awaiting_receipt",
                    "origin": {"kind": "request", "reference": "notes", "request_id": "req-1"},
                    "delivery": {"connector_name": "partner_drop", "status": "awaiting_receipt"},
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"},
                    },
                    "local_execution": {"task_ids": ["task-1"]},
                },
            )
            record_external_trigger_memory(
                base,
                {
                    "event_id": "event-1",
                    "request_id": "req-1",
                    "connector_name": "partner_drop",
                    "source": "external",
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "external", "request_id": "req-1"},
                        "connectors": {"external_connector_name": "partner_drop"},
                    },
                },
            )
            record_rule_run_memory(
                base,
                {
                    "run_id": "rule-run-1",
                    "rule_name": "copy_txt",
                    "status": "completed",
                    "task_id": "task-1",
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "rule_runtime", "request_id": "req-1"},
                        "request": {"action": "apply", "resource_type": "rule", "target": "copy_txt"},
                    },
                },
            )

            self.assertIsNotNone(get_memory(base, "orchestration-run-1"))
            self.assertEqual(len(list_recent_memory(base, limit=10)), 5)
            self.assertEqual(len(list_memory_by_type(base, "external_trigger", connector_name="partner_drop", limit=5)), 1)
            self.assertEqual(len(list_memory_for_request(base, "req-1", limit=10)), 5)
            self.assertEqual(len(list_memory_for_task(base, "task-1", limit=10)), 3)
            self.assertEqual(list_memory_for_orchestration(base, orchestration["lineage"]["run_id"], limit=5)[0]["memory_type"], "orchestration")
            stitched = stitch_memory_lineage(base, task_id="task-1", limit=10)
            self.assertEqual(stitched["anchor"]["request_id"], "req-1")
            self.assertEqual(stitched["anchor"]["task_id"], "task-1")
            self.assertEqual(stitched["anchor"]["run_id"], "run-1")
            self.assertGreaterEqual(stitched["counts"]["by_type"]["request"], 1)
            self.assertGreaterEqual(stitched["counts"]["by_type"]["task"], 1)
            self.assertGreaterEqual(stitched["counts"]["by_type"]["orchestration"], 1)

    def test_memory_public_read_adapters_and_safe_boundary_write_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            record_request_memory(
                base,
                {
                    "request_id": "req-read-api",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "created_at": "2026-03-28T00:00:00+00:00",
                    "structured_request_summary": {"action": "show", "resource_type": "diagnostic", "target": "memory"},
                    "execution_summary": {"status": "executed"},
                },
            )

            recent = read_recent_memory_records(base, limit=5)
            summary = read_memory_summary_payload(base)
            health = read_memory_health_payload(base)
            retention = read_memory_retention_payload(base)

            self.assertEqual(len(recent), 1)
            self.assertEqual(summary["record_count"], 1)
            self.assertEqual(health["status"], "ready")
            self.assertIn("profiles", retention)

            with mock.patch("folder_agent.memory_layer.record_request_memory", side_effect=OSError("boom")):
                self.assertIsNone(
                    safe_record_request_memory(
                        base,
                        {"request_id": "req-safe", "source": "terminal", "cwd": tmpdir},
                    )
                )

    def test_memory_lineage_and_related_lookup_cover_core_runtime_relationships(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            request = record_request_memory(
                base,
                {
                    "request_id": "req-main",
                    "cwd": tmpdir,
                    "source": "terminal",
                    "structured_request_summary": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    "context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-main"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                },
            )
            source_task = record_task_memory(
                base,
                {
                    "task_id": "task-source",
                    "status": "completed",
                    "message": "created",
                    "action": "create",
                    "resource_type": "file",
                    "runtime_context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-main"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                },
            )
            derived_task = record_task_memory(
                base,
                {
                    "task_id": "task-derived",
                    "status": "completed",
                    "message": "redone",
                    "action": "create",
                    "resource_type": "file",
                    "runtime_context_summary": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-redo"},
                        "request": {"action": "redo", "resource_type": "task", "target": "task-source"},
                        "lineage": {
                            "relation_type": "redo",
                            "source_task_id": "task-source",
                            "source_request_id": "req-main",
                        },
                    },
                },
            )
            orchestration = record_orchestration_memory(
                base,
                {
                    "run_id": "run-1",
                    "status": "awaiting_receipt",
                    "origin": {"kind": "request", "request_id": "req-redo"},
                    "delivery": {
                        "connector_name": "partner_drop",
                        "status": "awaiting_receipt",
                        "last_receipt_id": "receipt-1",
                    },
                    "context": {"workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-redo"}},
                    "local_execution": {"task_ids": ["task-derived"]},
                },
            )
            receipt = record_external_receipt_memory(
                base,
                {
                    "receipt_id": "receipt-1",
                    "request_id": "req-redo",
                    "connector_name": "callback_sink",
                    "status": "executed",
                    "bundle_id": "bundle-1",
                    "metadata": {"run_id": "run-1", "task_id": "task-derived"},
                    "context": {"workspace": {"cwd": tmpdir, "source": "receipt", "request_id": "req-redo"}},
                },
            )

            self.assertEqual(source_task["lineage"]["parent_memory_id"], request["memory_id"])
            self.assertEqual(derived_task["lineage"]["parent_memory_id"], source_task["memory_id"])
            self.assertIn(request["memory_id"], derived_task["lineage"]["related_memory_ids"])
            self.assertEqual(orchestration["lineage"]["parent_memory_id"], derived_task["memory_id"])
            self.assertIn(receipt["memory_id"], orchestration["lineage"]["related_memory_ids"])
            self.assertIn(orchestration["memory_id"], receipt["lineage"]["related_memory_ids"])

            related = list_related_memory(base, derived_task["memory_id"], limit=10)
            related_ids = {record["memory_id"] for record in related}
            self.assertIn(request["memory_id"], related_ids)
            self.assertIn(source_task["memory_id"], related_ids)
            self.assertIn(orchestration["memory_id"], related_ids)
            self.assertIn(receipt["memory_id"], related_ids)

            lineage = build_memory_lineage(base, memory_id=derived_task["memory_id"], limit=10)
            self.assertEqual(lineage["seed_memory_id"], derived_task["memory_id"])
            self.assertGreaterEqual(lineage["related_counts"]["by_type"]["orchestration"], 1)
            self.assertGreaterEqual(lineage["related_counts"]["by_type"]["external_receipt"], 1)

    def test_partial_append_failure_rolls_back_new_record_visibility(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            record = build_memory_record(
                memory_type="request",
                memory_id="request-req-fail",
                context_summary={
                    "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-fail"},
                    "request": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                },
                lineage={"request_id": "req-fail"},
                payload={"request_id": "req-fail"},
            )

            original_append = memory_layer._append_jsonl
            call_count = {"value": 0}

            def flaky_append(path: Path, payload: dict) -> None:
                call_count["value"] += 1
                original_append(path, payload)
                if call_count["value"] == 2:
                    raise OSError("simulated type append failure")

            with mock.patch("folder_agent.memory_layer._append_jsonl", side_effect=flaky_append):
                with self.assertRaises(OSError):
                    write_memory_record(base, record)

            self.assertIsNone(get_memory_record(base, "request-req-fail"))
            self.assertEqual(list_recent_memory_records(base, limit=5), [])
            self.assertEqual(list_memory_records_by_type(base, "request", limit=5), [])

    def test_partial_append_failure_restores_previous_record_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            original = write_memory_record(
                base,
                build_memory_record(
                    memory_type="task",
                    memory_id="task-task-rollback",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-rollback"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-rollback", "task_id": "task-rollback"},
                    payload={"task_id": "task-rollback", "status": "completed"},
                ),
            )

            updated = {
                **original,
                "payload": {"task_id": "task-rollback", "status": "rolled_back"},
            }

            original_append = memory_layer._append_jsonl
            call_count = {"value": 0}

            def flaky_append(path: Path, payload: dict) -> None:
                call_count["value"] += 1
                original_append(path, payload)
                if call_count["value"] == 2:
                    raise OSError("simulated type append failure")

            with mock.patch("folder_agent.memory_layer._append_jsonl", side_effect=flaky_append):
                with self.assertRaises(OSError):
                    write_memory_record(base, updated)

            loaded = get_memory_record(base, "task-task-rollback")
            self.assertIsNotNone(loaded)
            assert loaded is not None
            self.assertEqual(loaded["payload"]["status"], "completed")

            recent = list_recent_memory_records(base, limit=5)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["payload"]["status"], "completed")
            typed = list_memory_records_by_type(base, "task", limit=5)
            self.assertEqual(len(typed), 1)
            self.assertEqual(typed[0]["payload"]["status"], "completed")

    def test_request_log_write_failure_does_not_create_memory_only_request_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            class FailingLogPath:
                def open(self, *args, **kwargs):
                    raise OSError("request log write failed")

            with mock.patch("folder_agent.observability._request_log_path", return_value=FailingLogPath()):
                with mock.patch("folder_agent.observability.safe_record_request_memory") as record_memory:
                    with self.assertRaises(OSError):
                        append_request_log(
                            base,
                            {
                                "request_id": "req-no-memory",
                                "cwd": tmpdir,
                                "source": "terminal",
                                "action": "show",
                                "resource_type": "diagnostic",
                            },
                        )
                    record_memory.assert_not_called()

            self.assertIsNone(get_memory_record(base, "request-req-no-memory"))
            self.assertEqual(list_memory_records_by_type(base, "request", limit=5), [])

    def test_memory_operational_views_report_summary_health_and_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            stale_timestamp = "2026-01-01T00:00:00+00:00"
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-req-old",
                    created_at=stale_timestamp,
                    updated_at=stale_timestamp,
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-old"},
                        "request": {"action": "show", "resource_type": "diagnostic", "target": "system"},
                    },
                    lineage={
                        "request_id": "req-old",
                        "parent_memory_id": "",
                        "related_memory_ids": ["task-missing"],
                    },
                    payload={"request_id": "req-old", "status": "completed"},
                ),
            )
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="task",
                    memory_id="task-task-fresh",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-fresh"},
                        "request": {"action": "create", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-fresh", "task_id": "task-fresh"},
                    payload={"task_id": "task-fresh", "status": "executed"},
                ),
            )
            all_index_path = base / ".folder_agent_runtime" / "memory" / "all.jsonl"
            all_index_path.write_text(all_index_path.read_text(encoding="utf-8") + "{broken\n", encoding="utf-8")

            summary = build_memory_summary(base)
            health = build_memory_health_report(base)
            retention = build_memory_retention_report(base)

            self.assertTrue(summary.success)
            self.assertEqual(summary.metadata["memory"]["record_count"], 2)
            self.assertGreaterEqual(summary.metadata["memory"]["type_counts"]["request"], 1)
            self.assertGreaterEqual(summary.metadata["memory"]["status_counts"]["executed"], 1)
            self.assertTrue(health.success)
            self.assertEqual(health.metadata["memory_health"]["status"], "degraded")
            self.assertEqual(health.metadata["memory_health"]["malformed"]["all_index_count"], 1)
            self.assertEqual(health.metadata["memory_health"]["orphaned_correlations"]["count"], 1)
            self.assertTrue(retention.success)
            self.assertGreaterEqual(retention.metadata["memory_retention"]["archive_candidate_count"], 1)
