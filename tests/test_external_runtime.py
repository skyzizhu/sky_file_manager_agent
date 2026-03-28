import json
import tempfile
import unittest
from pathlib import Path

from folder_agent.external_runtime import (
    build_external_interop_report,
    export_workspace_bundle,
    import_external_bundle,
    list_external_connectors,
    record_external_trigger,
    record_external_receipt,
    register_external_connector,
    show_external_connector,
)
from folder_agent.memory_layer import list_memory_for_request, list_memory_records_by_type
from folder_agent.task_catalog import save_rule
from folder_core.operations import RUNTIME_DIR_NAME, create_file, create_folder


class ExternalRuntimeTests(unittest.TestCase):
    def test_register_export_import_and_report_external_interop(self) -> None:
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

            created = register_external_connector(
                base,
                "shared_drop",
                kind="shared_directory",
                target=str(external_root),
                scope_paths=["team_a"],
            )
            self.assertTrue(created.success)

            listed = list_external_connectors(base)
            self.assertTrue(listed.success)
            self.assertEqual(listed.metadata["summary"]["connector_count"], 1)

            shown = show_external_connector(base, "shared_drop")
            self.assertTrue(shown.success)
            self.assertEqual(shown.metadata["connector"]["kind"], "shared_directory")

            exported = export_workspace_bundle(base, "daily-sync", connector_name="shared_drop")
            self.assertTrue(exported.success)
            destination_path = Path(exported.metadata["export"]["destination_path"])
            self.assertTrue(destination_path.exists())

            imported = import_external_bundle(base, str(destination_path), connector_name="shared_drop")
            self.assertTrue(imported.success)

            report = build_external_interop_report(base)
            self.assertTrue(report.success)
            interop = report.metadata["interop"]
            trigger_memory = list_memory_records_by_type(base, "external_trigger", limit=10)
            receipt_memory = list_memory_records_by_type(base, "external_receipt", limit=10)
            delivery_memory = list_memory_records_by_type(base, "delivery_event", limit=10)
            self.assertEqual(interop["summary"]["connector_count"], 1)
            self.assertEqual(interop["summary"]["export_count"], 1)
            self.assertEqual(interop["summary"]["import_count"], 1)
            self.assertEqual(interop["summary"]["export_pending_count"], 1)
            self.assertEqual(interop["summary"]["import_review_count"], 1)
            self.assertGreaterEqual(interop["summary"]["pending_handoff_count"], 2)
            self.assertEqual(len(trigger_memory), 0)
            self.assertEqual(len(receipt_memory), 0)
            self.assertEqual(len(delivery_memory), 2)
            self.assertEqual(delivery_memory[0]["payload"]["direction"], "import")
            self.assertEqual(delivery_memory[1]["payload"]["direction"], "export")

    def test_external_trigger_and_receipt_write_specific_memory_types(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_share",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["drop"],
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(external_root),
                    scope_paths=["callbacks"],
                ).success
            )

            trigger = record_external_trigger(
                base,
                request_id="req-1",
                source="external",
                connector_name="partner_share",
                action="show",
                resource_type="diagnostic",
                target="system",
                metadata={"trace_id": "abc"},
            )
            receipt = record_external_receipt(
                base,
                request_id="req-1",
                connector_name="callback_sink",
                status="executed",
                execution={"status": "completed", "message": "ok"},
                bundle_id="bundle-1",
                metadata={"attempt": 1},
            )

            assert trigger is not None
            assert receipt is not None
            trigger_memory = list_memory_records_by_type(base, "external_trigger", limit=5)
            receipt_memory = list_memory_records_by_type(base, "external_receipt", limit=5)
            self.assertEqual(len(trigger_memory), 1)
            self.assertEqual(len(receipt_memory), 1)
            self.assertEqual(trigger_memory[0]["payload"]["event_id"], trigger["event_id"])
            self.assertEqual(receipt_memory[0]["payload"]["receipt_id"], receipt["receipt_id"])
            self.assertEqual(trigger_memory[0]["payload"]["connector_name"], "partner_share")
            self.assertEqual(receipt_memory[0]["payload"]["connector_name"], "callback_sink")
            self.assertEqual(trigger_memory[0]["lineage"]["parent_memory_id"], "request-req-1")
            self.assertEqual(receipt_memory[0]["lineage"]["parent_memory_id"], "request-req-1")
            request_memory = list_memory_for_request(base, "req-1", limit=10)
            self.assertGreaterEqual(len(request_memory), 2)

    def test_invalid_connectors_cannot_export_or_import(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)

            relative_connector = register_external_connector(
                base,
                "relative_drop",
                kind="shared_directory",
                target="relative/drop",
                scope_paths=["team_a"],
            )
            self.assertFalse(relative_connector.success)
            self.assertEqual(relative_connector.metadata["connector"]["status"], "invalid")

            relative_export = export_workspace_bundle(base, "blocked-export", connector_name="relative_drop")
            self.assertFalse(relative_export.success)
            self.assertIn("not active", relative_export.message)

            runtime_target = base / RUNTIME_DIR_NAME / "external_share"
            invalid_connector = register_external_connector(
                base,
                "runtime_drop",
                kind="shared_directory",
                target=str(runtime_target),
                scope_paths=["team_b"],
            )
            self.assertFalse(invalid_connector.success)
            self.assertEqual(invalid_connector.metadata["connector"]["status"], "invalid")

            source_dir = runtime_target / "team_b" / "incoming"
            source_dir.mkdir(parents=True, exist_ok=True)
            bundle_path = source_dir / "bundle.json"
            bundle_path.write_text(
                json.dumps({"bundle_name": "incoming", "contents": {"rules": []}}, ensure_ascii=False),
                encoding="utf-8",
            )

            invalid_import = import_external_bundle(base, str(bundle_path), connector_name="runtime_drop")
            self.assertFalse(invalid_import.success)
            self.assertIn("not active", invalid_import.message)

    def test_external_interop_report_normalizes_legacy_event_and_receipt_context(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            runtime_dir = base / RUNTIME_DIR_NAME / "external"
            runtime_dir.mkdir(parents=True, exist_ok=True)
            (runtime_dir / "events.jsonl").write_text(
                json.dumps(
                    {
                        "event_id": "event-1",
                        "request_id": "req-1",
                        "source": "external",
                        "connector_name": "partner_share",
                        "action": "show",
                        "resource_type": "diagnostic",
                        "target": "system",
                        "metadata": {"token": "[redacted]"},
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
                        "request_id": "req-1",
                        "connector_name": "callback_sink",
                        "status": "executed",
                        "bundle_id": "bundle-1",
                        "metadata": {"trace": "ok"},
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            report = build_external_interop_report(base)

            self.assertTrue(report.success)
            recent_trigger = report.metadata["interop"]["recent_triggers"][0]
            recent_receipt = report.metadata["interop"]["recent_receipts"][0]
            self.assertEqual(recent_trigger["context"]["workspace"]["source"], "external")
            self.assertEqual(
                recent_trigger["context"]["connectors"]["external_connector_name"],
                "partner_share",
            )
            self.assertEqual(recent_receipt["context"]["request"]["action"], "confirm_receipt")
            self.assertEqual(
                recent_receipt["context"]["connectors"]["receipt_connector_name"],
                "callback_sink",
            )
