import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from folder_agent.governance import GovernanceConfig
from folder_agent.external_runtime import build_external_interop_report, record_external_receipt, register_external_connector
from folder_agent.intents import AgentIntent
from folder_agent.memory_layer import get_memory_record, list_memory_records_by_type
from folder_agent.model_adapter import ModelAdapterError
from folder_agent.model_config import ModelProviderConfig
from folder_agent.observability import (
    append_request_log,
    build_metrics_report,
    read_request_log,
    show_task_diagnostics,
)
from folder_agent.planner import build_plan
from folder_agent.planning_service import PlannerServiceError
from folder_agent.policy import evaluate_plan
from folder_agent.runner import FolderAgentRunner, execute_steps, infer_intent
from folder_agent.orchestration_runtime import build_orchestration_report, register_orchestration_run
from folder_agent.rule_runtime import run_rule
from folder_agent.structured_request import normalize_intent_to_structured_request
from folder_agent.system_runtime import build_system_dashboard
from folder_agent.planning_service import PlanningService
from folder_agent.task_catalog import enable_rule, save_rule
from folder_agent.understanding import UnderstandingService
from folder_core.operations import create_file, create_folder


class IntentInferenceTests(unittest.TestCase):
    def test_infers_rename_request(self) -> None:
        intent = infer_intent("Rename folder demo to archive")

        self.assertEqual(intent.action, "rename")
        self.assertEqual(intent.target, "demo")

    def test_infers_explicit_orchestration_detail_request(self) -> None:
        intent = infer_intent("Show orchestration run-123")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "orchestration")
        self.assertEqual(intent.target, "run-123")

    def test_preserves_target_name_case(self) -> None:
        intent = infer_intent("Create folder Demo-App")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.target, "Demo-App")

    def test_unknown_request_stays_unknown(self) -> None:
        intent = infer_intent("Compress all folders from last week")

        self.assertEqual(intent.action, "unknown")


class RunnerTests(unittest.TestCase):
    def test_runner_records_external_trigger_and_receipt(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            receipt_root = Path(extdir)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_share",
                    kind="shared_directory",
                    target=str(receipt_root),
                    scope_paths=["drop"],
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(receipt_root),
                    scope_paths=["callbacks"],
                ).success
            )

            result = runner.run(
                raw_text="Show external connectors",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "callback_connector": "callback_sink",
                },
            )

            self.assertIn(result["execution"]["status"], {"dry-run", "executed"})
            interop = build_external_interop_report(base)
            self.assertEqual(interop.metadata["interop"]["summary"]["trigger_count"], 1)
            self.assertEqual(interop.metadata["interop"]["summary"]["receipt_count"], 1)
            recent_trigger = interop.metadata["interop"]["recent_triggers"][-1]
            recent_receipt = interop.metadata["interop"]["recent_receipts"][-1]
            request_memory = list_memory_records_by_type(base, "request", limit=5)
            trigger_memory = list_memory_records_by_type(base, "external_trigger", limit=10)
            receipt_memory = list_memory_records_by_type(base, "external_receipt", limit=10)
            self.assertEqual(len(request_memory), 1)
            self.assertEqual(request_memory[0]["lineage"]["request_id"], result["request_id"])
            self.assertEqual(request_memory[0]["payload"]["structured_request"]["action"], "show")
            self.assertIn("execution_summary", request_memory[0]["payload"])
            self.assertEqual(len(trigger_memory), 1)
            self.assertEqual(len(receipt_memory), 1)
            self.assertEqual(trigger_memory[0]["payload"]["connector_name"], "partner_share")
            self.assertEqual(receipt_memory[0]["payload"]["connector_name"], "callback_sink")
            self.assertEqual(recent_trigger["context"]["workspace"]["source"], "external")
            self.assertEqual(
                recent_trigger["context"]["connectors"]["external_connector_name"],
                "partner_share",
            )
            self.assertEqual(
                recent_receipt["context"]["connectors"]["receipt_connector_name"],
                "callback_sink",
            )
            self.assertEqual(recent_receipt["context"]["request"]["action"], "show")
            receipt_dir = receipt_root / "callbacks" / "folder_agent_receipts"
            self.assertTrue(receipt_dir.exists())
            self.assertEqual(len(list(receipt_dir.glob("*.json"))), 1)

    def test_runner_request_memory_write_failure_does_not_break_execution(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            with mock.patch("folder_agent.observability.safe_record_request_memory", return_value=None):
                result = runner.run(
                    raw_text="Create folder demo",
                    cwd=tmpdir,
                    execute=True,
                )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertTrue((base / "demo").exists())
            self.assertIsNone(get_memory_record(base, f"request-{result['request_id']}"))

    def test_runner_skips_external_trigger_when_connector_disallows_trigger(self) -> None:
        runner = FolderAgentRunner()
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
                    allow_trigger=False,
                ).success
            )

            result = runner.run(
                raw_text="Show external connectors",
                cwd=tmpdir,
                source="external",
                metadata={"connector_name": "partner_share"},
            )

            self.assertIn(result["execution"]["status"], {"dry-run", "executed"})
            interop = build_external_interop_report(base)
            self.assertEqual(interop.metadata["interop"]["summary"]["trigger_count"], 0)

    def test_runner_redacts_sensitive_external_metadata_in_interop_reports(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            receipt_root = Path(extdir)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_share",
                    kind="shared_directory",
                    target=str(receipt_root),
                    scope_paths=["drop"],
                ).success
            )
            self.assertTrue(
                register_external_connector(
                    base,
                    "callback_sink",
                    kind="receipt_inbox",
                    target=str(receipt_root),
                    scope_paths=["callbacks"],
                ).success
            )

            sensitive_metadata = {
                "connector_name": "partner_share",
                "callback_connector": "callback_sink",
                "token": "token-super-secret",
                "note": "password=hunter2 api_key=abc123 trace=ok",
                "auth_header": "Bearer token=opaque-secret",
            }

            result = runner.run(
                raw_text="Show external connectors",
                cwd=tmpdir,
                source="external",
                metadata=sensitive_metadata,
            )

            self.assertIn(result["execution"]["status"], {"dry-run", "executed"})
            interop = build_external_interop_report(base)
            dashboard = build_system_dashboard(base)

            interop_payload = interop.metadata["interop"]
            system_interop_payload = dashboard.metadata["system"]["interop"]
            serialized_interop = json.dumps(interop_payload, ensure_ascii=False)
            serialized_system_interop = json.dumps(system_interop_payload, ensure_ascii=False)

            for secret in ("token-super-secret", "hunter2", "abc123", "opaque-secret"):
                self.assertNotIn(secret, serialized_interop)
                self.assertNotIn(secret, serialized_system_interop)

            recent_trigger = interop_payload["recent_triggers"][-1]
            recent_receipt = interop_payload["recent_receipts"][-1]
            self.assertEqual(recent_trigger["metadata"]["token"], "[redacted]")
            self.assertIn("[redacted]", recent_trigger["metadata"]["note"])
            self.assertIn("[redacted]", recent_trigger["metadata"]["auth_header"])
            self.assertEqual(recent_receipt["metadata"]["token"], "[redacted]")
            self.assertIn("[redacted]", recent_receipt["metadata"]["note"])

    def test_runner_executes_orchestration_retry_compensate_and_confirm_receipt_actions(self) -> None:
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
            created = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-demo",
                request_id="req-runner-orch",
                execution_payload=execution,
                delivery_connector="partner_drop",
                bundle_name="demo-sync",
                trigger_source="terminal",
            )
            run = created.metadata["run"]

            retry_result = runner.run(
                raw_text=f"Retry orchestration {run['run_id']}",
                cwd=tmpdir,
                execute=True,
            )
            self.assertIn(retry_result["execution"]["status"], {"failed", "partial_failed"})
            self.assertEqual(retry_result["intent"]["resource_type"], "orchestration")

            blocked_compensate = runner.run(
                raw_text=f"Compensate orchestration {run['run_id']}",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(blocked_compensate["execution"]["status"], "blocked")
            self.assertIn("explicit approval", blocked_compensate["execution"]["message"])

            compensate_result = runner.run(
                raw_text=f"Compensate orchestration {run['run_id']}",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(compensate_result["execution"]["status"], "executed")
            self.assertFalse((base / "demo").exists())

            self.assertTrue(
                register_external_connector(
                    base,
                    "receipt_drop",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["receipt_deliveries"],
                    allow_export=True,
                    allow_receipt=True,
                ).success
            )
            receipt_execution = runner.run(
                raw_text="Create folder confirmed",
                cwd=tmpdir,
                execute=True,
            )["execution"]
            receipt_run = register_orchestration_run(
                base,
                origin_kind="request",
                origin_ref="create-confirmed",
                request_id="req-confirm-runner",
                execution_payload=receipt_execution,
                delivery_connector="receipt_drop",
                bundle_name="confirmed-sync",
                trigger_source="terminal",
            ).metadata["run"]
            self.assertEqual(receipt_run["status"], "awaiting_receipt")

            self.assertIsNotNone(
                record_external_receipt(
                    base,
                    request_id="req-confirm-runner",
                    connector_name="receipt_drop",
                    status="executed",
                    execution=receipt_execution,
                )
            )
            confirm_result = runner.run(
                raw_text=f"Confirm receipt for orchestration {receipt_run['run_id']}",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(confirm_result["execution"]["status"], "executed")
            orchestration = build_orchestration_report(base)
            confirmed_run = next(
                item for item in orchestration.metadata["orchestration"]["runs"] if item["run_id"] == receipt_run["run_id"]
            )
            self.assertEqual(confirmed_run["delivery"]["receipt_status"], "received")

    def test_runner_returns_structured_planner_error(self) -> None:
        class FailingPlanningService:
            def plan(self, request, cwd, execute, force):
                raise PlannerServiceError(
                    "Planner model request failed: boom",
                    error_info={"code": "network_error", "stage": "planner", "message": "boom"},
                )

        runner = FolderAgentRunner(planning_service=FailingPlanningService())

        result = runner.run(raw_text="Create folder demo", cwd=".")

        self.assertEqual(result["execution"]["status"], "error")
        self.assertIsNone(result["plan"])
        self.assertEqual(result["planning_error"]["code"], "network_error")
        self.assertEqual(result["error"]["category"], "model_failure")
        self.assertEqual(result["trace"]["events"][-1]["stage"], "result")

    def test_runner_wraps_policy_evaluation_exception_before_policy_assignment(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("folder_agent.runner.evaluate_plan", side_effect=RuntimeError("boom")):
                result = runner.run(
                    raw_text="Create folder demo",
                    cwd=tmpdir,
                    execute=True,
                )

            self.assertEqual(result["execution"]["status"], "error")
            self.assertEqual(result["error"]["code"], "unexpected_runtime_error")
            self.assertEqual(result["error"]["category"], "runtime_failure")
            self.assertEqual(result["trace"]["events"][-1]["stage"], "result")
            self.assertIsNone(result["debug_snapshot"]["policy"])

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["error"]["code"], "unexpected_runtime_error")
            self.assertIsNone(records[0]["debug_snapshot"]["policy"])

    def test_runner_exposes_model_selection_diagnostics_for_understanding_and_planning(self) -> None:
        understanding_config = ModelProviderConfig(
            name="understanding",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        planner_config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )

        class ConfiguredUnderstandingAdapter:
            config = understanding_config

            def understand(self, text: str) -> AgentIntent:
                return AgentIntent(
                    action="create",
                    resource_type="folder",
                    target="Demo",
                    confidence=0.93,
                    reason="Model classified it.",
                )

        class ConfiguredPlannerAdapter:
            config = planner_config

            def plan(self, request, cwd, execute, force):
                from folder_agent.planner import build_plan

                return build_plan(request, cwd, execute, force)

        runner = FolderAgentRunner(
            understanding_service=UnderstandingService(
                model_adapter=ConfiguredUnderstandingAdapter(),
                model_config=understanding_config,
            ),
            planning_service=PlanningService(
                planner_adapter=ConfiguredPlannerAdapter(),
                planner_model_config=planner_config,
            ),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder Demo",
                cwd=tmpdir,
                execute=False,
                debug_understanding=True,
            )

            self.assertEqual(result["understanding"]["selection"]["selected_name"], "understanding")
            self.assertEqual(result["planning"]["selection"]["selected_name"], "planner")
            self.assertEqual(result["understanding"]["selection"]["strategy"], "explicit_config")
            self.assertEqual(result["planning"]["selection"]["strategy"], "explicit_config")
            self.assertEqual(result["understanding"]["selected_model_name"], "understanding")
            self.assertEqual(result["planning"]["selected_model_name"], "planner")
            records = read_request_log(Path(tmpdir))
            self.assertEqual(records[0]["understanding"]["selection"]["selected_name"], "understanding")
            self.assertEqual(records[0]["planning"]["selection"]["selected_name"], "planner")

            metrics = build_metrics_report(Path(tmpdir))
            self.assertEqual(metrics.metadata["metrics"]["understanding_provider_counts"]["glm_openai_compatible"], 1)
            self.assertEqual(metrics.metadata["metrics"]["planner_provider_counts"]["qwen"], 1)
            self.assertEqual(metrics.metadata["metrics"]["understanding_selection_strategies"]["explicit_config"], 1)
            self.assertEqual(metrics.metadata["metrics"]["planner_selection_strategies"]["explicit_config"], 1)
            self.assertEqual(metrics.metadata["metrics"]["understanding_selected_model_counts"]["understanding"], 1)
            self.assertEqual(metrics.metadata["metrics"]["planner_selected_model_counts"]["planner"], 1)

    def test_dry_run_create_does_not_touch_filesystem(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
            )

            self.assertEqual(result["execution"]["status"], "dry-run")
            self.assertFalse((Path(tmpdir) / "demo").exists())

    def test_execute_create_makes_folder(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_execute_delete_requires_explicit_approval(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")

            result = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                force=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_execute_delete_runs_after_explicit_approval(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")

            result = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                force=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertFalse((Path(tmpdir) / "demo").exists())
            self.assertTrue((Path(tmpdir) / ".folder_agent_runtime" / "trash").exists())

    def test_rejects_path_like_folder_name(self) -> None:
        runner = FolderAgentRunner()
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder ../escape",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("single directory name", result["execution"]["message"])
            self.assertFalse((Path(tmpdir).parent / "escape").exists())

    def test_cli_outputs_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_agent.runner",
                    "List folders",
                    "--cwd",
                    tmpdir,
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            payload = json.loads(completed.stdout)
            self.assertEqual(payload["intent"]["action"], "list")
            self.assertEqual(payload["policy"]["decision"], "allow")
            self.assertEqual(payload["execution"]["status"], "executed")
            self.assertIn("folders", payload["execution"]["result"])

    def test_cli_blocks_risky_action_without_approval(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "demo")
            completed = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "folder_agent.runner",
                    "Delete folder demo",
                    "--cwd",
                    tmpdir,
                    "--execute",
                    "--force",
                ],
                check=True,
                capture_output=True,
                text=True,
            )

            payload = json.loads(completed.stdout)
            self.assertEqual(payload["execution"]["status"], "blocked")
            self.assertTrue((Path(tmpdir) / "demo").exists())

    def test_runner_returns_generic_planner_schema(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(
            raw_text="Create folder demo",
            cwd=".",
        )

        self.assertEqual(result["plan"]["planner_source"], "generic_intent_planner_v1")
        self.assertEqual(result["structured_request"]["schema_version"], "1.0")
        self.assertEqual(result["structured_request"]["action"], "create")
        self.assertEqual(result["plan"]["steps"][0]["action"], "create")
        self.assertEqual(result["plan"]["steps"][0]["resource_type"], "folder")
        self.assertEqual(result["policy"]["decision"], "allow")
        self.assertEqual(result["execution"]["status"], "dry-run")
        self.assertIsInstance(result["request_id"], str)
        self.assertEqual(result["trace"]["request_id"], result["request_id"])

    def test_runner_writes_request_log_and_debug_snapshot(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertEqual(result["error"]["category"], "policy_block")
            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["request_id"], result["request_id"])
            self.assertEqual(records[0]["error"]["category"], "policy_block")
            self.assertIn("debug_snapshot", records[0])
            self.assertEqual(
                records[0]["debug_snapshot"]["structured_request"]["content"]["length"],
                5,
            )

    def test_request_log_and_task_diagnostics_do_not_include_raw_request_content(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text='Write "secret content" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            task_id = result["execution"]["result"]["task_id"]

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            debug_snapshot_json = json.dumps(records[0]["debug_snapshot"], ensure_ascii=False)
            self.assertNotIn("secret content", debug_snapshot_json)
            self.assertNotIn("text_preview", records[0]["debug_snapshot"]["request_summary"])
            self.assertTrue(records[0]["debug_snapshot"]["request_summary"]["has_content_payload"])

            diagnostics = runner.run(
                raw_text=f"Show diagnostics for task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(diagnostics["execution"]["status"], "executed")
            diagnostics_json = json.dumps(
                diagnostics["execution"]["result"]["metadata"]["diagnostics"],
                ensure_ascii=False,
            )
            self.assertNotIn("secret content", diagnostics_json)

    def test_request_log_redacts_sensitive_search_filters_and_plan_summary(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run(
                raw_text='Search files with content contains "secret phrase" and first 1',
                cwd=tmpdir,
                execute=False,
            )

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            record_json = json.dumps(records[0], ensure_ascii=False)
            self.assertNotIn("secret phrase", record_json)
            self.assertEqual(
                records[0]["debug_snapshot"]["structured_request"]["filters"]["content_contains"]["length"],
                13,
            )
            self.assertIn("redacted_summary", records[0]["plan_summary"]["summary"])

    def test_diagnostics_do_not_leak_preview_targets_for_search_tasks(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "sensitive-target.txt")

            runner.run(
                raw_text="Search files with suffix txt and first 1",
                cwd=tmpdir,
                execute=True,
            )
            task_files = sorted((Path(tmpdir) / ".folder_agent_runtime" / "tasks").glob("*.json"))
            self.assertEqual(len(task_files), 1)
            task_id = task_files[0].stem

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            self.assertNotIn(
                "sensitive-target.txt",
                json.dumps(records[0]["debug_snapshot"], ensure_ascii=False),
            )

            diagnostics = runner.run(
                raw_text=f"Show diagnostics for task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            diagnostics_json = json.dumps(
                diagnostics["execution"]["result"]["metadata"]["diagnostics"],
                ensure_ascii=False,
            )
            self.assertNotIn("sensitive-target.txt", diagnostics_json)

    def test_task_diagnostics_re_sanitizes_legacy_request_log_payloads(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            append_request_log(
                base,
                {
                    "request_id": "legacy-request",
                    "execution_summary": {"task_ids": ["legacy-task"]},
                    "plan_summary": {
                        "planner_source": "generic_intent_planner_v1",
                        "action": "search",
                        "resource_type": "file",
                        "flow_type": "",
                        "step_count": 1,
                        "risk_level": "low",
                        "requires_confirmation": False,
                        "max_batch_size": 0,
                        "preview_target_count": 1,
                        "summary": "search files with content_contains=secret phrase",
                    },
                    "policy_summary": {
                        "decision": "allow",
                        "reasons": [],
                        "effective_risk_level": "low",
                        "policy_profile": "balanced",
                        "protected_path_hits": [],
                        "budget_usage": {},
                        "confirmation": {
                            "impact_preview": {
                                "preview_targets": ["sensitive-target.txt"],
                            }
                        },
                    },
                    "debug_snapshot": {
                        "structured_request": {
                            "action": "search",
                            "resource_type": "file",
                            "filters": {"content_contains": "secret phrase"},
                        },
                        "plan": {
                            "summary": "search files with content_contains=secret phrase",
                            "preview_targets": ["sensitive-target.txt"],
                            "preview_target_count": 1,
                        },
                    },
                },
            )

            diagnostics = show_task_diagnostics(base, "legacy-task")

            self.assertTrue(diagnostics.success)
            diagnostics_json = json.dumps(
                diagnostics.metadata["diagnostics"],
                ensure_ascii=False,
            )
            self.assertNotIn("secret phrase", diagnostics_json)
            self.assertNotIn("sensitive-target.txt", diagnostics_json)
            self.assertEqual(
                diagnostics.metadata["diagnostics"]["debug_snapshot"]["structured_request"]["filters"]["content_contains"]["length"],
                13,
            )
            self.assertEqual(
                diagnostics.metadata["diagnostics"]["debug_snapshot"]["plan"]["preview_targets"]["count"],
                1,
            )
            self.assertIn(
                "redacted_summary",
                diagnostics.metadata["diagnostics"]["plan_summary"]["summary"],
            )

    def test_understanding_model_error_observability_redacts_upstream_error_text(self) -> None:
        understanding_config = ModelProviderConfig(
            name="understanding",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        runner = FolderAgentRunner(
            understanding_service=UnderstandingService(
                model_adapter=mock.Mock(
                    config=understanding_config,
                    understand=mock.Mock(
                        side_effect=ModelAdapterError(
                            "secret content echoed by upstream provider",
                            code="network_error",
                            stage="understanding",
                            provider=understanding_config.provider,
                            model=understanding_config.model,
                            retryable=True,
                        )
                    ),
                ),
                model_config=understanding_config,
            )
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
                debug_understanding=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            result_json = json.dumps(result["understanding"], ensure_ascii=False)
            self.assertNotIn("secret content", result_json)
            self.assertIn("redacted_message", result_json)

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            record_json = json.dumps(records[0]["understanding"], ensure_ascii=False)
            self.assertNotIn("secret content", record_json)
            self.assertIn("redacted_message", record_json)

            metrics = build_metrics_report(Path(tmpdir))
            metrics_json = json.dumps(metrics.metadata["metrics"], ensure_ascii=False)
            self.assertNotIn("secret content", metrics_json)
            self.assertIn("redacted_message", metrics_json)

            task_id = result["execution"]["result"]["task_id"]
            diagnostics = runner.run(
                raw_text=f"Show diagnostics for task {task_id}",
                cwd=tmpdir,
                execute=True,
            )
            diagnostics_json = json.dumps(
                diagnostics["execution"]["result"]["metadata"]["diagnostics"],
                ensure_ascii=False,
            )
            self.assertNotIn("secret content", diagnostics_json)
            self.assertIn("redacted_message", diagnostics_json)

    def test_runner_final_payload_redacts_raw_text_and_content_fields(self) -> None:
        runner = FolderAgentRunner()

        raw_text = 'Write "secret content" to file notes.txt'
        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text=raw_text,
                cwd=tmpdir,
                execute=False,
            )

            payload_json = json.dumps(result, ensure_ascii=False)
            self.assertNotIn("secret content", payload_json)
            self.assertNotIn(raw_text, payload_json)

            self.assertEqual(result["input"]["raw_text"]["length"], len(raw_text))
            self.assertTrue(result["input"]["normalized_text"]["present"])
            self.assertEqual(result["structured_request"]["content"]["length"], len("secret content"))
            self.assertEqual(result["plan"]["steps"][0]["arguments"]["content"]["length"], len("secret content"))
            self.assertEqual(result["policy"]["normalized_step"]["content"]["length"], len("secret content"))

    def test_runner_lists_recent_undoable_tasks_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            result = runner.run(
                raw_text="List recent undoable tasks",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["intent"]["resource_type"], "task")
            self.assertEqual(result["policy"]["decision"], "allow")
            self.assertEqual(result["execution"]["status"], "executed")
            tasks = result["execution"]["result"]["metadata"]["tasks"]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["action"], "create")
            self.assertEqual(tasks[0]["resource_type"], "file")

    def test_runner_can_show_health_diagnostics_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Show health",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertIn("health", result["execution"]["result"]["metadata"])
            runtime_models = result["execution"]["result"]["metadata"]["health"]["checks"]["runtime_models"]
            self.assertIn("understanding", runtime_models)
            self.assertIn("planner", runtime_models)
            self.assertTrue(runtime_models["understanding"]["selection_deterministic"])
            self.assertEqual(runtime_models["understanding"]["degradation_target"], "rule")
            self.assertEqual(runtime_models["planner"]["degradation_target"], "none")

    def test_runner_can_show_metrics_diagnostics_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
            )

            result = runner.run(
                raw_text="Show metrics",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            metrics = result["execution"]["result"]["metadata"]["metrics"]
            self.assertEqual(metrics["request_count"], 2)
            self.assertEqual(metrics["policy_block_count"], 1)
            self.assertEqual(metrics["understanding_failure_policies"]["model_fallback_to_rule"], 2)
            self.assertEqual(metrics["planner_failure_policies"]["direct_fail"], 2)

    def test_runner_can_show_memory_operational_views_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )

            summary = runner.run(
                raw_text="Show memory summary",
                cwd=tmpdir,
                execute=True,
            )
            health = runner.run(
                raw_text="Show memory health",
                cwd=tmpdir,
                execute=True,
            )
            retention = runner.run(
                raw_text="Show memory retention",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(summary["execution"]["status"], "executed")
            self.assertGreaterEqual(summary["execution"]["result"]["metadata"]["memory"]["record_count"], 1)
            self.assertIn("growth", summary["execution"]["result"]["metadata"]["memory"])
            self.assertEqual(health["execution"]["status"], "executed")
            self.assertIn("malformed", health["execution"]["result"]["metadata"]["memory_health"])
            self.assertEqual(retention["execution"]["status"], "executed")
            self.assertIn("profiles", retention["execution"]["result"]["metadata"]["memory_retention"])

    def test_runner_memory_health_on_clean_workspace_excludes_current_inflight_records(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Show memory health",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            payload = result["execution"]["result"]["metadata"]["memory_health"]
            self.assertEqual(payload["status"], "ready")
            self.assertEqual(payload["orphaned_correlations"]["count"], 0)
            self.assertEqual(payload["malformed"]["all_index_count"], 0)

    def test_runner_system_dashboard_on_clean_workspace_excludes_current_inflight_memory_skew(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Show system dashboard",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            memory = result["execution"]["result"]["metadata"]["system"]["memory"]
            self.assertEqual(memory["health"]["status"], "ready")
            self.assertEqual(memory["health"]["orphaned_correlations"]["count"], 0)

    def test_runner_can_show_workbench_recovery_and_report_views_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            created_rule = save_rule(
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
            self.assertTrue(created_rule.success)
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            workbench = runner.run(
                raw_text="Show workbench",
                cwd=tmpdir,
                execute=True,
            )
            recovery = runner.run(
                raw_text="Show recovery center",
                cwd=tmpdir,
                execute=True,
            )
            inbox = runner.run(
                raw_text="Show inbox",
                cwd=tmpdir,
                execute=True,
            )
            report = runner.run(
                raw_text="Show report",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(workbench["execution"]["status"], "executed")
            self.assertIn("workbench", workbench["execution"]["result"]["metadata"])
            self.assertTrue(
                any(
                    item["entry_type"] == "rule_schedule"
                    for item in workbench["execution"]["result"]["metadata"]["workbench"]["inbox"]["items"]
                )
            )

            self.assertEqual(recovery["execution"]["status"], "executed")
            self.assertGreaterEqual(
                recovery["execution"]["result"]["metadata"]["recovery"]["recoverable_count"],
                1,
            )

            self.assertEqual(inbox["execution"]["status"], "executed")
            self.assertGreaterEqual(
                inbox["execution"]["result"]["metadata"]["inbox"]["count"],
                1,
            )

            self.assertEqual(report["execution"]["status"], "executed")
            self.assertEqual(
                report["execution"]["result"]["metadata"]["report"]["summary"]["due_rule_count"],
                1,
            )

    def test_runner_can_show_system_dashboard_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            created_rule = save_rule(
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
            self.assertTrue(created_rule.success)
            self.assertTrue(enable_rule(base, "copy_txt", schedule={"interval_minutes": 30}).success)
            self.assertTrue(run_rule(base, "copy_txt", dry_run=False).success)

            result = runner.run(
                raw_text="Show system dashboard",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertIn("system", result["execution"]["result"]["metadata"])
            system = result["execution"]["result"]["metadata"]["system"]
            self.assertIn("capacity", system)
            self.assertIn("assets", system)
            self.assertIn("distribution", system)
            self.assertGreaterEqual(system["summary"]["active_asset_count"], 1)
            self.assertGreaterEqual(system["summary"]["pending_delivery_count"], 1)

    def test_runner_executes_read_only_system_dashboard_without_execute_flag(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Show system dashboard",
                cwd=tmpdir,
                execute=False,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertIn("system", result["execution"]["result"]["metadata"])
            self.assertFalse(result["plan"]["dry_run"])

    def test_runner_exposes_context_layer_payload_and_logs_context_summary(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as extdir:
            base = Path(tmpdir)
            external_root = Path(extdir)
            self.assertTrue(
                register_external_connector(
                    base,
                    "partner_share",
                    kind="shared_directory",
                    target=str(external_root),
                    scope_paths=["deliveries"],
                    allow_export=False,
                    allow_receipt=False,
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
            result = runner.run(
                raw_text="Show system dashboard",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "callback_connector": "callback_sink",
                    "delivery_connector": "delivery_drop",
                    "bundle_name": "system-snapshot",
                    "max_retry_attempts": "5",
                    "token": "secret-token",
                },
                execute=False,
            )

            context = result["context"]
            self.assertEqual(context["workspace"]["source"], "external")
            self.assertEqual(context["request"]["action"], "show")
            self.assertEqual(context["request"]["effective_execute"], True)
            self.assertEqual(context["connectors"]["external_connector_name"], "partner_share")
            self.assertEqual(context["connectors"]["receipt_connector_name"], "callback_sink")
            self.assertEqual(context["connectors"]["delivery_connector_name"], "delivery_drop")
            self.assertEqual(context["connectors"]["bundle_name"], "system-snapshot")
            self.assertEqual(context["connectors"]["max_retry_attempts"], 5)
            self.assertIn("token", context["connectors"]["metadata_keys"])
            self.assertEqual(context["collaboration"]["workspace_scope"], "current_workspace")
            self.assertEqual(context["governance"]["decision"], "allow")

            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["context_summary"]["workspace"]["source"], "external")
            self.assertEqual(
                records[0]["context_summary"]["connectors"]["external_connector_name"],
                "partner_share",
            )
            self.assertIn("token", records[0]["context_summary"]["connectors"]["metadata_keys"])
            self.assertEqual(
                records[0]["context_summary"]["request"]["effective_execute"],
                context["request"]["effective_execute"],
            )

            interop = build_external_interop_report(base).metadata["interop"]
            self.assertEqual(interop["recent_triggers"][0]["context"]["workspace"]["request_id"], result["request_id"])
            self.assertEqual(
                interop["recent_triggers"][0]["context"]["connectors"]["delivery_connector_name"],
                context["connectors"]["delivery_connector_name"],
            )

    def test_runner_persists_context_layer_into_task_history_and_detail(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "callback_connector": "callback_sink",
                    "delivery_connector": "delivery_drop",
                    "bundle_name": "notes-bundle",
                },
                execute=True,
            )
            self.assertEqual(created["execution"]["status"], "executed")
            task_id = created["execution"]["result"]["task_id"]

            history = runner.run(
                raw_text="List recent tasks",
                cwd=tmpdir,
                execute=True,
            )
            detail = runner.run(
                raw_text=f"Show task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            task_summary = history["execution"]["result"]["metadata"]["tasks"][0]
            self.assertEqual(task_summary["context"]["workspace"]["source"], "external")
            self.assertEqual(
                task_summary["context"]["connectors"]["delivery_connector_name"],
                "delivery_drop",
            )

            task_detail = detail["execution"]["result"]["metadata"]["task"]
            self.assertEqual(task_detail["context"]["workspace"]["source"], "external")
            self.assertEqual(task_detail["context"]["request"]["action"], "create")
            self.assertEqual(task_detail["runtime"]["context"]["connectors"]["bundle_name"], "notes-bundle")

    def test_runner_exposes_memory_bootstrap_in_context_and_debug_views(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")

            first = runner.run(
                raw_text='Write "secret content" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(first["execution"]["status"], "executed")

            second = runner.run(
                raw_text='Write "updated content" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(second["execution"]["status"], "executed")
            bootstrap = second["context"]["memory"]
            planner_hints = second["context"]["planner_hints"]
            policy_signals = second["context"]["policy_signals"]
            pre_execution = second["context"]["pre_execution_context"]
            post_execution = second["execution"]["post_execution_memory_summary"]
            follow_up = second["execution"]["follow_up_references"]
            interaction_affordances = second["execution"]["interaction_affordances"]
            command_templates = second["execution"]["command_templates"]
            session_continuity = second["execution"]["session_continuity"]
            shell_handoff = second["shell_handoff_contract"]
            user_response = second["user_response_context"]
            self.assertEqual(bootstrap["status"], "ready")
            self.assertGreaterEqual(bootstrap["item_count"], 1)
            self.assertEqual(second["debug_snapshot"]["memory_bootstrap"]["item_count"], bootstrap["item_count"])
            self.assertEqual(second["debug_snapshot"]["planner_hints"]["status"], planner_hints["status"])
            self.assertEqual(second["debug_snapshot"]["policy_signals"]["status"], policy_signals["status"])
            self.assertEqual(second["debug_snapshot"]["pre_execution_context"]["status"], pre_execution["status"])
            self.assertEqual(second["debug_snapshot"]["post_execution_memory_summary"]["status"], post_execution["status"])
            self.assertEqual(second["debug_snapshot"]["follow_up_references"]["status"], follow_up["status"])
            self.assertEqual(second["debug_snapshot"]["interaction_affordances"]["status"], interaction_affordances["status"])
            self.assertEqual(second["debug_snapshot"]["command_templates"]["status"], command_templates["status"])
            self.assertEqual(second["debug_snapshot"]["session_continuity"]["status"], session_continuity["status"])
            self.assertEqual(second["debug_snapshot"]["shell_handoff_contract"]["status"], shell_handoff["status"])
            self.assertEqual(second["debug_snapshot"]["user_response_context"]["status"], user_response["status"])
            self.assertEqual(second["interaction_affordances"]["status"], interaction_affordances["status"])
            self.assertEqual(second["command_templates"]["status"], command_templates["status"])
            self.assertEqual(second["session_continuity"]["status"], session_continuity["status"])
            self.assertEqual(user_response["mode"], "concise")
            self.assertEqual(second["debug_snapshot"]["user_response_context"]["mode"], "diagnostics")
            self.assertIn("what_to_watch", user_response["rendering"]["collapsed_sections"])
            affordance_types = {item["affordance_type"] for item in interaction_affordances["items"]}
            self.assertIn("show_task_detail", affordance_types)
            self.assertIn("undo_candidate", affordance_types)
            command_template_types = {item["template_type"] for item in command_templates["items"]}
            self.assertIn("show_task_detail", command_template_types)
            self.assertIn("undo_task", command_template_types)
            self.assertEqual(session_continuity["carry_forward_command_templates"]["status"], command_templates["status"])
            self.assertEqual(shell_handoff["mode"], "handoff")
            self.assertIn("primary_result", shell_handoff["required_fields"])
            self.assertEqual(shell_handoff["primary_result"]["status"], second["execution"]["status"])
            self.assertEqual(
                second["debug_snapshot"]["shell_handoff_contract"]["primary_result"]["status"],
                second["execution"]["status"],
            )
            self.assertIn("session_continuity", shell_handoff["required_fields"])
            self.assertEqual(
                shell_handoff["session_continuity"]["status"],
                session_continuity["status"],
            )
            self.assertEqual(second["planning"]["planner_hints"]["status"], "ready")
            self.assertEqual(second["planning"]["hint_usage"]["consumed"], True)
            self.assertGreaterEqual(second["planning"]["planner_hints"]["recent_similar_request_count"], 1)
            planner_event = next(event for event in second["trace"]["events"] if event["stage"] == "planner")
            self.assertEqual(planner_event["data"]["planner_hint_status"], "ready")
            self.assertTrue(planner_event["data"]["planner_hint_consumed"])
            self.assertEqual(second["policy"]["policy_signals"]["status"], "ready")
            self.assertTrue(second["policy"]["signal_usage"]["consumed"])
            self.assertIn("policy_signal_background", second["policy"]["confirmation"])
            self.assertEqual(second["policy"]["confirmation"]["pre_execution_context"]["status"], "ready")
            self.assertGreaterEqual(
                second["policy"]["confirmation"]["pre_execution_context"]["recent_similar_requests"]["count"],
                1,
            )
            policy_event = next(event for event in second["trace"]["events"] if event["stage"] == "policy")
            self.assertEqual(policy_event["data"]["policy_signal_status"], "ready")
            post_execution_event = next(event for event in second["trace"]["events"] if event["stage"] == "post_execution")
            self.assertEqual(post_execution_event["data"]["user_response_mode"], "concise")
            self.assertGreaterEqual(post_execution_event["data"]["interaction_affordance_count"], 1)
            self.assertGreaterEqual(post_execution_event["data"]["command_template_count"], 1)
            self.assertEqual(post_execution_event["data"]["session_continuity_status"], session_continuity["status"])
            self.assertEqual(post_execution_event["data"]["shell_handoff_status"], shell_handoff["status"])
            self.assertGreaterEqual(policy_event["data"]["policy_signal_reference_count"], 1)
            self.assertEqual(policy_event["data"]["pre_execution_context_status"], "ready")
            self.assertGreaterEqual(policy_event["data"]["pre_execution_similar_request_count"], 1)
            self.assertEqual(post_execution["status"], "ready")
            self.assertGreaterEqual(post_execution["recent_similar_completed_actions"]["count"], 1)
            self.assertEqual(follow_up["status"], "ready")
            self.assertTrue(
                follow_up["undo_candidate_task_id"]
                or follow_up["recent_similar_request_ref"]["memory_id"]
            )
            self.assertEqual(user_response["status"], "ready")
            self.assertGreaterEqual(user_response["why_this_request_matters"]["similar_request_count"], 1)
            self.assertEqual(
                user_response["what_you_can_check_next"]["follow_up_references"]["status"],
                follow_up["status"],
            )
            self.assertEqual(
                second["execution"]["result"]["post_execution_memory_summary"]["status"],
                post_execution["status"],
            )
            self.assertEqual(
                second["execution"]["result"]["follow_up_references"]["status"],
                follow_up["status"],
            )
            self.assertEqual(
                second["execution"]["result"]["command_templates"]["status"],
                command_templates["status"],
            )
            self.assertEqual(
                second["execution"]["result"]["session_continuity"]["status"],
                session_continuity["status"],
            )
            self.assertEqual(
                second["execution"]["result"]["shell_handoff_contract"]["status"],
                shell_handoff["status"],
            )
            post_event = next(event for event in second["trace"]["events"] if event["stage"] == "post_execution")
            self.assertEqual(post_event["data"]["similar_completed_count"], post_execution["recent_similar_completed_actions"]["count"])
            self.assertGreaterEqual(post_event["data"]["follow_up_reference_count"], 0)

            bootstrap_json = json.dumps(bootstrap, ensure_ascii=False)
            planner_hints_json = json.dumps(planner_hints, ensure_ascii=False)
            policy_signals_json = json.dumps(policy_signals, ensure_ascii=False)
            pre_execution_json = json.dumps(pre_execution, ensure_ascii=False)
            post_execution_json = json.dumps(post_execution, ensure_ascii=False)
            follow_up_json = json.dumps(follow_up, ensure_ascii=False)
            user_response_json = json.dumps(user_response, ensure_ascii=False)
            self.assertNotIn("secret content", bootstrap_json)
            self.assertNotIn("secret content", planner_hints_json)
            self.assertNotIn("secret content", policy_signals_json)
            self.assertNotIn("secret content", pre_execution_json)
            self.assertNotIn("secret content", post_execution_json)
            self.assertNotIn("secret content", follow_up_json)
            self.assertNotIn("secret content", user_response_json)

            records = read_request_log(Path(tmpdir))
            self.assertEqual(records[-1]["context_summary"]["memory"]["item_count"], bootstrap["item_count"])
            self.assertEqual(records[-1]["context_summary"]["planner_hints"]["status"], planner_hints["status"])
            self.assertEqual(records[-1]["context_summary"]["policy_signals"]["status"], policy_signals["status"])
            self.assertEqual(records[-1]["context_summary"]["pre_execution_context"]["status"], pre_execution["status"])
            debug_json = json.dumps(records[-1]["debug_snapshot"]["memory_bootstrap"], ensure_ascii=False)
            planning_json = json.dumps(records[-1]["planning"]["planner_hints"], ensure_ascii=False)
            policy_json = json.dumps(records[-1]["policy_summary"]["policy_signals"], ensure_ascii=False)
            pre_execution_record_json = json.dumps(records[-1]["debug_snapshot"]["pre_execution_context"], ensure_ascii=False)
            self.assertNotIn("secret content", debug_json)
            self.assertNotIn("secret content", planning_json)
            self.assertNotIn("secret content", policy_json)
            self.assertNotIn("secret content", pre_execution_record_json)

    def test_runner_exposes_post_execution_memory_summary_for_blocked_request(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            first = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(first["execution"]["status"], "blocked")

            second = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(second["execution"]["status"], "blocked")
            post_execution = second["execution"]["post_execution_memory_summary"]
            follow_up = second["execution"]["follow_up_references"]
            self.assertEqual(post_execution["status"], "ready")
            self.assertGreaterEqual(post_execution["recent_target_failures"]["count"], 1)
            self.assertIn("recent_target_failure_history", post_execution["warnings"])
            self.assertEqual(follow_up["status"], "ready")
            self.assertEqual(follow_up["recent_similar_request_ref"]["memory_id"], "")

    def test_runner_registers_orchestration_report_with_context_summary(self) -> None:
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

            orchestration = build_orchestration_report(Path(tmpdir))
            self.assertTrue(orchestration.success)
            run = orchestration.metadata["orchestration"]["runs"][0]
            self.assertEqual(run["context"]["workspace"]["source"], "external")
            self.assertEqual(run["context"]["workspace"]["request_id"], run["origin"]["request_id"])
            self.assertEqual(run["context"]["request"]["action"], "create")
            self.assertEqual(run["context"]["connectors"]["delivery_connector_name"], "delivery_drop")
            self.assertEqual(
                run["governance"]["collaboration"]["handoff"]["primary_channel"],
                run["governance"]["collaboration"]["delivery"]["primary_channel"],
            )

    def test_runner_exposes_precise_policy_signal_history_for_blocked_requests(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")

            first = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=False,
            )
            self.assertEqual(first["policy"]["decision"], "block")

            second = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=False,
            )

            policy_signals = second["policy"]["policy_signals"]
            self.assertEqual(policy_signals["status"], "ready")
            self.assertGreaterEqual(policy_signals["recent_blocked_count"], 1)
            self.assertGreaterEqual(policy_signals["recent_confirmation_required_count"], 1)
            self.assertIn("recent_blocked_history_detected", policy_signals["warnings"])
            self.assertIn("recent_confirmation_history_detected", policy_signals["warnings"])
            self.assertIn(
                "Recent related operations were policy-blocked.",
                second["policy"]["confirmation"]["review_notes"],
            )
            self.assertIn(
                "Recent similar work required confirmation before execution.",
                second["policy"]["confirmation"]["review_notes"],
            )
            policy_event = next(event for event in second["trace"]["events"] if event["stage"] == "policy")
            self.assertGreaterEqual(policy_event["data"]["policy_signal_blocked_count"], 1)
            self.assertGreaterEqual(
                policy_event["data"]["policy_signal_confirmation_history_count"],
                1,
            )

    def test_runner_system_dashboard_tolerates_legacy_request_log_without_policy_summary(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            append_request_log(
                Path(tmpdir),
                {
                    "request_id": "legacy-no-policy",
                    "created_at": "2026-01-01T00:00:00+00:00",
                    "action": "show",
                    "resource_type": "diagnostic",
                    "understanding": {"source": "rule"},
                    "planning": {"source": "deterministic"},
                    "plan_summary": None,
                    "policy_summary": None,
                    "execution_summary": {"status": "executed", "outcome": "success"},
                    "trace": {"request_id": "legacy-no-policy", "events": []},
                    "debug_snapshot": {},
                    "error": None,
                },
            )

            result = runner.run(
                raw_text="Show system dashboard",
                cwd=tmpdir,
                execute=False,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertIn("system", result["execution"]["result"]["metadata"])
            records = read_request_log(Path(tmpdir))
            self.assertEqual(records[0]["context_summary"]["workspace"]["request_id"], "legacy-no-policy")
            self.assertEqual(records[0]["context_summary"]["request"]["action"], "show")

    def test_runner_can_create_and_apply_rule_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            created_rule = runner.run(
                raw_text="Create rule archive_txt as search files with suffix txt then move them to archive",
                cwd=tmpdir,
                execute=True,
            )
            applied_rule = runner.run(
                raw_text="Apply rule archive_txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            listed_rules = runner.run(
                raw_text="List rules",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(created_rule["execution"]["status"], "executed")
            self.assertEqual(applied_rule["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())
            self.assertEqual(listed_rules["execution"]["status"], "executed")
            self.assertEqual(listed_rules["execution"]["result"]["metadata"]["rule_count"], 1)

    def test_runner_can_list_show_and_apply_templates(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            listed = runner.run(
                raw_text="List templates",
                cwd=tmpdir,
                execute=True,
            )
            shown = runner.run(
                raw_text="Show template archive_files_by_suffix",
                cwd=tmpdir,
                execute=True,
            )
            applied = runner.run(
                raw_text="Apply template archive_files_by_suffix for files with suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(listed["execution"]["status"], "executed")
            self.assertEqual(shown["execution"]["status"], "executed")
            self.assertEqual(applied["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "notes.txt").exists())
            self.assertGreaterEqual(listed["execution"]["result"]["metadata"]["template_count"], 1)
            template_memory = list_memory_records_by_type(base, "template_run", limit=5)
            self.assertEqual(len(template_memory), 1)
            self.assertEqual(template_memory[0]["payload"]["template_name"], "archive_files_by_suffix")
            self.assertEqual(template_memory[0]["payload"]["request_id"], applied["request_id"])
            self.assertEqual(template_memory[0]["payload"]["status"], "completed")
            self.assertEqual(template_memory[0]["lineage"]["parent_memory_id"], f"request-{applied['request_id']}")
            self.assertIn(
                f"task-{applied['execution']['result']['task_id']}",
                template_memory[0]["lineage"]["related_memory_ids"],
            )

    def test_runner_template_memory_write_failure_does_not_break_execution(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            with mock.patch("folder_agent.runner.safe_record_template_run_memory", return_value=None):
                applied = runner.run(
                    raw_text="Apply template archive_files_by_suffix for files with suffix txt to archive",
                    cwd=tmpdir,
                    execute=True,
                    approve_risky=True,
                )

            self.assertEqual(applied["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "notes.txt").exists())
            self.assertEqual(list_memory_records_by_type(base, "template_run", limit=5), [])

    def test_runner_metrics_include_rule_and_template_counts(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            runner.run(
                raw_text="Create rule archive_txt as search files with suffix txt then move them to archive",
                cwd=tmpdir,
                execute=True,
            )
            runner.run(
                raw_text="Apply rule archive_txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            runner.run(
                raw_text="Apply template archive_files_by_suffix for files with suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            metrics = runner.run(
                raw_text="Show metrics",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(metrics["execution"]["status"], "executed")
            payload = metrics["execution"]["result"]["metadata"]["metrics"]
            self.assertEqual(payload["rule_create_count"], 1)
            self.assertEqual(payload["rule_apply_count"], 1)
            self.assertEqual(payload["template_apply_count"], 1)

    def test_runner_can_show_task_diagnostics_by_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]

            result = runner.run(
                raw_text=f"Show diagnostics for task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            diagnostics = result["execution"]["result"]["metadata"]["diagnostics"]
            self.assertEqual(diagnostics["task_id"], task_id)
            self.assertEqual(diagnostics["request_id"], created["request_id"])
            self.assertTrue(diagnostics["timeline"])
            self.assertIn("planning", diagnostics)
            self.assertIn("runtime_explanation", diagnostics)
            self.assertIn("task_runtime", diagnostics)
            self.assertIn("memory", diagnostics)
            self.assertIsNotNone(diagnostics["task_runtime"])
            self.assertEqual(diagnostics["runtime_explanation"]["understanding_fallback_used"], False)
            self.assertEqual(diagnostics["memory"]["anchor"]["request_id"], created["request_id"])
            self.assertEqual(diagnostics["memory"]["anchor"]["task_id"], task_id)
            self.assertGreaterEqual(diagnostics["memory"]["counts"]["by_type"]["request"], 1)
            self.assertGreaterEqual(diagnostics["memory"]["counts"]["by_type"]["task"], 1)
            self.assertEqual(diagnostics["memory"]["seed_memory_id"], f"task-{task_id}")
            self.assertGreaterEqual(diagnostics["memory"]["related_counts"]["by_type"]["request"], 1)
            related_ids = {record["memory_id"] for record in diagnostics["memory"]["related_records"]}
            self.assertIn(f"request-{created['request_id']}", related_ids)
            self.assertIn("related_memory", diagnostics)
            self.assertEqual(diagnostics["related_memory"]["seed_memory_id"], f"task-{task_id}")
            self.assertEqual(diagnostics["related_memory"]["status"], "ready")
            self.assertGreaterEqual(len(diagnostics["related_memory"]["items"]), 1)
            compact_item = diagnostics["related_memory"]["items"][0]
            self.assertIn("memory_id", compact_item)
            self.assertIn("relation", compact_item)
            self.assertNotIn("payload", compact_item)
            self.assertIn("post_execution_memory_summary", diagnostics)
            self.assertIn("follow_up_references", diagnostics)
            self.assertIn("interaction_affordances", diagnostics)
            self.assertIn("command_templates", diagnostics)
            self.assertIn("session_continuity", diagnostics)
            self.assertIn("shell_handoff_contract", diagnostics)
            self.assertIn("user_response_context", diagnostics)
            self.assertIn("primary_result", diagnostics["shell_handoff_contract"])
            self.assertIn(
                diagnostics["post_execution_memory_summary"]["status"],
                {"empty", "ready"},
            )
            self.assertIn(diagnostics["follow_up_references"]["status"], {"empty", "ready"})
            self.assertIn(diagnostics["interaction_affordances"]["status"], {"empty", "ready"})
            self.assertIn(diagnostics["command_templates"]["status"], {"empty", "ready"})
            self.assertIn(diagnostics["session_continuity"]["status"], {"empty", "ready"})
            self.assertIn(diagnostics["shell_handoff_contract"]["status"], {"empty", "ready"})
            self.assertIn(diagnostics["user_response_context"]["status"], {"empty", "ready"})
            self.assertEqual(diagnostics["user_response_context"]["mode"], "diagnostics")

    def test_runner_wraps_executor_internal_exception_into_structured_error(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch("folder_agent.runner.execute_task", side_effect=RuntimeError("boom")):
                result = runner.run(
                    raw_text="Create file notes.txt",
                    cwd=tmpdir,
                    execute=True,
                )

            self.assertEqual(result["execution"]["status"], "error")
            self.assertEqual(result["error"]["stage"], "executor")
            self.assertEqual(result["error"]["code"], "unexpected_runtime_error")
            self.assertEqual(result["error"]["category"], "runtime_failure")
            self.assertEqual(result["trace"]["events"][-1]["stage"], "result")
            records = read_request_log(Path(tmpdir))
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["error"]["code"], "unexpected_runtime_error")

    def test_runner_lists_recent_tasks_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]
            runner.run(
                raw_text=f"Undo task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            result = runner.run(
                raw_text="List recent tasks",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            tasks = result["execution"]["result"]["metadata"]["tasks"]
            self.assertEqual(tasks[0]["task_id"], task_id)
            self.assertEqual(tasks[0]["status"], "undone")
            self.assertFalse(tasks[0]["undoable"])

    def test_runner_lists_grouped_flow_task_in_recent_undoable_tasks(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            flow_result = runner.run(
                raw_text="Search files with .txt then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            history_result = runner.run(
                raw_text="List recent undoable tasks",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(flow_result["execution"]["status"], "completed")
            tasks = history_result["execution"]["result"]["metadata"]["tasks"]
            self.assertEqual(tasks[0]["action"], "copy")
            self.assertEqual(tasks[0]["task_kind"], "grouped")
            self.assertEqual(tasks[0]["item_count"], 2)

    def test_runner_can_undo_by_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]

            result = runner.run(
                raw_text=f"Undo task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            self.assertEqual(result["execution"]["result"]["task_id"], task_id)
            self.assertFalse((Path(tmpdir) / "notes.txt").exists())

    def test_runner_rejects_nonexistent_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Undo task missing-task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertIn("No undoable task found for task_id missing-task", result["execution"]["message"])

    def test_runner_can_undo_grouped_flow_task_by_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            flow_result = runner.run(
                raw_text="Search files with .txt then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            task_id = flow_result["execution"]["result"]["task_id"]

            undo_result = runner.run(
                raw_text=f"Undo task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(undo_result["execution"]["status"], "executed")
            self.assertEqual(undo_result["execution"]["result"]["task_id"], task_id)
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertFalse((base / "archive" / "b.txt").exists())

    def test_runner_can_show_task_detail_by_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]

            result = runner.run(
                raw_text=f"Show task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "executed")
            task = result["execution"]["result"]["metadata"]["task"]
            self.assertEqual(task["task_id"], task_id)
            self.assertEqual(task["action"], "create")
            self.assertTrue(task["undoable"])
            self.assertEqual(task["items"][0]["created"], "notes.txt")

    def test_runner_rejects_nonexistent_task_detail_lookup(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Show task missing-task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertIn("No task found for task_id missing-task", result["execution"]["message"])

    def test_runner_can_preview_and_execute_redo_last_undone_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]
            runner.run(
                raw_text=f"Undo task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            preview = runner.run(
                raw_text="Redo last undone task",
                cwd=tmpdir,
                execute=False,
            )
            self.assertEqual(preview["execution"]["status"], "dry-run")
            self.assertEqual(preview["execution"]["result"]["preview"]["status"], "ready")
            self.assertIn(
                preview["execution"]["result"]["preview"]["pre_execution_context"]["status"],
                {"empty", "ready"},
            )
            self.assertFalse((Path(tmpdir) / "notes.txt").exists())

            executed = runner.run(
                raw_text="Redo last undone task",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(executed["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "notes.txt").exists())
            self.assertNotEqual(executed["execution"]["result"]["task_id"], task_id)

    def test_runner_can_replay_task_by_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            task_id = created["execution"]["result"]["task_id"]
            (Path(tmpdir) / "notes.txt").unlink()

            preview = runner.run(
                raw_text=f"Replay task {task_id}",
                cwd=tmpdir,
                execute=False,
            )
            self.assertEqual(preview["execution"]["status"], "dry-run")
            self.assertEqual(preview["execution"]["result"]["preview"]["status"], "ready")

            replayed = runner.run(
                raw_text=f"Replay task {task_id}",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(replayed["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "notes.txt").exists())
            self.assertNotEqual(replayed["execution"]["result"]["task_id"], task_id)

    def test_runner_recent_tasks_and_detail_include_task_linkage(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            created = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                source="external",
                metadata={
                    "connector_name": "partner_share",
                    "delivery_connector": "delivery_drop",
                    "bundle_name": "notes-sync",
                },
                execute=True,
            )
            source_task_id = created["execution"]["result"]["task_id"]
            runner.run(
                raw_text=f"Undo task {source_task_id}",
                cwd=tmpdir,
                execute=True,
            )
            redone = runner.run(
                raw_text=f"Redo task {source_task_id}",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            new_task_id = redone["execution"]["result"]["task_id"]

            history = runner.run(
                raw_text="List recent tasks",
                cwd=tmpdir,
                execute=True,
            )
            tasks = history["execution"]["result"]["metadata"]["tasks"]
            latest = next(task for task in tasks if task["task_id"] == new_task_id)
            original = next(task for task in tasks if task["task_id"] == source_task_id)
            self.assertEqual(latest["redone_from_task_id"], source_task_id)
            self.assertIn(new_task_id, original["redo_task_ids"])
            self.assertEqual(latest["context"]["workspace"]["source"], "terminal")
            self.assertEqual(latest["context"]["request"]["action"], "create")
            self.assertEqual(latest["context"]["connectors"]["delivery_connector_name"], "delivery_drop")
            self.assertEqual(latest["context"]["lineage"]["relation_type"], "redo")
            self.assertEqual(latest["context"]["lineage"]["source_task_id"], source_task_id)
            self.assertEqual(
                latest["context"]["lineage"]["source_request_id"],
                original["context"]["workspace"]["request_id"],
            )
            self.assertEqual(latest["context"]["lineage"]["source_workspace_source"], "external")

            detail = runner.run(
                raw_text=f"Show task {new_task_id}",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(detail["execution"]["status"], "executed")
            self.assertEqual(detail["execution"]["result"]["metadata"]["task"]["redone_from_task_id"], source_task_id)
            self.assertEqual(
                detail["execution"]["result"]["metadata"]["task"]["context"]["lineage"]["source_task_id"],
                source_task_id,
            )

    def test_runner_can_show_grouped_flow_task_detail_by_explicit_task_id(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            flow_result = runner.run(
                raw_text="Search files with .txt then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            task_id = flow_result["execution"]["result"]["task_id"]

            detail_result = runner.run(
                raw_text=f"Show task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(detail_result["execution"]["status"], "executed")
            task = detail_result["execution"]["result"]["metadata"]["task"]
            self.assertEqual(task["task_kind"], "grouped")
            self.assertEqual(task["item_count"], 2)
            self.assertEqual(task["items"][0]["action"], "copy")
            self.assertEqual(task["items"][0]["copied_target"], "archive/a.txt")

    def test_runner_can_include_understanding_diagnostics(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(
            raw_text="Create folder demo",
            cwd=".",
            debug_understanding=True,
        )

        self.assertIn("understanding", result)
        self.assertIn(result["understanding"]["source"], {"rule", "rule_fallback", "model", "model_fallback"})

    def test_unknown_request_returns_structured_error(self) -> None:
        runner = FolderAgentRunner()

        result = runner.run(raw_text="Compress all folders", cwd=".")

        self.assertEqual(result["execution"]["status"], "error")
        self.assertIsNone(result["plan"])

    def test_file_intent_is_executed_by_runtime(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["intent"]["resource_type"], "file")
            self.assertEqual(result["policy"]["decision"], "allow")
            self.assertEqual(result["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "notes.txt").exists())

    def test_runner_can_show_delete_and_rename_file(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_result = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            show_result = runner.run(
                raw_text="Show file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            rename_blocked = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
            )
            rename_allowed = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            delete_allowed = runner.run(
                raw_text="Delete file archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(create_result["execution"]["status"], "executed")
            self.assertEqual(show_result["execution"]["status"], "executed")
            self.assertEqual(rename_blocked["execution"]["status"], "blocked")
            self.assertEqual(rename_allowed["execution"]["status"], "executed")
            self.assertEqual(delete_allowed["execution"]["status"], "executed")
            self.assertFalse((Path(tmpdir) / "archive.txt").exists())

    def test_runner_rejects_path_like_file_name(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            escaped_name = f"{Path(tmpdir).name}-escape.txt"
            result = runner.run(
                raw_text=f"Create file ../{escaped_name}",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("single entry name", result["execution"]["message"])
            self.assertFalse((Path(tmpdir).parent / escaped_name).exists())

    def test_runner_copy_and_move_requests_succeed(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            create_folder(Path(tmpdir), "src")

            copied_file = runner.run(
                raw_text="Copy file notes.txt to notes-copy.txt",
                cwd=tmpdir,
                execute=True,
            )
            moved_file_blocked = runner.run(
                raw_text="Move file notes-copy.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
            )
            moved_file_allowed = runner.run(
                raw_text="Move file notes-copy.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            copied_folder = runner.run(
                raw_text="Copy folder src to src-copy",
                cwd=tmpdir,
                execute=True,
            )
            moved_folder_allowed = runner.run(
                raw_text="Move folder src-copy to src-archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied_file["execution"]["status"], "executed")
            self.assertEqual(moved_file_blocked["execution"]["status"], "blocked")
            self.assertEqual(moved_file_allowed["execution"]["status"], "executed")
            self.assertEqual(copied_folder["execution"]["status"], "executed")
            self.assertEqual(moved_folder_allowed["execution"]["status"], "executed")
            self.assertTrue((Path(tmpdir) / "archive.txt").exists())
            self.assertTrue((Path(tmpdir) / "src-archive").exists())

    def test_runner_allows_dry_run_preview_for_high_risk_move(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")

            result = runner.run(
                raw_text="Move notes.txt to archive.txt",
                cwd=tmpdir,
                execute=False,
            )

            self.assertEqual(result["policy"]["decision"], "allow")
            self.assertTrue(result["policy"]["requires_confirmation"])
            self.assertEqual(result["execution"]["status"], "dry-run")

    def test_runner_reports_failed_when_target_exists(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            create_file(Path(tmpdir), "notes-copy.txt")

            result = runner.run(
                raw_text="Copy file notes.txt to notes-copy.txt",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertFalse(result["execution"]["result"]["success"])
            self.assertIn("already exists", result["execution"]["message"])

    def test_runner_search_requests_execute_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "demo-archive")

            files_by_name = runner.run(
                raw_text="Search files named report",
                cwd=tmpdir,
                execute=True,
            )
            files_by_suffix = runner.run(
                raw_text="Filter files by suffix txt",
                cwd=tmpdir,
                execute=True,
            )
            folders_by_name = runner.run(
                raw_text="Find folders with demo in the name",
                cwd=tmpdir,
                execute=True,
            )
            empty_result = runner.run(
                raw_text="Find files with .csv",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(files_by_name["intent"]["action"], "search")
            self.assertEqual(files_by_name["execution"]["status"], "executed")
            self.assertEqual(files_by_name["execution"]["result"]["files"], ["report.txt"])
            self.assertEqual(files_by_suffix["execution"]["result"]["files"], ["report.txt"])
            self.assertEqual(folders_by_name["execution"]["result"]["folders"], ["demo-archive"])
            self.assertEqual(empty_result["execution"]["status"], "executed")
            self.assertEqual(empty_result["execution"]["result"]["files"], [])

    def test_runner_content_editing_end_to_end(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_blocked = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
            )
            write_allowed = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            append_allowed = runner.run(
                raw_text='Append " world" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            appended_content = (base / "notes.txt").read_text(encoding="utf-8")
            replace_allowed = runner.run(
                raw_text='Update file notes.txt with "done"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            create_folder(base, "docs")
            edit_directory = runner.run(
                raw_text='Write "hello" to file docs',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            path_escape = runner.run(
                raw_text='Write "hello" to file ../escape.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(write_blocked["execution"]["status"], "blocked")
            self.assertEqual(write_allowed["execution"]["status"], "executed")
            self.assertEqual(append_allowed["execution"]["status"], "executed")
            self.assertEqual(appended_content, "hello world")
            self.assertEqual(replace_allowed["execution"]["status"], "executed")
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "done")
            self.assertEqual(edit_directory["execution"]["status"], "failed")
            self.assertEqual(path_escape["execution"]["status"], "failed")

    def test_runner_edit_undo_for_write_append_and_replace(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            write_allowed = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(write_allowed["execution"]["status"], "executed")
            undo_write = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_write["execution"]["status"], "executed")
            self.assertFalse((base / "notes.txt").exists())

            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("hello", encoding="utf-8")
            append_allowed = runner.run(
                raw_text='Append " world" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(append_allowed["execution"]["status"], "executed")
            undo_append = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_append["execution"]["status"], "executed")
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

            replace_allowed = runner.run(
                raw_text='Update file notes.txt with "done"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(replace_allowed["execution"]["status"], "executed")
            undo_replace = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_replace["execution"]["status"], "executed")
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "hello")

    def test_runner_edit_undo_blocks_when_file_state_has_drifted(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            (base / "notes.txt").write_text("old", encoding="utf-8")

            replace_allowed = runner.run(
                raw_text='Update file notes.txt with "done"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(replace_allowed["execution"]["status"], "executed")
            (base / "notes.txt").write_text("tampered", encoding="utf-8")

            undo_replace = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(undo_replace["execution"]["status"], "failed")
            self.assertIn("no longer matches", undo_replace["execution"]["message"])
            self.assertEqual((base / "notes.txt").read_text(encoding="utf-8"), "tampered")

    def test_runner_edit_undo_blocks_when_journal_metadata_type_is_invalid(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_allowed = runner.run(
                raw_text='Write "hello" to file notes.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(write_allowed["execution"]["status"], "executed")

            journal_path = base / ".folder_agent_runtime" / "journal.json"
            journal_entries = json.loads(journal_path.read_text(encoding="utf-8"))
            journal_entries[-1]["file_existed_before"] = "false"
            journal_path.write_text(json.dumps(journal_entries, indent=2), encoding="utf-8")

            undo_write = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(undo_write["execution"]["status"], "failed")
            self.assertIn("invalid file_existed_before metadata", undo_write["execution"]["message"])
            self.assertTrue((base / "notes.txt").exists())

    def test_runner_delete_to_trash_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "demo")
            create_file(base / "demo", "nested.txt")

            deleted_file = runner.run(
                raw_text="Delete file notes.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted_file["execution"]["status"], "executed")
            self.assertFalse((base / "notes.txt").exists())

            undo_file = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_file["execution"]["status"], "executed")
            self.assertTrue((base / "notes.txt").exists())

            deleted_folder = runner.run(
                raw_text="Delete folder demo",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(deleted_folder["execution"]["status"], "executed")
            self.assertFalse((base / "demo").exists())

            undo_folder = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(undo_folder["execution"]["status"], "executed")
            self.assertTrue((base / "demo" / "nested.txt").exists())

    def test_runner_undo_fails_without_prior_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(result["execution"]["status"], "failed")
            self.assertIn("No undoable task", result["execution"]["message"])

    def test_runner_single_create_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created_file = runner.run(
                raw_text="Create file notes.txt",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(created_file["execution"]["status"], "executed")
            self.assertTrue((base / "notes.txt").exists())

            restored_file = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_file["execution"]["status"], "executed")
            self.assertFalse((base / "notes.txt").exists())

            created_folder = runner.run(
                raw_text="Create folder demo",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(created_folder["execution"]["status"], "executed")
            self.assertTrue((base / "demo").exists())

            restored_folder = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_folder["execution"]["status"], "executed")
            self.assertFalse((base / "demo").exists())

    def test_runner_batch_create_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)

            created_files = runner.run(
                raw_text="Batch create files a.txt, b.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(created_files["execution"]["status"], "completed")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

            restored_files = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored_files["execution"]["status"], "executed")
            self.assertFalse((base / "a.txt").exists())
            self.assertFalse((base / "b.txt").exists())

            created_folders = runner.run(
                raw_text="Batch create folders demo-a, demo-b",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(created_folders["execution"]["status"], "completed")
            self.assertTrue((base / "demo-a").exists())
            self.assertTrue((base / "demo-b").exists())

            restored_folders = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored_folders["execution"]["status"], "executed")
            self.assertFalse((base / "demo-a").exists())
            self.assertFalse((base / "demo-b").exists())

    def test_runner_batch_delete_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")

            deleted = runner.run(
                raw_text="Batch delete files a.txt, b.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted["execution"]["status"], "completed")
            self.assertEqual(len(deleted["execution"]["item_results"]), 2)
            self.assertFalse((base / "a.txt").exists())
            self.assertFalse((base / "b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

    def test_runner_single_rename_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "demo")

            renamed_file = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(renamed_file["execution"]["status"], "executed")
            self.assertTrue((base / "archive.txt").exists())

            restored_file = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_file["execution"]["status"], "executed")
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / "archive.txt").exists())

            renamed_folder = runner.run(
                raw_text="Rename folder demo to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(renamed_folder["execution"]["status"], "executed")
            self.assertTrue((base / "archive").exists())

            restored_folder = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_folder["execution"]["status"], "executed")
            self.assertTrue((base / "demo").exists())
            self.assertFalse((base / "archive").exists())

    def test_runner_batch_rename_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")

            renamed = runner.run(
                raw_text="Batch rename files a.txt, b.txt with template doc-{n}.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(renamed["execution"]["status"], "completed")
            self.assertTrue((base / "doc-1.txt").exists())
            self.assertTrue((base / "doc-2.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "doc-1.txt").exists())
            self.assertFalse((base / "doc-2.txt").exists())

    def test_runner_batch_append_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            appended = runner.run(
                raw_text='Batch append "!" to files a.txt, b.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(appended["execution"]["status"], "completed")
            self.assertEqual(len(appended["execution"]["item_results"]), 2)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A!")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B!")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_batch_write_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")

            written = runner.run(
                raw_text='Batch write "hello" to files a.txt, b.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(written["execution"]["status"], "completed")
            self.assertEqual(len(written["execution"]["item_results"]), 2)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "hello")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "b.txt").exists())

    def test_runner_batch_replace_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            replaced = runner.run(
                raw_text='Batch replace files a.txt, b.txt with "hello"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(replaced["execution"]["status"], "completed")
            self.assertEqual(len(replaced["execution"]["item_results"]), 2)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "hello")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_batch_append_dry_run_does_not_mutate_filesystem(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            result = runner.run(
                raw_text='Batch append "!" to files a.txt, b.txt',
                cwd=tmpdir,
            )

            self.assertEqual(result["execution"]["status"], "dry-run")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_batch_append_preflight_failure_preserves_all_files(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")

            result = runner.run(
                raw_text='Batch append "!" to files a.txt, missing.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "missing.txt").exists())

    def test_runner_batch_replace_dry_run_does_not_mutate_filesystem(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")

            result = runner.run(
                raw_text='Batch replace files a.txt, b.txt with "hello"',
                cwd=tmpdir,
            )

            self.assertEqual(result["execution"]["status"], "dry-run")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_batch_replace_preflight_failure_preserves_all_files(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")

            result = runner.run(
                raw_text='Batch replace files a.txt, missing.txt with "hello"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "missing.txt").exists())

    def test_runner_batch_write_dry_run_does_not_mutate_filesystem(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")

            result = runner.run(
                raw_text='Batch write "hello" to files a.txt, b.txt',
                cwd=tmpdir,
            )

            self.assertEqual(result["execution"]["status"], "dry-run")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "b.txt").exists())

    def test_runner_batch_write_preflight_failure_preserves_all_files(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            create_folder(base, "blocked.txt")

            result = runner.run(
                raw_text='Batch write "hello" to files a.txt, blocked.txt',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertTrue((base / "blocked.txt").is_dir())

    def test_runner_batch_move_from_search_materialization(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "archive")

            moved = runner.run(
                raw_text="Batch move files by suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(moved["execution"]["status"], "completed")
            self.assertEqual(moved["plan"]["steps"][0]["arguments"]["target_list"], ["report.txt"])
            self.assertTrue((base / "archive" / "report.txt").exists())
            self.assertTrue((base / "notes.md").exists())

    def test_runner_single_move_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "src")
            create_file(base / "src", "nested.txt")

            moved_file = runner.run(
                raw_text="Move file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(moved_file["execution"]["status"], "executed")
            self.assertTrue((base / "archive.txt").exists())

            restored_file = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_file["execution"]["status"], "executed")
            self.assertTrue((base / "notes.txt").exists())
            self.assertFalse((base / "archive.txt").exists())

            moved_folder = runner.run(
                raw_text="Move folder src to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(moved_folder["execution"]["status"], "executed")
            self.assertTrue((base / "archive" / "nested.txt").exists())

            restored_folder = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )
            self.assertEqual(restored_folder["execution"]["status"], "executed")
            self.assertTrue((base / "src" / "nested.txt").exists())
            self.assertFalse((base / "archive").exists())

    def test_runner_batch_move_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            moved = runner.run(
                raw_text="Batch move files a.txt, b.txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(moved["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertFalse((base / "archive" / "b.txt").exists())

    def test_runner_move_undo_blocks_on_live_collision_without_mutation(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            moved = runner.run(
                raw_text="Move file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(moved["execution"]["status"], "executed")
            (base / "notes.txt").write_text("", encoding="utf-8")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "failed")
            self.assertIn("already exists", restored["execution"]["message"])
            self.assertTrue((base / "notes.txt").exists())
            self.assertTrue((base / "archive.txt").exists())

    def test_runner_batch_copy_from_search_materialization(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_folder(base, "archive")

            copied = runner.run(
                raw_text="Batch copy folders by name demo to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied["execution"]["status"], "completed")
            self.assertEqual(
                copied["plan"]["steps"][0]["arguments"]["target_list"],
                ["demo-a", "demo-b"],
            )
            self.assertTrue((base / "demo-a").exists())
            self.assertTrue((base / "archive" / "demo-a").exists())
            self.assertTrue((base / "archive" / "demo-b").exists())

    def test_runner_batch_folder_copy_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_file(base / "demo-a", "nested.txt")
            create_file(base / "demo-b", "nested.txt")
            create_folder(base, "archive")

            copied = runner.run(
                raw_text="Batch copy folders demo-a, demo-b to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "demo-a" / "nested.txt").exists())
            self.assertTrue((base / "archive" / "demo-b" / "nested.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertFalse((base / "archive" / "demo-a").exists())
            self.assertFalse((base / "archive" / "demo-b").exists())

    def test_runner_batch_file_copy_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")

            copied = runner.run(
                raw_text="Batch copy files a.txt, b.txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied["execution"]["status"], "completed")
            self.assertTrue((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertFalse((base / "archive" / "b.txt").exists())

    def test_runner_search_then_copy_file_and_undo_last_task(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-a.txt")
            create_file(base, "report-b.txt")
            create_folder(base, "archive")

            copied = runner.run(
                raw_text="Search files named report then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied["execution"]["status"], "completed")
            self.assertEqual(copied["plan"]["flow_type"], "search_then_copy")
            self.assertTrue((base / "archive" / "report-a.txt").exists())
            self.assertTrue((base / "archive" / "report-b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertFalse((base / "archive" / "report-a.txt").exists())
            self.assertFalse((base / "archive" / "report-b.txt").exists())

    def test_runner_copy_undo_blocks_when_copied_target_was_modified(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "notes.txt").write_text("hello", encoding="utf-8")

            copied = runner.run(
                raw_text="Copy file notes.txt to notes-copy.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(copied["execution"]["status"], "executed")
            (base / "notes-copy.txt").write_text("changed", encoding="utf-8")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "failed")
            self.assertIn("recorded copied-state metadata", restored["execution"]["message"])
            self.assertEqual((base / "notes-copy.txt").read_text(encoding="utf-8"), "changed")

    def test_runner_batch_copy_dry_run_does_not_mutate_filesystem(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")

            copied = runner.run(
                raw_text="Batch copy files notes.txt to archive",
                cwd=tmpdir,
                approve_risky=True,
            )

            self.assertEqual(copied["execution"]["status"], "dry-run")
            self.assertFalse((base / "archive" / "notes.txt").exists())

    def test_runner_batch_policy_block_is_returned(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")

            blocked = runner.run(
                raw_text="Batch move files by suffix txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(blocked["policy"]["decision"], "block")
            self.assertEqual(blocked["execution"]["status"], "blocked")
            self.assertIn("empty target list", blocked["execution"]["message"])

    def test_runner_batch_copy_collision_is_blocked_by_policy(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "b.txt")

            copied = runner.run(
                raw_text="Batch copy files a.txt, b.txt to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(copied["policy"]["decision"], "block")
            self.assertEqual(copied["execution"]["status"], "blocked")
            self.assertIn("already exists", copied["execution"]["message"])
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())

    def test_runner_executes_batch_rename_in_explicit_order(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "b.txt")
            create_file(base, "a.txt")

            renamed = runner.run(
                raw_text="Batch rename files b.txt, a.txt with template doc-{n}.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(renamed["execution"]["status"], "completed")
            self.assertTrue((base / "doc-1.txt").exists())
            self.assertTrue((base / "doc-2.txt").exists())
            self.assertFalse((base / "a.txt").exists())
            self.assertFalse((base / "b.txt").exists())

    def test_runner_batch_rename_dry_run_does_not_mutate_filesystem(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")

            renamed = runner.run(
                raw_text="Batch rename files a.txt with template doc-{n}.txt",
                cwd=tmpdir,
                approve_risky=True,
            )

            self.assertEqual(renamed["execution"]["status"], "dry-run")
            self.assertTrue((base / "a.txt").exists())
            self.assertFalse((base / "doc-1.txt").exists())

    def test_runner_batch_rename_preflight_collision_blocks_without_mutation(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_file(base, "doc-1.txt")

            renamed = runner.run(
                raw_text="Batch rename files a.txt, b.txt with template doc-{n}.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(renamed["policy"]["decision"], "block")
            self.assertEqual(renamed["execution"]["status"], "blocked")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertTrue((base / "doc-1.txt").exists())

    def test_runner_blocks_batch_targeting_internal_runtime(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            blocked = runner.run(
                raw_text="Batch delete folders .folder_agent_runtime",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(blocked["policy"]["decision"], "block")
            self.assertEqual(blocked["execution"]["status"], "blocked")
            self.assertIn("internal agent runtime", blocked["execution"]["message"])

    def test_runner_executes_search_then_move_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Search files with .txt then move them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_move")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertTrue((base / "archive" / "report.txt").exists())
            self.assertTrue((base / "notes.md").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "report.txt").exists())
            self.assertFalse((base / "archive" / "report.txt").exists())

    def test_runner_executes_search_then_delete_flow_with_trash_and_undo(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_file(base / "demo-a", "nested.txt")

            deleted = runner.run(
                raw_text="Find folders with demo in the name and delete them",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(deleted["execution"]["status"], "completed")
            self.assertFalse((base / "demo-a").exists())
            self.assertFalse((base / "demo-b").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "demo-a" / "nested.txt").exists())
            self.assertTrue((base / "demo-b").exists())

    def test_runner_executes_search_then_copy_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_file(base / "demo-a", "nested.txt")
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Find folders with demo in the name then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_copy")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertTrue((base / "demo-a").exists())
            self.assertTrue((base / "archive" / "demo-a" / "nested.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "demo-a" / "nested.txt").exists())
            self.assertFalse((base / "archive" / "demo-a").exists())

    def test_runner_executes_search_then_rename_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-a.txt")
            create_file(base, "report-b.txt")

            result = runner.run(
                raw_text="Search files named report then rename them with template doc-{n}.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_rename")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertTrue((base / "doc-1.txt").exists())
            self.assertTrue((base / "doc-2.txt").exists())
            self.assertFalse((base / "report-a.txt").exists())
            self.assertFalse((base / "report-b.txt").exists())

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertTrue((base / "report-a.txt").exists())
            self.assertTrue((base / "report-b.txt").exists())
            self.assertFalse((base / "doc-1.txt").exists())
            self.assertFalse((base / "doc-2.txt").exists())

    def test_runner_executes_search_then_edit_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")

            result = runner.run(
                raw_text='Search files named report then append "!" to them',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_edit")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A!")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "B!")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_returns_completed_noop_when_search_flow_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Search files with .txt then move them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(result["execution"]["result"]["action"], "flow")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_move",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_runner_returns_completed_noop_when_search_then_copy_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")

            result = runner.run(
                raw_text="Search files with .txt then copy them to archive",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_copy",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_runner_returns_completed_noop_when_search_then_rename_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text="Search files with .txt then rename them with template doc-{n}.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_rename",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_runner_returns_completed_noop_when_search_then_edit_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text='Search files named report then append "!" to them',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_edit",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_runner_executes_search_then_edit_replace_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")

            result = runner.run(
                raw_text='Search files named report then replace them with "hello"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_edit_replace")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "hello")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_returns_completed_noop_when_search_then_edit_replace_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text='Search files named report then replace them with "hello"',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_edit_replace",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_runner_executes_search_then_edit_write_flow(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")

            result = runner.run(
                raw_text='Search files named report then write "hello" to them',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["plan"]["flow_type"], "search_then_edit_write")
            self.assertTrue(result["plan"]["is_multi_step"])
            self.assertEqual(result["execution"]["status"], "completed")
            self.assertEqual(len(result["execution"]["step_results"]), 2)
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "hello")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "executed")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "B")

    def test_runner_returns_completed_noop_when_search_then_edit_write_finds_nothing(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            result = runner.run(
                raw_text='Search files named report then write "hello" to them',
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "completed_noop")
            self.assertEqual(
                result["execution"]["result"]["flow_type"],
                "search_then_edit_write",
            )
            self.assertEqual(len(result["execution"]["step_results"]), 1)

    def test_multi_step_execution_blocks_search_then_rename_live_collision_without_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "seed-a.txt")
            create_file(base, "seed-b.txt")
            plan = build_plan(
                request=normalize_intent_to_structured_request(AgentIntent(
                    action="flow",
                    flow_type="search_then_rename",
                    resource_type="file",
                    filters={"name_contains": "seed"},
                    rename_template="doc-{n}.txt",
                    confidence=0.9,
                    reason="understood",
                )),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            create_file(base, "doc-1.txt")

            result = execute_steps(decision.normalized_steps)

            self.assertEqual(result["status"], "blocked")
            self.assertIn("already exists", result["message"])
            self.assertTrue((base / "seed-a.txt").exists())
            self.assertTrue((base / "seed-b.txt").exists())
            self.assertTrue((base / "doc-1.txt").exists())
            self.assertFalse((base / "doc-2.txt").exists())

    def test_runner_rename_undo_blocks_on_live_conflict_without_mutation(self) -> None:
        runner = FolderAgentRunner()

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")

            renamed = runner.run(
                raw_text="Rename file notes.txt to archive.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(renamed["execution"]["status"], "executed")

            (base / "notes.txt").write_text("", encoding="utf-8")

            restored = runner.run(
                raw_text="Undo last task",
                cwd=tmpdir,
                execute=True,
            )

            self.assertEqual(restored["execution"]["status"], "failed")
            self.assertIn("already exists", restored["execution"]["message"])
            self.assertTrue((base / "archive.txt").exists())

    def test_multi_step_execution_blocks_when_live_bound_targets_exceed_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            create_file(base, "seed.txt")
            plan = build_plan(
                request=normalize_intent_to_structured_request(AgentIntent(
                    action="flow",
                    flow_type="search_then_move",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    new_target="archive",
                    confidence=0.9,
                    reason="understood",
                )),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            for index in range(1, 22):
                create_file(base, f"extra-{index}.txt")

            result = execute_steps(decision.normalized_steps)

            self.assertEqual(result["status"], "blocked")
            self.assertIn("limit", result["message"])
            self.assertFalse((base / "archive" / "seed.txt").exists())

    def test_multi_step_execution_blocks_when_live_destination_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            create_file(base, "report.txt")
            plan = build_plan(
                request=normalize_intent_to_structured_request(AgentIntent(
                    action="flow",
                    flow_type="search_then_move",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    new_target="archive",
                    confidence=0.9,
                    reason="understood",
                )),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            create_file(base / "archive", "report.txt")

            result = execute_steps(decision.normalized_steps)

            self.assertEqual(result["status"], "blocked")
            self.assertIn("already exists", result["message"])
            self.assertTrue((base / "report.txt").exists())
            self.assertTrue((base / "archive" / "report.txt").exists())

    def test_runner_history_and_detail_include_governance_fields(self) -> None:
        runner = FolderAgentRunner(
            governance_config=GovernanceConfig(profile="strict", require_confirmation_for_medium=True)
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            created = runner.run(
                raw_text="Copy file notes.txt to copy.txt",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )
            self.assertEqual(created["execution"]["status"], "executed")
            task_id = created["execution"]["result"]["task_id"]

            history = runner.run(
                raw_text="List recent tasks",
                cwd=tmpdir,
                execute=True,
            )
            detail = runner.run(
                raw_text=f"Show task {task_id}",
                cwd=tmpdir,
                execute=True,
            )

            task_summary = history["execution"]["result"]["metadata"]["tasks"][0]
            self.assertEqual(task_summary["risk_level"], "medium")
            self.assertEqual(task_summary["policy_profile"], "strict")
            self.assertTrue(task_summary["confirmation_reasons"])
            self.assertFalse(task_summary["protected_constraints_hit"])
            self.assertEqual(detail["execution"]["result"]["metadata"]["task"]["risk_level"], "medium")

    def test_runner_replay_reuses_governance_protected_path_policy(self) -> None:
        runner = FolderAgentRunner(
            governance_config=GovernanceConfig(protected_paths=["notes.txt"])
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            created = create_file(Path(tmpdir), "notes.txt")

            result = runner.run(
                raw_text=f"Replay task {created.task_id}",
                cwd=tmpdir,
                execute=True,
                approve_risky=True,
            )

            self.assertEqual(result["execution"]["status"], "blocked")
            self.assertEqual(result["execution"]["result"]["materialized_policy"]["decision"], "block")
            self.assertIn("protected paths", result["execution"]["message"].lower())


if __name__ == "__main__":
    unittest.main()
