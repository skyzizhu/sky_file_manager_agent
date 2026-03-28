import tempfile
import unittest
from dataclasses import replace
from unittest import mock
from pathlib import Path

from folder_agent.executor import (
    ExecutionContext,
    StepExecutionResult,
    TaskExecutionResult,
    build_execution_task,
    execute_task,
    resume_task,
    rollback_task,
)
from folder_agent.governance import GovernanceConfig
from folder_agent.intents import AgentIntent
from folder_agent.memory_layer import get_memory_record, list_memory_records_by_type
from folder_agent.observability import show_task_diagnostics
from folder_agent.planner import build_plan
from folder_agent.policy import evaluate_plan
from folder_agent.policy import PolicyExecutionStep
from folder_agent.structured_request import normalize_intent_to_structured_request
from folder_core.operations import (
    append_to_existing_file_content,
    copy_file_to_folder,
    create_file,
    create_folder,
    list_recent_tasks,
    load_task_runtime,
    resolve_base,
    show_task_detail,
    undo_task,
)


class ExecutorTests(unittest.TestCase):
    def _request(self, intent: AgentIntent):
        return normalize_intent_to_structured_request(intent)

    def test_executor_contract_single_step_search_returns_task_and_step_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            plan = build_plan(
                request=self._request(AgentIntent(
                    action="search",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    confidence=0.9,
                    reason="understood",
                )),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            self.assertEqual(len(result.step_results), 1)
            self.assertEqual(result.step_results[0].action, "search")
            self.assertEqual(result.files, ["report.txt"])
            self.assertEqual(result.to_payload()["outcome"], "success")
            self.assertEqual(result.to_payload()["step_results"][0]["files"], ["report.txt"])
            memory_records = list_memory_records_by_type(base, "task", limit=5)
            self.assertEqual(len(memory_records), 1)
            self.assertTrue(memory_records[0]["lineage"]["task_id"])
            self.assertEqual(
                memory_records[0]["lineage"]["task_id"],
                memory_records[0]["payload"]["task_id"],
            )
            self.assertEqual(memory_records[0]["payload"]["status"], "executed")
            self.assertIn("execution_summary", memory_records[0]["payload"])
            self.assertIn("runtime_context_summary", memory_records[0]["payload"])

    def test_executor_task_memory_write_failure_does_not_break_execution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            plan = build_plan(
                request=self._request(AgentIntent(
                    action="search",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    confidence=0.9,
                    reason="understood",
                )),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            with mock.patch("folder_agent.executor.safe_record_task_memory", return_value=None):
                result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            self.assertEqual(result.files, ["report.txt"])
            self.assertEqual(list_memory_records_by_type(base, "task", limit=5), [])

    def test_executor_persists_bootstrapped_memory_context_into_task_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="create",
                        resource_type="file",
                        target="memory.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            runtime_context_summary = {
                "workspace": {
                    "cwd": tmpdir,
                    "source": "terminal",
                    "session_id": "sess-memory",
                    "request_id": "req-memory",
                },
                "request": {
                    "action": "create",
                    "resource_type": "file",
                    "target": "memory.txt",
                    "execute_requested": True,
                    "effective_execute": True,
                },
                "memory": {
                    "status": "ready",
                    "item_count": 1,
                    "anchors": {"action": "create", "resource_type": "file", "target": "memory.txt", "workspace_cwd": tmpdir},
                    "items": [
                        {
                            "memory_id": "request-seed",
                            "memory_type": "request",
                            "matched_on": ["workspace", "action", "resource_type", "target"],
                            "action": "create",
                            "resource_type": "file",
                            "target": "memory.txt",
                            "status": "executed",
                        }
                    ],
                },
            }

            result = execute_task(
                build_execution_task(
                    decision.normalized_steps,
                    runtime_context_summary=runtime_context_summary,
                )
            )

            self.assertEqual(result.status, "executed")
            runtime = load_task_runtime(base, result.result["task_id"])
            self.assertIsNotNone(runtime)
            assert runtime is not None
            self.assertEqual(runtime.runtime_context_summary["memory"]["item_count"], 1)
            self.assertEqual(runtime.runtime_context_summary["memory"]["items"][0]["memory_id"], "request-seed")

    def test_executor_contract_multi_step_flow_returns_bound_step_results(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(AgentIntent(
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

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(result.step_results[0].action, "search")
            self.assertEqual(result.step_results[1].action, "batch")
            self.assertTrue((base / "archive" / "report.txt").exists())
            task = build_execution_task(decision.normalized_steps)
            self.assertEqual(task.action, "flow")
            self.assertEqual(task.flow_type, "search_then_move")

    def test_executor_multi_step_task_can_pause_and_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_move",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            paused = execute_task(
                build_execution_task(decision.normalized_steps, policy_decision=decision),
                pause_before_step_ids=["step-2"],
            )

            self.assertEqual(paused.status, "paused")
            task_id = paused.result["task_id"]
            self.assertTrue((base / "report.txt").exists())
            runtime = load_task_runtime(base, task_id)
            self.assertIsNotNone(runtime)
            assert runtime is not None
            self.assertEqual(runtime.status, "paused")
            self.assertEqual(runtime.current_step_index, 1)
            self.assertEqual(runtime.bindings["search_results"], ["report.txt"])

            resumed = resume_task(tmpdir, task_id)

            self.assertEqual(resumed.status, "completed")
            self.assertFalse((base / "report.txt").exists())
            self.assertTrue((base / "archive" / "report.txt").exists())
            runtime = load_task_runtime(base, task_id)
            assert runtime is not None
            self.assertEqual(runtime.status, "completed")

    def test_executor_can_list_recent_undoable_tasks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="list",
                        resource_type="task",
                        target="recent_undoable",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            tasks = result.result["metadata"]["tasks"]
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0]["action"], "create")
            self.assertEqual(tasks[0]["resource_type"], "file")

    def test_executor_can_list_recent_tasks_with_undone_status(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            undo_task(base, created.task_id or "")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="list",
                        resource_type="task",
                        target="recent_all",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            task = result.result["metadata"]["tasks"][0]
            self.assertEqual(task["status"], "undone")
            self.assertFalse(task["undoable"])

    def test_executor_can_undo_explicit_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="undo",
                        resource_type="task",
                        target=created.task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            self.assertFalse((base / "notes.txt").exists())

    def test_executor_blocks_undo_when_target_hits_protected_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="undo",
                        resource_type="task",
                        target=created.task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            result = execute_task(
                build_execution_task(decision.normalized_steps, policy_decision=decision),
                governance_config=GovernanceConfig(protected_paths=["notes.txt"]),
            )

            self.assertEqual(result.status, "blocked")
            self.assertIn("protected paths", result.message.lower())
            self.assertTrue((base / "notes.txt").exists())

    def test_executor_can_show_task_detail_by_explicit_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="show",
                        resource_type="task",
                        target=created.task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            task = result.result["metadata"]["task"]
            self.assertEqual(task["task_id"], created.task_id)
            self.assertTrue(task["undoable"])
            self.assertEqual(task["items"][0]["created"], "notes.txt")

    def test_executor_can_show_health_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="show",
                        resource_type="diagnostic",
                        target="health",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            self.assertIn("health", result.result["metadata"])

    def test_executor_can_show_metrics_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="show",
                        resource_type="diagnostic",
                        target="metrics",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "executed")
            self.assertIn("metrics", result.result["metadata"])

    def test_executor_can_preview_redo_last_undone_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            undo_task(base, created.task_id or "")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="redo",
                        resource_type="task",
                        target="last_undone",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=False,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=False)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "dry-run")
            self.assertEqual(result.result["preview"]["status"], "ready")
            self.assertIn("pre_execution_context", result.result["preview"])
            self.assertIn(
                result.result["preview"]["pre_execution_context"]["status"],
                {"empty", "ready"},
            )
            self.assertEqual(result.result["source_task_id"], created.task_id)
            self.assertFalse((base / "notes.txt").exists())

    def test_executor_can_execute_redo_by_task_id_with_new_task_linkage(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created_plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="create",
                        resource_type="file",
                        target="notes.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            created_decision = evaluate_plan(created_plan, approve_risky=True)
            created_result = execute_task(
                build_execution_task(
                    created_decision.normalized_steps,
                    policy_decision=created_decision,
                    runtime_context_summary={
                        "workspace": {
                            "cwd": tmpdir,
                            "source": "external",
                            "session_id": "sess-create",
                            "request_id": "req-create",
                        },
                        "request": {
                            "action": "create",
                            "resource_type": "file",
                            "target": "notes.txt",
                            "execute_requested": True,
                            "effective_execute": True,
                            "force": False,
                            "approve_risky": False,
                        },
                        "connectors": {
                            "delivery_connector_name": "delivery_drop",
                            "bundle_name": "notes-sync",
                        },
                    },
                )
            )
            created_task_id = created_result.result["task_id"]
            undo_task(base, created_task_id)
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="redo",
                        resource_type="task",
                        target=created_task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(
                build_execution_task(
                    decision.normalized_steps,
                    runtime_context_summary={
                        "workspace": {
                            "cwd": tmpdir,
                            "source": "terminal",
                            "session_id": "sess-redo",
                            "request_id": "req-redo",
                        },
                        "request": {
                            "action": "redo",
                            "resource_type": "task",
                            "target": created_task_id,
                            "execute_requested": True,
                            "effective_execute": True,
                            "force": False,
                            "approve_risky": True,
                        },
                    },
                )
            )

            self.assertEqual(result.status, "executed")
            self.assertTrue((base / "notes.txt").exists())
            self.assertNotEqual(result.result["task_id"], created_task_id)
            detail = show_task_detail(base, result.result["task_id"]).metadata["task"]
            runtime = load_task_runtime(base, result.result["task_id"])
            self.assertIsNotNone(runtime)
            self.assertEqual(detail["redone_from_task_id"], created_task_id)
            self.assertEqual(detail["context"]["workspace"]["request_id"], "req-redo")
            self.assertEqual(detail["context"]["workspace"]["source"], "terminal")
            self.assertEqual(detail["context"]["request"]["action"], "create")
            self.assertTrue(detail["context"]["request"]["execute_requested"])
            self.assertTrue(detail["context"]["request"]["effective_execute"])
            self.assertTrue(detail["context"]["request"]["approve_risky"])
            self.assertEqual(detail["context"]["connectors"]["delivery_connector_name"], "delivery_drop")
            self.assertEqual(detail["context"]["lineage"]["relation_type"], "redo")
            self.assertEqual(detail["context"]["lineage"]["source_task_id"], created_task_id)
            self.assertEqual(detail["context"]["lineage"]["source_request_id"], "req-create")
            self.assertEqual(detail["context"]["lineage"]["source_workspace_source"], "external")
            self.assertEqual(runtime.runtime_context_summary["lineage"]["source_task_id"], created_task_id)
            derived_memory = get_memory_record(base, f"task-{result.result['task_id']}")
            self.assertIsNotNone(derived_memory)
            assert derived_memory is not None
            self.assertEqual(derived_memory["lineage"]["parent_memory_id"], f"task-{created_task_id}")
            self.assertIn(f"request-req-redo", derived_memory["lineage"]["related_memory_ids"])
            self.assertIn(f"request-req-create", derived_memory["lineage"]["related_memory_ids"])

    def test_executor_replay_preview_blocks_when_current_environment_conflicts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="replay",
                        resource_type="task",
                        target=created.task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=False,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=False)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "dry-run")
            self.assertEqual(result.result["preview"]["status"], "blocked")
            self.assertIn("already exists", " ".join(result.result["preview"]["reasons"]))
            self.assertTrue((base / "notes.txt").exists())

    def test_executor_replay_fails_for_nonexistent_task_id(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="replay",
                        resource_type="task",
                        target="missing-task",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "failed")
            self.assertIn("No task found", result.message)

    def test_executor_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(AgentIntent(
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

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["action"], "flow")
            self.assertEqual(result.result["flow_type"], "search_then_move")
            self.assertEqual(result.to_payload()["outcome"], "no_match")

    def test_executor_batch_copy_blocks_predictable_conflict_without_partial_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "b.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="copy",
                        batch_targets=["a.txt", "b.txt"],
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertEqual(result.result["completed_count"], 0)
            self.assertEqual(result.result["failed_count"], 2)
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "archive" / "b.txt").exists())

    def test_executor_can_rollback_partial_batch_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="copy",
                        batch_targets=["a.txt", "b.txt"],
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            original_copy = copy_file_to_folder
            call_count = 0

            def live_drift_copy(base_path, target_name, destination_name, *, task_id=None, record_journal=True):
                nonlocal call_count
                result = original_copy(
                    base_path,
                    target_name,
                    destination_name,
                    task_id=task_id,
                    record_journal=record_journal,
                )
                call_count += 1
                if call_count == 1:
                    (base / "b.txt").unlink()
                return result

            with mock.patch(
                "folder_agent.executor.copy_file_to_folder",
                side_effect=live_drift_copy,
            ):
                result = execute_task(build_execution_task(decision.normalized_steps, policy_decision=decision))

            self.assertEqual(result.status, "partial_failed")
            task_id = result.result["task_id"]
            self.assertTrue((base / "archive" / "a.txt").exists())

            rolled_back = rollback_task(tmpdir, task_id)

            self.assertEqual(rolled_back.status, "rolled_back")
            self.assertFalse((base / "archive" / "a.txt").exists())
            self.assertTrue((base / "a.txt").exists())
            runtime = load_task_runtime(base, task_id)
            self.assertIsNotNone(runtime)
            assert runtime is not None
            self.assertEqual(runtime.status, "rolled_back")

    def test_executor_history_detail_and_diagnostics_align_for_partial_failed_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="copy",
                        batch_targets=["a.txt", "b.txt"],
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            original_copy = copy_file_to_folder
            call_count = 0

            def live_drift_copy(base_path, target_name, destination_name, *, task_id=None, record_journal=True):
                nonlocal call_count
                result = original_copy(
                    base_path,
                    target_name,
                    destination_name,
                    task_id=task_id,
                    record_journal=record_journal,
                )
                call_count += 1
                if call_count == 1:
                    (base / "b.txt").unlink()
                return result

            with mock.patch(
                "folder_agent.executor.copy_file_to_folder",
                side_effect=live_drift_copy,
            ):
                result = execute_task(build_execution_task(decision.normalized_steps, policy_decision=decision))

            self.assertEqual(result.status, "partial_failed")
            task_id = result.result["task_id"]

            recent = list_recent_tasks(base)
            self.assertTrue(recent.success)
            recent_task = next(task for task in recent.metadata["tasks"] if task["task_id"] == task_id)

            detail = show_task_detail(base, task_id)
            self.assertTrue(detail.success)
            detail_task = detail.metadata["task"]

            diagnostics = show_task_diagnostics(base, task_id)
            self.assertTrue(diagnostics.success)
            diagnostics_payload = diagnostics.metadata["diagnostics"]

            self.assertEqual(recent_task["status"], "partial_failed")
            self.assertEqual(recent_task["item_count"], 2)
            self.assertEqual(detail_task["status"], "partial_failed")
            self.assertEqual(detail_task["item_count"], 2)
            self.assertEqual(diagnostics_payload["execution_summary"]["status"], "partial_failed")
            self.assertEqual(diagnostics_payload["execution_summary"]["item_count"], 2)
            self.assertEqual(diagnostics_payload["task"]["status"], "partial_failed")
            self.assertEqual(recent_task["summary"], detail_task["summary"])
            self.assertEqual(detail_task["summary"], diagnostics_payload["execution_summary"]["summary"])
            self.assertIsNone(diagnostics_payload["request_id"])

    def test_executor_task_diagnostics_work_without_request_log(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="create",
                        resource_type="file",
                        target="notes.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            executed = execute_task(
                build_execution_task(
                    decision.normalized_steps,
                    policy_decision=decision,
                    runtime_context_summary={
                        "workspace": {
                            "cwd": tmpdir,
                            "source": "external",
                            "session_id": "sess-diag",
                            "request_id": "req-diag",
                        },
                        "request": {
                            "action": "create",
                            "resource_type": "file",
                            "target": "notes.txt",
                        },
                    },
                )
            )
            task_id = executed.result["task_id"]

            diagnostics = show_task_diagnostics(tmpdir, task_id)

            self.assertTrue(diagnostics.success)
            payload = diagnostics.metadata["diagnostics"]
            self.assertIsNone(payload["request_id"])
            self.assertEqual(payload["execution_summary"]["status"], payload["task"]["status"])
            self.assertEqual(payload["task"]["task_id"], task_id)
            self.assertIsNotNone(payload["task_runtime"])
            self.assertEqual(payload["task"]["context"]["workspace"]["source"], "external")
            self.assertEqual(payload["task_runtime"]["context"]["workspace"]["request_id"], "req-diag")
            self.assertEqual(payload["memory"]["anchor"]["task_id"], task_id)
            self.assertEqual(payload["memory"]["anchor"]["request_id"], "req-diag")
            self.assertGreaterEqual(payload["memory"]["counts"]["by_type"]["task"], 1)
            self.assertIn("related_memory", payload)
            self.assertEqual(payload["related_memory"]["anchor"]["task_id"], task_id)
            self.assertEqual(payload["related_memory"]["status"], "ready")
            related_item = payload["related_memory"]["items"][0]
            self.assertIn("memory_id", related_item)
            self.assertIn("relation", related_item)
            self.assertNotIn("payload", related_item)

    def test_executor_batch_delete_blocks_predictable_missing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="delete",
                        batch_targets=["a.txt", "missing.txt"],
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps, policy_decision=decision))

            self.assertEqual(result.status, "blocked")
            self.assertTrue((base / "a.txt").exists())
            self.assertEqual(result.result["completed_count"], 0)

    def test_executor_batch_move_blocks_predictable_destination_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "b.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="move",
                        batch_targets=["a.txt", "b.txt"],
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps, policy_decision=decision))

            self.assertEqual(result.status, "blocked")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertFalse((base / "archive" / "a.txt").exists())

    def test_executor_batch_append_appends_content_with_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="!",
                        edit_mode="append",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.item_results), 2)
            self.assertIsNotNone(result.result["task_id"])
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A!")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B!")

    def test_executor_batch_create_creates_files_with_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="create",
                        batch_targets=["a.txt", "b.txt"],
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.item_results), 2)
            self.assertIsNotNone(result.result["task_id"])
            self.assertEqual(result.result["batch_action"], "create")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())

    def test_executor_batch_write_writes_content_with_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="hello",
                        edit_mode="write",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.item_results), 2)
            self.assertIsNotNone(result.result["task_id"])
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "hello")

    def test_executor_batch_append_preflight_failure_preserves_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "missing.txt"],
                        content="!",
                        edit_mode="append",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "missing.txt").exists())

    def test_executor_batch_write_preflight_failure_preserves_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_folder(base, "blocked.txt")
            (base / "a.txt").write_text("A", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "blocked.txt"],
                        content="hello",
                        edit_mode="write",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertTrue((base / "blocked.txt").is_dir())

    def test_executor_batch_replace_replaces_content_with_grouped_task(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.item_results), 2)
            self.assertIsNotNone(result.result["task_id"])
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "hello")

    def test_executor_batch_replace_preflight_failure_preserves_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "missing.txt"],
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "missing.txt").exists())

    def test_executor_batch_append_live_drift_does_not_recreate_missing_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="!",
                        edit_mode="append",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            original_append = append_to_existing_file_content
            call_count = 0

            def live_drift_append(base_path, target_name, content, *, task_id=None, record_journal=True):
                nonlocal call_count
                result = original_append(
                    base_path,
                    target_name,
                    content,
                    task_id=task_id,
                    record_journal=record_journal,
                )
                call_count += 1
                if call_count == 1:
                    (base / "b.txt").unlink()
                return result

            with mock.patch(
                "folder_agent.executor.append_to_existing_file_content",
                side_effect=live_drift_append,
            ):
                result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "partial_failed")
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A!")
            self.assertFalse((base / "b.txt").exists())

    def test_executor_search_then_copy_flow_copies_bound_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_file(base / "demo-a", "nested.txt")
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_copy",
                        resource_type="folder",
                        filters={"name_contains": "demo"},
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            task = build_execution_task(decision.normalized_steps)
            result = execute_task(task)

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(task.flow_type, "search_then_copy")

    def test_executor_search_then_copy_rechecks_live_protected_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            create_file(base, "seed.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_copy",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            create_file(base, "secret.txt")

            result = execute_task(
                build_execution_task(decision.normalized_steps, policy_decision=decision),
                governance_config=GovernanceConfig(protected_paths=["secret.txt"]),
            )

            self.assertEqual(result.status, "blocked")
            self.assertIn("protected paths", result.message.lower())
            self.assertFalse((base / "archive" / "seed.txt").exists())
            self.assertFalse((base / "archive" / "secret.txt").exists())
            self.assertTrue((base / "seed.txt").exists())
            self.assertTrue((base / "secret.txt").exists())

    def test_executor_search_then_copy_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_copy",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        new_target="archive",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["flow_type"], "search_then_copy")

    def test_executor_search_then_rename_flow_renames_bound_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_rename",
                        resource_type="folder",
                        filters={"name_contains": "demo"},
                        rename_template="archive-{n}",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            task = build_execution_task(decision.normalized_steps)
            result = execute_task(task)

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(task.flow_type, "search_then_rename")
            self.assertTrue((base / "archive-1").exists())
            self.assertTrue((base / "archive-2").exists())
            self.assertFalse((base / "demo-a").exists())
            self.assertFalse((base / "demo-b").exists())

    def test_executor_search_then_rename_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_rename",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        rename_template="doc-{n}.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["flow_type"], "search_then_rename")

    def test_executor_search_then_edit_flow_appends_bound_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit",
                        resource_type="file",
                        filters={"name_contains": "report"},
                        content="!",
                        edit_mode="append",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            task = build_execution_task(decision.normalized_steps)
            result = execute_task(task)

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(task.flow_type, "search_then_edit")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A!")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "B!")

    def test_executor_search_then_edit_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        content="!",
                        edit_mode="append",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["flow_type"], "search_then_edit")

    def test_executor_search_then_edit_replace_flow_replaces_bound_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_replace",
                        resource_type="file",
                        filters={"name_contains": "report"},
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            task = build_execution_task(decision.normalized_steps)
            result = execute_task(task)

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(task.flow_type, "search_then_edit_replace")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "hello")

    def test_executor_search_then_edit_replace_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_replace",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["flow_type"], "search_then_edit_replace")

    def test_executor_search_then_edit_write_flow_writes_bound_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_write",
                        resource_type="file",
                        filters={"name_contains": "report"},
                        content="hello",
                        edit_mode="write",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            task = build_execution_task(decision.normalized_steps)
            result = execute_task(task)

            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.step_results), 2)
            self.assertEqual(task.flow_type, "search_then_edit_write")
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "hello")
            self.assertEqual((base / "report-b.txt").read_text(encoding="utf-8"), "hello")

    def test_executor_search_then_edit_write_completed_noop_preserves_flow_identity(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_write",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        content="hello",
                        edit_mode="write",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed_noop")
            self.assertEqual(result.result["flow_type"], "search_then_edit_write")

    def test_executor_search_then_edit_write_blocks_live_drift_without_recreating_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "report-a.txt").write_text("A", encoding="utf-8")
            (base / "report-b.txt").write_text("B", encoding="utf-8")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_write",
                        resource_type="file",
                        filters={"name_contains": "report"},
                        content="hello",
                        edit_mode="write",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            task = build_execution_task(decision.normalized_steps)

            original_run_single_operation = __import__("folder_agent.executor", fromlist=["_run_single_operation"])._run_single_operation

            def _run_with_live_drift(step, **kwargs):
                result = original_run_single_operation(step, **kwargs)
                if step.action == "search":
                    (base / "report-b.txt").unlink()
                return result

            with mock.patch("folder_agent.executor._run_single_operation", side_effect=_run_with_live_drift):
                result = execute_task(task)

            self.assertEqual(result.status, "blocked")
            self.assertIn("does not exist", result.message)
            self.assertEqual((base / "report-a.txt").read_text(encoding="utf-8"), "A")
            self.assertFalse((base / "report-b.txt").exists())

    def test_executor_blocks_tampered_single_step_bound_batch_replace(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            (base / "a.txt").write_text("A", encoding="utf-8")
            (base / "b.txt").write_text("B", encoding="utf-8")
            batch_plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            batch_decision = evaluate_plan(batch_plan, approve_risky=True)
            flow_plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="flow",
                        flow_type="search_then_edit_replace",
                        resource_type="file",
                        filters={"suffix": "txt"},
                        content="hello",
                        edit_mode="replace",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            flow_decision = evaluate_plan(flow_plan, approve_risky=True)
            tampered_step = replace(
                batch_decision.normalized_steps[0],
                selection_source="bound_search_results",
                targets_from="search_results",
                target_list=[],
            )
            task = build_execution_task([flow_decision.normalized_steps[0], tampered_step])

            self.assertEqual(task.flow_type, "search_then_edit_replace")

            result = execute_task(task)

            self.assertEqual(result.status, "blocked")
            self.assertIn("explicit target lists", result.message)
            self.assertEqual((base / "a.txt").read_text(encoding="utf-8"), "A")
            self.assertEqual((base / "b.txt").read_text(encoding="utf-8"), "B")

    def test_executor_batch_rename_executes_in_explicit_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "b.txt")
            create_file(base, "a.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="rename",
                        batch_targets=["b.txt", "a.txt"],
                        rename_template="doc-{n}.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "completed")
            self.assertTrue((base / "doc-1.txt").exists())
            self.assertTrue((base / "doc-2.txt").exists())
            self.assertFalse((base / "a.txt").exists())
            self.assertFalse((base / "b.txt").exists())

    def test_executor_batch_rename_preflight_failure_preserves_filesystem(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_file(base, "doc-1.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="rename",
                        batch_targets=["a.txt", "b.txt"],
                        rename_template="doc-{n}.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertTrue((base / "a.txt").exists())
            self.assertTrue((base / "b.txt").exists())
            self.assertTrue((base / "doc-1.txt").exists())

    def test_executor_batch_rename_revalidates_sources_before_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="rename",
                        batch_targets=["a.txt", "b.txt"],
                        rename_template="doc-{n}.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            (base / "b.txt").unlink()

            result = execute_task(build_execution_task(decision.normalized_steps))

            self.assertEqual(result.status, "blocked")
            self.assertIn("does not exist", result.message)
            self.assertTrue((base / "a.txt").exists())
            self.assertFalse((base / "doc-1.txt").exists())
            self.assertFalse((base / "doc-2.txt").exists())

    def test_execution_result_objects_have_stable_payload_shape(self) -> None:
        context = ExecutionContext(bindings={"search_results": ["report.txt"]})
        step = StepExecutionResult(
            step_id="step-1",
            action="search",
            resource_type="file",
            status="executed",
            message="Found 1 matching file(s).",
            summary="search files",
            result={"success": True},
            files=["report.txt"],
        )
        task = TaskExecutionResult(
            status="executed",
            message="done",
            result={"success": True},
            step_results=[step],
            files=["report.txt"],
        )

        self.assertEqual(context.bindings["search_results"], ["report.txt"])
        self.assertEqual(task.to_payload()["status"], "executed")
        self.assertEqual(task.to_payload()["step_results"][0]["step_id"], "step-1")

    def test_executor_replay_respects_governance_protected_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            created = create_file(base, "notes.txt")
            self.assertTrue(created.success)

            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="replay",
                        resource_type="task",
                        target=created.task_id,
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(plan, approve_risky=True)
            self.assertEqual(decision.decision, "allow")

            result = execute_task(
                build_execution_task(decision.normalized_steps, policy_decision=decision),
                governance_config=GovernanceConfig(protected_paths=["notes.txt"]),
            )

            self.assertEqual(result.status, "blocked")
            self.assertIn("protected paths", result.message.lower())
            self.assertEqual(result.result["materialized_policy"]["decision"], "block")

    def test_executor_stamps_governance_into_created_task_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = resolve_base(tmpdir)
            create_file(base, "notes.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="copy",
                        resource_type="file",
                        target="notes.txt",
                        new_target="copy.txt",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            decision = evaluate_plan(
                plan,
                approve_risky=True,
                governance_config=GovernanceConfig(profile="strict", require_confirmation_for_medium=True),
            )

            result = execute_task(
                build_execution_task(decision.normalized_steps, policy_decision=decision),
                governance_config=GovernanceConfig(profile="strict", require_confirmation_for_medium=True),
            )

            self.assertEqual(result.status, "executed")
            detail = show_task_detail(base, result.result["task_id"])
            self.assertTrue(detail.success)
            self.assertEqual(detail.metadata["task"]["risk_level"], "medium")
            self.assertEqual(detail.metadata["task"]["policy_profile"], "strict")
            self.assertTrue(detail.metadata["task"]["confirmation_reasons"])


if __name__ == "__main__":
    unittest.main()
