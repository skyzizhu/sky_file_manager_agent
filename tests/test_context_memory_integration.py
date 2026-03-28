import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from folder_agent.context_layer import (
    build_command_templates,
    build_follow_up_references,
    build_interaction_affordances,
    build_post_execution_memory_summary,
    build_runtime_context,
    build_shell_primary_result,
    build_session_continuity,
    build_shell_handoff_contract,
    build_user_response_context,
    render_user_response_context,
)
from folder_agent.memory_layer import build_memory_record, record_orchestration_memory, record_task_memory, write_memory_record
from folder_agent.observability import build_compact_memory_view


class ContextMemoryIntegrationTests(unittest.TestCase):
    def test_build_runtime_context_bootstraps_related_task_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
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
            record_orchestration_memory(
                base,
                {
                    "run_id": "run-1",
                    "status": "awaiting_receipt",
                    "origin": {"kind": "request", "reference": "notes", "request_id": "req-1"},
                    "delivery": {"connector_name": "partner_drop", "status": "awaiting_receipt"},
                    "context": {"workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-1"}},
                    "local_execution": {"task_ids": ["task-1"]},
                },
            )

            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-1", metadata={}),
                request_id="req-current",
                structured_request=SimpleNamespace(
                    action="show",
                    resource_type="task",
                    flow_type=None,
                    target="task-1",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=False,
            )

            payload = context.to_dict()["memory"]
            self.assertEqual(payload["status"], "ready")
            self.assertGreaterEqual(payload["item_count"], 2)
            memory_ids = {item["memory_id"] for item in payload["items"]}
            self.assertIn("task-task-1", memory_ids)
            self.assertIn("orchestration-run-1", memory_ids)
            hints = context.to_dict()["planner_hints"]
            signals = context.to_dict()["policy_signals"]
            pre_execution = context.to_dict()["pre_execution_context"]
            self.assertEqual(hints["status"], "ready")
            self.assertGreaterEqual(hints["recent_similar_request_count"], 0)
            self.assertTrue(hints["reference_memory_ids"])
            self.assertIn("orchestration-run-1", hints["reference_memory_ids"])
            self.assertEqual(signals["status"], "ready")
            self.assertGreaterEqual(signals["recent_delivery_instability_count"], 1)
            self.assertIn("orchestration-run-1", signals["reference_memory_ids"])
            self.assertEqual(pre_execution["status"], "ready")
            self.assertGreaterEqual(pre_execution["recent_orchestration_history"]["instability_count"], 1)
            self.assertIn("orchestration-run-1", pre_execution["reference_memory_ids"])

    def test_memory_bootstrap_stays_compact_and_sanitized(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-sensitive",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-sensitive"},
                        "request": {"action": "edit", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-sensitive"},
                    payload={
                        "request_id": "req-sensitive",
                        "structured_request": {
                            "action": "edit",
                            "resource_type": "file",
                            "target": "notes.txt",
                            "content": "secret content",
                            "filters": {"content_contains": "secret phrase"},
                        },
                        "execution_summary": {
                            "status": "executed",
                            "message": "Contains secret phrase",
                        },
                    },
                ),
            )

            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-2", metadata={}),
                request_id="req-next",
                structured_request=SimpleNamespace(
                    action="edit",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=True,
            )

            context_json = json.dumps(context.to_dict(), ensure_ascii=False)
            self.assertIn("request-sensitive", context_json)
            self.assertNotIn("secret content", context_json)
            self.assertNotIn("secret phrase", context_json)

            compact = build_compact_memory_view(
                base,
                memory_id="request-sensitive",
                request_id="req-sensitive",
            )
            self.assertEqual(compact["status"], "ready")
            self.assertEqual(compact["items"][0]["memory_id"], "request-sensitive")
            compact_json = json.dumps(compact, ensure_ascii=False)
            self.assertNotIn("secret content", compact_json)
            self.assertNotIn("secret phrase", compact_json)
            planner_hints_json = json.dumps(context.to_dict()["planner_hints"], ensure_ascii=False)
            policy_signals_json = json.dumps(context.to_dict()["policy_signals"], ensure_ascii=False)
            pre_execution_json = json.dumps(context.to_dict()["pre_execution_context"], ensure_ascii=False)
            self.assertNotIn("secret content", planner_hints_json)
            self.assertNotIn("secret phrase", planner_hints_json)
            self.assertNotIn("secret content", policy_signals_json)
            self.assertNotIn("secret phrase", policy_signals_json)
            self.assertNotIn("secret content", pre_execution_json)
            self.assertNotIn("secret phrase", pre_execution_json)

    def test_policy_signals_derive_blocked_and_confirmation_history_from_compact_memory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-blocked",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-blocked"},
                        "request": {"action": "delete", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-blocked"},
                    payload={
                        "request_id": "req-blocked",
                        "structured_request": {"action": "delete", "resource_type": "file", "target": "notes.txt"},
                        "policy_summary": {
                            "decision": "block",
                            "confirmation": {"required": True},
                        },
                        "execution_summary": {
                            "status": "blocked",
                            "outcome": "blocked",
                        },
                    },
                ),
            )

            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-3", metadata={}),
                request_id="req-next",
                structured_request=SimpleNamespace(
                    action="delete",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=False,
            )

            bootstrap_item = context.to_dict()["memory"]["items"][0]
            signals = context.to_dict()["policy_signals"]
            self.assertEqual(bootstrap_item["policy_decision"], "block")
            self.assertTrue(bootstrap_item["confirmation_required"])
            self.assertGreaterEqual(signals["recent_blocked_count"], 1)
            self.assertGreaterEqual(signals["recent_confirmation_required_count"], 1)
            self.assertIn("recent_blocked_history_detected", signals["warnings"])
            self.assertIn("recent_confirmation_history_detected", signals["warnings"])
            pre_execution = context.to_dict()["pre_execution_context"]
            self.assertEqual(pre_execution["status"], "ready")
            self.assertGreaterEqual(pre_execution["recent_related_history"]["blocked_count"], 1)
            self.assertGreaterEqual(
                pre_execution["recent_related_history"]["confirmation_required_count"],
                1,
            )

    def test_pre_execution_context_has_stable_empty_state_without_memory_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-empty", metadata={}),
                request_id="req-empty",
                structured_request=SimpleNamespace(
                    action="show",
                    resource_type="diagnostic",
                    flow_type=None,
                    target="system",
                ),
                policy=None,
                execute_requested=False,
                effective_execute=False,
                force=False,
                approve_risky=False,
            )

            pre_execution = context.to_dict()["pre_execution_context"]
            self.assertEqual(pre_execution["status"], "empty")
            self.assertEqual(pre_execution["recent_similar_requests"]["count"], 0)
            self.assertEqual(pre_execution["recent_related_history"]["failure_count"], 0)
            self.assertEqual(pre_execution["recent_repeated_operations"]["count"], 0)
            self.assertEqual(pre_execution["recent_orchestration_history"]["instability_count"], 0)
            self.assertEqual(pre_execution["reference_memory_ids"], [])

    def test_post_execution_memory_summary_is_compact_and_links_history(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-older",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-older"},
                        "request": {"action": "write", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-older"},
                    payload={
                        "structured_request": {
                            "action": "write",
                            "resource_type": "file",
                            "target": "notes.txt",
                            "content": "secret content",
                        },
                        "execution_summary": {"status": "executed", "outcome": "success"},
                    },
                ),
            )
            record_orchestration_memory(
                base,
                {
                    "run_id": "run-post",
                    "status": "awaiting_receipt",
                    "origin": {"kind": "request", "reference": "notes", "request_id": "req-older"},
                    "delivery": {"connector_name": "partner_drop", "status": "awaiting_receipt"},
                    "context": {
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-older"},
                        "request": {"action": "write", "resource_type": "file", "target": "notes.txt"},
                    },
                    "local_execution": {"task_ids": ["task-9"]},
                },
            )

            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-post", metadata={}),
                request_id="req-now",
                structured_request=SimpleNamespace(
                    action="write",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=True,
            )
            related_memory = build_compact_memory_view(
                base,
                request_id="req-now",
                run_id="run-post",
                limit=5,
            )
            summary = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory=related_memory,
                execution_summary={"status": "executed", "outcome": "success", "task_ids": ["task-10"]},
                task_id="task-10",
                run_id="run-post",
            )

            self.assertEqual(summary["status"], "ready")
            self.assertGreaterEqual(summary["recent_similar_completed_actions"]["count"], 1)
            self.assertGreaterEqual(summary["recent_orchestration_or_delivery"]["instability_count"], 1)
            self.assertEqual(
                summary["recent_orchestration_or_delivery"]["recent_orchestration_ref"]["run_id"],
                "run-post",
            )
            self.assertEqual(
                summary["recent_lineage"]["recent_recovery_candidate"]["task_id"],
                "task-10",
            )
            summary_json = json.dumps(summary, ensure_ascii=False)
            self.assertNotIn("secret content", summary_json)

    def test_post_execution_memory_summary_has_stable_empty_state_without_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-post-empty", metadata={}),
                request_id="req-post-empty",
                structured_request=SimpleNamespace(
                    action="show",
                    resource_type="diagnostic",
                    flow_type=None,
                    target="system",
                ),
                policy=None,
                execute_requested=False,
                effective_execute=False,
                force=False,
                approve_risky=False,
            )
            summary = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory={"status": "empty", "items": [], "recent_related": []},
                execution_summary={"status": "blocked", "outcome": "blocked", "task_ids": []},
            )
            self.assertEqual(summary["status"], "empty")
            self.assertEqual(summary["recent_similar_completed_actions"]["count"], 0)
            self.assertEqual(summary["recent_target_failures"]["count"], 0)
            self.assertEqual(summary["recent_lineage"]["related_task_id"], "")
            self.assertEqual(summary["recent_orchestration_or_delivery"]["instability_count"], 0)

    def test_follow_up_references_are_compact_and_linked(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-prev",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-prev"},
                        "request": {"action": "write", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-prev"},
                    payload={
                        "structured_request": {
                            "action": "write",
                            "resource_type": "file",
                            "target": "notes.txt",
                            "content": "secret text",
                        },
                        "execution_summary": {"status": "executed", "outcome": "success"},
                    },
                ),
            )
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-follow", metadata={}),
                request_id="req-current",
                structured_request=SimpleNamespace(
                    action="write",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=True,
            )
            related_memory = build_compact_memory_view(
                base,
                memory_id="request-prev",
                request_id="req-prev",
            )
            summary = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory=related_memory,
                execution_summary={"status": "executed", "outcome": "success", "task_ids": ["task-123"]},
                task_id="task-123",
            )
            follow_up = build_follow_up_references(
                context.to_dict(),
                post_execution_memory_summary=summary,
                related_memory=related_memory,
                task_detail={"task_id": "task-123", "undoable": True, "can_replay": True},
                task_id="task-123",
            )

            self.assertEqual(follow_up["status"], "ready")
            self.assertEqual(follow_up["undo_candidate_task_id"], "task-123")
            self.assertEqual(follow_up["replay_candidate_task_id"], "task-123")
            self.assertEqual(follow_up["recent_similar_request_ref"]["memory_id"], "request-prev")
            self.assertEqual(follow_up["recent_similar_request_ref"]["why_this_reference"], "recent_similar_request")
            self.assertNotIn("secret text", json.dumps(follow_up, ensure_ascii=False))

    def test_follow_up_references_have_stable_empty_state_without_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-follow-empty", metadata={}),
                request_id="req-follow-empty",
                structured_request=SimpleNamespace(
                    action="show",
                    resource_type="diagnostic",
                    flow_type=None,
                    target="system",
                ),
                policy=None,
                execute_requested=False,
                effective_execute=False,
                force=False,
                approve_risky=False,
            )
            follow_up = build_follow_up_references(context.to_dict())

            self.assertEqual(follow_up["status"], "empty")
            self.assertEqual(follow_up["related_task_id"], "")
            self.assertEqual(follow_up["recent_similar_request_ref"]["memory_id"], "")
            self.assertEqual(follow_up["reference_memory_ids"], [])

    def test_user_response_context_aggregates_compact_sections(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-user-response",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-prev"},
                        "request": {"action": "write", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-prev"},
                    payload={
                        "structured_request": {
                            "action": "write",
                            "resource_type": "file",
                            "target": "notes.txt",
                            "content": "super secret",
                        },
                        "execution_summary": {"status": "executed", "outcome": "success"},
                    },
                ),
            )
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-urc", metadata={}),
                request_id="req-current",
                structured_request=SimpleNamespace(
                    action="write",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=True,
            )
            related_memory = build_compact_memory_view(base, memory_id="request-user-response", request_id="req-prev")
            post_execution = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory=related_memory,
                execution_summary={"status": "executed", "outcome": "success", "task_ids": ["task-1"]},
                task_id="task-1",
            )
            follow_up = build_follow_up_references(
                context.to_dict(),
                post_execution_memory_summary=post_execution,
                related_memory=related_memory,
                task_detail={"task_id": "task-1", "undoable": True},
                task_id="task-1",
            )
            user_response = build_user_response_context(
                context.to_dict(),
                related_memory=related_memory,
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary=post_execution,
                follow_up_references=follow_up,
                planner_hints=context.to_dict()["planner_hints"],
                policy_signals=context.to_dict()["policy_signals"],
            )

            self.assertEqual(user_response["status"], "ready")
            self.assertIn("why_this_request_matters", user_response)
            self.assertIn("what_to_watch", user_response)
            self.assertIn("what_happened", user_response)
            self.assertIn("what_you_can_check_next", user_response)
            self.assertGreaterEqual(user_response["why_this_request_matters"]["similar_request_count"], 1)
            self.assertEqual(
                user_response["what_you_can_check_next"]["follow_up_references"]["undo_candidate_task_id"],
                "task-1",
            )
            self.assertNotIn("super secret", json.dumps(user_response, ensure_ascii=False))

    def test_user_response_context_has_stable_empty_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-urc-empty", metadata={}),
                request_id="req-urc-empty",
                structured_request=SimpleNamespace(
                    action="show",
                    resource_type="diagnostic",
                    flow_type=None,
                    target="system",
                ),
                policy=None,
                execute_requested=False,
                effective_execute=False,
                force=False,
                approve_risky=False,
            )
            user_response = build_user_response_context(context.to_dict())
            self.assertEqual(user_response["status"], "empty")
            self.assertEqual(user_response["what_happened"]["related_memory_overview"]["item_count"], 0)
            self.assertEqual(
                user_response["what_you_can_check_next"]["follow_up_references"]["status"],
                "empty",
            )

    def test_user_response_context_supports_mode_rendering_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            for index in range(6):
                write_memory_record(
                    base,
                    build_memory_record(
                        memory_type="request",
                        memory_id=f"request-render-{index}",
                        context_summary={
                            "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": f"req-render-{index}"},
                            "request": {"action": "write", "resource_type": "file", "target": "notes.txt"},
                        },
                        lineage={"request_id": f"req-render-{index}"},
                        payload={
                            "structured_request": {
                                "action": "write",
                                "resource_type": "file",
                                "target": "notes.txt",
                                "content": f"secret-{index}",
                            },
                            "execution_summary": {"status": "executed", "outcome": "success"},
                        },
                    ),
                )
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-render", metadata={}),
                request_id="req-render-current",
                structured_request=SimpleNamespace(
                    action="write",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=True,
            )
            related_memory = build_compact_memory_view(base, request_id="req-render-current")
            post_execution = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory=related_memory,
                execution_summary={"status": "executed", "outcome": "success", "task_ids": ["task-render"]},
                task_id="task-render",
            )
            follow_up = build_follow_up_references(
                context.to_dict(),
                post_execution_memory_summary=post_execution,
                related_memory=related_memory,
                task_detail={"task_id": "task-render", "undoable": True},
                task_id="task-render",
            )
            user_response = build_user_response_context(
                context.to_dict(),
                related_memory=related_memory,
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary=post_execution,
                follow_up_references=follow_up,
                planner_hints=context.to_dict()["planner_hints"],
                policy_signals=context.to_dict()["policy_signals"],
            )

            concise = render_user_response_context(user_response, mode="concise")
            diagnostics = render_user_response_context(user_response, mode="diagnostics")
            handoff = render_user_response_context(user_response, mode="handoff")

            self.assertEqual(concise["mode"], "concise")
            self.assertEqual(diagnostics["mode"], "diagnostics")
            self.assertEqual(handoff["mode"], "handoff")
            self.assertIn("why_this_request_matters", concise["rendering"]["collapsed_sections"])
            self.assertEqual(concise["rendering"]["limits"]["reference_memory_ids"], 3)
            self.assertEqual(diagnostics["rendering"]["limits"]["reference_memory_ids"], 8)
            self.assertEqual(
                concise["what_you_can_check_next"]["_meta"]["collapsed"],
                False,
            )
            self.assertTrue(
                len(concise["reference_memory_ids"]) <= len(diagnostics["reference_memory_ids"])
            )
            self.assertNotIn("secret-0", json.dumps(diagnostics, ensure_ascii=False))

    def test_interaction_affordances_cover_task_history_and_governance(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            write_memory_record(
                base,
                build_memory_record(
                    memory_type="request",
                    memory_id="request-affordance",
                    context_summary={
                        "workspace": {"cwd": tmpdir, "source": "terminal", "request_id": "req-aff"},
                        "request": {"action": "delete", "resource_type": "file", "target": "notes.txt"},
                    },
                    lineage={"request_id": "req-aff"},
                    payload={"execution_summary": {"status": "blocked", "outcome": "blocked"}},
                ),
            )
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-aff", metadata={}),
                request_id="req-aff-current",
                structured_request=SimpleNamespace(
                    action="delete",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=False,
            )
            related_memory = build_compact_memory_view(base, request_id="req-aff-current")
            post_execution = build_post_execution_memory_summary(
                context.to_dict(),
                related_memory=related_memory,
                execution_summary={"status": "executed", "outcome": "success", "task_ids": ["task-aff"]},
                task_id="task-aff",
            )
            follow_up = build_follow_up_references(
                context.to_dict(),
                post_execution_memory_summary=post_execution,
                related_memory=related_memory,
                task_detail={"task_id": "task-aff", "undoable": True, "can_redo": True, "can_replay": True},
                governance={"approval_state": "policy_blocked", "protected_constraints_hit": True},
                recovery={"available_actions": [{"action": "undo"}], "restore_available": True},
                task_id="task-aff",
            )
            affordances = build_interaction_affordances(
                context.to_dict(),
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary=post_execution,
                follow_up_references=follow_up,
                policy_signals=context.to_dict()["policy_signals"],
                governance={"approval_state": "policy_blocked", "protected_constraints_hit": True},
                recovery={"available_actions": [{"action": "undo"}], "restore_available": True},
                task_detail={"task_id": "task-aff", "undoable": True, "can_redo": True, "can_replay": True},
                task_id="task-aff",
            )

            self.assertEqual(affordances["status"], "ready")
            types = {item["affordance_type"] for item in affordances["items"]}
            self.assertIn("show_task_detail", types)
            self.assertIn("undo_candidate", types)
            self.assertIn("redo_candidate", types)
            self.assertIn("replay_candidate", types)
            self.assertIn("review_governance_item", types)
            for item in affordances["items"]:
                self.assertTrue(item["reason"])
            self.assertNotIn("payload", json.dumps(affordances, ensure_ascii=False))

    def test_interaction_affordances_have_stable_empty_state(self) -> None:
        affordances = build_interaction_affordances({})
        self.assertEqual(affordances["status"], "empty")
        self.assertEqual(affordances["items"], [])

    def test_command_templates_are_deterministic_and_compact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-cmd", metadata={}),
                request_id="req-cmd",
                structured_request=SimpleNamespace(
                    action="delete",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=False,
            )
            follow_up = build_follow_up_references(
                context.to_dict(),
                post_execution_memory_summary={
                    "status": "ready",
                    "recent_lineage": {
                        "related_task_id": "task-123",
                        "history_reference": {"task_id": "task-122"},
                    },
                    "recent_orchestration_or_delivery": {
                        "recent_orchestration_ref": {"run_id": "run-9"},
                    },
                },
                task_detail={"task_id": "task-123", "undoable": True, "can_redo": True, "can_replay": True},
                governance={"approval_state": "policy_blocked", "protected_constraints_hit": True},
                recovery={"available_actions": [{"action": "undo"}], "restore_available": True},
                task_id="task-123",
                run_id="run-9",
            )
            affordances = build_interaction_affordances(
                context.to_dict(),
                follow_up_references=follow_up,
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary={"status": "ready"},
                policy_signals=context.to_dict()["policy_signals"],
                governance={"approval_state": "policy_blocked", "protected_constraints_hit": True},
                recovery={"available_actions": [{"action": "undo"}], "restore_available": True},
                task_detail={"task_id": "task-123", "undoable": True, "can_redo": True, "can_replay": True},
                orchestration_run={"run_id": "run-9", "delivery": {"status": "awaiting_receipt"}},
                task_id="task-123",
                run_id="run-9",
            )
            templates = build_command_templates(
                context.to_dict(),
                interaction_affordances=affordances,
                follow_up_references=follow_up,
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary={"status": "ready"},
                policy_signals=context.to_dict()["policy_signals"],
                governance={"approval_state": "policy_blocked", "protected_constraints_hit": True},
                recovery={"available_actions": [{"action": "undo"}], "restore_available": True},
                task_detail={"task_id": "task-123", "undoable": True, "can_redo": True, "can_replay": True},
                orchestration_run={"run_id": "run-9", "delivery": {"status": "awaiting_receipt"}},
                task_id="task-123",
                run_id="run-9",
            )

            self.assertEqual(templates["status"], "ready")
            template_types = {item["template_type"] for item in templates["items"]}
            self.assertIn("show_task_detail", template_types)
            self.assertIn("undo_task", template_types)
            self.assertIn("redo_task", template_types)
            self.assertIn("replay_task", template_types)
            self.assertIn("show_orchestration_detail", template_types)
            self.assertIn("confirm_orchestration_receipt", template_types)
            self.assertIn("show_governance_dashboard", template_types)
            self.assertIn("show_recovery_center", template_types)
            for item in templates["items"]:
                self.assertTrue(item["command_text"])
                self.assertTrue(item["natural_language_form"])
                self.assertTrue(item["reason"])
            self.assertNotIn("payload", json.dumps(templates, ensure_ascii=False))
            self.assertNotIn("secret", json.dumps(templates, ensure_ascii=False))

    def test_command_templates_have_stable_empty_state(self) -> None:
        templates = build_command_templates({})
        self.assertEqual(templates["status"], "empty")
        self.assertEqual(templates["items"], [])

    def test_session_continuity_and_shell_handoff_are_compact_and_stable(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            context = build_runtime_context(
                agent_input=SimpleNamespace(cwd=tmpdir, source="terminal", session_id="sess-shell", metadata={}),
                request_id="req-shell",
                structured_request=SimpleNamespace(
                    action="delete",
                    resource_type="file",
                    flow_type=None,
                    target="notes.txt",
                ),
                policy=None,
                execute_requested=True,
                effective_execute=True,
                force=False,
                approve_risky=False,
            )
            follow_up = {
                "status": "ready",
                "related_task_id": "task-1",
                "undo_candidate_task_id": "task-1",
                "related_orchestration_run_id": "run-1",
                "related_recovery_entry": {"entry_id": "task:task-1"},
                "related_governance_review_ref": {"entry_id": "task:task-1"},
            }
            command_templates = {
                "status": "ready",
                "items": [
                    {
                        "template_type": "undo_task",
                        "label": "Undo task",
                        "command_text": "undo task task-1",
                        "natural_language_form": "Undo task task-1",
                        "target_id": "task-1",
                        "requires_confirmation": True,
                        "safe_preview_first": True,
                        "reason": "undoable_task_history_is_available",
                    }
                ],
            }
            session_continuity = build_session_continuity(
                context.to_dict(),
                follow_up_references=follow_up,
                command_templates=command_templates,
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary={"status": "ready"},
                policy_signals=context.to_dict()["policy_signals"],
                governance={"approval_state": "policy_blocked"},
                recovery={"restore_available": True, "queue": "recovery_center"},
                task_detail={"task_id": "task-1"},
                orchestration_run={"run_id": "run-1"},
                task_id="task-1",
                run_id="run-1",
            )
            user_response = build_user_response_context(
                context.to_dict(),
                pre_execution_context=context.to_dict()["pre_execution_context"],
                post_execution_memory_summary={"status": "ready"},
                follow_up_references=follow_up,
                planner_hints=context.to_dict()["planner_hints"],
                policy_signals=context.to_dict()["policy_signals"],
            )
            handoff = build_shell_handoff_contract(
                primary_result=build_shell_primary_result(
                    {
                        "status": "executed",
                        "outcome": "success",
                        "message": "Deleted notes.txt",
                    },
                    context_summary=context.to_dict(),
                    task_id="task-1",
                    run_id="run-1",
                ),
                user_response_context=user_response,
                interaction_affordances={"status": "empty", "items": []},
                command_templates=command_templates,
                session_continuity=session_continuity,
            )

            self.assertEqual(session_continuity["status"], "ready")
            self.assertEqual(session_continuity["focus"]["task_id"], "task-1")
            self.assertEqual(session_continuity["active_handoff"]["status"], "ready")
            self.assertEqual(session_continuity["carry_forward_command_templates"]["count"], 1)
            self.assertNotIn("payload", json.dumps(session_continuity, ensure_ascii=False))
            self.assertEqual(handoff["status"], "ready")
            self.assertEqual(handoff["mode"], "handoff")
            self.assertIn("primary_result", handoff["required_fields"])
            self.assertEqual(handoff["primary_result"]["status"], "executed")
            self.assertEqual(handoff["primary_result"]["task_id"], "task-1")
            self.assertIn("session_continuity", handoff["required_fields"])
            self.assertEqual(handoff["command_templates"]["items"][0]["template_type"], "undo_task")
            self.assertNotIn("secret", json.dumps(handoff, ensure_ascii=False))

    def test_session_continuity_and_shell_handoff_have_empty_state(self) -> None:
        continuity = build_session_continuity({})
        handoff = build_shell_handoff_contract()
        self.assertEqual(continuity["status"], "empty")
        self.assertEqual(handoff["status"], "empty")
