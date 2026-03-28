import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from folder_agent.governance import GovernanceBudgets, GovernanceConfig
from folder_agent.intents import AgentIntent
from folder_agent.planner import PlanStep, PlannerOutput, build_plan
from folder_agent.policy import evaluate_plan
from folder_agent.structured_request import normalize_intent_to_structured_request
from folder_core.operations import create_file, create_folder


class PolicyTests(unittest.TestCase):
    def _request(self, intent: AgentIntent):
        return normalize_intent_to_structured_request(intent)

    def test_delete_plan_requires_confirmation(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="folder",
            target="Demo",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=True)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)
        self.assertIn("explicit approval", decision.reasons[0])
        self.assertEqual(decision.confirmation["decision"], "confirmable")
        self.assertIn("why_risky", decision.confirmation)
        self.assertIn("budget_usage", decision.confirmation)
        self.assertIn("impact_preview", decision.confirmation)
        self.assertEqual(decision.confirmation["collaboration"]["handoff"]["queue"], "awaiting_confirmation")
        self.assertEqual(
            decision.confirmation["collaboration"]["delivery"]["primary_channel"],
            decision.confirmation["collaboration"]["handoff"]["primary_channel"],
        )
        self.assertIn(
            "workspace_owner",
            decision.confirmation["collaboration"]["permissions"]["confirm_roles"],
        )
        self.assertTrue(decision.confirmation["collaboration"]["sharing"]["can_reference"])

    def test_policy_confirmation_exposes_preview_target_scope(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.txt")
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

            decision = evaluate_plan(plan, approve_risky=False)

            self.assertTrue(decision.requires_confirmation)
            self.assertEqual(decision.confirmation["impact_preview"]["preview_target_count"], 2)
            self.assertEqual(decision.confirmation["impact_preview"]["selection_source"], "bound_search_results")
            self.assertEqual(
                decision.confirmation["impact_preview"]["preview_targets"],
                ["notes.txt", "report.txt"],
            )

    def test_high_risk_dry_run_is_allowed_for_preview(self) -> None:
        intent = AgentIntent(
            action="move",
            resource_type="folder",
            target="src",
            new_target="archive",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=False, force=False)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "allow")
        self.assertTrue(decision.requires_confirmation)

    def test_policy_decision_is_unchanged_when_plan_carries_planner_hints(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="folder",
            target="Demo",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(
            request=self._request(intent),
            cwd=".",
            execute=True,
            force=False,
            planner_hints={
                "status": "ready",
                "recent_similar_request_count": 2,
                "reference_memory_ids": ["request-req-1"],
                "warnings": ["recent_related_task_not_successful"],
            },
        )

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)
        self.assertEqual(plan.planner_hints["status"], "ready")

    def test_policy_can_expose_memory_aware_signals_without_changing_decision_semantics(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="file",
            target="notes.txt",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(
            request=self._request(intent),
            cwd=".",
            execute=True,
            force=False,
        )

        decision = evaluate_plan(
            plan,
            approve_risky=False,
            context_summary={
                "workspace": {"request_id": "req-1", "source": "terminal"},
                "request": {"action": "delete", "resource_type": "file", "target": "notes.txt"},
                "policy_signals": {
                    "status": "ready",
                    "recent_failure_count": 2,
                    "recent_blocked_count": 1,
                    "recent_compensation_count": 1,
                    "recent_confirmation_required_count": 1,
                    "recent_delivery_instability_count": 1,
                    "repeated_target_operation_count": 3,
                    "reference_memory_ids": ["request-req-1", "task-task-1"],
                    "warnings": [
                        "recent_failure_pattern_detected",
                        "recent_repeated_target_operation_detected",
                    ],
                },
            },
        )

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)
        self.assertEqual(decision.policy_signals["recent_failure_count"], 2)
        self.assertEqual(decision.policy_signals["recent_blocked_count"], 1)
        self.assertTrue(decision.signal_usage["consumed"])
        self.assertIn("policy_signal_background", decision.confirmation)
        self.assertIn("pre_execution_context", decision.confirmation)
        self.assertEqual(decision.confirmation["pre_execution_context"]["status"], "ready")
        self.assertGreaterEqual(
            decision.confirmation["pre_execution_context"]["recent_related_history"]["blocked_count"],
            1,
        )
        self.assertTrue(decision.confirmation["governance_attention"]["required"])
        self.assertIn("pre_execution_context", decision.confirmation["governance_attention"])
        self.assertIn(
            "Recent related failures were observed for similar work.",
            decision.confirmation["review_notes"],
        )
        self.assertIn(
            "Recent related operations were policy-blocked.",
            decision.confirmation["review_notes"],
        )
        self.assertIn(
            "Recent similar work required confirmation before execution.",
            decision.confirmation["review_notes"],
        )

    def test_unknown_resource_plan_is_marked_unsupported_before_execution(self) -> None:
        plan = PlannerOutput(
            plan_version="1.0",
            planner_source="generic_intent_planner_v1",
            action="create",
            resource_type="symlink",
            steps=[
                PlanStep(
                    step_id="step-1",
                    action="create",
                    resource_type="symlink",
                    arguments={
                        "base": ".",
                        "target": "notes.link",
                        "new_target": None,
                        "filters": {},
                        "batch_action": None,
                        "batch_targets": [],
                        "content": None,
                        "edit_mode": None,
                        "force": False,
                        "dry_run": False,
                    },
                    risk_level="low",
                    requires_confirmation=False,
                    summary="create symlink notes.link",
                )
            ],
            summary="create symlink",
        )

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "unsupported")
        self.assertIn("not supported", decision.reasons[0])

    def test_empty_steps_are_blocked(self) -> None:
        plan = PlannerOutput(
            plan_version="1.0",
            planner_source="generic_intent_planner_v1",
            action="create",
            resource_type="folder",
            steps=[],
            summary="empty",
        )

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "block")
        self.assertIn("did not include any executable steps", decision.reasons[0])

    def test_edit_plan_requires_confirmation(self) -> None:
        intent = AgentIntent(
            action="edit",
            resource_type="file",
            target="notes.txt",
            content="hello",
            edit_mode="write",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_edit_plan_for_folder_resource_is_unsupported(self) -> None:
        plan = PlannerOutput(
            plan_version="1.0",
            planner_source="generic_intent_planner_v1",
            action="edit",
            resource_type="folder",
            steps=[
                PlanStep(
                    step_id="step-1",
                    action="edit",
                    resource_type="folder",
                    arguments={
                        "base": ".",
                        "target": "demo",
                        "new_target": None,
                        "filters": {},
                        "batch_action": None,
                        "batch_targets": [],
                        "content": "hello",
                        "edit_mode": "write",
                        "force": False,
                        "dry_run": False,
                    },
                    risk_level="high",
                    requires_confirmation=True,
                    summary="edit folder demo",
                )
            ],
            risk_level="high",
            requires_confirmation=True,
            dry_run=False,
            summary="edit folder demo",
        )

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "unsupported")

    def test_undo_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="undo",
            resource_type="task",
            target="last",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)
        self.assertEqual(decision.confirmation["collaboration"]["handoff"]["queue"], "recovery_ready")
        self.assertEqual(
            decision.confirmation["collaboration"]["delivery"]["primary_channel"],
            "recovery_center",
        )
        self.assertIn(
            "workspace_operator",
            decision.confirmation["collaboration"]["permissions"]["recover_roles"],
        )

    def test_recent_task_listing_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="list",
            resource_type="task",
            target="recent_all",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)

    def test_explicit_task_id_undo_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="undo",
            resource_type="task",
            target="batch-write-task",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)

    def test_explicit_task_id_detail_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="show",
            resource_type="task",
            target="batch-write-task",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)

    def test_health_diagnostic_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="health",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)

    def test_redo_preview_plan_is_allowed_without_confirmation(self) -> None:
        intent = AgentIntent(
            action="redo",
            resource_type="task",
            target="last_undone",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=False, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertTrue(decision.requires_confirmation)

    def test_replay_execute_plan_requires_explicit_confirmation(self) -> None:
        intent = AgentIntent(
            action="replay",
            resource_type="task",
            target="create-task-1",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_policy_can_derive_approve_risky_from_context_summary(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="folder",
            target="Demo",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(
            plan,
            context_summary={
                "workspace": {
                    "cwd": ".",
                    "source": "terminal",
                    "request_id": "req-delete",
                },
                "request": {
                    "action": "delete",
                    "resource_type": "folder",
                    "target": "Demo",
                    "execute_requested": True,
                    "effective_execute": True,
                    "approve_risky": True,
                },
            },
        )

        self.assertEqual(decision.decision, "allow")
        self.assertTrue(decision.requires_confirmation)

    def test_governance_blocks_base_outside_allowed_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir, tempfile.TemporaryDirectory() as otherdir:
            intent = AgentIntent(
                action="create",
                resource_type="file",
                target="notes.txt",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(request=self._request(intent), cwd=tmpdir, execute=True, force=False)

            decision = evaluate_plan(
                plan,
                approve_risky=True,
                governance_config=GovernanceConfig(allowed_roots=[otherdir]),
            )

            self.assertEqual(decision.decision, "block")
            self.assertEqual(decision.policy_profile, "balanced")
            self.assertEqual(decision.effective_risk_level, "critical")
            self.assertIn("allowed workspace roots", decision.reasons[0])
            self.assertTrue(decision.confirmation["blocked"])

    def test_governance_blocks_protected_hidden_target(self) -> None:
        intent = AgentIntent(
            action="create",
            resource_type="file",
            target=".env",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertEqual(decision.effective_risk_level, "critical")
        self.assertIn(".env", decision.protected_path_hits)
        self.assertIn("protected paths", decision.reasons[0].lower())

    def test_strict_profile_requires_confirmation_for_medium_risk(self) -> None:
        intent = AgentIntent(
            action="copy",
            resource_type="file",
            target="notes.txt",
            new_target="copy.txt",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        decision = evaluate_plan(
            plan,
            approve_risky=False,
            governance_config=GovernanceConfig(
                profile="strict",
                require_confirmation_for_medium=True,
                budgets=GovernanceBudgets(
                    max_batch_item_count=10,
                    max_touched_entries=10,
                    max_subtree_depth=4,
                ),
            ),
        )

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)
        self.assertEqual(decision.effective_risk_level, "medium")
        self.assertEqual(decision.policy_profile, "strict")
        self.assertEqual(decision.confirmation["decision"], "confirmable")

    def test_governance_blocks_folder_subtree_depth_over_budget(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "root")
            (base / "root" / "a" / "b").mkdir(parents=True)
            intent = AgentIntent(
                action="delete",
                resource_type="folder",
                target="root",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(request=self._request(intent), cwd=tmpdir, execute=True, force=True)

            decision = evaluate_plan(
                plan,
                approve_risky=True,
                governance_config=GovernanceConfig(
                    budgets=GovernanceBudgets(
                        max_batch_item_count=20,
                        max_touched_entries=25,
                        max_subtree_depth=1,
                    ),
                ),
            )

            self.assertEqual(decision.decision, "block")
            self.assertGreater(decision.budget_usage["observed_subtree_depth"], 1)
            self.assertEqual(decision.confirmation["budget_usage"]["max_subtree_depth"], 1)

    def test_policy_blocks_empty_task_id_undo_plan(self) -> None:
        plan = PlannerOutput(
            plan_version="1.0",
            planner_source="generic_intent_planner_v1",
            action="undo",
            resource_type="task",
            steps=[
                PlanStep(
                    step_id="step-1",
                    action="undo",
                    resource_type="task",
                    arguments={
                        "base": ".",
                        "target": "",
                        "new_target": None,
                        "filters": {},
                        "batch_action": None,
                        "batch_targets": [],
                        "rename_template": None,
                        "content": None,
                        "edit_mode": None,
                        "force": False,
                        "dry_run": False,
                    },
                    risk_level="medium",
                    requires_confirmation=False,
                    summary="undo task",
                )
            ],
            risk_level="medium",
            requires_confirmation=False,
            dry_run=False,
            summary="undo task",
        )

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "block")
        self.assertIn("non-empty task_id", decision.reasons[0])

    def test_batch_delete_requires_confirmation(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="delete",
            batch_targets=["notes.txt"],
            confidence=0.85,
            reason="understood",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "notes.txt")
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_policy_blocks_empty_target_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "archive")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="move",
                filters={"suffix": "csv"},
                new_target="archive",
                confidence=0.8,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("empty target list", decision.reasons[0])

    def test_batch_policy_blocks_duplicate_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="delete",
                batch_targets=["notes.txt", "notes.txt"],
                confidence=0.8,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("duplicates", decision.reasons[0])

    def test_batch_edit_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt"],
                content=" world",
                edit_mode="append",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_replace_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt"],
                content="hello",
                edit_mode="replace",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_write_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt"],
                content="hello",
                edit_mode="write",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_replace_blocks_bound_search_selection_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="hello",
                        edit_mode="replace",
                        confidence=0.85,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            tampered_step = replace(
                plan.steps[0],
                arguments={
                    **plan.steps[0].arguments,
                    "selection_source": "bound_search_results",
                },
            )
            plan = PlannerOutput(
                plan_version=plan.plan_version,
                planner_source=plan.planner_source,
                action=plan.action,
                resource_type=plan.resource_type,
                steps=[tampered_step],
                risk_level=plan.risk_level,
                requires_confirmation=plan.requires_confirmation,
                dry_run=plan.dry_run,
                summary=plan.summary,
                is_multi_step=plan.is_multi_step,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("explicit target lists", decision.reasons[0])

    def test_batch_write_blocks_bound_search_selection_source(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt", "b.txt"],
                        content="hello",
                        edit_mode="write",
                        confidence=0.85,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            tampered_step = replace(
                plan.steps[0],
                arguments={
                    **plan.steps[0].arguments,
                    "selection_source": "bound_search_results",
                },
            )
            plan = PlannerOutput(
                plan_version=plan.plan_version,
                planner_source=plan.planner_source,
                action=plan.action,
                resource_type=plan.resource_type,
                steps=[tampered_step],
                risk_level=plan.risk_level,
                requires_confirmation=plan.requires_confirmation,
                dry_run=plan.dry_run,
                summary=plan.summary,
                is_multi_step=plan.is_multi_step,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("explicit target lists", decision.reasons[0])

    def test_batch_edit_blocks_missing_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt"],
                        content=" world",
                        edit_mode="append",
                        confidence=0.85,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            tampered_step = replace(
                plan.steps[0],
                arguments={
                    **plan.steps[0].arguments,
                    "content": "",
                },
            )
            plan = PlannerOutput(
                plan_version=plan.plan_version,
                planner_source=plan.planner_source,
                action=plan.action,
                resource_type=plan.resource_type,
                steps=[tampered_step],
                risk_level=plan.risk_level,
                requires_confirmation=plan.requires_confirmation,
                dry_run=plan.dry_run,
                summary=plan.summary,
                is_multi_step=plan.is_multi_step,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("non-empty content", decision.reasons[0])

    def test_batch_edit_blocks_unsupported_edit_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="edit",
                        batch_targets=["a.txt"],
                        content=" world",
                        edit_mode="append",
                        confidence=0.85,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            tampered_step = replace(
                plan.steps[0],
                arguments={
                    **plan.steps[0].arguments,
                    "edit_mode": "explode",
                },
            )
            plan = PlannerOutput(
                plan_version=plan.plan_version,
                planner_source=plan.planner_source,
                action=plan.action,
                resource_type=plan.resource_type,
                steps=[tampered_step],
                risk_level=plan.risk_level,
                requires_confirmation=plan.requires_confirmation,
                dry_run=plan.dry_run,
                summary=plan.summary,
                is_multi_step=plan.is_multi_step,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("edit_mode=append, edit_mode=replace, or edit_mode=write", decision.reasons[0])

    def test_batch_edit_blocks_non_file_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["demo"],
                content=" world",
                edit_mode="append",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("not a file", decision.reasons[0])

    def test_batch_policy_blocks_when_target_count_exceeds_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="delete",
                batch_targets=[f"file-{index}.txt" for index in range(21)],
                confidence=0.8,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("limit", decision.reasons[0])

    def test_batch_policy_blocks_folder_move_into_itself(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            intent = AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="move",
                batch_targets=["src"],
                new_target="src",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("Cannot move a folder into itself", decision.reasons[0])

    def test_batch_copy_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="copy",
                batch_targets=["notes.txt"],
                new_target="archive",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_create_requires_confirmation(self) -> None:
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
            cwd=".",
            execute=True,
            force=False,
        )

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_create_blocks_existing_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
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

        self.assertEqual(decision.decision, "block")
        self.assertIn("already exists", decision.reasons[0])

    def test_batch_copy_policy_blocks_missing_destination_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="copy",
                batch_targets=["notes.txt"],
                new_target="archive",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("destination folder not found", decision.reasons[0])

    def test_batch_copy_policy_blocks_destination_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "notes.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="copy",
                batch_targets=["notes.txt"],
                new_target="archive",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("already exists", decision.reasons[0])

    def test_batch_copy_policy_blocks_folder_copy_into_descendant(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "src")
            create_folder(base / "src", "child")
            intent = AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="copy",
                batch_targets=["src"],
                new_target="src",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("Cannot copy a folder into itself", decision.reasons[0])

    def test_batch_rename_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt"],
                rename_template="doc-{n}.txt",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_batch_rename_policy_blocks_missing_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_file(Path(tmpdir), "a.txt")
            plan = build_plan(
                request=self._request(
                    AgentIntent(
                        action="batch",
                        resource_type="file",
                        batch_action="rename",
                        batch_targets=["a.txt"],
                        rename_template="doc-{n}.txt",
                        confidence=0.8,
                        reason="understood",
                    )
                ),
                cwd=tmpdir,
                execute=True,
                force=False,
            )
            tampered_step = replace(
                plan.steps[0],
                arguments={
                    **plan.steps[0].arguments,
                    "rename_template": None,
                },
            )
            plan = PlannerOutput(
                plan_version=plan.plan_version,
                planner_source=plan.planner_source,
                action=plan.action,
                resource_type=plan.resource_type,
                flow_type=plan.flow_type,
                steps=[tampered_step],
                risk_level=plan.risk_level,
                requires_confirmation=plan.requires_confirmation,
                dry_run=plan.dry_run,
                summary=plan.summary,
                is_multi_step=plan.is_multi_step,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("rename_template", decision.reasons[0])

    def test_batch_rename_policy_blocks_existing_name_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            create_file(base, "b.txt")
            create_file(base, "doc-1.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt", "b.txt"],
                rename_template="doc-{n}.txt",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("already exists", decision.reasons[0])

    def test_batch_rename_policy_blocks_path_like_generated_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "a.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt"],
                rename_template="nested/doc-{n}.txt",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("single entry name", decision.reasons[0])

    def test_batch_policy_blocks_internal_runtime_target(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            intent = AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="delete",
                batch_targets=[".folder_agent_runtime"],
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("internal agent runtime", decision.reasons[0])

    def test_batch_policy_blocks_internal_runtime_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="move",
                batch_targets=["report.txt"],
                new_target=".folder_agent_runtime",
                confidence=0.85,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("internal agent runtime", decision.reasons[0])

    def test_multi_step_flow_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_folder(base, "archive")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_move",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_policy_allows_empty_search_preview(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_move",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "allow")

    def test_multi_step_search_then_copy_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_folder(base, "archive")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_search_then_copy_blocks_internal_runtime_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target=".folder_agent_runtime",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("internal agent runtime", decision.reasons[0])

    def test_multi_step_search_then_copy_blocks_destination_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_folder(base, "archive")
            create_file(base / "archive", "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("already exists", decision.reasons[0])

    def test_multi_step_search_then_copy_blocks_folder_self_copy(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="folder",
                filters={"name_contains": "demo"},
                new_target="demo",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("Cannot copy a folder into itself", decision.reasons[0])

    def test_multi_step_search_then_copy_blocks_bad_binding(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_copy",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    new_target="archive",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            targets_from="wrong_binding",
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("bind search output", decision.reasons[0])

    def test_multi_step_search_then_rename_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_rename",
                resource_type="file",
                filters={"suffix": "txt"},
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_search_then_rename_blocks_missing_template(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_rename",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    rename_template="doc-{n}.txt",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "rename_template": None,
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("rename_template", decision.reasons[0])

    def test_multi_step_search_then_rename_blocks_existing_name_collision(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "seed-a.txt")
            create_file(base, "seed-b.txt")
            create_file(base, "doc-1.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_rename",
                resource_type="file",
                filters={"name_contains": "seed"},
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("already exists", decision.reasons[0])

    def test_multi_step_search_then_edit_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_edit",
                resource_type="file",
                filters={"name_contains": "report"},
                content="!",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_search_then_edit_blocks_missing_content(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_edit",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    content="!",
                    edit_mode="append",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "content": "",
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("non-empty append content", decision.reasons[0])

    def test_multi_step_search_then_edit_blocks_non_append_mode(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_edit",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    content="!",
                    edit_mode="append",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "edit_mode": "write",
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("edit_mode=append", decision.reasons[0])

    def test_multi_step_search_then_edit_replace_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_edit_replace",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_search_then_edit_replace_blocks_non_replace_mode(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_edit_replace",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    content="hello",
                    edit_mode="replace",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "edit_mode": "append",
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("edit_mode=replace", decision.reasons[0])

    def test_multi_step_search_then_edit_write_requires_confirmation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_edit_write",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )
            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_multi_step_search_then_edit_write_blocks_non_write_mode(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                    action="flow",
                    flow_type="search_then_edit_write",
                    resource_type="file",
                    filters={"suffix": "txt"},
                    content="hello",
                    edit_mode="write",
                    confidence=0.8,
                    reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "edit_mode": "append",
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("edit_mode=write", decision.reasons[0])

    def test_multi_step_delete_policy_requires_trash_mode(self) -> None:
        plan = build_plan(
            request=self._request(
                AgentIntent(
                action="flow",
                flow_type="search_then_delete",
                resource_type="file",
                filters={"suffix": "txt"},
                confidence=0.8,
                reason="understood",
                )
            ),
            cwd=".",
            execute=True,
            force=False,
        )
        tampered_batch_step = replace(
            plan.steps[1],
            arguments={
                **plan.steps[1].arguments,
                "delete_mode": "",
            },
        )
        plan = PlannerOutput(
            plan_version=plan.plan_version,
            planner_source=plan.planner_source,
            action=plan.action,
            resource_type=plan.resource_type,
            flow_type=plan.flow_type,
            steps=[plan.steps[0], tampered_batch_step],
            risk_level=plan.risk_level,
            requires_confirmation=plan.requires_confirmation,
            dry_run=plan.dry_run,
            summary=plan.summary,
            is_multi_step=plan.is_multi_step,
        )

        decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("trash-backed", decision.reasons[0])


if __name__ == "__main__":
    unittest.main()
