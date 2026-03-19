import unittest
import tempfile
from dataclasses import replace
from pathlib import Path

from folder_agent.intents import AgentIntent
from folder_agent.planner import PlannerOutput, build_plan
from folder_agent.policy import evaluate_plan
from folder_core.operations import create_file, create_folder


class PolicyTests(unittest.TestCase):
    def test_delete_plan_requires_confirmation(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="folder",
            target="Demo",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(intent=intent, cwd=".", execute=True, force=True)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)
        self.assertIn("explicit approval", decision.reasons[0])

    def test_high_risk_dry_run_is_allowed_for_preview(self) -> None:
        intent = AgentIntent(
            action="move",
            resource_type="folder",
            target="src",
            new_target="archive",
            confidence=0.9,
            reason="understood",
        )
        plan = build_plan(intent=intent, cwd=".", execute=False, force=False)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "allow")
        self.assertTrue(decision.requires_confirmation)

    def test_unknown_resource_plan_is_marked_unsupported_before_execution(self) -> None:
        intent = AgentIntent(
            action="create",
            resource_type="symlink",
            target="notes.link",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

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
        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan, approve_risky=False)

        self.assertEqual(decision.decision, "block")
        self.assertTrue(decision.requires_confirmation)

    def test_edit_plan_for_folder_resource_is_unsupported(self) -> None:
        intent = AgentIntent(
            action="edit",
            resource_type="folder",
            target="demo",
            content="hello",
            edit_mode="write",
            confidence=0.8,
            reason="understood",
        )
        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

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
        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

        decision = evaluate_plan(plan)

        self.assertEqual(decision.decision, "allow")
        self.assertFalse(decision.requires_confirmation)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("duplicates", decision.reasons[0])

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "block")
        self.assertIn("Cannot move a folder into itself", decision.reasons[0])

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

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
            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

            decision = evaluate_plan(plan, approve_risky=True)

        self.assertEqual(decision.decision, "allow")

    def test_multi_step_delete_policy_requires_trash_mode(self) -> None:
        plan = build_plan(
            intent=AgentIntent(
                action="flow",
                flow_type="search_then_delete",
                resource_type="file",
                filters={"suffix": "txt"},
                confidence=0.8,
                reason="understood",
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
