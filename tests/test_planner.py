import unittest
import tempfile
from pathlib import Path

from folder_agent.intents import AgentIntent
from folder_agent.planner import build_plan
from folder_core.operations import create_file, create_folder


class PlannerTests(unittest.TestCase):
    def test_generates_single_step_plan_from_understanding_result(self) -> None:
        intent = AgentIntent(
            action="create",
            resource_type="folder",
            target="Demo",
            confidence=0.91,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=False, force=False)

        self.assertEqual(plan.action, "create")
        self.assertEqual(plan.resource_type, "folder")
        self.assertEqual(len(plan.steps), 1)
        self.assertEqual(plan.steps[0].action, "create")
        self.assertEqual(plan.steps[0].arguments["target"], "Demo")
        self.assertFalse(plan.is_multi_step)

    def test_high_risk_action_requires_confirmation(self) -> None:
        intent = AgentIntent(
            action="delete",
            resource_type="folder",
            target="Demo",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=True, force=True)

        self.assertEqual(plan.risk_level, "high")
        self.assertTrue(plan.requires_confirmation)
        self.assertTrue(plan.steps[0].requires_confirmation)

    def test_planner_output_is_provider_agnostic(self) -> None:
        intent = AgentIntent(
            action="show",
            resource_type="folder",
            target="Demo",
            confidence=0.8,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=False, force=False)

        self.assertEqual(plan.planner_source, "generic_intent_planner_v1")
        self.assertFalse(hasattr(plan, "provider"))
        self.assertFalse(hasattr(plan.steps[0], "provider"))

    def test_search_plan_keeps_structured_filters_in_arguments(self) -> None:
        intent = AgentIntent(
            action="search",
            resource_type="file",
            target="txt",
            filters={"suffix": "txt"},
            confidence=0.84,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "search")
        self.assertEqual(plan.risk_level, "low")
        self.assertEqual(plan.steps[0].arguments["filters"], {"suffix": "txt"})

    def test_edit_plan_keeps_content_and_mode_in_arguments(self) -> None:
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

        self.assertEqual(plan.risk_level, "high")
        self.assertTrue(plan.requires_confirmation)
        self.assertEqual(plan.steps[0].arguments["content"], "hello")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "write")

    def test_undo_plan_is_provider_agnostic_and_medium_risk(self) -> None:
        intent = AgentIntent(
            action="undo",
            resource_type="task",
            target="last",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "undo")
        self.assertEqual(plan.risk_level, "medium")
        self.assertFalse(plan.requires_confirmation)

    def test_batch_plan_keeps_explicit_target_list(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="delete",
            batch_targets=["notes.txt", "archive.txt"],
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(intent=intent, cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.risk_level, "high")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "delete")
        self.assertEqual(
            plan.steps[0].arguments["target_list"],
            ["notes.txt", "archive.txt"],
        )
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

    def test_batch_plan_materializes_search_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            create_folder(base, "archive")

            intent = AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="move",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )

            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

            self.assertEqual(plan.steps[0].arguments["target_list"], ["report.txt"])
            self.assertEqual(
                plan.steps[0].arguments["selection_source"],
                "materialized_filters",
            )
            self.assertEqual(plan.steps[0].arguments["destination"], "archive")

    def test_multi_step_search_then_move_plan_binds_search_output(self) -> None:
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

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_move")
            self.assertEqual(len(plan.steps), 2)
            self.assertEqual(plan.steps[0].action, "search")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].action, "batch")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "move")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["report.txt"])

    def test_multi_step_search_then_delete_plan_marks_trash_delete_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-archive")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_delete",
                resource_type="folder",
                filters={"name_contains": "demo"},
                confidence=0.9,
                reason="understood",
            )

            plan = build_plan(intent=intent, cwd=tmpdir, execute=True, force=False)

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.steps[1].arguments["batch_action"], "delete")
            self.assertEqual(plan.steps[1].arguments["delete_mode"], "trash")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["demo-archive"])


if __name__ == "__main__":
    unittest.main()
