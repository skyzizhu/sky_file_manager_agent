import unittest
import tempfile
from pathlib import Path

from folder_agent.intents import AgentIntent
from folder_agent.planner import build_plan, planner_output_from_payload
from folder_agent.structured_request import normalize_intent_to_structured_request
from folder_core.operations import create_file, create_folder


class PlannerTests(unittest.TestCase):
    def _request(self, intent: AgentIntent):
        return normalize_intent_to_structured_request(intent)

    def test_generates_single_step_plan_from_understanding_result(self) -> None:
        intent = AgentIntent(
            action="create",
            resource_type="folder",
            target="Demo",
            confidence=0.91,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=False, force=False)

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

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=True)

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

        plan = build_plan(request=self._request(intent), cwd=".", execute=False, force=False)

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

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "search")
        self.assertEqual(plan.risk_level, "low")
        self.assertEqual(plan.steps[0].arguments["filters"], {"suffix": "txt"})

    def test_search_plan_exposes_preview_target_sample(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "notes.txt")
            create_file(base, "report.txt")

            intent = AgentIntent(
                action="search",
                resource_type="file",
                filters={"suffix": "txt", "limit": "1"},
                confidence=0.84,
                reason="understood",
            )

            plan = build_plan(request=self._request(intent), cwd=tmpdir, execute=True, force=False)

            self.assertEqual(plan.steps[0].arguments["preview_target_count"], 1)
            self.assertEqual(plan.steps[0].arguments["preview_targets"], ["notes.txt"])
            self.assertTrue(plan.steps[0].arguments["search_metadata"]["truncated"])

    def test_planner_can_attach_memory_aware_hints_without_changing_core_semantics(self) -> None:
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
            planner_hints={
                "status": "ready",
                "recent_similar_request_count": 3,
                "recent_related_task": {
                    "memory_id": "task-task-1",
                    "task_id": "task-1",
                    "status": "failed",
                    "outcome": "execution_failed",
                },
                "reference_memory_ids": ["request-req-1", "task-task-1"],
                "warnings": ["recent_related_task_not_successful"],
            },
        )

        self.assertEqual(plan.action, "delete")
        self.assertEqual(plan.resource_type, "file")
        self.assertEqual(plan.risk_level, "high")
        self.assertTrue(plan.requires_confirmation)
        self.assertEqual(plan.steps[0].arguments["target"], "notes.txt")
        self.assertEqual(plan.planner_hints["recent_similar_request_count"], 3)
        self.assertIn("request-req-1", plan.planner_hints["reference_memory_ids"])

    def test_apply_template_materializes_to_regular_plan(self) -> None:
        intent = AgentIntent(
            action="apply",
            resource_type="template",
            target="archive_files_by_suffix",
            filters={"suffix": "txt"},
            new_target="archive",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.resource_type, "file")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "move")
        self.assertIn("template archive_files_by_suffix", plan.summary)

    def test_apply_recent_move_template_materializes_to_flow_plan(self) -> None:
        intent = AgentIntent(
            action="apply",
            resource_type="template",
            target="move_recent_files_to_folder",
            filters={"modified_within_days": "7", "suffix": "log"},
            new_target="archive",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "flow")
        self.assertEqual(plan.flow_type, "search_then_move")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "move")
        self.assertEqual(plan.steps[1].arguments["new_target"], "archive")

    def test_apply_rule_materializes_saved_rule_to_regular_plan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            create_folder(Path(tmpdir), "archive")
            from folder_agent.task_catalog import save_rule

            save_rule(
                Path(tmpdir),
                "archive_txt",
                '{"schema_version":"1.0","action":"flow","resource_type":"file","target":null,"new_target":"archive","filters":{"suffix":"txt"},"flow_type":"search_then_move","batch_action":"move","batch_targets":[],"rename_template":null,"content":null,"edit_mode":null}',
            )
            intent = AgentIntent(
                action="apply",
                resource_type="rule",
                target="archive_txt",
                confidence=0.9,
                reason="understood",
            )

            plan = build_plan(request=self._request(intent), cwd=tmpdir, execute=True, force=False)

            self.assertEqual(plan.action, "flow")
            self.assertEqual(plan.resource_type, "file")
            self.assertEqual(len(plan.steps), 2)
            self.assertIn("rule archive_txt", plan.summary)

    def test_apply_rule_can_override_saved_rule_filters_and_destination(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "archive")
            create_folder(base, "archive-md")
            create_file(base, "report.txt")
            create_file(base, "notes.md")
            from folder_agent.task_catalog import save_rule

            save_rule(
                base,
                "archive_txt",
                '{"schema_version":"1.0","action":"flow","resource_type":"file","target":null,"new_target":"archive","filters":{"suffix":"txt"},"flow_type":"search_then_move","batch_action":"move","batch_targets":[],"rename_template":null,"content":null,"edit_mode":null}',
            )
            intent = AgentIntent(
                action="apply",
                resource_type="rule",
                target="archive_txt",
                filters={"suffix": "md"},
                new_target="archive-md",
                confidence=0.9,
                reason="understood",
            )

            plan = build_plan(request=self._request(intent), cwd=tmpdir, execute=True, force=False)

            self.assertEqual(plan.action, "flow")
            self.assertEqual(plan.steps[0].arguments["filters"], {"suffix": "md"})
            self.assertEqual(plan.steps[1].arguments["new_target"], "archive-md")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["notes.md"])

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

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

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

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "undo")
        self.assertEqual(plan.risk_level, "medium")
        self.assertFalse(plan.requires_confirmation)

    def test_recent_task_listing_plan_is_low_risk_and_task_scoped(self) -> None:
        intent = AgentIntent(
            action="list",
            resource_type="task",
            target="recent_all",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "list")
        self.assertEqual(plan.resource_type, "task")
        self.assertEqual(plan.risk_level, "low")
        self.assertFalse(plan.requires_confirmation)
        self.assertEqual(plan.steps[0].arguments["target"], "recent_all")

    def test_explicit_task_id_undo_plan_preserves_target(self) -> None:
        intent = AgentIntent(
            action="undo",
            resource_type="task",
            target="batch-write-task",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "undo")
        self.assertEqual(plan.steps[0].arguments["target"], "batch-write-task")

    def test_redo_last_undone_plan_preserves_target(self) -> None:
        intent = AgentIntent(
            action="redo",
            resource_type="task",
            target="last_undone",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "redo")
        self.assertEqual(plan.risk_level, "high")
        self.assertTrue(plan.requires_confirmation)
        self.assertEqual(plan.steps[0].arguments["target"], "last_undone")

    def test_replay_plan_preserves_explicit_task_id(self) -> None:
        intent = AgentIntent(
            action="replay",
            resource_type="task",
            target="batch-write-task",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "replay")
        self.assertEqual(plan.steps[0].arguments["target"], "batch-write-task")

    def test_task_detail_plan_preserves_explicit_task_id(self) -> None:
        intent = AgentIntent(
            action="show",
            resource_type="task",
            target="batch-write-task",
            confidence=0.85,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "show")
        self.assertEqual(plan.resource_type, "task")
        self.assertEqual(plan.steps[0].arguments["target"], "batch-write-task")

    def test_batch_plan_keeps_explicit_target_list(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="delete",
            batch_targets=["notes.txt", "archive.txt"],
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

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

            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            self.assertEqual(plan.steps[0].arguments["target_list"], ["report.txt"])
            self.assertEqual(
                plan.steps[0].arguments["selection_source"],
                "materialized_filters",
            )
            self.assertEqual(plan.steps[0].arguments["destination"], "archive")

    def test_batch_copy_plan_keeps_destination_and_target_list(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            create_folder(base, "archive")

            intent = AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="copy",
                filters={"name_contains": "demo"},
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

            self.assertEqual(plan.action, "batch")
            self.assertEqual(plan.steps[0].arguments["batch_action"], "copy")
            self.assertEqual(plan.steps[0].arguments["target_list"], ["demo-a", "demo-b"])
            self.assertEqual(plan.steps[0].arguments["destination"], "archive")

    def test_batch_rename_plan_keeps_template_and_explicit_order(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="rename",
            batch_targets=["b.txt", "a.txt"],
            rename_template="doc-{n}.txt",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "rename")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["b.txt", "a.txt"])
        self.assertEqual(plan.steps[0].arguments["rename_template"], "doc-{n}.txt")
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

    def test_batch_create_plan_keeps_explicit_order(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="create",
            batch_targets=["b.txt", "a.txt"],
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "create")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["b.txt", "a.txt"])
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

    def test_batch_edit_plan_keeps_append_content_and_explicit_order(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="edit",
            batch_targets=["b.txt", "a.txt"],
            content=" world",
            edit_mode="append",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["b.txt", "a.txt"])
        self.assertEqual(plan.steps[0].arguments["content"], " world")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "append")
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

    def test_batch_write_plan_keeps_write_content_and_explicit_order(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="edit",
            batch_targets=["b.txt", "a.txt"],
            content="hello",
            edit_mode="write",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["b.txt", "a.txt"])
        self.assertEqual(plan.steps[0].arguments["content"], "hello")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "write")
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

    def test_batch_replace_plan_keeps_replace_content_and_explicit_order(self) -> None:
        intent = AgentIntent(
            action="batch",
            resource_type="file",
            batch_action="edit",
            batch_targets=["b.txt", "a.txt"],
            content="hello",
            edit_mode="replace",
            confidence=0.9,
            reason="understood",
        )

        plan = build_plan(request=self._request(intent), cwd=".", execute=True, force=False)

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["b.txt", "a.txt"])
        self.assertEqual(plan.steps[0].arguments["content"], "hello")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "replace")
        self.assertEqual(plan.steps[0].arguments["selection_source"], "explicit_targets")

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

            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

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

            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.steps[1].arguments["batch_action"], "delete")
            self.assertEqual(plan.steps[1].arguments["delete_mode"], "trash")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["demo-archive"])

    def test_multi_step_search_then_copy_plan_binds_search_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-archive")
            create_folder(base, "archive")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="folder",
                filters={"name_contains": "demo"},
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

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_copy")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "copy")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["demo-archive"])

    def test_multi_step_search_then_rename_plan_binds_search_output_with_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_folder(base, "demo-a")
            create_folder(base, "demo-b")
            intent = AgentIntent(
                action="flow",
                flow_type="search_then_rename",
                resource_type="folder",
                filters={"name_contains": "demo"},
                rename_template="archive-{n}",
                confidence=0.9,
                reason="understood",
            )

            plan = build_plan(
                request=self._request(intent),
                cwd=tmpdir,
                execute=True,
                force=False,
            )

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_rename")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "rename")
            self.assertEqual(plan.steps[1].arguments["rename_template"], "archive-{n}")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["demo-a", "demo-b"])
            self.assertIn("preview_target_count=2", plan.summary)

    def test_multi_step_search_then_edit_plan_binds_search_output_with_append_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-a.txt")
            create_file(base, "report-b.txt")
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

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_edit")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
            self.assertEqual(plan.steps[1].arguments["edit_mode"], "append")
            self.assertEqual(plan.steps[1].arguments["content"], "!")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["report-a.txt", "report-b.txt"])

    def test_multi_step_search_then_edit_replace_plan_binds_search_output_with_replace_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-a.txt")
            create_file(base, "report-b.txt")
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

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_edit_replace")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
            self.assertEqual(plan.steps[1].arguments["edit_mode"], "replace")
            self.assertEqual(plan.steps[1].arguments["content"], "hello")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["report-a.txt", "report-b.txt"])

    def test_multi_step_search_then_edit_write_plan_binds_search_output_with_write_content(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base = Path(tmpdir)
            create_file(base, "report-a.txt")
            create_file(base, "report-b.txt")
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

            self.assertTrue(plan.is_multi_step)
            self.assertEqual(plan.flow_type, "search_then_edit_write")
            self.assertEqual(plan.steps[0].bind_output, "search_results")
            self.assertEqual(plan.steps[1].targets_from, "search_results")
            self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
            self.assertEqual(plan.steps[1].arguments["edit_mode"], "write")
            self.assertEqual(plan.steps[1].arguments["content"], "hello")
            self.assertEqual(plan.steps[1].arguments["target_list"], ["report-a.txt", "report-b.txt"])

    def test_planner_output_rejects_string_boolean_fields(self) -> None:
        payload = {
            "plan_version": "1.0",
            "planner_source": "model_planner",
            "action": "create",
            "resource_type": "folder",
            "flow_type": "",
            "steps": [
                {
                    "step_id": "step-1",
                    "action": "create",
                    "resource_type": "folder",
                    "arguments": {"base": "/tmp", "target": "Demo"},
                    "risk_level": "low",
                    "requires_confirmation": "false",
                    "summary": "create folder Demo",
                    "bind_output": "",
                    "targets_from": "",
                }
            ],
            "risk_level": "low",
            "requires_confirmation": False,
            "dry_run": False,
            "summary": "create folder Demo",
            "is_multi_step": False,
        }

        self.assertIsNone(planner_output_from_payload(payload))

    def test_planner_output_rejects_unsupported_action(self) -> None:
        payload = {
            "plan_version": "1.0",
            "planner_source": "model_planner",
            "action": "explode",
            "resource_type": "folder",
            "flow_type": "",
            "steps": [
                {
                    "step_id": "step-1",
                    "action": "explode",
                    "resource_type": "folder",
                    "arguments": {"base": "/tmp", "target": "Demo"},
                    "risk_level": "low",
                    "requires_confirmation": False,
                    "summary": "explode folder Demo",
                    "bind_output": "",
                    "targets_from": "",
                }
            ],
            "risk_level": "low",
            "requires_confirmation": False,
            "dry_run": False,
            "summary": "explode folder Demo",
            "is_multi_step": False,
        }

        self.assertIsNone(planner_output_from_payload(payload))


if __name__ == "__main__":
    unittest.main()
