import unittest

from folder_agent.intents import AgentIntent
from folder_agent.structured_request import (
    STRUCTURED_REQUEST_VERSION,
    StructuredRequest,
    StructuredRequestError,
    normalize_intent_to_structured_request,
    validate_structured_request,
)


class StructuredRequestTests(unittest.TestCase):
    def test_normalize_search_uses_filters_as_canonical_shape(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="search",
                resource_type="file",
                target="report",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.schema_version, STRUCTURED_REQUEST_VERSION)
        self.assertEqual(request.filters, {"name_contains": "report"})
        self.assertIsNone(request.target)

    def test_validate_accepts_enhanced_search_filters(self) -> None:
        request = validate_structured_request(
            StructuredRequest(
                schema_version=STRUCTURED_REQUEST_VERSION,
                action="search",
                resource_type="file",
                filters={
                    "name_prefix": "rep",
                    "name_equals": "report.txt",
                    "path_contains": "reports",
                    "min_size_bytes": "10",
                    "modified_after": "2026-03-01",
                    "depth_lte": "2",
                    "content_contains": "invoice",
                },
            )
        )

        self.assertEqual(request.filters["name_prefix"], "rep")
        self.assertEqual(request.filters["name_equals"], "report.txt")
        self.assertEqual(request.filters["path_contains"], "reports")
        self.assertEqual(request.filters["content_contains"], "invoice")

    def test_validate_accepts_glob_regex_and_limit_search_filters(self) -> None:
        request = validate_structured_request(
            StructuredRequest(
                schema_version=STRUCTURED_REQUEST_VERSION,
                action="search",
                resource_type="file",
                filters={
                    "name_glob": "report-*.txt",
                    "name_regex": r"report-\d+",
                    "path_glob": "reports/*/*.txt",
                    "path_regex": r"reports/.+",
                    "modified_within_days": "7",
                    "limit": "5",
                },
            )
        )

        self.assertEqual(request.filters["name_glob"], "report-*.txt")
        self.assertEqual(request.filters["path_regex"], r"reports/.+")
        self.assertEqual(request.filters["modified_within_days"], "7")
        self.assertEqual(request.filters["limit"], "5")

    def test_normalize_accepts_rule_creation_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="create",
                resource_type="rule",
                target="archive_txt",
                content='{"schema_version":"1.0","action":"flow","resource_type":"file","target":null,"new_target":"archive","filters":{"suffix":"txt"},"flow_type":"search_then_move","batch_action":"move","batch_targets":[],"rename_template":null,"content":null,"edit_mode":null}',
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "create")
        self.assertEqual(request.resource_type, "rule")
        self.assertEqual(request.target, "archive_txt")

    def test_normalize_accepts_template_application_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="apply",
                resource_type="template",
                target="archive_files_by_suffix",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "apply")
        self.assertEqual(request.resource_type, "template")
        self.assertEqual(request.target, "archive_files_by_suffix")
        self.assertEqual(request.filters, {"suffix": "txt"})

    def test_normalize_accepts_rule_application_request_with_overrides(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="apply",
                resource_type="rule",
                target="archive_txt",
                filters={"suffix": "md"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "apply")
        self.assertEqual(request.resource_type, "rule")
        self.assertEqual(request.target, "archive_txt")
        self.assertEqual(request.filters, {"suffix": "md"})
        self.assertEqual(request.new_target, "archive")

    def test_normalize_rejects_missing_destination_for_batch_move(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="file",
                    batch_action="move",
                    batch_targets=["report.txt"],
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "new_target")

    def test_normalize_accepts_recent_task_listing_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="list",
                resource_type="task",
                target="recent_all",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "list")
        self.assertEqual(request.resource_type, "task")
        self.assertEqual(request.target, "recent_all")

    def test_normalize_accepts_explicit_task_id_undo_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="undo",
                resource_type="task",
                target="rename-task-1",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "undo")
        self.assertEqual(request.resource_type, "task")
        self.assertEqual(request.target, "rename-task-1")

    def test_normalize_accepts_redo_last_undone_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="redo",
                resource_type="task",
                target="last_undone",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "redo")
        self.assertEqual(request.resource_type, "task")
        self.assertEqual(request.target, "last_undone")

    def test_normalize_accepts_explicit_task_replay_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="replay",
                resource_type="task",
                target="rename-task-1",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "replay")
        self.assertEqual(request.resource_type, "task")
        self.assertEqual(request.target, "rename-task-1")

    def test_normalize_accepts_explicit_task_detail_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="show",
                resource_type="task",
                target="rename-task-1",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "show")
        self.assertEqual(request.resource_type, "task")
        self.assertEqual(request.target, "rename-task-1")

    def test_normalize_accepts_health_diagnostic_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="show",
                resource_type="diagnostic",
                target="health",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.action, "show")
        self.assertEqual(request.resource_type, "diagnostic")
        self.assertEqual(request.target, "health")

    def test_normalize_rejects_diagnostic_request_without_target(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="show",
                    resource_type="diagnostic",
                    target=None,
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "target")

    def test_normalize_rejects_undo_without_task_target(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="undo",
                    resource_type="task",
                    target=None,
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "target")

    def test_normalize_accepts_batch_copy_with_destination(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="copy",
                batch_targets=["demo"],
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.batch_action, "copy")
        self.assertEqual(request.batch_targets, ["demo"])
        self.assertEqual(request.new_target, "archive")

    def test_normalize_accepts_batch_create_request(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="create",
                batch_targets=["a.txt", "b.txt"],
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.batch_action, "create")
        self.assertEqual(request.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(request.resource_type, "file")

    def test_normalize_accepts_search_then_copy_flow(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="flow",
                resource_type="file",
                flow_type="search_then_copy",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.flow_type, "search_then_copy")
        self.assertEqual(request.batch_action, "copy")
        self.assertEqual(request.filters, {"suffix": "txt"})
        self.assertEqual(request.new_target, "archive")

    def test_normalize_accepts_search_then_rename_flow(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="flow",
                resource_type="folder",
                flow_type="search_then_rename",
                filters={"name_contains": "demo"},
                rename_template="archive-{n}",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.flow_type, "search_then_rename")
        self.assertEqual(request.batch_action, "rename")
        self.assertEqual(request.filters, {"name_contains": "demo"})
        self.assertEqual(request.rename_template, "archive-{n}")

    def test_normalize_accepts_search_then_edit_flow(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="flow",
                resource_type="file",
                flow_type="search_then_edit",
                filters={"name_contains": "report"},
                content="!",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.flow_type, "search_then_edit")
        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.filters, {"name_contains": "report"})
        self.assertEqual(request.content, "!")
        self.assertEqual(request.edit_mode, "append")

    def test_normalize_rejects_search_then_edit_without_content(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_edit",
                    filters={"suffix": "txt"},
                    edit_mode="append",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "content")

    def test_normalize_rejects_search_then_edit_non_append_mode(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_edit",
                    filters={"suffix": "txt"},
                    content="!",
                    edit_mode="write",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "edit_mode")

    def test_normalize_accepts_search_then_edit_replace_flow(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="flow",
                resource_type="file",
                flow_type="search_then_edit_replace",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.flow_type, "search_then_edit_replace")
        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.filters, {"name_contains": "report"})
        self.assertEqual(request.content, "hello")
        self.assertEqual(request.edit_mode, "replace")

    def test_normalize_accepts_search_then_edit_write_flow(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="flow",
                resource_type="file",
                flow_type="search_then_edit_write",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.flow_type, "search_then_edit_write")
        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.filters, {"name_contains": "report"})
        self.assertEqual(request.content, "hello")
        self.assertEqual(request.edit_mode, "write")

    def test_normalize_rejects_search_then_edit_replace_non_replace_mode(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_edit_replace",
                    filters={"suffix": "txt"},
                    content="hello",
                    edit_mode="append",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "edit_mode")

    def test_normalize_rejects_search_then_edit_write_non_write_mode(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_edit_write",
                    filters={"suffix": "txt"},
                    content="hello",
                    edit_mode="replace",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "edit_mode")

    def test_normalize_rejects_search_then_rename_without_template(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_rename",
                    filters={"suffix": "txt"},
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "rename_template")

    def test_normalize_rejects_search_then_rename_template_without_placeholder(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="flow",
                    resource_type="file",
                    flow_type="search_then_rename",
                    filters={"suffix": "txt"},
                    rename_template="archive",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "rename_template")

    def test_normalize_accepts_batch_rename_with_template(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt", "b.txt"],
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.batch_action, "rename")
        self.assertEqual(request.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(request.rename_template, "doc-{n}.txt")

    def test_normalize_accepts_batch_append_with_explicit_targets(self) -> None:
        request = normalize_intent_to_structured_request(
            AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content=" world",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )
        )

        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(request.content, " world")
        self.assertEqual(request.edit_mode, "append")

    def test_normalize_accepts_batch_write_with_explicit_targets(self) -> None:
        request = normalize_intent_to_structured_request(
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
        )

        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(request.content, "hello")
        self.assertEqual(request.edit_mode, "write")

    def test_normalize_accepts_batch_replace_with_explicit_targets(self) -> None:
        request = normalize_intent_to_structured_request(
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
        )

        self.assertEqual(request.batch_action, "edit")
        self.assertEqual(request.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(request.content, "hello")
        self.assertEqual(request.edit_mode, "replace")

    def test_normalize_rejects_batch_append_without_content(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="file",
                    batch_action="edit",
                    batch_targets=["a.txt"],
                    content="",
                    edit_mode="append",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "content")

    def test_normalize_rejects_batch_edit_mode_other_than_supported_v3_modes(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="file",
                    batch_action="edit",
                    batch_targets=["a.txt"],
                    content="hello",
                    edit_mode="explode",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "edit_mode")

    def test_normalize_rejects_batch_rename_without_template(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="file",
                    batch_action="rename",
                    batch_targets=["a.txt"],
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "rename_template")

    def test_normalize_rejects_batch_rename_template_without_placeholder(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="file",
                    batch_action="rename",
                    batch_targets=["a.txt"],
                    rename_template="doc.txt",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "rename_template")

    def test_normalize_rejects_missing_destination_for_batch_copy(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="batch",
                    resource_type="folder",
                    batch_action="copy",
                    batch_targets=["demo"],
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "missing_required_field")
        self.assertEqual(ctx.exception.field_name, "new_target")

    def test_normalize_rejects_folder_edit_combination(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="edit",
                    resource_type="folder",
                    target="demo",
                    content="hello",
                    edit_mode="write",
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "unsupported_combination")
        self.assertEqual(ctx.exception.field_name, "resource_type")

    def test_normalize_rejects_unknown_filter_key(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            normalize_intent_to_structured_request(
                AgentIntent(
                    action="search",
                    resource_type="file",
                    filters={"prefix": "rep"},
                    confidence=0.9,
                    reason="understood",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "filters")

    def test_validate_rejects_non_structured_payload(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request({"action": "create"})

        self.assertEqual(ctx.exception.code, "invalid_structured_payload")

    def test_validate_rejects_schema_version_mismatch(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="9.9",
                    action="create",
                    resource_type="folder",
                    target="Demo",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "schema_version")

    def test_validate_rejects_semantically_invalid_typed_request(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="edit",
                    resource_type="folder",
                    target="demo",
                    content="hello",
                    edit_mode="write",
                )
            )

        self.assertEqual(ctx.exception.code, "unsupported_combination")
        self.assertEqual(ctx.exception.field_name, "resource_type")

    def test_validate_rejects_unknown_action_as_unsupported_combination(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="unknown",
                    resource_type="folder",
                )
            )

        self.assertEqual(ctx.exception.code, "unsupported_combination")
        self.assertEqual(ctx.exception.field_name, "action")

    def test_validate_rejects_unsupported_action_value(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="explode",
                    resource_type="folder",
                )
            )

        self.assertEqual(ctx.exception.code, "schema_mismatch")
        self.assertEqual(ctx.exception.field_name, "action")

    def test_validate_rejects_non_string_target_value(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="create",
                    resource_type="folder",
                    target=123,
                )
            )

        self.assertEqual(ctx.exception.code, "invalid_structured_payload")
        self.assertEqual(ctx.exception.field_name, "target")

    def test_validate_rejects_non_string_batch_target_item(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="batch",
                    resource_type="file",
                    batch_action="delete",
                    batch_targets=[None],
                )
            )

        self.assertEqual(ctx.exception.code, "invalid_structured_payload")
        self.assertEqual(ctx.exception.field_name, "batch_targets")

    def test_validate_rejects_non_string_filter_value(self) -> None:
        with self.assertRaises(StructuredRequestError) as ctx:
            validate_structured_request(
                StructuredRequest(
                    schema_version="1.0",
                    action="search",
                    resource_type="file",
                    filters={"suffix": 123},
                )
            )

        self.assertEqual(ctx.exception.code, "invalid_structured_payload")
        self.assertEqual(ctx.exception.field_name, "filters")


if __name__ == "__main__":
    unittest.main()
