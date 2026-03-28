from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

from .intents import (
    AgentIntent,
    SUPPORTED_ACTIONS,
    SUPPORTED_BATCH_ACTIONS,
    SUPPORTED_EDIT_MODES,
    SUPPORTED_FILTER_KEYS,
    SUPPORTED_FLOW_TYPES,
    SUPPORTED_RESOURCE_TYPES,
)


STRUCTURED_REQUEST_VERSION = "1.0"
STRUCTURED_REQUEST_ERROR_CODES = {
    "invalid_structured_payload",
    "unsupported_combination",
    "missing_required_field",
    "schema_mismatch",
}


@dataclass(frozen=True)
class StructuredRequest:
    schema_version: str
    action: str
    resource_type: str
    target: Optional[str] = None
    new_target: Optional[str] = None
    filters: Dict[str, str] = field(default_factory=dict)
    flow_type: Optional[str] = None
    batch_action: Optional[str] = None
    batch_targets: List[str] = field(default_factory=list)
    rename_template: Optional[str] = None
    content: Optional[str] = None
    edit_mode: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class StructuredRequestError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        code: str,
        field_name: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        if code not in STRUCTURED_REQUEST_ERROR_CODES:
            raise ValueError(f"Unsupported structured request error code: {code}")
        self.code = code
        self.field_name = field_name

    def to_dict(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "code": self.code,
            "message": str(self),
        }
        if self.field_name is not None:
            payload["field"] = self.field_name
        return payload


def validate_structured_request(request: object) -> StructuredRequest:
    if not isinstance(request, StructuredRequest):
        raise StructuredRequestError(
            "Planner requires a StructuredRequest payload.",
            code="invalid_structured_payload",
        )
    if request.schema_version != STRUCTURED_REQUEST_VERSION:
        raise StructuredRequestError(
            f"Unsupported structured request version: {request.schema_version}",
            code="schema_mismatch",
            field_name="schema_version",
        )
    return _normalize_structured_request_fields(
        action=request.action,
        resource_type=request.resource_type,
        target=request.target,
        new_target=request.new_target,
        filters=request.filters,
        flow_type=request.flow_type,
        batch_action=request.batch_action,
        batch_targets=request.batch_targets,
        rename_template=request.rename_template,
        content=request.content,
        edit_mode=request.edit_mode,
    )


def _validate_filters(filters: Dict[str, str]) -> Dict[str, str]:
    normalized: Dict[str, str] = {}
    for key, value in filters.items():
        if not isinstance(key, str):
            raise StructuredRequestError(
                "Structured request filter keys must be strings.",
                code="invalid_structured_payload",
                field_name="filters",
            )
        if key not in SUPPORTED_FILTER_KEYS:
            raise StructuredRequestError(
                f"Unsupported filter key: {key}",
                code="schema_mismatch",
                field_name="filters",
            )
        if not isinstance(value, str):
            raise StructuredRequestError(
                "Structured request filter values must be strings.",
                code="invalid_structured_payload",
                field_name="filters",
            )
        normalized[key] = value
    return normalized


def _require_string(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise StructuredRequestError(
            f"Structured request field '{field_name}' must be a string.",
            code="invalid_structured_payload",
            field_name=field_name,
        )
    return value


def _require_optional_string(value: object, *, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _require_string(value, field_name=field_name)


def _normalize_structured_request_fields(
    *,
    action: object,
    resource_type: object,
    target: object,
    new_target: object,
    filters: object,
    flow_type: object,
    batch_action: object,
    batch_targets: object,
    rename_template: object,
    content: object,
    edit_mode: object,
) -> StructuredRequest:
    normalized_action = _require_string(action, field_name="action").strip().lower()
    normalized_resource_type = _require_string(
        resource_type,
        field_name="resource_type",
    ).strip().lower()

    if normalized_action == "unknown":
        raise StructuredRequestError(
            "Unknown actions cannot be normalized into a structured request.",
            code="unsupported_combination",
            field_name="action",
        )
    if normalized_action not in SUPPORTED_ACTIONS:
        raise StructuredRequestError(
            f"Unsupported action for structured request: {normalized_action}",
            code="schema_mismatch",
            field_name="action",
        )
    if normalized_resource_type not in SUPPORTED_RESOURCE_TYPES:
        raise StructuredRequestError(
            f"Unsupported resource type for structured request: {normalized_resource_type}",
            code="schema_mismatch",
            field_name="resource_type",
        )

    if not isinstance(filters, dict):
        raise StructuredRequestError(
            "Structured request filters must be a dictionary.",
            code="invalid_structured_payload",
            field_name="filters",
        )
    normalized_filters = _validate_filters(dict(filters))

    if not isinstance(batch_targets, list):
        raise StructuredRequestError(
            "Structured request batch_targets must be a list.",
            code="invalid_structured_payload",
            field_name="batch_targets",
        )
    normalized_batch_targets = [
        _require_string(item, field_name="batch_targets") for item in batch_targets
    ]

    normalized_target = _require_optional_string(target, field_name="target")
    normalized_new_target = _require_optional_string(new_target, field_name="new_target")
    normalized_flow_type = _require_optional_string(flow_type, field_name="flow_type")
    normalized_batch_action = _require_optional_string(
        batch_action,
        field_name="batch_action",
    )
    if normalized_batch_action is not None:
        normalized_batch_action = normalized_batch_action.strip().lower()
    normalized_rename_template = _require_optional_string(
        rename_template,
        field_name="rename_template",
    )
    normalized_content = _require_optional_string(content, field_name="content")
    normalized_edit_mode = _require_optional_string(edit_mode, field_name="edit_mode")
    if normalized_edit_mode is not None:
        normalized_edit_mode = normalized_edit_mode.strip().lower()

    if normalized_action == "list":
        original_target = normalized_target
        normalized_target = None
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
        if normalized_resource_type == "task":
            if original_target not in {None, "recent_undoable", "recent_all"}:
                raise StructuredRequestError(
                    "Task history listing requires a supported target scope.",
                    code="unsupported_combination",
                    field_name="target",
                )
            normalized_target = original_target or "recent_all"
        elif normalized_resource_type in {"rule", "template"}:
            if original_target is not None:
                raise StructuredRequestError(
                    "Rule and template listings do not accept explicit targets.",
                    code="unsupported_combination",
                    field_name="target",
                )
        elif normalized_resource_type == "orchestration":
            if original_target is not None:
                raise StructuredRequestError(
                    "Orchestration listings do not accept explicit targets.",
                    code="unsupported_combination",
                    field_name="target",
                )
    elif normalized_action == "show" and normalized_resource_type == "diagnostic":
        if not normalized_target:
            raise StructuredRequestError(
                "Show diagnostic requires an explicit diagnostic target.",
                code="missing_required_field",
                field_name="target",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action == "show" and normalized_resource_type == "task":
        if not normalized_target:
            raise StructuredRequestError(
                "Show task requires an explicit task target.",
                code="missing_required_field",
                field_name="target",
            )
        if normalized_target in {"recent_undoable", "recent_all"}:
            normalized_new_target = None
            normalized_filters = {}
            normalized_flow_type = None
            normalized_batch_action = None
            normalized_batch_targets = []
            normalized_rename_template = None
            normalized_content = None
            normalized_edit_mode = None
        else:
            normalized_new_target = None
            normalized_filters = {}
            normalized_flow_type = None
            normalized_batch_action = None
            normalized_batch_targets = []
            normalized_rename_template = None
            normalized_content = None
            normalized_edit_mode = None
    elif normalized_action == "show" and normalized_resource_type in {"rule", "template", "orchestration"}:
        if not normalized_target:
            raise StructuredRequestError(
                f"Show {normalized_resource_type} requires an explicit target.",
                code="missing_required_field",
                field_name="target",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action in {"retry", "compensate", "confirm"}:
        if normalized_resource_type != "orchestration":
            raise StructuredRequestError(
                f"{normalized_action.title()} is only supported for orchestration resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if not normalized_target:
            raise StructuredRequestError(
                f"{normalized_action.title()} orchestration requires an explicit run_id target.",
                code="missing_required_field",
                field_name="target",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action == "create" and normalized_resource_type == "rule":
        if not normalized_target:
            raise StructuredRequestError(
                "Create rule requires a rule name.",
                code="missing_required_field",
                field_name="target",
            )
        if normalized_content is None:
            raise StructuredRequestError(
                "Create rule requires serialized rule content.",
                code="missing_required_field",
                field_name="content",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_edit_mode = None
    elif normalized_action == "apply":
        if normalized_resource_type not in {"rule", "template"}:
            raise StructuredRequestError(
                "Apply is only supported for rule and template resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if not normalized_target:
            raise StructuredRequestError(
                f"Apply {normalized_resource_type} requires a target name.",
                code="missing_required_field",
                field_name="target",
            )
        if normalized_edit_mode is not None and normalized_edit_mode not in SUPPORTED_EDIT_MODES:
            raise StructuredRequestError(
                f"Unsupported edit mode: {normalized_edit_mode}",
                code="schema_mismatch",
                field_name="edit_mode",
            )
        if normalized_resource_type == "rule":
            normalized_filters = dict(normalized_filters)
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
    elif normalized_action in {"show", "create", "delete"}:
        if not normalized_target:
            raise StructuredRequestError(
                f"{normalized_action} requires a target.",
                code="missing_required_field",
                field_name="target",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action in {"rename", "copy", "move"}:
        if not normalized_target:
            raise StructuredRequestError(
                f"{normalized_action} requires a source target.",
                code="missing_required_field",
                field_name="target",
            )
        if not normalized_new_target:
            raise StructuredRequestError(
                f"{normalized_action} requires a destination target.",
                code="missing_required_field",
                field_name="new_target",
            )
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action == "search":
        if normalized_resource_type not in {"folder", "file"}:
            raise StructuredRequestError(
                "Search is only supported for folder and file resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if not normalized_filters:
            if not normalized_target:
                raise StructuredRequestError(
                    "Search requires filters or a normalized target value.",
                    code="missing_required_field",
                    field_name="filters",
                )
            normalized_filters = {"name_contains": normalized_target}
        normalized_target = None
        normalized_new_target = None
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action == "edit":
        if normalized_resource_type != "file":
            raise StructuredRequestError(
                "Edit is only supported for file resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if not normalized_target:
            raise StructuredRequestError(
                "Edit requires a target file.",
                code="missing_required_field",
                field_name="target",
            )
        if normalized_content is None:
            raise StructuredRequestError(
                "Edit requires content.",
                code="missing_required_field",
                field_name="content",
            )
        if normalized_edit_mode not in SUPPORTED_EDIT_MODES:
            raise StructuredRequestError(
                f"Unsupported edit mode: {normalized_edit_mode}",
                code="schema_mismatch",
                field_name="edit_mode",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
    elif normalized_action in {"undo", "redo", "replay"}:
        if normalized_resource_type != "task":
            raise StructuredRequestError(
                f"{normalized_action.title()} is only supported for task resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if not normalized_target:
            raise StructuredRequestError(
                f"{normalized_action.title()} requires an explicit task target.",
                code="missing_required_field",
                field_name="target",
            )
        if normalized_target in {"recent_undoable", "recent_all"}:
            raise StructuredRequestError(
                "Task history listing targets are not valid undo targets.",
                code="unsupported_combination",
                field_name="target",
            )
        if normalized_action == "redo" and normalized_target != "last_undone" and not normalized_target.strip():
            raise StructuredRequestError(
                "Redo requires a non-empty task target.",
                code="missing_required_field",
                field_name="target",
            )
        normalized_new_target = None
        normalized_filters = {}
        normalized_flow_type = None
        normalized_batch_action = None
        normalized_batch_targets = []
        normalized_rename_template = None
        normalized_content = None
        normalized_edit_mode = None
    elif normalized_action == "batch":
        if normalized_resource_type not in {"folder", "file"}:
            raise StructuredRequestError(
                "Batch actions are only supported for folder and file resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if normalized_batch_action not in SUPPORTED_BATCH_ACTIONS:
            raise StructuredRequestError(
                "Batch requests require a supported batch_action.",
                code="missing_required_field",
                field_name="batch_action",
            )
        if normalized_batch_action in {"move", "copy"} and not normalized_new_target:
            raise StructuredRequestError(
                f"Batch {normalized_batch_action} requires a destination target.",
                code="missing_required_field",
                field_name="new_target",
            )
        if normalized_batch_action == "create":
            if normalized_filters:
                raise StructuredRequestError(
                    "Batch create only supports explicit target lists.",
                    code="unsupported_combination",
                    field_name="filters",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "Batch create does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
        if normalized_batch_action == "edit":
            if normalized_resource_type != "file":
                raise StructuredRequestError(
                    "Batch edit is only supported for file resources.",
                    code="unsupported_combination",
                    field_name="resource_type",
                )
            if normalized_filters:
                raise StructuredRequestError(
                    "Batch edit v1 only supports explicit target lists.",
                    code="unsupported_combination",
                    field_name="filters",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "Batch edit does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if normalized_content is None or normalized_content == "":
                raise StructuredRequestError(
                    "Batch edit requires non-empty content.",
                    code="missing_required_field",
                    field_name="content",
                )
            if normalized_edit_mode not in {"append", "replace", "write"}:
                raise StructuredRequestError(
                    "Batch edit v3 only supports edit_mode=append, edit_mode=replace, or edit_mode=write.",
                    code="schema_mismatch",
                    field_name="edit_mode",
                )
        if normalized_batch_action == "rename":
            if normalized_filters:
                raise StructuredRequestError(
                    "Batch rename only supports explicit target lists.",
                    code="unsupported_combination",
                    field_name="filters",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "Batch rename does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if not normalized_rename_template:
                raise StructuredRequestError(
                    "Batch rename requires a rename_template.",
                    code="missing_required_field",
                    field_name="rename_template",
                )
            if "{n}" not in normalized_rename_template:
                raise StructuredRequestError(
                    "Batch rename template must include {n}.",
                    code="schema_mismatch",
                    field_name="rename_template",
                )
        if not normalized_batch_targets and not normalized_filters:
            raise StructuredRequestError(
                "Batch requests require explicit targets or filters.",
                code="missing_required_field",
                field_name="batch_targets",
            )
        if normalized_batch_action != "rename":
            normalized_rename_template = None
        normalized_target = None
        normalized_flow_type = None
        if normalized_batch_action != "edit":
            normalized_content = None
            normalized_edit_mode = None
    elif normalized_action == "flow":
        if normalized_resource_type not in {"folder", "file"}:
            raise StructuredRequestError(
                "Flow requests are only supported for folder and file resources.",
                code="unsupported_combination",
                field_name="resource_type",
            )
        if normalized_flow_type not in SUPPORTED_FLOW_TYPES:
            raise StructuredRequestError(
                "Flow requests require a supported flow_type.",
                code="missing_required_field",
                field_name="flow_type",
            )
        if not normalized_filters:
            raise StructuredRequestError(
                "Flow requests require search filters.",
                code="missing_required_field",
                field_name="filters",
            )
        if normalized_flow_type in {"search_then_move", "search_then_copy"} and not normalized_new_target:
            raise StructuredRequestError(
                f"{normalized_flow_type} requires a destination target.",
                code="missing_required_field",
                field_name="new_target",
            )
        if normalized_flow_type == "search_then_rename":
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "search_then_rename does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if not normalized_rename_template:
                raise StructuredRequestError(
                    "search_then_rename requires a rename_template.",
                    code="missing_required_field",
                    field_name="rename_template",
                )
            if "{n}" not in normalized_rename_template:
                raise StructuredRequestError(
                    "search_then_rename template must include {n}.",
                    code="schema_mismatch",
                    field_name="rename_template",
                )
        if normalized_flow_type == "search_then_edit":
            if normalized_resource_type != "file":
                raise StructuredRequestError(
                    "search_then_edit is only supported for file resources.",
                    code="unsupported_combination",
                    field_name="resource_type",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "search_then_edit does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if normalized_content is None or normalized_content == "":
                raise StructuredRequestError(
                    "search_then_edit requires non-empty content.",
                    code="missing_required_field",
                    field_name="content",
                )
            if normalized_edit_mode != "append":
                raise StructuredRequestError(
                    "search_then_edit only supports edit_mode=append.",
                    code="schema_mismatch",
                    field_name="edit_mode",
                )
        if normalized_flow_type == "search_then_edit_replace":
            if normalized_resource_type != "file":
                raise StructuredRequestError(
                    "search_then_edit_replace is only supported for file resources.",
                    code="unsupported_combination",
                    field_name="resource_type",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "search_then_edit_replace does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if normalized_content is None or normalized_content == "":
                raise StructuredRequestError(
                    "search_then_edit_replace requires non-empty content.",
                    code="missing_required_field",
                    field_name="content",
                )
            if normalized_edit_mode != "replace":
                raise StructuredRequestError(
                    "search_then_edit_replace only supports edit_mode=replace.",
                    code="schema_mismatch",
                    field_name="edit_mode",
                )
        if normalized_flow_type == "search_then_edit_write":
            if normalized_resource_type != "file":
                raise StructuredRequestError(
                    "search_then_edit_write is only supported for file resources.",
                    code="unsupported_combination",
                    field_name="resource_type",
                )
            if normalized_new_target is not None:
                raise StructuredRequestError(
                    "search_then_edit_write does not support destination folders.",
                    code="unsupported_combination",
                    field_name="new_target",
                )
            if normalized_content is None or normalized_content == "":
                raise StructuredRequestError(
                    "search_then_edit_write requires non-empty content.",
                    code="missing_required_field",
                    field_name="content",
                )
            if normalized_edit_mode != "write":
                raise StructuredRequestError(
                    "search_then_edit_write only supports edit_mode=write.",
                    code="schema_mismatch",
                    field_name="edit_mode",
                )
        normalized_target = None
        if normalized_flow_type == "search_then_move":
            normalized_batch_action = "move"
        elif normalized_flow_type == "search_then_copy":
            normalized_batch_action = "copy"
        elif normalized_flow_type == "search_then_rename":
            normalized_batch_action = "rename"
        elif normalized_flow_type in {
            "search_then_edit",
            "search_then_edit_replace",
            "search_then_edit_write",
        }:
            normalized_batch_action = "edit"
        else:
            normalized_batch_action = "delete"
        normalized_batch_targets = []
        if normalized_flow_type != "search_then_rename":
            normalized_rename_template = None
        if normalized_flow_type not in {
            "search_then_edit",
            "search_then_edit_replace",
            "search_then_edit_write",
        }:
            normalized_content = None
            normalized_edit_mode = None

    return StructuredRequest(
        schema_version=STRUCTURED_REQUEST_VERSION,
        action=normalized_action,
        resource_type=normalized_resource_type,
        target=normalized_target,
        new_target=normalized_new_target,
        filters=normalized_filters,
        flow_type=normalized_flow_type,
        batch_action=normalized_batch_action,
        batch_targets=normalized_batch_targets,
        rename_template=normalized_rename_template,
        content=normalized_content,
        edit_mode=normalized_edit_mode,
    )


def normalize_intent_to_structured_request(intent: AgentIntent) -> StructuredRequest:
    return _normalize_structured_request_fields(
        action=intent.action,
        resource_type=intent.resource_type,
        target=intent.target,
        new_target=intent.new_target,
        filters=intent.filters,
        flow_type=intent.flow_type,
        batch_action=intent.batch_action,
        batch_targets=intent.batch_targets,
        rename_template=intent.rename_template,
        content=intent.content,
        edit_mode=intent.edit_mode,
    )
