import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from folder_core.operations import OperationResult, RUNTIME_DIR_NAME, resolve_base

from .structured_request import StructuredRequest, StructuredRequestError, validate_structured_request


RULES_DIR_NAME = "rules"
RULE_DEFINITION_VERSION = "1.0"


@dataclass(frozen=True)
class RuleDefinition:
    version: str
    name: str
    request: Dict[str, object]
    created_at: str
    updated_at: str
    summary: str
    action: str = ""
    resource_type: str = ""
    flow_type: str = ""
    batch_action: str = ""
    filter_keys: List[str] = field(default_factory=list)
    current_version: int = 1
    version_count: int = 1
    versions: List[Dict[str, object]] = field(default_factory=list)
    enabled: bool = False
    schedule: Dict[str, object] = field(default_factory=dict)
    source: Dict[str, object] = field(default_factory=dict)
    last_run: Dict[str, object] = field(default_factory=dict)
    last_execution: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TemplateDefinition:
    name: str
    description: str
    request_shape: Dict[str, object]
    example: str
    action: str = ""
    resource_type: str = ""
    flow_type: str = ""
    batch_action: str = ""
    risk_level: str = "medium"
    action_set: str = ""

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_timestamp(value: object) -> Optional[datetime]:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed


def _normalize_rule_schedule_payload(
    schedule: Optional[Dict[str, object]],
    *,
    now: Optional[datetime] = None,
) -> Dict[str, object]:
    if schedule is None:
        return {}
    if not isinstance(schedule, dict):
        raise StructuredRequestError(
            "Rule schedule must be a dictionary.",
            code="invalid_structured_payload",
            field_name="schedule",
        )
    if not schedule:
        return {}
    interval_raw = schedule.get("interval_minutes")
    if interval_raw in {None, ""}:
        return {}
    try:
        interval_minutes = int(interval_raw)
    except (TypeError, ValueError) as exc:
        raise StructuredRequestError(
            "Rule schedule interval_minutes must be an integer.",
            code="invalid_structured_payload",
            field_name="schedule",
        ) from exc
    if interval_minutes <= 0:
        raise StructuredRequestError(
            "Rule schedule interval_minutes must be greater than zero.",
            code="invalid_structured_payload",
            field_name="schedule",
        )
    next_run_at = schedule.get("next_run_at")
    normalized: Dict[str, object] = {"interval_minutes": interval_minutes}
    if isinstance(next_run_at, str) and next_run_at:
        parsed_next_run = _parse_timestamp(next_run_at)
        if parsed_next_run is None:
            raise StructuredRequestError(
                "Rule schedule next_run_at must be an ISO-8601 timestamp.",
                code="invalid_structured_payload",
                field_name="schedule",
            )
        normalized["next_run_at"] = parsed_next_run.isoformat()
    else:
        effective_now = now or datetime.now(timezone.utc)
        normalized["next_run_at"] = effective_now.isoformat()
    return normalized


def _advance_rule_schedule_payload(
    schedule: Dict[str, object],
    *,
    from_time: Optional[datetime] = None,
) -> Dict[str, object]:
    normalized = _normalize_rule_schedule_payload(schedule, now=from_time)
    if not normalized:
        return {}
    effective_from = from_time or datetime.now(timezone.utc)
    interval_minutes = int(normalized["interval_minutes"])
    normalized["next_run_at"] = (effective_from + timedelta(minutes=interval_minutes)).isoformat()
    return normalized


def _rule_source_payload(
    *,
    kind: str = "direct",
    name: str = "",
) -> Dict[str, object]:
    normalized_kind = kind.strip().lower() if isinstance(kind, str) and kind.strip() else "direct"
    normalized_name = name.strip() if isinstance(name, str) else ""
    return {
        "kind": normalized_kind,
        "name": normalized_name,
    }


def _rule_summary(name: str, request: StructuredRequest) -> str:
    summary = f"rule {name}: {request.action} {request.resource_type}"
    if request.flow_type:
        summary += f" flow_type={request.flow_type}"
    if request.batch_action:
        summary += f" batch_action={request.batch_action}"
    if request.filters:
        summary += f" filter_keys={sorted(request.filters.keys())}"
    if request.new_target:
        summary += " has_destination=True"
    if request.rename_template:
        summary += " has_rename_template=True"
    if request.content is not None:
        summary += f" content_length={len(request.content)}"
    if request.edit_mode:
        summary += f" edit_mode={request.edit_mode}"
    return summary


def _rule_version_payload(
    *,
    version_id: int,
    request: StructuredRequest,
    created_at: str,
    summary: str,
    source: Dict[str, object],
    change_reason: str,
) -> Dict[str, object]:
    return {
        "version_id": version_id,
        "created_at": created_at,
        "summary": summary,
        "request": request.to_dict(),
        "action": request.action,
        "resource_type": request.resource_type,
        "flow_type": request.flow_type or "",
        "batch_action": request.batch_action or "",
        "filter_keys": sorted(request.filters.keys()),
        "source_kind": str(source.get("kind", "direct")),
        "source_name": str(source.get("name", "")),
        "change_reason": change_reason,
    }


def _runtime_dir(base: Path) -> Path:
    return resolve_base(str(base)) / RUNTIME_DIR_NAME


def _rules_dir(base: Path) -> Path:
    return _runtime_dir(base) / RULES_DIR_NAME


def _rule_path(base: Path, name: str) -> Path:
    return _rules_dir(base) / f"{name}.json"


def _ensure_rules_dir(base: Path) -> Path:
    rules_dir = _rules_dir(base)
    rules_dir.mkdir(parents=True, exist_ok=True)
    return rules_dir


def _template_definitions() -> Dict[str, TemplateDefinition]:
    return {
        "archive_files_by_suffix": TemplateDefinition(
            name="archive_files_by_suffix",
            description="Move files matching a suffix into a destination folder.",
            request_shape={
                "filters": {"suffix": "required"},
                "new_target": "required",
                "materialized_action": "batch",
                "batch_action": "move",
                "resource_type": "file",
            },
            example="Apply template archive_files_by_suffix for files with suffix txt to archive",
            action="batch",
            resource_type="file",
            batch_action="move",
            risk_level="high",
            action_set="archive",
        ),
        "copy_folders_by_name": TemplateDefinition(
            name="copy_folders_by_name",
            description="Copy folders whose names match a filter into a destination folder.",
            request_shape={
                "filters": {"name_contains|name_prefix|name_equals": "required"},
                "new_target": "required",
                "materialized_action": "batch",
                "batch_action": "copy",
                "resource_type": "folder",
            },
            example="Apply template copy_folders_by_name for folders with demo in the name to archive",
            action="batch",
            resource_type="folder",
            batch_action="copy",
            risk_level="medium",
            action_set="duplicate",
        ),
        "rename_files_with_template": TemplateDefinition(
            name="rename_files_with_template",
            description="Search files by filter and rename them with a numbered template.",
            request_shape={
                "filters": {"name_contains|name_prefix|name_equals|suffix": "required"},
                "rename_template": "required",
                "materialized_action": "flow",
                "flow_type": "search_then_rename",
                "resource_type": "file",
            },
            example="Apply template rename_files_with_template for files with report in the name using template doc-{n}.txt",
            action="flow",
            resource_type="file",
            flow_type="search_then_rename",
            batch_action="rename",
            risk_level="high",
            action_set="rename",
        ),
        "append_to_files_by_name": TemplateDefinition(
            name="append_to_files_by_name",
            description="Search files by filter and append content to each match.",
            request_shape={
                "filters": {"name_contains|name_prefix|name_equals|suffix": "required"},
                "content": "required",
                "materialized_action": "flow",
                "flow_type": "search_then_edit",
                "resource_type": "file",
                "edit_mode": "append",
            },
            example="Apply template append_to_files_by_name for files with report in the name append \"done\"",
            action="flow",
            resource_type="file",
            flow_type="search_then_edit",
            batch_action="edit",
            risk_level="high",
            action_set="annotate",
        ),
        "move_recent_files_to_folder": TemplateDefinition(
            name="move_recent_files_to_folder",
            description="Move recently modified files that match the provided search filters into a destination folder.",
            request_shape={
                "filters": {"modified_within_days": "required", "suffix|name_glob|path_contains": "optional"},
                "new_target": "required",
                "materialized_action": "flow",
                "flow_type": "search_then_move",
                "resource_type": "file",
            },
            example="Apply template move_recent_files_to_folder for files modified within 7 days and suffix log to archive",
            action="flow",
            resource_type="file",
            flow_type="search_then_move",
            batch_action="move",
            risk_level="high",
            action_set="archive",
        ),
        "copy_files_by_content": TemplateDefinition(
            name="copy_files_by_content",
            description="Copy files whose content matches a search filter into a destination folder.",
            request_shape={
                "filters": {"content_contains": "required", "suffix|name_glob|path_contains": "optional"},
                "new_target": "required",
                "materialized_action": "batch",
                "batch_action": "copy",
                "resource_type": "file",
            },
            example="Apply template copy_files_by_content for files with content contains invoice to archive",
            action="batch",
            resource_type="file",
            batch_action="copy",
            risk_level="medium",
            action_set="collect",
        ),
        "replace_in_files_by_suffix": TemplateDefinition(
            name="replace_in_files_by_suffix",
            description="Replace content in files matched by suffix or other search filters.",
            request_shape={
                "filters": {"suffix|name_glob|path_contains": "required"},
                "content": "required",
                "materialized_action": "flow",
                "flow_type": "search_then_edit_replace",
                "resource_type": "file",
                "edit_mode": "replace",
            },
            example="Apply template replace_in_files_by_suffix for files with suffix txt replace \"done\"",
            action="flow",
            resource_type="file",
            flow_type="search_then_edit_replace",
            batch_action="edit",
            risk_level="high",
            action_set="rewrite",
        ),
    }


def list_templates(base: Path) -> OperationResult:
    del base
    templates = [definition.to_dict() for definition in _template_definitions().values()]
    return OperationResult(
        action="list",
        success=True,
        message=f"Listed {len(templates)} template(s).",
        items=len(templates),
        metadata={"templates": templates, "template_count": len(templates)},
    )


def show_template(base: Path, name: str) -> OperationResult:
    del base
    template = _template_definitions().get(name.strip())
    if template is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Template not found: {name}",
            path=name,
        )
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded template {template.name}.",
        path=template.name,
        metadata={"template": template.to_dict()},
    )


def _has_named_filter(filters: Dict[str, str]) -> bool:
    return any(
        filters.get(key)
        for key in (
            "name_contains",
            "name_prefix",
            "name_equals",
            "name_glob",
            "name_regex",
            "suffix",
            "path_contains",
            "path_glob",
            "path_regex",
        )
    )


def _has_search_filter(filters: Dict[str, str]) -> bool:
    return bool(filters)


def materialize_template_request(request: StructuredRequest) -> StructuredRequest:
    template_name = (request.target or "").strip()
    templates = _template_definitions()
    if template_name not in templates:
        raise StructuredRequestError(
            f"Unknown template: {template_name}",
            code="unsupported_combination",
            field_name="target",
        )

    if template_name == "archive_files_by_suffix":
        if not request.filters.get("suffix") or not request.new_target:
            raise StructuredRequestError(
                "archive_files_by_suffix requires filters.suffix and new_target.",
                code="missing_required_field",
                field_name="filters",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="batch",
            resource_type="file",
            target=None,
            new_target=request.new_target,
            filters=dict(request.filters),
            flow_type=None,
            batch_action="move",
            batch_targets=[],
            rename_template=None,
            content=None,
            edit_mode=None,
        )

    if template_name == "copy_folders_by_name":
        if not _has_named_filter(request.filters) or not request.new_target:
            raise StructuredRequestError(
                "copy_folders_by_name requires a name-based filter and new_target.",
                code="missing_required_field",
                field_name="filters",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="batch",
            resource_type="folder",
            target=None,
            new_target=request.new_target,
            filters=dict(request.filters),
            flow_type=None,
            batch_action="copy",
            batch_targets=[],
            rename_template=None,
            content=None,
            edit_mode=None,
        )

    if template_name == "rename_files_with_template":
        if not _has_named_filter(request.filters) or not request.rename_template:
            raise StructuredRequestError(
                "rename_files_with_template requires filters and rename_template.",
                code="missing_required_field",
                field_name="rename_template",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="flow",
            resource_type="file",
            target=None,
            new_target=None,
            filters=dict(request.filters),
            flow_type="search_then_rename",
            batch_action=None,
            batch_targets=[],
            rename_template=request.rename_template,
            content=None,
            edit_mode=None,
        )

    if template_name == "append_to_files_by_name":
        if not _has_named_filter(request.filters) or not request.content:
            raise StructuredRequestError(
                "append_to_files_by_name requires filters and content.",
                code="missing_required_field",
                field_name="content",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="flow",
            resource_type="file",
            target=None,
            new_target=None,
            filters=dict(request.filters),
            flow_type="search_then_edit",
            batch_action=None,
            batch_targets=[],
            rename_template=None,
            content=request.content,
            edit_mode="append",
        )

    if template_name == "move_recent_files_to_folder":
        if not request.filters.get("modified_within_days") or not request.new_target:
            raise StructuredRequestError(
                "move_recent_files_to_folder requires filters.modified_within_days and new_target.",
                code="missing_required_field",
                field_name="filters",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="flow",
            resource_type="file",
            target=None,
            new_target=request.new_target,
            filters=dict(request.filters),
            flow_type="search_then_move",
            batch_action=None,
            batch_targets=[],
            rename_template=None,
            content=None,
            edit_mode=None,
        )

    if template_name == "copy_files_by_content":
        if not request.filters.get("content_contains") or not request.new_target:
            raise StructuredRequestError(
                "copy_files_by_content requires filters.content_contains and new_target.",
                code="missing_required_field",
                field_name="filters",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="batch",
            resource_type="file",
            target=None,
            new_target=request.new_target,
            filters=dict(request.filters),
            flow_type=None,
            batch_action="copy",
            batch_targets=[],
            rename_template=None,
            content=None,
            edit_mode=None,
        )

    if template_name == "replace_in_files_by_suffix":
        if not _has_search_filter(request.filters) or not request.content:
            raise StructuredRequestError(
                "replace_in_files_by_suffix requires filters and content.",
                code="missing_required_field",
                field_name="content",
            )
        return StructuredRequest(
            schema_version=request.schema_version,
            action="flow",
            resource_type="file",
            target=None,
            new_target=None,
            filters=dict(request.filters),
            flow_type="search_then_edit_replace",
            batch_action=None,
            batch_targets=[],
            rename_template=None,
            content=request.content,
            edit_mode="replace",
        )

    raise StructuredRequestError(
        f"Template is not supported: {template_name}",
        code="unsupported_combination",
        field_name="target",
    )


def _rule_definition_from_payload(name: str, payload: Dict[str, object]) -> RuleDefinition:
    try:
        request_payload = payload["request"]
        created_at = str(payload["created_at"])
        updated_at = str(payload["updated_at"])
        summary = str(payload.get("summary", ""))
        version = str(payload.get("version", RULE_DEFINITION_VERSION))
    except KeyError as exc:
        raise StructuredRequestError(
            f"Rule definition is missing required field: {exc}",
            code="invalid_structured_payload",
        ) from exc
    if not isinstance(request_payload, dict):
        raise StructuredRequestError(
            "Rule definition request payload must be a dictionary.",
            code="invalid_structured_payload",
            field_name="content",
        )
    versions_payload = payload.get("versions", [])
    versions: List[Dict[str, object]] = []
    if isinstance(versions_payload, list):
        for item in versions_payload:
            if isinstance(item, dict):
                versions.append(dict(item))
    source_payload = payload.get("source", {})
    source = dict(source_payload) if isinstance(source_payload, dict) else _rule_source_payload()
    schedule_payload = payload.get("schedule", {})
    if isinstance(schedule_payload, dict):
        schedule = _normalize_rule_schedule_payload(schedule_payload)
    else:
        schedule = {}
    if not versions:
        request = validate_structured_request(StructuredRequest(**request_payload))
        versions = [
            _rule_version_payload(
                version_id=1,
                request=request,
                created_at=created_at,
                summary=summary or _rule_summary(name, request),
                source=source,
                change_reason="initial_import",
            )
        ]
    current_version = payload.get("current_version", versions[-1].get("version_id", 1))
    version_count = payload.get("version_count", len(versions))
    return RuleDefinition(
        version=version,
        name=name,
        request=request_payload,
        created_at=created_at,
        updated_at=updated_at,
        summary=summary,
        action=str(payload.get("action", "")),
        resource_type=str(payload.get("resource_type", "")),
        flow_type=str(payload.get("flow_type", "")),
        batch_action=str(payload.get("batch_action", "")),
        filter_keys=[
            str(item)
            for item in payload.get("filter_keys", [])
            if isinstance(item, str) and item
        ],
        current_version=int(current_version),
        version_count=int(version_count),
        versions=versions,
        enabled=bool(payload.get("enabled", False)),
        schedule=schedule,
        source=source,
        last_run=(
            dict(payload.get("last_run", {}))
            if isinstance(payload.get("last_run"), dict)
            else {}
        ),
        last_execution=(
            dict(payload.get("last_execution", {}))
            if isinstance(payload.get("last_execution"), dict)
            else {}
        ),
    )


def load_rule_definition(base: Path, name: str) -> Optional[RuleDefinition]:
    normalized_base = resolve_base(str(base))
    cleaned_name = name.strip() if isinstance(name, str) else ""
    if not cleaned_name:
        return None
    path = _rule_path(normalized_base, cleaned_name)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    try:
        return _rule_definition_from_payload(cleaned_name, payload)
    except StructuredRequestError:
        return None


def _write_rule_definition(base: Path, definition: RuleDefinition) -> None:
    normalized_base = resolve_base(str(base))
    rules_dir = _ensure_rules_dir(normalized_base)
    path = rules_dir / f"{definition.name}.json"
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(definition.to_dict(), indent=2), encoding="utf-8")
    temp_path.replace(path)


def list_rules(base: Path) -> OperationResult:
    normalized_base = resolve_base(str(base))
    rules_dir = _rules_dir(normalized_base)
    if not rules_dir.exists():
        return OperationResult(
            action="list",
            success=True,
            message="Listed 0 rule(s).",
            path=str(rules_dir),
            items=0,
            metadata={"rules": [], "rule_count": 0},
        )
    rules: List[Dict[str, object]] = []
    for path in sorted(rules_dir.glob("*.json")):
        definition = load_rule_definition(normalized_base, path.stem)
        if definition is not None:
            rules.append(definition.to_dict())
    return OperationResult(
        action="list",
        success=True,
        message=f"Listed {len(rules)} rule(s).",
        path=str(rules_dir),
        items=len(rules),
        metadata={"rules": rules, "rule_count": len(rules)},
    )


def show_rule(base: Path, name: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    if not isinstance(name, str) or not name.strip():
        return OperationResult(
            action="show",
            success=False,
            message="Rule lookup requires a non-empty rule name.",
            path=str(_rules_dir(normalized_base)),
        )
    path = _rule_path(normalized_base, name.strip())
    if not path.exists():
        return OperationResult(
            action="show",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(path),
        )
    definition = load_rule_definition(normalized_base, name.strip())
    if definition is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Failed to load rule {name.strip()}: definition is invalid or unreadable.",
            path=str(path),
        )
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded rule {name.strip()}.",
        path=str(path),
        metadata={"rule": definition.to_dict()},
    )


def save_rule(
    base: Path,
    name: str,
    serialized_request: str,
    *,
    enabled: Optional[bool] = None,
    schedule: Optional[Dict[str, object]] = None,
    source_kind: str = "direct",
    source_name: str = "",
    change_reason: str = "manual_update",
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    cleaned_name = name.strip()
    if not cleaned_name:
        return OperationResult(
            action="create",
            success=False,
            message="Rule creation requires a non-empty rule name.",
            path=str(_rules_dir(normalized_base)),
        )
    if "/" in cleaned_name or "\\" in cleaned_name:
        return OperationResult(
            action="create",
            success=False,
            message="Rule names must be a single entry name.",
            path=str(_rules_dir(normalized_base)),
        )
    try:
        request_payload = json.loads(serialized_request)
    except json.JSONDecodeError as exc:
        return OperationResult(
            action="create",
            success=False,
            message=f"Rule definition content must be valid JSON: {exc}",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    if not isinstance(request_payload, dict):
        return OperationResult(
            action="create",
            success=False,
            message="Rule definition content must be a JSON object.",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    try:
        request = validate_structured_request(StructuredRequest(**request_payload))
    except (TypeError, StructuredRequestError) as exc:
        return OperationResult(
            action="create",
            success=False,
            message=f"Rule definition content is invalid: {exc}",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    if request.action not in {"batch", "flow"}:
        return OperationResult(
            action="create",
            success=False,
            message="Rule definitions currently support only batch and flow requests.",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    if request.resource_type not in {"file", "folder"}:
        return OperationResult(
            action="create",
            success=False,
            message="Rule definitions currently support only file or folder resources.",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    if not request.filters:
        return OperationResult(
            action="create",
            success=False,
            message="Rule definitions require non-empty filters so they can be reused safely.",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    source = _rule_source_payload(kind=source_kind, name=source_name)
    existing = load_rule_definition(normalized_base, cleaned_name)
    effective_source = (
        dict(existing.source)
        if existing is not None and not source.get("name")
        else source
    )
    created_at = existing.created_at if existing is not None else _timestamp()
    updated_at = _timestamp()
    summary = _rule_summary(cleaned_name, request)
    versions = list(existing.versions) if existing is not None else []
    current_version = existing.current_version if existing is not None else 1
    if existing is None or existing.request != request.to_dict():
        next_version = (
            max(
                (
                    int(version_payload.get("version_id", 0))
                    for version_payload in versions
                    if isinstance(version_payload, dict)
                ),
                default=0,
            )
            + 1
        )
        current_version = next_version
        versions.append(
            _rule_version_payload(
                version_id=next_version,
                request=request,
                created_at=updated_at,
                summary=summary,
                source=effective_source,
                change_reason=change_reason,
            )
        )
    enabled_value = existing.enabled if existing is not None else False
    if enabled is not None:
        enabled_value = bool(enabled)
    try:
        schedule_value = (
            _normalize_rule_schedule_payload(schedule)
            if schedule is not None
            else dict(existing.schedule) if existing is not None else {}
        )
    except StructuredRequestError as exc:
        return OperationResult(
            action="create",
            success=False,
            message=f"Rule schedule is invalid: {exc}",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    if enabled_value and schedule is not None and schedule_value and not schedule_value.get("next_run_at"):
        schedule_value["next_run_at"] = updated_at
    definition = RuleDefinition(
        version=RULE_DEFINITION_VERSION,
        name=cleaned_name,
        request=request.to_dict(),
        created_at=created_at,
        updated_at=updated_at,
        summary=summary,
        action=request.action,
        resource_type=request.resource_type,
        flow_type=request.flow_type or "",
        batch_action=request.batch_action or "",
        filter_keys=sorted(request.filters.keys()),
        current_version=current_version,
        version_count=len(versions),
        versions=versions,
        enabled=enabled_value,
        schedule=schedule_value,
        source=effective_source,
        last_run=dict(existing.last_run) if existing is not None else {},
        last_execution=dict(existing.last_execution) if existing is not None else {},
    )
    try:
        _write_rule_definition(normalized_base, definition)
    except OSError as exc:
        return OperationResult(
            action="create",
            success=False,
            message=f"Failed to persist rule {cleaned_name}: {exc}",
            path=str(_rule_path(normalized_base, cleaned_name)),
        )
    return OperationResult(
        action="create",
        success=True,
        message=f"Saved rule: {cleaned_name}",
        changed=True,
        path=str(_rule_path(normalized_base, cleaned_name)),
        metadata={"rule": definition.to_dict()},
    )


def enable_rule(
    base: Path,
    name: str,
    *,
    schedule: Optional[Dict[str, object]] = None,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(_rule_path(normalized_base, name.strip())),
        )
    try:
        schedule_payload = (
            _normalize_rule_schedule_payload(schedule)
            if schedule is not None
            else dict(definition.schedule)
        )
    except StructuredRequestError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule schedule is invalid: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    updated = replace(
        definition,
        updated_at=_timestamp(),
        enabled=True,
        schedule=schedule_payload,
    )
    try:
        _write_rule_definition(normalized_base, updated)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to enable rule {definition.name}: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    return OperationResult(
        action="edit",
        success=True,
        message=f"Enabled rule: {definition.name}",
        changed=True,
        path=str(_rule_path(normalized_base, definition.name)),
        metadata={"rule": updated.to_dict()},
    )


def disable_rule(base: Path, name: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(_rule_path(normalized_base, name.strip())),
        )
    updated = replace(
        definition,
        updated_at=_timestamp(),
        enabled=False,
    )
    try:
        _write_rule_definition(normalized_base, updated)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to disable rule {definition.name}: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    return OperationResult(
        action="edit",
        success=True,
        message=f"Disabled rule: {definition.name}",
        changed=True,
        path=str(_rule_path(normalized_base, definition.name)),
        metadata={"rule": updated.to_dict()},
    )


def diff_rule_versions(
    base: Path,
    name: str,
    *,
    from_version: int,
    to_version: int,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(_rule_path(normalized_base, name.strip())),
        )
    version_map = {
        int(version_payload.get("version_id", 0)): version_payload
        for version_payload in definition.versions
        if isinstance(version_payload, dict)
    }
    left = version_map.get(from_version)
    right = version_map.get(to_version)
    if left is None or right is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Requested rule versions were not found for {definition.name}.",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    left_request = dict(left.get("request", {})) if isinstance(left.get("request"), dict) else {}
    right_request = dict(right.get("request", {})) if isinstance(right.get("request"), dict) else {}
    changed_fields: Dict[str, Dict[str, object]] = {}
    for key in sorted(set(left_request) | set(right_request)):
        if left_request.get(key) != right_request.get(key):
            changed_fields[key] = {
                "from": left_request.get(key),
                "to": right_request.get(key),
            }
    return OperationResult(
        action="show",
        success=True,
        message=(
            f"Compared rule {definition.name} version {from_version} to version {to_version}."
        ),
        path=str(_rule_path(normalized_base, definition.name)),
        metadata={
            "rule_name": definition.name,
            "from_version": from_version,
            "to_version": to_version,
            "changed_fields": changed_fields,
            "changed": bool(changed_fields),
        },
    )


def rollback_rule_version(base: Path, name: str, version_id: int) -> OperationResult:
    normalized_base = resolve_base(str(base))
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(_rule_path(normalized_base, name.strip())),
        )
    version_payload = next(
        (
            payload
            for payload in definition.versions
            if isinstance(payload, dict) and int(payload.get("version_id", 0)) == version_id
        ),
        None,
    )
    if version_payload is None:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule version {version_id} was not found for {definition.name}.",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    request_payload = version_payload.get("request")
    if not isinstance(request_payload, dict):
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule version {version_id} is malformed for {definition.name}.",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    try:
        request = validate_structured_request(StructuredRequest(**request_payload))
    except (TypeError, StructuredRequestError) as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule version {version_id} is invalid for {definition.name}: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    updated_at = _timestamp()
    next_version = max(
        (
            int(version_item.get("version_id", 0))
            for version_item in definition.versions
            if isinstance(version_item, dict)
        ),
        default=0,
    ) + 1
    new_version_payload = _rule_version_payload(
        version_id=next_version,
        request=request,
        created_at=updated_at,
        summary=_rule_summary(definition.name, request),
        source=dict(definition.source),
        change_reason=f"rollback_to_v{version_id}",
    )
    updated = replace(
        definition,
        request=request.to_dict(),
        updated_at=updated_at,
        summary=_rule_summary(definition.name, request),
        action=request.action,
        resource_type=request.resource_type,
        flow_type=request.flow_type or "",
        batch_action=request.batch_action or "",
        filter_keys=sorted(request.filters.keys()),
        current_version=next_version,
        version_count=len(definition.versions) + 1,
        versions=list(definition.versions) + [new_version_payload],
    )
    try:
        _write_rule_definition(normalized_base, updated)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to roll back rule {definition.name}: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    return OperationResult(
        action="edit",
        success=True,
        message=f"Rolled back rule {definition.name} to version {version_id}.",
        changed=True,
        path=str(_rule_path(normalized_base, definition.name)),
        metadata={"rule": updated.to_dict(), "rolled_back_to_version": version_id},
    )


def update_rule_runtime_state(
    base: Path,
    name: str,
    *,
    last_run: Optional[Dict[str, object]] = None,
    last_execution: Optional[Dict[str, object]] = None,
    schedule: Optional[Dict[str, object]] = None,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(_rule_path(normalized_base, name.strip())),
        )
    updated = replace(
        definition,
        schedule=dict(schedule) if isinstance(schedule, dict) else dict(definition.schedule),
        last_run=dict(last_run) if isinstance(last_run, dict) else dict(definition.last_run),
        last_execution=(
            dict(last_execution)
            if isinstance(last_execution, dict)
            else dict(definition.last_execution)
        ),
    )
    try:
        _write_rule_definition(normalized_base, updated)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to update runtime state for rule {definition.name}: {exc}",
            path=str(_rule_path(normalized_base, definition.name)),
        )
    return OperationResult(
        action="edit",
        success=True,
        message=f"Updated runtime state for rule {definition.name}.",
        changed=True,
        path=str(_rule_path(normalized_base, definition.name)),
        metadata={"rule": updated.to_dict()},
    )


def materialize_rule_request(
    base: Path,
    name: str,
    overrides: Optional[StructuredRequest] = None,
) -> StructuredRequest:
    result = show_rule(base, name)
    if not result.success:
        raise StructuredRequestError(
            result.message,
            code="unsupported_combination",
            field_name="target",
        )
    rule_payload = result.metadata.get("rule")
    if not isinstance(rule_payload, dict):
        raise StructuredRequestError(
            f"Rule payload is unavailable for {name}.",
            code="invalid_structured_payload",
            field_name="target",
        )
    request_payload = rule_payload.get("request")
    if not isinstance(request_payload, dict):
        raise StructuredRequestError(
            f"Rule request payload is unavailable for {name}.",
            code="invalid_structured_payload",
            field_name="target",
        )
    try:
        request = validate_structured_request(StructuredRequest(**request_payload))
    except (TypeError, StructuredRequestError) as exc:
        raise StructuredRequestError(
            f"Rule {name} is malformed: {exc}",
            code="invalid_structured_payload",
            field_name="target",
        ) from exc
    if overrides is None:
        return request

    try:
        return validate_structured_request(
            StructuredRequest(
                schema_version=request.schema_version,
                action=request.action,
                resource_type=request.resource_type,
                target=request.target,
                new_target=(
                    overrides.new_target
                    if overrides.new_target is not None
                    else request.new_target
                ),
                filters=dict(overrides.filters) if overrides.filters else dict(request.filters),
                flow_type=request.flow_type,
                batch_action=request.batch_action,
                batch_targets=list(request.batch_targets),
                rename_template=(
                    overrides.rename_template
                    if overrides.rename_template is not None
                    else request.rename_template
                ),
                content=overrides.content if overrides.content is not None else request.content,
                edit_mode=(
                    overrides.edit_mode
                    if overrides.edit_mode is not None
                    else request.edit_mode
                ),
            )
        )
    except StructuredRequestError as exc:
        raise StructuredRequestError(
            f"Rule {name} could not apply the requested overrides: {exc}",
            code=exc.code,
            field_name=exc.field_name,
        ) from exc
