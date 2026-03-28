from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

from folder_core.operations import OperationResult, search_files, search_folders

from .intents import SUPPORTED_ACTIONS, SUPPORTED_BATCH_ACTIONS, SUPPORTED_FLOW_TYPES, SUPPORTED_RESOURCE_TYPES
from .structured_request import StructuredRequest, StructuredRequestError, validate_structured_request
from .task_catalog import materialize_rule_request, materialize_template_request


PLANNER_VERSION = "1.0"
PLANNER_SOURCE = "generic_intent_planner_v1"
LOW_RISK_ACTIONS = {"list", "show", "create", "search", "confirm"}
MEDIUM_RISK_ACTIONS = {"copy", "undo", "retry"}
HIGH_RISK_ACTIONS = {"rename", "delete", "move", "edit", "batch", "redo", "replay", "compensate"}
SUPPORTED_RISK_LEVELS = {"low", "medium", "high"}


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    action: str
    resource_type: str
    arguments: Dict[str, object]
    risk_level: str
    requires_confirmation: bool
    summary: str
    bind_output: str = ""
    targets_from: str = ""


@dataclass(frozen=True)
class PlannerOutput:
    plan_version: str
    planner_source: str
    action: str
    resource_type: str
    flow_type: str = ""
    steps: List[PlanStep] = field(default_factory=list)
    risk_level: str = "low"
    requires_confirmation: bool = False
    dry_run: bool = True
    summary: str = ""
    is_multi_step: bool = False
    planner_hints: Dict[str, object] = field(default_factory=dict)


def _resolve_base(base: str) -> str:
    return str(Path(base).expanduser().resolve())


def _risk_level_for_action(action: str) -> str:
    if action in HIGH_RISK_ACTIONS:
        return "high"
    if action in MEDIUM_RISK_ACTIONS:
        return "medium"
    if action in LOW_RISK_ACTIONS:
        return "low"
    return "medium"


def _exclude_destination_descendants(targets: List[str], destination: Optional[str]) -> List[str]:
    if not destination:
        return list(targets)
    destination_parts = Path(destination).parts
    if not destination_parts:
        return list(targets)
    filtered: List[str] = []
    for target in targets:
        target_parts = Path(target).parts
        if (
            len(target_parts) > len(destination_parts)
            and tuple(target_parts[: len(destination_parts)]) == tuple(destination_parts)
        ):
            continue
        filtered.append(target)
    return filtered


def _search_result(resource_type: str, filters: Dict[str, str], base: str) -> OperationResult:
    if resource_type == "file":
        return search_files(Path(base), filters)
    return search_folders(Path(base), filters)


def _materialize_batch_targets(
    request: StructuredRequest,
    base: str,
) -> tuple[List[str], str, Dict[str, object]]:
    if request.batch_targets:
        return (
            list(request.batch_targets),
            "explicit_targets",
            {
                "match_count": len(request.batch_targets),
                "matches": [{"path": target} for target in request.batch_targets],
                "filters": {},
                "scanned_count": len(request.batch_targets),
                "recursive": False,
                "limit": None,
                "truncated": False,
            },
        )

    filters = dict(request.filters)
    if not filters:
        return [], "explicit_targets", {
            "match_count": 0,
            "matches": [],
            "filters": {},
            "scanned_count": 0,
            "recursive": False,
            "limit": None,
            "truncated": False,
        }

    result = _search_result(request.resource_type, filters, base)
    targets = list(result.files if request.resource_type == "file" else result.folders)
    if request.batch_action in {"move", "copy"}:
        targets = _exclude_destination_descendants(targets, request.new_target)
    metadata = dict(result.metadata)
    metadata["match_count"] = len(targets)
    metadata["matches"] = [
        match for match in metadata.get("matches", [])
        if isinstance(match, dict) and str(match.get("path", "")) in set(targets)
    ]
    return targets, "materialized_filters", metadata


def _materialize_search_targets(resource_type: str, filters: Dict[str, str], base: str) -> List[str]:
    result = _search_result(resource_type, filters, base)
    return list(result.files if resource_type == "file" else result.folders)


def _parse_bool_field(value: object, *, default: bool) -> Optional[bool]:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return None


def _with_summary_prefix(plan: PlannerOutput, prefix: str) -> PlannerOutput:
    prefixed_steps = [
        replace(step, summary=f"{prefix}: {step.summary}" if step.summary else prefix)
        for step in plan.steps
    ]
    return PlannerOutput(
        plan_version=plan.plan_version,
        planner_source=plan.planner_source,
        action=plan.action,
        resource_type=plan.resource_type,
        flow_type=plan.flow_type,
        steps=prefixed_steps,
        risk_level=plan.risk_level,
        requires_confirmation=plan.requires_confirmation,
        dry_run=plan.dry_run,
        summary=f"{prefix}: {plan.summary}" if plan.summary else prefix,
        is_multi_step=plan.is_multi_step,
        planner_hints=dict(plan.planner_hints),
    )


def _filter_key_summary(filters: Dict[str, object]) -> List[str]:
    return sorted(str(key) for key, value in filters.items() if value is not None and value != "")


def planner_output_from_payload(payload: Dict[str, object]) -> Optional[PlannerOutput]:
    try:
        steps_raw = payload["steps"]
    except KeyError:
        return None
    if not isinstance(steps_raw, list):
        return None
    if not steps_raw:
        return None

    steps: List[PlanStep] = []
    for index, raw_step in enumerate(steps_raw, start=1):
        if not isinstance(raw_step, dict):
            return None
        action = str(raw_step.get("action", "")).strip().lower()
        resource_type = str(raw_step.get("resource_type", "")).strip().lower()
        arguments = raw_step.get("arguments", {})
        if (
            not action
            or action not in SUPPORTED_ACTIONS
            or not resource_type
            or resource_type not in SUPPORTED_RESOURCE_TYPES
            or not isinstance(arguments, dict)
        ):
            return None
        risk_level = str(raw_step.get("risk_level", "medium")).strip().lower() or "medium"
        if risk_level not in SUPPORTED_RISK_LEVELS:
            return None
        summary = str(raw_step.get("summary", "")).strip()
        step_id = str(raw_step.get("step_id", f"step-{index}")).strip() or f"step-{index}"
        requires_confirmation = _parse_bool_field(
            raw_step.get("requires_confirmation", False),
            default=False,
        )
        if requires_confirmation is None:
            return None
        bind_output = str(raw_step.get("bind_output", "") or "")
        targets_from = str(raw_step.get("targets_from", "") or "")
        batch_action = arguments.get("batch_action")
        if batch_action is not None and batch_action not in SUPPORTED_BATCH_ACTIONS:
            return None
        steps.append(
            PlanStep(
                step_id=step_id,
                action=action,
                resource_type=resource_type,
                arguments=dict(arguments),
                risk_level=risk_level,
                requires_confirmation=requires_confirmation,
                summary=summary,
                bind_output=bind_output,
                targets_from=targets_from,
            )
        )

    action = str(payload.get("action", "")).strip().lower()
    resource_type = str(payload.get("resource_type", "")).strip().lower()
    if (
        not action
        or action not in SUPPORTED_ACTIONS
        or not resource_type
        or resource_type not in SUPPORTED_RESOURCE_TYPES
    ):
        return None
    flow_type = str(payload.get("flow_type", "") or "")
    if action == "flow" and flow_type not in SUPPORTED_FLOW_TYPES:
        return None
    if action != "flow" and flow_type:
        return None
    risk_level = str(payload.get("risk_level", "medium")).strip().lower() or "medium"
    if risk_level not in SUPPORTED_RISK_LEVELS:
        return None
    requires_confirmation = _parse_bool_field(
        payload.get("requires_confirmation", False),
        default=False,
    )
    dry_run = _parse_bool_field(payload.get("dry_run", True), default=True)
    is_multi_step = _parse_bool_field(
        payload.get("is_multi_step", False),
        default=False,
    )
    if requires_confirmation is None or dry_run is None or is_multi_step is None:
        return None
    if action == "flow" and not is_multi_step:
        return None
    if action != "flow" and is_multi_step:
        return None

    return PlannerOutput(
        plan_version=str(payload.get("plan_version", PLANNER_VERSION)),
        planner_source=str(payload.get("planner_source", PLANNER_SOURCE)),
        action=action,
        resource_type=resource_type,
        flow_type=flow_type,
        steps=steps,
        risk_level=risk_level,
        requires_confirmation=requires_confirmation,
        dry_run=dry_run,
        summary=str(payload.get("summary", "")),
        is_multi_step=is_multi_step,
        planner_hints=dict(payload.get("planner_hints", {})) if isinstance(payload.get("planner_hints"), dict) else {},
    )


def build_plan(
    request: StructuredRequest,
    cwd: str,
    execute: bool,
    force: bool,
    planner_hints: Optional[Dict[str, object]] = None,
) -> PlannerOutput:
    request = validate_structured_request(request)

    base = _resolve_base(cwd)
    normalized_hints = dict(planner_hints) if isinstance(planner_hints, dict) else {}

    if request.action == "apply" and request.resource_type == "rule":
        materialized_request = materialize_rule_request(base, request.target or "", request)
        return _with_summary_prefix(
            build_plan(materialized_request, cwd, execute, force, planner_hints=normalized_hints),
            f"rule {request.target or ''}",
        )

    if request.action == "apply" and request.resource_type == "template":
        materialized_request = materialize_template_request(request)
        return _with_summary_prefix(
            build_plan(materialized_request, cwd, execute, force, planner_hints=normalized_hints),
            f"template {request.target or ''}",
        )

    risk_level = _risk_level_for_action(request.action)
    requires_confirmation = risk_level == "high"

    if request.resource_type in {"rule", "template", "orchestration"}:
        summary = f"{request.action} {request.resource_type}"
        if request.target:
            summary += f" {request.target}"
        step = PlanStep(
            step_id="step-1",
            action=request.action,
            resource_type=request.resource_type,
            arguments={
                "base": base,
                "target": request.target,
                "new_target": request.new_target,
                "filters": dict(request.filters),
                "batch_action": request.batch_action,
                "batch_targets": list(request.batch_targets),
                "rename_template": request.rename_template,
                "content": request.content,
                "edit_mode": request.edit_mode,
                "force": force,
                "dry_run": not execute,
            },
            risk_level=risk_level,
            requires_confirmation=requires_confirmation,
            summary=summary,
        )
        return PlannerOutput(
            plan_version=PLANNER_VERSION,
            planner_source=PLANNER_SOURCE,
            action=request.action,
            resource_type=request.resource_type,
            steps=[step],
            risk_level=risk_level,
            requires_confirmation=requires_confirmation,
            dry_run=not execute,
            summary=summary,
            is_multi_step=False,
            planner_hints=normalized_hints,
        )

    if request.action == "flow":
        search_result = _search_result(request.resource_type, dict(request.filters), base)
        preview_targets = list(
            search_result.files if request.resource_type == "file" else search_result.folders
        )
        flow_type = request.flow_type or ""
        if flow_type == "search_then_move":
            batch_action = "move"
        elif flow_type == "search_then_copy":
            batch_action = "copy"
        elif flow_type == "search_then_rename":
            batch_action = "rename"
        elif flow_type in {"search_then_edit", "search_then_edit_replace", "search_then_edit_write"}:
            batch_action = "edit"
        else:
            batch_action = "delete"
        if batch_action in {"move", "copy"}:
            preview_targets = _exclude_destination_descendants(preview_targets, request.new_target)
        preview_target_paths = set(preview_targets)
        preview_metadata = dict(search_result.metadata)
        preview_metadata["match_count"] = len(preview_targets)
        preview_metadata["matches"] = [
            match for match in preview_metadata.get("matches", [])
            if isinstance(match, dict) and str(match.get("path", "")) in preview_target_paths
        ]
        flow_risk_level = "high"
        flow_requires_confirmation = True
        preview_target_count = len(preview_targets)
        preview_target_sample = preview_targets[:10]
        filter_keys = _filter_key_summary(request.filters)
        search_summary = (
            f"search {request.resource_type} in {base} filter_keys={filter_keys}"
        )
        if not execute:
            search_summary += " (dry-run)"
        batch_summary = (
            f"{batch_action} matched {request.resource_type} from search_results"
        )
        if request.new_target:
            batch_summary += f" to {request.new_target}"
        if request.rename_template:
            batch_summary += f" rename_template={request.rename_template}"
        if request.edit_mode:
            batch_summary += f" edit_mode={request.edit_mode}"
        if request.content is not None:
            batch_summary += f" content_length={len(request.content)}"
        batch_summary += f" preview_target_count={preview_target_count}"
        if batch_action == "delete":
            batch_summary += " delete_mode=trash"
        batch_summary += " confirmation-required"
        if not execute:
            batch_summary += " (dry-run)"

        search_step = PlanStep(
            step_id="step-1",
            action="search",
            resource_type=request.resource_type,
            arguments={
                "base": base,
                "target": request.target,
                "new_target": None,
                "filters": dict(request.filters),
                "batch_action": None,
                "batch_targets": [],
                "rename_template": None,
                "content": None,
                "edit_mode": None,
                "preview_target_count": preview_target_count,
                "preview_targets": preview_target_sample,
                "search_metadata": preview_metadata,
                "force": False,
                "dry_run": not execute,
            },
            bind_output="search_results",
            risk_level="low",
            requires_confirmation=False,
            summary=search_summary,
        )
        batch_step = PlanStep(
            step_id="step-2",
            action="batch",
            resource_type=request.resource_type,
            arguments={
                "base": base,
                "target": None,
                "new_target": request.new_target,
                "filters": dict(request.filters),
                "batch_action": batch_action,
                "batch_targets": [],
                "target_list": preview_targets,
                "selection_source": "bound_search_results",
                "source_filters": dict(request.filters),
                "destination": request.new_target,
                "delete_mode": "trash" if batch_action == "delete" else "",
                "rename_template": request.rename_template,
                "content": request.content,
                "edit_mode": request.edit_mode,
                "preview_target_count": preview_target_count,
                "preview_targets": preview_target_sample,
                "search_metadata": preview_metadata,
                "force": force,
                "dry_run": not execute,
            },
            targets_from="search_results",
            risk_level=flow_risk_level,
            requires_confirmation=flow_requires_confirmation,
            summary=batch_summary,
        )
        summary = (
            f"{flow_type} {request.resource_type} in {base} filter_keys={filter_keys}"
        )
        if request.new_target:
            summary += f" new_target={request.new_target}"
        if request.rename_template:
            summary += f" rename_template={request.rename_template}"
        if request.edit_mode:
            summary += f" edit_mode={request.edit_mode}"
        if request.content is not None:
            summary += f" content_length={len(request.content)}"
        summary += f" preview_target_count={preview_target_count}"
        if not execute:
            summary += " (dry-run)"

        return PlannerOutput(
            plan_version=PLANNER_VERSION,
            planner_source=PLANNER_SOURCE,
            action="flow",
            resource_type=request.resource_type,
            flow_type=flow_type,
            steps=[search_step, batch_step],
            risk_level=flow_risk_level,
            requires_confirmation=flow_requires_confirmation,
            dry_run=not execute,
            summary=summary,
            is_multi_step=True,
            planner_hints=normalized_hints,
        )

    arguments: Dict[str, object] = {
        "base": base,
        "target": request.target,
        "new_target": request.new_target,
        "filters": dict(request.filters),
        "batch_action": request.batch_action,
        "batch_targets": list(request.batch_targets),
        "rename_template": request.rename_template,
        "content": request.content,
        "edit_mode": request.edit_mode,
        "force": force,
        "dry_run": not execute,
    }

    if request.action == "batch":
        target_list, selection_source, selection_metadata = _materialize_batch_targets(request, base)
        arguments["target_list"] = target_list
        arguments["selection_source"] = selection_source
        arguments["source_filters"] = dict(request.filters)
        arguments["destination"] = request.new_target
        arguments["preview_target_count"] = len(target_list)
        arguments["preview_targets"] = target_list[:10]
        arguments["search_metadata"] = selection_metadata
    elif request.action == "search":
        search_result = _search_result(request.resource_type, dict(request.filters), base)
        matched_targets = list(
            search_result.files if request.resource_type == "file" else search_result.folders
        )
        arguments["preview_target_count"] = len(matched_targets)
        arguments["preview_targets"] = matched_targets[:10]
        arguments["search_metadata"] = dict(search_result.metadata)

    summary = f"{request.action} {request.resource_type} in {base}"
    if request.target:
        summary += f" target={request.target}"
    if request.new_target:
        summary += f" new_target={request.new_target}"
    if request.filters:
        summary += f" filter_keys={_filter_key_summary(request.filters)}"
    if request.batch_action:
        summary += f" batch_action={request.batch_action}"
    if request.batch_targets:
        summary += f" batch_target_count={len(request.batch_targets)}"
    if request.action == "batch":
        summary += f" target_count={len(arguments.get('target_list', []))}"
    if request.rename_template:
        summary += f" rename_template={request.rename_template}"
    if request.action == "batch" and request.batch_action in {"rename", "edit"}:
        summary += f" target_count={len(arguments.get('target_list', []))}"
    if request.edit_mode:
        summary += f" edit_mode={request.edit_mode}"
    if request.content is not None:
        summary += f" content_length={len(request.content)}"
    if force:
        summary += " force=True"
    if requires_confirmation:
        summary += " confirmation-required"
    if not execute:
        summary += " (dry-run)"

    step = PlanStep(
        step_id="step-1",
        action=request.action,
        resource_type=request.resource_type,
        arguments=arguments,
        bind_output="",
        targets_from="",
        risk_level=risk_level,
        requires_confirmation=requires_confirmation,
        summary=summary,
    )

    return PlannerOutput(
        plan_version=PLANNER_VERSION,
        planner_source=PLANNER_SOURCE,
        action=request.action,
        resource_type=request.resource_type,
        flow_type="",
        steps=[step],
        risk_level=risk_level,
        requires_confirmation=requires_confirmation,
        dry_run=not execute,
        summary=summary,
        is_multi_step=False,
        planner_hints=normalized_hints,
    )
