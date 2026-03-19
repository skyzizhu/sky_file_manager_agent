from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

from folder_core.operations import search_files, search_folders

from .intents import AgentIntent


PLANNER_VERSION = "1.0"
PLANNER_SOURCE = "generic_intent_planner_v1"
LOW_RISK_ACTIONS = {"list", "show", "create", "search"}
MEDIUM_RISK_ACTIONS = {"copy", "undo"}
HIGH_RISK_ACTIONS = {"rename", "delete", "move", "edit", "batch"}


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


def _materialize_batch_targets(intent: AgentIntent, base: str) -> tuple[List[str], str]:
    if intent.batch_targets:
        return list(intent.batch_targets), "explicit_targets"

    filters = dict(intent.filters)
    if not filters:
        return [], "explicit_targets"

    if intent.resource_type == "file":
        result = search_files(Path(base), filters)
        return list(result.files), "materialized_filters"

    result = search_folders(Path(base), filters)
    return list(result.folders), "materialized_filters"


def _materialize_search_targets(resource_type: str, filters: Dict[str, str], base: str) -> List[str]:
    if resource_type == "file":
        return list(search_files(Path(base), filters).files)
    return list(search_folders(Path(base), filters).folders)


def build_plan(intent: AgentIntent, cwd: str, execute: bool, force: bool) -> PlannerOutput:
    if intent.action == "unknown":
        raise ValueError(intent.reason)

    base = _resolve_base(cwd)
    risk_level = _risk_level_for_action(intent.action)
    requires_confirmation = risk_level == "high"

    if intent.action == "flow":
        preview_targets = _materialize_search_targets(intent.resource_type, dict(intent.filters), base)
        flow_type = intent.flow_type or ""
        batch_action = "move" if flow_type == "search_then_move" else "delete"
        flow_risk_level = "high"
        flow_requires_confirmation = True
        search_summary = (
            f"search {intent.resource_type} in {base} filters={intent.filters}"
        )
        if not execute:
            search_summary += " (dry-run)"
        batch_summary = (
            f"{batch_action} matched {intent.resource_type} from search_results"
        )
        if intent.new_target:
            batch_summary += f" to {intent.new_target}"
        batch_summary += f" preview_targets={preview_targets}"
        if batch_action == "delete":
            batch_summary += " delete_mode=trash"
        batch_summary += " confirmation-required"
        if not execute:
            batch_summary += " (dry-run)"

        search_step = PlanStep(
            step_id="step-1",
            action="search",
            resource_type=intent.resource_type,
            arguments={
                "base": base,
                "target": intent.target,
                "new_target": None,
                "filters": dict(intent.filters),
                "batch_action": None,
                "batch_targets": [],
                "content": None,
                "edit_mode": None,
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
            resource_type=intent.resource_type,
            arguments={
                "base": base,
                "target": None,
                "new_target": intent.new_target,
                "filters": dict(intent.filters),
                "batch_action": batch_action,
                "batch_targets": [],
                "target_list": preview_targets,
                "selection_source": "bound_search_results",
                "source_filters": dict(intent.filters),
                "destination": intent.new_target,
                "delete_mode": "trash" if batch_action == "delete" else "",
                "content": None,
                "edit_mode": None,
                "force": force,
                "dry_run": not execute,
            },
            targets_from="search_results",
            risk_level=flow_risk_level,
            requires_confirmation=flow_requires_confirmation,
            summary=batch_summary,
        )
        summary = (
            f"{flow_type} {intent.resource_type} in {base} filters={intent.filters}"
        )
        if intent.new_target:
            summary += f" new_target={intent.new_target}"
        summary += f" preview_targets={preview_targets}"
        if not execute:
            summary += " (dry-run)"

        return PlannerOutput(
            plan_version=PLANNER_VERSION,
            planner_source=PLANNER_SOURCE,
            action="flow",
            resource_type=intent.resource_type,
            flow_type=flow_type,
            steps=[search_step, batch_step],
            risk_level=flow_risk_level,
            requires_confirmation=flow_requires_confirmation,
            dry_run=not execute,
            summary=summary,
            is_multi_step=True,
        )

    arguments: Dict[str, object] = {
        "base": base,
        "target": intent.target,
        "new_target": intent.new_target,
        "filters": dict(intent.filters),
        "batch_action": intent.batch_action,
        "batch_targets": list(intent.batch_targets),
        "content": intent.content,
        "edit_mode": intent.edit_mode,
        "force": force,
        "dry_run": not execute,
    }

    if intent.action == "batch":
        target_list, selection_source = _materialize_batch_targets(intent, base)
        arguments["target_list"] = target_list
        arguments["selection_source"] = selection_source
        arguments["source_filters"] = dict(intent.filters)
        arguments["destination"] = intent.new_target

    summary = f"{intent.action} {intent.resource_type} in {base}"
    if intent.target:
        summary += f" target={intent.target}"
    if intent.new_target:
        summary += f" new_target={intent.new_target}"
    if intent.filters:
        summary += f" filters={intent.filters}"
    if intent.batch_action:
        summary += f" batch_action={intent.batch_action}"
    if intent.batch_targets:
        summary += f" batch_targets={intent.batch_targets}"
    if intent.action == "batch":
        summary += f" target_list={arguments.get('target_list', [])}"
    if intent.edit_mode:
        summary += f" edit_mode={intent.edit_mode}"
    if intent.content is not None:
        summary += f" content_length={len(intent.content)}"
    if force:
        summary += " force=True"
    if requires_confirmation:
        summary += " confirmation-required"
    if not execute:
        summary += " (dry-run)"

    step = PlanStep(
        step_id="step-1",
        action=intent.action,
        resource_type=intent.resource_type,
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
        action=intent.action,
        resource_type=intent.resource_type,
        flow_type="",
        steps=[step],
        risk_level=risk_level,
        requires_confirmation=requires_confirmation,
        dry_run=not execute,
        summary=summary,
        is_multi_step=False,
    )
