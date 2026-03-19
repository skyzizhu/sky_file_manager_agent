from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from .planner import PlanStep, PlannerOutput


POLICY_VERSION = "1.0"
POLICY_SOURCE = "generic_policy_v1"
BATCH_TARGET_LIMIT = 20
RUNTIME_DIR_NAME = ".folder_agent_runtime"


@dataclass(frozen=True)
class PolicyExecutionStep:
    step_id: str
    action: str
    resource_type: str
    base: str
    target: Optional[str]
    new_target: Optional[str]
    filters: Dict[str, object]
    batch_action: Optional[str]
    target_list: List[str]
    selection_source: Optional[str]
    content: Optional[str]
    edit_mode: Optional[str]
    delete_mode: Optional[str]
    force: bool
    dry_run: bool
    risk_level: str
    requires_confirmation: bool
    summary: str
    bind_output: str
    targets_from: str


@dataclass(frozen=True)
class PolicyDecision:
    policy_version: str
    policy_source: str
    decision: str
    reasons: List[str] = field(default_factory=list)
    requires_confirmation: bool = False
    normalized_step: Optional[PolicyExecutionStep] = None
    normalized_steps: List[PolicyExecutionStep] = field(default_factory=list)
    checks_applied: List[str] = field(default_factory=list)
    deferred_checks: List[str] = field(default_factory=list)


def _normalize_step(step: PlanStep) -> PolicyExecutionStep:
    return PolicyExecutionStep(
        step_id=step.step_id,
        action=step.action,
        resource_type=step.resource_type,
        base=str(step.arguments.get("base", ".")),
        target=step.arguments.get("target"),
        new_target=step.arguments.get("new_target"),
        filters=dict(step.arguments.get("filters", {})),
        batch_action=step.arguments.get("batch_action"),
        target_list=list(step.arguments.get("target_list", [])),
        selection_source=step.arguments.get("selection_source"),
        content=step.arguments.get("content"),
        edit_mode=step.arguments.get("edit_mode"),
        delete_mode=step.arguments.get("delete_mode"),
        force=bool(step.arguments.get("force", False)),
        dry_run=bool(step.arguments.get("dry_run", True)),
        risk_level=step.risk_level,
        requires_confirmation=step.requires_confirmation,
        summary=step.summary,
        bind_output=step.bind_output,
        targets_from=step.targets_from,
    )


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _decision(
    decision: str,
    reasons: List[str],
    normalized_steps: List[PolicyExecutionStep],
    *,
    requires_confirmation: bool = False,
    checks_applied: Optional[List[str]] = None,
    deferred_checks: Optional[List[str]] = None,
) -> PolicyDecision:
    return PolicyDecision(
        policy_version=POLICY_VERSION,
        policy_source=POLICY_SOURCE,
        decision=decision,
        reasons=reasons,
        requires_confirmation=requires_confirmation,
        normalized_step=normalized_steps[0] if normalized_steps else None,
        normalized_steps=normalized_steps,
        checks_applied=checks_applied or [],
        deferred_checks=deferred_checks or [],
    )


def _validate_batch_step(
    step: PolicyExecutionStep,
    *,
    allow_empty_targets: bool = False,
) -> Optional[PolicyDecision]:
    if step.resource_type not in {"folder", "file"}:
        return _decision(
            "unsupported",
            ["Batch actions are only supported for file and folder resources."],
            [step],
        )

    if step.batch_action not in {"delete", "move"}:
        return _decision(
            "block",
            ["Batch plan is missing a supported batch_action."],
            [step],
        )

    if not step.target_list and not allow_empty_targets:
        return _decision(
            "block",
            ["Batch plan resolved to an empty target list."],
            [step],
        )

    if len(step.target_list) > BATCH_TARGET_LIMIT:
        return _decision(
            "block",
            [f"Batch target count exceeds the current limit of {BATCH_TARGET_LIMIT}."],
            [step],
        )

    duplicates = sorted({name for name in step.target_list if step.target_list.count(name) > 1})
    if duplicates:
        return _decision(
            "block",
            [f"Batch target list contains duplicates: {', '.join(duplicates)}"],
            [step],
        )

    base = Path(step.base)
    for target_name in step.target_list:
        if target_name == RUNTIME_DIR_NAME:
            return _decision(
                "block",
                ["Batch actions cannot target internal agent runtime state."],
                [step],
            )
        if not target_name or Path(target_name).is_absolute() or "/" in target_name or "\\" in target_name:
            return _decision(
                "block",
                [f"Batch target '{target_name}' must stay within the base directory."],
                [step],
            )

        source_path = base / target_name
        if not source_path.exists():
            return _decision(
                "block",
                [f"Batch target does not exist: {source_path}"],
                [step],
            )
        if step.resource_type == "file" and not source_path.is_file():
            return _decision(
                "block",
                [f"Batch target is not a file: {source_path}"],
                [step],
            )
        if step.resource_type == "folder" and not source_path.is_dir():
            return _decision(
                "block",
                [f"Batch target is not a folder: {source_path}"],
                [step],
            )

    if step.batch_action == "move":
        destination_name = step.new_target
        if not destination_name:
            return _decision("block", ["Batch move requires a destination folder."], [step])
        if Path(destination_name).is_absolute() or "/" in destination_name or "\\" in destination_name:
            return _decision(
                "block",
                ["Batch move destination must stay within the base directory."],
                [step],
            )
        if destination_name == RUNTIME_DIR_NAME:
            return _decision(
                "block",
                ["Batch move cannot target the internal agent runtime directory."],
                [step],
            )

        destination_path = base / destination_name
        if not destination_path.exists() or not destination_path.is_dir():
            return _decision(
                "block",
                [f"Batch move destination folder not found: {destination_path}"],
                [step],
            )

        for target_name in step.target_list:
            source_path = base / target_name
            target_path = destination_path / source_path.name
            if target_path.exists():
                return _decision(
                    "block",
                    [f"Batch move target already exists: {target_path}"],
                    [step],
                )
            if step.resource_type == "folder" and _path_is_relative_to(destination_path, source_path):
                return _decision(
                    "block",
                    ["Cannot move a folder into itself or one of its child folders."],
                    [step],
                )

    return None


def _validate_multi_step_plan(
    plan: PlannerOutput,
    normalized_steps: List[PolicyExecutionStep],
) -> Optional[PolicyDecision]:
    if plan.flow_type not in {"search_then_move", "search_then_delete"}:
        return _decision("block", ["Unsupported multi-step flow type."], normalized_steps)
    if len(normalized_steps) != 2:
        return _decision(
            "block",
            ["Multi-step flow plans must contain exactly two steps."],
            normalized_steps,
        )

    search_step, batch_step = normalized_steps
    if search_step.action != "search" or batch_step.action != "batch":
        return _decision(
            "block",
            ["Multi-step flow only supports search followed by batch execution."],
            normalized_steps,
        )
    if search_step.bind_output != "search_results" or batch_step.targets_from != "search_results":
        return _decision(
            "block",
            ["Multi-step flow must bind search output into the batch step."],
            normalized_steps,
        )

    expected_batch_action = "move" if plan.flow_type == "search_then_move" else "delete"
    if batch_step.batch_action != expected_batch_action:
        return _decision(
            "block",
            ["Batch step does not match the declared multi-step flow type."],
            normalized_steps,
        )
    if batch_step.batch_action == "delete" and batch_step.delete_mode != "trash":
        return _decision(
            "block",
            ["Multi-step delete must use trash-backed batch delete."],
            normalized_steps,
        )

    return _validate_batch_step(batch_step, allow_empty_targets=True)


def evaluate_plan(plan: PlannerOutput, approve_risky: bool = False) -> PolicyDecision:
    checks_applied = [
        "non_empty_steps",
        "resource_execution_support",
        "confirmation_gate",
    ]
    deferred_checks = [
        "batch_limits",
        "result_limits",
        "path_constraints",
        "overwrite_protection",
        "file_size_limits",
        "text_binary_detection",
        "sensitive_file_protection",
    ]

    if not plan.steps:
        return _decision(
            "block",
            ["Planner output did not include any executable steps."],
            [],
            checks_applied=checks_applied,
            deferred_checks=deferred_checks,
        )

    normalized_steps = [_normalize_step(step) for step in plan.steps]
    normalized_step = normalized_steps[0]

    for step in normalized_steps:
        if step.action == "undo":
            if step.resource_type != "task":
                return _decision(
                    "unsupported",
                    ["Undo is only supported for task-based recovery actions."],
                    normalized_steps,
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type not in {"folder", "file"}:
            return _decision(
                "unsupported",
                [
                    (
                        f"Resource type '{step.resource_type}' is not supported by "
                        "the current execution layer."
                    )
                ],
                normalized_steps,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

        if step.action == "edit" and step.resource_type != "file":
            return _decision(
                "unsupported",
                ["Content editing is only supported for file resources."],
                normalized_steps,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

        if step.action == "edit" and (
            not step.target or step.content is None or step.edit_mode not in {"write", "append", "replace"}
        ):
            return _decision(
                "block",
                ["Edit plan is missing target, content, or a supported edit_mode."],
                normalized_steps,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

    if plan.is_multi_step:
        if any(step.action not in {"search", "batch"} for step in normalized_steps):
            return _decision(
                "block",
                ["Multi-step flow contains an unsupported step type."],
                normalized_steps,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )
        flow_decision = _validate_multi_step_plan(plan, normalized_steps)
        if flow_decision is not None:
            return _decision(
                flow_decision.decision,
                flow_decision.reasons,
                flow_decision.normalized_steps or normalized_steps,
                requires_confirmation=flow_decision.requires_confirmation,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )
    elif normalized_step.action == "batch":
        batch_decision = _validate_batch_step(normalized_step)
        if batch_decision is not None:
            return _decision(
                batch_decision.decision,
                batch_decision.reasons,
                normalized_steps,
                requires_confirmation=batch_decision.requires_confirmation,
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

    if (
        any(step.requires_confirmation for step in normalized_steps)
        and not all(step.dry_run for step in normalized_steps)
        and not approve_risky
    ):
        return _decision(
            "block",
            [f"{plan.action} requires explicit approval. Re-run with --approve-risky to execute this action."],
            normalized_steps,
            requires_confirmation=True,
            checks_applied=checks_applied,
            deferred_checks=deferred_checks,
        )

    return _decision(
        "allow",
        [],
        normalized_steps,
        requires_confirmation=any(step.requires_confirmation for step in normalized_steps),
        checks_applied=checks_applied,
        deferred_checks=deferred_checks,
    )
