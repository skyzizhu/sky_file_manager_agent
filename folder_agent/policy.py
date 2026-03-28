import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional

from folder_core.operations import inspect_undo_task_scope
from .context_layer import (
    build_collaboration_context,
    build_governance_context,
    build_pre_execution_context_summary,
    build_policy_context_contract,
)
from .governance import GovernanceConfig, load_governance_config, normalize_relative_protected_paths, resolve_allowed_roots
from .planner import PlanStep, PlannerOutput


POLICY_VERSION = "1.0"
POLICY_SOURCE = "generic_policy_v1"
BATCH_TARGET_LIMIT = 20
RUNTIME_DIR_NAME = ".folder_agent_runtime"
WORKSPACE_VIEW_ROLES = ["workspace_viewer", "workspace_operator", "workspace_owner"]
WORKSPACE_EDIT_ROLES = ["workspace_operator", "workspace_owner"]
WORKSPACE_CONFIRM_ROLES = ["workspace_owner"]
WORKSPACE_RECOVER_ROLES = ["workspace_operator", "workspace_owner"]
RECOVERY_ACTIONS = {"undo", "redo", "replay", "compensate"}
MUTATING_ACTIONS = {"create", "apply", "rename", "delete", "copy", "move", "edit", "batch", "flow", "retry", "compensate"}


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
    rename_template: Optional[str]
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
    preview_target_count: int = 0
    preview_targets: List[str] = field(default_factory=list)
    search_metadata: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyDecision:
    policy_version: str
    policy_source: str
    decision: str
    reasons: List[str] = field(default_factory=list)
    requires_confirmation: bool = False
    effective_risk_level: str = "low"
    policy_profile: str = "balanced"
    protected_path_hits: List[str] = field(default_factory=list)
    budget_usage: Dict[str, object] = field(default_factory=dict)
    confirmation: Dict[str, object] = field(default_factory=dict)
    normalized_step: Optional[PolicyExecutionStep] = None
    normalized_steps: List[PolicyExecutionStep] = field(default_factory=list)
    checks_applied: List[str] = field(default_factory=list)
    deferred_checks: List[str] = field(default_factory=list)
    policy_signals: Dict[str, object] = field(default_factory=dict)
    signal_usage: Dict[str, object] = field(default_factory=dict)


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
        rename_template=step.arguments.get("rename_template"),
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
        preview_target_count=int(step.arguments.get("preview_target_count", 0) or 0),
        preview_targets=list(step.arguments.get("preview_targets", [])),
        search_metadata=dict(step.arguments.get("search_metadata", {}))
        if isinstance(step.arguments.get("search_metadata"), dict)
        else {},
    )


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _collect_touched_names(step: PolicyExecutionStep) -> List[str]:
    touched: List[str] = []
    if step.action == "batch":
        touched.extend(step.target_list)
        if step.new_target:
            touched.append(step.new_target)
    else:
        if step.target:
            touched.append(step.target)
        if step.new_target:
            touched.append(step.new_target)
    return [name for name in touched if isinstance(name, str) and name]


def _path_hits_protection(name: str, config: GovernanceConfig) -> bool:
    parts = [part for part in Path(name).parts if part not in {"", ".", ".."}]
    if any(part in set(config.protected_names) for part in parts):
        return True
    if config.protect_hidden_paths and any(part.startswith(".") and part not in {".", ".."} for part in parts):
        return True
    normalized_relative = name.strip("/").strip()
    if normalized_relative and normalized_relative in set(normalize_relative_protected_paths(config)):
        return True
    return False


def _policy_collaboration_payload(
    *,
    action: str,
    effective_risk_level: str,
    requires_confirmation: bool,
    blocked: bool,
) -> Dict[str, object]:
    mutating = action in MUTATING_ACTIONS
    recoverable = action in RECOVERY_ACTIONS
    if blocked:
        queue = "policy_review"
        required_action = "review_policy_block"
        assignee_role = "workspace_owner"
        primary_channel = "governance_dashboard"
    elif requires_confirmation:
        queue = "awaiting_confirmation"
        required_action = "confirm_execution"
        assignee_role = "workspace_owner" if effective_risk_level in {"high", "critical"} else "workspace_operator"
        primary_channel = "workspace_inbox"
    elif recoverable:
        queue = "recovery_ready"
        required_action = "review_recovery"
        assignee_role = "workspace_operator"
        primary_channel = "recovery_center"
    else:
        queue = "ready_for_execution"
        required_action = "execute"
        assignee_role = "workspace_operator" if mutating else "workspace_viewer"
        primary_channel = "workbench_activity"

    return build_collaboration_context(
        workspace_scope="current_workspace",
        view_roles=list(WORKSPACE_VIEW_ROLES),
        edit_roles=list(WORKSPACE_EDIT_ROLES if mutating or recoverable else []),
        confirm_roles=list(WORKSPACE_CONFIRM_ROLES if requires_confirmation else []),
        recover_roles=list(WORKSPACE_RECOVER_ROLES if recoverable or mutating else []),
        action_owner_role="workspace_operator" if mutating else "workspace_viewer",
        approval_owner_role="workspace_owner" if requires_confirmation else "",
        recovery_owner_role="workspace_operator" if recoverable or mutating else "",
        queue=queue,
        required_action=required_action,
        assignee_role=assignee_role,
        primary_channel=primary_channel,
        sharing_scope="workspace_only",
        can_reference=True,
        can_forward_within_workspace=True,
        requires_workspace_access=True,
    )


def build_orchestration_governance(
    *,
    origin_kind: str,
    execution_status: str,
    delivery_configured: bool,
    receipt_pending: bool,
    retryable: bool,
    compensation_available: bool,
    blocked: bool = False,
) -> Dict[str, object]:
    risk_level = "low"
    if delivery_configured or origin_kind in {"external_request", "external_trigger"}:
        risk_level = "medium"
    if compensation_available or blocked:
        risk_level = "high"

    if blocked:
        queue = "policy_review"
        required_action = "review_policy_block"
        assignee_role = "workspace_owner"
        primary_channel = "governance_dashboard"
        approval_required = True
        approval_state = "policy_blocked"
    elif compensation_available:
        queue = "orchestration_compensation"
        required_action = "review_compensation"
        assignee_role = "workspace_operator"
        primary_channel = "recovery_center"
        approval_required = True
        approval_state = "awaiting_confirmation"
    elif retryable:
        queue = "orchestration_retry"
        required_action = "retry_delivery"
        assignee_role = "workspace_operator"
        primary_channel = "interop_dashboard"
        approval_required = False
        approval_state = "not_required"
    elif receipt_pending:
        queue = "await_external_receipt"
        required_action = "confirm_receipt"
        assignee_role = "workspace_operator"
        primary_channel = "interop_dashboard"
        approval_required = False
        approval_state = "not_required"
    elif execution_status in {"failed", "error", "partial_failed"}:
        queue = "failed_execution"
        required_action = "investigate"
        assignee_role = "workspace_operator"
        primary_channel = "workspace_inbox"
        approval_required = False
        approval_state = "not_required"
    else:
        queue = "completed"
        required_action = "none"
        assignee_role = ""
        primary_channel = "workbench_activity"
        approval_required = False
        approval_state = "not_required"

    confirm_roles = list(WORKSPACE_CONFIRM_ROLES if approval_required else [])
    recover_roles = list(WORKSPACE_RECOVER_ROLES if compensation_available else [])
    secondary_channels = {"workbench_activity", primary_channel}
    if primary_channel != "workspace_inbox" and queue != "completed":
        secondary_channels.add("workspace_inbox")
    if primary_channel != "governance_dashboard" and (approval_required or blocked):
        secondary_channels.add("governance_dashboard")
    if compensation_available:
        secondary_channels.add("recovery_center")
    if delivery_configured or receipt_pending or retryable:
        secondary_channels.add("interop_dashboard")

    return build_governance_context(
        risk_level=risk_level,
        approval_required=approval_required,
        approval_state=approval_state,
        collaboration=build_collaboration_context(
            workspace_scope="current_workspace",
            view_roles=list(WORKSPACE_VIEW_ROLES),
            edit_roles=list(WORKSPACE_EDIT_ROLES),
            confirm_roles=confirm_roles,
            recover_roles=recover_roles,
            action_owner_role="workspace_operator",
            approval_owner_role="workspace_owner" if approval_required else "",
            recovery_owner_role="workspace_operator" if compensation_available else "",
            queue=queue,
            required_action=required_action,
            assignee_role=assignee_role,
            primary_channel=primary_channel,
            sharing_scope="workspace_only",
            can_reference=True,
            can_forward_within_workspace=True,
            requires_workspace_access=True,
            secondary_channels=sorted(secondary_channels),
            audience_roles=sorted(
                {
                    *WORKSPACE_VIEW_ROLES,
                    *WORKSPACE_EDIT_ROLES,
                    *confirm_roles,
                    *recover_roles,
                    assignee_role,
                }
                - {""}
            ),
        ),
    )


def _max_existing_subtree_depth(base: Path, step: PolicyExecutionStep) -> int:
    if step.resource_type != "folder":
        return 0
    candidate_names = list(step.target_list) if step.action == "batch" else ([step.target] if step.target else [])
    max_depth = 0
    for name in candidate_names:
        if not isinstance(name, str) or not name:
            continue
        path = base / name
        if not path.exists() or not path.is_dir():
            continue
        for root, dir_names, _ in os.walk(path):
            current = Path(root)
            try:
                depth = len(current.relative_to(path).parts)
            except ValueError:
                continue
            max_depth = max(max_depth, depth)
            dir_names.sort()
    return max_depth


def _build_governance_snapshot(
    *,
    resource_type: str,
    risk_level: str,
    is_multi_step: bool,
    flow_type: str,
    normalized_steps: List[PolicyExecutionStep],
    config: GovernanceConfig,
) -> Dict[str, object]:
    primary_step = normalized_steps[-1] if normalized_steps else None
    base = Path(primary_step.base).expanduser().resolve() if primary_step is not None else Path(".").resolve()
    allowed_roots = resolve_allowed_roots(config, base)
    workspace_allowed = any(_path_is_relative_to(base, allowed_root) for allowed_root in allowed_roots)
    protected_hits: List[str] = []
    touched_count = 0
    batch_item_count = 0
    max_depth = 0

    for step in normalized_steps:
        names = _collect_touched_names(step)
        touched_count += len(names) if step.action == "batch" else (1 if names else 0)
        if step.action == "batch":
            batch_item_count = max(batch_item_count, len(step.target_list))
        if step.resource_type == "folder":
            max_depth = max(max_depth, _max_existing_subtree_depth(Path(step.base).expanduser().resolve(), step))
        for name in names:
            if _path_hits_protection(name, config):
                protected_hits.append(name)

    effective_risk_level = risk_level
    reasons: List[str] = []
    if not workspace_allowed:
        effective_risk_level = "critical"
        reasons.append("Base directory is outside the configured allowed workspace roots.")
    if protected_hits:
        effective_risk_level = "critical"
        reasons.append("Plan touches protected paths.")
    if batch_item_count > config.budgets.max_batch_item_count:
        effective_risk_level = "critical"
        reasons.append(
            f"Batch size {batch_item_count} exceeds policy limit {config.budgets.max_batch_item_count}."
        )
    if touched_count > config.budgets.max_touched_entries:
        effective_risk_level = "critical"
        reasons.append(
            f"Touched scope {touched_count} exceeds policy limit {config.budgets.max_touched_entries}."
        )
    if max_depth > config.budgets.max_subtree_depth:
        effective_risk_level = "critical"
        reasons.append(
            f"Folder subtree depth {max_depth} exceeds policy limit {config.budgets.max_subtree_depth}."
        )

    why_risky = list(reasons)
    if not why_risky and effective_risk_level in {"high", "critical"}:
        why_risky.append("This task mutates files or folders with a high-impact risk tier.")
    if not why_risky and effective_risk_level == "medium":
        why_risky.append("This task may change the workspace and benefits from confirmation.")

    requires_confirmation = effective_risk_level == "high" or effective_risk_level == "critical" or (
        effective_risk_level == "medium" and config.require_confirmation_for_medium
    )
    blocked = bool(reasons)
    preview_step = primary_step or (normalized_steps[0] if normalized_steps else None)
    impact_preview = {
        "preview_target_count": getattr(preview_step, "preview_target_count", 0) if preview_step is not None else 0,
        "preview_targets": (
            list(getattr(preview_step, "preview_targets", []))[:10]
            if preview_step is not None
            else []
        ),
        "selection_source": getattr(preview_step, "selection_source", None) if preview_step is not None else None,
        "search": (
            {
                "recursive": bool(getattr(preview_step, "search_metadata", {}).get("recursive")),
                "scanned_count": getattr(preview_step, "search_metadata", {}).get("scanned_count"),
                "truncated": bool(getattr(preview_step, "search_metadata", {}).get("truncated")),
                "limit": getattr(preview_step, "search_metadata", {}).get("limit"),
            }
            if preview_step is not None and isinstance(getattr(preview_step, "search_metadata", {}), dict)
            else {}
        ),
    }
    return {
        "policy_profile": config.profile,
        "effective_risk_level": effective_risk_level,
        "workspace_allowed": workspace_allowed,
        "protected_path_hits": sorted(set(protected_hits)),
        "budget_usage": {
            "batch_item_count": batch_item_count,
            "max_batch_item_count": config.budgets.max_batch_item_count,
            "touched_entries": touched_count,
            "max_touched_entries": config.budgets.max_touched_entries,
            "max_subtree_depth": config.budgets.max_subtree_depth,
            "observed_subtree_depth": max_depth,
        },
        "reasons": reasons,
        "requires_confirmation": requires_confirmation,
        "confirmation": {
            "required": requires_confirmation,
            "decision": "block" if blocked else ("confirmable" if requires_confirmation else "allow"),
            "risk_level": effective_risk_level,
            "why_risky": why_risky,
            "touched_scope": {
                "resource_type": resource_type,
                "item_count": touched_count,
                "is_multi_step": is_multi_step,
                "flow_type": flow_type,
            },
            "protected_path_hits": sorted(set(protected_hits)),
            "budget_usage": {
                "batch_item_count": batch_item_count,
                "max_batch_item_count": config.budgets.max_batch_item_count,
                "touched_entries": touched_count,
                "max_touched_entries": config.budgets.max_touched_entries,
                "observed_subtree_depth": max_depth,
                "max_subtree_depth": config.budgets.max_subtree_depth,
            },
            "impact_preview": impact_preview,
            "blocked": blocked,
            "confirmable": requires_confirmation and not blocked,
            "collaboration": _policy_collaboration_payload(
                action=primary_step.action if primary_step is not None else "",
                effective_risk_level=effective_risk_level,
                requires_confirmation=requires_confirmation,
                blocked=blocked,
            ),
        },
    }


def _governance_snapshot(
    plan: PlannerOutput,
    normalized_steps: List[PolicyExecutionStep],
    config: GovernanceConfig,
) -> Dict[str, object]:
    return _build_governance_snapshot(
        resource_type=plan.resource_type,
        risk_level=plan.risk_level,
        is_multi_step=plan.is_multi_step,
        flow_type=plan.flow_type,
        normalized_steps=normalized_steps,
        config=config,
    )


def _normalize_policy_signals(payload: object) -> Dict[str, object]:
    signals = payload if isinstance(payload, dict) else {}
    warnings = signals.get("warnings", [])
    references = signals.get("reference_memory_ids", [])
    return {
        "status": str(signals.get("status", "") or "empty"),
        "recent_failure_count": int(signals.get("recent_failure_count", 0) or 0),
        "recent_blocked_count": int(signals.get("recent_blocked_count", 0) or 0),
        "recent_compensation_count": int(signals.get("recent_compensation_count", 0) or 0),
        "recent_confirmation_required_count": int(
            signals.get("recent_confirmation_required_count", 0) or 0
        ),
        "recent_delivery_instability_count": int(
            signals.get("recent_delivery_instability_count", 0) or 0
        ),
        "repeated_target_operation_count": int(
            signals.get("repeated_target_operation_count", 0) or 0
        ),
        "reference_memory_ids": [str(item) for item in references if isinstance(item, str) and item],
        "warnings": [str(item) for item in warnings if isinstance(item, str) and item],
    }


def _signal_usage_payload(signals: Dict[str, object]) -> Dict[str, object]:
    warnings = signals.get("warnings", []) if isinstance(signals, dict) else []
    references = signals.get("reference_memory_ids", []) if isinstance(signals, dict) else []
    return {
        "available": bool(signals) and str(signals.get("status", "")) == "ready",
        "consumed": bool(signals) and str(signals.get("status", "")) == "ready",
        "warning_count": len(warnings) if isinstance(warnings, list) else 0,
        "reference_memory_count": len(references) if isinstance(references, list) else 0,
        "mode": "explanation_only",
    }


def _signal_background(signals: Dict[str, object]) -> Dict[str, object]:
    return {
        "recent_failure_count": int(signals.get("recent_failure_count", 0) or 0),
        "recent_blocked_count": int(signals.get("recent_blocked_count", 0) or 0),
        "recent_compensation_count": int(signals.get("recent_compensation_count", 0) or 0),
        "recent_confirmation_required_count": int(
            signals.get("recent_confirmation_required_count", 0) or 0
        ),
        "recent_delivery_instability_count": int(
            signals.get("recent_delivery_instability_count", 0) or 0
        ),
        "repeated_target_operation_count": int(
            signals.get("repeated_target_operation_count", 0) or 0
        ),
        "reference_memory_ids": list(signals.get("reference_memory_ids", [])),
        "warnings": list(signals.get("warnings", [])),
    }


def _apply_policy_signals_to_governance(governance: Dict[str, object], signals: Dict[str, object]) -> Dict[str, object]:
    enriched = dict(governance)
    confirmation = dict(enriched.get("confirmation", {}))
    why_risky = list(confirmation.get("why_risky", []))
    attention_reasons: List[str] = []
    warnings = [str(item) for item in signals.get("warnings", []) if isinstance(item, str) and item]
    if int(signals.get("recent_failure_count", 0) or 0) > 0:
        attention_reasons.append("Recent related failures were observed for similar work.")
    if int(signals.get("recent_blocked_count", 0) or 0) > 0:
        attention_reasons.append("Recent related operations were policy-blocked.")
    if int(signals.get("recent_compensation_count", 0) or 0) > 0:
        attention_reasons.append("Recent compensation or rollback activity was observed.")
    if int(signals.get("recent_confirmation_required_count", 0) or 0) > 0:
        attention_reasons.append("Recent similar work required confirmation before execution.")
    if int(signals.get("recent_delivery_instability_count", 0) or 0) > 0:
        attention_reasons.append("Recent orchestration delivery instability was observed.")
    if int(signals.get("repeated_target_operation_count", 0) or 0) > 1:
        attention_reasons.append("This target has been operated on repeatedly in recent history.")
    for reason in attention_reasons:
        if reason not in why_risky:
            why_risky.append(reason)
    confirmation["why_risky"] = why_risky
    confirmation["policy_signal_background"] = _signal_background(signals)
    confirmation["review_notes"] = attention_reasons
    confirmation["governance_attention"] = {
        "required": bool(attention_reasons),
        "reasons": attention_reasons,
        "warnings": warnings,
    }
    enriched["confirmation"] = confirmation
    return enriched


def _attach_pre_execution_context(
    governance: Dict[str, object],
    pre_execution_context: Dict[str, object],
) -> Dict[str, object]:
    enriched = dict(governance)
    confirmation = dict(enriched.get("confirmation", {}))
    confirmation["pre_execution_context"] = dict(pre_execution_context)
    attention = confirmation.get("governance_attention", {})
    attention_payload = dict(attention) if isinstance(attention, dict) else {}
    attention_payload["pre_execution_context"] = dict(pre_execution_context)
    confirmation["governance_attention"] = attention_payload
    enriched["confirmation"] = confirmation
    return enriched


def _undo_governance_snapshot(
    step: PolicyExecutionStep,
    config: GovernanceConfig,
) -> Optional[Dict[str, object]]:
    scope = inspect_undo_task_scope(
        Path(step.base),
        task_id=None if step.target == "last" else step.target,
        explicit=step.target != "last",
    )
    if scope is None:
        return None

    base = Path(step.base).expanduser().resolve()
    allowed_roots = resolve_allowed_roots(config, base)
    workspace_allowed = any(_path_is_relative_to(base, allowed_root) for allowed_root in allowed_roots)
    protected_hits = sorted({path for path in scope.touched_paths if _path_hits_protection(path, config)})
    max_depth = 0
    for probe_path in scope.depth_probe_paths:
        path = Path(probe_path).expanduser().resolve(strict=False)
        if not path.exists() or not path.is_dir():
            continue
        for root, dir_names, _ in os.walk(path):
            current = Path(root)
            try:
                depth = len(current.relative_to(path).parts)
            except ValueError:
                continue
            max_depth = max(max_depth, depth)
            dir_names.sort()

    effective_risk_level = step.risk_level
    reasons: List[str] = []
    if not workspace_allowed:
        effective_risk_level = "critical"
        reasons.append("Base directory is outside the configured allowed workspace roots.")
    if protected_hits:
        effective_risk_level = "critical"
        reasons.append("Plan touches protected paths.")
    if scope.item_count > config.budgets.max_batch_item_count:
        effective_risk_level = "critical"
        reasons.append(
            f"Batch size {scope.item_count} exceeds policy limit {config.budgets.max_batch_item_count}."
        )
    if len(scope.touched_paths) > config.budgets.max_touched_entries:
        effective_risk_level = "critical"
        reasons.append(
            f"Touched scope {len(scope.touched_paths)} exceeds policy limit {config.budgets.max_touched_entries}."
        )
    if max_depth > config.budgets.max_subtree_depth:
        effective_risk_level = "critical"
        reasons.append(
            f"Folder subtree depth {max_depth} exceeds policy limit {config.budgets.max_subtree_depth}."
        )

    why_risky = list(reasons)
    if not why_risky and effective_risk_level in {"high", "critical"}:
        why_risky.append("This task mutates files or folders with a high-impact risk tier.")
    if not why_risky and effective_risk_level == "medium":
        why_risky.append("This task may change the workspace and benefits from confirmation.")

    requires_confirmation = effective_risk_level == "high" or effective_risk_level == "critical" or (
        effective_risk_level == "medium" and config.require_confirmation_for_medium
    )
    blocked = bool(reasons)
    return {
        "policy_profile": config.profile,
        "effective_risk_level": effective_risk_level,
        "workspace_allowed": workspace_allowed,
        "protected_path_hits": protected_hits,
        "budget_usage": {
            "batch_item_count": scope.item_count,
            "max_batch_item_count": config.budgets.max_batch_item_count,
            "touched_entries": len(scope.touched_paths),
            "max_touched_entries": config.budgets.max_touched_entries,
            "observed_subtree_depth": max_depth,
            "max_subtree_depth": config.budgets.max_subtree_depth,
        },
        "reasons": reasons,
        "requires_confirmation": requires_confirmation,
        "confirmation": {
            "required": requires_confirmation,
            "decision": "block" if blocked else ("confirmable" if requires_confirmation else "allow"),
            "risk_level": effective_risk_level,
            "why_risky": why_risky,
            "touched_scope": {
                "resource_type": scope.resource_type,
                "item_count": len(scope.touched_paths),
                "is_multi_step": False,
                "flow_type": "",
            },
            "protected_path_hits": protected_hits,
            "budget_usage": {
                "batch_item_count": scope.item_count,
                "max_batch_item_count": config.budgets.max_batch_item_count,
                "touched_entries": len(scope.touched_paths),
                "max_touched_entries": config.budgets.max_touched_entries,
                "observed_subtree_depth": max_depth,
                "max_subtree_depth": config.budgets.max_subtree_depth,
            },
            "blocked": blocked,
            "confirmable": requires_confirmation and not blocked,
            "collaboration": _policy_collaboration_payload(
                action=step.action,
                effective_risk_level=effective_risk_level,
                requires_confirmation=requires_confirmation,
                blocked=blocked,
            ),
        },
    }


def _decision(
    decision: str,
    reasons: List[str],
    normalized_steps: List[PolicyExecutionStep],
    *,
    requires_confirmation: bool = False,
    effective_risk_level: str = "low",
    policy_profile: str = "balanced",
    protected_path_hits: Optional[List[str]] = None,
    budget_usage: Optional[Dict[str, object]] = None,
    confirmation: Optional[Dict[str, object]] = None,
    checks_applied: Optional[List[str]] = None,
    deferred_checks: Optional[List[str]] = None,
    policy_signals: Optional[Dict[str, object]] = None,
    signal_usage: Optional[Dict[str, object]] = None,
) -> PolicyDecision:
    confirmation_payload = confirmation or {}
    derived_signals = policy_signals or {}
    if not derived_signals and isinstance(confirmation_payload, dict):
        background = confirmation_payload.get("policy_signal_background", {})
        if isinstance(background, dict):
            derived_signals = {
                "status": "ready" if any(background.values()) else "empty",
                **background,
            }
    derived_usage = signal_usage or {}
    if not derived_usage and isinstance(confirmation_payload, dict):
        attention = confirmation_payload.get("governance_attention", {})
        if isinstance(attention, dict):
            warnings = attention.get("warnings", [])
            derived_usage = {
                "available": bool(derived_signals),
                "consumed": bool(derived_signals),
                "warning_count": len(warnings) if isinstance(warnings, list) else 0,
                "reference_memory_count": len(derived_signals.get("reference_memory_ids", []))
                if isinstance(derived_signals, dict)
                else 0,
                "mode": "explanation_only",
            }
    return PolicyDecision(
        policy_version=POLICY_VERSION,
        policy_source=POLICY_SOURCE,
        decision=decision,
        reasons=reasons,
        requires_confirmation=requires_confirmation,
        effective_risk_level=effective_risk_level,
        policy_profile=policy_profile,
        protected_path_hits=protected_path_hits or [],
        budget_usage=budget_usage or {},
        confirmation=confirmation_payload,
        normalized_step=normalized_steps[0] if normalized_steps else None,
        normalized_steps=normalized_steps,
        checks_applied=checks_applied or [],
        deferred_checks=deferred_checks or [],
        policy_signals=derived_signals,
        signal_usage=derived_usage,
    )


def _validate_generated_entry_name(name: str) -> Optional[str]:
    cleaned = name.strip()
    if not cleaned:
        return "Generated rename target cannot be empty."
    if cleaned in {".", ".."}:
        return "Generated rename target must stay within the base directory."
    if cleaned == RUNTIME_DIR_NAME:
        return "Generated rename target cannot use the internal agent runtime directory."
    if Path(cleaned).is_absolute() or "/" in cleaned or "\\" in cleaned:
        return "Generated rename target must be a single entry name within the base directory."
    return None


def preflight_batch_rename_step(
    step: PolicyExecutionStep,
) -> tuple[List[tuple[str, str]], Optional[PolicyDecision]]:
    if step.batch_action != "rename":
        return [], None
    if step.selection_source == "materialized_filters":
        return [], _decision(
            "block",
            ["Batch rename does not support filter-materialized targets."],
            [step],
        )
    if step.selection_source not in {"explicit_targets", "bound_search_results"}:
        return [], _decision(
            "block",
            ["Batch rename only supports explicit target lists or bound search results."],
            [step],
        )
    template = step.rename_template
    if not template:
        return [], _decision(
            "block",
            ["Batch rename requires a rename_template."],
            [step],
        )
    if "{n}" not in template:
        return [], _decision(
            "block",
            ["Batch rename template must include {n}."],
            [step],
        )

    generated_names: List[str] = []
    mappings: List[tuple[str, str]] = []
    existing_names = {path.name for path in Path(step.base).iterdir()}
    for index, source_name in enumerate(step.target_list, start=1):
        generated_name = template.replace("{n}", str(index))
        validation_error = _validate_generated_entry_name(generated_name)
        if validation_error:
            return [], _decision("block", [validation_error], [step])
        generated_names.append(generated_name)
        mappings.append((source_name, generated_name))

    duplicates = sorted(
        {name for name in generated_names if generated_names.count(name) > 1}
    )
    if duplicates:
        return [], _decision(
            "block",
            [f"Batch rename generated duplicate names: {', '.join(duplicates)}"],
            [step],
        )

    collisions = sorted(name for name in generated_names if name in existing_names)
    if collisions:
        return [], _decision(
            "block",
            [f"Batch rename target already exists: {', '.join(collisions)}"],
            [step],
        )

    return mappings, None


def _validate_batch_step(
    step: PolicyExecutionStep,
    *,
    allow_empty_targets: bool = False,
    allow_bound_replace: bool = False,
    allow_bound_write: bool = False,
    max_batch_item_count: int = BATCH_TARGET_LIMIT,
) -> Optional[PolicyDecision]:
    if step.resource_type not in {"folder", "file"}:
        return _decision(
            "unsupported",
            ["Batch actions are only supported for file and folder resources."],
            [step],
        )

    if step.batch_action not in {"create", "delete", "move", "copy", "rename", "edit"}:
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

    if len(step.target_list) > max_batch_item_count:
        return _decision(
            "block",
            [f"Batch target count exceeds the current limit of {max_batch_item_count}."],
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
    allow_missing_targets = (
        step.batch_action == "create"
        or (
        step.batch_action == "edit"
        and step.edit_mode == "write"
        and not (allow_bound_write and step.selection_source == "bound_search_results")
        )
    )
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
        if step.batch_action == "create":
            if source_path.exists():
                return _decision(
                    "block",
                    [f"Batch create target already exists: {source_path}"],
                    [step],
                )
            continue
        if not source_path.exists():
            if allow_missing_targets:
                continue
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

    if step.batch_action == "create":
        if step.selection_source != "explicit_targets":
            return _decision(
                "block",
                ["Batch create only supports explicit target lists."],
                [step],
            )
        if step.filters:
            return _decision(
                "block",
                ["Batch create does not support filter-materialized targets."],
                [step],
            )
        if step.new_target is not None:
            return _decision(
                "block",
                ["Batch create does not support destination folders."],
                [step],
            )
    elif step.batch_action in {"move", "copy"}:
        destination_name = step.new_target
        if not destination_name:
            return _decision(
                "block",
                [f"Batch {step.batch_action} requires a destination folder."],
                [step],
            )
        if Path(destination_name).is_absolute() or "/" in destination_name or "\\" in destination_name:
            return _decision(
                "block",
                [f"Batch {step.batch_action} destination must stay within the base directory."],
                [step],
            )
        if destination_name == RUNTIME_DIR_NAME:
            return _decision(
                "block",
                [f"Batch {step.batch_action} cannot target the internal agent runtime directory."],
                [step],
            )

        destination_path = base / destination_name
        if not destination_path.exists() or not destination_path.is_dir():
            return _decision(
                "block",
                [f"Batch {step.batch_action} destination folder not found: {destination_path}"],
                [step],
            )

        for target_name in step.target_list:
            source_path = base / target_name
            target_path = destination_path / source_path.name
            if target_path.exists():
                return _decision(
                    "block",
                    [f"Batch {step.batch_action} target already exists: {target_path}"],
                    [step],
                )
            if step.resource_type == "folder" and _path_is_relative_to(destination_path, source_path):
                return _decision(
                    "block",
                    [f"Cannot {step.batch_action} a folder into itself or one of its child folders."],
                    [step],
                )
    elif step.batch_action == "rename":
        _, rename_decision = preflight_batch_rename_step(step)
        if rename_decision is not None:
            return rename_decision
    elif step.batch_action == "edit":
        if step.resource_type != "file":
            return _decision(
                "block",
                ["Batch edit is only supported for file resources."],
                [step],
            )
        if (
            step.edit_mode in {"replace", "write"}
            and step.selection_source != "explicit_targets"
            and not (
                (step.edit_mode == "replace" and allow_bound_replace)
                or (step.edit_mode == "write" and allow_bound_write)
            )
            and step.selection_source == "bound_search_results"
        ):
            return _decision(
                "block",
                [f"Batch {step.edit_mode} only supports explicit target lists."],
                [step],
            )
        if step.selection_source not in {"explicit_targets", "bound_search_results"}:
            return _decision(
                "block",
                ["Batch edit only supports explicit target lists or bound search results."],
                [step],
            )
        if step.new_target is not None:
            return _decision(
                "block",
                ["Batch edit does not support destination folders."],
                [step],
            )
        if step.selection_source == "materialized_filters":
            return _decision(
                "block",
                ["Batch edit does not support filter-materialized targets."],
                [step],
            )
        if step.edit_mode not in {"append", "replace", "write"}:
            return _decision(
                "block",
                ["Batch edit v3 only supports edit_mode=append, edit_mode=replace, or edit_mode=write."],
                [step],
            )
        if step.content is None or step.content == "":
            return _decision(
                "block",
                ["Batch edit requires non-empty content."],
                [step],
            )

    return None


def _validate_multi_step_plan(
    plan: PlannerOutput,
    normalized_steps: List[PolicyExecutionStep],
    *,
    max_batch_item_count: int = BATCH_TARGET_LIMIT,
) -> Optional[PolicyDecision]:
    if plan.flow_type not in {
        "search_then_move",
        "search_then_delete",
        "search_then_copy",
        "search_then_rename",
        "search_then_edit",
        "search_then_edit_replace",
        "search_then_edit_write",
    }:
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
    if search_step.resource_type != batch_step.resource_type:
        return _decision(
            "block",
            ["Multi-step flow search and batch steps must use the same resource_type."],
            normalized_steps,
        )
    if search_step.base != batch_step.base:
        return _decision(
            "block",
            ["Multi-step flow search and batch steps must use the same base directory."],
            normalized_steps,
        )
    if batch_step.selection_source != "bound_search_results":
        return _decision(
            "block",
            ["Multi-step flow batch step must execute from bound search results."],
            normalized_steps,
        )
    if dict(search_step.filters) != dict(batch_step.filters):
        return _decision(
            "block",
            ["Multi-step flow batch step filters must match the search step filters."],
            normalized_steps,
        )

    if plan.flow_type == "search_then_move":
        expected_batch_action = "move"
    elif plan.flow_type == "search_then_copy":
        expected_batch_action = "copy"
    elif plan.flow_type == "search_then_rename":
        expected_batch_action = "rename"
    elif plan.flow_type in {"search_then_edit", "search_then_edit_replace", "search_then_edit_write"}:
        expected_batch_action = "edit"
    else:
        expected_batch_action = "delete"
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
    if plan.flow_type == "search_then_edit":
        if batch_step.resource_type != "file":
            return _decision(
                "block",
                ["search_then_edit is only supported for file resources."],
                normalized_steps,
            )
        if batch_step.edit_mode != "append":
            return _decision(
                "block",
                ["search_then_edit only supports edit_mode=append."],
                normalized_steps,
            )
        if batch_step.content is None or batch_step.content == "":
            return _decision(
                "block",
                ["search_then_edit requires non-empty append content."],
                normalized_steps,
            )
    if plan.flow_type == "search_then_edit_replace":
        if batch_step.resource_type != "file":
            return _decision(
                "block",
                ["search_then_edit_replace is only supported for file resources."],
                normalized_steps,
            )
        if batch_step.edit_mode != "replace":
            return _decision(
                "block",
                ["search_then_edit_replace only supports edit_mode=replace."],
                normalized_steps,
            )
        if batch_step.content is None or batch_step.content == "":
            return _decision(
                "block",
                ["search_then_edit_replace requires non-empty replace content."],
                normalized_steps,
            )
    if plan.flow_type == "search_then_edit_write":
        if batch_step.resource_type != "file":
            return _decision(
                "block",
                ["search_then_edit_write is only supported for file resources."],
                normalized_steps,
            )
        if batch_step.edit_mode != "write":
            return _decision(
                "block",
                ["search_then_edit_write only supports edit_mode=write."],
                normalized_steps,
            )
        if batch_step.content is None or batch_step.content == "":
            return _decision(
                "block",
                ["search_then_edit_write requires non-empty write content."],
                normalized_steps,
            )

    return _validate_batch_step(
        batch_step,
        allow_empty_targets=True,
        allow_bound_replace=plan.flow_type == "search_then_edit_replace",
        allow_bound_write=plan.flow_type == "search_then_edit_write",
        max_batch_item_count=max_batch_item_count,
    )


def revalidate_bound_batch_step(
    step: PolicyExecutionStep,
    target_list: List[str],
    *,
    allow_bound_replace: bool = False,
    allow_bound_write: bool = False,
    max_batch_item_count: int = BATCH_TARGET_LIMIT,
) -> Optional[PolicyDecision]:
    rebound_step = replace(step, target_list=list(target_list))
    return _validate_batch_step(
        rebound_step,
        allow_empty_targets=True,
        allow_bound_replace=allow_bound_replace,
        allow_bound_write=allow_bound_write,
        max_batch_item_count=max_batch_item_count,
    )


def revalidate_bound_batch_step_with_governance(
    *,
    task_action: str,
    task_resource_type: str,
    task_flow_type: str,
    task_is_multi_step: bool,
    task_risk_level: str,
    step: PolicyExecutionStep,
    task_steps: List[PolicyExecutionStep],
    target_list: List[str],
    governance_config: Optional[GovernanceConfig] = None,
    allow_bound_replace: bool = False,
    allow_bound_write: bool = False,
    max_batch_item_count: int = BATCH_TARGET_LIMIT,
) -> Optional[PolicyDecision]:
    governance_config = governance_config or load_governance_config()
    rebound_step = replace(step, target_list=list(target_list))
    structural_decision = _validate_batch_step(
        rebound_step,
        allow_empty_targets=True,
        allow_bound_replace=allow_bound_replace,
        allow_bound_write=allow_bound_write,
        max_batch_item_count=max_batch_item_count,
    )
    if structural_decision is not None:
        return structural_decision

    rebound_steps = [
        rebound_step if candidate.step_id == step.step_id else candidate
        for candidate in task_steps
    ]
    governance = _build_governance_snapshot(
        resource_type=task_resource_type,
        risk_level=task_risk_level,
        is_multi_step=task_is_multi_step,
        flow_type=task_flow_type,
        normalized_steps=rebound_steps,
        config=governance_config,
    )
    if governance["reasons"]:
        return _decision(
            "block",
            list(governance["reasons"]),
            rebound_steps,
            requires_confirmation=bool(governance["requires_confirmation"]),
            effective_risk_level=governance["effective_risk_level"],
            policy_profile=governance["policy_profile"],
            protected_path_hits=governance["protected_path_hits"],
            budget_usage=governance["budget_usage"],
            confirmation=governance["confirmation"],
        )
    return None


def revalidate_task_control_step(
    step: PolicyExecutionStep,
    *,
    governance_config: Optional[GovernanceConfig] = None,
) -> Optional[PolicyDecision]:
    governance_config = governance_config or load_governance_config()
    if step.resource_type != "task" or step.action != "undo":
        return None
    governance = _undo_governance_snapshot(step, governance_config)
    if governance is None or not governance["reasons"]:
        return None
    return _decision(
        "block",
        list(governance["reasons"]),
        [step],
        requires_confirmation=bool(governance["requires_confirmation"]),
        effective_risk_level=governance["effective_risk_level"],
        policy_profile=governance["policy_profile"],
        protected_path_hits=governance["protected_path_hits"],
        budget_usage=governance["budget_usage"],
        confirmation=governance["confirmation"],
    )


def evaluate_plan(
    plan: PlannerOutput,
    approve_risky: Optional[bool] = None,
    governance_config: Optional[GovernanceConfig] = None,
    context_summary: object = None,
) -> PolicyDecision:
    governance_config = governance_config or load_governance_config()
    policy_contract = None
    if approve_risky is None and context_summary is not None:
        policy_contract = build_policy_context_contract(context_summary)
        approve_risky = policy_contract.approve_risky
    elif context_summary is not None:
        policy_contract = build_policy_context_contract(context_summary)
    approve_risky = bool(approve_risky)
    checks_applied = [
        "non_empty_steps",
        "resource_execution_support",
        "workspace_scope",
        "protected_paths",
        "budget_limits",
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
    governance = _governance_snapshot(plan, normalized_steps, governance_config)
    policy_signals = _normalize_policy_signals(
        policy_contract.policy_signals if policy_contract is not None else {}
    )
    pre_execution_context = build_pre_execution_context_summary(context_summary)
    signal_usage = _signal_usage_payload(policy_signals)
    governance = _apply_policy_signals_to_governance(governance, policy_signals)
    governance = _attach_pre_execution_context(governance, pre_execution_context)

    for step in normalized_steps:
        if step.action in {"undo", "redo", "replay"}:
            if step.resource_type != "task":
                return _decision(
                    "unsupported",
                    [f"{step.action.title()} is only supported for task-based control actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if not step.target or not step.target.strip():
                return _decision(
                    "block",
                    [f"{step.action.title()} requires a non-empty task_id or explicit task target."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if step.target in {"recent_undoable", "recent_all"}:
                return _decision(
                    "block",
                    [f"Task history listing targets cannot be used as {step.action} targets."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type == "diagnostic":
            if step.action != "show":
                return _decision(
                    "unsupported",
                    ["Diagnostic resources currently support only show actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if not step.target or not step.target.strip():
                return _decision(
                    "block",
                    ["Diagnostic lookup requires an explicit target."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type == "task":
            if step.action not in {"list", "show"}:
                return _decision(
                    "unsupported",
                    ["Task resources currently support only list/show history and undo/redo/replay control actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if step.action == "list" and step.target not in {"recent_undoable", "recent_all"}:
                return _decision(
                    "block",
                    ["Task history listing requires an explicit recent scope."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if step.action == "show" and (not step.target or not step.target.strip()):
                return _decision(
                    "block",
                    ["Task detail lookup requires a non-empty task_id."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type == "rule":
            if step.action not in {"list", "show", "create"}:
                return _decision(
                    "unsupported",
                    ["Rule resources currently support only list/show/create actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if step.action in {"show", "create"} and (not step.target or not step.target.strip()):
                return _decision(
                    "block",
                    ["Rule operations require a non-empty rule name."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type == "template":
            if step.action not in {"list", "show"}:
                return _decision(
                    "unsupported",
                    ["Template resources currently support only list/show actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if step.action == "show" and (not step.target or not step.target.strip()):
                return _decision(
                    "block",
                    ["Template detail lookup requires a non-empty template name."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
        elif step.resource_type == "orchestration":
            if step.action not in {"show", "retry", "compensate", "confirm"}:
                return _decision(
                    "unsupported",
                    ["Orchestration resources currently support only show/retry/compensate/confirm actions."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )
            if not step.target or not step.target.strip():
                return _decision(
                    "block",
                    ["Orchestration actions require a non-empty orchestration run_id."],
                    normalized_steps,
                    effective_risk_level=governance["effective_risk_level"],
                    policy_profile=governance["policy_profile"],
                    protected_path_hits=governance["protected_path_hits"],
                    budget_usage=governance["budget_usage"],
                    confirmation=governance["confirmation"],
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
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

        if step.action == "edit" and step.resource_type != "file":
            return _decision(
                "unsupported",
                ["Content editing is only supported for file resources."],
                normalized_steps,
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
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
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

        if step.action == "undo":
            undo_governance_decision = revalidate_task_control_step(
                step,
                governance_config=governance_config,
            )
            if undo_governance_decision is not None:
                return _decision(
                    undo_governance_decision.decision,
                    undo_governance_decision.reasons,
                    undo_governance_decision.normalized_steps or normalized_steps,
                    requires_confirmation=undo_governance_decision.requires_confirmation,
                    effective_risk_level=undo_governance_decision.effective_risk_level,
                    policy_profile=undo_governance_decision.policy_profile,
                    protected_path_hits=undo_governance_decision.protected_path_hits,
                    budget_usage=undo_governance_decision.budget_usage,
                    confirmation=undo_governance_decision.confirmation,
                    checks_applied=checks_applied,
                    deferred_checks=deferred_checks,
                )

    if plan.is_multi_step:
        if any(step.action not in {"search", "batch"} for step in normalized_steps):
            return _decision(
                "block",
                ["Multi-step flow contains an unsupported step type."],
                normalized_steps,
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )
        flow_decision = _validate_multi_step_plan(
            plan,
            normalized_steps,
            max_batch_item_count=governance_config.budgets.max_batch_item_count,
        )
        if flow_decision is not None:
            return _decision(
                flow_decision.decision,
                flow_decision.reasons,
                flow_decision.normalized_steps or normalized_steps,
                requires_confirmation=flow_decision.requires_confirmation,
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )
    elif normalized_step.action == "batch":
        batch_decision = _validate_batch_step(
            normalized_step,
            max_batch_item_count=governance_config.budgets.max_batch_item_count,
        )
        if batch_decision is not None:
            return _decision(
                batch_decision.decision,
                batch_decision.reasons,
                normalized_steps,
                requires_confirmation=batch_decision.requires_confirmation,
                effective_risk_level=governance["effective_risk_level"],
                policy_profile=governance["policy_profile"],
                protected_path_hits=governance["protected_path_hits"],
                budget_usage=governance["budget_usage"],
                confirmation=governance["confirmation"],
                checks_applied=checks_applied,
                deferred_checks=deferred_checks,
            )

    if governance["reasons"]:
        return _decision(
            "block",
            list(governance["reasons"]),
            normalized_steps,
            requires_confirmation=bool(governance["requires_confirmation"]),
            effective_risk_level=governance["effective_risk_level"],
            policy_profile=governance["policy_profile"],
            protected_path_hits=governance["protected_path_hits"],
            budget_usage=governance["budget_usage"],
            confirmation=governance["confirmation"],
            checks_applied=checks_applied,
            deferred_checks=deferred_checks,
        )

    if (
        (
            any(step.requires_confirmation for step in normalized_steps)
            or bool(governance["requires_confirmation"])
        )
        and not all(step.dry_run for step in normalized_steps)
        and not approve_risky
    ):
        return _decision(
            "block",
            [f"{plan.action} requires explicit approval. Re-run with --approve-risky to execute this action."],
            normalized_steps,
            requires_confirmation=True,
            effective_risk_level=governance["effective_risk_level"],
            policy_profile=governance["policy_profile"],
            protected_path_hits=governance["protected_path_hits"],
            budget_usage=governance["budget_usage"],
            confirmation={**governance["confirmation"], "decision": "confirmable", "blocked": False, "confirmable": True},
            checks_applied=checks_applied,
            deferred_checks=deferred_checks,
        )

    return _decision(
        "allow",
        [],
        normalized_steps,
        requires_confirmation=(
            any(step.requires_confirmation for step in normalized_steps)
            or bool(governance["requires_confirmation"])
        ),
        effective_risk_level=governance["effective_risk_level"],
        policy_profile=governance["policy_profile"],
        protected_path_hits=governance["protected_path_hits"],
        budget_usage=governance["budget_usage"],
        confirmation=governance["confirmation"],
        checks_applied=checks_applied,
        deferred_checks=deferred_checks,
    )
