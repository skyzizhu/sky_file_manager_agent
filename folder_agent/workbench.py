from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from folder_core.operations import OperationResult, list_recent_tasks, list_recent_undoable_tasks, resolve_base

from .context_layer import (
    build_command_templates,
    build_interaction_affordances,
    build_shell_primary_result,
    build_session_continuity,
    build_shell_handoff_contract,
    build_user_response_context,
    build_follow_up_references,
    build_post_execution_memory_summary,
    build_pre_execution_context_summary,
    read_orchestration_run_collaboration,
    read_orchestration_run_governance,
    read_orchestration_run_context_summary,
    read_task_detail_context_summary,
)
from .observability import (
    build_compact_memory_view,
    build_health_report,
    build_metrics_report,
    summarize_command_templates_payload,
    summarize_interaction_affordances_payload,
    summarize_session_continuity_payload,
    summarize_shell_handoff_contract_payload,
    summarize_user_response_context_payload,
)
from .task_catalog import list_rules


WORKBENCH_ACTIVITY_LIMIT = 20
WORKBENCH_RULE_LIMIT = 50
WORKSPACE_VIEW_ROLES = ["workspace_viewer", "workspace_operator", "workspace_owner"]
WORKSPACE_EDIT_ROLES = ["workspace_operator", "workspace_owner"]
WORKSPACE_CONFIRM_ROLES = ["workspace_owner"]
WORKSPACE_RECOVER_ROLES = ["workspace_operator", "workspace_owner"]


@dataclass(frozen=True)
class WorkbenchItem:
    entry_id: str
    entry_type: str
    status: str
    timestamp: str
    title: str
    summary: str
    outcome: str
    needs_attention: bool = False
    pending: bool = False
    recoverable: bool = False
    attention_reason: str = ""
    pending_reason: str = ""
    available_actions: List[Dict[str, object]] = field(default_factory=list)
    governance: Dict[str, object] = field(default_factory=dict)
    recovery: Dict[str, object] = field(default_factory=dict)
    collaboration: Dict[str, object] = field(default_factory=dict)
    trace: Dict[str, object] = field(default_factory=dict)
    source: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return {
            "entry_id": self.entry_id,
            "entry_type": self.entry_type,
            "status": self.status,
            "timestamp": self.timestamp,
            "title": self.title,
            "summary": self.summary,
            "outcome": self.outcome,
            "needs_attention": self.needs_attention,
            "pending": self.pending,
            "recoverable": self.recoverable,
            "attention_reason": self.attention_reason,
            "pending_reason": self.pending_reason,
            "available_actions": list(self.available_actions),
            "governance": dict(self.governance),
            "recovery": dict(self.recovery),
            "collaboration": dict(self.collaboration),
            "trace": dict(self.trace),
            "source": dict(self.source),
        }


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


def _timestamp_key(value: object) -> tuple[float, str]:
    parsed = _parse_timestamp(value)
    if parsed is None:
        return (0.0, "")
    return (parsed.timestamp(), parsed.isoformat())


def _execution_outcome(status: str) -> str:
    if status == "completed_noop":
        return "no_match"
    if status == "blocked":
        return "blocked"
    if status == "partial_failed":
        return "partial_success"
    if status in {"failed", "error"}:
        return "execution_failed"
    if status in {"executed", "completed", "dry-run"}:
        return "success"
    if status in {"due", "scheduled", "paused"}:
        return "pending"
    return "unknown"


def _governance_payload(
    *,
    risk_level: object,
    policy_profile: object,
    confirmation_reasons: object,
    protected_path_hits: object,
    blocked_reasons: Optional[object] = None,
    budget_usage: Optional[object] = None,
    approval_required: bool = False,
    approval_state: str = "not_required",
) -> Dict[str, object]:
    hits = [str(item) for item in protected_path_hits if isinstance(item, str)] if isinstance(protected_path_hits, list) else []
    reasons = [str(item) for item in confirmation_reasons if isinstance(item, str)] if isinstance(confirmation_reasons, list) else []
    payload: Dict[str, object] = {
        "risk_level": str(risk_level) if isinstance(risk_level, str) else "",
        "policy_profile": str(policy_profile) if isinstance(policy_profile, str) else "",
        "confirmation_reasons": reasons,
        "protected_path_hits": hits,
        "protected_constraints_hit": bool(hits),
        "approval_required": approval_required,
        "approval_state": approval_state,
    }
    if isinstance(blocked_reasons, list):
        payload["blocked_reasons"] = [str(item) for item in blocked_reasons if isinstance(item, str)]
    if isinstance(budget_usage, dict):
        payload["budget_usage"] = dict(budget_usage)
    return payload


def _preferred_recovery_action(recovery: Dict[str, object]) -> str:
    available = recovery.get("available_actions", []) if isinstance(recovery, dict) else []
    if not isinstance(available, list):
        return ""
    action_order = ("undo", "rollback", "resume", "redo", "replay")
    available_names = {
        str(item.get("action"))
        for item in available
        if isinstance(item, dict) and isinstance(item.get("action"), str)
    }
    for action in action_order:
        if action in available_names:
            return action
    return ""


def _collaboration_payload(
    *,
    base: Path,
    entry_id: str,
    entry_type: str,
    status: str,
    title: str,
    timestamp: str,
    needs_attention: bool,
    pending: bool,
    recoverable: bool,
    governance: Dict[str, object],
    recovery: Dict[str, object],
) -> Dict[str, object]:
    approval_state = str(governance.get("approval_state", "not_required"))
    approval_required = bool(governance.get("approval_required"))
    protected_constraints_hit = bool(governance.get("protected_constraints_hit"))
    risk_level = str(governance.get("risk_level", ""))
    recover_action = _preferred_recovery_action(recovery)

    view_roles = list(WORKSPACE_VIEW_ROLES)
    edit_roles = list(WORKSPACE_EDIT_ROLES if entry_type in {"task", "rule_run", "rule_schedule"} else [])
    confirm_roles = list(WORKSPACE_CONFIRM_ROLES if approval_required or risk_level in {"high", "critical"} else [])
    recover_roles = list(WORKSPACE_RECOVER_ROLES if recoverable else [])

    secondary_channels = {"workbench_activity"}
    if entry_type == "rule_schedule":
        secondary_channels.add("schedule_dashboard")
    if recoverable:
        secondary_channels.add("recovery_center")
    if approval_required or protected_constraints_hit or risk_level in {"high", "critical"}:
        secondary_channels.add("governance_dashboard")
    if needs_attention or pending or recoverable:
        secondary_channels.add("workspace_inbox")

    if approval_state == "awaiting_confirmation":
        queue = "awaiting_confirmation"
        handoff_state = "open"
        required_action = "confirm_execution"
        assignee_role = confirm_roles[0] if confirm_roles else "workspace_owner"
        primary_channel = "workspace_inbox"
        reviewer_role = "workspace_operator"
    elif approval_state == "policy_blocked":
        queue = "policy_review"
        handoff_state = "open"
        required_action = "review_policy_block"
        assignee_role = "workspace_owner"
        primary_channel = "governance_dashboard"
        reviewer_role = "workspace_operator"
    elif needs_attention and recoverable and recover_action:
        queue = "awaiting_recovery"
        handoff_state = "open"
        required_action = recover_action
        assignee_role = recover_roles[0] if recover_roles else "workspace_operator"
        primary_channel = "recovery_center"
        reviewer_role = "workspace_owner" if risk_level in {"high", "critical"} else ""
    elif status in {"failed", "error", "blocked", "partial_failed"}:
        queue = "failed_execution"
        handoff_state = "open"
        required_action = "investigate"
        assignee_role = "workspace_operator"
        primary_channel = "workspace_inbox"
        reviewer_role = "workspace_owner" if risk_level in {"high", "critical"} else ""
    elif pending and entry_type == "rule_schedule" and status == "due":
        queue = "scheduled_delivery"
        handoff_state = "open"
        required_action = "run_rule"
        assignee_role = "workspace_operator"
        primary_channel = "workspace_inbox"
        reviewer_role = ""
    elif pending:
        queue = "scheduled_watch"
        handoff_state = "ready"
        required_action = "monitor"
        assignee_role = "workspace_operator"
        primary_channel = "workspace_inbox"
        reviewer_role = ""
    elif recoverable:
        queue = "recovery_ready"
        handoff_state = "ready"
        required_action = recover_action or "review_recovery"
        assignee_role = recover_roles[0] if recover_roles else "workspace_operator"
        primary_channel = "recovery_center"
        reviewer_role = ""
    else:
        queue = "completed"
        handoff_state = "closed"
        required_action = "none"
        assignee_role = ""
        primary_channel = "workbench_activity"
        reviewer_role = ""

    secondary_channels.add(primary_channel)
    reference_label = f"{entry_type}:{title}"

    return {
        "workspace": str(base),
        "scope": "workspace_only",
        "permissions": {
            "view_roles": view_roles,
            "edit_roles": edit_roles,
            "confirm_roles": confirm_roles,
            "recover_roles": recover_roles,
        },
        "delivery": {
            "primary_channel": primary_channel,
            "secondary_channels": sorted(secondary_channels),
            "audience_roles": sorted(set(view_roles + ([assignee_role] if assignee_role else []) + confirm_roles + recover_roles)),
        },
        "handoff": {
            "queue": queue,
            "state": handoff_state,
            "required_action": required_action,
            "assignee_role": assignee_role,
            "reviewer_role": reviewer_role,
        },
        "sharing": {
            "reference_id": entry_id,
            "reference_label": reference_label,
            "can_reference": True,
            "can_forward_within_workspace": True,
            "citation": {
                "entry_id": entry_id,
                "title": title,
                "timestamp": timestamp,
            },
        },
    }


def _recovery_payload(task: Dict[str, object]) -> Dict[str, object]:
    runtime = task.get("runtime", {})
    runtime_summary = runtime if isinstance(runtime, dict) else {}
    runtime_status = str(task.get("runtime_status") or runtime_summary.get("status") or "")
    available: List[Dict[str, object]] = []
    unavailable: List[Dict[str, object]] = []

    if bool(task.get("undoable")):
        available.append({"action": "undo", "label": "restore", "reason": "Journal-backed changes can still be restored."})
    else:
        reason = "already_restored" if str(task.get("status", "")) == "undone" else "restore_not_available"
        unavailable.append({"action": "undo", "label": "restore", "reason": reason})

    if bool(task.get("can_redo")):
        available.append({"action": "redo", "reason": "A redo path is available from task history."})
    else:
        unavailable.append({"action": "redo", "reason": "redo_not_available"})

    if bool(task.get("can_replay")):
        available.append({"action": "replay", "reason": "The task can be replayed from recorded inputs."})
    else:
        unavailable.append({"action": "replay", "reason": "replay_not_available"})

    if bool(task.get("can_resume")):
        available.append({"action": "resume", "reason": "Execution is paused and can continue from the saved step."})
    else:
        resume_reason = "task_not_paused" if runtime_status else "no_runtime_resume_state"
        unavailable.append({"action": "resume", "reason": resume_reason})

    if bool(runtime_summary.get("rollback_supported")) and not bool(task.get("undoable")):
        available.append({"action": "rollback", "label": "restore", "reason": "Runtime rollback metadata is still available."})
    else:
        rollback_reason = (
            "restore_available_via_undo"
            if bool(task.get("undoable"))
            else ("runtime_rollback_not_supported" if runtime_status else "no_runtime_rollback_state")
        )
        unavailable.append({"action": "rollback", "label": "restore", "reason": rollback_reason})

    return {
        "task_id": task.get("task_id"),
        "available_actions": available,
        "unavailable_actions": unavailable,
        "restore_available": any(item.get("label") == "restore" for item in available),
    }


def _task_attention(task: Dict[str, object], governance: Dict[str, object]) -> tuple[bool, bool, str, str]:
    status = str(task.get("status", ""))
    if governance.get("approval_state") == "awaiting_confirmation":
        return True, True, "approval_required", "awaiting_confirmation"
    if status in {"failed", "error", "blocked", "partial_failed"}:
        return True, False, "execution_issue", ""
    if status == "paused" or bool(task.get("can_resume")):
        return True, True, "", "waiting_for_resume"
    if governance.get("protected_constraints_hit"):
        return True, False, "governance_constraint", ""
    return False, False, "", ""


def _task_workbench_item(task: Dict[str, object]) -> WorkbenchItem:
    context_summary = read_task_detail_context_summary(task)
    pre_execution_context = build_pre_execution_context_summary(context_summary)
    task_id = str(task.get("task_id", "") or "")
    related_memory = build_compact_memory_view(
        Path(task.get("base", "")) if isinstance(task.get("base"), str) and task.get("base") else Path("."),
        memory_id=f"task-{task_id}" if task_id else "",
        request_id=str(context_summary.get("workspace", {}).get("request_id", "")),
        task_id=task_id,
    )
    post_execution_memory_summary = build_post_execution_memory_summary(
        context_summary,
        related_memory=related_memory,
        execution_summary={
            "status": str(task.get("status", "")),
            "outcome": _execution_outcome(str(task.get("status", ""))),
            "task_ids": [task_id] if task_id else [],
        },
        task_id=task_id,
    )
    task_status = str(task.get("status", ""))
    protected_hits = task.get("protected_path_hits")
    confirmation_reasons = task.get("confirmation_reasons")
    approval_required = (
        task_status == "blocked"
        and isinstance(confirmation_reasons, list)
        and bool(confirmation_reasons)
        and not (isinstance(protected_hits, list) and bool(protected_hits))
    )
    governance = _governance_payload(
        risk_level=task.get("risk_level"),
        policy_profile=task.get("policy_profile"),
        confirmation_reasons=confirmation_reasons,
        protected_path_hits=protected_hits,
        approval_required=approval_required,
        approval_state=(
            "awaiting_confirmation"
            if approval_required
            else ("policy_blocked" if task_status == "blocked" and isinstance(protected_hits, list) and bool(protected_hits) else "not_required")
        ),
    )
    recovery = _recovery_payload(task)
    follow_up_references = build_follow_up_references(
        context_summary,
        post_execution_memory_summary=post_execution_memory_summary,
        related_memory=related_memory,
        task_detail=task,
        governance=governance,
        recovery=recovery,
        task_id=task_id,
    )
    interaction_affordances = summarize_interaction_affordances_payload(
        build_interaction_affordances(
            context_summary,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance,
            recovery=recovery,
            task_detail=task,
            task_id=task_id,
        )
    )
    command_templates = summarize_command_templates_payload(
        build_command_templates(
            context_summary,
            interaction_affordances=interaction_affordances,
            follow_up_references=follow_up_references,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance,
            recovery=recovery,
            task_detail=task,
            task_id=task_id,
        )
    )
    session_continuity = summarize_session_continuity_payload(
        build_session_continuity(
            context_summary,
            follow_up_references=follow_up_references,
            command_templates=command_templates,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance,
            recovery=recovery,
            task_detail=task,
            task_id=task_id,
        )
    )
    user_response_context = summarize_user_response_context_payload(
        build_user_response_context(
            context_summary,
            related_memory=related_memory,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            planner_hints=context_summary.get("planner_hints"),
            policy_signals=context_summary.get("policy_signals"),
        ),
        mode="handoff",
    )
    shell_handoff_contract = summarize_shell_handoff_contract_payload(
        build_shell_handoff_contract(
            primary_result=build_shell_primary_result(
                {
                    "status": task.get("status"),
                    "message": task.get("message"),
                    "outcome": task.get("outcome"),
                    "task_id": task_id,
                },
                context_summary=context_summary,
                task_id=task_id,
            ),
            user_response_context=user_response_context,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
        )
    )
    needs_attention, pending, attention_reason, pending_reason = _task_attention(task, governance)
    timestamp = str(
        task.get("runtime", {}).get("updated_at")
        if isinstance(task.get("runtime"), dict) and task.get("runtime", {}).get("updated_at")
        else task.get("created_at", "")
    )
    collaboration = _collaboration_payload(
        base=Path(task.get("base", "")) if isinstance(task.get("base"), str) and task.get("base") else Path("."),
        entry_id=f"task:{task.get('task_id', '')}",
        entry_type="task",
        status=task_status,
        title=str(task.get("summary") or f"Task {task.get('task_id', '')}"),
        timestamp=timestamp,
        needs_attention=needs_attention,
        pending=pending,
        recoverable=bool(recovery.get("available_actions")),
        governance=governance,
        recovery=recovery,
    )
    governance["pre_execution_context"] = dict(pre_execution_context)
    governance["post_execution_memory_summary"] = dict(post_execution_memory_summary)
    governance["follow_up_references"] = dict(follow_up_references)
    governance["interaction_affordances"] = dict(interaction_affordances or {})
    governance["command_templates"] = dict(command_templates or {})
    governance["session_continuity"] = dict(session_continuity or {})
    governance["user_response_context"] = dict(user_response_context or {})
    governance["shell_handoff_contract"] = dict(shell_handoff_contract or {})
    recovery["post_execution_memory_summary"] = dict(post_execution_memory_summary)
    recovery["follow_up_references"] = dict(follow_up_references)
    recovery["interaction_affordances"] = dict(interaction_affordances or {})
    recovery["command_templates"] = dict(command_templates or {})
    recovery["session_continuity"] = dict(session_continuity or {})
    recovery["user_response_context"] = dict(user_response_context or {})
    recovery["shell_handoff_contract"] = dict(shell_handoff_contract or {})
    return WorkbenchItem(
        entry_id=f"task:{task.get('task_id', '')}",
        entry_type="task",
        status=task_status,
        timestamp=timestamp,
        title=str(task.get("summary") or f"Task {task.get('task_id', '')}"),
        summary=str(task.get("summary") or f"Task {task.get('task_id', '')}"),
        outcome=_execution_outcome(str(task.get("status", ""))),
        needs_attention=needs_attention,
        pending=pending,
        recoverable=bool(recovery.get("available_actions")),
        attention_reason=attention_reason,
        pending_reason=pending_reason,
        available_actions=list(recovery.get("available_actions", [])),
        governance=governance,
        recovery=recovery,
        collaboration=collaboration,
        trace={
            "task_id": task.get("task_id"),
            "redone_from_task_id": task.get("redone_from_task_id"),
            "replayed_from_task_id": task.get("replayed_from_task_id"),
            "undone_from_task_id": task.get("undone_from_task_id"),
        },
        source={
            "task_id": task.get("task_id"),
            "action": task.get("action"),
            "resource_type": task.get("resource_type"),
            "task_kind": task.get("task_kind"),
            "context": context_summary,
            "pre_execution_context": pre_execution_context,
            "post_execution_memory_summary": post_execution_memory_summary,
            "follow_up_references": follow_up_references,
            "interaction_affordances": interaction_affordances,
            "command_templates": command_templates,
            "session_continuity": session_continuity,
            "user_response_context": user_response_context,
            "shell_handoff_contract": shell_handoff_contract,
        },
    )


def _rule_run_workbench_item(run: Dict[str, object], task_lookup: Dict[str, Dict[str, object]]) -> WorkbenchItem:
    policy_summary = run.get("policy_summary", {})
    policy = policy_summary if isinstance(policy_summary, dict) else {}
    status = str(run.get("status", ""))
    task_id = str(run.get("task_id", ""))
    linked_task = task_lookup.get(task_id, {})
    confirmation = policy.get("confirmation", {})
    confirmation_payload = confirmation if isinstance(confirmation, dict) else {}
    confirmation_reasons = (linked_task or {}).get("confirmation_reasons")
    if not isinstance(confirmation_reasons, list) or not confirmation_reasons:
        confirmation_reasons = confirmation_payload.get("why_risky")
    approval_required = bool(confirmation_payload.get("required"))
    if bool(confirmation_payload.get("blocked")):
        approval_state = "policy_blocked"
    elif str(confirmation_payload.get("decision", "")) == "confirmable" and status == "blocked":
        approval_state = "awaiting_confirmation"
    elif approval_required:
        approval_state = "approved_execution"
    else:
        approval_state = "not_required"
    governance = _governance_payload(
        risk_level=policy.get("effective_risk_level"),
        policy_profile=policy.get("policy_profile"),
        confirmation_reasons=confirmation_reasons,
        protected_path_hits=policy.get("protected_path_hits") or (linked_task or {}).get("protected_path_hits"),
        blocked_reasons=policy.get("reasons") or run.get("report", {}).get("reasons"),
        budget_usage=policy.get("budget_usage"),
        approval_required=approval_required,
        approval_state=approval_state,
    )
    recovery = _recovery_payload(linked_task) if linked_task else {"available_actions": [], "unavailable_actions": [], "restore_available": False}
    needs_attention = status in {"blocked", "failed", "error", "partial_failed"}
    pending = approval_state == "awaiting_confirmation"
    attention_reason = "approval_required" if pending else ("rule_run_failed" if needs_attention else "")
    report = run.get("report", {})
    report_payload = report if isinstance(report, dict) else {}
    execution_summary = run.get("execution_summary", {})
    execution = execution_summary if isinstance(execution_summary, dict) else {}
    collaboration = _collaboration_payload(
        base=Path(run.get("base", "")) if isinstance(run.get("base"), str) and run.get("base") else Path("."),
        entry_id=f"rule_run:{run.get('run_id', '')}",
        entry_type="rule_run",
        status=status,
        title=f"Rule {run.get('rule_name', '')}",
        timestamp=str(run.get("completed_at") or run.get("created_at") or ""),
        needs_attention=needs_attention or governance.get("protected_constraints_hit", False),
        pending=pending,
        recoverable=bool(recovery.get("available_actions")),
        governance=governance,
        recovery=recovery,
    )
    return WorkbenchItem(
        entry_id=f"rule_run:{run.get('run_id', '')}",
        entry_type="rule_run",
        status=status,
        timestamp=str(run.get("completed_at") or run.get("created_at") or ""),
        title=f"Rule {run.get('rule_name', '')}",
        summary=str(report_payload.get("status") or status or f"Rule {run.get('rule_name', '')} run"),
        outcome=str(execution.get("outcome") or _execution_outcome(status)),
        needs_attention=needs_attention or governance.get("protected_constraints_hit", False),
        pending=pending,
        recoverable=bool(recovery.get("available_actions")),
        attention_reason=attention_reason or ("governance_constraint" if governance.get("protected_constraints_hit") else ""),
        pending_reason="awaiting_confirmation" if pending else "",
        available_actions=list(recovery.get("available_actions", [])),
        governance=governance,
        recovery=recovery,
        collaboration=collaboration,
        trace={
            "run_id": run.get("run_id"),
            "task_id": task_id or None,
            "duplicate_of_run_id": run.get("duplicate_of_run_id"),
            "rule_version": run.get("rule_version"),
        },
        source={
            "rule_name": run.get("rule_name"),
            "trigger": run.get("trigger"),
            "dry_run": bool(run.get("dry_run")),
        },
    )


def _schedule_state(rule: Dict[str, object], *, now: datetime) -> Dict[str, object]:
    schedule = rule.get("schedule", {})
    schedule_payload = schedule if isinstance(schedule, dict) else {}
    enabled = bool(rule.get("enabled"))
    interval_minutes = schedule_payload.get("interval_minutes")
    next_run_at = str(schedule_payload.get("next_run_at", "")) if schedule_payload.get("next_run_at") else ""
    parsed_next_run = _parse_timestamp(next_run_at)

    if not enabled:
        state = "disabled"
        reason = "Rule is disabled."
    elif interval_minutes is None:
        state = "manual_only"
        reason = "Rule has no automation schedule."
    elif parsed_next_run is None or parsed_next_run <= now:
        state = "due"
        reason = "Rule is ready for its next automated run."
    else:
        state = "scheduled"
        reason = "Rule is waiting for its next scheduled run."

    return {
        "name": rule.get("name"),
        "enabled": enabled,
        "interval_minutes": interval_minutes,
        "next_run_at": parsed_next_run.isoformat() if parsed_next_run is not None else next_run_at,
        "state": state,
        "reason": reason,
        "last_run": dict(rule.get("last_run", {})) if isinstance(rule.get("last_run"), dict) else {},
        "last_execution": dict(rule.get("last_execution", {})) if isinstance(rule.get("last_execution"), dict) else {},
        "source": dict(rule.get("source", {})) if isinstance(rule.get("source"), dict) else {},
    }


def _schedule_workbench_item(schedule: Dict[str, object]) -> WorkbenchItem:
    state = str(schedule.get("state", ""))
    next_run_at = str(schedule.get("next_run_at") or "")
    collaboration = _collaboration_payload(
        base=Path(schedule.get("base", "")) if isinstance(schedule.get("base"), str) and schedule.get("base") else Path("."),
        entry_id=f"rule_schedule:{schedule.get('name', '')}",
        entry_type="rule_schedule",
        status=state,
        title=f"Rule {schedule.get('name', '')}",
        timestamp=next_run_at,
        needs_attention=state == "due",
        pending=state in {"due", "scheduled"},
        recoverable=False,
        governance={},
        recovery={},
    )
    return WorkbenchItem(
        entry_id=f"rule_schedule:{schedule.get('name', '')}",
        entry_type="rule_schedule",
        status=state,
        timestamp=next_run_at,
        title=f"Rule {schedule.get('name', '')}",
        summary=str(schedule.get("reason", "")),
        outcome=_execution_outcome(state),
        needs_attention=state == "due",
        pending=state in {"due", "scheduled"},
        recoverable=False,
        attention_reason="waiting_to_run" if state == "due" else "",
        pending_reason="scheduled_waiting" if state == "scheduled" else ("waiting_to_run" if state == "due" else ""),
        available_actions=[],
        governance={},
        recovery={},
        collaboration=collaboration,
        trace={
            "last_run": dict(schedule.get("last_run", {})) if isinstance(schedule.get("last_run"), dict) else {},
            "last_execution": dict(schedule.get("last_execution", {})) if isinstance(schedule.get("last_execution"), dict) else {},
        },
        source={
            "rule_name": schedule.get("name"),
            "interval_minutes": schedule.get("interval_minutes"),
            "enabled": schedule.get("enabled"),
        },
    )


def _schedule_workbench_payload(item: WorkbenchItem, schedule: Dict[str, object]) -> Dict[str, object]:
    payload = item.to_dict()
    payload.update(
        {
            "name": schedule.get("name"),
            "enabled": schedule.get("enabled"),
            "interval_minutes": schedule.get("interval_minutes"),
            "next_run_at": schedule.get("next_run_at"),
            "state": schedule.get("state"),
            "reason": schedule.get("reason"),
            "last_run": dict(schedule.get("last_run", {})) if isinstance(schedule.get("last_run"), dict) else {},
            "last_execution": (
                dict(schedule.get("last_execution", {}))
                if isinstance(schedule.get("last_execution"), dict)
                else {}
            ),
        }
    )
    return payload


def _external_collaboration_payload(
    *,
    base: Path,
    entry_id: str,
    title: str,
    timestamp: str,
    queue: str,
    required_action: str,
    assignee_role: str,
    state: str,
    needs_attention: bool,
    pending: bool,
) -> Dict[str, object]:
    secondary_channels = {"interop_dashboard", "workbench_activity"}
    if needs_attention or pending:
        secondary_channels.add("workspace_inbox")
    audience_roles = sorted(
        {
            "workspace_viewer",
            "workspace_operator",
            "workspace_owner",
            assignee_role,
        }
        - {""}
    )
    return {
        "workspace": str(base),
        "scope": "workspace_only",
        "permissions": {
            "view_roles": list(WORKSPACE_VIEW_ROLES),
            "edit_roles": ["workspace_operator", "workspace_owner"],
            "confirm_roles": [],
            "recover_roles": [],
        },
        "delivery": {
            "primary_channel": "interop_dashboard",
            "secondary_channels": sorted(secondary_channels),
            "audience_roles": audience_roles,
        },
        "handoff": {
            "queue": queue,
            "state": state,
            "required_action": required_action,
            "assignee_role": assignee_role,
            "reviewer_role": "workspace_owner" if needs_attention else "",
        },
        "sharing": {
            "reference_id": entry_id,
            "reference_label": title,
            "can_reference": True,
            "can_forward_within_workspace": True,
            "citation": {
                "entry_id": entry_id,
                "title": title,
                "timestamp": timestamp,
            },
        },
    }


def _external_connector_workbench_item(base: Path, connector: Dict[str, object]) -> WorkbenchItem:
    name = str(connector.get("name", ""))
    status = str(connector.get("status", ""))
    findings = connector.get("findings", [])
    needs_attention = status in {"invalid", "paused"} or (isinstance(findings, list) and bool(findings))
    collaboration = _external_collaboration_payload(
        base=base,
        entry_id=f"external_connector:{name}",
        title=f"Connector {name}",
        timestamp=str(connector.get("updated_at", "")),
        queue="review_connector" if needs_attention else "connected",
        required_action="review_connector" if needs_attention else "monitor_connector",
        assignee_role="workspace_owner" if status == "invalid" else "workspace_operator",
        state="open" if needs_attention else "closed",
        needs_attention=needs_attention,
        pending=needs_attention,
    )
    return WorkbenchItem(
        entry_id=f"external_connector:{name}",
        entry_type="external_connector",
        status=status,
        timestamp=str(connector.get("updated_at", "")),
        title=f"Connector {name}",
        summary=str(connector.get("target", "")),
        outcome="blocked" if status == "invalid" else ("pending" if status == "paused" else "success"),
        needs_attention=needs_attention,
        pending=needs_attention,
        recoverable=False,
        attention_reason="connector_governance" if needs_attention else "",
        pending_reason="connector_review" if needs_attention else "",
        available_actions=[],
        governance={"findings": list(findings) if isinstance(findings, list) else []},
        recovery={},
        collaboration=collaboration,
        trace={"connector_name": name},
        source={"kind": connector.get("kind"), "target": connector.get("target")},
    )


def _external_export_workbench_item(base: Path, record: Dict[str, object]) -> WorkbenchItem:
    export_id = str(record.get("export_id", ""))
    receipt_status = str(record.get("receipt_status", ""))
    status = str(record.get("status", ""))
    pending = status == "staged" or receipt_status == "pending"
    needs_attention = receipt_status == "failed"
    if status == "staged":
        queue = "deliver_bundle"
        required_action = "deliver_bundle"
    elif receipt_status == "pending":
        queue = "await_external_receipt"
        required_action = "confirm_receipt"
    elif receipt_status == "failed":
        queue = "repair_external_delivery"
        required_action = "retry_delivery"
    else:
        queue = "delivered"
        required_action = "none"
    collaboration = _external_collaboration_payload(
        base=base,
        entry_id=f"external_export:{export_id}",
        title=f"Export {record.get('bundle_name', export_id)}",
        timestamp=str(record.get("created_at", "")),
        queue=queue,
        required_action=required_action,
        assignee_role="workspace_operator",
        state="open" if pending or needs_attention else "closed",
        needs_attention=needs_attention,
        pending=pending,
    )
    return WorkbenchItem(
        entry_id=f"external_export:{export_id}",
        entry_type="external_export",
        status=receipt_status if receipt_status not in {"", "not_requested"} else status,
        timestamp=str(record.get("created_at", "")),
        title=f"Export {record.get('bundle_name', export_id)}",
        summary=str(record.get("destination_path") or record.get("bundle_path") or ""),
        outcome="pending" if pending else ("execution_failed" if needs_attention else "success"),
        needs_attention=needs_attention,
        pending=pending,
        recoverable=False,
        attention_reason="external_delivery_failed" if needs_attention else "",
        pending_reason=queue if pending else "",
        available_actions=[],
        governance={},
        recovery={},
        collaboration=collaboration,
        trace={"export_id": export_id, "connector_name": record.get("connector_name")},
        source={"bundle_path": record.get("bundle_path"), "destination_path": record.get("destination_path")},
    )


def _external_import_workbench_item(base: Path, record: Dict[str, object]) -> WorkbenchItem:
    import_id = str(record.get("import_id", ""))
    status = str(record.get("status", ""))
    pending = status == "review_required"
    collaboration = _external_collaboration_payload(
        base=base,
        entry_id=f"external_import:{import_id}",
        title=f"Import {record.get('bundle_name', import_id)}",
        timestamp=str(record.get("created_at", "")),
        queue="review_import" if pending else "imported",
        required_action="review_import" if pending else "none",
        assignee_role="workspace_operator",
        state="open" if pending else "closed",
        needs_attention=pending,
        pending=pending,
    )
    return WorkbenchItem(
        entry_id=f"external_import:{import_id}",
        entry_type="external_import",
        status=status,
        timestamp=str(record.get("created_at", "")),
        title=f"Import {record.get('bundle_name', import_id)}",
        summary=str(record.get("source_path", "")),
        outcome="pending" if pending else "success",
        needs_attention=pending,
        pending=pending,
        recoverable=False,
        attention_reason="external_import_review" if pending else "",
        pending_reason="review_import" if pending else "",
        available_actions=[],
        governance={},
        recovery={},
        collaboration=collaboration,
        trace={"import_id": import_id, "connector_name": record.get("connector_name")},
        source={"source_path": record.get("source_path"), "staged_path": record.get("staged_path")},
    )


def _external_receipt_workbench_item(base: Path, record: Dict[str, object]) -> WorkbenchItem:
    receipt_id = str(record.get("receipt_id", ""))
    status = str(record.get("status", ""))
    needs_attention = status == "failed"
    collaboration = _external_collaboration_payload(
        base=base,
        entry_id=f"external_receipt:{receipt_id}",
        title=f"Receipt {record.get('request_id', receipt_id)}",
        timestamp=str(record.get("created_at", "")),
        queue="repair_external_delivery" if needs_attention else "receipt_recorded",
        required_action="retry_receipt" if needs_attention else "none",
        assignee_role="workspace_operator",
        state="open" if needs_attention else "closed",
        needs_attention=needs_attention,
        pending=needs_attention,
    )
    return WorkbenchItem(
        entry_id=f"external_receipt:{receipt_id}",
        entry_type="external_receipt",
        status=status,
        timestamp=str(record.get("created_at", "")),
        title=f"Receipt {record.get('request_id', receipt_id)}",
        summary=str(record.get("execution_message", "")),
        outcome="execution_failed" if needs_attention else "success",
        needs_attention=needs_attention,
        pending=needs_attention,
        recoverable=False,
        attention_reason="external_receipt_failed" if needs_attention else "",
        pending_reason="retry_receipt" if needs_attention else "",
        available_actions=[],
        governance={},
        recovery={},
        collaboration=collaboration,
        trace={"receipt_id": receipt_id, "connector_name": record.get("connector_name")},
        source={"request_id": record.get("request_id"), "bundle_id": record.get("bundle_id")},
    )


def _orchestration_available_actions(run: Dict[str, object]) -> List[Dict[str, object]]:
    actions: List[Dict[str, object]] = []
    retry = run.get("retry", {})
    if isinstance(retry, dict) and bool(retry.get("retryable")):
        actions.append({"action": "retry_orchestration", "reason": "External delivery can be retried within the configured budget."})
    compensation = run.get("compensation", {})
    if isinstance(compensation, dict) and str(compensation.get("state", "")) == "available":
        actions.append({"action": "compensate_orchestration", "reason": "Local execution succeeded far enough to support rollback compensation."})
    delivery = run.get("delivery", {})
    if isinstance(delivery, dict) and str(delivery.get("status", "")) == "awaiting_receipt":
        actions.append({"action": "confirm_receipt", "reason": "External receipt is still pending confirmation."})
    return actions


def _orchestration_collaboration_payload(base: Path, run: Dict[str, object], title: str, timestamp: str) -> Dict[str, object]:
    collaboration_payload = read_orchestration_run_collaboration(run)
    handoff_payload = (
        dict(collaboration_payload.get("handoff", {}))
        if isinstance(collaboration_payload.get("handoff"), dict)
        else {}
    )
    delivery_payload = (
        dict(collaboration_payload.get("delivery", {}))
        if isinstance(collaboration_payload.get("delivery"), dict)
        else {}
    )
    primary_channel = str(
        handoff_payload.get("primary_channel")
        or delivery_payload.get("primary_channel")
        or "workbench_activity"
    )
    sharing_payload = (
        dict(collaboration_payload.get("sharing", {}))
        if isinstance(collaboration_payload.get("sharing"), dict)
        else {}
    )
    sharing_payload.update(
        {
            "reference_id": str(run.get("run_id", "")),
            "reference_label": title,
            "citation": {
                "entry_id": str(run.get("run_id", "")),
                "title": title,
                "timestamp": timestamp,
            },
        }
    )
    return {
        "workspace": str(base),
        "scope": str(sharing_payload.get("scope") or collaboration_payload.get("workspace_scope") or "workspace_only"),
        "permissions": dict(collaboration_payload.get("permissions", {}))
        if isinstance(collaboration_payload.get("permissions"), dict)
        else {
            "view_roles": list(WORKSPACE_VIEW_ROLES),
            "edit_roles": list(WORKSPACE_EDIT_ROLES),
            "confirm_roles": list(WORKSPACE_CONFIRM_ROLES),
            "recover_roles": list(WORKSPACE_RECOVER_ROLES),
        },
        "delivery": {
            **delivery_payload,
            "primary_channel": primary_channel,
            "secondary_channels": list(delivery_payload.get("secondary_channels", []) or [primary_channel]),
            "audience_roles": list(delivery_payload.get("audience_roles", []) or list(WORKSPACE_VIEW_ROLES)),
        },
        "handoff": {
            **handoff_payload,
            "primary_channel": primary_channel,
        },
        "sharing": sharing_payload,
    }


def _orchestration_workbench_item(base: Path, run: Dict[str, object]) -> WorkbenchItem:
    context_summary = read_orchestration_run_context_summary(run)
    pre_execution_context = build_pre_execution_context_summary(context_summary)
    run_id = str(run.get("run_id", ""))
    related_memory = build_compact_memory_view(
        base,
        memory_id=f"orchestration-{run_id}" if run_id else "",
        run_id=run_id,
    )
    status = str(run.get("status", ""))
    origin = run.get("origin", {})
    origin_payload = origin if isinstance(origin, dict) else {}
    delivery = run.get("delivery", {})
    delivery_payload = delivery if isinstance(delivery, dict) else {}
    compensation = run.get("compensation", {})
    compensation_payload = compensation if isinstance(compensation, dict) else {}
    governance_payload = read_orchestration_run_governance(run)
    collaboration = _orchestration_collaboration_payload(
        base,
        run,
        f"Orchestration {origin_payload.get('reference', run_id)}",
        str(run.get("updated_at") or run.get("created_at") or ""),
    )
    handoff = collaboration.get("handoff", {}) if isinstance(collaboration.get("handoff"), dict) else {}
    pending = str(handoff.get("queue", "")) not in {"", "completed"} and status not in {"compensated", "executed", "completed", "completed_noop"}
    needs_attention = status in {"blocked", "failed", "partial_failed"} or str(compensation_payload.get("state", "")) == "available"
    recoverable = str(compensation_payload.get("state", "")) == "available"
    local_execution = run.get("local_execution", {})
    local_execution_payload = local_execution if isinstance(local_execution, dict) else {}
    task_ids = local_execution_payload.get("task_ids")
    task_list = [str(task_id) for task_id in task_ids if isinstance(task_id, str) and task_id] if isinstance(task_ids, list) else []
    post_execution_memory_summary = build_post_execution_memory_summary(
        context_summary,
        related_memory=related_memory,
        execution_summary={
            "status": status,
            "outcome": "recovered" if status == "compensated" else _execution_outcome(status),
            "task_ids": task_list,
        },
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    follow_up_references = build_follow_up_references(
        context_summary,
        post_execution_memory_summary=post_execution_memory_summary,
        related_memory=related_memory,
        orchestration_run=run,
        governance=governance_payload,
        recovery={
            "available_actions": _orchestration_available_actions(run),
            "restore_available": recoverable,
            "compensation_state": str(compensation_payload.get("state", "")),
            "task_id": compensation_payload.get("task_id"),
            "run_id": run_id,
        },
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    interaction_affordances = summarize_interaction_affordances_payload(
        build_interaction_affordances(
            context_summary,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            recovery={
                "available_actions": _orchestration_available_actions(run),
                "restore_available": recoverable,
                "compensation_state": str(compensation_payload.get("state", "")),
                "task_id": compensation_payload.get("task_id"),
                "run_id": run_id,
            },
            orchestration_run=run,
            task_id=task_list[0] if task_list else "",
            run_id=run_id,
        )
    )
    command_templates = summarize_command_templates_payload(
        build_command_templates(
            context_summary,
            interaction_affordances=interaction_affordances,
            follow_up_references=follow_up_references,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            recovery={
                "available_actions": _orchestration_available_actions(run),
                "restore_available": recoverable,
                "compensation_state": str(compensation_payload.get("state", "")),
                "task_id": compensation_payload.get("task_id"),
                "run_id": run_id,
            },
            orchestration_run=run,
            task_id=task_list[0] if task_list else "",
            run_id=run_id,
        )
    )
    session_continuity = summarize_session_continuity_payload(
        build_session_continuity(
            context_summary,
            follow_up_references=follow_up_references,
            command_templates=command_templates,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            recovery={
                "available_actions": _orchestration_available_actions(run),
                "restore_available": recoverable,
                "compensation_state": str(compensation_payload.get("state", "")),
                "task_id": compensation_payload.get("task_id"),
                "run_id": run_id,
            },
            orchestration_run=run,
            task_id=task_list[0] if task_list else "",
            run_id=run_id,
        )
    )
    user_response_context = summarize_user_response_context_payload(
        build_user_response_context(
            context_summary,
            related_memory=related_memory,
            pre_execution_context=pre_execution_context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            planner_hints=context_summary.get("planner_hints"),
            policy_signals=context_summary.get("policy_signals"),
        ),
        mode="handoff",
    )
    outcome = (
        "recovered"
        if status == "compensated"
        else ("pending" if status == "awaiting_receipt" or pending else _execution_outcome(status))
    )
    shell_handoff_contract = summarize_shell_handoff_contract_payload(
        build_shell_handoff_contract(
            primary_result=build_shell_primary_result(
                {
                    "status": run.get("status"),
                    "message": run.get("message"),
                    "outcome": outcome,
                    "run_id": run_id,
                },
                context_summary=context_summary,
                run_id=run_id,
            ),
            user_response_context=user_response_context,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
        )
    )
    summary_parts = [
        f"origin={origin_payload.get('kind', 'request')}",
        f"ref={origin_payload.get('reference', '')}",
    ]
    if str(delivery_payload.get("connector_name", "")):
        summary_parts.append(f"delivery={delivery_payload.get('connector_name')}")
    if str(delivery_payload.get("status", "")):
        summary_parts.append(f"delivery_status={delivery_payload.get('status')}")
    return WorkbenchItem(
        entry_id=f"orchestration:{run_id}",
        entry_type="orchestration_run",
        status=status,
        timestamp=str(run.get("updated_at") or run.get("created_at") or ""),
        title=f"Orchestration {origin_payload.get('reference', run_id)}",
        summary=" ".join(part for part in summary_parts if part),
        outcome=outcome,
        needs_attention=needs_attention,
        pending=pending,
        recoverable=recoverable,
        attention_reason="orchestration_recovery" if recoverable else ("orchestration_failed" if needs_attention else ""),
        pending_reason=str(handoff.get("queue", "")) if pending else "",
        available_actions=_orchestration_available_actions(run),
        governance={
            "risk_level": str(governance_payload.get("risk_level", "")),
            "approval_required": bool(governance_payload.get("approval_required")),
            "approval_state": str(governance_payload.get("approval_state", "not_required")),
            "pre_execution_context": pre_execution_context,
            "post_execution_memory_summary": post_execution_memory_summary,
            "follow_up_references": follow_up_references,
            "interaction_affordances": interaction_affordances,
            "command_templates": command_templates,
            "session_continuity": session_continuity,
            "user_response_context": user_response_context,
            "shell_handoff_contract": shell_handoff_contract,
        },
        recovery={
            "available_actions": _orchestration_available_actions(run),
            "restore_available": recoverable,
            "compensation_state": str(compensation_payload.get("state", "")),
            "task_id": compensation_payload.get("task_id"),
            "post_execution_memory_summary": post_execution_memory_summary,
            "follow_up_references": follow_up_references,
            "interaction_affordances": interaction_affordances,
            "command_templates": command_templates,
            "session_continuity": session_continuity,
            "user_response_context": user_response_context,
            "shell_handoff_contract": shell_handoff_contract,
        },
        collaboration=collaboration,
        trace={"run_id": run_id, "request_id": origin_payload.get("request_id")},
        source={
            "origin_kind": origin_payload.get("kind"),
            "origin_reference": origin_payload.get("reference"),
            "delivery_connector": delivery_payload.get("connector_name"),
            "callback_connector": delivery_payload.get("callback_connector"),
            "context": context_summary,
            "pre_execution_context": pre_execution_context,
            "post_execution_memory_summary": post_execution_memory_summary,
            "follow_up_references": follow_up_references,
            "interaction_affordances": interaction_affordances,
            "command_templates": command_templates,
            "session_continuity": session_continuity,
            "user_response_context": user_response_context,
            "shell_handoff_contract": shell_handoff_contract,
        },
    )


def _collaboration_summary(items: List[WorkbenchItem]) -> Dict[str, object]:
    queue_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    assignee_counts: Counter[str] = Counter()
    workspace_counts: Counter[str] = Counter()
    for item in items:
        collaboration = item.collaboration if isinstance(item.collaboration, dict) else {}
        handoff = collaboration.get("handoff", {}) if isinstance(collaboration.get("handoff"), dict) else {}
        delivery = collaboration.get("delivery", {}) if isinstance(collaboration.get("delivery"), dict) else {}
        workspace = str(collaboration.get("workspace", ""))
        queue = str(handoff.get("queue", ""))
        primary_channel = str(delivery.get("primary_channel", ""))
        assignee_role = str(handoff.get("assignee_role", ""))
        if queue:
            queue_counts[queue] += 1
        if primary_channel:
            channel_counts[primary_channel] += 1
        if assignee_role:
            assignee_counts[assignee_role] += 1
        if workspace:
            workspace_counts[workspace] += 1
    return {
        "item_count": len(items),
        "queue_counts": dict(queue_counts),
        "primary_channel_counts": dict(channel_counts),
        "assignee_role_counts": dict(assignee_counts),
        "workspace_counts": dict(workspace_counts),
        "approval_pending_count": queue_counts.get("awaiting_confirmation", 0),
        "recovery_pending_count": queue_counts.get("awaiting_recovery", 0) + queue_counts.get("recovery_ready", 0),
        "orchestration_retry_count": queue_counts.get("orchestration_retry", 0),
        "orchestration_compensation_count": queue_counts.get("orchestration_compensation", 0),
        "orchestration_receipt_count": queue_counts.get("await_external_receipt", 0),
        "failed_execution_count": queue_counts.get("failed_execution", 0),
        "scheduled_delivery_count": queue_counts.get("scheduled_delivery", 0),
        "shareable_count": sum(
            1
            for item in items
            if bool(
                (
                    item.collaboration.get("sharing", {})
                    if isinstance(item.collaboration.get("sharing"), dict)
                    else {}
                ).get("can_reference")
            )
        ),
    }


def _activity_filters(items: List[WorkbenchItem]) -> Dict[str, object]:
    by_type: Dict[str, int] = {}
    by_status: Dict[str, int] = {}
    by_outcome: Dict[str, int] = {}
    for item in items:
        by_type[item.entry_type] = by_type.get(item.entry_type, 0) + 1
        by_status[item.status] = by_status.get(item.status, 0) + 1
        by_outcome[item.outcome] = by_outcome.get(item.outcome, 0) + 1
    return {
        "entry_type_counts": by_type,
        "status_counts": by_status,
        "outcome_counts": by_outcome,
        "needs_attention_count": sum(1 for item in items if item.needs_attention),
        "pending_count": sum(1 for item in items if item.pending),
        "recoverable_count": sum(1 for item in items if item.recoverable),
    }


def _dedupe_items(items: List[WorkbenchItem]) -> List[WorkbenchItem]:
    deduped: List[WorkbenchItem] = []
    seen = set()
    for item in items:
        if item.entry_id in seen:
            continue
        deduped.append(item)
        seen.add(item.entry_id)
    return deduped


def _workbench_snapshot(base: Path) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    from .external_runtime import load_external_runtime_snapshot
    from .orchestration_runtime import load_orchestration_runtime_snapshot
    from .rule_runtime import list_rule_runs

    tasks_result = list_recent_tasks(normalized_base, limit=WORKBENCH_ACTIVITY_LIMIT, action="show")
    tasks = tasks_result.metadata.get("tasks", []) if tasks_result.success else []
    task_payloads = [task for task in tasks if isinstance(task, dict)]
    task_lookup = {
        str(task.get("task_id", "")): task
        for task in task_payloads
        if isinstance(task.get("task_id"), str) and task.get("task_id")
    }

    rule_runs_result = list_rule_runs(normalized_base, limit=WORKBENCH_ACTIVITY_LIMIT)
    rule_runs = rule_runs_result.metadata.get("runs", []) if rule_runs_result.success else []
    rule_run_payloads = [run for run in rule_runs if isinstance(run, dict)]

    rules_result = list_rules(normalized_base)
    rules = rules_result.metadata.get("rules", []) if rules_result.success else []
    rule_payloads = [rule for rule in rules if isinstance(rule, dict)]

    now = datetime.now(timezone.utc)
    for task in task_payloads:
        task.setdefault("base", str(normalized_base))
    for run in rule_run_payloads:
        run.setdefault("base", str(normalized_base))
    schedule_entries = [_schedule_state(rule, now=now) for rule in rule_payloads]
    for entry in schedule_entries:
        entry["base"] = str(normalized_base)
    task_items = [_task_workbench_item(task) for task in task_payloads]
    rule_run_items = [_rule_run_workbench_item(run, task_lookup) for run in rule_run_payloads]
    schedule_items = [_schedule_workbench_item(schedule) for schedule in schedule_entries]
    external_snapshot = load_external_runtime_snapshot(normalized_base)
    connector_items = [
        _external_connector_workbench_item(normalized_base, connector)
        for connector in external_snapshot["connectors"]
        if str(connector.get("status", "")) in {"invalid", "paused"}
        or bool((connector.get("findings", []) if isinstance(connector.get("findings", []), list) else []))
    ]
    export_items = [
        _external_export_workbench_item(normalized_base, record)
        for record in external_snapshot["exports"]
        if str(record.get("status", "")) == "staged"
        or str(record.get("receipt_status", "")) in {"pending", "failed"}
    ]
    import_items = [
        _external_import_workbench_item(normalized_base, record)
        for record in external_snapshot["imports"]
        if str(record.get("status", "")) == "review_required"
    ]
    receipt_items = [
        _external_receipt_workbench_item(normalized_base, record)
        for record in external_snapshot["receipts"]
        if str(record.get("status", "")) == "failed"
    ]
    external_items = connector_items + export_items + import_items + receipt_items
    orchestration_snapshot = load_orchestration_runtime_snapshot(normalized_base)
    orchestration_items = [
        _orchestration_workbench_item(normalized_base, run)
        for run in orchestration_snapshot["runs"][:WORKBENCH_ACTIVITY_LIMIT]
    ]

    activity_items = sorted(
        task_items + rule_run_items + external_items + orchestration_items,
        key=lambda item: _timestamp_key(item.timestamp),
        reverse=True,
    )
    pending_items = sorted(
        [item for item in task_items + schedule_items + external_items + orchestration_items if item.pending],
        key=lambda item: _timestamp_key(item.timestamp),
        reverse=True,
    )

    return {
        "base": normalized_base,
        "task_items": task_items,
        "rule_run_items": rule_run_items,
        "schedule_entries": schedule_entries,
        "schedule_items": schedule_items,
        "external_items": external_items,
        "external_snapshot": external_snapshot,
        "orchestration_items": orchestration_items,
        "orchestration_snapshot": orchestration_snapshot,
        "activity_items": activity_items,
        "pending_items": pending_items,
        "undoable_result": list_recent_undoable_tasks(normalized_base, limit=WORKBENCH_ACTIVITY_LIMIT, action="show"),
    }


def build_activity_view(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    items = [item.to_dict() for item in snapshot["activity_items"]]
    metadata = {
        "activity": {
            "items": items,
            "filters": _activity_filters(snapshot["activity_items"]),
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded {len(items)} recent activity item(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_inbox_view(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    inbox_items = _dedupe_items(
        sorted(
            [
                item
                for item in list(snapshot["activity_items"]) + list(snapshot["pending_items"])
                if item.needs_attention or item.pending
            ],
            key=lambda item: _timestamp_key(item.timestamp),
            reverse=True,
        )
    )
    metadata = {
        "inbox": {
            "items": [item.to_dict() for item in inbox_items],
            "count": len(inbox_items),
            "summary": _collaboration_summary(inbox_items),
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded inbox with {len(inbox_items)} item(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_recovery_center(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    recoverable_items = [item for item in snapshot["task_items"] + snapshot["orchestration_items"] if item.recoverable]
    unavailable_items = [item for item in snapshot["task_items"] if not item.recoverable]
    metadata = {
        "recovery": {
            "items": [item.to_dict() for item in recoverable_items],
            "unavailable_items": [item.to_dict() for item in unavailable_items],
            "recoverable_count": len(recoverable_items),
            "unavailable_count": len(unavailable_items),
            "summary": _collaboration_summary(recoverable_items),
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded recovery center with {len(recoverable_items)} recoverable item(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_schedule_dashboard(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    schedule_items = list(snapshot["schedule_items"])
    schedule_entries = list(snapshot["schedule_entries"])
    schedule_rules = [
        _schedule_workbench_payload(item, entry)
        for item, entry in zip(schedule_items, schedule_entries)
    ]
    recent_runs = [item.to_dict() for item in snapshot["rule_run_items"][:WORKBENCH_ACTIVITY_LIMIT]]
    metadata = {
        "schedule": {
            "rules": schedule_rules,
            "rule_count": len(schedule_items),
            "due_count": sum(1 for item in schedule_items if item.status == "due"),
            "scheduled_count": sum(1 for item in schedule_items if item.status == "scheduled"),
            "manual_only_count": sum(1 for item in schedule_items if item.status == "manual_only"),
            "disabled_count": sum(1 for item in schedule_items if item.status == "disabled"),
            "recent_runs": recent_runs,
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded schedule dashboard for {len(schedule_items)} rule(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_governance_dashboard(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    incidents = [
        item.to_dict()
        for item in snapshot["activity_items"]
        if item.needs_attention or item.governance.get("protected_constraints_hit")
    ]
    protected_hits = sum(
        1
        for item in snapshot["activity_items"]
        if item.governance.get("protected_constraints_hit")
    )
    metadata = {
        "governance": {
            "incidents": incidents,
            "incident_count": len(incidents),
            "blocked_count": sum(1 for item in snapshot["activity_items"] if item.status == "blocked"),
            "protected_constraint_count": protected_hits,
            "high_risk_count": sum(1 for item in snapshot["activity_items"] if item.governance.get("risk_level") == "high"),
            "confirmation_required_count": sum(
                1
                for item in snapshot["activity_items"]
                if item.governance.get("confirmation_reasons")
            ),
            "approval_pending_count": sum(
                1
                for item in snapshot["activity_items"]
                if item.governance.get("approval_state") == "awaiting_confirmation"
            ),
            "summary": _collaboration_summary(
                [item for item in snapshot["activity_items"] if item.needs_attention or item.governance.get("protected_constraints_hit")]
            ),
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded governance dashboard with {len(incidents)} incident(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_workbench_report(base: Path) -> OperationResult:
    snapshot = _workbench_snapshot(base)
    normalized_base = snapshot["base"]
    health = build_health_report(normalized_base).metadata.get("health", {})
    metrics = build_metrics_report(normalized_base).metadata.get("metrics", {})
    activity_items = list(snapshot["activity_items"])
    inbox_items = _dedupe_items(
        sorted(
            [
                item
                for item in activity_items + list(snapshot["pending_items"])
                if item.needs_attention or item.pending
            ],
            key=lambda item: _timestamp_key(item.timestamp),
            reverse=True,
        )
    )
    recovery_items = [item for item in snapshot["task_items"] if item.recoverable]
    recovery_items.extend(item for item in snapshot["orchestration_items"] if item.recoverable)
    schedule_items = list(snapshot["schedule_items"])
    schedule_entries = list(snapshot["schedule_entries"])
    schedule_rules = [
        _schedule_workbench_payload(item, entry)
        for item, entry in zip(schedule_items, schedule_entries)
    ]
    governance_incidents = [
        item for item in activity_items if item.needs_attention or item.governance.get("protected_constraints_hit")
    ]
    collaboration_items = _dedupe_items(
        sorted(
            activity_items + list(snapshot["pending_items"]) + recovery_items,
            key=lambda item: _timestamp_key(item.timestamp),
            reverse=True,
        )
    )
    open_handoffs = [
        item
        for item in collaboration_items
        if (
            item.collaboration.get("handoff", {})
            if isinstance(item.collaboration.get("handoff"), dict)
            else {}
        ).get("queue")
        not in {"completed", ""}
    ]
    collaboration_summary = _collaboration_summary(collaboration_items)
    external_snapshot = snapshot["external_snapshot"]
    orchestration_snapshot = snapshot["orchestration_snapshot"]

    metadata = {
        "workbench": {
            "summary": {
                "activity_count": len(activity_items),
                "inbox_count": len(inbox_items),
                "recoverable_count": len(recovery_items),
                "due_rule_count": sum(1 for item in schedule_items if item.status == "due"),
                "blocked_count": sum(1 for item in activity_items if item.status == "blocked"),
                "approval_pending_count": collaboration_summary["approval_pending_count"],
                "handoff_count": len(open_handoffs),
                "external_handoff_count": external_snapshot["summary"]["pending_handoff_count"],
                "orchestration_handoff_count": orchestration_snapshot["summary"]["pending_handoff_count"],
                "healthy": health.get("status") == "ready",
            },
            "activity": {
                "items": [item.to_dict() for item in activity_items],
                "filters": _activity_filters(activity_items),
            },
            "inbox": {
                "items": [item.to_dict() for item in inbox_items],
            },
            "recovery": {
                "items": [item.to_dict() for item in recovery_items],
            },
            "schedule": {
                "rules": schedule_rules,
            },
            "governance": {
                "incidents": [item.to_dict() for item in governance_incidents],
            },
            "handoffs": {
                "items": [item.to_dict() for item in open_handoffs],
                "summary": _collaboration_summary(open_handoffs),
            },
            "collaboration": {
                "summary": collaboration_summary,
            },
            "interop": {
                "summary": dict(external_snapshot["summary"]),
                "items": [item.to_dict() for item in snapshot["external_items"]],
            },
            "orchestration": {
                "summary": dict(orchestration_snapshot["summary"]),
                "items": [item.to_dict() for item in snapshot["orchestration_items"]],
            },
            "health": health,
            "metrics": metrics,
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded workbench with {len(activity_items)} recent activity item(s).",
        changed=False,
        path=str(normalized_base),
        metadata=metadata,
    )


def build_user_report(base: Path) -> OperationResult:
    workbench = build_workbench_report(base)
    payload = workbench.metadata.get("workbench", {}) if isinstance(workbench.metadata, dict) else {}
    summary = payload.get("summary", {}) if isinstance(payload, dict) else {}
    schedule = payload.get("schedule", {}) if isinstance(payload, dict) else {}
    governance = payload.get("governance", {}) if isinstance(payload, dict) else {}
    recovery = payload.get("recovery", {}) if isinstance(payload, dict) else {}
    collaboration = payload.get("collaboration", {}) if isinstance(payload, dict) else {}
    handoffs = payload.get("handoffs", {}) if isinstance(payload, dict) else {}
    interop = payload.get("interop", {}) if isinstance(payload, dict) else {}
    orchestration = payload.get("orchestration", {}) if isinstance(payload, dict) else {}
    health = payload.get("health", {}) if isinstance(payload, dict) else {}
    collaboration_summary = collaboration.get("summary", {}) if isinstance(collaboration, dict) else {}

    highlights = [
        f"Recent activity: {summary.get('activity_count', 0)} item(s); inbox needs attention for {summary.get('inbox_count', 0)} item(s).",
        f"Recoverable items: {summary.get('recoverable_count', 0)}; scheduled rules due now: {summary.get('due_rule_count', 0)}.",
        f"Governance incidents: {len(governance.get('incidents', [])) if isinstance(governance.get('incidents'), list) else 0}; approvals pending: {collaboration_summary.get('approval_pending_count', 0)}; external handoffs: {summary.get('external_handoff_count', 0)}; orchestration handoffs: {summary.get('orchestration_handoff_count', 0)}; health status: {health.get('status', 'unknown')}.",
    ]
    metadata = {
        "report": {
            "highlights": highlights,
            "summary": dict(summary),
            "health": health,
            "sections": {
                "recovery": recovery,
                "schedule": schedule,
                "governance": governance,
                "handoffs": handoffs,
                "collaboration": collaboration,
                "interop": interop,
                "orchestration": orchestration,
            },
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message="Loaded user-facing organization report.",
        changed=False,
        path=str(workbench.path),
        metadata=metadata,
    )
