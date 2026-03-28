"""Unified runtime context contract and boundary adapters.

Context Layer rules:

- Boundary-entry modules may construct context:
  - new request entry: ``build_runtime_context(...)``
  - derived task entry: ``build_inherited_context_summary(...)``
- Boundary adapters may backfill legacy records:
  - use the ``read_*_context_summary(...)`` helpers in this module
- Internal modules should consume only:
  - ``normalize_context_summary(...)``
  - ``build_*_context_contract(...)``
  - normalized context returned by the read/build helpers above

This keeps legacy compatibility and record-shape recovery isolated at the
boundary layer while planner/policy/executor/orchestration/workbench consume a
stable runtime context contract.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

EXTERNAL_RUNTIME_SOURCES = {"external", "connector", "webhook", "callback"}
USER_RESPONSE_RENDER_MODES = {"concise", "detailed", "diagnostics", "handoff"}


@dataclass(frozen=True)
class WorkspaceContext:
    cwd: str
    source: str
    session_id: str
    request_id: str


@dataclass(frozen=True)
class RequestContext:
    action: Optional[str] = None
    resource_type: Optional[str] = None
    flow_type: Optional[str] = None
    target: Optional[str] = None
    execute_requested: bool = False
    effective_execute: Optional[bool] = None
    force: bool = False
    approve_risky: bool = False


@dataclass(frozen=True)
class ConnectorContext:
    external_connector_name: str = ""
    receipt_connector_name: str = ""
    delivery_connector_name: str = ""
    bundle_name: str = ""
    max_retry_attempts: int = 2
    metadata_keys: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class GovernanceContext:
    decision: Optional[str] = None
    policy_profile: str = "balanced"
    effective_risk_level: str = "low"
    requires_confirmation: bool = False
    approval_granted: bool = False
    protected_path_hits: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class CollaborationContext:
    workspace_scope: str = "current_workspace"
    view_roles: List[str] = field(default_factory=list)
    edit_roles: List[str] = field(default_factory=list)
    confirm_roles: List[str] = field(default_factory=list)
    recover_roles: List[str] = field(default_factory=list)
    action_owner_role: str = ""
    approval_owner_role: str = ""
    recovery_owner_role: str = ""
    queue: str = ""
    required_action: str = ""
    assignee_role: str = ""
    primary_channel: str = ""
    sharing_scope: str = ""


@dataclass(frozen=True)
class LineageContext:
    relation_type: str = ""
    source_task_id: str = ""
    source_request_id: str = ""
    source_workspace_cwd: str = ""
    source_workspace_source: str = ""


@dataclass(frozen=True)
class MemoryBootstrapRecord:
    memory_id: str = ""
    memory_type: str = ""
    created_at: str = ""
    updated_at: str = ""
    request_id: str = ""
    task_id: str = ""
    run_id: str = ""
    relation_type: str = ""
    parent_memory_id: str = ""
    related_memory_ids: List[str] = field(default_factory=list)
    action: str = ""
    resource_type: str = ""
    target: str = ""
    connector_name: str = ""
    rule_name: str = ""
    template_name: str = ""
    policy_decision: str = ""
    confirmation_required: bool = False
    status: str = ""
    outcome: str = ""
    matched_on: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class MemoryBootstrapContext:
    status: str = "empty"
    item_count: int = 0
    anchors: Dict[str, object] = field(default_factory=dict)
    items: List[MemoryBootstrapRecord] = field(default_factory=list)


@dataclass(frozen=True)
class PlannerHintContext:
    status: str = "empty"
    recent_similar_request_count: int = 0
    recent_related_task: Dict[str, object] = field(default_factory=dict)
    recent_orchestration_delivery: Dict[str, object] = field(default_factory=dict)
    recent_rule_usage: Dict[str, object] = field(default_factory=dict)
    recent_template_usage: Dict[str, object] = field(default_factory=dict)
    reference_memory_ids: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class PolicySignalContext:
    status: str = "empty"
    recent_failure_count: int = 0
    recent_blocked_count: int = 0
    recent_compensation_count: int = 0
    recent_confirmation_required_count: int = 0
    recent_delivery_instability_count: int = 0
    repeated_target_operation_count: int = 0
    reference_memory_ids: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


@dataclass(frozen=True)
class AgentRuntimeContext:
    workspace: WorkspaceContext
    request: RequestContext
    connectors: ConnectorContext
    governance: GovernanceContext
    collaboration: CollaborationContext
    lineage: LineageContext = field(default_factory=LineageContext)
    memory: MemoryBootstrapContext = field(default_factory=MemoryBootstrapContext)
    planner_hints: PlannerHintContext = field(default_factory=PlannerHintContext)
    policy_signals: PolicySignalContext = field(default_factory=PolicySignalContext)
    pre_execution_context: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PlannerContextContract:
    request_id: str
    workspace_cwd: str
    workspace_source: str
    action: str
    resource_type: str
    flow_type: str
    target: str
    execute: bool
    force: bool
    planner_hints: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyContextContract:
    request_id: str
    workspace_source: str
    action: str
    resource_type: str
    target: str
    approve_risky: bool
    requires_confirmation: bool
    approval_state: str
    approval_granted: bool
    policy_signals: Dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecutorContextContract:
    request_id: str
    workspace_cwd: str
    workspace_source: str
    session_id: str
    action: str
    resource_type: str
    flow_type: str
    target: str
    execute_requested: bool
    effective_execute: bool
    force: bool
    approve_risky: bool
    decision: str
    requires_confirmation: bool
    approval_state: str
    approval_granted: bool
    external_connector_name: str
    receipt_connector_name: str
    delivery_connector_name: str
    bundle_name: str
    max_retry_attempts: int
    should_record_external_interop: bool
    should_record_orchestration: bool
    orchestration_origin_kind: str
    orchestration_origin_ref: str


def _normalize_string(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalize_bool(value: object, *, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    return default


def _normalize_optional_bool(value: object) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    return None


def _normalize_int(value: object, *, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_string_list(value: object) -> List[str]:
    if not isinstance(value, list):
        return []
    return [item for item in (_normalize_string(entry) for entry in value) if item]


def _normalize_memory_bootstrap_record(payload: object) -> Dict[str, object]:
    record = payload if isinstance(payload, dict) else {}
    return {
        "memory_id": _normalize_string(record.get("memory_id")),
        "memory_type": _normalize_string(record.get("memory_type")),
        "created_at": _normalize_string(record.get("created_at")),
        "updated_at": _normalize_string(record.get("updated_at")),
        "request_id": _normalize_string(record.get("request_id")),
        "task_id": _normalize_string(record.get("task_id")),
        "run_id": _normalize_string(record.get("run_id")),
        "relation_type": _normalize_string(record.get("relation_type")),
        "parent_memory_id": _normalize_string(record.get("parent_memory_id")),
        "related_memory_ids": _normalize_string_list(record.get("related_memory_ids")),
        "action": _normalize_string(record.get("action")),
        "resource_type": _normalize_string(record.get("resource_type")),
        "target": _normalize_string(record.get("target")),
        "connector_name": _normalize_string(record.get("connector_name")),
        "rule_name": _normalize_string(record.get("rule_name")),
        "template_name": _normalize_string(record.get("template_name")),
        "policy_decision": _normalize_string(record.get("policy_decision")),
        "confirmation_required": _normalize_bool(record.get("confirmation_required"), default=False),
        "status": _normalize_string(record.get("status")),
        "outcome": _normalize_string(record.get("outcome")),
        "matched_on": _normalize_string_list(record.get("matched_on")),
    }


def _normalize_memory_bootstrap(payload: object) -> Dict[str, object]:
    memory = payload if isinstance(payload, dict) else {}
    anchors = _dict_value(memory.get("anchors"))
    items = memory.get("items")
    normalized_items = []
    if isinstance(items, list):
        normalized_items = [_normalize_memory_bootstrap_record(item) for item in items if isinstance(item, dict)]
    item_count = _normalize_int(memory.get("item_count"), default=len(normalized_items))
    if item_count < len(normalized_items):
        item_count = len(normalized_items)
    status = _normalize_string(memory.get("status")) or ("ready" if normalized_items else "empty")
    return {
        "status": status,
        "item_count": item_count,
        "anchors": {
            "action": _normalize_string(anchors.get("action")),
            "resource_type": _normalize_string(anchors.get("resource_type")),
            "target": _normalize_string(anchors.get("target")),
            "workspace_cwd": _normalize_string(anchors.get("workspace_cwd")),
            "workspace_source": _normalize_string(anchors.get("workspace_source")),
            "connector_name": _normalize_string(anchors.get("connector_name")),
            "rule_name": _normalize_string(anchors.get("rule_name")),
            "template_name": _normalize_string(anchors.get("template_name")),
            "task_id": _normalize_string(anchors.get("task_id")),
            "run_id": _normalize_string(anchors.get("run_id")),
        },
        "items": normalized_items,
    }


def _normalize_planner_hints(payload: object) -> Dict[str, object]:
    hints = payload if isinstance(payload, dict) else {}
    recent_task = hints.get("recent_related_task")
    recent_orchestration = hints.get("recent_orchestration_delivery")
    recent_rule_usage = hints.get("recent_rule_usage")
    recent_template_usage = hints.get("recent_template_usage")
    return {
        "status": _normalize_string(hints.get("status")) or "empty",
        "recent_similar_request_count": _normalize_int(
            hints.get("recent_similar_request_count"),
            default=0,
        ),
        "recent_related_task": _dict_value(recent_task),
        "recent_orchestration_delivery": _dict_value(recent_orchestration),
        "recent_rule_usage": _dict_value(recent_rule_usage),
        "recent_template_usage": _dict_value(recent_template_usage),
        "reference_memory_ids": _normalize_string_list(hints.get("reference_memory_ids")),
        "warnings": _normalize_string_list(hints.get("warnings")),
    }


def _normalize_policy_signals(payload: object) -> Dict[str, object]:
    signals = payload if isinstance(payload, dict) else {}
    return {
        "status": _normalize_string(signals.get("status")) or "empty",
        "recent_failure_count": _normalize_int(signals.get("recent_failure_count"), default=0),
        "recent_blocked_count": _normalize_int(signals.get("recent_blocked_count"), default=0),
        "recent_compensation_count": _normalize_int(signals.get("recent_compensation_count"), default=0),
        "recent_confirmation_required_count": _normalize_int(
            signals.get("recent_confirmation_required_count"),
            default=0,
        ),
        "recent_delivery_instability_count": _normalize_int(
            signals.get("recent_delivery_instability_count"),
            default=0,
        ),
        "repeated_target_operation_count": _normalize_int(
            signals.get("repeated_target_operation_count"),
            default=0,
        ),
        "reference_memory_ids": _normalize_string_list(signals.get("reference_memory_ids")),
        "warnings": _normalize_string_list(signals.get("warnings")),
    }


def _normalize_pre_execution_context(payload: object) -> Dict[str, object]:
    context = payload if isinstance(payload, dict) else {}
    similar = _dict_value(context.get("recent_similar_requests"))
    history = _dict_value(context.get("recent_related_history"))
    repeated = _dict_value(context.get("recent_repeated_operations"))
    orchestration = _dict_value(context.get("recent_orchestration_history"))
    recent_delivery = _dict_value(orchestration.get("recent_delivery"))
    return {
        "status": _normalize_string(context.get("status")) or "empty",
        "recent_similar_requests": {
            "count": _normalize_int(similar.get("count"), default=0),
            "reference_memory_ids": _normalize_string_list(similar.get("reference_memory_ids")),
        },
        "recent_related_history": {
            "failure_count": _normalize_int(history.get("failure_count"), default=0),
            "blocked_count": _normalize_int(history.get("blocked_count"), default=0),
            "compensation_count": _normalize_int(history.get("compensation_count"), default=0),
            "confirmation_required_count": _normalize_int(
                history.get("confirmation_required_count"),
                default=0,
            ),
            "reference_memory_ids": _normalize_string_list(history.get("reference_memory_ids")),
        },
        "recent_repeated_operations": {
            "count": _normalize_int(repeated.get("count"), default=0),
            "reference_memory_ids": _normalize_string_list(repeated.get("reference_memory_ids")),
        },
        "recent_orchestration_history": {
            "instability_count": _normalize_int(orchestration.get("instability_count"), default=0),
            "recent_delivery": {
                "memory_id": _normalize_string(recent_delivery.get("memory_id")),
                "run_id": _normalize_string(recent_delivery.get("run_id")),
                "connector_name": _normalize_string(recent_delivery.get("connector_name")),
                "status": _normalize_string(recent_delivery.get("status")),
                "outcome": _normalize_string(recent_delivery.get("outcome")),
                "created_at": _normalize_string(recent_delivery.get("created_at")),
            },
            "reference_memory_ids": _normalize_string_list(orchestration.get("reference_memory_ids")),
        },
        "reference_memory_ids": _normalize_string_list(context.get("reference_memory_ids")),
        "warnings": _normalize_string_list(context.get("warnings")),
    }


def _normalize_post_execution_memory_summary(payload: object) -> Dict[str, object]:
    summary = payload if isinstance(payload, dict) else {}
    similar = _dict_value(summary.get("recent_similar_completed_actions"))
    failures = _dict_value(summary.get("recent_target_failures"))
    lineage = _dict_value(summary.get("recent_lineage"))
    history_reference = _dict_value(lineage.get("history_reference"))
    recovery_candidate = _dict_value(lineage.get("recent_recovery_candidate"))
    orchestration = _dict_value(summary.get("recent_orchestration_or_delivery"))
    recent_ref = _dict_value(orchestration.get("recent_orchestration_ref"))
    return {
        "status": _normalize_string(summary.get("status")) or "empty",
        "recent_similar_completed_actions": {
            "count": _normalize_int(similar.get("count"), default=0),
            "reference_memory_ids": _normalize_string_list(similar.get("reference_memory_ids")),
        },
        "recent_target_failures": {
            "count": _normalize_int(failures.get("count"), default=0),
            "reference_memory_ids": _normalize_string_list(failures.get("reference_memory_ids")),
        },
        "recent_lineage": {
            "relation_type": _normalize_string(lineage.get("relation_type")),
            "related_task_id": _normalize_string(lineage.get("related_task_id")),
            "history_reference": {
                "request_id": _normalize_string(history_reference.get("request_id")),
                "task_id": _normalize_string(history_reference.get("task_id")),
                "run_id": _normalize_string(history_reference.get("run_id")),
            },
            "recent_recovery_candidate": {
                "task_id": _normalize_string(recovery_candidate.get("task_id")),
                "relation": _normalize_string(recovery_candidate.get("relation")),
            },
        },
        "recent_orchestration_or_delivery": {
            "instability_count": _normalize_int(orchestration.get("instability_count"), default=0),
            "recent_orchestration_ref": {
                "memory_id": _normalize_string(recent_ref.get("memory_id")),
                "run_id": _normalize_string(recent_ref.get("run_id")),
                "connector_name": _normalize_string(recent_ref.get("connector_name")),
                "status": _normalize_string(recent_ref.get("status")),
                "outcome": _normalize_string(recent_ref.get("outcome")),
                "created_at": _normalize_string(recent_ref.get("created_at")),
            },
            "reference_memory_ids": _normalize_string_list(orchestration.get("reference_memory_ids")),
        },
        "reference_memory_ids": _normalize_string_list(summary.get("reference_memory_ids")),
        "warnings": _normalize_string_list(summary.get("warnings")),
    }


def _normalize_follow_up_reference_entry(payload: object) -> Dict[str, object]:
    entry = payload if isinstance(payload, dict) else {}
    return {
        "entry_id": _normalize_string(entry.get("entry_id")),
        "task_id": _normalize_string(entry.get("task_id")),
        "run_id": _normalize_string(entry.get("run_id")),
        "request_id": _normalize_string(entry.get("request_id")),
        "memory_id": _normalize_string(entry.get("memory_id")),
        "queue": _normalize_string(entry.get("queue")),
        "relation_type": _normalize_string(entry.get("relation_type")),
        "why_this_reference": _normalize_string(entry.get("why_this_reference")),
    }


def _normalize_follow_up_references(payload: object) -> Dict[str, object]:
    references = payload if isinstance(payload, dict) else {}
    recovery = _normalize_follow_up_reference_entry(references.get("related_recovery_entry"))
    governance = _normalize_follow_up_reference_entry(references.get("related_governance_review_ref"))
    request_ref = _normalize_follow_up_reference_entry(references.get("recent_similar_request_ref"))
    history_ref = _normalize_follow_up_reference_entry(references.get("history_reference"))
    return {
        "status": _normalize_string(references.get("status")) or "empty",
        "related_task_id": _normalize_string(references.get("related_task_id")),
        "undo_candidate_task_id": _normalize_string(references.get("undo_candidate_task_id")),
        "redo_candidate_task_id": _normalize_string(references.get("redo_candidate_task_id")),
        "replay_candidate_task_id": _normalize_string(references.get("replay_candidate_task_id")),
        "related_orchestration_run_id": _normalize_string(references.get("related_orchestration_run_id")),
        "related_recovery_entry": recovery,
        "related_governance_review_ref": governance,
        "recent_similar_request_ref": request_ref,
        "history_reference": history_ref,
        "reference_memory_ids": _normalize_string_list(references.get("reference_memory_ids")),
        "warnings": _normalize_string_list(references.get("warnings")),
    }


def _normalize_interaction_affordance_entry(payload: object) -> Dict[str, object]:
    entry = payload if isinstance(payload, dict) else {}
    return {
        "affordance_type": _normalize_string(entry.get("affordance_type")),
        "label": _normalize_string(entry.get("label")),
        "target_id": _normalize_string(entry.get("target_id")),
        "reason": _normalize_string(entry.get("reason")),
        "recommended_mode": normalize_user_response_render_mode(entry.get("recommended_mode")),
        "safe_to_preview": _normalize_bool(entry.get("safe_to_preview"), default=False),
        "requires_explicit_confirmation": _normalize_bool(
            entry.get("requires_explicit_confirmation"),
            default=False,
        ),
    }


def _normalize_interaction_affordances(payload: object) -> Dict[str, object]:
    affordances = payload if isinstance(payload, dict) else {}
    items_payload = affordances.get("items")
    items: List[Dict[str, object]] = []
    if isinstance(items_payload, list):
        items = [
            _normalize_interaction_affordance_entry(item)
            for item in items_payload
            if isinstance(item, dict)
        ]
    status = _normalize_string(affordances.get("status")) or ("ready" if items else "empty")
    return {
        "status": status,
        "items": items,
        "reference_memory_ids": _normalize_string_list(affordances.get("reference_memory_ids")),
        "warnings": _normalize_string_list(affordances.get("warnings")),
    }


def _normalize_command_template_entry(payload: object) -> Dict[str, object]:
    entry = payload if isinstance(payload, dict) else {}
    return {
        "template_type": _normalize_string(entry.get("template_type")),
        "label": _normalize_string(entry.get("label")),
        "command_text": _normalize_string(entry.get("command_text")),
        "natural_language_form": _normalize_string(entry.get("natural_language_form")),
        "target_id": _normalize_string(entry.get("target_id")),
        "requires_confirmation": _normalize_bool(
            entry.get("requires_confirmation"),
            default=False,
        ),
        "safe_preview_first": _normalize_bool(entry.get("safe_preview_first"), default=False),
        "reason": _normalize_string(entry.get("reason")),
    }


def _normalize_command_templates(payload: object) -> Dict[str, object]:
    templates = payload if isinstance(payload, dict) else {}
    items_payload = templates.get("items")
    items: List[Dict[str, object]] = []
    if isinstance(items_payload, list):
        items = [
            _normalize_command_template_entry(item)
            for item in items_payload
            if isinstance(item, dict)
        ]
    status = _normalize_string(templates.get("status")) or ("ready" if items else "empty")
    return {
        "status": status,
        "items": items,
        "warnings": _normalize_string_list(templates.get("warnings")),
    }


def _normalize_session_continuity(payload: object) -> Dict[str, object]:
    continuity = payload if isinstance(payload, dict) else {}
    focus = _dict_value(continuity.get("focus"))
    carry_refs = _dict_value(continuity.get("carry_forward_references"))
    carry_templates = _dict_value(continuity.get("carry_forward_command_templates"))
    handoff = _dict_value(continuity.get("active_handoff"))
    recent_focus = _dict_value(continuity.get("recent_focus"))
    return {
        "status": _normalize_string(continuity.get("status")) or "empty",
        "focus": {
            "request_id": _normalize_string(focus.get("request_id")),
            "task_id": _normalize_string(focus.get("task_id")),
            "run_id": _normalize_string(focus.get("run_id")),
            "recovery_entry_id": _normalize_string(focus.get("recovery_entry_id")),
            "governance_entry_id": _normalize_string(focus.get("governance_entry_id")),
            "target": _normalize_string(focus.get("target")),
            "resource_type": _normalize_string(focus.get("resource_type")),
        },
        "carry_forward_references": {
            "related_task_id": _normalize_string(carry_refs.get("related_task_id")),
            "related_orchestration_run_id": _normalize_string(
                carry_refs.get("related_orchestration_run_id")
            ),
            "recent_similar_request_id": _normalize_string(
                carry_refs.get("recent_similar_request_id")
            ),
            "history_reference": {
                "request_id": _normalize_string(
                    _dict_value(carry_refs.get("history_reference")).get("request_id")
                ),
                "task_id": _normalize_string(
                    _dict_value(carry_refs.get("history_reference")).get("task_id")
                ),
                "run_id": _normalize_string(
                    _dict_value(carry_refs.get("history_reference")).get("run_id")
                ),
                "relation_type": _normalize_string(
                    _dict_value(carry_refs.get("history_reference")).get("relation_type")
                ),
            },
            "recovery_entry_id": _normalize_string(carry_refs.get("recovery_entry_id")),
            "governance_entry_id": _normalize_string(carry_refs.get("governance_entry_id")),
        },
        "carry_forward_command_templates": {
            "status": _normalize_string(carry_templates.get("status")) or "empty",
            "count": _normalize_int(carry_templates.get("count"), default=0),
            "items": [
                _normalize_command_template_entry(item)
                for item in carry_templates.get("items", [])
                if isinstance(item, dict)
            ],
        },
        "active_handoff": {
            "status": _normalize_string(handoff.get("status")) or "empty",
            "queue": _normalize_string(handoff.get("queue")),
            "required_action": _normalize_string(handoff.get("required_action")),
            "assignee_role": _normalize_string(handoff.get("assignee_role")),
            "primary_channel": _normalize_string(handoff.get("primary_channel")),
            "review_state": _normalize_string(handoff.get("review_state")),
            "recovery_available": _normalize_bool(handoff.get("recovery_available"), default=False),
        },
        "recent_focus": {
            "target": _normalize_string(recent_focus.get("target")),
            "resource_type": _normalize_string(recent_focus.get("resource_type")),
            "repeated_operation_count": _normalize_int(
                recent_focus.get("repeated_operation_count"),
                default=0,
            ),
            "recent_failure_count": _normalize_int(
                recent_focus.get("recent_failure_count"),
                default=0,
            ),
            "recent_delivery_instability_count": _normalize_int(
                recent_focus.get("recent_delivery_instability_count"),
                default=0,
            ),
        },
        "reference_memory_ids": _normalize_string_list(continuity.get("reference_memory_ids")),
        "warnings": _normalize_string_list(continuity.get("warnings")),
    }


def _normalize_shell_handoff_contract(payload: object) -> Dict[str, object]:
    handoff = payload if isinstance(payload, dict) else {}
    return {
        "status": _normalize_string(handoff.get("status")) or "empty",
        "contract_version": _normalize_string(handoff.get("contract_version")) or "1.0",
        "mode": _normalize_string(handoff.get("mode")) or "handoff",
        "required_fields": _normalize_string_list(handoff.get("required_fields")),
        "primary_result": _normalize_shell_primary_result(handoff.get("primary_result")),
        "user_response_context": _normalize_user_response_context(
            handoff.get("user_response_context")
        ),
        "interaction_affordances": _normalize_interaction_affordances(
            handoff.get("interaction_affordances")
        ),
        "command_templates": _normalize_command_templates(handoff.get("command_templates")),
        "session_continuity": _normalize_session_continuity(handoff.get("session_continuity")),
        "warnings": _normalize_string_list(handoff.get("warnings")),
    }


def _normalize_shell_primary_result(payload: object) -> Dict[str, object]:
    result = payload if isinstance(payload, dict) else {}
    return {
        "status": _normalize_string(result.get("status")) or "unknown",
        "outcome": _normalize_string(result.get("outcome")),
        "message": _normalize_string(result.get("message")),
        "action": _normalize_string(result.get("action")),
        "resource_type": _normalize_string(result.get("resource_type")),
        "target": _normalize_string(result.get("target")),
        "task_id": _normalize_string(result.get("task_id")),
        "run_id": _normalize_string(result.get("run_id")),
    }


def _normalize_related_memory_overview(payload: object) -> Dict[str, object]:
    overview = payload if isinstance(payload, dict) else {}
    counts = _dict_value(overview.get("by_type"))
    related_counts = _dict_value(overview.get("related_by_type"))
    return {
        "status": _normalize_string(overview.get("status")) or "empty",
        "item_count": _normalize_int(overview.get("item_count"), default=0),
        "recent_related_count": _normalize_int(overview.get("recent_related_count"), default=0),
        "by_type": {str(key): _normalize_int(value, default=0) for key, value in counts.items()},
        "related_by_type": {
            str(key): _normalize_int(value, default=0) for key, value in related_counts.items()
        },
    }


def _normalize_user_response_context(payload: object) -> Dict[str, object]:
    context = payload if isinstance(payload, dict) else {}
    why = _dict_value(context.get("why_this_request_matters"))
    watch = _dict_value(context.get("what_to_watch"))
    happened = _dict_value(context.get("what_happened"))
    next_payload = _dict_value(context.get("what_you_can_check_next"))
    return {
        "status": _normalize_string(context.get("status")) or "empty",
        "why_this_request_matters": {
            "similar_request_count": _normalize_int(why.get("similar_request_count"), default=0),
            "repeated_operation_count": _normalize_int(why.get("repeated_operation_count"), default=0),
            "recent_rule_usage": _dict_value(why.get("recent_rule_usage")),
            "recent_template_usage": _dict_value(why.get("recent_template_usage")),
            "reference_memory_ids": _normalize_string_list(why.get("reference_memory_ids")),
        },
        "what_to_watch": {
            "failure_count": _normalize_int(watch.get("failure_count"), default=0),
            "blocked_count": _normalize_int(watch.get("blocked_count"), default=0),
            "confirmation_history_count": _normalize_int(
                watch.get("confirmation_history_count"),
                default=0,
            ),
            "delivery_instability_count": _normalize_int(
                watch.get("delivery_instability_count"),
                default=0,
            ),
            "warnings": _normalize_string_list(watch.get("warnings")),
            "reference_memory_ids": _normalize_string_list(watch.get("reference_memory_ids")),
        },
        "what_happened": {
            "status": _normalize_string(happened.get("status")) or "empty",
            "similar_completed_count": _normalize_int(happened.get("similar_completed_count"), default=0),
            "target_failure_count": _normalize_int(happened.get("target_failure_count"), default=0),
            "related_task_id": _normalize_string(happened.get("related_task_id")),
            "related_orchestration_run_id": _normalize_string(
                happened.get("related_orchestration_run_id")
            ),
            "related_memory_overview": _normalize_related_memory_overview(
                happened.get("related_memory_overview")
            ),
            "reference_memory_ids": _normalize_string_list(happened.get("reference_memory_ids")),
        },
        "what_you_can_check_next": {
            "follow_up_references": _normalize_follow_up_references(
                next_payload.get("follow_up_references")
            ),
            "reference_memory_ids": _normalize_string_list(next_payload.get("reference_memory_ids")),
            "warnings": _normalize_string_list(next_payload.get("warnings")),
        },
        "reference_memory_ids": _normalize_string_list(context.get("reference_memory_ids")),
        "warnings": _normalize_string_list(context.get("warnings")),
    }


def as_context_summary(payload: object) -> Dict[str, object]:
    if isinstance(payload, AgentRuntimeContext):
        return normalize_context_summary(payload.to_dict())
    if hasattr(payload, "to_dict") and callable(getattr(payload, "to_dict")):
        try:
            return normalize_context_summary(payload.to_dict())
        except TypeError:
            return normalize_context_summary(payload)
    return normalize_context_summary(payload)


def build_legacy_context_summary(
    *,
    cwd: str = "",
    source: str = "",
    session_id: str = "",
    request_id: str = "",
    action: str = "",
    resource_type: str = "",
    flow_type: str = "",
    target: str = "",
    execute_requested: bool = False,
    effective_execute: Optional[bool] = None,
    force: bool = False,
    approve_risky: bool = False,
    external_connector_name: str = "",
    receipt_connector_name: str = "",
    delivery_connector_name: str = "",
    bundle_name: str = "",
    max_retry_attempts: int = 2,
    metadata_keys: Optional[List[str]] = None,
    decision: str = "",
    policy_profile: str = "balanced",
    effective_risk_level: str = "low",
    requires_confirmation: bool = False,
    approval_granted: bool = False,
    protected_path_hits: Optional[List[str]] = None,
    workspace_scope: str = "current_workspace",
    view_roles: Optional[List[str]] = None,
    edit_roles: Optional[List[str]] = None,
    confirm_roles: Optional[List[str]] = None,
    recover_roles: Optional[List[str]] = None,
    action_owner_role: str = "",
    approval_owner_role: str = "",
    recovery_owner_role: str = "",
    queue: str = "",
    required_action: str = "",
    assignee_role: str = "",
    primary_channel: str = "",
    sharing_scope: str = "",
    relation_type: str = "",
    source_task_id: str = "",
    source_request_id: str = "",
    source_workspace_cwd: str = "",
    source_workspace_source: str = "",
    memory: Optional[Dict[str, object]] = None,
    planner_hints: Optional[Dict[str, object]] = None,
    policy_signals: Optional[Dict[str, object]] = None,
    pre_execution_context: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    return normalize_context_summary(
        {
            "workspace": {
                "cwd": cwd,
                "source": source,
                "session_id": session_id,
                "request_id": request_id,
            },
            "request": {
                "action": action or None,
                "resource_type": resource_type or None,
                "flow_type": flow_type or None,
                "target": target or None,
                "execute_requested": execute_requested,
                "effective_execute": effective_execute,
                "force": force,
                "approve_risky": approve_risky,
            },
            "connectors": {
                "external_connector_name": external_connector_name,
                "receipt_connector_name": receipt_connector_name,
                "delivery_connector_name": delivery_connector_name,
                "bundle_name": bundle_name,
                "max_retry_attempts": max_retry_attempts,
                "metadata_keys": list(metadata_keys or []),
            },
            "governance": {
                "decision": decision or None,
                "policy_profile": policy_profile,
                "effective_risk_level": effective_risk_level,
                "requires_confirmation": requires_confirmation,
                "approval_granted": approval_granted,
                "protected_path_hits": list(protected_path_hits or []),
            },
            "collaboration": {
                "workspace_scope": workspace_scope,
                "view_roles": list(view_roles or []),
                "edit_roles": list(edit_roles or []),
                "confirm_roles": list(confirm_roles or []),
                "recover_roles": list(recover_roles or []),
                "action_owner_role": action_owner_role,
                "approval_owner_role": approval_owner_role,
                "recovery_owner_role": recovery_owner_role,
                "queue": queue,
                "required_action": required_action,
                "assignee_role": assignee_role,
                "primary_channel": primary_channel,
                "sharing_scope": sharing_scope,
            },
            "lineage": {
                "relation_type": relation_type,
                "source_task_id": source_task_id,
                "source_request_id": source_request_id,
                "source_workspace_cwd": source_workspace_cwd,
                "source_workspace_source": source_workspace_source,
            },
            "memory": memory or {},
            "planner_hints": planner_hints or {},
            "policy_signals": policy_signals or {},
            "pre_execution_context": pre_execution_context or {},
        }
    )


def _dict_value(payload: object) -> Dict[str, Any]:
    return payload if isinstance(payload, dict) else {}


def _nested_dict(payload: object, *keys: str) -> Dict[str, Any]:
    current = _dict_value(payload)
    for key in keys:
        current = _dict_value(current.get(key))
    return current


def _nested_value(payload: object, *keys: str) -> object:
    current: object = payload
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current


def _non_empty_context_summary(payload: object) -> Optional[Dict[str, object]]:
    if not isinstance(payload, dict):
        return None
    normalized = normalize_context_summary(payload)
    non_memory_sections = {
        key: value
        for key, value in normalized.items()
        if key not in {"memory", "planner_hints", "policy_signals", "pre_execution_context"} and isinstance(value, dict)
    }
    has_non_memory_values = any(
        value
        for section in non_memory_sections.values()
        for value in section.values()
    )
    memory_payload = _dict_value(normalized.get("memory"))
    memory_anchors = _dict_value(memory_payload.get("anchors"))
    has_memory_values = _normalize_int(memory_payload.get("item_count"), default=0) > 0 or any(memory_anchors.values())
    planner_hints_payload = _dict_value(normalized.get("planner_hints"))
    policy_signals_payload = _dict_value(normalized.get("policy_signals"))
    pre_execution_payload = _dict_value(normalized.get("pre_execution_context"))
    has_planner_hint_values = (
        _normalize_string(planner_hints_payload.get("status")) == "ready"
        or _normalize_int(planner_hints_payload.get("recent_similar_request_count"), default=0) > 0
        or bool(_normalize_string_list(planner_hints_payload.get("reference_memory_ids")))
        or bool(_normalize_string_list(planner_hints_payload.get("warnings")))
    )
    has_policy_signal_values = (
        _normalize_string(policy_signals_payload.get("status")) == "ready"
        or _normalize_int(policy_signals_payload.get("recent_failure_count"), default=0) > 0
        or _normalize_int(policy_signals_payload.get("recent_blocked_count"), default=0) > 0
        or _normalize_int(policy_signals_payload.get("recent_compensation_count"), default=0) > 0
        or _normalize_int(policy_signals_payload.get("recent_confirmation_required_count"), default=0) > 0
        or _normalize_int(policy_signals_payload.get("recent_delivery_instability_count"), default=0) > 0
        or _normalize_int(policy_signals_payload.get("repeated_target_operation_count"), default=0) > 0
        or bool(_normalize_string_list(policy_signals_payload.get("reference_memory_ids")))
        or bool(_normalize_string_list(policy_signals_payload.get("warnings")))
    )
    has_pre_execution_values = (
        _normalize_string(pre_execution_payload.get("status")) == "ready"
        or _normalize_int(_nested_value(pre_execution_payload, "recent_similar_requests", "count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_related_history", "failure_count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_related_history", "blocked_count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_related_history", "compensation_count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_related_history", "confirmation_required_count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_repeated_operations", "count"), default=0) > 0
        or _normalize_int(_nested_value(pre_execution_payload, "recent_orchestration_history", "instability_count"), default=0) > 0
        or bool(_normalize_string_list(pre_execution_payload.get("reference_memory_ids")))
        or bool(_normalize_string_list(pre_execution_payload.get("warnings")))
    )
    if has_non_memory_values or has_memory_values or has_planner_hint_values or has_policy_signal_values or has_pre_execution_values:
        return normalized
    return None


def _context_summary_from_candidates(*candidates: object) -> Optional[Dict[str, object]]:
    for candidate in candidates:
        summary = _non_empty_context_summary(candidate)
        if summary is not None:
            return summary
    return None


def normalize_context_summary(payload: object) -> Dict[str, object]:
    context = payload if isinstance(payload, dict) else {}
    workspace = context.get("workspace", {})
    request = context.get("request", {})
    connectors = context.get("connectors", {})
    governance = context.get("governance", {})
    collaboration = context.get("collaboration", {})
    lineage = context.get("lineage", {})
    workspace_payload = workspace if isinstance(workspace, dict) else {}
    request_payload = request if isinstance(request, dict) else {}
    connector_payload = connectors if isinstance(connectors, dict) else {}
    governance_payload = governance if isinstance(governance, dict) else {}
    collaboration_payload = collaboration if isinstance(collaboration, dict) else {}
    lineage_payload = lineage if isinstance(lineage, dict) else {}
    memory_payload = _normalize_memory_bootstrap(context.get("memory"))
    planner_hints_payload = _normalize_planner_hints(context.get("planner_hints"))
    policy_signals_payload = _normalize_policy_signals(context.get("policy_signals"))
    pre_execution_payload = _normalize_pre_execution_context(context.get("pre_execution_context"))
    collaboration_permissions = _dict_value(collaboration_payload.get("permissions"))
    collaboration_responsibility = _dict_value(collaboration_payload.get("responsibility"))
    collaboration_handoff = _dict_value(collaboration_payload.get("handoff"))
    collaboration_sharing = _dict_value(collaboration_payload.get("sharing"))
    return {
        "workspace": {
            "cwd": _normalize_string(workspace_payload.get("cwd")),
            "source": _normalize_string(workspace_payload.get("source")),
            "session_id": _normalize_string(workspace_payload.get("session_id")),
            "request_id": _normalize_string(workspace_payload.get("request_id")),
        },
        "request": {
            "action": _normalize_string(request_payload.get("action")) or None,
            "resource_type": _normalize_string(request_payload.get("resource_type")) or None,
            "flow_type": _normalize_string(request_payload.get("flow_type")) or None,
            "target": _normalize_string(request_payload.get("target")) or None,
            "execute_requested": _normalize_bool(request_payload.get("execute_requested"), default=False),
            "effective_execute": _normalize_optional_bool(request_payload.get("effective_execute")),
            "force": _normalize_bool(request_payload.get("force"), default=False),
            "approve_risky": _normalize_bool(request_payload.get("approve_risky"), default=False),
        },
        "connectors": {
            "external_connector_name": _normalize_string(connector_payload.get("external_connector_name")),
            "receipt_connector_name": _normalize_string(connector_payload.get("receipt_connector_name")),
            "delivery_connector_name": _normalize_string(connector_payload.get("delivery_connector_name")),
            "bundle_name": _normalize_string(connector_payload.get("bundle_name")),
            "max_retry_attempts": _normalize_int(connector_payload.get("max_retry_attempts"), default=2),
            "metadata_keys": _normalize_string_list(connector_payload.get("metadata_keys")),
        },
        "governance": {
            "decision": _normalize_string(governance_payload.get("decision")) or None,
            "policy_profile": _normalize_string(governance_payload.get("policy_profile")) or "balanced",
            "effective_risk_level": _normalize_string(governance_payload.get("effective_risk_level")) or "low",
            "requires_confirmation": _normalize_bool(
                governance_payload.get("requires_confirmation"),
                default=False,
            ),
            "approval_granted": _normalize_bool(governance_payload.get("approval_granted"), default=False),
            "protected_path_hits": _normalize_string_list(governance_payload.get("protected_path_hits")),
        },
        "collaboration": {
            "workspace_scope": (
                _normalize_string(collaboration_payload.get("workspace_scope"))
                or _normalize_string(collaboration_payload.get("scope"))
                or "current_workspace"
            ),
            "view_roles": (
                _normalize_string_list(collaboration_payload.get("view_roles"))
                or _normalize_string_list(collaboration_permissions.get("view_roles"))
            ),
            "edit_roles": (
                _normalize_string_list(collaboration_payload.get("edit_roles"))
                or _normalize_string_list(collaboration_permissions.get("edit_roles"))
            ),
            "confirm_roles": (
                _normalize_string_list(collaboration_payload.get("confirm_roles"))
                or _normalize_string_list(collaboration_permissions.get("confirm_roles"))
            ),
            "recover_roles": (
                _normalize_string_list(collaboration_payload.get("recover_roles"))
                or _normalize_string_list(collaboration_permissions.get("recover_roles"))
            ),
            "action_owner_role": (
                _normalize_string(collaboration_payload.get("action_owner_role"))
                or _normalize_string(collaboration_responsibility.get("action_owner_role"))
            ),
            "approval_owner_role": (
                _normalize_string(collaboration_payload.get("approval_owner_role"))
                or _normalize_string(collaboration_responsibility.get("approval_owner_role"))
            ),
            "recovery_owner_role": (
                _normalize_string(collaboration_payload.get("recovery_owner_role"))
                or _normalize_string(collaboration_responsibility.get("recovery_owner_role"))
            ),
            "queue": (
                _normalize_string(collaboration_payload.get("queue"))
                or _normalize_string(collaboration_handoff.get("queue"))
            ),
            "required_action": (
                _normalize_string(collaboration_payload.get("required_action"))
                or _normalize_string(collaboration_handoff.get("required_action"))
            ),
            "assignee_role": (
                _normalize_string(collaboration_payload.get("assignee_role"))
                or _normalize_string(collaboration_handoff.get("assignee_role"))
            ),
            "primary_channel": (
                _normalize_string(collaboration_payload.get("primary_channel"))
                or _normalize_string(collaboration_handoff.get("primary_channel"))
                or _normalize_string(_nested_value(collaboration_payload, "delivery", "primary_channel"))
            ),
            "sharing_scope": (
                _normalize_string(collaboration_payload.get("sharing_scope"))
                or _normalize_string(collaboration_sharing.get("scope"))
            ),
        },
        "lineage": {
            "relation_type": _normalize_string(lineage_payload.get("relation_type")),
            "source_task_id": _normalize_string(lineage_payload.get("source_task_id")),
            "source_request_id": _normalize_string(lineage_payload.get("source_request_id")),
            "source_workspace_cwd": _normalize_string(lineage_payload.get("source_workspace_cwd")),
            "source_workspace_source": _normalize_string(lineage_payload.get("source_workspace_source")),
        },
        "memory": memory_payload,
        "planner_hints": planner_hints_payload,
        "policy_signals": policy_signals_payload,
        "pre_execution_context": pre_execution_payload,
    }


def _memory_record_outcome(record: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    execution_summary = _dict_value(payload.get("execution_summary"))
    return (
        _normalize_string(execution_summary.get("outcome"))
        or _normalize_string(payload.get("outcome"))
        or _normalize_string(payload.get("receipt_status"))
    )


def _memory_record_status(record: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    execution_summary = _dict_value(payload.get("execution_summary"))
    return (
        _normalize_string(execution_summary.get("status"))
        or _normalize_string(payload.get("status"))
        or _normalize_string(payload.get("execution_status"))
        or _normalize_string(payload.get("receipt_status"))
    )


def _memory_record_policy_decision(record: Dict[str, object], context_summary: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    policy_summary = _dict_value(payload.get("policy_summary"))
    governance = _dict_value(context_summary.get("governance"))
    return (
        _normalize_string(policy_summary.get("decision"))
        or _normalize_string(payload.get("decision"))
        or _normalize_string(governance.get("decision"))
    )


def _memory_record_confirmation_required(record: Dict[str, object], context_summary: Dict[str, object]) -> bool:
    payload = _dict_value(record.get("payload"))
    policy_summary = _dict_value(payload.get("policy_summary"))
    confirmation_payload = _dict_value(policy_summary.get("confirmation"))
    governance = _dict_value(context_summary.get("governance"))
    if isinstance(confirmation_payload.get("required"), bool):
        return bool(confirmation_payload.get("required"))
    if isinstance(policy_summary.get("requires_confirmation"), bool):
        return bool(policy_summary.get("requires_confirmation"))
    return _normalize_bool(governance.get("requires_confirmation"), default=False)


def _memory_record_connector_name(record: Dict[str, object], context_summary: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    connectors = _dict_value(context_summary.get("connectors"))
    delivery_summary = _dict_value(payload.get("delivery_summary"))
    return (
        _normalize_string(payload.get("connector_name"))
        or _normalize_string(delivery_summary.get("connector_name"))
        or _normalize_string(connectors.get("external_connector_name"))
        or _normalize_string(connectors.get("delivery_connector_name"))
        or _normalize_string(connectors.get("receipt_connector_name"))
    )


def _summarize_bootstrap_memory_record(record: Dict[str, object], *, matched_on: List[str]) -> Dict[str, object]:
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    context_summary = as_context_summary(record.get("context_summary"))
    request_payload = _dict_value(context_summary.get("request"))
    return _normalize_memory_bootstrap_record(
        {
            "memory_id": record.get("memory_id"),
            "memory_type": record.get("memory_type"),
            "created_at": record.get("created_at"),
            "updated_at": record.get("updated_at"),
            "request_id": lineage.get("request_id") or payload.get("request_id"),
            "task_id": lineage.get("task_id") or payload.get("task_id"),
            "run_id": lineage.get("run_id") or payload.get("run_id"),
            "relation_type": lineage.get("relation_type"),
            "parent_memory_id": lineage.get("parent_memory_id"),
            "related_memory_ids": lineage.get("related_memory_ids"),
            "action": request_payload.get("action"),
            "resource_type": request_payload.get("resource_type"),
            "target": request_payload.get("target"),
            "connector_name": _memory_record_connector_name(record, context_summary),
            "rule_name": payload.get("rule_name"),
            "template_name": payload.get("template_name"),
            "policy_decision": _memory_record_policy_decision(record, context_summary),
            "confirmation_required": _memory_record_confirmation_required(record, context_summary),
            "status": _memory_record_status(record),
            "outcome": _memory_record_outcome(record),
            "matched_on": matched_on,
        }
    )


def _match_memory_bootstrap_record(
    record: Dict[str, object],
    *,
    workspace_cwd: str,
    workspace_source: str,
    action: str,
    resource_type: str,
    target: str,
    connector_name: str,
    rule_name: str,
    template_name: str,
    task_id: str,
    run_id: str,
) -> List[str]:
    matched_on: List[str] = []
    context_summary = as_context_summary(record.get("context_summary"))
    request_payload = _dict_value(context_summary.get("request"))
    workspace_payload = _dict_value(context_summary.get("workspace"))
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    if workspace_cwd and _normalize_string(workspace_payload.get("cwd")) == workspace_cwd:
        matched_on.append("workspace")
    if workspace_source and _normalize_string(workspace_payload.get("source")) == workspace_source:
        matched_on.append("source")
    if action and _normalize_string(request_payload.get("action")) == action:
        matched_on.append("action")
    if resource_type and _normalize_string(request_payload.get("resource_type")) == resource_type:
        matched_on.append("resource_type")
    if target and _normalize_string(request_payload.get("target")) == target:
        matched_on.append("target")
    if connector_name and _memory_record_connector_name(record, context_summary) == connector_name:
        matched_on.append("connector")
    if rule_name and _normalize_string(payload.get("rule_name")) == rule_name:
        matched_on.append("rule")
    if template_name and _normalize_string(payload.get("template_name")) == template_name:
        matched_on.append("template")
    if task_id:
        record_task_id = _normalize_string(lineage.get("task_id")) or _normalize_string(payload.get("task_id"))
        if record_task_id == task_id:
            matched_on.append("task")
    if run_id:
        record_run_id = _normalize_string(lineage.get("run_id")) or _normalize_string(payload.get("run_id"))
        if record_run_id == run_id:
            matched_on.append("orchestration")
    return matched_on


def _score_memory_bootstrap_match(matched_on: List[str]) -> int:
    score = 0
    for marker in matched_on:
        if marker in {"task", "orchestration", "connector", "rule", "template"}:
            score += 10
        elif marker == "target":
            score += 5
        elif marker in {"action", "resource_type"}:
            score += 3
        elif marker in {"workspace", "source"}:
            score += 1
    return score


def build_memory_bootstrap_summary(
    *,
    cwd: str,
    source: str,
    action: str,
    resource_type: str,
    target: str,
    connector_name: str = "",
    rule_name: str = "",
    template_name: str = "",
    task_id: str = "",
    run_id: str = "",
    limit: int = 5,
) -> Dict[str, object]:
    if not cwd:
        return _normalize_memory_bootstrap({})
    try:
        from .memory_layer import (
            list_memory_for_orchestration,
            list_memory_for_task,
            read_recent_memory_records,
        )
    except Exception:
        return _normalize_memory_bootstrap({})

    candidate_records: List[Dict[str, object]] = []
    candidate_records.extend(read_recent_memory_records(cwd, limit=max(limit * 8, 20)))
    if task_id:
        candidate_records.extend(list_memory_for_task(cwd, task_id, limit=max(limit * 2, 10)))
    if run_id:
        candidate_records.extend(list_memory_for_orchestration(cwd, run_id, limit=max(limit * 2, 10)))

    seen: set[str] = set()
    ranked: List[tuple[int, int, Dict[str, object], List[str]]] = []
    for index, record in enumerate(candidate_records):
        memory_id = _normalize_string(_dict_value(record).get("memory_id"))
        if not memory_id or memory_id in seen:
            continue
        seen.add(memory_id)
        matched_on = _match_memory_bootstrap_record(
            _dict_value(record),
            workspace_cwd=cwd,
            workspace_source=source,
            action=action,
            resource_type=resource_type,
            target=target,
            connector_name=connector_name,
            rule_name=rule_name,
            template_name=template_name,
            task_id=task_id,
            run_id=run_id,
        )
        if not matched_on:
            continue
        strong_match = any(marker in matched_on for marker in {"task", "orchestration", "connector", "rule", "template"})
        contextual_match = "workspace" in matched_on and (
            "target" in matched_on or ("action" in matched_on and "resource_type" in matched_on)
        )
        if not strong_match and not contextual_match:
            continue
        ranked.append((_score_memory_bootstrap_match(matched_on), index, _dict_value(record), matched_on))

    ranked.sort(key=lambda item: (-item[0], item[1]))
    items = [
        _summarize_bootstrap_memory_record(record, matched_on=matched_on)
        for _, _, record, matched_on in ranked[: max(limit, 0)]
    ]
    return _normalize_memory_bootstrap(
        {
            "status": "ready" if items else "empty",
            "item_count": len(items),
            "anchors": {
                "action": action,
                "resource_type": resource_type,
                "target": target,
                "workspace_cwd": cwd,
                "workspace_source": source,
                "connector_name": connector_name,
                "rule_name": rule_name,
                "template_name": template_name,
                "task_id": task_id,
                "run_id": run_id,
            },
            "items": items,
        }
    )


def _planner_hint_task_summary(item: Dict[str, object]) -> Dict[str, object]:
    return {
        "memory_id": _normalize_string(item.get("memory_id")),
        "task_id": _normalize_string(item.get("task_id")),
        "relation_type": _normalize_string(item.get("relation_type")),
        "status": _normalize_string(item.get("status")),
        "outcome": _normalize_string(item.get("outcome")),
        "created_at": _normalize_string(item.get("created_at")),
    }


def _planner_hint_orchestration_summary(item: Dict[str, object]) -> Dict[str, object]:
    return {
        "memory_id": _normalize_string(item.get("memory_id")),
        "run_id": _normalize_string(item.get("run_id")),
        "connector_name": _normalize_string(item.get("connector_name")),
        "status": _normalize_string(item.get("status")),
        "outcome": _normalize_string(item.get("outcome")),
        "created_at": _normalize_string(item.get("created_at")),
    }


def _planner_hint_named_usage(items: List[Dict[str, object]], key: str) -> Dict[str, object]:
    matching = [item for item in items if _normalize_string(item.get(key))]
    if not matching:
        return {}
    latest = matching[0]
    name = _normalize_string(latest.get(key))
    count = len([item for item in matching if _normalize_string(item.get(key)) == name])
    return {
        key: name,
        "count": count,
        "latest_memory_id": _normalize_string(latest.get("memory_id")),
        "latest_created_at": _normalize_string(latest.get("created_at")),
    }


def build_planner_hint_summary(memory_bootstrap: object) -> Dict[str, object]:
    memory_payload = _normalize_memory_bootstrap(memory_bootstrap)
    items = [
        _normalize_memory_bootstrap_record(item)
        for item in memory_payload.get("items", [])
        if isinstance(item, dict)
    ]
    anchors = _dict_value(memory_payload.get("anchors"))
    action = _normalize_string(anchors.get("action"))
    resource_type = _normalize_string(anchors.get("resource_type"))
    target = _normalize_string(anchors.get("target"))
    similar_requests = [
        item
        for item in items
        if _normalize_string(item.get("memory_type")) == "request"
        and _normalize_string(item.get("action")) == action
        and _normalize_string(item.get("resource_type")) == resource_type
        and (not target or _normalize_string(item.get("target")) == target)
    ]
    recent_task = next(
        (
            _planner_hint_task_summary(item)
            for item in items
            if _normalize_string(item.get("memory_type")) == "task" or _normalize_string(item.get("task_id"))
        ),
        {},
    )
    recent_orchestration = next(
        (
            _planner_hint_orchestration_summary(item)
            for item in items
            if _normalize_string(item.get("memory_type")) == "orchestration" or _normalize_string(item.get("run_id"))
        ),
        {},
    )
    warnings: List[str] = []
    task_status = _normalize_string(recent_task.get("status"))
    task_outcome = _normalize_string(recent_task.get("outcome"))
    if task_status in {"failed", "blocked", "partial_failed"} or task_outcome in {"execution_failed", "blocked", "partial_success"}:
        warnings.append("recent_related_task_not_successful")
    orchestration_status = _normalize_string(recent_orchestration.get("status"))
    if orchestration_status in {"failed", "awaiting_receipt", "partial_failed", "retry_pending"}:
        warnings.append("recent_orchestration_requires_attention")
    reference_memory_ids = [
        _normalize_string(item.get("memory_id"))
        for item in items
        if _normalize_string(item.get("memory_id"))
    ][:5]
    status = "ready" if items else "empty"
    return _normalize_planner_hints(
        {
            "status": status,
            "recent_similar_request_count": len(similar_requests),
            "recent_related_task": recent_task,
            "recent_orchestration_delivery": recent_orchestration,
            "recent_rule_usage": _planner_hint_named_usage(items, "rule_name"),
            "recent_template_usage": _planner_hint_named_usage(items, "template_name"),
            "reference_memory_ids": reference_memory_ids,
            "warnings": warnings,
        }
    )


def build_policy_signal_summary(
    memory_bootstrap: object,
    planner_hints: object = None,
) -> Dict[str, object]:
    memory_payload = _normalize_memory_bootstrap(memory_bootstrap)
    hint_payload = _normalize_planner_hints(planner_hints)
    items = [
        _normalize_memory_bootstrap_record(item)
        for item in memory_payload.get("items", [])
        if isinstance(item, dict)
    ]
    recent_failure_count = len(
        [
            item for item in items
            if _normalize_string(item.get("status")) in {"failed", "blocked", "partial_failed"}
            or _normalize_string(item.get("outcome")) in {"execution_failed", "blocked", "partial_success"}
        ]
    )
    recent_blocked_count = len(
        [
            item for item in items
            if _normalize_string(item.get("policy_decision")) == "block"
            or _normalize_string(item.get("status")) == "blocked"
            or _normalize_string(item.get("outcome")) == "blocked"
        ]
    )
    recent_compensation_count = len(
        [
            item for item in items
            if _normalize_string(item.get("memory_type")) == "orchestration"
            and _normalize_string(item.get("status")) in {"compensated", "partial_failed"}
        ]
    )
    recent_confirmation_required_count = len(
        [
            item for item in items
            if bool(item.get("confirmation_required"))
        ]
    )
    recent_delivery_instability_count = len(
        [
            item for item in items
            if _normalize_string(item.get("memory_type")) == "orchestration"
            and _normalize_string(item.get("status")) in {"awaiting_receipt", "failed", "partial_failed", "retry_pending"}
        ]
    )
    anchors = _dict_value(memory_payload.get("anchors"))
    anchor_action = _normalize_string(anchors.get("action"))
    anchor_resource_type = _normalize_string(anchors.get("resource_type"))
    anchor_target = _normalize_string(anchors.get("target"))
    repeated_target_operation_count = len(
        [
            item for item in items
            if _normalize_string(item.get("action")) == anchor_action
            and _normalize_string(item.get("resource_type")) == anchor_resource_type
            and anchor_target
            and _normalize_string(item.get("target")) == anchor_target
        ]
    )
    warnings: List[str] = []
    if recent_failure_count > 0:
        warnings.append("recent_failure_pattern_detected")
    if recent_blocked_count > 0:
        warnings.append("recent_blocked_history_detected")
    if recent_compensation_count > 0:
        warnings.append("recent_compensation_history_detected")
    if recent_confirmation_required_count > 0:
        warnings.append("recent_confirmation_history_detected")
    if recent_delivery_instability_count > 0:
        warnings.append("recent_delivery_instability_detected")
    if repeated_target_operation_count > 1:
        warnings.append("recent_repeated_target_operation_detected")
    if hint_payload.get("warnings"):
        warnings.extend(
            warning
            for warning in _normalize_string_list(hint_payload.get("warnings"))
            if warning not in warnings
        )
    reference_memory_ids = _normalize_string_list(hint_payload.get("reference_memory_ids"))
    if not reference_memory_ids:
        reference_memory_ids = [
            _normalize_string(item.get("memory_id"))
            for item in items
            if _normalize_string(item.get("memory_id"))
        ][:5]
    status = "ready" if items or warnings else "empty"
    return _normalize_policy_signals(
        {
            "status": status,
            "recent_failure_count": recent_failure_count,
            "recent_blocked_count": recent_blocked_count,
            "recent_compensation_count": recent_compensation_count,
            "recent_confirmation_required_count": recent_confirmation_required_count,
            "recent_delivery_instability_count": recent_delivery_instability_count,
            "repeated_target_operation_count": repeated_target_operation_count,
            "reference_memory_ids": reference_memory_ids,
            "warnings": warnings,
        }
    )


def build_pre_execution_context_summary(
    context_summary: object = None,
    *,
    memory_bootstrap: object = None,
    planner_hints: object = None,
    policy_signals: object = None,
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    memory_payload = (
        _normalize_memory_bootstrap(memory_bootstrap)
        if memory_bootstrap is not None
        else _normalize_memory_bootstrap(normalized_context.get("memory"))
    )
    hint_payload = (
        _normalize_planner_hints(planner_hints)
        if planner_hints is not None
        else _normalize_planner_hints(normalized_context.get("planner_hints"))
    )
    signal_payload = (
        _normalize_policy_signals(policy_signals)
        if policy_signals is not None
        else _normalize_policy_signals(normalized_context.get("policy_signals"))
    )
    reference_memory_ids = _normalize_string_list(
        signal_payload.get("reference_memory_ids")
        or hint_payload.get("reference_memory_ids")
        or [
            item.get("memory_id")
            for item in _dict_value(memory_payload).get("items", [])
            if isinstance(item, dict)
        ]
    )[:5]
    recent_delivery = _dict_value(hint_payload.get("recent_orchestration_delivery"))
    status = (
        "ready"
        if _normalize_string(hint_payload.get("status")) == "ready"
        or _normalize_string(signal_payload.get("status")) == "ready"
        or _normalize_int(memory_payload.get("item_count"), default=0) > 0
        else "empty"
    )
    return _normalize_pre_execution_context(
        {
            "status": status,
            "recent_similar_requests": {
                "count": _normalize_int(hint_payload.get("recent_similar_request_count"), default=0),
                "reference_memory_ids": _normalize_string_list(hint_payload.get("reference_memory_ids")),
            },
            "recent_related_history": {
                "failure_count": _normalize_int(signal_payload.get("recent_failure_count"), default=0),
                "blocked_count": _normalize_int(signal_payload.get("recent_blocked_count"), default=0),
                "compensation_count": _normalize_int(signal_payload.get("recent_compensation_count"), default=0),
                "confirmation_required_count": _normalize_int(
                    signal_payload.get("recent_confirmation_required_count"),
                    default=0,
                ),
                "reference_memory_ids": _normalize_string_list(signal_payload.get("reference_memory_ids")),
            },
            "recent_repeated_operations": {
                "count": _normalize_int(signal_payload.get("repeated_target_operation_count"), default=0),
                "reference_memory_ids": _normalize_string_list(signal_payload.get("reference_memory_ids")),
            },
            "recent_orchestration_history": {
                "instability_count": _normalize_int(
                    signal_payload.get("recent_delivery_instability_count"),
                    default=0,
                ),
                "recent_delivery": {
                    "memory_id": _normalize_string(recent_delivery.get("memory_id")),
                    "run_id": _normalize_string(recent_delivery.get("run_id")),
                    "connector_name": _normalize_string(recent_delivery.get("connector_name")),
                    "status": _normalize_string(recent_delivery.get("status")),
                    "outcome": _normalize_string(recent_delivery.get("outcome")),
                    "created_at": _normalize_string(recent_delivery.get("created_at")),
                },
                "reference_memory_ids": _normalize_string_list(signal_payload.get("reference_memory_ids")),
            },
            "reference_memory_ids": reference_memory_ids,
            "warnings": _normalize_string_list(signal_payload.get("warnings") or hint_payload.get("warnings")),
        }
    )


def _related_memory_items(payload: object) -> List[Dict[str, object]]:
    view = payload if isinstance(payload, dict) else {}
    items: List[Dict[str, object]] = []
    seen: set[str] = set()
    for key in ("items", "recent_related"):
        value = view.get(key)
        if not isinstance(value, list):
            continue
        for item in value:
            if not isinstance(item, dict):
                continue
            memory_id = _normalize_string(item.get("memory_id"))
            if memory_id and memory_id in seen:
                continue
            if memory_id:
                seen.add(memory_id)
            items.append(item)
    return items


def build_post_execution_memory_summary(
    context_summary: object = None,
    *,
    related_memory: object = None,
    execution_summary: object = None,
    task_id: str = "",
    run_id: str = "",
    source_task_id: str = "",
    relation_type: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    request_payload = _dict_value(normalized_context.get("request"))
    workspace_payload = _dict_value(normalized_context.get("workspace"))
    lineage_payload = _dict_value(normalized_context.get("lineage"))
    summary_payload = _dict_value(execution_summary)
    items = _related_memory_items(related_memory)

    action = _normalize_string(request_payload.get("action"))
    resource_type = _normalize_string(request_payload.get("resource_type"))
    target = _normalize_string(request_payload.get("target"))
    current_task_id = _normalize_string(task_id)
    current_run_id = _normalize_string(run_id)
    source_task = _normalize_string(source_task_id) or _normalize_string(lineage_payload.get("source_task_id"))
    effective_relation = _normalize_string(relation_type) or _normalize_string(lineage_payload.get("relation_type"))

    def _matches_target(item: Dict[str, object]) -> bool:
        if action and _normalize_string(item.get("action")) != action:
            return False
        if resource_type and _normalize_string(item.get("resource_type")) != resource_type:
            return False
        if target and _normalize_string(item.get("target")) != target:
            return False
        return True

    def _is_success(item: Dict[str, object]) -> bool:
        status = _normalize_string(item.get("status"))
        outcome = _normalize_string(item.get("outcome"))
        return status in {"executed", "completed", "dry-run"} or outcome == "success"

    def _is_failure(item: Dict[str, object]) -> bool:
        status = _normalize_string(item.get("status"))
        outcome = _normalize_string(item.get("outcome"))
        return status in {"failed", "error", "blocked", "partial_failed"} or outcome in {
            "execution_failed",
            "blocked",
            "partial_success",
        }

    def _is_instability(item: Dict[str, object]) -> bool:
        status = _normalize_string(item.get("status"))
        outcome = _normalize_string(item.get("outcome"))
        return status in {"awaiting_receipt", "failed", "error", "blocked", "partial_failed", "retry_pending"} or outcome in {
            "execution_failed",
            "blocked",
            "partial_success",
        }

    similar_completed = [
        item for item in items
        if _matches_target(item) and _is_success(item)
    ]
    target_failures = [
        item for item in items
        if _matches_target(item) and _is_failure(item)
    ]
    orchestration_items = [
        item for item in items
        if _normalize_string(_dict_value(item.get("relation")).get("run_id"))
        or _normalize_string(item.get("connector_name"))
    ]
    instability_items = [item for item in orchestration_items if _is_instability(item)]
    latest_orchestration = orchestration_items[0] if orchestration_items else {}

    related_task_id = source_task
    if not related_task_id:
        for item in items:
            relation = _dict_value(item.get("relation"))
            candidate = _normalize_string(relation.get("source_task_id")) or _normalize_string(relation.get("task_id"))
            if candidate and candidate != current_task_id:
                related_task_id = candidate
                break

    history_reference: Dict[str, object] = {}
    if source_task or orchestration_items or similar_completed or target_failures:
        history_reference = {
            "request_id": _normalize_string(workspace_payload.get("request_id")),
            "task_id": current_task_id or source_task,
            "run_id": current_run_id,
        }

    recent_recovery_candidate: Dict[str, object] = {}
    current_status = _normalize_string(summary_payload.get("status"))
    if current_task_id and items and current_status in {"executed", "completed", "partial_failed"}:
        recent_recovery_candidate = {
            "task_id": current_task_id,
            "relation": effective_relation or "current_task",
        }
    elif source_task:
        recent_recovery_candidate = {
            "task_id": source_task,
            "relation": effective_relation or "linked_task",
        }

    reference_memory_ids = _normalize_string_list(
        [item.get("memory_id") for item in similar_completed + target_failures + orchestration_items]
    )[:5]
    warnings: List[str] = []
    if target_failures:
        warnings.append("recent_target_failure_history")
    if instability_items:
        warnings.append("recent_orchestration_instability_history")
    if source_task:
        warnings.append("linked_task_history_available")

    has_summary = bool(
        similar_completed
        or target_failures
        or instability_items
        or related_task_id
        or recent_recovery_candidate
    )
    return _normalize_post_execution_memory_summary(
        {
            "status": "ready" if has_summary else "empty",
            "recent_similar_completed_actions": {
                "count": len(similar_completed),
                "reference_memory_ids": _normalize_string_list(
                    [item.get("memory_id") for item in similar_completed]
                )[:5],
            },
            "recent_target_failures": {
                "count": len(target_failures),
                "reference_memory_ids": _normalize_string_list(
                    [item.get("memory_id") for item in target_failures]
                )[:5],
            },
            "recent_lineage": {
                "relation_type": effective_relation,
                "related_task_id": related_task_id,
                "history_reference": history_reference,
                "recent_recovery_candidate": recent_recovery_candidate,
            },
            "recent_orchestration_or_delivery": {
                "instability_count": len(instability_items),
                "recent_orchestration_ref": {
                    "memory_id": _normalize_string(latest_orchestration.get("memory_id")),
                    "run_id": _normalize_string(_dict_value(latest_orchestration.get("relation")).get("run_id")),
                    "connector_name": _normalize_string(latest_orchestration.get("connector_name")),
                    "status": _normalize_string(latest_orchestration.get("status")),
                    "outcome": _normalize_string(latest_orchestration.get("outcome")),
                    "created_at": _normalize_string(latest_orchestration.get("created_at")),
                },
                "reference_memory_ids": _normalize_string_list(
                    [item.get("memory_id") for item in orchestration_items]
                )[:5],
            },
            "reference_memory_ids": reference_memory_ids,
            "warnings": warnings,
        }
    )


def normalize_follow_up_references(payload: object) -> Dict[str, object]:
    return _normalize_follow_up_references(payload)


def normalize_user_response_context(payload: object) -> Dict[str, object]:
    return _normalize_user_response_context(payload)


def normalize_interaction_affordances(payload: object) -> Dict[str, object]:
    return _normalize_interaction_affordances(payload)


def normalize_command_templates(payload: object) -> Dict[str, object]:
    return _normalize_command_templates(payload)


def normalize_session_continuity(payload: object) -> Dict[str, object]:
    return _normalize_session_continuity(payload)


def normalize_shell_handoff_contract(payload: object) -> Dict[str, object]:
    return _normalize_shell_handoff_contract(payload)


def normalize_shell_primary_result(payload: object) -> Dict[str, object]:
    return _normalize_shell_primary_result(payload)


def normalize_user_response_render_mode(mode: object) -> str:
    normalized = _normalize_string(mode)
    if normalized in USER_RESPONSE_RENDER_MODES:
        return normalized
    return "detailed"


def _limit_string_list(items: object, limit: int) -> List[str]:
    return _normalize_string_list(items)[: max(limit, 0)]


def _limit_dict_string_list(payload: object, key: str, limit: int) -> Dict[str, object]:
    normalized = _dict_value(payload)
    bounded = dict(normalized)
    bounded[key] = _limit_string_list(normalized.get(key), limit)
    return bounded


def render_user_response_context(payload: object, *, mode: object = "detailed") -> Dict[str, object]:
    normalized = _normalize_user_response_context(payload)
    render_mode = normalize_user_response_render_mode(mode)
    limits_by_mode = {
        "concise": {"reference_memory_ids": 3, "warnings": 2},
        "detailed": {"reference_memory_ids": 6, "warnings": 4},
        "diagnostics": {"reference_memory_ids": 8, "warnings": 6},
        "handoff": {"reference_memory_ids": 4, "warnings": 4},
    }
    collapsed_sections_by_mode = {
        "concise": ["why_this_request_matters", "what_to_watch"],
        "detailed": [],
        "diagnostics": [],
        "handoff": ["why_this_request_matters"],
    }
    limits = limits_by_mode[render_mode]
    ref_limit = int(limits["reference_memory_ids"])
    warning_limit = int(limits["warnings"])

    why_payload = _dict_value(normalized.get("why_this_request_matters"))
    watch_payload = _dict_value(normalized.get("what_to_watch"))
    happened_payload = _dict_value(normalized.get("what_happened"))
    next_payload = _dict_value(normalized.get("what_you_can_check_next"))

    collapsed_sections = collapsed_sections_by_mode[render_mode]

    rendered = {
        "status": normalized.get("status"),
        "mode": render_mode,
        "rendering": {
            "visible_sections": [
                "why_this_request_matters",
                "what_to_watch",
                "what_happened",
                "what_you_can_check_next",
            ],
            "collapsed_sections": collapsed_sections,
            "limits": {
                "reference_memory_ids": ref_limit,
                "warnings": warning_limit,
            },
        },
        "why_this_request_matters": {
            **why_payload,
            "reference_memory_ids": _limit_string_list(
                why_payload.get("reference_memory_ids"),
                ref_limit,
            ),
            "_meta": {
                "collapsed": "why_this_request_matters" in collapsed_sections,
                "mode": render_mode,
            },
        },
        "what_to_watch": {
            **watch_payload,
            "warnings": _limit_string_list(watch_payload.get("warnings"), warning_limit),
            "reference_memory_ids": _limit_string_list(
                watch_payload.get("reference_memory_ids"),
                ref_limit,
            ),
            "_meta": {
                "collapsed": "what_to_watch" in collapsed_sections,
                "mode": render_mode,
            },
        },
        "what_happened": {
            **happened_payload,
            "reference_memory_ids": _limit_string_list(
                happened_payload.get("reference_memory_ids"),
                ref_limit,
            ),
            "_meta": {
                "collapsed": "what_happened" in collapsed_sections,
                "mode": render_mode,
            },
        },
        "what_you_can_check_next": {
            **next_payload,
            "follow_up_references": _normalize_follow_up_references(
                next_payload.get("follow_up_references")
            ),
            "reference_memory_ids": _limit_string_list(
                next_payload.get("reference_memory_ids"),
                ref_limit,
            ),
            "warnings": _limit_string_list(next_payload.get("warnings"), warning_limit),
            "_meta": {
                "collapsed": "what_you_can_check_next" in collapsed_sections,
                "mode": render_mode,
            },
        },
        "reference_memory_ids": _limit_string_list(
            normalized.get("reference_memory_ids"),
            ref_limit,
        ),
        "warnings": _limit_string_list(normalized.get("warnings"), warning_limit),
    }
    return _normalize_user_response_context(rendered) | {
        "mode": render_mode,
        "rendering": rendered["rendering"],
        "why_this_request_matters": rendered["why_this_request_matters"],
        "what_to_watch": rendered["what_to_watch"],
        "what_happened": rendered["what_happened"],
        "what_you_can_check_next": rendered["what_you_can_check_next"],
    }


def build_interaction_affordances(
    context_summary: object = None,
    *,
    follow_up_references: object = None,
    pre_execution_context: object = None,
    post_execution_memory_summary: object = None,
    policy_signals: object = None,
    governance: object = None,
    recovery: object = None,
    task_detail: object = None,
    orchestration_run: object = None,
    task_id: str = "",
    run_id: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    follow_payload = _normalize_follow_up_references(follow_up_references)
    pre_payload = _normalize_pre_execution_context(pre_execution_context)
    post_payload = _normalize_post_execution_memory_summary(post_execution_memory_summary)
    signal_payload = _normalize_policy_signals(policy_signals)
    governance_payload = _dict_value(governance)
    recovery_payload = _dict_value(recovery)
    task_payload = _dict_value(task_detail)
    run_payload = _dict_value(orchestration_run)
    workspace_payload = _dict_value(normalized_context.get("workspace"))

    current_task_id = (
        _normalize_string(task_id)
        or _normalize_string(task_payload.get("task_id"))
        or _normalize_string(follow_payload.get("related_task_id"))
        or _normalize_string(follow_payload.get("undo_candidate_task_id"))
    )
    current_run_id = (
        _normalize_string(run_id)
        or _normalize_string(run_payload.get("run_id"))
        or _normalize_string(follow_payload.get("related_orchestration_run_id"))
    )
    current_request_id = _normalize_string(workspace_payload.get("request_id"))

    governance_entry = _dict_value(follow_payload.get("related_governance_review_ref"))
    recovery_entry = _dict_value(follow_payload.get("related_recovery_entry"))
    recent_request_ref = _dict_value(follow_payload.get("recent_similar_request_ref"))
    history_reference = _dict_value(follow_payload.get("history_reference"))
    post_lineage = _dict_value(post_payload.get("recent_lineage"))
    orchestration_history = _dict_value(post_payload.get("recent_orchestration_or_delivery"))
    orchestration_ref = _dict_value(orchestration_history.get("recent_orchestration_ref"))

    available_actions = _dict_value(recovery_payload).get("available_actions")
    available_action_names = {
        _normalize_string(_dict_value(item).get("action"))
        for item in available_actions
        if isinstance(item, dict)
    } if isinstance(available_actions, list) else set()

    retry_payload = _dict_value(run_payload.get("retry"))
    compensation_payload = _dict_value(run_payload.get("compensation"))
    delivery_payload = _dict_value(run_payload.get("delivery"))

    approval_state = _normalize_string(governance_payload.get("approval_state"))
    if not approval_state:
        approval_state = _normalize_string(_dict_value(governance_payload.get("confirmation")).get("decision"))
        if approval_state == "confirmable":
            approval_state = "awaiting_confirmation"
        elif _normalize_bool(_dict_value(governance_payload.get("confirmation")).get("blocked"), default=False):
            approval_state = "policy_blocked"
        elif _normalize_bool(_dict_value(governance_payload.get("confirmation")).get("required"), default=False):
            approval_state = "approved_execution"
    protected_constraints_hit = _normalize_bool(governance_payload.get("protected_constraints_hit"), default=False)
    if not protected_constraints_hit:
        protected_constraints_hit = bool(_normalize_string_list(governance_payload.get("protected_path_hits")))

    items: List[Dict[str, object]] = []
    seen: set[tuple[str, str]] = set()

    def add_affordance(
        affordance_type: str,
        *,
        label: str,
        target_id: str,
        reason: str,
        recommended_mode: str,
        safe_to_preview: bool,
        requires_explicit_confirmation: bool,
    ) -> None:
        normalized_target = _normalize_string(target_id)
        if not normalized_target:
            return
        key = (affordance_type, normalized_target)
        if key in seen:
            return
        seen.add(key)
        items.append(
            _normalize_interaction_affordance_entry(
                {
                    "affordance_type": affordance_type,
                    "label": label,
                    "target_id": normalized_target,
                    "reason": reason,
                    "recommended_mode": recommended_mode,
                    "safe_to_preview": safe_to_preview,
                    "requires_explicit_confirmation": requires_explicit_confirmation,
                }
            )
        )

    detail_task_id = current_task_id or _normalize_string(post_lineage.get("related_task_id"))
    detail_run_id = current_run_id or _normalize_string(orchestration_ref.get("run_id"))

    undo_candidate = _normalize_string(follow_payload.get("undo_candidate_task_id"))
    can_undo = bool(undo_candidate or "undo" in available_action_names)
    if can_undo:
        add_affordance(
            "undo_candidate",
            label="Preview undo candidate",
            target_id=undo_candidate or current_task_id,
            reason="undoable_task_history_is_available",
            recommended_mode="detailed",
            safe_to_preview=True,
            requires_explicit_confirmation=True,
        )

    redo_candidate = _normalize_string(follow_payload.get("redo_candidate_task_id"))
    can_redo = bool(redo_candidate or "redo" in available_action_names)
    if can_redo:
        add_affordance(
            "redo_candidate",
            label="Preview redo candidate",
            target_id=redo_candidate or current_task_id,
            reason="redo_path_is_available",
            recommended_mode="detailed",
            safe_to_preview=True,
            requires_explicit_confirmation=True,
        )

    replay_candidate = _normalize_string(follow_payload.get("replay_candidate_task_id"))
    can_replay = bool(replay_candidate or "replay" in available_action_names)
    if can_replay:
        add_affordance(
            "replay_candidate",
            label="Preview replay candidate",
            target_id=replay_candidate or current_task_id,
            reason="replay_path_is_available",
            recommended_mode="diagnostics",
            safe_to_preview=True,
            requires_explicit_confirmation=True,
        )

    can_retry = bool("retry_orchestration" in available_action_names or _normalize_bool(retry_payload.get("retryable"), default=False))
    if can_retry:
        add_affordance(
            "retry_candidate",
            label="Inspect retry candidate",
            target_id=detail_run_id,
            reason="orchestration_retry_is_available",
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    can_compensate = bool("compensate_orchestration" in available_action_names or _normalize_string(compensation_payload.get("state")) == "available")
    if can_compensate:
        add_affordance(
            "compensate_candidate",
            label="Inspect compensation candidate",
            target_id=detail_run_id,
            reason="orchestration_compensation_is_available",
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=True,
        )

    can_confirm = bool(
        approval_state == "awaiting_confirmation"
        or "confirm_receipt" in available_action_names
        or _normalize_string(delivery_payload.get("status")) == "awaiting_receipt"
    )
    if can_confirm:
        add_affordance(
            "confirm_candidate",
            label="Inspect confirmation candidate",
            target_id=detail_run_id or current_task_id or current_request_id,
            reason=(
                "external_receipt_confirmation_is_pending"
                if _normalize_string(delivery_payload.get("status")) == "awaiting_receipt"
                or "confirm_receipt" in available_action_names
                else "approval_is_required_before_execution"
            ),
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=True,
        )

    can_governance_review = bool(governance_entry or approval_state == "policy_blocked" or protected_constraints_hit)
    if can_governance_review:
        add_affordance(
            "review_governance_item",
            label="Open governance review",
            target_id=(
                _normalize_string(governance_entry.get("entry_id"))
                or detail_run_id
                or current_task_id
                or current_request_id
            ),
            reason=(
                _normalize_string(governance_entry.get("why_this_reference"))
                or "governance_review_context_is_available"
            ),
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    can_open_recovery = bool(recovery_entry or bool(available_action_names) or _normalize_bool(recovery_payload.get("restore_available"), default=False))
    if can_open_recovery:
        add_affordance(
            "open_recovery_item",
            label="Open recovery detail",
            target_id=(
                _normalize_string(recovery_entry.get("entry_id"))
                or detail_run_id
                or current_task_id
            ),
            reason=(
                _normalize_string(recovery_entry.get("why_this_reference"))
                or "recovery_history_is_available"
            ),
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    has_request_ref = bool(recent_request_ref)
    if has_request_ref:
        add_affordance(
            "inspect_request",
            label="Inspect similar request",
            target_id=(
                _normalize_string(recent_request_ref.get("request_id"))
                or _normalize_string(recent_request_ref.get("memory_id"))
            ),
            reason=(
                _normalize_string(recent_request_ref.get("why_this_reference"))
                or "recent_similar_request_is_available"
            ),
            recommended_mode="diagnostics",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    has_history_reference = bool(history_reference)
    if has_history_reference:
        add_affordance(
            "inspect_history_reference",
            label="Inspect linked history",
            target_id=(
                _normalize_string(history_reference.get("task_id"))
                or _normalize_string(history_reference.get("run_id"))
                or _normalize_string(history_reference.get("request_id"))
            ),
            reason=(
                _normalize_string(history_reference.get("why_this_reference"))
                or "linked_history_reference_is_available"
            ),
            recommended_mode="diagnostics",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    if detail_task_id and (
        can_undo
        or can_redo
        or can_replay
        or has_history_reference
        or has_request_ref
        or can_open_recovery
        or _normalize_string(follow_payload.get("related_task_id"))
    ):
        add_affordance(
            "inspect_task",
            label="Inspect task",
            target_id=detail_task_id,
            reason="task_history_is_available",
            recommended_mode="detailed",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )
        add_affordance(
            "show_task_detail",
            label="Show task detail",
            target_id=detail_task_id,
            reason="task_detail_can_be_opened",
            recommended_mode="detailed",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    if detail_run_id and (
        can_retry
        or can_compensate
        or can_confirm
        or can_governance_review
        or can_open_recovery
        or _normalize_string(follow_payload.get("related_orchestration_run_id"))
        or _normalize_string(orchestration_ref.get("memory_id"))
    ):
        add_affordance(
            "show_orchestration_detail",
            label="Show orchestration detail",
            target_id=detail_run_id,
            reason="orchestration_history_is_available",
            recommended_mode="handoff",
            safe_to_preview=True,
            requires_explicit_confirmation=False,
        )

    reference_memory_ids = _normalize_string_list(
        list(follow_payload.get("reference_memory_ids", []))
        + list(post_payload.get("reference_memory_ids", []))
        + list(pre_payload.get("reference_memory_ids", []))
        + list(signal_payload.get("reference_memory_ids", []))
    )[:8]
    warnings = []
    for source in (
        follow_payload.get("warnings"),
        post_payload.get("warnings"),
        pre_payload.get("warnings"),
        signal_payload.get("warnings"),
    ):
        for warning in _normalize_string_list(source):
            if warning not in warnings:
                warnings.append(warning)

    return _normalize_interaction_affordances(
        {
            "status": "ready" if items else "empty",
            "items": items,
            "reference_memory_ids": reference_memory_ids,
            "warnings": warnings,
        }
    )


def build_command_templates(
    context_summary: object = None,
    *,
    interaction_affordances: object = None,
    follow_up_references: object = None,
    pre_execution_context: object = None,
    post_execution_memory_summary: object = None,
    policy_signals: object = None,
    governance: object = None,
    recovery: object = None,
    task_detail: object = None,
    orchestration_run: object = None,
    task_id: str = "",
    run_id: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    affordance_payload = _normalize_interaction_affordances(interaction_affordances)
    follow_payload = _normalize_follow_up_references(follow_up_references)
    pre_payload = _normalize_pre_execution_context(pre_execution_context)
    post_payload = _normalize_post_execution_memory_summary(post_execution_memory_summary)
    signal_payload = _normalize_policy_signals(policy_signals)
    governance_payload = _dict_value(governance)
    recovery_payload = _dict_value(recovery)
    task_payload = _dict_value(task_detail)
    run_payload = _dict_value(orchestration_run)
    workspace_payload = _dict_value(normalized_context.get("workspace"))

    current_task_id = (
        _normalize_string(task_id)
        or _normalize_string(task_payload.get("task_id"))
        or _normalize_string(follow_payload.get("related_task_id"))
        or _normalize_string(follow_payload.get("undo_candidate_task_id"))
    )
    current_run_id = (
        _normalize_string(run_id)
        or _normalize_string(run_payload.get("run_id"))
        or _normalize_string(follow_payload.get("related_orchestration_run_id"))
    )
    current_request_id = _normalize_string(workspace_payload.get("request_id"))

    governance_entry = _dict_value(follow_payload.get("related_governance_review_ref"))
    recovery_entry = _dict_value(follow_payload.get("related_recovery_entry"))
    recent_request_ref = _dict_value(follow_payload.get("recent_similar_request_ref"))
    history_reference = _dict_value(follow_payload.get("history_reference"))

    items: List[Dict[str, object]] = []
    seen: set[tuple[str, str, str]] = set()

    def add_template(
        template_type: str,
        *,
        label: str,
        command_text: str,
        natural_language_form: str,
        target_id: str,
        requires_confirmation: bool,
        safe_preview_first: bool,
        reason: str,
    ) -> None:
        normalized = _normalize_command_template_entry(
            {
                "template_type": template_type,
                "label": label,
                "command_text": command_text,
                "natural_language_form": natural_language_form,
                "target_id": target_id,
                "requires_confirmation": requires_confirmation,
                "safe_preview_first": safe_preview_first,
                "reason": reason,
            }
        )
        key = (
            _normalize_string(normalized.get("template_type")),
            _normalize_string(normalized.get("target_id")),
            _normalize_string(normalized.get("command_text")),
        )
        if not key[0] or not key[2] or key in seen:
            return
        seen.add(key)
        items.append(normalized)

    for affordance in affordance_payload.get("items", []):
        if not isinstance(affordance, dict):
            continue
        affordance_type = _normalize_string(affordance.get("affordance_type"))
        target = _normalize_string(affordance.get("target_id"))
        reason = _normalize_string(affordance.get("reason")) or "follow_up_context_is_available"
        requires_confirmation = _normalize_bool(
            affordance.get("requires_explicit_confirmation"),
            default=False,
        )
        if affordance_type in {"inspect_task", "show_task_detail"} and target:
            add_template(
                "show_task_detail",
                label="Show task detail",
                command_text=f"show task {target}",
                natural_language_form=f"Show task {target}",
                target_id=target,
                requires_confirmation=False,
                safe_preview_first=False,
                reason=reason,
            )
        elif affordance_type == "undo_candidate" and target:
            add_template(
                "undo_task",
                label="Undo task",
                command_text=f"undo task {target}",
                natural_language_form=f"Undo task {target}",
                target_id=target,
                requires_confirmation=True,
                safe_preview_first=True,
                reason=reason,
            )
        elif affordance_type == "redo_candidate" and target:
            add_template(
                "redo_task",
                label="Redo task",
                command_text=f"redo task {target}",
                natural_language_form=f"Redo task {target}",
                target_id=target,
                requires_confirmation=True,
                safe_preview_first=True,
                reason=reason,
            )
        elif affordance_type == "replay_candidate" and target:
            add_template(
                "replay_task",
                label="Replay task",
                command_text=f"replay task {target}",
                natural_language_form=f"Replay task {target}",
                target_id=target,
                requires_confirmation=True,
                safe_preview_first=True,
                reason=reason,
            )
        elif affordance_type == "show_orchestration_detail" and target:
            add_template(
                "show_orchestration_detail",
                label="Show orchestration detail",
                command_text=f"show orchestration {target}",
                natural_language_form=f"Show orchestration {target}",
                target_id=target,
                requires_confirmation=False,
                safe_preview_first=False,
                reason=reason,
            )
        elif affordance_type == "retry_candidate" and target:
            add_template(
                "retry_orchestration",
                label="Retry orchestration",
                command_text=f"retry orchestration {target}",
                natural_language_form=f"Retry orchestration {target}",
                target_id=target,
                requires_confirmation=False,
                safe_preview_first=True,
                reason=reason,
            )
        elif affordance_type == "compensate_candidate" and target:
            add_template(
                "compensate_orchestration",
                label="Compensate orchestration",
                command_text=f"compensate orchestration {target}",
                natural_language_form=f"Compensate orchestration {target}",
                target_id=target,
                requires_confirmation=True,
                safe_preview_first=True,
                reason=reason,
            )
        elif affordance_type == "confirm_candidate":
            confirmation_target = current_run_id or target
            if confirmation_target:
                add_template(
                    "confirm_orchestration_receipt",
                    label="Confirm orchestration receipt",
                    command_text=f"confirm receipt for orchestration {confirmation_target}",
                    natural_language_form=f"Confirm receipt for orchestration {confirmation_target}",
                    target_id=confirmation_target,
                    requires_confirmation=True,
                    safe_preview_first=True,
                    reason=reason,
                )
        elif affordance_type == "review_governance_item":
            add_template(
                "show_governance_dashboard",
                label="Show governance dashboard",
                command_text="show governance dashboard",
                natural_language_form="Show governance dashboard",
                target_id=(
                    target
                    or _normalize_string(governance_entry.get("entry_id"))
                    or current_task_id
                    or current_run_id
                    or current_request_id
                ),
                requires_confirmation=False,
                safe_preview_first=False,
                reason=reason,
            )
        elif affordance_type == "open_recovery_item":
            add_template(
                "show_recovery_center",
                label="Show recovery center",
                command_text="show recovery center",
                natural_language_form="Show recovery center",
                target_id=(
                    target
                    or _normalize_string(recovery_entry.get("entry_id"))
                    or current_task_id
                    or current_run_id
                ),
                requires_confirmation=False,
                safe_preview_first=False,
                reason=reason,
            )
        elif affordance_type == "inspect_history_reference":
            history_task_id = _normalize_string(history_reference.get("task_id"))
            history_run_id = _normalize_string(history_reference.get("run_id"))
            if history_task_id:
                add_template(
                    "show_task_detail",
                    label="Show linked task detail",
                    command_text=f"show task {history_task_id}",
                    natural_language_form=f"Show task {history_task_id}",
                    target_id=history_task_id,
                    requires_confirmation=False,
                    safe_preview_first=False,
                    reason=reason,
                )
            elif history_run_id:
                add_template(
                    "show_orchestration_detail",
                    label="Show linked orchestration detail",
                    command_text=f"show orchestration {history_run_id}",
                    natural_language_form=f"Show orchestration {history_run_id}",
                    target_id=history_run_id,
                    requires_confirmation=False,
                    safe_preview_first=False,
                    reason=reason,
                )
        elif affordance_type == "inspect_request":
            request_target = _normalize_string(recent_request_ref.get("request_id")) or target
            if request_target:
                add_template(
                    "show_recent_tasks",
                    label="Show recent tasks",
                    command_text="show recent tasks",
                    natural_language_form="Show recent tasks",
                    target_id=request_target,
                    requires_confirmation=False,
                    safe_preview_first=False,
                    reason=reason,
                )

    warnings: List[str] = []
    for source in (
        affordance_payload.get("warnings"),
        follow_payload.get("warnings"),
        pre_payload.get("warnings"),
        post_payload.get("warnings"),
        signal_payload.get("warnings"),
    ):
        for warning in _normalize_string_list(source):
            if warning not in warnings:
                warnings.append(warning)

    return _normalize_command_templates(
        {
            "status": "ready" if items else "empty",
            "items": items,
            "warnings": warnings,
        }
    )


def build_follow_up_references(
    context_summary: object = None,
    *,
    post_execution_memory_summary: object = None,
    related_memory: object = None,
    task_detail: object = None,
    orchestration_run: object = None,
    governance: object = None,
    recovery: object = None,
    task_id: str = "",
    run_id: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    post_payload = _normalize_post_execution_memory_summary(post_execution_memory_summary)
    task_payload = _dict_value(task_detail)
    run_payload = _dict_value(orchestration_run)
    governance_payload = _dict_value(governance)
    recovery_payload = _dict_value(recovery)
    items = _related_memory_items(related_memory)
    request_payload = _dict_value(normalized_context.get("request"))
    workspace_payload = _dict_value(normalized_context.get("workspace"))
    lineage_payload = _dict_value(normalized_context.get("lineage"))

    current_task_id = (
        _normalize_string(task_id)
        or _normalize_string(task_payload.get("task_id"))
        or _normalize_string(_dict_value(post_payload.get("recent_lineage")).get("history_reference", {}).get("task_id"))
    )
    current_run_id = _normalize_string(run_id) or _normalize_string(run_payload.get("run_id"))
    current_request_id = _normalize_string(workspace_payload.get("request_id"))

    lineage = _dict_value(post_payload.get("recent_lineage"))
    history_reference = _dict_value(lineage.get("history_reference"))
    recent_recovery_candidate = _dict_value(lineage.get("recent_recovery_candidate"))
    orchestration_payload = _dict_value(post_payload.get("recent_orchestration_or_delivery"))
    recent_orchestration_ref = _dict_value(orchestration_payload.get("recent_orchestration_ref"))

    related_task_id = (
        _normalize_string(lineage.get("related_task_id"))
        or _normalize_string(task_payload.get("redone_from_task_id"))
        or _normalize_string(task_payload.get("replayed_from_task_id"))
        or _normalize_string(task_payload.get("undone_from_task_id"))
    )
    undo_candidate_task_id = ""
    if _normalize_bool(task_payload.get("undoable"), default=False):
        undo_candidate_task_id = current_task_id
    else:
        undo_candidate_task_id = _normalize_string(recent_recovery_candidate.get("task_id"))

    redo_candidate_task_id = ""
    if _normalize_bool(task_payload.get("can_redo"), default=False):
        redo_candidate_task_id = current_task_id
    elif _normalize_string(task_payload.get("undone_from_task_id")):
        redo_candidate_task_id = _normalize_string(task_payload.get("undone_from_task_id"))

    replay_candidate_task_id = ""
    if _normalize_bool(task_payload.get("can_replay"), default=False):
        replay_candidate_task_id = current_task_id
    elif _normalize_string(task_payload.get("replayed_from_task_id")):
        replay_candidate_task_id = _normalize_string(task_payload.get("replayed_from_task_id"))

    related_orchestration_run_id = (
        _normalize_string(recent_orchestration_ref.get("run_id"))
        or _normalize_string(_dict_value(recovery_payload).get("run_id"))
    )

    request_match = {}
    for item in items:
        if _normalize_string(item.get("memory_type")) != "request":
            continue
        relation = _dict_value(item.get("relation"))
        request_id_candidate = _normalize_string(relation.get("request_id"))
        if request_id_candidate and request_id_candidate != current_request_id:
            request_match = {
                "memory_id": _normalize_string(item.get("memory_id")),
                "request_id": request_id_candidate,
                "why_this_reference": "recent_similar_request",
            }
            break

    history_reference_payload = {}
    if any(
        [
            _normalize_string(history_reference.get("request_id")),
            _normalize_string(history_reference.get("task_id")),
            _normalize_string(history_reference.get("run_id")),
            _normalize_string(lineage_payload.get("relation_type")) or _normalize_string(lineage.get("relation_type")),
        ]
    ):
        history_reference_payload = {
            "request_id": _normalize_string(history_reference.get("request_id")),
            "task_id": _normalize_string(history_reference.get("task_id")),
            "run_id": _normalize_string(history_reference.get("run_id")),
            "relation_type": _normalize_string(lineage.get("relation_type"))
            or _normalize_string(lineage_payload.get("relation_type")),
            "why_this_reference": "linked_history_reference",
        }

    recovery_entry = {}
    recovery_queue = _normalize_string(recovery_payload.get("queue")) or "recovery_center"
    if any(
        [
            undo_candidate_task_id,
            _normalize_bool(recovery_payload.get("restore_available"), default=False),
            bool(_dict_value(recovery_payload).get("available_actions")),
        ]
    ):
        recovery_entry = {
            "entry_id": (
                f"orchestration:{related_orchestration_run_id or current_run_id}"
                if (related_orchestration_run_id or current_run_id) and not (undo_candidate_task_id or current_task_id)
                else f"task:{undo_candidate_task_id or current_task_id}"
            ),
            "task_id": undo_candidate_task_id or current_task_id,
            "run_id": related_orchestration_run_id or current_run_id,
            "queue": recovery_queue,
            "why_this_reference": "recovery_or_undo_history_available",
        }

    governance_entry = {}
    approval_state = _normalize_string(governance_payload.get("approval_state"))
    if approval_state in {"awaiting_confirmation", "policy_blocked"} or _normalize_bool(
        governance_payload.get("protected_constraints_hit"),
        default=False,
    ):
        governance_entry = {
            "entry_id": (
                f"orchestration:{related_orchestration_run_id or current_run_id}"
                if (related_orchestration_run_id or current_run_id) and not current_task_id
                else f"task:{current_task_id}"
            ),
            "task_id": current_task_id,
            "run_id": related_orchestration_run_id or current_run_id,
            "queue": "governance_dashboard",
            "why_this_reference": "governance_review_context_available",
        }

    related_orchestration_run_id = (
        related_orchestration_run_id
        or _normalize_string(recovery_entry.get("run_id"))
        or _normalize_string(governance_entry.get("run_id"))
    )

    warnings = _normalize_string_list(post_payload.get("warnings"))
    reference_memory_ids = _normalize_string_list(
        list(post_payload.get("reference_memory_ids", []))
        + list(orchestration_payload.get("reference_memory_ids", []))
    )[:8]

    has_any = any(
        [
            related_task_id,
            undo_candidate_task_id,
            redo_candidate_task_id,
            replay_candidate_task_id,
            related_orchestration_run_id,
            recovery_entry,
            governance_entry,
            request_match,
            history_reference_payload,
            reference_memory_ids,
        ]
    )
    return _normalize_follow_up_references(
        {
            "status": "ready" if has_any else "empty",
            "related_task_id": related_task_id,
            "undo_candidate_task_id": undo_candidate_task_id,
            "redo_candidate_task_id": redo_candidate_task_id,
            "replay_candidate_task_id": replay_candidate_task_id,
            "related_orchestration_run_id": related_orchestration_run_id,
            "related_recovery_entry": recovery_entry,
            "related_governance_review_ref": governance_entry,
            "recent_similar_request_ref": request_match,
            "history_reference": history_reference_payload,
            "reference_memory_ids": reference_memory_ids,
            "warnings": warnings,
        }
    )


def build_user_response_context(
    context_summary: object = None,
    *,
    related_memory: object = None,
    pre_execution_context: object = None,
    post_execution_memory_summary: object = None,
    follow_up_references: object = None,
    planner_hints: object = None,
    policy_signals: object = None,
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    pre_payload = (
        _normalize_pre_execution_context(pre_execution_context)
        if pre_execution_context is not None
        else _normalize_pre_execution_context(normalized_context.get("pre_execution_context"))
    )
    post_payload = (
        _normalize_post_execution_memory_summary(post_execution_memory_summary)
        if post_execution_memory_summary is not None
        else _normalize_post_execution_memory_summary({})
    )
    follow_payload = (
        _normalize_follow_up_references(follow_up_references)
        if follow_up_references is not None
        else _normalize_follow_up_references({})
    )
    hint_payload = (
        _normalize_planner_hints(planner_hints)
        if planner_hints is not None
        else _normalize_planner_hints(normalized_context.get("planner_hints"))
    )
    signal_payload = (
        _normalize_policy_signals(policy_signals)
        if policy_signals is not None
        else _normalize_policy_signals(normalized_context.get("policy_signals"))
    )
    related_payload = _dict_value(related_memory)
    counts = _dict_value(related_payload.get("counts"))
    related_counts = _dict_value(related_payload.get("related_counts"))
    related_memory_overview = _normalize_related_memory_overview(
        {
            "status": _normalize_string(related_payload.get("status"))
            or ("ready" if counts or related_counts else "empty"),
            "item_count": _normalize_int(counts.get("total"), default=0),
            "recent_related_count": _normalize_int(related_counts.get("total"), default=0),
            "by_type": _dict_value(counts.get("by_type")),
            "related_by_type": _dict_value(related_counts.get("by_type")),
        }
    )
    why_reference_ids = _normalize_string_list(
        pre_payload.get("reference_memory_ids") or hint_payload.get("reference_memory_ids")
    )[:8]
    watch_reference_ids = _normalize_string_list(signal_payload.get("reference_memory_ids"))[:8]
    happened_reference_ids = _normalize_string_list(post_payload.get("reference_memory_ids"))[:8]
    next_reference_ids = _normalize_string_list(follow_payload.get("reference_memory_ids"))[:8]
    warnings = []
    for source in (
        pre_payload.get("warnings"),
        hint_payload.get("warnings"),
        signal_payload.get("warnings"),
        post_payload.get("warnings"),
        follow_payload.get("warnings"),
    ):
        for warning in _normalize_string_list(source):
            if warning not in warnings:
                warnings.append(warning)
    reference_memory_ids = []
    for source in (
        why_reference_ids,
        watch_reference_ids,
        happened_reference_ids,
        next_reference_ids,
    ):
        for memory_id in source:
            if memory_id not in reference_memory_ids:
                reference_memory_ids.append(memory_id)
    has_any = any(
        [
            _normalize_string(pre_payload.get("status")) == "ready",
            _normalize_string(post_payload.get("status")) == "ready",
            _normalize_string(follow_payload.get("status")) == "ready",
            _normalize_string(hint_payload.get("status")) == "ready",
            _normalize_string(signal_payload.get("status")) == "ready",
            _normalize_string(related_memory_overview.get("status")) == "ready",
            reference_memory_ids,
        ]
    )
    return _normalize_user_response_context(
        {
            "status": "ready" if has_any else "empty",
            "why_this_request_matters": {
                "similar_request_count": _normalize_int(
                    _dict_value(pre_payload.get("recent_similar_requests")).get("count"),
                    default=_normalize_int(hint_payload.get("recent_similar_request_count"), default=0),
                ),
                "repeated_operation_count": _normalize_int(
                    _dict_value(pre_payload.get("recent_repeated_operations")).get("count"),
                    default=_normalize_int(signal_payload.get("repeated_target_operation_count"), default=0),
                ),
                "recent_rule_usage": _dict_value(hint_payload.get("recent_rule_usage")),
                "recent_template_usage": _dict_value(hint_payload.get("recent_template_usage")),
                "reference_memory_ids": why_reference_ids,
            },
            "what_to_watch": {
                "failure_count": _normalize_int(signal_payload.get("recent_failure_count"), default=0),
                "blocked_count": _normalize_int(signal_payload.get("recent_blocked_count"), default=0),
                "confirmation_history_count": _normalize_int(
                    signal_payload.get("recent_confirmation_required_count"),
                    default=0,
                ),
                "delivery_instability_count": _normalize_int(
                    signal_payload.get("recent_delivery_instability_count"),
                    default=0,
                ),
                "warnings": _normalize_string_list(signal_payload.get("warnings")),
                "reference_memory_ids": watch_reference_ids,
            },
            "what_happened": {
                "status": _normalize_string(post_payload.get("status")),
                "similar_completed_count": _normalize_int(
                    _dict_value(post_payload.get("recent_similar_completed_actions")).get("count"),
                    default=0,
                ),
                "target_failure_count": _normalize_int(
                    _dict_value(post_payload.get("recent_target_failures")).get("count"),
                    default=0,
                ),
                "related_task_id": _normalize_string(
                    _dict_value(post_payload.get("recent_lineage")).get("related_task_id")
                ),
                "related_orchestration_run_id": (
                    _normalize_string(follow_payload.get("related_orchestration_run_id"))
                    or _normalize_string(
                        _dict_value(
                            _dict_value(post_payload.get("recent_orchestration_or_delivery")).get(
                                "recent_orchestration_ref"
                            )
                        ).get("run_id")
                    )
                ),
                "related_memory_overview": related_memory_overview,
                "reference_memory_ids": happened_reference_ids,
            },
            "what_you_can_check_next": {
                "follow_up_references": follow_payload,
                "reference_memory_ids": next_reference_ids,
                "warnings": _normalize_string_list(follow_payload.get("warnings")),
            },
            "reference_memory_ids": reference_memory_ids[:8],
            "warnings": warnings,
        }
    )


def build_session_continuity(
    context_summary: object = None,
    *,
    follow_up_references: object = None,
    command_templates: object = None,
    pre_execution_context: object = None,
    post_execution_memory_summary: object = None,
    policy_signals: object = None,
    governance: object = None,
    recovery: object = None,
    task_detail: object = None,
    orchestration_run: object = None,
    task_id: str = "",
    run_id: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    follow_payload = _normalize_follow_up_references(follow_up_references)
    template_payload = _normalize_command_templates(command_templates)
    pre_payload = _normalize_pre_execution_context(pre_execution_context)
    post_payload = _normalize_post_execution_memory_summary(post_execution_memory_summary)
    signal_payload = _normalize_policy_signals(policy_signals)
    governance_payload = _dict_value(governance)
    recovery_payload = _dict_value(recovery)
    task_payload = _dict_value(task_detail)
    run_payload = _dict_value(orchestration_run)
    request_payload = _dict_value(normalized_context.get("request"))
    workspace_payload = _dict_value(normalized_context.get("workspace"))
    collaboration_payload = _dict_value(normalized_context.get("collaboration"))

    current_task_id = (
        _normalize_string(task_id)
        or _normalize_string(task_payload.get("task_id"))
        or _normalize_string(follow_payload.get("related_task_id"))
        or _normalize_string(follow_payload.get("undo_candidate_task_id"))
    )
    current_run_id = (
        _normalize_string(run_id)
        or _normalize_string(run_payload.get("run_id"))
        or _normalize_string(follow_payload.get("related_orchestration_run_id"))
    )
    recovery_entry = _dict_value(follow_payload.get("related_recovery_entry"))
    governance_entry = _dict_value(follow_payload.get("related_governance_review_ref"))
    request_ref = _dict_value(follow_payload.get("recent_similar_request_ref"))
    history_reference = _dict_value(follow_payload.get("history_reference"))
    has_recovery_entry = any(_normalize_string(value) for value in recovery_entry.values())
    has_governance_entry = any(_normalize_string(value) for value in governance_entry.values())

    active_queue = (
        _normalize_string(recovery_payload.get("queue"))
        or _normalize_string(collaboration_payload.get("queue"))
    )
    required_action = (
        _normalize_string(collaboration_payload.get("required_action"))
        or ("review" if has_governance_entry else ("recover" if has_recovery_entry else ""))
    )
    assignee_role = _normalize_string(collaboration_payload.get("assignee_role"))
    primary_channel = _normalize_string(collaboration_payload.get("primary_channel"))
    review_state = (
        _normalize_string(governance_payload.get("approval_state"))
        or ("recovery_ready" if has_recovery_entry else "")
    )
    recovery_available = any(
        [
            _normalize_bool(recovery_payload.get("restore_available"), default=False),
            bool(_dict_value(recovery_payload).get("available_actions")),
            has_recovery_entry,
            bool(_normalize_string(follow_payload.get("undo_candidate_task_id"))),
        ]
    )

    template_items = template_payload.get("items")
    compact_templates = template_items[:6] if isinstance(template_items, list) else []
    reference_memory_ids: List[str] = []
    for source in (
        follow_payload.get("reference_memory_ids"),
        pre_payload.get("reference_memory_ids"),
        post_payload.get("reference_memory_ids"),
        signal_payload.get("reference_memory_ids"),
    ):
        for memory_id in _normalize_string_list(source):
            if memory_id not in reference_memory_ids:
                reference_memory_ids.append(memory_id)
    warnings: List[str] = []
    for source in (
        follow_payload.get("warnings"),
        template_payload.get("warnings"),
        pre_payload.get("warnings"),
        post_payload.get("warnings"),
        signal_payload.get("warnings"),
    ):
        for warning in _normalize_string_list(source):
            if warning not in warnings:
                warnings.append(warning)

    has_any = any(
        [
            current_task_id,
            current_run_id,
            has_recovery_entry,
            has_governance_entry,
            compact_templates,
            active_queue,
            _normalize_string(request_payload.get("target")),
            reference_memory_ids,
        ]
    )
    return _normalize_session_continuity(
        {
            "status": "ready" if has_any else "empty",
            "focus": {
                "request_id": _normalize_string(workspace_payload.get("request_id")),
                "task_id": current_task_id,
                "run_id": current_run_id,
                "recovery_entry_id": _normalize_string(recovery_entry.get("entry_id")),
                "governance_entry_id": _normalize_string(governance_entry.get("entry_id")),
                "target": _normalize_string(request_payload.get("target")),
                "resource_type": _normalize_string(request_payload.get("resource_type")),
            },
            "carry_forward_references": {
                "related_task_id": _normalize_string(follow_payload.get("related_task_id")),
                "related_orchestration_run_id": _normalize_string(
                    follow_payload.get("related_orchestration_run_id")
                ),
                "recent_similar_request_id": _normalize_string(request_ref.get("request_id")),
                "history_reference": history_reference,
                "recovery_entry_id": _normalize_string(recovery_entry.get("entry_id")),
                "governance_entry_id": _normalize_string(governance_entry.get("entry_id")),
            },
            "carry_forward_command_templates": {
                "status": "ready" if compact_templates else "empty",
                "count": len(compact_templates),
                "items": compact_templates,
            },
            "active_handoff": {
                "status": "ready"
                if any([active_queue, required_action, review_state, recovery_available])
                else "empty",
                "queue": active_queue,
                "required_action": required_action,
                "assignee_role": assignee_role,
                "primary_channel": primary_channel,
                "review_state": review_state,
                "recovery_available": recovery_available,
            },
            "recent_focus": {
                "target": _normalize_string(request_payload.get("target")),
                "resource_type": _normalize_string(request_payload.get("resource_type")),
                "repeated_operation_count": _normalize_int(
                    _dict_value(pre_payload.get("recent_repeated_operations")).get("count"),
                    default=_normalize_int(signal_payload.get("repeated_target_operation_count"), default=0),
                ),
                "recent_failure_count": _normalize_int(
                    _dict_value(post_payload.get("recent_target_failures")).get("count"),
                    default=_normalize_int(signal_payload.get("recent_failure_count"), default=0),
                ),
                "recent_delivery_instability_count": _normalize_int(
                    signal_payload.get("recent_delivery_instability_count"),
                    default=0,
                ),
            },
            "reference_memory_ids": reference_memory_ids[:8],
            "warnings": warnings,
        }
    )


def build_shell_primary_result(
    result_summary: object = None,
    *,
    context_summary: object = None,
    task_id: str = "",
    run_id: str = "",
) -> Dict[str, object]:
    normalized_context = normalize_context_summary(context_summary) if context_summary is not None else {}
    summary_payload = _dict_value(result_summary)
    nested_result = _dict_value(summary_payload.get("result"))
    request_payload = _dict_value(normalized_context.get("request"))

    status = (
        _normalize_string(summary_payload.get("status"))
        or _normalize_string(nested_result.get("status"))
        or "unknown"
    )
    outcome = (
        _normalize_string(summary_payload.get("outcome"))
        or _normalize_string(nested_result.get("outcome"))
    )
    message = (
        _normalize_string(summary_payload.get("message"))
        or _normalize_string(nested_result.get("message"))
    )

    return _normalize_shell_primary_result(
        {
            "status": status,
            "outcome": outcome,
            "message": message,
            "action": _normalize_string(summary_payload.get("action"))
            or _normalize_string(request_payload.get("action")),
            "resource_type": _normalize_string(summary_payload.get("resource_type"))
            or _normalize_string(request_payload.get("resource_type")),
            "target": _normalize_string(summary_payload.get("target"))
            or _normalize_string(request_payload.get("target")),
            "task_id": _normalize_string(task_id)
            or _normalize_string(summary_payload.get("task_id"))
            or _normalize_string(nested_result.get("task_id")),
            "run_id": _normalize_string(run_id)
            or _normalize_string(summary_payload.get("run_id"))
            or _normalize_string(nested_result.get("run_id")),
        }
    )


def build_shell_handoff_contract(
    *,
    primary_result: object = None,
    user_response_context: object = None,
    interaction_affordances: object = None,
    command_templates: object = None,
    session_continuity: object = None,
) -> Dict[str, object]:
    primary_result_payload = _normalize_shell_primary_result(primary_result)
    rendered_user_response = render_user_response_context(
        user_response_context or {},
        mode="handoff",
    )
    affordance_payload = _normalize_interaction_affordances(interaction_affordances)
    template_payload = _normalize_command_templates(command_templates)
    continuity_payload = _normalize_session_continuity(session_continuity)
    warnings: List[str] = []
    for source in (
        rendered_user_response.get("warnings"),
        affordance_payload.get("warnings"),
        template_payload.get("warnings"),
        continuity_payload.get("warnings"),
    ):
        for warning in _normalize_string_list(source):
            if warning not in warnings:
                warnings.append(warning)
    has_any = any(
        [
            _normalize_string(primary_result_payload.get("status")) not in {"", "unknown"},
            _normalize_string(rendered_user_response.get("status")) == "ready",
            _normalize_string(affordance_payload.get("status")) == "ready",
            _normalize_string(template_payload.get("status")) == "ready",
            _normalize_string(continuity_payload.get("status")) == "ready",
        ]
    )
    return _normalize_shell_handoff_contract(
        {
            "status": "ready" if has_any else "empty",
            "contract_version": "1.0",
            "mode": "handoff",
            "required_fields": [
                "primary_result",
                "user_response_context",
                "interaction_affordances",
                "command_templates",
                "session_continuity",
            ],
            "primary_result": primary_result_payload,
            "user_response_context": rendered_user_response,
            "interaction_affordances": affordance_payload,
            "command_templates": template_payload,
            "session_continuity": continuity_payload,
            "warnings": warnings,
        }
    )


def read_request_log_context_summary(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    existing = _context_summary_from_candidates(
        payload.get("context_summary"),
        payload.get("context"),
    )
    if existing is not None:
        return existing
    input_payload = _nested_dict(payload, "input")
    policy_payload = _dict_value(payload.get("policy_summary"))
    confirmation_payload = _nested_dict(policy_payload, "confirmation")
    return normalize_context_summary(
        {
            "workspace": {
                "cwd": _normalize_string(input_payload.get("cwd")),
                "source": _normalize_string(input_payload.get("source")),
                "session_id": _normalize_string(input_payload.get("session_id")),
                "request_id": _normalize_string(payload.get("request_id")),
            },
            "request": {
                "action": _normalize_string(payload.get("action")) or None,
                "resource_type": _normalize_string(payload.get("resource_type")) or None,
                "flow_type": _normalize_string(_nested_value(payload, "plan_summary", "flow_type")) or None,
                "target": _normalize_string(payload.get("target")) or None,
            },
            "governance": {
                "decision": _normalize_string(policy_payload.get("decision")) or None,
                "policy_profile": _normalize_string(policy_payload.get("policy_profile")) or "balanced",
                "effective_risk_level": _normalize_string(policy_payload.get("effective_risk_level")) or "low",
                "requires_confirmation": _normalize_bool(confirmation_payload.get("required"), default=False),
                "protected_path_hits": _normalize_string_list(policy_payload.get("protected_path_hits")),
            },
            "collaboration": normalize_collaboration_context(confirmation_payload.get("collaboration")),
        }
    )


def read_task_runtime_context_summary(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    existing = _context_summary_from_candidates(
        payload.get("runtime_context_summary"),
        payload.get("context"),
    )
    if existing is not None:
        return existing
    governance_payload = _dict_value(payload.get("governance"))
    return normalize_context_summary(
        {
            "workspace": {
                "cwd": _normalize_string(payload.get("base_path") or payload.get("base")),
                "request_id": _normalize_string(payload.get("request_id")),
            },
            "request": {
                "action": _normalize_string(payload.get("action")) or None,
                "resource_type": _normalize_string(payload.get("resource_type")) or None,
                "flow_type": _normalize_string(payload.get("flow_type")) or None,
                "target": _normalize_string(payload.get("target")) or None,
            },
            "governance": {
                "effective_risk_level": (
                    _normalize_string(payload.get("governance_risk_level"))
                    or _normalize_string(governance_payload.get("risk_level"))
                    or "low"
                ),
                "policy_profile": (
                    _normalize_string(payload.get("governance_policy_profile"))
                    or _normalize_string(governance_payload.get("policy_profile"))
                    or "balanced"
                ),
                "protected_path_hits": (
                    _normalize_string_list(payload.get("governance_protected_path_hits"))
                    or _normalize_string_list(governance_payload.get("protected_path_hits"))
                ),
                "requires_confirmation": bool(
                    _normalize_string_list(payload.get("governance_confirmation_reasons"))
                    or _normalize_string_list(governance_payload.get("confirmation_reasons"))
                ),
            },
        }
    )


def read_task_detail_context_summary(payload: object) -> Dict[str, object]:
    detail = _dict_value(payload)
    existing = _context_summary_from_candidates(
        detail.get("context"),
        _nested_value(detail, "runtime", "context"),
        _nested_value(detail, "runtime", "runtime_context_summary"),
    )
    if existing is not None:
        return existing
    runtime_payload = _nested_dict(detail, "runtime")
    return normalize_context_summary(
        {
            "workspace": {
                "cwd": _normalize_string(detail.get("base") or runtime_payload.get("base_path")),
                "request_id": _normalize_string(detail.get("request_id")),
            },
            "request": {
                "action": _normalize_string(detail.get("action")) or None,
                "resource_type": _normalize_string(detail.get("resource_type")) or None,
                "flow_type": _normalize_string(detail.get("flow_type") or runtime_payload.get("flow_type")) or None,
                "target": _normalize_string(detail.get("target")) or None,
            },
            "governance": {
                "effective_risk_level": (
                    _normalize_string(detail.get("risk_level"))
                    or _normalize_string(_nested_value(runtime_payload, "governance", "risk_level"))
                    or "low"
                ),
                "policy_profile": (
                    _normalize_string(detail.get("policy_profile"))
                    or _normalize_string(_nested_value(runtime_payload, "governance", "policy_profile"))
                    or "balanced"
                ),
                "protected_path_hits": (
                    _normalize_string_list(detail.get("protected_path_hits"))
                    or _normalize_string_list(_nested_value(runtime_payload, "governance", "protected_path_hits"))
                ),
                "requires_confirmation": bool(_normalize_string_list(detail.get("confirmation_reasons"))),
            },
        }
    )


def read_orchestration_run_context_summary(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    existing = _context_summary_from_candidates(payload.get("context"))
    if existing is not None:
        return existing
    origin_payload = _nested_dict(payload, "origin")
    delivery_payload = _nested_dict(payload, "delivery")
    metadata_payload = _nested_dict(payload, "metadata")
    governance_payload = normalize_governance_context(payload.get("governance"))
    return normalize_context_summary(
        {
            "workspace": {
                "source": _normalize_string(origin_payload.get("trigger_source") or metadata_payload.get("source")),
                "request_id": _normalize_string(origin_payload.get("request_id") or metadata_payload.get("request_id")),
            },
            "connectors": {
                "delivery_connector_name": _normalize_string(delivery_payload.get("connector_name")),
                "receipt_connector_name": _normalize_string(delivery_payload.get("callback_connector")),
                "bundle_name": _normalize_string(delivery_payload.get("bundle_name")),
                "max_retry_attempts": _normalize_int(_nested_value(payload, "retry", "max_attempt_count"), default=2),
            },
            "governance": {
                "decision": None,
                "policy_profile": _normalize_string(governance_payload.get("policy_profile")) or "balanced",
                "effective_risk_level": _normalize_string(governance_payload.get("risk_level")) or "low",
                "requires_confirmation": _normalize_bool(governance_payload.get("approval_required"), default=False),
                "approval_granted": _normalize_string(governance_payload.get("approval_state")) == "approved_execution",
                "protected_path_hits": _normalize_string_list(governance_payload.get("protected_path_hits")),
            },
            "collaboration": governance_payload.get("collaboration"),
        }
    )


def read_external_interop_context_summary(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    existing = _context_summary_from_candidates(payload.get("context"))
    if existing is not None:
        return existing
    action = _normalize_string(payload.get("action"))
    receipt_like = bool(_normalize_string(payload.get("receipt_id"))) or (
        not action and bool(_normalize_string(payload.get("bundle_id")))
    )
    source = _normalize_string(payload.get("source")) or ("receipt" if receipt_like else "external")
    return normalize_context_summary(
        {
            "workspace": {
                "source": source,
                "request_id": _normalize_string(payload.get("request_id")),
            },
            "request": {
                "action": (action or ("confirm_receipt" if receipt_like else None)),
                "resource_type": _normalize_string(payload.get("resource_type")) or ("interop" if receipt_like else None),
                "target": _normalize_string(payload.get("target") or payload.get("bundle_id")) or None,
            },
            "connectors": {
                "external_connector_name": (
                    _normalize_string(payload.get("connector_name"))
                    if not receipt_like
                    else ""
                ),
                "receipt_connector_name": (
                    _normalize_string(payload.get("connector_name"))
                    if receipt_like
                    else ""
                ),
                "bundle_name": _normalize_string(payload.get("bundle_name") or payload.get("bundle_id")),
                "metadata_keys": sorted(
                    key
                    for key in _dict_value(payload.get("metadata")).keys()
                    if isinstance(key, str) and key.strip()
                ),
            },
        }
    )


def read_workbench_item_context_summary(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    source_payload = _nested_dict(payload, "source")
    existing = _context_summary_from_candidates(
        payload.get("context"),
        source_payload.get("context"),
    )
    if existing is not None:
        return existing
    collaboration_payload = normalize_collaboration_context(payload.get("collaboration"))
    return normalize_context_summary(
        {
            "request": {
                "action": _normalize_string(source_payload.get("action")) or None,
                "resource_type": _normalize_string(source_payload.get("resource_type")) or None,
                "target": _normalize_string(
                    source_payload.get("origin_reference")
                    or source_payload.get("request_id")
                    or payload.get("entry_id")
                )
                or None,
            },
            "connectors": {
                "delivery_connector_name": _normalize_string(source_payload.get("delivery_connector")),
                "receipt_connector_name": _normalize_string(source_payload.get("callback_connector")),
            },
            "collaboration": collaboration_payload,
        }
    )


def read_context_summary(record_type: str, record: object) -> Dict[str, object]:
    readers = {
        "request_log": read_request_log_context_summary,
        "task_runtime": read_task_runtime_context_summary,
        "task_detail": read_task_detail_context_summary,
        "orchestration_run": read_orchestration_run_context_summary,
        "external_interop": read_external_interop_context_summary,
        "workbench_item": read_workbench_item_context_summary,
    }
    reader = readers.get(record_type)
    if reader is None:
        return normalize_context_summary(record)
    return reader(record)


def normalize_collaboration_context(payload: object) -> Dict[str, object]:
    collaboration = payload if isinstance(payload, dict) else {}
    permissions = collaboration.get("permissions", {})
    responsibility = collaboration.get("responsibility", {})
    handoff = collaboration.get("handoff", {})
    sharing = collaboration.get("sharing", {})
    delivery = collaboration.get("delivery", {})
    permissions_payload = permissions if isinstance(permissions, dict) else {}
    responsibility_payload = responsibility if isinstance(responsibility, dict) else {}
    handoff_payload = handoff if isinstance(handoff, dict) else {}
    sharing_payload = sharing if isinstance(sharing, dict) else {}
    delivery_payload = delivery if isinstance(delivery, dict) else {}
    primary_channel = (
        _normalize_string(handoff_payload.get("primary_channel"))
        or _normalize_string(delivery_payload.get("primary_channel"))
    )
    assignee_role = _normalize_string(handoff_payload.get("assignee_role"))
    audience_roles = _normalize_string_list(delivery_payload.get("audience_roles"))
    secondary_channels = _normalize_string_list(delivery_payload.get("secondary_channels"))
    if primary_channel and primary_channel not in secondary_channels:
        secondary_channels.append(primary_channel)
    if not audience_roles:
        audience_roles = sorted(
            {
                *_normalize_string_list(permissions_payload.get("view_roles")),
                *_normalize_string_list(permissions_payload.get("edit_roles")),
                *_normalize_string_list(permissions_payload.get("confirm_roles")),
                *_normalize_string_list(permissions_payload.get("recover_roles")),
                assignee_role,
            }
            - {""}
        )
    return {
        "workspace_scope": _normalize_string(collaboration.get("workspace_scope"))
        or _normalize_string(collaboration.get("scope"))
        or "current_workspace",
        "permissions": {
            "view_roles": _normalize_string_list(permissions_payload.get("view_roles")),
            "edit_roles": _normalize_string_list(permissions_payload.get("edit_roles")),
            "confirm_roles": _normalize_string_list(permissions_payload.get("confirm_roles")),
            "recover_roles": _normalize_string_list(permissions_payload.get("recover_roles")),
        },
        "responsibility": {
            "action_owner_role": _normalize_string(responsibility_payload.get("action_owner_role")),
            "approval_owner_role": _normalize_string(responsibility_payload.get("approval_owner_role")),
            "recovery_owner_role": _normalize_string(responsibility_payload.get("recovery_owner_role")),
        },
        "handoff": {
            "queue": _normalize_string(handoff_payload.get("queue")),
            "required_action": _normalize_string(handoff_payload.get("required_action")),
            "assignee_role": assignee_role,
            "primary_channel": primary_channel,
        },
        "sharing": {
            "scope": _normalize_string(sharing_payload.get("scope"))
            or _normalize_string(collaboration.get("scope"))
            or "workspace_only",
            "can_reference": _normalize_bool(sharing_payload.get("can_reference"), default=True),
            "can_forward_within_workspace": _normalize_bool(
                sharing_payload.get("can_forward_within_workspace"),
                default=True,
            ),
            "requires_workspace_access": _normalize_bool(
                sharing_payload.get("requires_workspace_access"),
                default=True,
            ),
        },
        "delivery": {
            "primary_channel": primary_channel,
            "secondary_channels": secondary_channels,
            "audience_roles": audience_roles,
        },
    }


def build_collaboration_context(
    *,
    workspace_scope: str = "current_workspace",
    view_roles: Optional[List[str]] = None,
    edit_roles: Optional[List[str]] = None,
    confirm_roles: Optional[List[str]] = None,
    recover_roles: Optional[List[str]] = None,
    action_owner_role: str = "",
    approval_owner_role: str = "",
    recovery_owner_role: str = "",
    queue: str = "",
    required_action: str = "",
    assignee_role: str = "",
    primary_channel: str = "",
    sharing_scope: str = "workspace_only",
    can_reference: bool = True,
    can_forward_within_workspace: bool = True,
    requires_workspace_access: bool = True,
    secondary_channels: Optional[List[str]] = None,
    audience_roles: Optional[List[str]] = None,
) -> Dict[str, object]:
    return normalize_collaboration_context(
        {
            "workspace_scope": workspace_scope,
            "permissions": {
                "view_roles": list(view_roles or []),
                "edit_roles": list(edit_roles or []),
                "confirm_roles": list(confirm_roles or []),
                "recover_roles": list(recover_roles or []),
            },
            "responsibility": {
                "action_owner_role": action_owner_role,
                "approval_owner_role": approval_owner_role,
                "recovery_owner_role": recovery_owner_role,
            },
            "handoff": {
                "queue": queue,
                "required_action": required_action,
                "assignee_role": assignee_role,
                "primary_channel": primary_channel,
            },
            "sharing": {
                "scope": sharing_scope,
                "can_reference": can_reference,
                "can_forward_within_workspace": can_forward_within_workspace,
                "requires_workspace_access": requires_workspace_access,
            },
            "delivery": {
                "primary_channel": primary_channel,
                "secondary_channels": list(secondary_channels or []),
                "audience_roles": list(audience_roles or []),
            },
        }
    )


def normalize_governance_context(payload: object) -> Dict[str, object]:
    governance = payload if isinstance(payload, dict) else {}
    budget_usage = governance.get("budget_usage", {})
    blocked_reasons = governance.get("blocked_reasons", [])
    confirmation_reasons = governance.get("confirmation_reasons", [])
    protected_path_hits = governance.get("protected_path_hits", [])
    approval_required = _normalize_bool(governance.get("approval_required"), default=False)
    approval_state = _normalize_string(governance.get("approval_state"))
    if not approval_state:
        if approval_required:
            approval_state = "awaiting_confirmation"
        else:
            approval_state = "not_required"
    return {
        "risk_level": _normalize_string(governance.get("risk_level")),
        "policy_profile": _normalize_string(governance.get("policy_profile")),
        "confirmation_reasons": _normalize_string_list(confirmation_reasons),
        "protected_path_hits": _normalize_string_list(protected_path_hits),
        "protected_constraints_hit": _normalize_bool(
            governance.get("protected_constraints_hit"),
            default=bool(_normalize_string_list(protected_path_hits)),
        ),
        "approval_required": approval_required,
        "approval_state": approval_state,
        "approval_granted": _normalize_bool(governance.get("approval_granted"), default=False),
        "blocked_reasons": _normalize_string_list(blocked_reasons),
        "budget_usage": dict(budget_usage) if isinstance(budget_usage, dict) else {},
        "collaboration": normalize_collaboration_context(governance.get("collaboration")),
    }


def build_governance_context(
    *,
    risk_level: str = "",
    policy_profile: str = "",
    confirmation_reasons: Optional[List[str]] = None,
    protected_path_hits: Optional[List[str]] = None,
    protected_constraints_hit: Optional[bool] = None,
    approval_required: bool = False,
    approval_state: str = "not_required",
    approval_granted: bool = False,
    blocked_reasons: Optional[List[str]] = None,
    budget_usage: Optional[Dict[str, object]] = None,
    collaboration: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    return normalize_governance_context(
        {
            "risk_level": risk_level,
            "policy_profile": policy_profile,
            "confirmation_reasons": list(confirmation_reasons or []),
            "protected_path_hits": list(protected_path_hits or []),
            "protected_constraints_hit": (
                bool(protected_constraints_hit)
                if protected_constraints_hit is not None
                else bool(protected_path_hits or [])
            ),
            "approval_required": approval_required,
            "approval_state": approval_state,
            "approval_granted": approval_granted,
            "blocked_reasons": list(blocked_reasons or []),
            "budget_usage": dict(budget_usage or {}),
            "collaboration": collaboration or {},
        }
    )


def governance_approval_required(payload: object) -> bool:
    return bool(normalize_governance_context(payload)["approval_required"])


def governance_approval_state(payload: object) -> str:
    return str(normalize_governance_context(payload)["approval_state"])


def collaboration_workspace_scope(payload: object) -> str:
    return str(normalize_collaboration_context(payload)["workspace_scope"])


def collaboration_permissions(payload: object) -> Dict[str, object]:
    return dict(normalize_collaboration_context(payload)["permissions"])


def collaboration_responsibility(payload: object) -> Dict[str, object]:
    return dict(normalize_collaboration_context(payload)["responsibility"])


def collaboration_sharing(payload: object) -> Dict[str, object]:
    return dict(normalize_collaboration_context(payload)["sharing"])


def collaboration_queue(payload: object) -> str:
    return str(normalize_collaboration_context(payload)["handoff"]["queue"])


def collaboration_required_action(payload: object) -> str:
    return str(normalize_collaboration_context(payload)["handoff"]["required_action"])


def collaboration_assignee_role(payload: object) -> str:
    return str(normalize_collaboration_context(payload)["handoff"]["assignee_role"])


def collaboration_primary_channel(payload: object) -> str:
    return str(normalize_collaboration_context(payload)["handoff"]["primary_channel"])


def read_orchestration_run_governance(record: object) -> Dict[str, object]:
    payload = _dict_value(record)
    governance = normalize_governance_context(payload.get("governance"))
    collaboration = governance.get("collaboration", {})
    if isinstance(payload.get("governance"), dict):
        legacy_collaboration = _dict_value(payload["governance"].get("collaboration"))
        if isinstance(legacy_collaboration.get("delivery"), dict):
            merged = dict(collaboration) if isinstance(collaboration, dict) else {}
            merged["delivery"] = dict(legacy_collaboration.get("delivery"))
            governance["collaboration"] = normalize_collaboration_context(merged)
    return governance


def read_orchestration_run_collaboration(record: object) -> Dict[str, object]:
    governance = read_orchestration_run_governance(record)
    return normalize_collaboration_context(governance.get("collaboration"))


def build_inherited_context_summary(
    *,
    current_summary: object = None,
    source_summary: object = None,
    action: Optional[str] = None,
    resource_type: Optional[str] = None,
    flow_type: Optional[str] = None,
    target: Optional[str] = None,
    execute_requested: Optional[bool] = None,
    effective_execute: Optional[bool] = None,
    force: Optional[bool] = None,
    approve_risky: Optional[bool] = None,
    request_id: Optional[str] = None,
    decision: Optional[str] = None,
    policy_profile: Optional[str] = None,
    effective_risk_level: Optional[str] = None,
    requires_confirmation: Optional[bool] = None,
    approval_granted: Optional[bool] = None,
    protected_path_hits: Optional[List[str]] = None,
    collaboration: object = None,
    relation_type: str = "",
    source_task_id: str = "",
) -> Dict[str, object]:
    current = normalize_context_summary(current_summary)
    source = normalize_context_summary(source_summary)
    base = source if source_summary is not None else current
    workspace = dict(base["workspace"])
    request = dict(base["request"])
    connectors = dict(base["connectors"])
    governance = dict(base["governance"])
    collaboration_payload = normalize_collaboration_context(collaboration)
    if not any(collaboration_payload.values()):
        collaboration_payload = normalize_collaboration_context(base.get("collaboration", {}))
    lineage_payload = dict(base.get("lineage", {})) if isinstance(base.get("lineage"), dict) else {}
    memory_payload = dict(current.get("memory") or source.get("memory") or {})
    planner_hint_payload = dict(
        current.get("planner_hints") or source.get("planner_hints") or build_planner_hint_summary(memory_payload)
    )
    policy_signal_payload = dict(
        current.get("policy_signals")
        or source.get("policy_signals")
        or build_policy_signal_summary(memory_payload, planner_hint_payload)
    )
    pre_execution_payload = dict(
        current.get("pre_execution_context")
        or source.get("pre_execution_context")
        or build_pre_execution_context_summary(
            memory_bootstrap=memory_payload,
            planner_hints=planner_hint_payload,
            policy_signals=policy_signal_payload,
        )
    )

    current_workspace = current["workspace"]
    workspace["cwd"] = str(current_workspace.get("cwd") or workspace.get("cwd") or "")
    workspace["source"] = str(current_workspace.get("source") or workspace.get("source") or "")
    workspace["session_id"] = str(current_workspace.get("session_id") or workspace.get("session_id") or "")
    if request_id is not None:
        workspace["request_id"] = request_id
    else:
        workspace["request_id"] = str(current_workspace.get("request_id") or workspace.get("request_id") or "")

    if action is not None:
        request["action"] = action or None
    if resource_type is not None:
        request["resource_type"] = resource_type or None
    if flow_type is not None:
        request["flow_type"] = flow_type or None
    if target is not None:
        request["target"] = target or None
    if execute_requested is not None:
        request["execute_requested"] = execute_requested
    elif current["request"].get("execute_requested") is not None:
        request["execute_requested"] = current["request"]["execute_requested"]
    if effective_execute is not None:
        request["effective_execute"] = effective_execute
    elif current["request"].get("effective_execute") is not None:
        request["effective_execute"] = current["request"]["effective_execute"]
    if force is not None:
        request["force"] = force
    elif current["request"].get("force") is not None:
        request["force"] = current["request"]["force"]
    if approve_risky is not None:
        request["approve_risky"] = approve_risky
    elif current["request"].get("approve_risky") is not None:
        request["approve_risky"] = current["request"]["approve_risky"]

    current_connectors = current["connectors"]
    for key, value in current_connectors.items():
        if value is None:
            continue
        if isinstance(value, str) and not value:
            continue
        if isinstance(value, list) and not value:
            continue
        if isinstance(value, int) and value == 0:
            continue
        if isinstance(value, bool) and value is False:
            continue
        if isinstance(value, dict) and not value:
            continue
        if value:
            connectors[key] = value

    if decision is not None:
        governance["decision"] = decision or None
    if policy_profile is not None:
        governance["policy_profile"] = policy_profile
    if effective_risk_level is not None:
        governance["effective_risk_level"] = effective_risk_level
    if requires_confirmation is not None:
        governance["requires_confirmation"] = requires_confirmation
    if approval_granted is not None:
        governance["approval_granted"] = approval_granted
    if protected_path_hits is not None:
        governance["protected_path_hits"] = list(protected_path_hits)

    if source_summary is not None:
        lineage_payload.update(
            {
                "relation_type": relation_type or str(lineage_payload.get("relation_type", "")),
                "source_task_id": source_task_id or str(lineage_payload.get("source_task_id", "")),
                "source_request_id": str(source["workspace"].get("request_id", "")),
                "source_workspace_cwd": str(source["workspace"].get("cwd", "")),
                "source_workspace_source": str(source["workspace"].get("source", "")),
            }
        )

    return normalize_context_summary(
        {
            "workspace": workspace,
            "request": request,
            "connectors": connectors,
            "governance": governance,
            "collaboration": collaboration_payload,
            "lineage": lineage_payload,
            "memory": memory_payload,
            "planner_hints": planner_hint_payload,
            "policy_signals": policy_signal_payload,
            "pre_execution_context": pre_execution_payload,
        }
    )


def _approval_state_from_context(summary: Dict[str, object]) -> str:
    governance = summary["governance"]
    if governance.get("approval_granted"):
        return "approved_execution"
    if governance.get("requires_confirmation"):
        return "awaiting_confirmation"
    return "not_required"


def build_planner_context_contract(summary: object) -> PlannerContextContract:
    payload = normalize_context_summary(summary)
    effective_execute = payload["request"].get("effective_execute")
    execute = bool(
        effective_execute
        if effective_execute is not None
        else payload["request"].get("execute_requested", False)
    )
    return PlannerContextContract(
        request_id=str(payload["workspace"]["request_id"]),
        workspace_cwd=str(payload["workspace"]["cwd"]),
        workspace_source=str(payload["workspace"]["source"]),
        action=str(payload["request"]["action"] or ""),
        resource_type=str(payload["request"]["resource_type"] or ""),
        flow_type=str(payload["request"]["flow_type"] or ""),
        target=str(payload["request"]["target"] or ""),
        execute=execute,
        force=bool(payload["request"]["force"]),
        planner_hints=_dict_value(payload.get("planner_hints")),
    )


def build_policy_context_contract(summary: object) -> PolicyContextContract:
    payload = normalize_context_summary(summary)
    approval_state = _approval_state_from_context(payload)
    return PolicyContextContract(
        request_id=str(payload["workspace"]["request_id"]),
        workspace_source=str(payload["workspace"]["source"]),
        action=str(payload["request"]["action"] or ""),
        resource_type=str(payload["request"]["resource_type"] or ""),
        target=str(payload["request"]["target"] or ""),
        approve_risky=bool(payload["request"]["approve_risky"]) or bool(payload["governance"]["approval_granted"]),
        requires_confirmation=bool(payload["governance"]["requires_confirmation"]),
        approval_state=approval_state,
        approval_granted=bool(payload["governance"]["approval_granted"]),
        policy_signals=_dict_value(payload.get("policy_signals")),
    )


def build_executor_context_contract(summary: object) -> ExecutorContextContract:
    payload = normalize_context_summary(summary)
    planner_contract = build_planner_context_contract(payload)
    policy_contract = build_policy_context_contract(payload)
    external_connector_name = str(payload["connectors"]["external_connector_name"])
    receipt_connector_name = str(payload["connectors"]["receipt_connector_name"]) or external_connector_name
    delivery_connector_name = str(payload["connectors"]["delivery_connector_name"])
    should_record_external_interop = payload["workspace"]["source"] in EXTERNAL_RUNTIME_SOURCES or bool(
        external_connector_name
    )
    should_record_orchestration = (
        payload["workspace"]["source"] in EXTERNAL_RUNTIME_SOURCES
        or bool(delivery_connector_name)
        or payload["request"]["resource_type"] == "template"
    )
    if payload["workspace"]["source"] in EXTERNAL_RUNTIME_SOURCES:
        orchestration_origin_kind = "external_request"
    elif payload["request"]["resource_type"] == "template":
        orchestration_origin_kind = "template"
    else:
        orchestration_origin_kind = "request"
    orchestration_origin_ref = (
        str(payload["request"]["target"] or "")
        or str(payload["request"]["action"] or "")
        or str(payload["workspace"]["request_id"])
    )
    return ExecutorContextContract(
        request_id=planner_contract.request_id,
        workspace_cwd=planner_contract.workspace_cwd,
        workspace_source=planner_contract.workspace_source,
        session_id=str(payload["workspace"]["session_id"]),
        action=planner_contract.action,
        resource_type=planner_contract.resource_type,
        flow_type=planner_contract.flow_type,
        target=planner_contract.target,
        execute_requested=bool(payload["request"]["execute_requested"]),
        effective_execute=planner_contract.execute,
        force=planner_contract.force,
        approve_risky=policy_contract.approve_risky,
        decision=str(payload["governance"]["decision"] or ""),
        requires_confirmation=policy_contract.requires_confirmation,
        approval_state=policy_contract.approval_state,
        approval_granted=policy_contract.approval_granted,
        external_connector_name=external_connector_name,
        receipt_connector_name=receipt_connector_name,
        delivery_connector_name=delivery_connector_name,
        bundle_name=str(payload["connectors"]["bundle_name"]),
        max_retry_attempts=int(payload["connectors"]["max_retry_attempts"]),
        should_record_external_interop=should_record_external_interop,
        should_record_orchestration=should_record_orchestration,
        orchestration_origin_kind=orchestration_origin_kind,
        orchestration_origin_ref=orchestration_origin_ref,
    )


def context_source(summary: object) -> str:
    return build_executor_context_contract(summary).workspace_source


def context_request_id(summary: object) -> str:
    return build_executor_context_contract(summary).request_id


def context_request_action(summary: object) -> str:
    return build_executor_context_contract(summary).action


def context_request_resource_type(summary: object) -> str:
    return build_executor_context_contract(summary).resource_type


def context_request_target(summary: object) -> str:
    return build_executor_context_contract(summary).target


def context_external_connector_name(summary: object) -> str:
    return build_executor_context_contract(summary).external_connector_name


def context_receipt_connector_name(summary: object) -> str:
    return build_executor_context_contract(summary).receipt_connector_name


def context_delivery_connector_name(summary: object) -> str:
    return build_executor_context_contract(summary).delivery_connector_name


def context_bundle_name(summary: object) -> str:
    return build_executor_context_contract(summary).bundle_name


def context_max_retry_attempts(summary: object) -> int:
    return build_executor_context_contract(summary).max_retry_attempts


def context_should_record_external_interop(summary: object) -> bool:
    return build_executor_context_contract(summary).should_record_external_interop


def context_should_record_orchestration(summary: object) -> bool:
    return build_executor_context_contract(summary).should_record_orchestration


def context_orchestration_origin_kind(summary: object) -> str:
    return build_executor_context_contract(summary).orchestration_origin_kind


def _string_metadata(metadata: object) -> Dict[str, str]:
    if not isinstance(metadata, dict):
        return {}
    normalized: Dict[str, str] = {}
    for key, value in metadata.items():
        if isinstance(key, str) and isinstance(value, str):
            normalized[key] = value
    return normalized


def _metadata_key_list(metadata: Dict[str, str]) -> List[str]:
    return sorted(metadata.keys())


def _connector_value(metadata: Dict[str, str], *keys: str) -> str:
    for key in keys:
        value = metadata.get(key)
        if value is not None and value.strip():
            return value.strip()
    return ""


def _parse_int(value: str, *, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_runtime_context(
    *,
    agent_input: object,
    request_id: str,
    structured_request: Optional[object],
    policy: Optional[object],
    execute_requested: bool,
    effective_execute: Optional[bool],
    force: bool,
    approve_risky: bool,
) -> AgentRuntimeContext:
    metadata = _string_metadata(getattr(agent_input, "metadata", {}))
    collaboration_payload = {}
    if policy is not None:
        confirmation = getattr(policy, "confirmation", None)
        if isinstance(confirmation, dict):
            collaboration = confirmation.get("collaboration", {})
            if isinstance(collaboration, dict):
                collaboration_payload = collaboration

    permissions = collaboration_payload.get("permissions", {})
    permissions_payload = permissions if isinstance(permissions, dict) else {}
    responsibility = collaboration_payload.get("responsibility", {})
    responsibility_payload = responsibility if isinstance(responsibility, dict) else {}
    handoff = collaboration_payload.get("handoff", {})
    handoff_payload = handoff if isinstance(handoff, dict) else {}
    sharing = collaboration_payload.get("sharing", {})
    sharing_payload = sharing if isinstance(sharing, dict) else {}
    action = str(getattr(structured_request, "action", "") or "")
    resource_type = str(getattr(structured_request, "resource_type", "") or "")
    target = str(getattr(structured_request, "target", "") or "")
    memory_bootstrap = build_memory_bootstrap_summary(
        cwd=str(getattr(agent_input, "cwd", "")),
        source=str(getattr(agent_input, "source", "")),
        action=action,
        resource_type=resource_type,
        target=target,
        connector_name=_connector_value(
            metadata,
            "connector_name",
            "connector",
            "external_connector",
        ),
        rule_name=(target if resource_type == "rule" else ""),
        template_name=(target if resource_type == "template" else ""),
        task_id=(target if resource_type == "task" else ""),
        run_id=(target if resource_type == "orchestration" else ""),
    )
    planner_hints = build_planner_hint_summary(memory_bootstrap)
    policy_signals = build_policy_signal_summary(memory_bootstrap, planner_hints)
    pre_execution_context = build_pre_execution_context_summary(
        memory_bootstrap=memory_bootstrap,
        planner_hints=planner_hints,
        policy_signals=policy_signals,
    )

    return AgentRuntimeContext(
        workspace=WorkspaceContext(
            cwd=str(getattr(agent_input, "cwd", "")),
            source=str(getattr(agent_input, "source", "")),
            session_id=str(getattr(agent_input, "session_id", "")),
            request_id=request_id,
        ),
        request=RequestContext(
            action=getattr(structured_request, "action", None),
            resource_type=getattr(structured_request, "resource_type", None),
            flow_type=getattr(structured_request, "flow_type", None),
            target=getattr(structured_request, "target", None),
            execute_requested=execute_requested,
            effective_execute=effective_execute,
            force=force,
            approve_risky=approve_risky,
        ),
        connectors=ConnectorContext(
            external_connector_name=_connector_value(
                metadata,
                "connector_name",
                "connector",
                "external_connector",
            ),
            receipt_connector_name=_connector_value(metadata, "callback_connector"),
            delivery_connector_name=_connector_value(
                metadata,
                "delivery_connector",
                "export_connector",
                "share_connector",
            ),
            bundle_name=_connector_value(metadata, "bundle_name"),
            max_retry_attempts=_parse_int(metadata.get("max_retry_attempts", "2"), default=2),
            metadata_keys=_metadata_key_list(metadata),
        ),
        governance=GovernanceContext(
            decision=getattr(policy, "decision", None),
            policy_profile=str(getattr(policy, "policy_profile", "balanced")),
            effective_risk_level=str(getattr(policy, "effective_risk_level", "low")),
            requires_confirmation=bool(getattr(policy, "requires_confirmation", False)),
            approval_granted=bool(
                policy is not None
                and getattr(policy, "decision", None) == "allow"
                and getattr(policy, "requires_confirmation", False)
                and approve_risky
            ),
            protected_path_hits=list(getattr(policy, "protected_path_hits", []) or []),
        ),
        collaboration=CollaborationContext(
            workspace_scope=str(collaboration_payload.get("workspace_scope", "current_workspace")),
            view_roles=list(permissions_payload.get("view_roles", []) or []),
            edit_roles=list(permissions_payload.get("edit_roles", []) or []),
            confirm_roles=list(permissions_payload.get("confirm_roles", []) or []),
            recover_roles=list(permissions_payload.get("recover_roles", []) or []),
            action_owner_role=str(responsibility_payload.get("action_owner_role", "")),
            approval_owner_role=str(responsibility_payload.get("approval_owner_role", "")),
            recovery_owner_role=str(responsibility_payload.get("recovery_owner_role", "")),
            queue=str(handoff_payload.get("queue", "")),
            required_action=str(handoff_payload.get("required_action", "")),
            assignee_role=str(handoff_payload.get("assignee_role", "")),
            primary_channel=str(handoff_payload.get("primary_channel", "")),
            sharing_scope=str(sharing_payload.get("scope", "")),
        ),
        memory=MemoryBootstrapContext(
            status=str(memory_bootstrap.get("status", "empty")),
            item_count=int(memory_bootstrap.get("item_count", 0)),
            anchors=_dict_value(memory_bootstrap.get("anchors")),
            items=[
                MemoryBootstrapRecord(**_normalize_memory_bootstrap_record(item))
                for item in memory_bootstrap.get("items", [])
                if isinstance(item, dict)
            ],
        ),
        planner_hints=PlannerHintContext(
            status=str(planner_hints.get("status", "empty")),
            recent_similar_request_count=int(planner_hints.get("recent_similar_request_count", 0)),
            recent_related_task=_dict_value(planner_hints.get("recent_related_task")),
            recent_orchestration_delivery=_dict_value(planner_hints.get("recent_orchestration_delivery")),
            recent_rule_usage=_dict_value(planner_hints.get("recent_rule_usage")),
            recent_template_usage=_dict_value(planner_hints.get("recent_template_usage")),
            reference_memory_ids=_normalize_string_list(planner_hints.get("reference_memory_ids")),
            warnings=_normalize_string_list(planner_hints.get("warnings")),
        ),
        policy_signals=PolicySignalContext(
            status=str(policy_signals.get("status", "empty")),
            recent_failure_count=int(policy_signals.get("recent_failure_count", 0)),
            recent_blocked_count=int(policy_signals.get("recent_blocked_count", 0)),
            recent_compensation_count=int(policy_signals.get("recent_compensation_count", 0)),
            recent_confirmation_required_count=int(
                policy_signals.get("recent_confirmation_required_count", 0)
            ),
            recent_delivery_instability_count=int(
                policy_signals.get("recent_delivery_instability_count", 0)
            ),
            repeated_target_operation_count=int(
                policy_signals.get("repeated_target_operation_count", 0)
            ),
            reference_memory_ids=_normalize_string_list(policy_signals.get("reference_memory_ids")),
            warnings=_normalize_string_list(policy_signals.get("warnings")),
        ),
        pre_execution_context=_normalize_pre_execution_context(pre_execution_context),
    )
