import json
from dataclasses import asdict, dataclass, field
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from folder_core.operations import (
    JOURNAL_FILE_NAME,
    RUNTIME_DIR_NAME,
    OperationResult,
    list_recent_tasks,
    load_task_runtime,
    resolve_base,
    show_task_detail,
    task_journal_entries,
)

from .errors import AgentError
from .governance import GovernanceConfig, load_governance_config
from .context_layer import (
    build_command_templates,
    build_interaction_affordances,
    build_follow_up_references,
    build_post_execution_memory_summary,
    build_shell_primary_result,
    build_session_continuity,
    build_shell_handoff_contract,
    build_user_response_context,
    normalize_command_templates,
    normalize_interaction_affordances,
    normalize_user_response_render_mode,
    normalize_follow_up_references,
    normalize_session_continuity,
    normalize_shell_handoff_contract,
    normalize_shell_primary_result,
    normalize_user_response_context,
    render_user_response_context,
    read_request_log_context_summary,
    read_task_detail_context_summary,
    read_task_runtime_context_summary,
)
from .memory_layer import build_memory_lineage, safe_record_request_memory, stitch_memory_lineage
from .model_adapter import summarize_model_error_text
from .model_config import ModelConfigError, RoleRuntimeConfig, load_runtime_model_config


REQUEST_LOG_FILE_NAME = "request_log.jsonl"
SENSITIVE_FILTER_KEYS = {
    "name_contains",
    "suffix",
    "name_prefix",
    "name_equals",
    "name_glob",
    "name_regex",
    "path_contains",
    "path_glob",
    "path_regex",
    "content_contains",
}


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def generate_request_id() -> str:
    return uuid4().hex


@dataclass(frozen=True)
class TraceEvent:
    at: str
    stage: str
    status: str
    message: str
    data: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RequestTrace:
    request_id: str
    events: List[TraceEvent] = field(default_factory=list)

    def add(self, stage: str, status: str, message: str, **data: Any) -> None:
        self.events.append(
            TraceEvent(
                at=_timestamp(),
                stage=stage,
                status=status,
                message=message,
                data={key: value for key, value in data.items() if value is not None},
            )
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "events": [event.to_dict() for event in self.events],
        }


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _request_log_path(base: Path) -> Path:
    return _runtime_dir(base) / REQUEST_LOG_FILE_NAME


def _sanitize_content(value: Optional[str]) -> Optional[Dict[str, Any]]:
    if value is None:
        return None
    return {
        "present": True,
        "length": len(value),
    }


def _sanitize_filter_value(key: str, value: Any) -> Any:
    if key in SENSITIVE_FILTER_KEYS:
        return _sanitize_content(str(value)) if value is not None else None
    return value


def _sanitize_filters(filters: Any) -> Any:
    if not isinstance(filters, dict):
        return filters
    return {
        str(key): _sanitize_filter_value(str(key), value)
        for key, value in filters.items()
    }


def _sanitize_preview_targets(value: Any) -> Dict[str, Any]:
    if not isinstance(value, list):
        return {"count": 0}
    return {"count": len(value)}


def _sanitize_search_metadata(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    sanitized = dict(value)
    matches = sanitized.get("matches")
    if isinstance(matches, list):
        sanitized["matches"] = {"count": len(matches)}
    if "filters" in sanitized:
        sanitized["filters"] = _sanitize_filters(sanitized.get("filters"))
    return sanitized


def _sanitize_summary_text(value: Any) -> Any:
    if not isinstance(value, str) or not value:
        return value
    return f"redacted_summary(length={len(value)})"


def _sanitize_confirmation_payload(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    sanitized = dict(value)
    impact_preview = sanitized.get("impact_preview")
    if isinstance(impact_preview, dict):
        redacted_preview = dict(impact_preview)
        if "preview_targets" in redacted_preview:
            redacted_preview["preview_targets"] = _sanitize_preview_targets(
                redacted_preview.get("preview_targets")
            )
        sanitized["impact_preview"] = redacted_preview
    if "pre_execution_context" in sanitized:
        sanitized["pre_execution_context"] = summarize_pre_execution_context_payload(
            sanitized.get("pre_execution_context")
        )
    governance_attention = sanitized.get("governance_attention")
    if isinstance(governance_attention, dict) and "pre_execution_context" in governance_attention:
        redacted_attention = dict(governance_attention)
        redacted_attention["pre_execution_context"] = summarize_pre_execution_context_payload(
            redacted_attention.get("pre_execution_context")
        )
        sanitized["governance_attention"] = redacted_attention
    return sanitized


def sanitize_structured_request_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    sanitized = dict(payload)
    sanitized["content"] = _sanitize_content(payload.get("content"))
    sanitized["filters"] = _sanitize_filters(payload.get("filters"))
    return sanitized


def _is_safe_model_observability_text(value: str) -> bool:
    if "redacted_message(" in value:
        return True
    if value in {"model_adapter_unconfigured", "model_returned_unknown_action"}:
        return True
    return value.startswith(
        (
            "missing_required_field:",
            "unsupported_combination:",
            "schema_mismatch:",
            "invalid_structured_payload:",
        )
    )


def _sanitize_model_observability_text(
    value: Optional[str],
    *,
    code: Optional[str],
    stage: str,
) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return value
    if _is_safe_model_observability_text(value):
        return value
    return summarize_model_error_text(value, code=code, stage=stage)


def _sanitize_model_attempt(attempt: Dict[str, Any], *, stage: str) -> Dict[str, Any]:
    sanitized = dict(attempt)
    status = sanitized.get("status")
    error_code = sanitized.get("error_code")
    if status == "failed":
        sanitized["detail"] = _sanitize_model_observability_text(
            sanitized.get("detail"),
            code=str(error_code) if isinstance(error_code, str) and error_code else None,
            stage=stage,
        )
    return sanitized


def _sanitize_understanding_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    sanitized = dict(payload)
    sanitized["fallback_reason"] = _sanitize_model_observability_text(
        sanitized.get("fallback_reason"),
        code="adapter_error",
        stage="understanding",
    )
    attempts = sanitized.get("attempts")
    if isinstance(attempts, list):
        sanitized["attempts"] = [_sanitize_model_attempt(attempt, stage="understanding") for attempt in attempts if isinstance(attempt, dict)]
    return sanitized


def _sanitize_model_error_dict(payload: Optional[Dict[str, Any]], *, stage: str) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    sanitized = dict(payload)
    code = sanitized.get("code")
    code_value = str(code) if isinstance(code, str) and code else None
    sanitized["message"] = _sanitize_model_observability_text(
        sanitized.get("message"),
        code=code_value,
        stage=stage,
    )
    return sanitized


def _sanitize_planning_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    sanitized = dict(payload)
    attempts = sanitized.get("attempts")
    if isinstance(attempts, list):
        sanitized["attempts"] = [_sanitize_model_attempt(attempt, stage="planner") for attempt in attempts if isinstance(attempt, dict)]
    sanitized["error"] = _sanitize_model_error_dict(sanitized.get("error"), stage="planner")
    sanitized["planner_hints"] = summarize_planner_hints_payload(sanitized.get("planner_hints"))
    sanitized["hint_usage"] = _sanitize_runtime_value(sanitized.get("hint_usage"), field_name="hint_usage")
    return sanitized


def _sanitize_agent_error_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    sanitized = dict(payload)
    if sanitized.get("category") == "model_failure":
        sanitized["message"] = _sanitize_model_observability_text(
            sanitized.get("message"),
            code=str(sanitized.get("code", "model_failure")),
            stage=str(sanitized.get("stage", "model")),
        )
    return sanitized


def _sanitize_runtime_value(value: Any, *, field_name: Optional[str] = None) -> Any:
    if field_name == "content":
        return _sanitize_content(value) if isinstance(value, str) else None
    if field_name == "filters":
        return _sanitize_filters(value)
    if field_name in {"preview_targets", "target_list", "batch_targets", "files", "folders", "matches"}:
        return _sanitize_preview_targets(value)
    if field_name == "source_filters":
        return _sanitize_filters(value)
    if field_name == "search_metadata":
        return _sanitize_search_metadata(value)
    if field_name == "summary":
        return _sanitize_summary_text(value)
    if field_name == "confirmation":
        return _sanitize_confirmation_payload(value)
    if isinstance(value, dict):
        return {
            key: _sanitize_runtime_value(item, field_name=key)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_runtime_value(item) for item in value]
    return value


def _sanitize_task_runtime_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    return {
        key: _sanitize_runtime_value(value, field_name=key)
        for key, value in payload.items()
    }


def _sanitize_task_detail_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    return {
        key: _sanitize_runtime_value(value, field_name=key)
        for key, value in payload.items()
    }


def _sanitize_debug_snapshot_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    return {
        key: _sanitize_runtime_value(value, field_name=key)
        for key, value in payload.items()
    }


def sanitize_memory_record_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    sanitized = dict(payload)
    if "structured_request" in sanitized:
        sanitized["structured_request"] = sanitize_structured_request_payload(sanitized.get("structured_request"))
    if "plan_summary" in sanitized:
        sanitized["plan_summary"] = summarize_plan_payload(sanitized.get("plan_summary"))
    if "policy_summary" in sanitized:
        sanitized["policy_summary"] = summarize_policy_payload(sanitized.get("policy_summary"))
    if "execution_summary" in sanitized:
        sanitized["execution_summary"] = summarize_execution_payload(sanitized.get("execution_summary"))
        execution_summary = sanitized.get("execution_summary")
        if isinstance(execution_summary, dict):
            execution_summary = dict(execution_summary)
            execution_summary["message"] = _sanitize_summary_text(execution_summary.get("message"))
            sanitized["execution_summary"] = execution_summary
    for key in ("delivery_summary", "receipt_summary", "compensation_summary", "retry_summary", "linkage", "input_summary", "origin"):
        if key in sanitized:
            sanitized[key] = _sanitize_runtime_value(sanitized.get(key), field_name=key)
    return {
        key: _sanitize_runtime_value(value, field_name=key)
        for key, value in sanitized.items()
    }


def sanitize_memory_lineage_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    records = payload.get("records", [])
    sanitized_records: List[Dict[str, Any]] = []
    if isinstance(records, list):
        for record in records:
            if not isinstance(record, dict):
                continue
            sanitized_records.append(
                {
                    "memory_id": record.get("memory_id"),
                    "memory_type": record.get("memory_type"),
                    "created_at": record.get("created_at"),
                    "updated_at": record.get("updated_at"),
                    "lineage": _sanitize_runtime_value(record.get("lineage"), field_name="lineage"),
                    "context_summary": _sanitize_runtime_value(record.get("context_summary"), field_name="context_summary"),
                    "payload": sanitize_memory_record_payload(record.get("payload")),
                }
            )
    related_records = payload.get("related_records", [])
    sanitized_related_records: List[Dict[str, Any]] = []
    if isinstance(related_records, list):
        sanitized_related_records = summarize_memory_records(related_records, limit=len(related_records))
    return {
        "anchor": _sanitize_runtime_value(payload.get("anchor"), field_name="anchor"),
        "seed_memory_id": _sanitize_runtime_value(payload.get("seed_memory_id"), field_name="seed_memory_id"),
        "records": sanitized_records,
        "related_records": sanitized_related_records,
        "by_type": _sanitize_runtime_value(payload.get("counts", {}).get("by_type", {}), field_name="by_type"),
        "counts": _sanitize_runtime_value(payload.get("counts"), field_name="counts"),
        "related_counts": _sanitize_runtime_value(payload.get("related_counts"), field_name="related_counts"),
    }


def summarize_memory_records(records: List[Dict[str, Any]], *, limit: int = 10) -> List[Dict[str, Any]]:
    summarized: List[Dict[str, Any]] = []
    for record in records[: max(limit, 0)]:
        if not isinstance(record, dict):
            continue
        summarized.append(
            {
                "memory_id": record.get("memory_id"),
                "memory_type": record.get("memory_type"),
                "created_at": record.get("created_at"),
                "updated_at": record.get("updated_at"),
                "lineage": _sanitize_runtime_value(record.get("lineage"), field_name="lineage"),
                "context_summary": _sanitize_runtime_value(record.get("context_summary"), field_name="context_summary"),
                "payload": sanitize_memory_record_payload(record.get("payload")),
            }
        )
    return summarized


def _compact_memory_lineage(lineage: Any) -> Dict[str, Any]:
    if not isinstance(lineage, dict):
        return {
            "relation_type": "",
            "request_id": "",
            "task_id": "",
            "run_id": "",
            "source_task_id": "",
            "parent_memory_id": "",
            "related_memory_ids": [],
        }
    related_memory_ids = lineage.get("related_memory_ids", [])
    if not isinstance(related_memory_ids, list):
        related_memory_ids = []
    return {
        "relation_type": str(lineage.get("relation_type", "") or ""),
        "request_id": str(lineage.get("request_id", "") or ""),
        "task_id": str(lineage.get("task_id", "") or ""),
        "run_id": str(lineage.get("run_id", "") or ""),
        "source_task_id": str(lineage.get("source_task_id", "") or ""),
        "parent_memory_id": str(lineage.get("parent_memory_id", "") or ""),
        "related_memory_ids": [str(item) for item in related_memory_ids if isinstance(item, str) and item],
    }


def compact_memory_record_summary(record: Dict[str, Any]) -> Dict[str, Any]:
    lineage = _compact_memory_lineage(record.get("lineage"))
    payload = sanitize_memory_record_payload(record.get("payload"))
    payload_dict = payload if isinstance(payload, dict) else {}
    execution_summary = payload_dict.get("execution_summary", {})
    execution_dict = execution_summary if isinstance(execution_summary, dict) else {}
    input_summary = payload_dict.get("input_summary", {})
    input_dict = input_summary if isinstance(input_summary, dict) else {}
    structured_request = payload_dict.get("structured_request", {})
    structured_request_dict = structured_request if isinstance(structured_request, dict) else {}
    target = (
        structured_request_dict.get("target")
        or payload_dict.get("target")
        or input_dict.get("target")
        or ""
    )
    return {
        "memory_id": record.get("memory_id"),
        "memory_type": record.get("memory_type"),
        "created_at": record.get("created_at"),
        "updated_at": record.get("updated_at"),
        "relation": lineage,
        "status": (
            execution_dict.get("status")
            or payload_dict.get("status")
            or payload_dict.get("receipt_status")
            or ""
        ),
        "outcome": (
            execution_dict.get("outcome")
            or payload_dict.get("execution_status")
            or payload_dict.get("status")
            or ""
        ),
        "action": (
            structured_request_dict.get("action")
            or payload_dict.get("action")
            or ""
        ),
        "resource_type": (
            structured_request_dict.get("resource_type")
            or payload_dict.get("resource_type")
            or ""
        ),
        "target": target,
        "connector_name": (
            payload_dict.get("connector_name")
            or payload_dict.get("delivery_summary", {}).get("connector_name")
            if isinstance(payload_dict.get("delivery_summary"), dict)
            else payload_dict.get("connector_name")
        ),
        "rule_name": payload_dict.get("rule_name") or "",
        "template_name": payload_dict.get("template_name") or "",
    }


def build_compact_memory_view(
    base: Path,
    *,
    memory_id: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    limit: int = 8,
) -> Dict[str, Any]:
    lineage = sanitize_memory_lineage_payload(
        build_memory_lineage(
            base,
            memory_id=memory_id,
            request_id=request_id,
            task_id=task_id,
            run_id=run_id,
            limit=max(limit, 1),
        )
    ) or {}
    records = lineage.get("records", [])
    related_records = lineage.get("related_records", [])
    records_list = records if isinstance(records, list) else []
    related_list = related_records if isinstance(related_records, list) else []
    return {
        "status": "ready" if records_list or related_list else "empty",
        "anchor": lineage.get("anchor", {}),
        "seed_memory_id": lineage.get("seed_memory_id", ""),
        "counts": lineage.get("counts", {"total": 0, "by_type": {}}),
        "related_counts": lineage.get("related_counts", {"total": 0, "by_type": {}}),
        "items": [compact_memory_record_summary(record) for record in records_list[: max(limit, 0)]],
        "recent_related": [compact_memory_record_summary(record) for record in related_list[: max(limit, 0)]],
    }


def _task_request_log_record(base: Path, task_id: str) -> Optional[Dict[str, Any]]:
    for record in reversed(read_request_log(base)):
        execution_summary = record.get("execution_summary", {})
        task_ids = execution_summary.get("task_ids", [])
        if isinstance(task_ids, list) and task_id in task_ids:
            return record
    return None


def _build_task_execution_summary(
    *,
    task_id: str,
    task_detail: Optional[Dict[str, Any]],
    runtime_record: Optional[Any],
    journal_entries: List[Any],
    request_record: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    summary = {}
    if isinstance(request_record, dict):
        request_execution_summary = request_record.get("execution_summary", {})
        if isinstance(request_execution_summary, dict):
            summary.update(request_execution_summary)

    if isinstance(task_detail, dict):
        if task_detail.get("status") is not None:
            summary["status"] = task_detail.get("status")
        if task_detail.get("summary") is not None:
            summary["summary"] = task_detail.get("summary")
        if task_detail.get("item_count") is not None:
            summary["item_count"] = task_detail.get("item_count")
        if task_detail.get("undoable") is not None:
            summary["undoable"] = task_detail.get("undoable")

    if runtime_record is not None:
        summary.setdefault("message", runtime_record.message)
        summary.setdefault("step_count", runtime_record.total_steps)
    elif journal_entries:
        summary.setdefault("message", f"Loaded diagnostics for task {task_id}.")
        summary.setdefault("step_count", len(journal_entries))
    else:
        summary.setdefault("message", f"Loaded diagnostics for task {task_id}.")
        summary.setdefault("step_count", 0)

    summary["task_ids"] = [task_id]
    return summary


def summarize_plan_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    steps = payload.get("steps", [])
    max_batch_size = int(payload.get("max_batch_size", 0) or 0)
    preview_target_count = int(payload.get("preview_target_count", 0) or 0)
    step_count = int(payload.get("step_count", 0) or 0)
    if isinstance(steps, list):
        step_count = len(steps)
        for step in steps:
            if not isinstance(step, dict):
                continue
            arguments = step.get("arguments", {})
            target_list = arguments.get("target_list", [])
            if isinstance(target_list, list):
                max_batch_size = max(max_batch_size, len(target_list))
            preview_targets = arguments.get("preview_targets", [])
            if isinstance(preview_targets, list):
                preview_target_count = max(preview_target_count, len(preview_targets))
            preview_target_count = max(
                preview_target_count,
                int(arguments.get("preview_target_count", 0) or 0),
            )
    return {
        "planner_source": payload.get("planner_source"),
        "action": payload.get("action"),
        "resource_type": payload.get("resource_type"),
        "flow_type": payload.get("flow_type"),
        "step_count": step_count,
        "risk_level": payload.get("risk_level"),
        "requires_confirmation": payload.get("requires_confirmation"),
        "max_batch_size": max_batch_size,
        "preview_target_count": preview_target_count,
        "planner_hints": summarize_planner_hints_payload(payload.get("planner_hints")),
        "summary": _sanitize_summary_text(payload.get("summary")),
    }


def summarize_policy_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    return {
        "decision": payload.get("decision"),
        "reasons": list(payload.get("reasons", [])),
        "effective_risk_level": payload.get("effective_risk_level"),
        "policy_profile": payload.get("policy_profile"),
        "protected_path_hits": list(payload.get("protected_path_hits", [])),
        "budget_usage": dict(payload.get("budget_usage", {})),
        "confirmation": _sanitize_confirmation_payload(payload.get("confirmation", {})),
        "policy_signals": _sanitize_runtime_value(payload.get("policy_signals"), field_name="policy_signals"),
        "signal_usage": _sanitize_runtime_value(payload.get("signal_usage"), field_name="signal_usage"),
    }


def summarize_planner_hints_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    warnings = payload.get("warnings", [])
    references = payload.get("reference_memory_ids", [])
    return {
        "status": payload.get("status"),
        "recent_similar_request_count": payload.get("recent_similar_request_count", 0),
        "recent_related_task": _sanitize_runtime_value(payload.get("recent_related_task"), field_name="recent_related_task"),
        "recent_orchestration_delivery": _sanitize_runtime_value(
            payload.get("recent_orchestration_delivery"),
            field_name="recent_orchestration_delivery",
        ),
        "recent_rule_usage": _sanitize_runtime_value(payload.get("recent_rule_usage"), field_name="recent_rule_usage"),
        "recent_template_usage": _sanitize_runtime_value(
            payload.get("recent_template_usage"),
            field_name="recent_template_usage",
        ),
        "reference_memory_ids": list(references) if isinstance(references, list) else [],
        "warnings": list(warnings) if isinstance(warnings, list) else [],
    }


def summarize_pre_execution_context_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    return {
        "status": payload.get("status"),
        "recent_similar_requests": _sanitize_runtime_value(
            payload.get("recent_similar_requests"),
            field_name="recent_similar_requests",
        ),
        "recent_related_history": _sanitize_runtime_value(
            payload.get("recent_related_history"),
            field_name="recent_related_history",
        ),
        "recent_repeated_operations": _sanitize_runtime_value(
            payload.get("recent_repeated_operations"),
            field_name="recent_repeated_operations",
        ),
        "recent_orchestration_history": _sanitize_runtime_value(
            payload.get("recent_orchestration_history"),
            field_name="recent_orchestration_history",
        ),
        "reference_memory_ids": list(payload.get("reference_memory_ids", []))
        if isinstance(payload.get("reference_memory_ids"), list)
        else [],
        "warnings": list(payload.get("warnings", []))
        if isinstance(payload.get("warnings"), list)
        else [],
    }


def summarize_post_execution_memory_summary_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not isinstance(payload, dict):
        return payload
    return {
        "status": payload.get("status"),
        "recent_similar_completed_actions": _sanitize_runtime_value(
            payload.get("recent_similar_completed_actions"),
            field_name="recent_similar_completed_actions",
        ),
        "recent_target_failures": _sanitize_runtime_value(
            payload.get("recent_target_failures"),
            field_name="recent_target_failures",
        ),
        "recent_lineage": _sanitize_runtime_value(
            payload.get("recent_lineage"),
            field_name="recent_lineage",
        ),
        "recent_orchestration_or_delivery": _sanitize_runtime_value(
            payload.get("recent_orchestration_or_delivery"),
            field_name="recent_orchestration_or_delivery",
        ),
        "reference_memory_ids": list(payload.get("reference_memory_ids", []))
        if isinstance(payload.get("reference_memory_ids"), list)
        else [],
        "warnings": list(payload.get("warnings", []))
        if isinstance(payload.get("warnings"), list)
        else [],
    }


def summarize_follow_up_references_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_follow_up_references(payload)
    return {
        "status": normalized.get("status"),
        "related_task_id": normalized.get("related_task_id"),
        "undo_candidate_task_id": normalized.get("undo_candidate_task_id"),
        "redo_candidate_task_id": normalized.get("redo_candidate_task_id"),
        "replay_candidate_task_id": normalized.get("replay_candidate_task_id"),
        "related_orchestration_run_id": normalized.get("related_orchestration_run_id"),
        "related_recovery_entry": _sanitize_runtime_value(
            normalized.get("related_recovery_entry"),
            field_name="related_recovery_entry",
        ),
        "related_governance_review_ref": _sanitize_runtime_value(
            normalized.get("related_governance_review_ref"),
            field_name="related_governance_review_ref",
        ),
        "recent_similar_request_ref": _sanitize_runtime_value(
            normalized.get("recent_similar_request_ref"),
            field_name="recent_similar_request_ref",
        ),
        "history_reference": _sanitize_runtime_value(
            normalized.get("history_reference"),
            field_name="history_reference",
        ),
        "reference_memory_ids": list(normalized.get("reference_memory_ids", []))
        if isinstance(normalized.get("reference_memory_ids"), list)
        else [],
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def summarize_interaction_affordances_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_interaction_affordances(payload)
    items = normalized.get("items")
    compact_items: List[Dict[str, Any]] = []
    if isinstance(items, list):
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            compact_items.append(
                {
                    "affordance_type": item.get("affordance_type"),
                    "label": item.get("label"),
                    "target_id": item.get("target_id"),
                    "reason": item.get("reason"),
                    "recommended_mode": item.get("recommended_mode"),
                    "safe_to_preview": bool(item.get("safe_to_preview")),
                    "requires_explicit_confirmation": bool(
                        item.get("requires_explicit_confirmation")
                    ),
                }
            )
    return {
        "status": normalized.get("status"),
        "items": compact_items,
        "reference_memory_ids": list(normalized.get("reference_memory_ids", []))
        if isinstance(normalized.get("reference_memory_ids"), list)
        else [],
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def summarize_command_templates_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_command_templates(payload)
    items = normalized.get("items")
    compact_items: List[Dict[str, Any]] = []
    if isinstance(items, list):
        for item in items[:10]:
            if not isinstance(item, dict):
                continue
            compact_items.append(
                {
                    "template_type": item.get("template_type"),
                    "label": item.get("label"),
                    "command_text": item.get("command_text"),
                    "natural_language_form": item.get("natural_language_form"),
                    "target_id": item.get("target_id"),
                    "requires_confirmation": bool(item.get("requires_confirmation")),
                    "safe_preview_first": bool(item.get("safe_preview_first")),
                    "reason": item.get("reason"),
                }
            )
    return {
        "status": normalized.get("status"),
        "items": compact_items,
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def summarize_session_continuity_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_session_continuity(payload)
    carry_templates = normalized.get("carry_forward_command_templates")
    carry_templates_dict = carry_templates if isinstance(carry_templates, dict) else {}
    compact_templates: List[Dict[str, Any]] = []
    if isinstance(carry_templates_dict.get("items"), list):
        for item in carry_templates_dict.get("items", [])[:6]:
            if not isinstance(item, dict):
                continue
            compact_templates.append(
                {
                    "template_type": item.get("template_type"),
                    "label": item.get("label"),
                    "command_text": item.get("command_text"),
                    "target_id": item.get("target_id"),
                    "reason": item.get("reason"),
                }
            )
    return {
        "status": normalized.get("status"),
        "focus": _sanitize_runtime_value(normalized.get("focus"), field_name="session_continuity_focus"),
        "carry_forward_references": _sanitize_runtime_value(
            normalized.get("carry_forward_references"),
            field_name="session_continuity_references",
        ),
        "carry_forward_command_templates": {
            "status": carry_templates_dict.get("status"),
            "count": carry_templates_dict.get("count"),
            "items": compact_templates,
        },
        "active_handoff": _sanitize_runtime_value(
            normalized.get("active_handoff"),
            field_name="session_continuity_handoff",
        ),
        "recent_focus": _sanitize_runtime_value(
            normalized.get("recent_focus"),
            field_name="session_continuity_recent_focus",
        ),
        "reference_memory_ids": list(normalized.get("reference_memory_ids", []))
        if isinstance(normalized.get("reference_memory_ids"), list)
        else [],
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def summarize_user_response_context_payload(
    payload: Optional[Dict[str, Any]],
    *,
    mode: str = "detailed",
) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = render_user_response_context(
        payload,
        mode=normalize_user_response_render_mode(mode),
    )
    next_payload = normalized.get("what_you_can_check_next")
    next_dict = next_payload if isinstance(next_payload, dict) else {}
    return {
        "status": normalized.get("status"),
        "mode": normalized.get("mode"),
        "rendering": _sanitize_runtime_value(
            normalized.get("rendering"),
            field_name="user_response_rendering",
        ),
        "why_this_request_matters": _sanitize_runtime_value(
            normalized.get("why_this_request_matters"),
            field_name="why_this_request_matters",
        ),
        "what_to_watch": _sanitize_runtime_value(
            normalized.get("what_to_watch"),
            field_name="what_to_watch",
        ),
        "what_happened": _sanitize_runtime_value(
            normalized.get("what_happened"),
            field_name="what_happened",
        ),
        "what_you_can_check_next": {
            "follow_up_references": summarize_follow_up_references_payload(
                next_dict.get("follow_up_references")
            ),
            "reference_memory_ids": list(next_dict.get("reference_memory_ids", []))
            if isinstance(next_dict.get("reference_memory_ids"), list)
            else [],
            "warnings": list(next_dict.get("warnings", []))
            if isinstance(next_dict.get("warnings"), list)
            else [],
            "_meta": _sanitize_runtime_value(
                next_dict.get("_meta"),
                field_name="user_response_section_meta",
            ),
        },
        "reference_memory_ids": list(normalized.get("reference_memory_ids", []))
        if isinstance(normalized.get("reference_memory_ids"), list)
        else [],
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def summarize_shell_primary_result_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_shell_primary_result(payload)
    return {
        "status": normalized.get("status"),
        "outcome": normalized.get("outcome"),
        "message": _sanitize_runtime_value(
            normalized.get("message"),
            field_name="shell_primary_result_message",
        ),
        "action": normalized.get("action"),
        "resource_type": normalized.get("resource_type"),
        "target": normalized.get("target"),
        "task_id": normalized.get("task_id"),
        "run_id": normalized.get("run_id"),
    }


def summarize_shell_handoff_contract_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    normalized = normalize_shell_handoff_contract(payload)
    return {
        "status": normalized.get("status"),
        "contract_version": normalized.get("contract_version"),
        "mode": normalized.get("mode"),
        "required_fields": list(normalized.get("required_fields", []))
        if isinstance(normalized.get("required_fields"), list)
        else [],
        "primary_result": summarize_shell_primary_result_payload(
            normalized.get("primary_result")
        ),
        "user_response_context": summarize_user_response_context_payload(
            normalized.get("user_response_context"),
            mode="handoff",
        ),
        "interaction_affordances": summarize_interaction_affordances_payload(
            normalized.get("interaction_affordances")
        ),
        "command_templates": summarize_command_templates_payload(
            normalized.get("command_templates")
        ),
        "session_continuity": summarize_session_continuity_payload(
            normalized.get("session_continuity")
        ),
        "warnings": list(normalized.get("warnings", []))
        if isinstance(normalized.get("warnings"), list)
        else [],
    }


def _execution_outcome(status: Optional[str]) -> str:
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
    return "unknown"


def summarize_execution_payload(payload: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if payload is None:
        return None
    result = payload.get("result", {})
    step_results = payload.get("step_results", [])
    task_ids: List[str] = []
    if isinstance(result, dict):
        task_id = result.get("task_id")
        if isinstance(task_id, str) and task_id:
            task_ids.append(task_id)
    if isinstance(step_results, list):
        for step in step_results:
            if not isinstance(step, dict):
                continue
            step_result = step.get("result", {})
            if not isinstance(step_result, dict):
                continue
            task_id = step_result.get("task_id")
            if isinstance(task_id, str) and task_id and task_id not in task_ids:
                task_ids.append(task_id)
    return {
        "status": payload.get("status"),
        "outcome": _execution_outcome(str(payload.get("status")) if payload.get("status") is not None else None),
        "message": payload.get("message"),
        "step_count": len(step_results) if isinstance(step_results, list) else 0,
        "task_ids": task_ids,
    }


def _selection_summary(selection: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if selection is None:
        return None
    return {
        "role": selection.get("role"),
        "strategy": selection.get("strategy"),
        "selected_name": selection.get("selected_name"),
        "provider": selection.get("provider"),
        "model": selection.get("model"),
        "reason": selection.get("reason"),
        "policy": selection.get("policy"),
        "fallback_reason": selection.get("fallback_reason"),
        "registry_names": list(selection.get("registry_names", [])),
        "candidate_names": list(selection.get("candidate_names", [])),
    }


def _config_summary(config: Optional[Any]) -> Optional[Dict[str, Any]]:
    if config is None:
        return None
    return {
        "name": getattr(config, "name", None),
        "provider": getattr(config, "provider", None),
        "model": getattr(config, "model", None),
        "allowed_roles": list(getattr(config, "allowed_roles", ()) or ()),
        "request_style": getattr(config, "request_style", None),
        "structured_output_mode": getattr(getattr(config, "capability_profile", None), "structured_output_mode", None),
        "timeout": getattr(config, "timeout", None),
        "max_tokens": getattr(config, "max_tokens", None),
        "temperature": getattr(config, "temperature", None),
    }


def _runtime_role_summary(runtime: Optional[RoleRuntimeConfig]) -> Optional[Dict[str, Any]]:
    if runtime is None:
        return None
    return {
        "failure_policy": runtime.failure_policy,
        "degradation_target": runtime.degradation_target,
        "allows_model_fallback": runtime.allows_model_fallback,
        "selection_deterministic": runtime.selection_deterministic,
        "role_constraint": asdict(runtime.role_constraint) if runtime.role_constraint is not None else None,
        "selection": _selection_summary(asdict(runtime.selection)) if runtime.selection is not None else None,
        "primary_model": _config_summary(runtime.primary_model),
        "fallback_models": [_config_summary(config) for config in runtime.fallback_models],
        "candidate_models": [_config_summary(config) for config in runtime.candidate_models],
    }


def build_debug_snapshot(
    *,
    raw_text: str,
    structured_request: Optional[Dict[str, Any]],
    plan: Optional[Dict[str, Any]],
    policy: Optional[Dict[str, Any]],
    execution: Optional[Dict[str, Any]],
    error: Optional[AgentError],
) -> Dict[str, Any]:
    sanitized_request = sanitize_structured_request_payload(structured_request)
    return {
        "request_summary": {
            "text_length": len(raw_text),
            "word_count_estimate": len(raw_text.split()),
            "has_content_payload": bool(sanitized_request and sanitized_request.get("content")),
            "action": structured_request.get("action") if isinstance(structured_request, dict) else None,
            "resource_type": structured_request.get("resource_type") if isinstance(structured_request, dict) else None,
        },
        "structured_request": sanitized_request,
        "plan": summarize_plan_payload(plan),
        "policy": summarize_policy_payload(policy),
        "execution": summarize_execution_payload(execution),
        "error": error.to_dict() if error is not None else None,
    }


def append_request_log(base: Path, record: Dict[str, Any]) -> None:
    normalized_base = resolve_base(str(base))
    runtime_dir = _runtime_dir(normalized_base)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    log_path = _request_log_path(normalized_base)
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    safe_record_request_memory(normalized_base, record)


def read_request_log(base: Path) -> List[Dict[str, Any]]:
    normalized_base = resolve_base(str(base))
    log_path = _request_log_path(normalized_base)
    if not log_path.exists():
        return []
    records: List[Dict[str, Any]] = []
    try:
        lines = log_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            payload["context_summary"] = read_request_log_context_summary(payload)
            records.append(payload)
    return records


def build_health_report(base: Path, governance_config: Optional[GovernanceConfig] = None) -> OperationResult:
    normalized_base = resolve_base(str(base))
    governance_config = governance_config or load_governance_config()
    runtime_dir = _runtime_dir(normalized_base)
    journal_path = runtime_dir / JOURNAL_FILE_NAME
    request_log_path = _request_log_path(normalized_base)
    runtime_config = None

    try:
        runtime_config = load_runtime_model_config()
        if runtime_config.understanding_model is None and runtime_config.planner_model is None:
            model_status = "not_configured"
            model_message = "No runtime model configured."
        else:
            model_status = "ready"
            model_message = "Runtime model config is valid."
    except ModelConfigError as exc:
        model_status = "invalid"
        model_message = str(exc)

    journal_result = list_recent_tasks(normalized_base, limit=1, action="health")
    journal_status = "ready" if journal_result.success else "invalid"
    governance_status = "ready"
    try:
        governance_payload = governance_config.to_dict()
    except Exception as exc:  # pragma: no cover - defensive
        governance_status = "invalid"
        governance_payload = {"message": str(exc)}

    runtime_status = "ready" if runtime_dir.exists() or normalized_base.exists() else "invalid"
    overall_status = "ready"
    if model_status == "invalid" or journal_status == "invalid" or governance_status == "invalid":
        overall_status = "degraded"

    return OperationResult(
        action="show",
        success=True,
        message=f"Health check completed with status={overall_status}.",
        changed=False,
        path=str(normalized_base),
        metadata={
            "health": {
                "status": overall_status,
                "checks": {
                    "model_config": {"status": model_status, "message": model_message},
                    "workspace_policy": {"status": governance_status, "config": governance_payload},
                    "journal": {"status": journal_status, "message": journal_result.message},
                    "runtime_directory": {
                        "status": runtime_status,
                        "runtime_dir": runtime_dir.exists(),
                        "journal_exists": journal_path.exists(),
                        "request_log_exists": request_log_path.exists(),
                    },
                    "runtime_models": {
                        "understanding": _runtime_role_summary(runtime_config.understanding_runtime) if runtime_config is not None else None,
                        "planner": _runtime_role_summary(runtime_config.planner_runtime) if runtime_config is not None else None,
                    },
                },
            }
        },
    )


def build_metrics_report(base: Path) -> OperationResult:
    normalized_base = resolve_base(str(base))
    records = read_request_log(normalized_base)
    request_count = len(records)
    success_count = 0
    failure_count = 0
    policy_block_count = 0
    undo_count = 0
    redo_count = 0
    replay_count = 0
    rule_apply_count = 0
    template_apply_count = 0
    rule_create_count = 0
    model_fallback_count = 0
    model_error_count = 0
    total_batch_size = 0
    batch_count = 0
    total_step_count = 0
    no_match_count = 0
    partial_success_count = 0
    blocked_execution_count = 0
    understanding_provider_counts: Counter[str] = Counter()
    planner_provider_counts: Counter[str] = Counter()
    understanding_selected_model_counts: Counter[str] = Counter()
    planner_selected_model_counts: Counter[str] = Counter()
    understanding_source_counts: Counter[str] = Counter()
    planner_source_counts: Counter[str] = Counter()
    understanding_strategy_counts: Counter[str] = Counter()
    planner_strategy_counts: Counter[str] = Counter()
    understanding_policy_counts: Counter[str] = Counter()
    planner_policy_counts: Counter[str] = Counter()
    understanding_attempt_status_counts: Counter[str] = Counter()
    planner_attempt_status_counts: Counter[str] = Counter()
    understanding_fallback_reason_counts: Counter[str] = Counter()
    planner_error_code_counts: Counter[str] = Counter()
    understanding_fallback_count = 0
    planner_fallback_count = 0

    for record in records:
        execution = record.get("execution_summary", {})
        status = execution.get("status")
        if status in {"executed", "completed", "completed_noop", "dry-run"}:
            success_count += 1
        elif status:
            failure_count += 1
        outcome = execution.get("outcome")
        if outcome == "no_match":
            no_match_count += 1
        elif outcome == "partial_success":
            partial_success_count += 1
        elif outcome == "blocked":
            blocked_execution_count += 1

        policy = record.get("policy_summary", {})
        if not isinstance(policy, dict):
            policy = {}
        if policy.get("decision") == "block":
            policy_block_count += 1

        action = record.get("action")
        if action == "undo":
            undo_count += 1
        elif action == "redo":
            redo_count += 1
        elif action == "replay":
            replay_count += 1
        elif action == "apply" and record.get("resource_type") == "rule":
            rule_apply_count += 1
        elif action == "apply" and record.get("resource_type") == "template":
            template_apply_count += 1
        elif action == "create" and record.get("resource_type") == "rule":
            rule_create_count += 1

        understanding = _sanitize_understanding_payload(record.get("understanding", {})) or {}
        source = understanding.get("source")
        if isinstance(source, str) and source:
            understanding_source_counts[source] += 1
        failure_policy = understanding.get("failure_policy")
        if isinstance(failure_policy, str) and failure_policy:
            understanding_policy_counts[failure_policy] += 1
        if understanding.get("fallback_used"):
            model_fallback_count += 1
        selected_model_name = understanding.get("selected_model_name")
        if isinstance(selected_model_name, str) and selected_model_name:
            understanding_selected_model_counts[selected_model_name] += 1
        if understanding.get("fallback_used"):
            understanding_fallback_count += 1
        fallback_reason = understanding.get("fallback_reason")
        if isinstance(fallback_reason, str) and fallback_reason:
            understanding_fallback_reason_counts[fallback_reason] += 1
        attempts = understanding.get("attempts", [])
        if isinstance(attempts, list):
            for attempt in attempts:
                if not isinstance(attempt, dict):
                    continue
                status = attempt.get("status")
                if isinstance(status, str) and status:
                    understanding_attempt_status_counts[status] += 1
        selection = understanding.get("selection", {})
        if isinstance(selection, dict):
            provider = selection.get("provider")
            strategy = selection.get("strategy")
            if isinstance(provider, str) and provider:
                understanding_provider_counts[provider] += 1
            if isinstance(strategy, str) and strategy:
                understanding_strategy_counts[strategy] += 1

        planning = _sanitize_planning_payload(record.get("planning", {})) or {}
        if isinstance(planning, dict):
            source = planning.get("source")
            if isinstance(source, str) and source:
                planner_source_counts[source] += 1
            failure_policy = planning.get("failure_policy")
            if isinstance(failure_policy, str) and failure_policy:
                planner_policy_counts[failure_policy] += 1
            selected_model_name = planning.get("selected_model_name")
            if isinstance(selected_model_name, str) and selected_model_name:
                planner_selected_model_counts[selected_model_name] += 1
            if planning.get("fallback_used"):
                planner_fallback_count += 1
            attempts = planning.get("attempts", [])
            if isinstance(attempts, list):
                for attempt in attempts:
                    if not isinstance(attempt, dict):
                        continue
                    status = attempt.get("status")
                    if isinstance(status, str) and status:
                        planner_attempt_status_counts[status] += 1
            selection = planning.get("selection", {})
            if isinstance(selection, dict):
                provider = selection.get("provider")
                strategy = selection.get("strategy")
                if isinstance(provider, str) and provider:
                    planner_provider_counts[provider] += 1
                if isinstance(strategy, str) and strategy:
                    planner_strategy_counts[strategy] += 1
            error_payload = planning.get("error", {})
            if isinstance(error_payload, dict):
                error_code = error_payload.get("code")
                if isinstance(error_code, str) and error_code:
                    planner_error_code_counts[error_code] += 1

        error = record.get("error")
        if isinstance(error, dict) and error.get("category") == "model_failure":
            model_error_count += 1

        plan = record.get("plan_summary", {})
        if not isinstance(plan, dict):
            plan = {}
        max_batch_size = plan.get("max_batch_size")
        if isinstance(max_batch_size, int) and max_batch_size:
            total_batch_size += max_batch_size
            batch_count += 1
        step_count = plan.get("step_count")
        if isinstance(step_count, int):
            total_step_count += step_count

    average_batch_size = (total_batch_size / batch_count) if batch_count else 0.0
    average_step_count = (total_step_count / request_count) if request_count else 0.0

    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded metrics summary for {request_count} request(s).",
        changed=False,
        path=str(normalized_base),
        metadata={
            "metrics": {
                "request_count": request_count,
                "task_success_count": success_count,
                "task_failure_count": failure_count,
                "policy_block_count": policy_block_count,
                "blocked_execution_count": blocked_execution_count,
                "undo_count": undo_count,
                "redo_count": redo_count,
                "replay_count": replay_count,
                "rule_apply_count": rule_apply_count,
                "template_apply_count": template_apply_count,
                "rule_create_count": rule_create_count,
                "model_fallback_count": model_fallback_count,
                "model_error_count": model_error_count,
                "understanding_fallback_count": understanding_fallback_count,
                "planner_fallback_count": planner_fallback_count,
                "no_match_count": no_match_count,
                "partial_success_count": partial_success_count,
                "average_batch_size": average_batch_size,
                "average_step_count": average_step_count,
                "understanding_source_counts": dict(understanding_source_counts),
                "planner_source_counts": dict(planner_source_counts),
                "understanding_selected_model_counts": dict(understanding_selected_model_counts),
                "planner_selected_model_counts": dict(planner_selected_model_counts),
                "understanding_provider_counts": dict(understanding_provider_counts),
                "planner_provider_counts": dict(planner_provider_counts),
                "understanding_selection_strategies": dict(understanding_strategy_counts),
                "planner_selection_strategies": dict(planner_strategy_counts),
                "understanding_failure_policies": dict(understanding_policy_counts),
                "planner_failure_policies": dict(planner_policy_counts),
                "understanding_attempt_status_counts": dict(understanding_attempt_status_counts),
                "planner_attempt_status_counts": dict(planner_attempt_status_counts),
                "understanding_fallback_reason_counts": dict(understanding_fallback_reason_counts),
                "planner_error_code_counts": dict(planner_error_code_counts),
            }
        },
    )


def show_task_diagnostics(base: Path, task_id: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    if not isinstance(task_id, str) or not task_id.strip():
        return OperationResult(
            action="show",
            success=False,
            message="Diagnostics lookup requires a non-empty task_id.",
            path=str(normalized_base),
        )

    normalized_task_id = task_id.strip()
    runtime_record = load_task_runtime(normalized_base, normalized_task_id)
    task_detail_result = show_task_detail(normalized_base, normalized_task_id)
    task_detail = None
    if task_detail_result.success:
        task_detail = task_detail_result.metadata.get("task")
    journal_entries = task_journal_entries(normalized_base, normalized_task_id)
    request_record = _task_request_log_record(normalized_base, normalized_task_id)

    if request_record is None and runtime_record is None and not task_detail and not journal_entries:
        return OperationResult(
            action="show",
            success=False,
            message=f"No diagnostics found for task {normalized_task_id}.",
            path=str(normalized_base),
            task_id=normalized_task_id,
        )

    understanding = {}
    planning = {}
    plan_summary = None
    policy_summary = None
    timeline = []
    debug_snapshot = None
    error_payload = None
    request_id = None
    if isinstance(request_record, dict):
        understanding = _sanitize_understanding_payload(request_record.get("understanding", {})) or {}
        planning = _sanitize_planning_payload(request_record.get("planning", {})) or {}
        plan_summary = summarize_plan_payload(request_record.get("plan_summary"))
        policy_summary = summarize_policy_payload(request_record.get("policy_summary"))
        trace_payload = request_record.get("trace", {})
        if isinstance(trace_payload, dict):
            timeline = trace_payload.get("events", [])
        debug_snapshot = _sanitize_debug_snapshot_payload(request_record.get("debug_snapshot"))
        error_payload = _sanitize_agent_error_payload(request_record.get("error"))
        request_id = request_record.get("request_id")

    task_detail_payload = _sanitize_task_detail_payload(task_detail) if isinstance(task_detail, dict) else task_detail
    if isinstance(task_detail_payload, dict):
        task_detail_payload["context"] = read_task_detail_context_summary(task_detail_payload)
    task_runtime_payload = (
        _sanitize_task_runtime_payload(runtime_record.to_dict())
        if runtime_record is not None
        else None
    )
    if isinstance(task_runtime_payload, dict):
        task_runtime_payload["context"] = read_task_runtime_context_summary(task_runtime_payload)

    execution_summary = _build_task_execution_summary(
        task_id=normalized_task_id,
        task_detail=task_detail if isinstance(task_detail, dict) else None,
        runtime_record=runtime_record,
        journal_entries=journal_entries,
        request_record=request_record,
    )
    effective_context = (
        read_task_detail_context_summary(task_detail_payload)
        if isinstance(task_detail_payload, dict)
        else (
            read_task_runtime_context_summary(task_runtime_payload)
            if isinstance(task_runtime_payload, dict)
            else {}
        )
    )
    related_memory = build_compact_memory_view(
        normalized_base,
        memory_id=f"task-{normalized_task_id}",
        request_id=str(request_id or ""),
        task_id=normalized_task_id,
    )
    post_execution_memory_summary = build_post_execution_memory_summary(
        effective_context,
        related_memory=related_memory,
        execution_summary=execution_summary,
        task_id=normalized_task_id,
    )
    follow_up_references = build_follow_up_references(
        effective_context,
        post_execution_memory_summary=post_execution_memory_summary,
        related_memory=related_memory,
        task_detail=task_detail_payload,
        task_id=normalized_task_id,
    )
    interaction_affordances = build_interaction_affordances(
        effective_context,
        pre_execution_context=effective_context.get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        follow_up_references=follow_up_references,
        policy_signals=effective_context.get("policy_signals"),
        task_detail=task_detail_payload,
        task_id=normalized_task_id,
    )
    command_templates = build_command_templates(
        effective_context,
        interaction_affordances=interaction_affordances,
        follow_up_references=follow_up_references,
        pre_execution_context=effective_context.get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        policy_signals=effective_context.get("policy_signals"),
        task_detail=task_detail_payload,
        task_id=normalized_task_id,
    )
    session_continuity = build_session_continuity(
        effective_context,
        follow_up_references=follow_up_references,
        command_templates=command_templates,
        pre_execution_context=effective_context.get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        policy_signals=effective_context.get("policy_signals"),
        task_detail=task_detail_payload,
        task_id=normalized_task_id,
    )
    user_response_context = build_user_response_context(
        effective_context,
        related_memory=related_memory,
        pre_execution_context=effective_context.get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        follow_up_references=follow_up_references,
        planner_hints=effective_context.get("planner_hints"),
        policy_signals=effective_context.get("policy_signals"),
    )
    shell_handoff_contract = build_shell_handoff_contract(
        primary_result=build_shell_primary_result(
            execution_summary,
            context_summary=effective_context,
            task_id=normalized_task_id,
        ),
        user_response_context=user_response_context,
        interaction_affordances=interaction_affordances,
        command_templates=command_templates,
        session_continuity=session_continuity,
    )

    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded diagnostics for task {normalized_task_id}.",
        changed=False,
        path=str(task_detail_result.path or normalized_base),
        task_id=normalized_task_id,
        metadata={
                "diagnostics": {
                    "request_id": request_id,
                    "task_id": normalized_task_id,
                    "task": task_detail_payload,
                    "runtime_explanation": {
                    "understanding_model": (
                        understanding.get("selected_model_name")
                        or understanding.get("selection", {}).get("selected_name")
                    ),
                    "understanding_reason": understanding.get("selection", {}).get("reason"),
                    "understanding_fallback_used": bool(understanding.get("fallback_used")),
                    "planner_model": (
                        planning.get("selected_model_name")
                        or planning.get("selection", {}).get("selected_name")
                    ),
                    "planner_reason": planning.get("selection", {}).get("reason"),
                    "planner_fallback_used": bool(planning.get("fallback_used")),
                },
                "understanding": understanding,
                "planning": planning,
                "plan_summary": plan_summary,
                "policy_summary": policy_summary,
                "execution_summary": execution_summary,
                "memory": sanitize_memory_lineage_payload(
                    build_memory_lineage(
                        normalized_base,
                        memory_id=f"task-{normalized_task_id}",
                        request_id=str(request_id or ""),
                        task_id=normalized_task_id,
                    )
                ),
                "related_memory": related_memory,
                "post_execution_memory_summary": summarize_post_execution_memory_summary_payload(
                    post_execution_memory_summary
                ),
                "follow_up_references": summarize_follow_up_references_payload(
                    follow_up_references
                ),
                "interaction_affordances": summarize_interaction_affordances_payload(
                    interaction_affordances
                ),
                "command_templates": summarize_command_templates_payload(
                    command_templates
                ),
                "session_continuity": summarize_session_continuity_payload(
                    session_continuity
                ),
                "user_response_context": summarize_user_response_context_payload(
                    user_response_context,
                    mode="diagnostics",
                ),
                "shell_handoff_contract": summarize_shell_handoff_contract_payload(
                    shell_handoff_contract
                ),
                "timeline": timeline,
                "debug_snapshot": debug_snapshot,
                "error": error_payload,
                "task_runtime": task_runtime_payload,
            }
        },
    )
