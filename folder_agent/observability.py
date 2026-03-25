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

    execution_summary = _build_task_execution_summary(
        task_id=normalized_task_id,
        task_detail=task_detail if isinstance(task_detail, dict) else None,
        runtime_record=runtime_record,
        journal_entries=journal_entries,
        request_record=request_record,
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
                    "task": _sanitize_task_detail_payload(task_detail) if isinstance(task_detail, dict) else task_detail,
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
                "timeline": timeline,
                "debug_snapshot": debug_snapshot,
                "error": error_payload,
                "task_runtime": (
                    _sanitize_task_runtime_payload(runtime_record.to_dict())
                    if runtime_record is not None
                    else None
                ),
            }
        },
    )
