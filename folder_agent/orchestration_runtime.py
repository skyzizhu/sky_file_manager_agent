import json
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from folder_core.operations import OperationResult, RUNTIME_DIR_NAME, resolve_base

from .context_layer import (
    as_context_summary,
    build_command_templates,
    build_executor_context_contract,
    build_follow_up_references,
    build_interaction_affordances,
    build_post_execution_memory_summary,
    build_shell_primary_result,
    build_session_continuity,
    build_shell_handoff_contract,
    build_user_response_context,
    governance_approval_required,
    read_orchestration_run_collaboration,
    read_orchestration_run_governance,
    read_orchestration_run_context_summary,
)
from .external_runtime import export_workspace_bundle, load_external_runtime_snapshot
from .memory_layer import safe_record_orchestration_memory
from .observability import (
    build_compact_memory_view,
    summarize_execution_payload,
    summarize_command_templates_payload,
    summarize_follow_up_references_payload,
    summarize_interaction_affordances_payload,
    summarize_post_execution_memory_summary_payload,
    summarize_session_continuity_payload,
    summarize_shell_handoff_contract_payload,
    summarize_user_response_context_payload,
)
from .policy import build_orchestration_governance


ORCHESTRATION_RUNTIME_DIR_NAME = "orchestration"
ORCHESTRATION_RUNS_FILE_NAME = "runs.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _orchestration_dir(base: Path) -> Path:
    return _runtime_dir(base) / ORCHESTRATION_RUNTIME_DIR_NAME


def _runs_path(base: Path) -> Path:
    return _orchestration_dir(base) / ORCHESTRATION_RUNS_FILE_NAME


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def _load_json_list(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(payload, list):
        return []
    return [item for item in payload if isinstance(item, dict)]


def _save_json_list(path: Path, records: List[Dict[str, object]]) -> None:
    _ensure_parent(path)
    path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_index(runs: List[Dict[str, object]], run_id: str) -> Optional[int]:
    for index, record in enumerate(runs):
        if str(record.get("run_id", "")) == run_id:
            return index
    return None


def _string_value(value: object, *, limit: int = 200) -> str:
    if value is None:
        return ""
    return str(value)[:limit]


def _task_ids_from_execution(execution_payload: Dict[str, object]) -> List[str]:
    summary = summarize_execution_payload(execution_payload) or {}
    task_ids = summary.get("task_ids", [])
    if not isinstance(task_ids, list):
        return []
    return [str(task_id) for task_id in task_ids if isinstance(task_id, str) and task_id]


def _status_outcome(status: str) -> str:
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
    if status in {"awaiting_receipt", "retry_pending"}:
        return "pending"
    if status in {"compensated", "rolled_back"}:
        return "recovered"
    return "unknown"


def _completed_delivery_status(export_result: OperationResult) -> str:
    export_payload = export_result.metadata.get("export", {}) if isinstance(export_result.metadata, dict) else {}
    if not isinstance(export_payload, dict):
        return "failed"
    receipt_status = str(export_payload.get("receipt_status", ""))
    if receipt_status == "pending":
        return "awaiting_receipt"
    if export_result.success:
        return "completed"
    return "failed"


def _receipt_delivery_status(receipt_record: Dict[str, object]) -> str:
    status = _string_value(receipt_record.get("status")).lower()
    if status in {"executed", "completed", "success", "ok", "received"}:
        return "received"
    if status in {"failed", "error", "blocked", "partial_failed"}:
        return "failed"
    return "pending"


def _build_local_step(
    execution_payload: Dict[str, object],
    *,
    request_id: str,
) -> Dict[str, object]:
    summary = summarize_execution_payload(execution_payload) or {}
    task_ids = _task_ids_from_execution(execution_payload)
    status = _string_value(summary.get("status") or execution_payload.get("status"))
    return {
        "step_id": "local_execution",
        "step_type": "local_execution",
        "request_id": request_id,
        "status": status,
        "outcome": _string_value(summary.get("outcome")),
        "message": _string_value(summary.get("message") or execution_payload.get("message")),
        "task_ids": task_ids,
        "result": deepcopy(execution_payload),
        "retryable": False,
        "compensatable": bool(task_ids),
    }


def _build_export_step(
    *,
    connector_name: str,
    bundle_name: str,
    export_result: Optional[OperationResult],
) -> Dict[str, object]:
    if export_result is None:
        return {
            "step_id": "external_delivery",
            "step_type": "external_delivery",
            "connector_name": connector_name,
            "bundle_name": bundle_name,
            "status": "skipped",
            "message": "External delivery was not configured.",
            "retryable": False,
        }
    if not export_result.success:
        return {
            "step_id": "external_delivery",
            "step_type": "external_delivery",
            "connector_name": connector_name,
            "bundle_name": bundle_name,
            "status": "failed",
            "message": export_result.message,
            "retryable": True,
            "result": deepcopy(export_result.metadata),
        }
    export_payload = export_result.metadata.get("export", {}) if isinstance(export_result.metadata, dict) else {}
    export_record = dict(export_payload) if isinstance(export_payload, dict) else {}
    status = _completed_delivery_status(export_result)
    return {
        "step_id": "external_delivery",
        "step_type": "external_delivery",
        "connector_name": connector_name,
        "bundle_name": bundle_name,
        "status": status,
        "message": export_result.message,
        "retryable": status == "failed",
        "result": export_record,
    }


def _build_compensation_state(
    *,
    primary_task_id: str,
    status: str,
    delivery_failed: bool,
) -> Dict[str, object]:
    available = bool(primary_task_id) and (status in {"failed", "error", "partial_failed"} or delivery_failed)
    return {
        "task_id": primary_task_id,
        "state": "available" if available else "not_needed",
        "required": available,
        "last_compensated_at": "",
        "result": {},
    }


def _bundle_name_for_run(origin_kind: str, origin_ref: str, execution_payload: Dict[str, object]) -> str:
    target = _string_value(origin_ref or execution_payload.get("status") or origin_kind, limit=80).strip()
    if not target:
        target = "orchestration"
    return f"{origin_kind}-{target}".replace(" ", "-")


def _evaluate_run_status(
    *,
    local_status: str,
    export_status: str,
    compensation_state: Dict[str, object],
) -> str:
    if local_status == "blocked":
        return "blocked"
    if local_status in {"failed", "error"}:
        return "failed"
    if compensation_state.get("state") == "completed":
        return "compensated"
    if export_status == "failed":
        return "partial_failed"
    if export_status == "awaiting_receipt":
        return "awaiting_receipt"
    if local_status == "partial_failed":
        return "partial_failed"
    return local_status or "completed"


def _run_summary(run: Dict[str, object]) -> Dict[str, object]:
    steps = run.get("steps", [])
    step_payloads = steps if isinstance(steps, list) else []
    return {
        "step_count": len(step_payloads),
        "status": run.get("status"),
        "outcome": _status_outcome(_string_value(run.get("status"))),
        "retryable": bool((run.get("retry", {}) if isinstance(run.get("retry"), dict) else {}).get("retryable")),
        "compensation_required": bool(
            (run.get("compensation", {}) if isinstance(run.get("compensation"), dict) else {}).get("required")
        ),
        "delivery_connector": (
            (run.get("delivery", {}) if isinstance(run.get("delivery"), dict) else {}).get("connector_name")
        ),
        "origin_kind": (run.get("origin", {}) if isinstance(run.get("origin"), dict) else {}).get("kind"),
    }


def _orchestration_interaction_actions(run: Dict[str, object]) -> List[Dict[str, object]]:
    actions: List[Dict[str, object]] = []
    retry = run.get("retry", {})
    if isinstance(retry, dict) and bool(retry.get("retryable")):
        actions.append(
            {
                "action": "retry_orchestration",
                "reason": "External delivery can be retried within the configured budget.",
            }
        )
    compensation = run.get("compensation", {})
    if isinstance(compensation, dict) and str(compensation.get("state", "")) == "available":
        actions.append(
            {
                "action": "compensate_orchestration",
                "reason": "Local execution succeeded far enough to support rollback compensation.",
            }
        )
    delivery = run.get("delivery", {})
    if isinstance(delivery, dict) and str(delivery.get("status", "")) == "awaiting_receipt":
        actions.append(
            {
                "action": "confirm_receipt",
                "reason": "External receipt is still pending confirmation.",
            }
        )
    return actions


def _normalize_orchestration_run(run: Dict[str, object]) -> Dict[str, object]:
    normalized = deepcopy(run)
    normalized["governance"] = read_orchestration_run_governance(normalized)
    normalized["context"] = read_orchestration_run_context_summary(normalized)
    normalized["governance"]["collaboration"] = read_orchestration_run_collaboration(normalized)
    return normalized


def _load_runs(base: Path) -> List[Dict[str, object]]:
    return [_normalize_orchestration_run(record) for record in _load_json_list(_runs_path(base))]


def _save_runs(base: Path, runs: List[Dict[str, object]]) -> None:
    _save_json_list(_runs_path(base), runs)


def _persist_run_memory(base: Path, run_record: Dict[str, object]) -> None:
    safe_record_orchestration_memory(base, run_record)


def _matching_receipt_score(run: Dict[str, object], receipt_record: Dict[str, object]) -> int:
    origin = run.get("origin", {})
    origin_payload = origin if isinstance(origin, dict) else {}
    delivery = run.get("delivery", {})
    delivery_payload = delivery if isinstance(delivery, dict) else {}
    score = 0
    receipt_request_id = _string_value(receipt_record.get("request_id"))
    receipt_connector = _string_value(receipt_record.get("connector_name"))
    receipt_bundle_id = _string_value(receipt_record.get("bundle_id"))
    has_primary_match = False
    if receipt_request_id and receipt_request_id == _string_value(origin_payload.get("request_id")):
        score += 3
        has_primary_match = True
    callback_connector = _string_value(delivery_payload.get("callback_connector"))
    if receipt_connector and callback_connector and receipt_connector == callback_connector:
        score += 2
    delivery_connector = _string_value(delivery_payload.get("connector_name"))
    if receipt_connector and delivery_connector and receipt_connector == delivery_connector:
        score += 1
    export_id = _string_value(delivery_payload.get("export_id"))
    if receipt_bundle_id and export_id and receipt_bundle_id == export_id:
        score += 3
        has_primary_match = True
    return score if has_primary_match else 0


def _latest_matching_receipt(base: Path, run: Dict[str, object]) -> Optional[Dict[str, object]]:
    external_snapshot = load_external_runtime_snapshot(base)
    receipts = external_snapshot.get("receipts", [])
    if not isinstance(receipts, list):
        return None
    best_match: Optional[Dict[str, object]] = None
    best_score = 0
    for receipt_record in receipts:
        if not isinstance(receipt_record, dict):
            continue
        score = _matching_receipt_score(run, receipt_record)
        if score > best_score:
            best_match = receipt_record
            best_score = score
        elif score == best_score and score > 0 and best_match is not None:
            if _string_value(receipt_record.get("created_at")) > _string_value(best_match.get("created_at")):
                best_match = receipt_record
    return best_match if best_score > 0 else None


def _best_matching_run_index(
    runs: List[Dict[str, object]],
    receipt_record: Dict[str, object],
) -> Optional[int]:
    best_index: Optional[int] = None
    best_score = 0
    ambiguous = False
    for index, run in enumerate(runs):
        if not isinstance(run, dict):
            continue
        score = _matching_receipt_score(run, receipt_record)
        if score <= 0:
            continue
        if score > best_score:
            best_index = index
            best_score = score
            ambiguous = False
            continue
        if score == best_score:
            ambiguous = True
    if ambiguous:
        return None
    return best_index


def _apply_receipt_to_run_record(run: Dict[str, object], receipt_record: Dict[str, object]) -> Dict[str, object]:
    updated = deepcopy(run)
    delivery = updated.get("delivery", {})
    delivery_payload = dict(delivery) if isinstance(delivery, dict) else {}
    retry = updated.get("retry", {})
    retry_payload = dict(retry) if isinstance(retry, dict) else {}
    compensation = updated.get("compensation", {})
    compensation_payload = dict(compensation) if isinstance(compensation, dict) else {}
    local_execution = updated.get("local_execution", {})
    local_execution_payload = local_execution if isinstance(local_execution, dict) else {}
    receipt_status = _receipt_delivery_status(receipt_record)
    delivery_payload.update(
        {
            "receipt_status": receipt_status,
            "last_receipt_id": _string_value(receipt_record.get("receipt_id")),
            "last_receipt_at": _string_value(receipt_record.get("created_at")),
        }
    )
    if receipt_status == "received":
        delivery_payload["status"] = "completed"
        retry_payload["retryable"] = False
        if compensation_payload.get("state") == "available":
            compensation_payload["state"] = "not_needed"
            compensation_payload["required"] = False
    elif receipt_status == "failed":
        delivery_payload["status"] = "failed"
        attempt_count = int(retry_payload.get("attempt_count", 0) or 0)
        max_attempt_count = int(retry_payload.get("max_attempt_count", 0) or 0)
        retry_payload["retryable"] = attempt_count < max_attempt_count

    status = _evaluate_run_status(
        local_status=_string_value(local_execution_payload.get("status")),
        export_status="awaiting_receipt" if receipt_status == "pending" else ("failed" if receipt_status == "failed" else "completed"),
        compensation_state=compensation_payload,
    )
    updated_steps: List[Dict[str, object]] = [
        step for step in updated.get("steps", []) if isinstance(step, dict)
    ]
    receipt_step = {
        "step_id": "external_receipt",
        "step_type": "external_receipt",
        "status": receipt_status,
        "message": _string_value(receipt_record.get("execution_message") or receipt_record.get("status")),
        "receipt_id": _string_value(receipt_record.get("receipt_id")),
        "connector_name": _string_value(receipt_record.get("connector_name")),
        "result": deepcopy(receipt_record),
        "retryable": receipt_status == "failed",
    }
    replaced = False
    for step in updated_steps:
        if _string_value(step.get("step_id")) == "external_receipt":
            step.update(receipt_step)
            replaced = True
            break
    if not replaced:
        updated_steps.append(receipt_step)
    governance = build_orchestration_governance(
        origin_kind=_string_value((updated.get("origin", {}) if isinstance(updated.get("origin"), dict) else {}).get("kind")),
        execution_status=status,
        delivery_configured=bool(_string_value(delivery_payload.get("connector_name"))),
        receipt_pending=receipt_status == "pending",
        retryable=bool(retry_payload.get("retryable")),
        compensation_available=bool(compensation_payload.get("required")),
        blocked=status == "blocked",
    )
    updated.update(
        {
            "updated_at": _timestamp(),
            "status": status,
            "delivery": delivery_payload,
            "retry": retry_payload,
            "compensation": compensation_payload,
            "governance": governance,
            "steps": updated_steps,
        }
    )
    updated["summary"] = _run_summary(updated)
    return updated


def apply_external_receipt_to_orchestration(
    base: Path,
    receipt_record: Dict[str, object],
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    match_index = _best_matching_run_index(runs, receipt_record)
    if match_index is not None:
        updated_run = _apply_receipt_to_run_record(runs[match_index], receipt_record)
        runs[match_index] = updated_run
        _save_runs(normalized_base, runs)
        _persist_run_memory(normalized_base, updated_run)
        return OperationResult(
            action="create",
            success=True,
            message="Updated orchestration run from external receipt.",
            changed=True,
            path=str(_runs_path(normalized_base)),
            metadata={"run": updated_run, "receipt": deepcopy(receipt_record)},
        )
    if any(_matching_receipt_score(run, receipt_record) > 0 for run in runs if isinstance(run, dict)):
        return OperationResult(
            action="create",
            success=False,
            message="External receipt matched multiple orchestration runs and was not applied.",
            changed=False,
            path=str(_runs_path(normalized_base)),
            metadata={"receipt": deepcopy(receipt_record)},
        )
    return OperationResult(
        action="create",
        success=False,
        message="No orchestration run matched the external receipt.",
        changed=False,
        path=str(_runs_path(normalized_base)),
        metadata={"receipt": deepcopy(receipt_record)},
    )


def _reconcile_run_receipt(base: Path, run: Dict[str, object]) -> Dict[str, object]:
    receipt_record = _latest_matching_receipt(base, run)
    if receipt_record is None:
        return run
    return _apply_receipt_to_run_record(run, receipt_record)


def register_orchestration_run(
    base: Path,
    *,
    origin_kind: str,
    origin_ref: str,
    request_id: str,
    execution_payload: Dict[str, object],
    delivery_connector: str = "",
    callback_connector: str = "",
    bundle_name: str = "",
    trigger_source: str = "",
    metadata: Optional[Dict[str, object]] = None,
    max_retry_attempts: int = 2,
    runtime_context_summary: Optional[Dict[str, object]] = None,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    normalized_context = as_context_summary(runtime_context_summary)
    context_contract = build_executor_context_contract(normalized_context)
    effective_origin_kind = origin_kind.strip() or context_contract.orchestration_origin_kind
    effective_origin_ref = origin_ref.strip() or context_contract.orchestration_origin_ref
    effective_request_id = request_id.strip() or context_contract.request_id
    effective_delivery_connector = delivery_connector.strip() or context_contract.delivery_connector_name
    effective_callback_connector = callback_connector.strip() or context_contract.receipt_connector_name
    effective_trigger_source = trigger_source.strip() or context_contract.workspace_source
    effective_retry_budget = (
        context_contract.max_retry_attempts
        if max_retry_attempts == 2 and context_contract.max_retry_attempts != 2
        else max(int(max_retry_attempts), 0)
    )
    local_step = _build_local_step(execution_payload, request_id=effective_request_id)
    local_status = _string_value(local_step.get("status"))
    primary_task_id = local_step.get("task_ids", [""])[0] if local_step.get("task_ids") else ""
    delivery_requested = bool(effective_delivery_connector)
    effective_bundle_name = (
        bundle_name.strip()
        or context_contract.bundle_name
        or _bundle_name_for_run(effective_origin_kind, effective_origin_ref, execution_payload)
    )

    export_result: Optional[OperationResult] = None
    export_status = "skipped"
    if delivery_requested and local_status not in {"failed", "error", "blocked", "dry-run"}:
        export_result = export_workspace_bundle(
            normalized_base,
            effective_bundle_name,
            connector_name=effective_delivery_connector,
        )
        export_status = _completed_delivery_status(export_result)
    elif delivery_requested and local_status == "dry-run":
        export_status = "skipped"

    export_step = _build_export_step(
        connector_name=effective_delivery_connector,
        bundle_name=effective_bundle_name,
        export_result=export_result if delivery_requested else None,
    )
    compensation = _build_compensation_state(
        primary_task_id=_string_value(primary_task_id),
        status=local_status,
        delivery_failed=export_status == "failed",
    )
    status = _evaluate_run_status(
        local_status=local_status,
        export_status=export_status,
        compensation_state=compensation,
    )
    retryable = bool(delivery_requested and export_status == "failed" and effective_retry_budget > 0)
    governance = build_orchestration_governance(
        origin_kind=effective_origin_kind,
        execution_status=status,
        delivery_configured=delivery_requested,
        receipt_pending=export_status == "awaiting_receipt",
        retryable=retryable,
        compensation_available=bool(compensation.get("required")),
        blocked=status == "blocked",
    )
    created_at = _timestamp()
    export_payload = export_result.metadata.get("export", {}) if export_result is not None and isinstance(export_result.metadata, dict) else {}
    export_record = dict(export_payload) if isinstance(export_payload, dict) else {}
    run_id = f"orch-{uuid4().hex}"
    run_record = {
        "run_id": run_id,
        "created_at": created_at,
        "updated_at": created_at,
        "status": status,
        "origin": {
            "kind": effective_origin_kind,
            "reference": effective_origin_ref,
            "trigger_source": effective_trigger_source,
            "request_id": effective_request_id,
        },
        "local_execution": {
            "status": local_status,
            "task_ids": list(local_step.get("task_ids", [])),
            "message": local_step.get("message"),
            "outcome": local_step.get("outcome"),
        },
        "delivery": {
            "connector_name": effective_delivery_connector,
            "callback_connector": effective_callback_connector,
            "bundle_name": effective_bundle_name,
            "status": export_status if delivery_requested else "not_requested",
            "export_id": export_record.get("export_id", ""),
            "destination_path": export_record.get("destination_path", ""),
            "receipt_status": export_record.get("receipt_status", ""),
        },
        "retry": {
            "attempt_count": 0,
            "max_attempt_count": effective_retry_budget,
            "retryable": retryable,
            "last_retry_at": "",
        },
        "compensation": compensation,
        "governance": governance,
        "steps": [local_step] + ([export_step] if delivery_requested else []),
        "metadata": {
            "callback_connector": effective_callback_connector,
            "delivery_requested": delivery_requested,
            "request_id": effective_request_id,
            "source": effective_trigger_source,
        },
        "context": normalized_context,
        "summary": {},
    }
    if isinstance(metadata, dict):
        run_record["metadata"].update(
            {
                key: value
                for key, value in metadata.items()
                if isinstance(key, str) and isinstance(value, (str, int, float, bool))
            }
        )
    run_record = _normalize_orchestration_run(_reconcile_run_receipt(normalized_base, run_record))
    run_record["summary"] = _run_summary(run_record)
    runs = _load_runs(normalized_base)
    runs.append(run_record)
    _save_runs(normalized_base, runs)
    _persist_run_memory(normalized_base, run_record)
    return OperationResult(
        action="create",
        success=status not in {"failed", "error", "blocked", "partial_failed"},
        message=f"Registered orchestration run {run_id}.",
        changed=True,
        path=str(_runs_path(normalized_base)),
        metadata={"run": run_record},
    )


def retry_orchestration_run(base: Path, run_id: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    index = _run_index(runs, run_id)
    if index is None:
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run not found: {run_id}",
            path=str(_runs_path(normalized_base)),
        )
    record = deepcopy(runs[index])
    retry_state = record.get("retry", {})
    if not isinstance(retry_state, dict):
        retry_state = {}
    attempt_count = int(retry_state.get("attempt_count", 0) or 0)
    max_attempt_count = int(retry_state.get("max_attempt_count", 0) or 0)
    if attempt_count >= max_attempt_count:
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run {run_id} exhausted its retry budget.",
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    delivery = record.get("delivery", {})
    if not isinstance(delivery, dict) or not str(delivery.get("connector_name", "")):
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run {run_id} has no retryable external delivery step.",
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    export_result = export_workspace_bundle(
        normalized_base,
        str(delivery.get("bundle_name", "")) or "orchestration-retry",
        connector_name=str(delivery.get("connector_name", "")),
    )
    export_status = _completed_delivery_status(export_result)
    export_step = _build_export_step(
        connector_name=str(delivery.get("connector_name", "")),
        bundle_name=str(delivery.get("bundle_name", "")),
        export_result=export_result,
    )
    steps = record.get("steps", [])
    step_payloads = [step for step in steps if isinstance(step, dict)]
    updated = False
    for step in step_payloads:
        if str(step.get("step_id", "")) == "external_delivery":
            step.update(export_step)
            updated = True
            break
    if not updated:
        step_payloads.append(export_step)
    attempt_count += 1
    retry_state.update(
        {
            "attempt_count": attempt_count,
            "retryable": export_status == "failed" and attempt_count < max_attempt_count,
            "last_retry_at": _timestamp(),
        }
    )
    compensation = record.get("compensation", {})
    if not isinstance(compensation, dict):
        compensation = {}
    if export_status != "failed" and compensation.get("state") == "available":
        compensation["state"] = "not_needed"
        compensation["required"] = False
    status = _evaluate_run_status(
        local_status=_string_value((record.get("local_execution", {}) if isinstance(record.get("local_execution"), dict) else {}).get("status")),
        export_status=export_status,
        compensation_state=compensation,
    )
    governance = build_orchestration_governance(
        origin_kind=_string_value((record.get("origin", {}) if isinstance(record.get("origin"), dict) else {}).get("kind")),
        execution_status=status,
        delivery_configured=True,
        receipt_pending=export_status == "awaiting_receipt",
        retryable=bool(retry_state.get("retryable")),
        compensation_available=bool(compensation.get("required")),
        blocked=status == "blocked",
    )
    export_payload = export_result.metadata.get("export", {}) if isinstance(export_result.metadata, dict) else {}
    export_record = dict(export_payload) if isinstance(export_payload, dict) else {}
    delivery.update(
        {
            "status": export_status,
            "export_id": export_record.get("export_id", delivery.get("export_id", "")),
            "destination_path": export_record.get("destination_path", delivery.get("destination_path", "")),
            "receipt_status": export_record.get("receipt_status", delivery.get("receipt_status", "")),
        }
    )
    record.update(
        {
            "updated_at": _timestamp(),
            "status": status,
            "delivery": delivery,
            "retry": retry_state,
            "compensation": compensation,
            "governance": governance,
            "steps": step_payloads,
        }
    )
    record["summary"] = _run_summary(record)
    runs[index] = record
    _save_runs(normalized_base, runs)
    _persist_run_memory(normalized_base, record)
    return OperationResult(
        action="create",
        success=export_result.success,
        message=export_result.message,
        changed=True,
        path=str(_runs_path(normalized_base)),
        metadata={"run": record, "export": deepcopy(export_result.metadata)},
    )


def compensate_orchestration_run(base: Path, run_id: str, *, approve: bool = False) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    index = _run_index(runs, run_id)
    if index is None:
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run not found: {run_id}",
            path=str(_runs_path(normalized_base)),
        )
    record = deepcopy(runs[index])
    governance = record.get("governance", {})
    governance_payload = governance if isinstance(governance, dict) else {}
    if governance_approval_required(governance_payload) and not approve:
        return OperationResult(
            action="create",
            success=False,
            message=(
                f"Orchestration run {run_id} requires explicit approval before compensation. "
                "Re-run with approval enabled."
            ),
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    compensation = record.get("compensation", {})
    if not isinstance(compensation, dict) or not str(compensation.get("task_id", "")):
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run {run_id} has no compensatable task.",
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    if str(compensation.get("state", "")) == "completed":
        return OperationResult(
            action="create",
            success=True,
            message=f"Orchestration run {run_id} is already compensated.",
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    from .executor import rollback_task

    rollback_result = rollback_task(str(normalized_base), str(compensation.get("task_id", "")))
    rollback_payload = rollback_result.to_payload()
    compensation.update(
        {
            "state": "completed" if rollback_result.status == "rolled_back" else "failed",
            "required": rollback_result.status != "rolled_back",
            "last_compensated_at": _timestamp(),
            "result": rollback_payload,
        }
    )
    step_payload = {
        "step_id": "compensation",
        "step_type": "compensation",
        "status": compensation["state"],
        "message": rollback_result.message,
        "task_id": compensation.get("task_id", ""),
        "result": rollback_payload,
        "retryable": rollback_result.status != "rolled_back",
    }
    steps = record.get("steps", [])
    step_payloads = [step for step in steps if isinstance(step, dict)]
    updated = False
    for step in step_payloads:
        if str(step.get("step_id", "")) == "compensation":
            step.update(step_payload)
            updated = True
            break
    if not updated:
        step_payloads.append(step_payload)
    status = "compensated" if rollback_result.status == "rolled_back" else "failed"
    governance = build_orchestration_governance(
        origin_kind=_string_value((record.get("origin", {}) if isinstance(record.get("origin"), dict) else {}).get("kind")),
        execution_status=status,
        delivery_configured=bool(str((record.get("delivery", {}) if isinstance(record.get("delivery"), dict) else {}).get("connector_name", ""))),
        receipt_pending=False,
        retryable=bool((record.get("retry", {}) if isinstance(record.get("retry"), dict) else {}).get("retryable")),
        compensation_available=bool(compensation.get("required")),
        blocked=False,
    )
    record.update(
        {
            "updated_at": _timestamp(),
            "status": status,
            "compensation": compensation,
            "governance": governance,
            "steps": step_payloads,
        }
    )
    record["summary"] = _run_summary(record)
    runs[index] = record
    _save_runs(normalized_base, runs)
    _persist_run_memory(normalized_base, record)
    return OperationResult(
        action="create",
        success=rollback_result.status == "rolled_back",
        message=rollback_result.message,
        changed=True,
        path=str(_runs_path(normalized_base)),
        metadata={"run": record, "compensation": rollback_payload},
    )


def show_orchestration_run(base: Path, run_id: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    index = _run_index(runs, run_id)
    if index is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Orchestration run not found: {run_id}",
            path=str(_runs_path(normalized_base)),
        )
    run = runs[index]
    related_memory = build_compact_memory_view(
        normalized_base,
        memory_id=f"orchestration-{run_id}",
        run_id=run_id,
    )
    local_execution = run.get("local_execution", {})
    local_execution_payload = local_execution if isinstance(local_execution, dict) else {}
    task_ids = local_execution_payload.get("task_ids")
    task_list = [str(task_id) for task_id in task_ids if isinstance(task_id, str) and task_id] if isinstance(task_ids, list) else []
    post_execution_memory_summary = build_post_execution_memory_summary(
        read_orchestration_run_context_summary(run),
        related_memory=related_memory,
        execution_summary={
            "status": str(run.get("status", "")),
            "outcome": _status_outcome(_string_value(run.get("status"))),
            "task_ids": task_list,
        },
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    follow_up_references = build_follow_up_references(
        read_orchestration_run_context_summary(run),
        post_execution_memory_summary=post_execution_memory_summary,
        related_memory=related_memory,
        orchestration_run=run,
        run_id=run_id,
    )
    interaction_affordances = build_interaction_affordances(
        read_orchestration_run_context_summary(run),
        pre_execution_context=read_orchestration_run_context_summary(run).get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        follow_up_references=follow_up_references,
        policy_signals=read_orchestration_run_context_summary(run).get("policy_signals"),
        governance=read_orchestration_run_governance(run),
        recovery={
            "available_actions": _orchestration_interaction_actions(run),
            "restore_available": str((run.get("compensation", {}) if isinstance(run.get("compensation"), dict) else {}).get("state", "")) == "available",
            "run_id": run_id,
        },
        orchestration_run=run,
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    command_templates = build_command_templates(
        read_orchestration_run_context_summary(run),
        interaction_affordances=interaction_affordances,
        follow_up_references=follow_up_references,
        pre_execution_context=read_orchestration_run_context_summary(run).get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        policy_signals=read_orchestration_run_context_summary(run).get("policy_signals"),
        governance=read_orchestration_run_governance(run),
        recovery={
            "available_actions": _orchestration_interaction_actions(run),
            "restore_available": str((run.get("compensation", {}) if isinstance(run.get("compensation"), dict) else {}).get("state", "")) == "available",
            "run_id": run_id,
        },
        orchestration_run=run,
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    session_continuity = build_session_continuity(
        read_orchestration_run_context_summary(run),
        follow_up_references=follow_up_references,
        command_templates=command_templates,
        pre_execution_context=read_orchestration_run_context_summary(run).get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        policy_signals=read_orchestration_run_context_summary(run).get("policy_signals"),
        governance=read_orchestration_run_governance(run),
        recovery={
            "available_actions": _orchestration_interaction_actions(run),
            "restore_available": str((run.get("compensation", {}) if isinstance(run.get("compensation"), dict) else {}).get("state", "")) == "available",
            "run_id": run_id,
        },
        orchestration_run=run,
        task_id=task_list[0] if task_list else "",
        run_id=run_id,
    )
    user_response_context = build_user_response_context(
        read_orchestration_run_context_summary(run),
        related_memory=related_memory,
        pre_execution_context=read_orchestration_run_context_summary(run).get("pre_execution_context"),
        post_execution_memory_summary=post_execution_memory_summary,
        follow_up_references=follow_up_references,
        planner_hints=read_orchestration_run_context_summary(run).get("planner_hints"),
        policy_signals=read_orchestration_run_context_summary(run).get("policy_signals"),
    )
    shell_handoff_contract = build_shell_handoff_contract(
        primary_result=build_shell_primary_result(
            {
                "status": run.get("status"),
                "message": run.get("message"),
                "outcome": run.get("outcome"),
                "run_id": run_id,
            },
            context_summary=read_orchestration_run_context_summary(run),
            task_id=task_list[0] if task_list else "",
            run_id=run_id,
        ),
        user_response_context=user_response_context,
        interaction_affordances=interaction_affordances,
        command_templates=command_templates,
        session_continuity=session_continuity,
    )
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded orchestration run {run_id}.",
        changed=False,
        path=str(_runs_path(normalized_base)),
        metadata={
            "run": run,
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
                mode="detailed",
            ),
            "shell_handoff_contract": summarize_shell_handoff_contract_payload(
                shell_handoff_contract
            ),
        },
    )


def confirm_orchestration_receipt(base: Path, run_id: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    index = _run_index(runs, run_id)
    if index is None:
        return OperationResult(
            action="create",
            success=False,
            message=f"Orchestration run not found: {run_id}",
            path=str(_runs_path(normalized_base)),
        )
    record = deepcopy(runs[index])
    receipt_record = _latest_matching_receipt(normalized_base, record)
    if receipt_record is None:
        return OperationResult(
            action="create",
            success=False,
            message=f"No matching external receipt was found for orchestration run {run_id}.",
            path=str(_runs_path(normalized_base)),
            metadata={"run": record},
        )
    updated = _apply_receipt_to_run_record(record, receipt_record)
    runs[index] = updated
    _save_runs(normalized_base, runs)
    _persist_run_memory(normalized_base, updated)
    return OperationResult(
        action="create",
        success=True,
        message=f"Confirmed external receipt for orchestration run {run_id}.",
        changed=True,
        path=str(_runs_path(normalized_base)),
        metadata={"run": updated, "receipt": deepcopy(receipt_record)},
    )


def load_orchestration_runtime_snapshot(base: Path) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    runs = _load_runs(normalized_base)
    runs.sort(key=lambda record: _string_value(record.get("updated_at") or record.get("created_at")), reverse=True)
    summary = {
        "run_count": len(runs),
        "completed_count": sum(1 for record in runs if str(record.get("status", "")) in {"executed", "completed", "completed_noop"}),
        "blocked_count": sum(1 for record in runs if str(record.get("status", "")) == "blocked"),
        "failed_count": sum(1 for record in runs if str(record.get("status", "")) in {"failed", "error"}),
        "partial_failed_count": sum(1 for record in runs if str(record.get("status", "")) == "partial_failed"),
        "awaiting_receipt_count": sum(1 for record in runs if str(record.get("status", "")) == "awaiting_receipt"),
        "retry_pending_count": sum(
            1
            for record in runs
            if bool((record.get("retry", {}) if isinstance(record.get("retry"), dict) else {}).get("retryable"))
        ),
        "compensation_pending_count": sum(
            1
            for record in runs
            if str((record.get("compensation", {}) if isinstance(record.get("compensation"), dict) else {}).get("state", ""))
            == "available"
        ),
        "compensated_count": sum(1 for record in runs if str(record.get("status", "")) == "compensated"),
    }
    summary["pending_handoff_count"] = (
        summary["awaiting_receipt_count"]
        + summary["retry_pending_count"]
        + summary["compensation_pending_count"]
        + summary["blocked_count"]
    )
    return {
        "base": normalized_base,
        "runs": runs,
        "summary": summary,
    }


def build_orchestration_report(base: Path) -> OperationResult:
    snapshot = load_orchestration_runtime_snapshot(base)
    report_runs: List[Dict[str, object]] = []
    for run in snapshot["runs"][:20]:
        run_payload = deepcopy(run) if isinstance(run, dict) else {}
        run_id = _string_value(run_payload.get("run_id"))
        related_memory = build_compact_memory_view(
            snapshot["base"],
            memory_id=f"orchestration-{run_id}" if run_id else "",
            run_id=run_id,
            limit=5,
        )
        local_execution = run_payload.get("local_execution", {})
        local_execution_payload = local_execution if isinstance(local_execution, dict) else {}
        task_ids = local_execution_payload.get("task_ids")
        task_list = [str(task_id) for task_id in task_ids if isinstance(task_id, str) and task_id] if isinstance(task_ids, list) else []
        run_payload["related_memory"] = related_memory
        run_payload["post_execution_memory_summary"] = summarize_post_execution_memory_summary_payload(
            build_post_execution_memory_summary(
                read_orchestration_run_context_summary(run_payload),
                related_memory=related_memory,
                execution_summary={
                    "status": _string_value(run_payload.get("status")),
                    "outcome": _status_outcome(_string_value(run_payload.get("status"))),
                    "task_ids": task_list,
                },
                task_id=task_list[0] if task_list else "",
                run_id=run_id,
            )
        )
        run_payload["follow_up_references"] = summarize_follow_up_references_payload(
            build_follow_up_references(
                read_orchestration_run_context_summary(run_payload),
                post_execution_memory_summary=run_payload["post_execution_memory_summary"],
                related_memory=related_memory,
                orchestration_run=run_payload,
                run_id=run_id,
            )
        )
        run_payload["interaction_affordances"] = summarize_interaction_affordances_payload(
            build_interaction_affordances(
                read_orchestration_run_context_summary(run_payload),
                pre_execution_context=read_orchestration_run_context_summary(run_payload).get("pre_execution_context"),
                post_execution_memory_summary=run_payload["post_execution_memory_summary"],
                follow_up_references=run_payload["follow_up_references"],
                policy_signals=read_orchestration_run_context_summary(run_payload).get("policy_signals"),
                governance=read_orchestration_run_governance(run_payload),
                recovery={
                    "available_actions": _orchestration_interaction_actions(run_payload),
                    "restore_available": str((run_payload.get("compensation", {}) if isinstance(run_payload.get("compensation"), dict) else {}).get("state", "")) == "available",
                    "run_id": run_id,
                },
                orchestration_run=run_payload,
                task_id=task_list[0] if task_list else "",
                run_id=run_id,
            )
        )
        run_payload["command_templates"] = summarize_command_templates_payload(
            build_command_templates(
                read_orchestration_run_context_summary(run_payload),
                interaction_affordances=run_payload["interaction_affordances"],
                follow_up_references=run_payload["follow_up_references"],
                pre_execution_context=read_orchestration_run_context_summary(run_payload).get("pre_execution_context"),
                post_execution_memory_summary=run_payload["post_execution_memory_summary"],
                policy_signals=read_orchestration_run_context_summary(run_payload).get("policy_signals"),
                governance=read_orchestration_run_governance(run_payload),
                recovery={
                    "available_actions": _orchestration_interaction_actions(run_payload),
                    "restore_available": str((run_payload.get("compensation", {}) if isinstance(run_payload.get("compensation"), dict) else {}).get("state", "")) == "available",
                    "run_id": run_id,
                },
                orchestration_run=run_payload,
                task_id=task_list[0] if task_list else "",
                run_id=run_id,
            )
        )
        run_payload["session_continuity"] = summarize_session_continuity_payload(
            build_session_continuity(
                read_orchestration_run_context_summary(run_payload),
                follow_up_references=run_payload["follow_up_references"],
                command_templates=run_payload["command_templates"],
                pre_execution_context=read_orchestration_run_context_summary(run_payload).get("pre_execution_context"),
                post_execution_memory_summary=run_payload["post_execution_memory_summary"],
                policy_signals=read_orchestration_run_context_summary(run_payload).get("policy_signals"),
                governance=read_orchestration_run_governance(run_payload),
                recovery={
                    "available_actions": _orchestration_interaction_actions(run_payload),
                    "restore_available": str((run_payload.get("compensation", {}) if isinstance(run_payload.get("compensation"), dict) else {}).get("state", "")) == "available",
                    "run_id": run_id,
                },
                orchestration_run=run_payload,
                task_id=task_list[0] if task_list else "",
                run_id=run_id,
            )
        )
        run_payload["user_response_context"] = summarize_user_response_context_payload(
            build_user_response_context(
                read_orchestration_run_context_summary(run_payload),
                related_memory=related_memory,
                pre_execution_context=read_orchestration_run_context_summary(run_payload).get("pre_execution_context"),
                post_execution_memory_summary=run_payload["post_execution_memory_summary"],
                follow_up_references=run_payload["follow_up_references"],
                planner_hints=read_orchestration_run_context_summary(run_payload).get("planner_hints"),
                policy_signals=read_orchestration_run_context_summary(run_payload).get("policy_signals"),
            ),
            mode="handoff",
        )
        run_payload["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
            build_shell_handoff_contract(
                primary_result=build_shell_primary_result(
                    {
                        "status": run_payload.get("status"),
                        "message": run_payload.get("message"),
                        "outcome": run_payload.get("outcome"),
                        "run_id": run_id,
                    },
                    context_summary=read_orchestration_run_context_summary(run_payload),
                    task_id=task_list[0] if task_list else "",
                    run_id=run_id,
                ),
                user_response_context=run_payload["user_response_context"],
                interaction_affordances=run_payload["interaction_affordances"],
                command_templates=run_payload["command_templates"],
                session_continuity=run_payload["session_continuity"],
            )
        )
        report_runs.append(run_payload)
    return OperationResult(
        action="show",
        success=True,
        message="Loaded orchestration report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata={
            "orchestration": {
                "summary": snapshot["summary"],
                "runs": report_runs,
            }
        },
    )
