import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from folder_core.operations import (
    JOURNAL_FILE_NAME,
    OperationResult,
    RUNTIME_DIR_NAME,
    list_recent_tasks,
    list_task_runtime_records,
    resolve_base,
)

from .external_runtime import build_external_interop_report
from .governance import GovernanceConfig, load_governance_config, resolve_allowed_roots
from .memory_layer import (
    read_memory_health_payload,
    read_memory_retention_payload,
    read_memory_summary_payload,
    read_recent_memory_records,
)
from .observability import (
    REQUEST_LOG_FILE_NAME,
    build_health_report,
    build_metrics_report,
    read_request_log,
    summarize_memory_records,
)
from .orchestration_runtime import build_orchestration_report
from .task_catalog import list_rules, list_templates
from .workbench import build_inbox_view, build_user_report, build_workbench_report


TASK_RUNTIME_DIR_NAME = "tasks"
RULE_RUNS_DIR_NAME = "rule_runs"
SYSTEM_ARCHIVE_AFTER_DAYS = 14
RULE_STALE_AFTER_DAYS = 30
RUNTIME_SIZE_SOFT_LIMIT_BYTES = 5 * 1024 * 1024
RUNTIME_SIZE_HARD_LIMIT_BYTES = 20 * 1024 * 1024
TASK_RUNTIME_SOFT_LIMIT = 200
TASK_RUNTIME_HARD_LIMIT = 1000
RULE_RUN_SOFT_LIMIT = 500
RULE_RUN_HARD_LIMIT = 2000
REQUEST_LOG_SOFT_LIMIT = 500
REQUEST_LOG_HARD_LIMIT = 2000
REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES = 5 * 1024 * 1024
REQUEST_LOG_SIZE_HARD_LIMIT_BYTES = 20 * 1024 * 1024
JOURNAL_ENTRY_SOFT_LIMIT = 1000
JOURNAL_ENTRY_HARD_LIMIT = 5000
JOURNAL_SIZE_SOFT_LIMIT_BYTES = 5 * 1024 * 1024
JOURNAL_SIZE_HARD_LIMIT_BYTES = 20 * 1024 * 1024
SYSTEM_LIST_LIMIT = 2000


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


def _age_days(value: object, *, now: datetime) -> Optional[int]:
    parsed = _parse_timestamp(value)
    if parsed is None:
        return None
    delta = now - parsed
    return max(int(delta.total_seconds() // 86400), 0)


def _pressure_level(value: int, *, soft_limit: int, hard_limit: int) -> str:
    if value >= hard_limit:
        return "high"
    if value >= soft_limit:
        return "medium"
    return "low"


def _pressure_rank(level: str) -> int:
    if level == "high":
        return 2
    if level == "medium":
        return 1
    return 0


def _max_pressure(*levels: str) -> str:
    highest = "low"
    for level in levels:
        if _pressure_rank(level) > _pressure_rank(highest):
            highest = level
    return highest


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _task_runtime_dir(base: Path) -> Path:
    return _runtime_dir(base) / TASK_RUNTIME_DIR_NAME


def _rule_runs_dir(base: Path) -> Path:
    return _runtime_dir(base) / RULE_RUNS_DIR_NAME


def _request_log_path(base: Path) -> Path:
    return _runtime_dir(base) / REQUEST_LOG_FILE_NAME


def _journal_path(base: Path) -> Path:
    return _runtime_dir(base) / JOURNAL_FILE_NAME


def _directory_size(path: Path) -> tuple[int, int]:
    if not path.exists():
        return 0, 0
    total_size = 0
    file_count = 0
    for child in path.rglob("*"):
        if not child.is_file():
            continue
        try:
            total_size += child.stat().st_size
            file_count += 1
        except OSError:
            continue
    return total_size, file_count


def _load_journal_entry_count(base: Path) -> int:
    path = _journal_path(base)
    if not path.exists():
        return 0
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    return len(payload) if isinstance(payload, list) else 0


def _load_rule_run_records(base: Path) -> List[Dict[str, object]]:
    runs_dir = _rule_runs_dir(base)
    if not runs_dir.exists():
        return []
    records: List[Dict[str, object]] = []
    for path in runs_dir.glob("*.json"):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            records.append(payload)
    records.sort(
        key=lambda payload: str(payload.get("completed_at") or payload.get("created_at") or ""),
        reverse=True,
    )
    return records


def _log_pressure_profile(
    *,
    count: int,
    size_bytes: int,
    count_soft_limit: int,
    count_hard_limit: int,
    size_soft_limit: int,
    size_hard_limit: int,
    size_rotation_reason: str,
    count_rotation_reason: str,
    keep_reason: str,
) -> Dict[str, str]:
    count_pressure = _pressure_level(
        count,
        soft_limit=count_soft_limit,
        hard_limit=count_hard_limit,
    )
    size_pressure = _pressure_level(
        size_bytes,
        soft_limit=size_soft_limit,
        hard_limit=size_hard_limit,
    )
    pressure = _max_pressure(count_pressure, size_pressure)
    retention_action = "rotate" if pressure in {"medium", "high"} else "keep"
    if retention_action == "rotate":
        reason = (
            size_rotation_reason
            if _pressure_rank(size_pressure) >= _pressure_rank(count_pressure)
            else count_rotation_reason
        )
    else:
        reason = keep_reason
    return {
        "count_pressure": count_pressure,
        "size_pressure": size_pressure,
        "pressure": pressure,
        "retention_action": retention_action,
        "reason": reason,
    }


def _asset_item(
    *,
    asset_id: str,
    asset_type: str,
    name: str,
    lifecycle_stage: str,
    retention_action: str,
    status: str,
    last_active_at: object = "",
    updated_at: object = "",
    reason: str = "",
    details: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    return {
        "asset_id": asset_id,
        "asset_type": asset_type,
        "name": name,
        "lifecycle_stage": lifecycle_stage,
        "retention_action": retention_action,
        "status": status,
        "last_active_at": str(last_active_at or ""),
        "updated_at": str(updated_at or ""),
        "reason": reason,
        "details": dict(details or {}),
    }


def _rule_asset_items(rules: List[Dict[str, object]], *, now: datetime) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    for rule in rules:
        last_execution = rule.get("last_execution", {})
        last_run = rule.get("last_run", {})
        last_active_at = ""
        if isinstance(last_execution, dict) and last_execution.get("completed_at"):
            last_active_at = str(last_execution.get("completed_at"))
        elif isinstance(last_run, dict) and last_run.get("completed_at"):
            last_active_at = str(last_run.get("completed_at"))
        else:
            last_active_at = str(rule.get("updated_at", ""))
        age_days = _age_days(last_active_at, now=now)
        enabled = bool(rule.get("enabled"))
        if enabled:
            lifecycle_stage = "active"
            retention_action = "keep"
            status = "enabled"
            reason = "Rule is enabled for ongoing use."
        elif age_days is not None and age_days >= RULE_STALE_AFTER_DAYS:
            lifecycle_stage = "stale"
            retention_action = "archive"
            status = "disabled"
            reason = "Rule is disabled and has been idle long enough to archive."
        else:
            lifecycle_stage = "idle"
            retention_action = "keep"
            status = "disabled"
            reason = "Rule is disabled but still recent enough to keep online."
        items.append(
            _asset_item(
                asset_id=f"rule:{rule.get('name', '')}",
                asset_type="rule",
                name=str(rule.get("name", "")),
                lifecycle_stage=lifecycle_stage,
                retention_action=retention_action,
                status=status,
                last_active_at=last_active_at,
                updated_at=rule.get("updated_at"),
                reason=reason,
                details={
                    "current_version": rule.get("current_version"),
                    "version_count": rule.get("version_count"),
                    "enabled": enabled,
                    "schedule": dict(rule.get("schedule", {})) if isinstance(rule.get("schedule"), dict) else {},
                },
            )
        )
    return items


def _template_asset_items(templates: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return [
        _asset_item(
            asset_id=f"template:{template.get('name', '')}",
            asset_type="template",
            name=str(template.get("name", "")),
            lifecycle_stage="builtin",
            retention_action="keep",
            status="available",
            reason="Builtin template remains available as a reusable asset.",
            details={
                "action": template.get("action"),
                "resource_type": template.get("resource_type"),
                "risk_level": template.get("risk_level"),
            },
        )
        for template in templates
    ]


def _task_asset_items(task_records: List[Any], *, now: datetime) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    for record in task_records:
        age_days = _age_days(record.updated_at or record.created_at, now=now)
        if record.status == "paused":
            lifecycle_stage = "attention"
            retention_action = "keep"
            reason = "Paused task still needs recovery or operator follow-up."
        elif record.status in {"failed", "error", "blocked", "partial_failed"}:
            lifecycle_stage = "attention"
            retention_action = "keep"
            reason = "Task ended in a degraded state and should stay available for diagnosis."
        elif age_days is not None and age_days >= SYSTEM_ARCHIVE_AFTER_DAYS:
            lifecycle_stage = "archivable"
            retention_action = "archive"
            reason = "Terminal task runtime is old enough to archive."
        else:
            lifecycle_stage = "active"
            retention_action = "keep"
            reason = "Task runtime is still recent or operationally relevant."
        items.append(
            _asset_item(
                asset_id=f"task:{record.task_id}",
                asset_type="task_runtime",
                name=record.task_id,
                lifecycle_stage=lifecycle_stage,
                retention_action=retention_action,
                status=record.status,
                last_active_at=record.updated_at or record.created_at,
                updated_at=record.updated_at,
                reason=reason,
                details={
                    "action": record.action,
                    "resource_type": record.resource_type,
                    "summary": record.summary,
                    "rollback_supported": record.rollback_supported,
                    "total_steps": record.total_steps,
                },
            )
        )
    return items


def _rule_run_asset_items(rule_runs: List[Dict[str, object]], *, now: datetime) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    for run in rule_runs:
        completed_at = run.get("completed_at") or run.get("created_at")
        age_days = _age_days(completed_at, now=now)
        status = str(run.get("status", ""))
        if status in {"blocked", "failed", "error", "partial_failed"}:
            lifecycle_stage = "attention"
            retention_action = "keep"
            reason = "Rule run is valuable for follow-up and diagnosis."
        elif age_days is not None and age_days >= SYSTEM_ARCHIVE_AFTER_DAYS:
            lifecycle_stage = "archivable"
            retention_action = "archive"
            reason = "Historical rule run is old enough to archive."
        else:
            lifecycle_stage = "active"
            retention_action = "keep"
            reason = "Recent rule run remains part of the active audit trail."
        items.append(
            _asset_item(
                asset_id=f"rule_run:{run.get('run_id', '')}",
                asset_type="rule_run",
                name=str(run.get("rule_name", "")),
                lifecycle_stage=lifecycle_stage,
                retention_action=retention_action,
                status=status,
                last_active_at=completed_at,
                updated_at=completed_at,
                reason=reason,
                details={
                    "run_id": run.get("run_id"),
                    "task_id": run.get("task_id"),
                    "trigger": run.get("trigger"),
                    "target_count": run.get("target_count"),
                },
            )
        )
    return items


def _log_asset_item(
    *,
    asset_type: str,
    name: str,
    count: int,
    size_bytes: int,
    status: str,
    reason: str,
    retention_action: str,
) -> Dict[str, object]:
    return _asset_item(
        asset_id=f"{asset_type}:{name}",
        asset_type=asset_type,
        name=name,
        lifecycle_stage="attention" if retention_action != "keep" else "active",
        retention_action=retention_action,
        status=status,
        reason=reason,
        details={"count": count, "size_bytes": size_bytes},
    )


def _build_asset_items(snapshot: Dict[str, object]) -> List[Dict[str, object]]:
    now = snapshot["now"]
    request_log_size = snapshot["request_log_size_bytes"]
    request_count = len(snapshot["request_records"])
    request_log_profile = _log_pressure_profile(
        count=request_count,
        size_bytes=request_log_size,
        count_soft_limit=REQUEST_LOG_SOFT_LIMIT,
        count_hard_limit=REQUEST_LOG_HARD_LIMIT,
        size_soft_limit=REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES,
        size_hard_limit=REQUEST_LOG_SIZE_HARD_LIMIT_BYTES,
        size_rotation_reason="Request log file is large enough that rotation should be planned.",
        count_rotation_reason="Request log volume is large enough that rotation should be planned.",
        keep_reason="Request log volume is within the active operating envelope.",
    )

    journal_entry_count = snapshot["journal_entry_count"]
    journal_profile = _log_pressure_profile(
        count=journal_entry_count,
        size_bytes=snapshot["journal_size_bytes"],
        count_soft_limit=JOURNAL_ENTRY_SOFT_LIMIT,
        count_hard_limit=JOURNAL_ENTRY_HARD_LIMIT,
        size_soft_limit=JOURNAL_SIZE_SOFT_LIMIT_BYTES,
        size_hard_limit=JOURNAL_SIZE_HARD_LIMIT_BYTES,
        size_rotation_reason="Operation journal file is large enough that rotation should be planned.",
        count_rotation_reason="Operation journal is large enough that archival cleanup should be planned.",
        keep_reason="Operation journal remains within the active operating envelope.",
    )

    items = []
    items.extend(_rule_asset_items(snapshot["rules"], now=now))
    items.extend(_template_asset_items(snapshot["templates"]))
    items.extend(_task_asset_items(snapshot["task_records"], now=now))
    items.extend(_rule_run_asset_items(snapshot["rule_runs"], now=now))
    items.append(
        _log_asset_item(
            asset_type="request_log",
            name=REQUEST_LOG_FILE_NAME,
            count=request_count,
            size_bytes=request_log_size,
            status=request_log_profile["pressure"],
            reason=request_log_profile["reason"],
            retention_action=request_log_profile["retention_action"],
        )
    )
    items.append(
        _log_asset_item(
            asset_type="journal",
            name=JOURNAL_FILE_NAME,
            count=journal_entry_count,
            size_bytes=snapshot["journal_size_bytes"],
            status=journal_profile["pressure"],
            reason=journal_profile["reason"],
            retention_action=journal_profile["retention_action"],
        )
    )
    return items


def _asset_summary(items: List[Dict[str, object]]) -> Dict[str, object]:
    by_type: Counter[str] = Counter()
    by_stage: Counter[str] = Counter()
    by_action: Counter[str] = Counter()
    for item in items:
        by_type[str(item.get("asset_type", ""))] += 1
        by_stage[str(item.get("lifecycle_stage", ""))] += 1
        by_action[str(item.get("retention_action", ""))] += 1
    return {
        "asset_count": len(items),
        "active_asset_count": by_stage.get("active", 0) + by_stage.get("builtin", 0) + by_stage.get("idle", 0),
        "attention_asset_count": by_stage.get("attention", 0),
        "archivable_asset_count": by_stage.get("archivable", 0) + by_stage.get("stale", 0),
        "asset_type_counts": dict(by_type),
        "lifecycle_stage_counts": dict(by_stage),
        "retention_action_counts": dict(by_action),
    }


def _boundary_payload(base: Path, governance_config: GovernanceConfig) -> Dict[str, object]:
    allowed_roots = [str(root) for root in resolve_allowed_roots(governance_config, base)]
    workspace_allowed = any(base.is_relative_to(Path(root)) for root in map(Path, allowed_roots)) if allowed_roots else True
    runtime_protected = (
        RUNTIME_DIR_NAME in set(governance_config.protected_names)
        or governance_config.protect_hidden_paths
    )
    findings: List[str] = []
    if not workspace_allowed:
        findings.append("Base directory is outside the configured allowed workspace roots.")
    if not governance_config.protect_hidden_paths:
        findings.append("Hidden path protection is disabled.")
    if not runtime_protected:
        findings.append("Runtime directory protection is not explicitly enforced.")
    return {
        "safe": not findings,
        "status": "ready" if not findings else "degraded",
        "allowed_roots": allowed_roots,
        "workspace_allowed": workspace_allowed,
        "runtime_protected": runtime_protected,
        "protect_hidden_paths": governance_config.protect_hidden_paths,
        "protected_paths": list(governance_config.protected_paths),
        "protected_names": list(governance_config.protected_names),
        "budgets": governance_config.budgets.to_dict(),
        "findings": findings,
    }


def _capacity_payload(snapshot: Dict[str, object], asset_items: List[Dict[str, object]]) -> Dict[str, object]:
    runtime_size_pressure = _pressure_level(
        snapshot["runtime_size_bytes"],
        soft_limit=RUNTIME_SIZE_SOFT_LIMIT_BYTES,
        hard_limit=RUNTIME_SIZE_HARD_LIMIT_BYTES,
    )
    task_pressure = _pressure_level(
        len(snapshot["task_records"]),
        soft_limit=TASK_RUNTIME_SOFT_LIMIT,
        hard_limit=TASK_RUNTIME_HARD_LIMIT,
    )
    rule_run_pressure = _pressure_level(
        snapshot["rule_run_count"],
        soft_limit=RULE_RUN_SOFT_LIMIT,
        hard_limit=RULE_RUN_HARD_LIMIT,
    )
    request_log_profile = _log_pressure_profile(
        count=len(snapshot["request_records"]),
        size_bytes=snapshot["request_log_size_bytes"],
        count_soft_limit=REQUEST_LOG_SOFT_LIMIT,
        count_hard_limit=REQUEST_LOG_HARD_LIMIT,
        size_soft_limit=REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES,
        size_hard_limit=REQUEST_LOG_SIZE_HARD_LIMIT_BYTES,
        size_rotation_reason="Request log file is large enough that rotation should be planned.",
        count_rotation_reason="Request log volume is large enough that rotation should be planned.",
        keep_reason="Request log volume is within the active operating envelope.",
    )
    journal_profile = _log_pressure_profile(
        count=snapshot["journal_entry_count"],
        size_bytes=snapshot["journal_size_bytes"],
        count_soft_limit=JOURNAL_ENTRY_SOFT_LIMIT,
        count_hard_limit=JOURNAL_ENTRY_HARD_LIMIT,
        size_soft_limit=JOURNAL_SIZE_SOFT_LIMIT_BYTES,
        size_hard_limit=JOURNAL_SIZE_HARD_LIMIT_BYTES,
        size_rotation_reason="Operation journal file is large enough that rotation should be planned.",
        count_rotation_reason="Operation journal is large enough that archival cleanup should be planned.",
        keep_reason="Operation journal remains within the active operating envelope.",
    )
    pressure_level = _max_pressure(
        runtime_size_pressure,
        task_pressure,
        rule_run_pressure,
        request_log_profile["pressure"],
        journal_profile["pressure"],
    )

    archivable_asset_count = sum(
        1
        for item in asset_items
        if item.get("retention_action") in {"archive", "rotate"}
    )
    recommendations: List[str] = []
    if runtime_size_pressure in {"medium", "high"}:
        recommendations.append("Runtime storage is growing; archive historical records or rotate logs.")
    if request_log_profile["pressure"] in {"medium", "high"}:
        recommendations.append("Request log volume is elevated; plan rotation to keep diagnostics lightweight.")
    if archivable_asset_count:
        recommendations.append(f"{archivable_asset_count} asset(s) are ready for archive or rotation.")

    return {
        "pressure_level": pressure_level,
        "cleanup_needed": pressure_level in {"medium", "high"} or archivable_asset_count > 0,
        "runtime_size_bytes": snapshot["runtime_size_bytes"],
        "runtime_file_count": snapshot["runtime_file_count"],
        "rule_count": len(snapshot["rules"]),
        "template_count": len(snapshot["templates"]),
        "task_runtime_count": len(snapshot["task_records"]),
        "rule_run_count": snapshot["rule_run_count"],
        "request_count": len(snapshot["request_records"]),
        "journal_entry_count": snapshot["journal_entry_count"],
        "request_log_size_bytes": snapshot["request_log_size_bytes"],
        "journal_size_bytes": snapshot["journal_size_bytes"],
        "pressure": {
            "runtime_size": runtime_size_pressure,
            "task_runtimes": task_pressure,
            "rule_runs": rule_run_pressure,
            "request_log": request_log_profile["pressure"],
            "journal": journal_profile["pressure"],
        },
        "pressure_detail": {
            "request_log_count": request_log_profile["count_pressure"],
            "request_log_size": request_log_profile["size_pressure"],
            "journal_count": journal_profile["count_pressure"],
            "journal_size": journal_profile["size_pressure"],
        },
        "recommendations": recommendations,
    }


def _retention_payload(asset_items: List[Dict[str, object]]) -> Dict[str, object]:
    archive_candidates = [
        item for item in asset_items if item.get("retention_action") == "archive"
    ]
    rotation_candidates = [
        item for item in asset_items if item.get("retention_action") == "rotate"
    ]
    return {
        "archive_candidate_count": len(archive_candidates),
        "rotation_candidate_count": len(rotation_candidates),
        "archive_candidates": archive_candidates[:50],
        "rotation_candidates": rotation_candidates[:20],
        "policies": {
            "archive_after_days": SYSTEM_ARCHIVE_AFTER_DAYS,
            "stale_rule_after_days": RULE_STALE_AFTER_DAYS,
            "request_log_soft_limit": REQUEST_LOG_SOFT_LIMIT,
            "request_log_hard_limit": REQUEST_LOG_HARD_LIMIT,
            "request_log_size_soft_limit_bytes": REQUEST_LOG_SIZE_SOFT_LIMIT_BYTES,
            "request_log_size_hard_limit_bytes": REQUEST_LOG_SIZE_HARD_LIMIT_BYTES,
            "journal_size_soft_limit_bytes": JOURNAL_SIZE_SOFT_LIMIT_BYTES,
            "journal_size_hard_limit_bytes": JOURNAL_SIZE_HARD_LIMIT_BYTES,
        },
    }


def _stability_payload(snapshot: Dict[str, object]) -> Dict[str, object]:
    recent_tasks = snapshot["recent_tasks"]
    rule_runs = snapshot["rule_runs"]
    paused_task_count = sum(1 for task in recent_tasks if str(task.get("status", "")) == "paused")
    failed_task_count = sum(1 for task in recent_tasks if str(task.get("status", "")) in {"failed", "error", "blocked", "partial_failed"})
    duplicate_rule_run_count = sum(1 for run in rule_runs if str(run.get("status", "")) == "skipped_duplicate")
    blocked_rule_run_count = sum(1 for run in rule_runs if str(run.get("status", "")) == "blocked")
    recoverable_task_count = sum(
        1
        for task in recent_tasks
        if bool(task.get("undoable"))
        or bool(task.get("can_redo"))
        or bool(task.get("can_replay"))
        or bool((task.get("runtime", {}) if isinstance(task.get("runtime"), dict) else {}).get("rollback_supported"))
    )
    task_count = len(recent_tasks)
    recovery_coverage = recoverable_task_count / task_count if task_count else 1.0
    reasons: List[str] = []
    status = "stable"
    if paused_task_count or failed_task_count or blocked_rule_run_count:
        status = "watch"
        reasons.append("There are paused, failed, or blocked executions that still need follow-up.")
    if recovery_coverage < 0.5:
        status = "degraded"
        reasons.append("Recovery coverage across recent tasks is lower than expected.")
    return {
        "status": status,
        "paused_task_count": paused_task_count,
        "failed_task_count": failed_task_count,
        "blocked_rule_run_count": blocked_rule_run_count,
        "duplicate_rule_run_count": duplicate_rule_run_count,
        "rule_run_count": snapshot["rule_run_count"],
        "recoverable_task_count": recoverable_task_count,
        "task_count": task_count,
        "recovery_coverage_ratio": round(recovery_coverage, 4),
        "reasons": reasons,
    }


def _distribution_payload(
    *,
    inbox: Dict[str, object],
    user_report: Dict[str, object],
    capacity: Dict[str, object],
    boundaries: Dict[str, object],
    stability: Dict[str, object],
) -> Dict[str, object]:
    inbox_items = inbox.get("items", []) if isinstance(inbox, dict) else []
    highlights = user_report.get("highlights", []) if isinstance(user_report, dict) else []
    workbench_collaboration = {}
    if isinstance(user_report, dict):
        sections = user_report.get("sections", {})
        if isinstance(sections, dict):
            workbench_collaboration = sections.get("collaboration", {})
    collaboration_summary = (
        workbench_collaboration.get("summary", {})
        if isinstance(workbench_collaboration, dict)
        else {}
    )
    inbox_recovery_delivery_count = 0
    for item in inbox_items:
        if not isinstance(item, dict):
            continue
        collaboration = item.get("collaboration", {})
        if not isinstance(collaboration, dict):
            continue
        delivery = collaboration.get("delivery", {})
        if not isinstance(delivery, dict):
            continue
        if str(delivery.get("primary_channel", "")) == "recovery_center":
            inbox_recovery_delivery_count += 1
    alerts: List[Dict[str, object]] = []
    if capacity.get("cleanup_needed"):
        alerts.append(
            {
                "kind": "capacity",
                "severity": capacity.get("pressure_level"),
                "message": "Capacity pressure or archival backlog requires attention.",
            }
        )
    if not boundaries.get("safe", True):
        alerts.append(
            {
                "kind": "boundaries",
                "severity": boundaries.get("status"),
                "message": "Workspace or runtime boundaries need verification.",
            }
        )
    if stability.get("status") != "stable":
        alerts.append(
            {
                "kind": "stability",
                "severity": stability.get("status"),
                "message": "Long-running stability signals need follow-up.",
            }
        )
    recovery_pending_count = int(collaboration_summary.get("recovery_pending_count", 0) or 0)
    pending_delivery_count = len(inbox_items) + len(alerts) + max(
        recovery_pending_count - inbox_recovery_delivery_count,
        0,
    )
    return {
        "status": "pending" if pending_delivery_count else "quiet",
        "pending_delivery_count": pending_delivery_count,
        "channels": [
            {
                "channel": "workbench_inbox",
                "status": "pending" if inbox_items else "quiet",
                "item_count": len(inbox_items),
            },
            {
                "channel": "user_report",
                "status": "ready",
                "highlight_count": len(highlights),
            },
            {
                "channel": "system_dashboard",
                "status": "pending" if alerts else "ready",
                "alert_count": len(alerts),
            },
        ],
        "alerts": alerts,
        "delivery": {
            "queue_counts": dict(collaboration_summary.get("queue_counts", {}))
            if isinstance(collaboration_summary.get("queue_counts"), dict)
            else {},
            "primary_channel_counts": dict(collaboration_summary.get("primary_channel_counts", {}))
            if isinstance(collaboration_summary.get("primary_channel_counts"), dict)
            else {},
            "assignee_role_counts": dict(collaboration_summary.get("assignee_role_counts", {}))
            if isinstance(collaboration_summary.get("assignee_role_counts"), dict)
            else {},
            "workspace_counts": dict(collaboration_summary.get("workspace_counts", {}))
            if isinstance(collaboration_summary.get("workspace_counts"), dict)
            else {},
            "approval_pending_count": collaboration_summary.get("approval_pending_count", 0),
            "recovery_pending_count": collaboration_summary.get("recovery_pending_count", 0),
            "shareable_count": collaboration_summary.get("shareable_count", 0),
        },
    }


def _system_snapshot(base: Path, *, governance_config: Optional[GovernanceConfig] = None) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    config = governance_config or load_governance_config()
    now = datetime.now(timezone.utc)
    rules_result = list_rules(normalized_base)
    templates_result = list_templates(normalized_base)
    rule_runs = _load_rule_run_records(normalized_base)
    recent_tasks_result = list_recent_tasks(normalized_base, limit=SYSTEM_LIST_LIMIT, action="show")
    task_records = list_task_runtime_records(normalized_base)
    request_records = read_request_log(normalized_base)
    memory_records = read_recent_memory_records(normalized_base, limit=SYSTEM_LIST_LIMIT)
    runtime_size_bytes, runtime_file_count = _directory_size(_runtime_dir(normalized_base))
    request_log_path = _request_log_path(normalized_base)
    journal_path = _journal_path(normalized_base)

    return {
        "base": normalized_base,
        "governance_config": config,
        "now": now,
        "rules": rules_result.metadata.get("rules", []) if rules_result.success else [],
        "templates": templates_result.metadata.get("templates", []) if templates_result.success else [],
        "rule_runs": rule_runs,
        "rule_run_count": len(rule_runs),
        "recent_tasks": recent_tasks_result.metadata.get("tasks", []) if recent_tasks_result.success else [],
        "task_records": task_records,
        "request_records": request_records,
        "memory_records": memory_records,
        "runtime_size_bytes": runtime_size_bytes,
        "runtime_file_count": runtime_file_count,
        "request_log_size_bytes": request_log_path.stat().st_size if request_log_path.exists() else 0,
        "journal_size_bytes": journal_path.stat().st_size if journal_path.exists() else 0,
        "journal_entry_count": _load_journal_entry_count(normalized_base),
        "health": build_health_report(normalized_base, governance_config=config).metadata.get("health", {}),
        "metrics": build_metrics_report(normalized_base).metadata.get("metrics", {}),
        "inbox": build_inbox_view(normalized_base).metadata.get("inbox", {}),
        "workbench": build_workbench_report(normalized_base).metadata.get("workbench", {}),
        "user_report": build_user_report(normalized_base).metadata.get("report", {}),
        "interop": build_external_interop_report(normalized_base).metadata.get("interop", {}),
        "orchestration": build_orchestration_report(normalized_base).metadata.get("orchestration", {}),
    }


def build_capacity_report(base: Path) -> OperationResult:
    snapshot = _system_snapshot(base)
    asset_items = _build_asset_items(snapshot)
    capacity = _capacity_payload(snapshot, asset_items)
    return OperationResult(
        action="show",
        success=True,
        message="Loaded system capacity report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata={"capacity": capacity},
    )


def build_asset_catalog(base: Path) -> OperationResult:
    snapshot = _system_snapshot(base)
    asset_items = _build_asset_items(snapshot)
    metadata = {
        "assets": {
            "items": asset_items,
            "summary": _asset_summary(asset_items),
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded asset catalog with {len(asset_items)} asset(s).",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_retention_report(base: Path) -> OperationResult:
    snapshot = _system_snapshot(base)
    asset_items = _build_asset_items(snapshot)
    retention = _retention_payload(asset_items)
    return OperationResult(
        action="show",
        success=True,
        message="Loaded retention and archival report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata={"retention": retention},
    )


def build_boundary_report(base: Path, governance_config: Optional[GovernanceConfig] = None) -> OperationResult:
    normalized_base = resolve_base(str(base))
    config = governance_config or load_governance_config()
    boundaries = _boundary_payload(normalized_base, config)
    return OperationResult(
        action="show",
        success=True,
        message="Loaded boundary and permission report.",
        changed=False,
        path=str(normalized_base),
        metadata={"boundaries": boundaries},
    )


def build_distribution_report(base: Path, governance_config: Optional[GovernanceConfig] = None) -> OperationResult:
    snapshot = _system_snapshot(base, governance_config=governance_config)
    asset_items = _build_asset_items(snapshot)
    capacity = _capacity_payload(snapshot, asset_items)
    boundaries = _boundary_payload(snapshot["base"], snapshot["governance_config"])
    stability = _stability_payload(snapshot)
    distribution = _distribution_payload(
        inbox=snapshot["inbox"],
        user_report=snapshot["user_report"],
        capacity=capacity,
        boundaries=boundaries,
        stability=stability,
    )
    return OperationResult(
        action="show",
        success=True,
        message="Loaded result distribution report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata={"distribution": distribution},
    )


def build_stability_report(base: Path, governance_config: Optional[GovernanceConfig] = None) -> OperationResult:
    snapshot = _system_snapshot(base, governance_config=governance_config)
    stability = _stability_payload(snapshot)
    return OperationResult(
        action="show",
        success=True,
        message="Loaded long-term stability report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata={"stability": stability},
    )


def build_system_dashboard(base: Path, governance_config: Optional[GovernanceConfig] = None) -> OperationResult:
    snapshot = _system_snapshot(base, governance_config=governance_config)
    asset_items = _build_asset_items(snapshot)
    asset_summary = _asset_summary(asset_items)
    capacity = _capacity_payload(snapshot, asset_items)
    retention = _retention_payload(asset_items)
    boundaries = _boundary_payload(snapshot["base"], snapshot["governance_config"])
    stability = _stability_payload(snapshot)
    distribution = _distribution_payload(
        inbox=snapshot["inbox"],
        user_report=snapshot["user_report"],
        capacity=capacity,
        boundaries=boundaries,
        stability=stability,
    )

    health_status = "ready"
    if not boundaries["safe"] or stability["status"] == "degraded":
        health_status = "degraded"
    elif capacity["pressure_level"] in {"medium", "high"} or distribution["pending_delivery_count"]:
        health_status = "watch"

    recommendations: List[str] = []
    recommendations.extend(capacity.get("recommendations", []))
    recommendations.extend(boundaries.get("findings", []))
    recommendations.extend(stability.get("reasons", []))
    memory_summary = read_memory_summary_payload(snapshot["base"])
    memory_health = read_memory_health_payload(snapshot["base"])
    memory_retention = read_memory_retention_payload(snapshot["base"])

    metadata = {
        "system": {
            "summary": {
                "health_status": health_status,
                "healthy": health_status == "ready",
                "capacity_pressure": capacity["pressure_level"],
                "cleanup_needed": capacity["cleanup_needed"],
                "boundary_safe": boundaries["safe"],
                "active_asset_count": asset_summary["active_asset_count"],
                "archivable_asset_count": asset_summary["archivable_asset_count"],
                "pending_delivery_count": distribution["pending_delivery_count"],
                "external_handoff_count": snapshot["interop"].get("summary", {}).get("pending_handoff_count", 0)
                if isinstance(snapshot["interop"], dict)
                else 0,
                "orchestration_handoff_count": snapshot["orchestration"].get("summary", {}).get("pending_handoff_count", 0)
                if isinstance(snapshot["orchestration"], dict)
                else 0,
                "memory_record_count": memory_summary["record_count"],
            },
            "health": {
                **snapshot["health"],
                "capacity_pressure": capacity["pressure_level"],
                "cleanup_needed": capacity["cleanup_needed"],
                "boundary_safe": boundaries["safe"],
                "stability_status": stability["status"],
            },
            "memory": {
                "summary": {
                    "record_count": memory_summary["record_count"],
                    "type_counts": dict(memory_summary["type_counts"]),
                    "status_counts": dict(memory_summary["status_counts"]),
                    "outcome_counts": dict(memory_summary["outcome_counts"]),
                },
                "recent": summarize_memory_records(snapshot["memory_records"], limit=10),
                "recent_activity": list(memory_summary["recent_activity"]),
                "growth": dict(memory_summary["growth"]),
                "health": memory_health,
                "retention": memory_retention,
            },
            "capacity": capacity,
            "assets": {
                "items": asset_items,
                "summary": asset_summary,
            },
            "retention": retention,
            "boundaries": boundaries,
            "distribution": distribution,
            "stability": stability,
            "interop": snapshot["interop"],
            "orchestration": snapshot["orchestration"],
            "metrics": snapshot["metrics"],
            "workbench": {
                "summary": dict(snapshot["workbench"].get("summary", {}))
                if isinstance(snapshot["workbench"], dict)
                else {}
            },
            "recommendations": recommendations,
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message="Loaded system health, capacity, and asset governance dashboard.",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )


def build_system_dashboard_with_memory_exclusions(
    base: Path,
    *,
    governance_config: Optional[GovernanceConfig] = None,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> OperationResult:
    snapshot = _system_snapshot(base, governance_config=governance_config)
    filtered_recent_memory = read_recent_memory_records(
        snapshot["base"],
        limit=SYSTEM_LIST_LIMIT,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    asset_items = _build_asset_items(snapshot)
    asset_summary = _asset_summary(asset_items)
    capacity = _capacity_payload(snapshot, asset_items)
    retention = _retention_payload(asset_items)
    boundaries = _boundary_payload(snapshot["base"], snapshot["governance_config"])
    stability = _stability_payload(snapshot)
    distribution = _distribution_payload(
        inbox=snapshot["inbox"],
        user_report=snapshot["user_report"],
        capacity=capacity,
        boundaries=boundaries,
        stability=stability,
    )

    health_status = "ready"
    if not boundaries["safe"] or stability["status"] == "degraded":
        health_status = "degraded"
    elif capacity["pressure_level"] in {"medium", "high"} or distribution["pending_delivery_count"]:
        health_status = "watch"

    recommendations: List[str] = []
    recommendations.extend(capacity.get("recommendations", []))
    recommendations.extend(boundaries.get("findings", []))
    recommendations.extend(stability.get("reasons", []))
    memory_summary = read_memory_summary_payload(
        snapshot["base"],
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    memory_health = read_memory_health_payload(
        snapshot["base"],
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    memory_retention = read_memory_retention_payload(
        snapshot["base"],
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )

    metadata = {
        "system": {
            "summary": {
                "health_status": health_status,
                "healthy": health_status == "ready",
                "capacity_pressure": capacity["pressure_level"],
                "cleanup_needed": capacity["cleanup_needed"],
                "boundary_safe": boundaries["safe"],
                "active_asset_count": asset_summary["active_asset_count"],
                "archivable_asset_count": asset_summary["archivable_asset_count"],
                "pending_delivery_count": distribution["pending_delivery_count"],
                "external_handoff_count": snapshot["interop"].get("summary", {}).get("pending_handoff_count", 0)
                if isinstance(snapshot["interop"], dict)
                else 0,
                "orchestration_handoff_count": snapshot["orchestration"].get("summary", {}).get("pending_handoff_count", 0)
                if isinstance(snapshot["orchestration"], dict)
                else 0,
                "memory_record_count": memory_summary["record_count"],
            },
            "health": {
                **snapshot["health"],
                "capacity_pressure": capacity["pressure_level"],
                "cleanup_needed": capacity["cleanup_needed"],
                "boundary_safe": boundaries["safe"],
                "stability_status": stability["status"],
            },
            "memory": {
                "summary": {
                    "record_count": memory_summary["record_count"],
                    "type_counts": dict(memory_summary["type_counts"]),
                    "status_counts": dict(memory_summary["status_counts"]),
                    "outcome_counts": dict(memory_summary["outcome_counts"]),
                },
                "recent": summarize_memory_records(filtered_recent_memory, limit=10),
                "recent_activity": list(memory_summary["recent_activity"]),
                "growth": dict(memory_summary["growth"]),
                "health": memory_health,
                "retention": memory_retention,
            },
            "capacity": capacity,
            "assets": {"items": asset_items, "summary": asset_summary},
            "retention": retention,
            "boundaries": boundaries,
            "distribution": distribution,
            "stability": stability,
            "interop": snapshot["interop"],
            "orchestration": snapshot["orchestration"],
            "metrics": snapshot["metrics"],
            "workbench": {
                "summary": dict(snapshot["workbench"].get("summary", {}))
                if isinstance(snapshot["workbench"], dict)
                else {}
            },
            "recommendations": recommendations,
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message="Loaded system health, capacity, and asset governance dashboard.",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )
