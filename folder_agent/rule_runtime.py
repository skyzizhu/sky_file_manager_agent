import hashlib
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional

from folder_core.operations import (
    OperationResult,
    RUNTIME_DIR_NAME,
    _fingerprint_file,
    _fingerprint_folder_tree,
    _read_utf8_text_file,
    resolve_base,
    task_journal_entries,
)

from .executor import build_execution_task, execute_task
from .governance import GovernanceConfig, load_governance_config
from .memory_layer import safe_record_rule_run_memory
from .observability import (
    summarize_execution_payload,
    summarize_plan_payload,
    summarize_policy_payload,
)
from .orchestration_runtime import register_orchestration_run
from .planner import build_plan
from .policy import evaluate_plan
from .structured_request import StructuredRequest, StructuredRequestError, validate_structured_request
from .task_catalog import (
    RuleDefinition,
    list_rules,
    load_rule_definition,
    update_rule_runtime_state,
)


RULE_RUNS_DIR_NAME = "rule_runs"


@dataclass(frozen=True)
class RuleRunRecord:
    run_id: str
    rule_name: str
    rule_version: int
    trigger: str
    dry_run: bool
    status: str
    message: str
    created_at: str
    completed_at: str
    target_count: int
    target_fingerprint: str
    duplicate_of_run_id: str = ""
    task_id: str = ""
    plan_summary: Dict[str, object] = None  # type: ignore[assignment]
    policy_summary: Dict[str, object] = None  # type: ignore[assignment]
    execution_summary: Dict[str, object] = None  # type: ignore[assignment]
    report: Dict[str, object] = None  # type: ignore[assignment]

    def to_dict(self) -> Dict[str, object]:
        return {
            "run_id": self.run_id,
            "rule_name": self.rule_name,
            "rule_version": self.rule_version,
            "trigger": self.trigger,
            "dry_run": self.dry_run,
            "status": self.status,
            "message": self.message,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "target_count": self.target_count,
            "target_fingerprint": self.target_fingerprint,
            "duplicate_of_run_id": self.duplicate_of_run_id,
            "task_id": self.task_id,
            "plan_summary": dict(self.plan_summary or {}),
            "policy_summary": dict(self.policy_summary or {}),
            "execution_summary": dict(self.execution_summary or {}),
            "report": dict(self.report or {}),
        }


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _rule_runs_dir(base: Path) -> Path:
    return resolve_base(str(base)) / RUNTIME_DIR_NAME / RULE_RUNS_DIR_NAME


def _rule_run_path(base: Path, run_id: str) -> Path:
    return _rule_runs_dir(base) / f"{run_id}.json"


def _load_rule_request(definition: RuleDefinition) -> StructuredRequest:
    try:
        return validate_structured_request(StructuredRequest(**definition.request))
    except (TypeError, StructuredRequestError) as exc:
        raise StructuredRequestError(
            f"Rule {definition.name} is malformed: {exc}",
            code="invalid_structured_payload",
            field_name="target",
        ) from exc


def _rule_target_list(plan_payload: Dict[str, object]) -> List[str]:
    steps = plan_payload.get("steps", [])
    if not isinstance(steps, list):
        return []
    for step in reversed(steps):
        if not isinstance(step, dict):
            continue
        arguments = step.get("arguments", {})
        if not isinstance(arguments, dict):
            continue
        target_list = arguments.get("target_list")
        if isinstance(target_list, list):
            return [str(item) for item in target_list if isinstance(item, str)]
    for step in steps:
        if not isinstance(step, dict):
            continue
        arguments = step.get("arguments", {})
        if not isinstance(arguments, dict):
            continue
        preview_targets = arguments.get("preview_targets")
        if isinstance(preview_targets, list):
            return [str(item) for item in preview_targets if isinstance(item, str)]
    return []


def _target_fingerprint(
    *,
    definition: RuleDefinition,
    request: StructuredRequest,
    plan_payload: Dict[str, object],
    targets: List[str],
) -> str:
    payload = {
        "rule_name": definition.name,
        "rule_version": definition.current_version,
        "request": request.to_dict(),
        "plan_action": plan_payload.get("action"),
        "targets": list(targets),
    }
    serialized = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _persist_rule_run(base: Path, record: RuleRunRecord) -> None:
    runs_dir = _rule_runs_dir(base)
    runs_dir.mkdir(parents=True, exist_ok=True)
    path = _rule_run_path(base, record.run_id)
    temp_path = path.with_suffix(".json.tmp")
    temp_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
    temp_path.replace(path)
    safe_record_rule_run_memory(base, record.to_dict())


def _load_rule_run(base: Path, path: Path) -> Optional[Dict[str, object]]:
    del base
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def list_rule_runs(base: Path, *, rule_name: Optional[str] = None, limit: int = 20) -> OperationResult:
    normalized_base = resolve_base(str(base))
    runs_dir = _rule_runs_dir(normalized_base)
    if not runs_dir.exists():
        return OperationResult(
            action="list",
            success=True,
            message="Listed 0 rule run(s).",
            path=str(runs_dir),
            items=0,
            metadata={"runs": [], "run_count": 0},
        )
    records: List[Dict[str, object]] = []
    for path in runs_dir.glob("*.json"):
        payload = _load_rule_run(normalized_base, path)
        if payload is None:
            continue
        if rule_name and payload.get("rule_name") != rule_name:
            continue
        records.append(payload)
    records.sort(
        key=lambda payload: str(payload.get("completed_at") or payload.get("created_at") or ""),
        reverse=True,
    )
    records = records[:limit]
    return OperationResult(
        action="list",
        success=True,
        message=f"Listed {len(records)} rule run(s).",
        path=str(runs_dir),
        items=len(records),
        metadata={"runs": records, "run_count": len(records)},
    )


def show_rule_run(base: Path, run_id: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    if not isinstance(run_id, str) or not run_id.strip():
        return OperationResult(
            action="show",
            success=False,
            message="Rule run lookup requires a non-empty run_id.",
            path=str(_rule_runs_dir(normalized_base)),
        )
    path = _rule_run_path(normalized_base, run_id.strip())
    if not path.exists():
        return OperationResult(
            action="show",
            success=False,
            message=f"Rule run not found: {run_id.strip()}",
            path=str(path),
        )
    payload = _load_rule_run(normalized_base, path)
    if payload is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"Failed to load rule run {run_id.strip()}.",
            path=str(path),
        )
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded rule run {run_id.strip()}.",
        path=str(path),
        metadata={"run": payload},
    )


def _safe_runtime_path(base: Path, raw_path: object) -> Optional[Path]:
    if not isinstance(raw_path, str) or not raw_path:
        return None
    path = Path(raw_path).expanduser().resolve(strict=False)
    try:
        path.relative_to(base)
    except ValueError:
        return None
    return path


def _copy_or_create_effect_still_applied(base: Path, entry) -> bool:
    effect_path = _safe_runtime_path(base, entry.recovery_path if entry.action == "copy" else entry.source_path)
    if effect_path is None or not effect_path.exists():
        return False
    if entry.resource_type == "file":
        if not effect_path.is_file():
            return False
        size_bytes, sha256, fingerprint_error = _fingerprint_file(effect_path)
        return (
            fingerprint_error is None
            and size_bytes == entry.copy_size_bytes
            and sha256 == entry.copy_sha256
        )
    if not effect_path.is_dir():
        return False
    manifest, manifest_error = _fingerprint_folder_tree(effect_path)
    return manifest_error is None and manifest == entry.copy_tree_manifest


def _edit_effect_still_applied(base: Path, entry) -> bool:
    source_path = _safe_runtime_path(base, entry.source_path)
    if source_path is None or not source_path.exists() or not source_path.is_file():
        return False
    current_text, read_error = _read_utf8_text_file(source_path)
    return read_error is None and current_text == entry.content_after


def _move_or_rename_effect_still_applied(base: Path, entry) -> bool:
    source_path = _safe_runtime_path(base, entry.source_path)
    recovery_path = _safe_runtime_path(base, entry.recovery_path)
    if source_path is None or recovery_path is None:
        return False
    return not source_path.exists() and recovery_path.exists()


def _delete_effect_still_applied(base: Path, entry) -> bool:
    source_path = _safe_runtime_path(base, entry.source_path)
    return source_path is not None and not source_path.exists()


def _execution_effects_still_applied(base: Path, task_id: str) -> bool:
    entries = task_journal_entries(base, task_id)
    if not entries:
        return False
    for entry in entries:
        if entry.action in {"copy", "create"}:
            if not _copy_or_create_effect_still_applied(base, entry):
                return False
        elif entry.action == "edit":
            if not _edit_effect_still_applied(base, entry):
                return False
        elif entry.action in {"move", "rename"}:
            if not _move_or_rename_effect_still_applied(base, entry):
                return False
        elif entry.action == "delete":
            if not _delete_effect_still_applied(base, entry):
                return False
        else:
            return False
    return True


def _duplicate_execution_run(base: Path, definition: RuleDefinition, fingerprint: str) -> Optional[Dict[str, object]]:
    last_execution = definition.last_execution
    if not isinstance(last_execution, dict):
        return None
    if (
        int(last_execution.get("rule_version", 0) or 0) != definition.current_version
        or str(last_execution.get("target_fingerprint", "")) != fingerprint
    ):
        return None
    status = str(last_execution.get("status", ""))
    if status not in {"executed", "completed"}:
        return None
    task_id = str(last_execution.get("task_id", ""))
    if not task_id or not _execution_effects_still_applied(base, task_id):
        return None
    return last_execution


def _advance_schedule(definition: RuleDefinition) -> Dict[str, object]:
    schedule = dict(definition.schedule)
    interval_minutes = schedule.get("interval_minutes")
    try:
        interval = int(interval_minutes)
    except (TypeError, ValueError):
        return schedule
    if interval <= 0:
        return {}
    schedule["next_run_at"] = (datetime.now(timezone.utc) + timedelta(minutes=interval)).isoformat()
    return schedule


def _rule_run_record(
    *,
    definition: RuleDefinition,
    trigger: str,
    dry_run: bool,
    status: str,
    message: str,
    target_count: int,
    target_fingerprint: str,
    duplicate_of_run_id: str = "",
    task_id: str = "",
    plan_summary: Optional[Dict[str, object]] = None,
    policy_summary: Optional[Dict[str, object]] = None,
    execution_summary: Optional[Dict[str, object]] = None,
    report: Optional[Dict[str, object]] = None,
) -> RuleRunRecord:
    created_at = _timestamp()
    return RuleRunRecord(
        run_id=uuid.uuid4().hex,
        rule_name=definition.name,
        rule_version=definition.current_version,
        trigger=trigger,
        dry_run=dry_run,
        status=status,
        message=message,
        created_at=created_at,
        completed_at=created_at,
        target_count=target_count,
        target_fingerprint=target_fingerprint,
        duplicate_of_run_id=duplicate_of_run_id,
        task_id=task_id,
        plan_summary=dict(plan_summary or {}),
        policy_summary=dict(policy_summary or {}),
        execution_summary=dict(execution_summary or {}),
        report=dict(report or {}),
    )


def run_rule(
    base: Path,
    name: str,
    *,
    dry_run: bool = False,
    trigger: str = "manual",
    governance_config: Optional[GovernanceConfig] = None,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    governance_config = governance_config or load_governance_config()
    definition = load_rule_definition(normalized_base, name)
    if definition is None:
        return OperationResult(
            action="apply",
            success=False,
            message=f"Rule not found: {name.strip()}",
            path=str(normalized_base),
        )
    if trigger == "schedule" and not definition.enabled:
        return OperationResult(
            action="apply",
            success=False,
            message=f"Rule {definition.name} is disabled and cannot run from the scheduler.",
            path=str(normalized_base),
        )
    try:
        request = _load_rule_request(definition)
    except StructuredRequestError as exc:
        return OperationResult(
            action="apply",
            success=False,
            message=str(exc),
            path=str(normalized_base),
        )
    plan = build_plan(request=request, cwd=str(normalized_base), execute=not dry_run, force=False)
    plan_payload = asdict(plan)
    targets = _rule_target_list(plan_payload)
    fingerprint = _target_fingerprint(
        definition=definition,
        request=request,
        plan_payload=plan_payload,
        targets=targets,
    )
    duplicate = None if dry_run else _duplicate_execution_run(normalized_base, definition, fingerprint)
    if duplicate is not None:
        report = {
            "rule_name": definition.name,
            "status": "skipped_duplicate",
            "target_count": len(targets),
            "trigger": trigger,
            "duplicate_of_run_id": duplicate.get("run_id"),
        }
        run_record = _rule_run_record(
            definition=definition,
            trigger=trigger,
            dry_run=False,
            status="skipped_duplicate",
            message=f"Skipped duplicate execution for rule {definition.name}.",
            target_count=len(targets),
            target_fingerprint=fingerprint,
            duplicate_of_run_id=str(duplicate.get("run_id", "")),
            plan_summary=summarize_plan_payload(plan_payload),
            execution_summary={"status": "skipped_duplicate", "task_ids": []},
            report=report,
        )
        _persist_rule_run(normalized_base, run_record)
        update_rule_runtime_state(
            normalized_base,
            definition.name,
            last_run=run_record.to_dict(),
            schedule=_advance_schedule(definition) if trigger == "schedule" else dict(definition.schedule),
        )
        return OperationResult(
            action="apply",
            success=True,
            message=run_record.message,
            path=str(normalized_base),
            metadata={"report": report, "run": run_record.to_dict()},
        )

    decision = evaluate_plan(
        plan,
        approve_risky=definition.enabled,
        governance_config=governance_config,
    )
    policy_summary = summarize_policy_payload(asdict(decision))
    if decision.decision != "allow":
        report = {
            "rule_name": definition.name,
            "status": "blocked",
            "target_count": len(targets),
            "trigger": trigger,
            "reasons": list(decision.reasons),
        }
        run_record = _rule_run_record(
            definition=definition,
            trigger=trigger,
            dry_run=dry_run,
            status="blocked",
            message=" ".join(decision.reasons).strip() or f"Rule {definition.name} was blocked by policy.",
            target_count=len(targets),
            target_fingerprint=fingerprint,
            plan_summary=summarize_plan_payload(plan_payload),
            policy_summary=policy_summary,
            execution_summary={"status": "blocked", "task_ids": []},
            report=report,
        )
        _persist_rule_run(normalized_base, run_record)
        if not dry_run and trigger != "manual":
            try:
                register_orchestration_run(
                    normalized_base,
                    origin_kind="rule",
                    origin_ref=definition.name,
                    request_id=run_record.run_id,
                    execution_payload={"status": "blocked", "message": run_record.message},
                    trigger_source=trigger,
                    metadata={"rule_name": definition.name, "rule_trigger": trigger},
                )
            except OSError:
                pass
        update_rule_runtime_state(
            normalized_base,
            definition.name,
            last_run=run_record.to_dict(),
            schedule=_advance_schedule(definition) if trigger == "schedule" and not dry_run else dict(definition.schedule),
        )
        return OperationResult(
            action="apply",
            success=False,
            message=run_record.message,
            path=str(normalized_base),
            metadata={"report": report, "run": run_record.to_dict()},
        )

    task = build_execution_task(decision.normalized_steps, policy_decision=decision)
    execution_result = execute_task(task, governance_config=governance_config)
    execution_payload = execution_result.to_payload()
    execution_summary = summarize_execution_payload(execution_payload) or {}
    task_id = ""
    task_ids = execution_summary.get("task_ids", [])
    if isinstance(task_ids, list) and task_ids:
        task_id = str(task_ids[0])
    report = {
        "rule_name": definition.name,
        "status": execution_result.status,
        "target_count": len(targets),
        "trigger": trigger,
        "task_id": task_id or None,
        "outcome": execution_summary.get("outcome"),
    }
    run_record = _rule_run_record(
        definition=definition,
        trigger=trigger,
        dry_run=dry_run,
        status=execution_result.status,
        message=execution_result.message,
        target_count=len(targets),
        target_fingerprint=fingerprint,
        task_id=task_id,
        plan_summary=summarize_plan_payload(plan_payload),
        policy_summary=policy_summary,
        execution_summary=execution_summary,
        report=report,
    )
    _persist_rule_run(normalized_base, run_record)
    if not dry_run and (trigger != "manual" or execution_result.status in {"failed", "error", "partial_failed", "blocked"}):
        try:
            register_orchestration_run(
                normalized_base,
                origin_kind="rule",
                origin_ref=definition.name,
                request_id=run_record.run_id,
                execution_payload=execution_payload,
                trigger_source=trigger,
                metadata={"rule_name": definition.name, "rule_trigger": trigger},
            )
        except OSError:
            pass
    update_rule_runtime_state(
        normalized_base,
        definition.name,
        last_run=run_record.to_dict(),
        last_execution=run_record.to_dict() if not dry_run and execution_result.status in {"executed", "completed"} else dict(definition.last_execution),
        schedule=_advance_schedule(definition) if trigger == "schedule" and not dry_run else dict(definition.schedule),
    )
    return OperationResult(
        action="apply",
        success=execution_result.status not in {"failed", "error", "blocked"},
        message=execution_result.message,
        path=str(normalized_base),
        task_id=task_id or None,
        metadata={
            "report": report,
            "run": run_record.to_dict(),
            "execution": execution_payload,
        },
    )


def run_due_rules(
    base: Path,
    *,
    dry_run: bool = False,
    governance_config: Optional[GovernanceConfig] = None,
    now: Optional[datetime] = None,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    governance_config = governance_config or load_governance_config()
    effective_now = now or datetime.now(timezone.utc)
    listed = list_rules(normalized_base)
    rules = listed.metadata.get("rules", [])
    reports: List[Dict[str, object]] = []
    due_count = 0
    executed_count = 0
    blocked_count = 0
    skipped_count = 0
    for payload in rules:
        if not isinstance(payload, dict) or not payload.get("enabled"):
            continue
        schedule = payload.get("schedule", {})
        if not isinstance(schedule, dict) or "interval_minutes" not in schedule:
            continue
        next_run_at = _parse_timestamp(schedule.get("next_run_at"))
        if next_run_at is not None and next_run_at > effective_now:
            continue
        due_count += 1
        result = run_rule(
            normalized_base,
            str(payload.get("name", "")),
            dry_run=dry_run,
            trigger="schedule",
            governance_config=governance_config,
        )
        report = result.metadata.get("report", {}) if isinstance(result.metadata, dict) else {}
        reports.append(report if isinstance(report, dict) else {"rule_name": payload.get("name")})
        status = str(report.get("status", ""))
        if status in {"executed", "completed", "completed_noop", "partial_failed", "dry-run"}:
            executed_count += 1
        elif status == "skipped_duplicate":
            skipped_count += 1
        else:
            blocked_count += 1
    return OperationResult(
        action="apply",
        success=True,
        message=f"Processed {due_count} due rule(s).",
        path=str(normalized_base),
        items=due_count,
        metadata={
            "reports": reports,
            "due_count": due_count,
            "executed_count": executed_count,
            "blocked_count": blocked_count,
            "skipped_count": skipped_count,
        },
    )
