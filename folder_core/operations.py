import hashlib
import json
import os
import shutil
import uuid
import codecs
import fnmatch
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from folder_agent.context_layer import normalize_context_summary

MAX_EDIT_FILE_SIZE_BYTES = 1024 * 1024
MAX_CONTENT_SEARCH_FILE_SIZE_BYTES = 256 * 1024
CONTENT_SEARCH_CHUNK_SIZE_BYTES = 64 * 1024
RUNTIME_DIR_NAME = ".folder_agent_runtime"
TRASH_DIR_NAME = "trash"
JOURNAL_FILE_NAME = "journal.json"
TASK_RUNTIME_DIR_NAME = "tasks"
RECENT_UNDOABLE_TASK_LIMIT = 10
UNDOABLE_TASK_ACTIONS = {"create", "delete", "rename", "move", "edit", "copy"}
TASK_CONTROL_SUPPORTED_ACTIONS = {"create", "delete", "rename", "move", "edit", "copy"}
RUNTIME_STATUS_OVERRIDE_TASK_SUMMARY = {
    "blocked",
    "completed_noop",
    "error",
    "failed",
    "partial_failed",
    "paused",
    "rolled_back",
    "running",
}


@dataclass(frozen=True)
class OperationResult:
    action: str
    success: bool
    message: str
    changed: bool = False
    path: Optional[str] = None
    folders: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    items: Optional[int] = None
    task_id: Optional[str] = None
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class JournalEntry:
    task_id: str
    action: str
    resource_type: str
    source_path: str
    deleted_at: str
    trash_path: str = ""
    recovery_path: Optional[str] = None
    file_existed_before: Optional[bool] = None
    content_before: Optional[str] = None
    content_after: Optional[str] = None
    edit_mode: Optional[str] = None
    rename_template: Optional[str] = None
    task_flow_type: Optional[str] = None
    governance_risk_level: Optional[str] = None
    governance_policy_profile: Optional[str] = None
    governance_confirmation_reasons: List[str] = field(default_factory=list)
    governance_protected_path_hits: List[str] = field(default_factory=list)
    copy_size_bytes: Optional[int] = None
    copy_sha256: Optional[str] = None
    copy_tree_manifest: Optional[Dict[str, object]] = None
    undone: bool = False
    undone_from_task_id: Optional[str] = None
    redone_from_task_id: Optional[str] = None
    replayed_from_task_id: Optional[str] = None
    restored_at: Optional[str] = None


@dataclass(frozen=True)
class MaterializedTaskRequest:
    source_task_id: str
    task_kind: str
    action: str
    resource_type: str
    target: Optional[str] = None
    new_target: Optional[str] = None
    filters: Dict[str, str] = field(default_factory=dict)
    batch_action: Optional[str] = None
    batch_targets: List[str] = field(default_factory=list)
    rename_template: Optional[str] = None
    content: Optional[str] = None
    edit_mode: Optional[str] = None
    existing_only: bool = False
    flow_type: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class JournalError(RuntimeError):
    pass


class TaskRuntimeError(RuntimeError):
    pass


@dataclass(frozen=True)
class TaskRuntimeRecord:
    task_id: str
    base_path: str
    action: str
    resource_type: str
    flow_type: str = ""
    summary: str = ""
    dry_run: bool = False
    is_multi_step: bool = False
    status: str = "pending"
    message: str = ""
    created_at: str = ""
    updated_at: str = ""
    current_step_index: int = 0
    total_steps: int = 0
    bindings: Dict[str, object] = field(default_factory=dict)
    step_results: List[Dict[str, object]] = field(default_factory=list)
    serialized_task: Dict[str, object] = field(default_factory=dict)
    result: Dict[str, object] = field(default_factory=dict)
    governance_risk_level: str = "low"
    governance_policy_profile: str = "balanced"
    governance_confirmation_reasons: List[str] = field(default_factory=list)
    governance_protected_path_hits: List[str] = field(default_factory=list)
    rollback_supported: bool = False
    rolled_back_at: Optional[str] = None
    runtime_context_summary: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class UndoTaskScope:
    task_id: str
    task_action: str
    resource_type: str
    touched_paths: List[str] = field(default_factory=list)
    item_count: int = 0
    depth_probe_paths: List[str] = field(default_factory=list)


def resolve_base(base: str) -> Path:
    return Path(base).expanduser().resolve()


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _trash_dir(base: Path) -> Path:
    return _runtime_dir(base) / TRASH_DIR_NAME


def _journal_path(base: Path) -> Path:
    return _runtime_dir(base) / JOURNAL_FILE_NAME


def _task_runtime_dir(base: Path) -> Path:
    return _runtime_dir(base) / TASK_RUNTIME_DIR_NAME


def _task_runtime_path(base: Path, task_id: str) -> Path:
    return _task_runtime_dir(base) / f"{task_id}.json"


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _path_is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def _ensure_runtime_layout(base: Path) -> None:
    _trash_dir(base).mkdir(parents=True, exist_ok=True)
    _task_runtime_dir(base).mkdir(parents=True, exist_ok=True)


def _load_journal(base: Path) -> List[JournalEntry]:
    journal_path = _journal_path(base)
    if not journal_path.exists():
        return []
    try:
        payload = json.loads(journal_path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise JournalError(f"Failed to read operation journal: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise JournalError("Operation journal is corrupted and could not be parsed.") from exc
    if not isinstance(payload, list):
        raise JournalError("Operation journal is corrupted and must be a list.")

    entries: List[JournalEntry] = []
    for item in payload:
        if not isinstance(item, dict):
            raise JournalError("Operation journal is corrupted and contains invalid entries.")
        try:
            entries.append(JournalEntry(**item))
        except TypeError as exc:
            raise JournalError(
                "Operation journal is corrupted and contains malformed entries."
            ) from exc
    return entries


def _save_journal(base: Path, entries: List[JournalEntry]) -> None:
    _ensure_runtime_layout(base)
    journal_path = _journal_path(base)
    temp_path = journal_path.with_suffix(".json.tmp")
    payload = json.dumps([asdict(entry) for entry in entries], indent=2)
    try:
        temp_path.write_text(payload, encoding="utf-8")
        temp_path.replace(journal_path)
    except OSError as exc:
        raise JournalError(f"Failed to persist operation journal: {exc}") from exc


def _load_task_runtime_payload(path: Path) -> Dict[str, object]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise TaskRuntimeError(f"Failed to read task runtime state: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise TaskRuntimeError("Task runtime state is corrupted and could not be parsed.") from exc
    if not isinstance(payload, dict):
        raise TaskRuntimeError("Task runtime state is corrupted and must be an object.")
    return payload


def _load_task_runtime_record(path: Path) -> TaskRuntimeRecord:
    payload = _load_task_runtime_payload(path)
    payload["runtime_context_summary"] = normalize_context_summary(payload.get("runtime_context_summary"))
    try:
        return TaskRuntimeRecord(**payload)
    except TypeError as exc:
        raise TaskRuntimeError("Task runtime state is corrupted and contains malformed fields.") from exc


def save_task_runtime(base: Path, record: TaskRuntimeRecord) -> None:
    normalized_base = resolve_base(str(base))
    _ensure_runtime_layout(normalized_base)
    path = _task_runtime_path(normalized_base, record.task_id)
    temp_path = path.with_suffix(".json.tmp")
    record_payload = record.to_dict()
    record_payload["runtime_context_summary"] = normalize_context_summary(record_payload.get("runtime_context_summary"))
    payload = json.dumps(record_payload, indent=2)
    try:
        temp_path.write_text(payload, encoding="utf-8")
        temp_path.replace(path)
    except OSError as exc:
        raise TaskRuntimeError(f"Failed to persist task runtime state: {exc}") from exc


def load_task_runtime(base: Path, task_id: str) -> Optional[TaskRuntimeRecord]:
    normalized_base = resolve_base(str(base))
    if not isinstance(task_id, str) or not task_id.strip():
        return None
    path = _task_runtime_path(normalized_base, task_id.strip())
    if not path.exists():
        return None
    return _load_task_runtime_record(path)


def list_task_runtime_records(base: Path) -> List[TaskRuntimeRecord]:
    normalized_base = resolve_base(str(base))
    runtime_dir = _task_runtime_dir(normalized_base)
    if not runtime_dir.exists():
        return []
    records: List[TaskRuntimeRecord] = []
    for path in sorted(runtime_dir.glob("*.json")):
        try:
            records.append(_load_task_runtime_record(path))
        except TaskRuntimeError:
            continue
    return records


def task_journal_entries(base: Path, task_id: str) -> List[JournalEntry]:
    normalized_base = resolve_base(str(base))
    if not isinstance(task_id, str) or not task_id.strip():
        return []
    try:
        entries = _load_journal(normalized_base)
    except JournalError:
        return []
    return [entry for entry in entries if entry.task_id == task_id.strip()]


def _task_runtime_public_summary(
    record: TaskRuntimeRecord,
    *,
    journal_entries: Optional[List[JournalEntry]] = None,
) -> Dict[str, object]:
    entries = list(journal_entries or [])
    completed_steps = min(len(record.step_results), record.total_steps)
    return {
        "status": record.status,
        "message": record.message,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "current_step_index": record.current_step_index,
        "total_steps": record.total_steps,
        "completed_steps": completed_steps,
        "pending_steps": max(record.total_steps - record.current_step_index, 0),
        "flow_type": record.flow_type,
        "rollback_supported": record.rollback_supported,
        "can_resume": record.status == "paused",
        "journal_entry_count": len(entries),
        "step_results": list(record.step_results),
        "result": dict(record.result),
        "context": dict(record.runtime_context_summary),
        "governance": {
            "risk_level": record.governance_risk_level,
            "policy_profile": record.governance_policy_profile,
            "confirmation_reasons": list(record.governance_confirmation_reasons),
            "protected_path_hits": list(record.governance_protected_path_hits),
        },
        "rolled_back_at": record.rolled_back_at,
    }


def _runtime_task_item_count(record: TaskRuntimeRecord) -> Optional[int]:
    target_count = record.result.get("target_count")
    if isinstance(target_count, int) and target_count >= 0:
        return target_count
    completed_count = record.result.get("completed_count")
    failed_count = record.result.get("failed_count")
    if isinstance(completed_count, int) and isinstance(failed_count, int):
        total_count = completed_count + failed_count
        if total_count >= 0:
            return total_count
    if record.step_results:
        return len(record.step_results)
    if record.total_steps > 0:
        return record.total_steps
    return None


def _merge_task_surface_summary(
    summary: Dict[str, object],
    *,
    runtime_record: Optional[TaskRuntimeRecord],
    journal_entries: Optional[List[JournalEntry]] = None,
) -> Dict[str, object]:
    merged = dict(summary)
    if runtime_record is None:
        return merged

    runtime_summary = _task_runtime_public_summary(
        runtime_record,
        journal_entries=journal_entries,
    )
    merged["runtime_status"] = runtime_record.status
    merged["can_resume"] = runtime_record.status == "paused"
    merged["runtime"] = runtime_summary

    runtime_item_count = _runtime_task_item_count(runtime_record)
    if runtime_item_count is not None:
        merged["item_count"] = runtime_item_count
        if runtime_item_count > 1:
            merged["task_kind"] = "grouped"

    if runtime_record.is_multi_step or runtime_record.total_steps > 1:
        merged["task_kind"] = "grouped"

    if runtime_record.summary:
        merged["summary"] = runtime_record.summary

    if runtime_record.status in RUNTIME_STATUS_OVERRIDE_TASK_SUMMARY:
        merged["status"] = runtime_record.status
    if runtime_record.runtime_context_summary:
        merged["context"] = dict(runtime_record.runtime_context_summary)

    return merged


def _build_runtime_only_task_detail(
    record: TaskRuntimeRecord,
    *,
    journal_entries: Optional[List[JournalEntry]] = None,
) -> Dict[str, object]:
    runtime_summary = _task_runtime_public_summary(record, journal_entries=journal_entries)
    item_count = _runtime_task_item_count(record)
    return {
        "task_id": record.task_id,
        "action": record.action,
        "resource_type": record.resource_type,
        "task_kind": (
            "grouped"
            if record.is_multi_step or record.total_steps > 1 or (isinstance(item_count, int) and item_count > 1)
            else "single"
        ),
        "created_at": record.created_at,
        "item_count": item_count if item_count is not None else len(record.step_results),
        "summary": record.summary or f"{record.action} {record.resource_type}",
        "undoable": False,
        "status": record.status,
        "risk_level": record.governance_risk_level,
        "policy_profile": record.governance_policy_profile,
        "confirmation_reasons": list(record.governance_confirmation_reasons),
        "protected_constraints_hit": bool(record.governance_protected_path_hits),
        "protected_path_hits": list(record.governance_protected_path_hits),
        "redone_from_task_id": None,
        "replayed_from_task_id": None,
        "undone_from_task_id": None,
        "redo_task_ids": [],
        "replay_task_ids": [],
        "flow_type": record.flow_type or None,
        "can_replay": False,
        "can_redo": False,
        "can_resume": runtime_summary["can_resume"],
        "runtime_status": record.status,
        "runtime": runtime_summary,
        "context": dict(record.runtime_context_summary),
        "items": [
            {
                "step_id": item.get("step_id"),
                "action": item.get("action"),
                "resource_type": item.get("resource_type"),
                "status": item.get("status"),
                "summary": item.get("summary"),
                "message": item.get("message"),
            }
            for item in record.step_results
        ],
    }


def _summarize_task_entries(
    task_entries: List[JournalEntry],
) -> Dict[str, object]:
    first_entry = task_entries[0]
    if not isinstance(first_entry.task_id, str) or not first_entry.task_id:
        raise ValueError("Undoable task summary requires a string task_id.")
    if not isinstance(first_entry.action, str) or not first_entry.action:
        raise ValueError("Undoable task summary requires a string action.")
    if not isinstance(first_entry.deleted_at, str) or not first_entry.deleted_at:
        raise ValueError("Undoable task summary requires a string created_at timestamp.")
    if not isinstance(first_entry.source_path, str) or not first_entry.source_path:
        raise ValueError("Undoable task summary requires a string source_path.")

    item_count = len(task_entries)
    resource_types = {entry.resource_type for entry in task_entries}
    resource_type = first_entry.resource_type if len(resource_types) == 1 else "mixed"
    task_kind = "grouped" if item_count > 1 else "single"
    sample_path = Path(first_entry.source_path)
    sample_name = sample_path.name
    all_undone = all(isinstance(entry.undone, bool) and entry.undone for entry in task_entries)
    all_not_undone = all(isinstance(entry.undone, bool) and not entry.undone for entry in task_entries)
    same_action = all(entry.action == first_entry.action for entry in task_entries)
    if all_undone:
        status = "undone"
        undoable = False
    elif all_not_undone and same_action and first_entry.action in UNDOABLE_TASK_ACTIONS:
        status = "undoable"
        undoable = True
    else:
        status = "not_undoable"
        undoable = False
    if item_count == 1:
        summary = f"{first_entry.action} {resource_type} {sample_name}"
    else:
        summary = f"{first_entry.action} {item_count} {resource_type} item(s)"
    return {
        "task_id": first_entry.task_id,
        "action": first_entry.action,
        "resource_type": resource_type,
        "task_kind": task_kind,
        "created_at": first_entry.deleted_at,
        "item_count": item_count,
        "summary": summary,
        "undoable": undoable,
        "status": status,
        "risk_level": first_entry.governance_risk_level or "",
        "policy_profile": first_entry.governance_policy_profile or "",
        "confirmation_reasons": list(first_entry.governance_confirmation_reasons),
        "protected_constraints_hit": bool(first_entry.governance_protected_path_hits),
        "protected_path_hits": list(first_entry.governance_protected_path_hits),
    }


def _task_surface_summary(
    task_entries: List[JournalEntry],
    *,
    runtime_record: Optional[TaskRuntimeRecord] = None,
) -> Dict[str, object]:
    summary = _summarize_task_entries(task_entries)
    summary.update(_merge_task_surface_summary(
        summary,
        runtime_record=runtime_record,
        journal_entries=task_entries,
    ))
    return summary


def _task_control_links(
    entries: List[JournalEntry],
    task_entries: List[JournalEntry],
) -> Dict[str, object]:
    first_entry = task_entries[0]
    task_id = first_entry.task_id
    redo_task_ids = sorted(
        {
            entry.task_id
            for entry in entries
            if entry.redone_from_task_id == task_id and entry.task_id != task_id
        }
    )
    replay_task_ids = sorted(
        {
            entry.task_id
            for entry in entries
            if entry.replayed_from_task_id == task_id and entry.task_id != task_id
        }
    )
    redone_from_task_id = (
        first_entry.redone_from_task_id
        if isinstance(first_entry.redone_from_task_id, str) and first_entry.redone_from_task_id
        else None
    )
    replayed_from_task_id = (
        first_entry.replayed_from_task_id
        if isinstance(first_entry.replayed_from_task_id, str) and first_entry.replayed_from_task_id
        else None
    )
    undone_from_task_id = (
        first_entry.undone_from_task_id
        if isinstance(first_entry.undone_from_task_id, str) and first_entry.undone_from_task_id
        else None
    )
    flow_type = (
        first_entry.task_flow_type
        if isinstance(first_entry.task_flow_type, str) and first_entry.task_flow_type
        else None
    )
    return {
        "redone_from_task_id": redone_from_task_id,
        "replayed_from_task_id": replayed_from_task_id,
        "undone_from_task_id": undone_from_task_id,
        "redo_task_ids": redo_task_ids,
        "replay_task_ids": replay_task_ids,
        "flow_type": flow_type,
    }


def _safe_task_name_from_path(
    *,
    base: Path,
    raw_path: object,
    field_name: str,
) -> str:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Task materialization requires a string {field_name}.")
    normalized_base = resolve_base(str(base))
    path = Path(raw_path).expanduser().resolve(strict=False)
    if not _path_is_relative_to(path, normalized_base):
        raise ValueError(f"Task materialization path '{field_name}' escapes the current base.")
    if path.parent != normalized_base:
        raise ValueError(
            f"Task materialization only supports single-entry names within the base for '{field_name}'."
        )
    return path.name


def _safe_task_basename_under_base(
    *,
    base: Path,
    raw_path: object,
    field_name: str,
) -> str:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Task materialization requires a string {field_name}.")
    normalized_base = resolve_base(str(base))
    path = Path(raw_path).expanduser().resolve(strict=False)
    if not _path_is_relative_to(path, normalized_base):
        raise ValueError(f"Task materialization path '{field_name}' escapes the current base.")
    return path.name


def _task_relative_parent(
    *,
    base: Path,
    raw_path: object,
    field_name: str,
) -> str:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Task materialization requires a string {field_name}.")
    normalized_base = resolve_base(str(base))
    path = Path(raw_path).expanduser().resolve(strict=False)
    if not _path_is_relative_to(path, normalized_base):
        raise ValueError(f"Task materialization path '{field_name}' escapes the current base.")
    relative_parent = path.parent.relative_to(normalized_base)
    if relative_parent == Path("."):
        return ""
    if len(relative_parent.parts) != 1:
        raise ValueError(
            f"Task materialization only supports single destination folders for '{field_name}'."
        )
    return relative_parent.as_posix()


def _relative_path_under_base(
    *,
    base: Path,
    raw_path: object,
) -> Optional[str]:
    if not isinstance(raw_path, str) or not raw_path:
        return None
    normalized_base = resolve_base(str(base))
    path = Path(raw_path).expanduser().resolve(strict=False)
    if not _path_is_relative_to(path, normalized_base):
        return None
    return path.relative_to(normalized_base).as_posix()


def _derive_batch_edit_content(
    task_entries: List[JournalEntry],
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    first_entry = task_entries[0]
    edit_mode = first_entry.edit_mode
    if edit_mode not in {"append", "replace", "write"}:
        return None, None, "Task materialization requires a supported edit_mode."
    if edit_mode in {"replace", "write"}:
        if not isinstance(first_entry.content_after, str):
            return None, None, "Task materialization requires recorded post-edit content."
        expected_content = first_entry.content_after
        for entry in task_entries:
            if entry.edit_mode != edit_mode or entry.content_after != expected_content:
                return None, None, "Grouped edit replay requires a consistent edit payload."
        return edit_mode, expected_content, None

    if not isinstance(first_entry.content_before, str) or not isinstance(first_entry.content_after, str):
        return None, None, "Task materialization requires recorded append content."
    if not first_entry.content_after.startswith(first_entry.content_before):
        return None, None, "Grouped append replay could not derive appended content."
    expected_suffix = first_entry.content_after[len(first_entry.content_before):]
    for entry in task_entries:
        if entry.edit_mode != "append":
            return None, None, "Grouped append replay requires append-only edit metadata."
        if not isinstance(entry.content_before, str) or not isinstance(entry.content_after, str):
            return None, None, "Grouped append replay requires recorded append content."
        if not entry.content_after.startswith(entry.content_before):
            return None, None, "Grouped append replay could not derive appended content."
        suffix = entry.content_after[len(entry.content_before):]
        if suffix != expected_suffix:
            return None, None, "Grouped append replay requires the same appended content for every item."
    return "append", expected_suffix, None


def _task_control_capabilities(
    base: Path,
    task_entries: List[JournalEntry],
) -> Dict[str, bool]:
    normalized_base = resolve_base(str(base))
    try:
        can_replay = (
            _materialize_task_request_from_entries(
                normalized_base,
                task_entries,
                require_undone=False,
            )[0]
            is not None
        )
    except (TypeError, ValueError):
        can_replay = False
    try:
        can_redo = (
            _materialize_task_request_from_entries(
                normalized_base,
                task_entries,
                require_undone=True,
            )[0]
            is not None
        )
    except (TypeError, ValueError):
        can_redo = False
    return {
        "can_replay": can_replay,
        "can_redo": can_redo,
    }


def _materialize_task_request_from_entries(
    base: Path,
    task_entries: List[JournalEntry],
    *,
    require_undone: bool,
) -> tuple[Optional[MaterializedTaskRequest], Optional[str]]:
    if not task_entries:
        return None, "Task materialization requires at least one journal entry."

    first_entry = task_entries[0]
    task_id = first_entry.task_id
    if not isinstance(task_id, str) or not task_id:
        return None, "Task materialization requires a valid task_id."

    action = first_entry.action
    if action not in TASK_CONTROL_SUPPORTED_ACTIONS:
        return None, f"Task action '{action}' is not supported for replay."
    if require_undone and not all(entry.undone for entry in task_entries):
        return None, "Redo requires a task that has already been undone."

    if any(entry.action != action for entry in task_entries):
        return None, "Task materialization requires a homogeneous action group."
    if any(entry.resource_type != first_entry.resource_type for entry in task_entries):
        return None, "Task materialization requires a homogeneous resource_type."

    resource_type = first_entry.resource_type
    task_kind = "grouped" if len(task_entries) > 1 else "single"
    flow_type = (
        first_entry.task_flow_type
        if isinstance(first_entry.task_flow_type, str) and first_entry.task_flow_type
        else None
    )

    if action == "create":
        targets = [
            _safe_task_name_from_path(base=base, raw_path=entry.source_path, field_name="source_path")
            for entry in task_entries
        ]
        if task_kind == "single":
            return (
                MaterializedTaskRequest(
                    source_task_id=task_id,
                    task_kind=task_kind,
                    action="create",
                    resource_type=resource_type,
                    target=targets[0],
                    flow_type=flow_type,
                ),
                None,
            )
        return (
            MaterializedTaskRequest(
                source_task_id=task_id,
                task_kind=task_kind,
                action="batch",
                resource_type=resource_type,
                batch_action="create",
                batch_targets=targets,
                flow_type=flow_type,
            ),
            None,
        )

    if action == "delete":
        targets = [
            _safe_task_name_from_path(base=base, raw_path=entry.source_path, field_name="source_path")
            for entry in task_entries
        ]
        if task_kind == "single":
            return (
                MaterializedTaskRequest(
                    source_task_id=task_id,
                    task_kind=task_kind,
                    action="delete",
                    resource_type=resource_type,
                    target=targets[0],
                    flow_type=flow_type,
                ),
                None,
            )
        return (
            MaterializedTaskRequest(
                source_task_id=task_id,
                task_kind=task_kind,
                action="batch",
                resource_type=resource_type,
                batch_action="delete",
                batch_targets=targets,
                flow_type=flow_type,
            ),
            None,
        )

    if action == "rename":
        sources = [
            _safe_task_name_from_path(base=base, raw_path=entry.source_path, field_name="source_path")
            for entry in task_entries
        ]
        destinations = [
            _safe_task_name_from_path(
                base=base,
                raw_path=entry.recovery_path,
                field_name="recovery_path",
            )
            for entry in task_entries
        ]
        if task_kind == "single":
            return (
                MaterializedTaskRequest(
                    source_task_id=task_id,
                    task_kind=task_kind,
                    action="rename",
                    resource_type=resource_type,
                    target=sources[0],
                    new_target=destinations[0],
                    flow_type=flow_type,
                ),
                None,
            )
        template = (
            first_entry.rename_template
            if isinstance(first_entry.rename_template, str) and first_entry.rename_template
            else None
        )
        if template is None:
            return None, "Grouped rename replay requires recorded rename_template metadata."
        if any(entry.rename_template != template for entry in task_entries):
            return None, "Grouped rename replay requires a consistent rename_template."
        return (
            MaterializedTaskRequest(
                source_task_id=task_id,
                task_kind=task_kind,
                action="batch",
                resource_type=resource_type,
                batch_action="rename",
                batch_targets=sources,
                rename_template=template,
                flow_type=flow_type,
            ),
            None,
        )

    if action in {"move", "copy"}:
        sources = [
            _safe_task_name_from_path(base=base, raw_path=entry.source_path, field_name="source_path")
            for entry in task_entries
        ]
        destinations = [
            _safe_task_basename_under_base(
                base=base,
                raw_path=entry.recovery_path,
                field_name="recovery_path",
            )
            for entry in task_entries
        ]
        destination_parents = [
            _task_relative_parent(
                base=base,
                raw_path=entry.recovery_path,
                field_name="recovery_path",
            )
            for entry in task_entries
        ]
        if task_kind == "single":
            return (
                MaterializedTaskRequest(
                    source_task_id=task_id,
                    task_kind=task_kind,
                    action=action,
                    resource_type=resource_type,
                    target=sources[0],
                    new_target=destinations[0],
                    flow_type=flow_type,
                ),
                None,
            )
        destination_folder = destination_parents[0]
        if not destination_folder:
            return None, f"Grouped {action} replay requires a destination folder."
        if any(parent != destination_folder for parent in destination_parents):
            return None, f"Grouped {action} replay requires a shared destination folder."
        if destinations != sources:
            return None, f"Grouped {action} replay requires destination names that match the source names."
        return (
            MaterializedTaskRequest(
                source_task_id=task_id,
                task_kind=task_kind,
                action="batch",
                resource_type=resource_type,
                batch_action=action,
                batch_targets=sources,
                new_target=destination_folder,
                flow_type=flow_type,
            ),
            None,
        )

    if action == "edit":
        edit_mode, content, edit_error = _derive_batch_edit_content(task_entries)
        if edit_error is not None or edit_mode is None or content is None:
            return None, edit_error or "Task materialization failed for edit replay."
        targets = [
            _safe_task_name_from_path(base=base, raw_path=entry.source_path, field_name="source_path")
            for entry in task_entries
        ]
        existing_only = flow_type == "search_then_edit_write"
        if task_kind == "single":
            return (
                MaterializedTaskRequest(
                    source_task_id=task_id,
                    task_kind=task_kind,
                    action="edit",
                    resource_type=resource_type,
                    target=targets[0],
                    content=content,
                    edit_mode=edit_mode,
                    existing_only=existing_only,
                    flow_type=flow_type,
                ),
                None,
            )
        return (
            MaterializedTaskRequest(
                source_task_id=task_id,
                task_kind=task_kind,
                action="batch",
                resource_type=resource_type,
                batch_action="edit",
                batch_targets=targets,
                content=content,
                edit_mode=edit_mode,
                existing_only=existing_only,
                flow_type=flow_type,
            ),
            None,
        )

    return None, f"Task action '{action}' is not supported for replay."


def _materialize_task_request_result(
    base: Path,
    *,
    target_task_id: Optional[str],
    explicit: bool,
    require_undone: bool,
    action_name: str,
) -> tuple[Optional[MaterializedTaskRequest], Optional[OperationResult]]:
    base = resolve_base(str(base))
    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return None, OperationResult(
            action=action_name,
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )

    resolved_task_id: Optional[str] = None
    if explicit:
        if not isinstance(target_task_id, str) or not target_task_id.strip():
            return None, OperationResult(
                action=action_name,
                success=False,
                message=f"{action_name.title()} requires a non-empty task_id.",
                path=str(_journal_path(base)),
            )
        resolved_task_id = target_task_id.strip()
    else:
        for entry in reversed(entries):
            if not entry.undone:
                continue
            candidate_entries = [candidate for candidate in entries if candidate.task_id == entry.task_id]
            if not candidate_entries:
                continue
            if all(candidate.undone for candidate in candidate_entries):
                resolved_task_id = entry.task_id
                break
        if resolved_task_id is None:
            return None, OperationResult(
                action=action_name,
                success=False,
                message="No undone task found in the operation journal.",
                path=str(_journal_path(base)),
            )

    task_entries = [entry for entry in entries if entry.task_id == resolved_task_id]
    if not task_entries:
        return None, OperationResult(
            action=action_name,
            success=False,
            message=f"No task found for task_id {resolved_task_id}.",
            path=str(_journal_path(base)),
            task_id=resolved_task_id,
        )

    materialized, materialize_error = _materialize_task_request_from_entries(
        base,
        task_entries,
        require_undone=require_undone,
    )
    if materialize_error is not None or materialized is None:
        return None, OperationResult(
            action=action_name,
            success=False,
            message=materialize_error or f"Task {resolved_task_id} could not be materialized.",
            path=str(_journal_path(base)),
            task_id=resolved_task_id,
        )
    return materialized, None


def materialize_task_request(base: Path, task_id: str) -> tuple[Optional[MaterializedTaskRequest], Optional[OperationResult]]:
    return _materialize_task_request_result(
        base,
        target_task_id=task_id,
        explicit=True,
        require_undone=False,
        action_name="replay",
    )


def materialize_redo_task_request(
    base: Path,
    *,
    task_id: Optional[str],
    explicit: bool,
) -> tuple[Optional[MaterializedTaskRequest], Optional[OperationResult]]:
    return _materialize_task_request_result(
        base,
        target_task_id=task_id,
        explicit=explicit,
        require_undone=True,
        action_name="redo",
    )


def stamp_task_linkage(
    base: Path,
    *,
    task_id: str,
    relation: str,
    source_task_id: str,
) -> Optional[str]:
    if relation not in {"redo", "replay"}:
        return f"Unsupported task linkage relation: {relation}"
    if not isinstance(task_id, str) or not task_id:
        return "Task linkage requires a non-empty task_id."
    if not isinstance(source_task_id, str) or not source_task_id:
        return "Task linkage requires a non-empty source_task_id."

    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return str(exc)

    matched_entries = [entry for entry in entries if entry.task_id == task_id]
    if not matched_entries:
        return f"No task found for task_id {task_id}."

    for entry in matched_entries:
        if relation == "redo":
            entry.redone_from_task_id = source_task_id
            entry.undone_from_task_id = source_task_id
        else:
            entry.replayed_from_task_id = source_task_id

    try:
        _save_journal(base, entries)
    except JournalError as exc:
        return str(exc)
    return None


def stamp_task_context(
    base: Path,
    *,
    task_id: str,
    flow_type: Optional[str] = None,
    rename_template: Optional[str] = None,
) -> Optional[str]:
    if not isinstance(task_id, str) or not task_id:
        return "Task context stamping requires a non-empty task_id."
    if flow_type is None and rename_template is None:
        return None

    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return str(exc)

    matched_entries = [entry for entry in entries if entry.task_id == task_id]
    if not matched_entries:
        return f"No task found for task_id {task_id}."

    for entry in matched_entries:
        if flow_type:
            entry.task_flow_type = flow_type
        if rename_template:
            entry.rename_template = rename_template

    try:
        _save_journal(base, entries)
    except JournalError as exc:
        return str(exc)
    return None


def stamp_task_governance(
    base: Path,
    *,
    task_id: str,
    risk_level: str,
    policy_profile: str,
    confirmation_reasons: List[str],
    protected_path_hits: List[str],
) -> Optional[str]:
    if not isinstance(task_id, str) or not task_id:
        return "Task governance stamping requires a non-empty task_id."

    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return str(exc)

    matched_entries = [entry for entry in entries if entry.task_id == task_id]
    if not matched_entries:
        return f"No task found for task_id {task_id}."

    for entry in matched_entries:
        entry.governance_risk_level = risk_level
        entry.governance_policy_profile = policy_profile
        entry.governance_confirmation_reasons = list(confirmation_reasons)
        entry.governance_protected_path_hits = list(protected_path_hits)

    try:
        _save_journal(base, entries)
    except JournalError as exc:
        return str(exc)
    return None


def inspect_undo_task_scope(
    base: Path,
    *,
    task_id: Optional[str],
    explicit: bool,
) -> Optional[UndoTaskScope]:
    normalized_base = resolve_base(str(base))
    try:
        entries = _load_journal(normalized_base)
    except JournalError:
        return None

    resolved_task_id: Optional[str] = None
    if explicit:
        if not isinstance(task_id, str) or not task_id.strip():
            return None
        resolved_task_id = task_id.strip()
    else:
        for entry in reversed(entries):
            if not entry.undone:
                resolved_task_id = entry.task_id
                break
        if resolved_task_id is None:
            return None

    task_entries = [entry for entry in entries if entry.task_id == resolved_task_id and not entry.undone]
    if not task_entries:
        return None

    first_entry = task_entries[0]
    if not isinstance(first_entry.action, str) or not isinstance(first_entry.resource_type, str):
        return None
    if any(entry.action != first_entry.action for entry in task_entries):
        return None
    if any(entry.resource_type != first_entry.resource_type for entry in task_entries):
        return None

    touched_paths: List[str] = []
    depth_probe_paths: List[str] = []
    for entry in task_entries:
        source_relative = _relative_path_under_base(base=normalized_base, raw_path=entry.source_path)
        recovery_relative = _relative_path_under_base(base=normalized_base, raw_path=entry.recovery_path)

        if first_entry.action in {"create", "delete", "edit"} and source_relative:
            touched_paths.append(source_relative)
        elif first_entry.action in {"rename", "move"}:
            if source_relative:
                touched_paths.append(source_relative)
            if recovery_relative:
                touched_paths.append(recovery_relative)
        elif first_entry.action == "copy" and recovery_relative:
            touched_paths.append(recovery_relative)

        if entry.resource_type == "folder":
            probe_path: Optional[str] = None
            if first_entry.action == "create":
                probe_path = entry.source_path
            elif first_entry.action == "delete":
                probe_path = entry.trash_path
            elif first_entry.action in {"rename", "move", "copy"}:
                probe_path = entry.recovery_path
            if isinstance(probe_path, str) and probe_path:
                depth_probe_paths.append(probe_path)

    deduped_touched_paths: List[str] = []
    seen_paths = set()
    for path in touched_paths:
        if path not in seen_paths:
            deduped_touched_paths.append(path)
            seen_paths.add(path)

    return UndoTaskScope(
        task_id=resolved_task_id,
        task_action=first_entry.action,
        resource_type=first_entry.resource_type,
        touched_paths=deduped_touched_paths,
        item_count=len(task_entries),
        depth_probe_paths=list(depth_probe_paths),
    )


def _summarize_undoable_task(task_entries: List[JournalEntry]) -> Dict[str, object]:
    summary = _summarize_task_entries(task_entries)
    if not summary["undoable"]:
        raise ValueError("Task is not undoable.")
    return summary


def _task_detail_relative_path(
    *,
    base: Path,
    entry: JournalEntry,
    raw_path: object,
    field_name: str,
) -> str:
    if not isinstance(raw_path, str) or not raw_path:
        raise ValueError(f"Task detail requires a string {field_name}.")
    normalized_base = resolve_base(str(base))
    path = Path(raw_path).expanduser().resolve(strict=False)
    if not _path_is_relative_to(path, normalized_base):
        raise ValueError(f"Task detail path '{field_name}' escapes the current base.")
    return path.relative_to(normalized_base).as_posix()


def _normalize_task_detail_item(base: Path, entry: JournalEntry) -> Dict[str, object]:
    if not isinstance(entry.action, str) or not entry.action:
        raise ValueError("Task detail entry requires a string action.")
    if not isinstance(entry.resource_type, str) or not entry.resource_type:
        raise ValueError("Task detail entry requires a string resource_type.")

    target = _task_detail_relative_path(
        base=base,
        entry=entry,
        raw_path=entry.source_path,
        field_name="source_path",
    )
    item: Dict[str, object] = {
        "action": entry.action,
        "resource_type": entry.resource_type,
        "target": target,
    }
    if entry.action == "create":
        item["created"] = target
    elif entry.action == "delete":
        item["deleted"] = target
        item["trash_backed"] = True
    elif entry.action in {"rename", "move"}:
        item["source"] = target
        item["destination"] = _task_detail_relative_path(
            base=base,
            entry=entry,
            raw_path=entry.recovery_path,
            field_name="recovery_path",
        )
    elif entry.action == "copy":
        item["source"] = target
        item["copied_target"] = _task_detail_relative_path(
            base=base,
            entry=entry,
            raw_path=entry.recovery_path,
            field_name="recovery_path",
        )
    elif entry.action == "edit":
        if not isinstance(entry.edit_mode, str) or not entry.edit_mode:
            raise ValueError("Task detail entry requires edit_mode metadata for edit actions.")
        item["edit_mode"] = entry.edit_mode
    return item


def list_recent_undoable_tasks(
    base: Path,
    *,
    limit: int = RECENT_UNDOABLE_TASK_LIMIT,
    action: str = "list",
) -> OperationResult:
    base = resolve_base(str(base))
    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return OperationResult(
            action=action,
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )

    tasks: List[Dict[str, object]] = []
    seen_task_ids = set()
    capped_limit = max(limit, 0)
    if capped_limit == 0:
        return OperationResult(
            action=action,
            success=True,
            message="Listed 0 recent undoable task(s).",
            changed=False,
            path=str(_journal_path(base)),
            items=0,
            metadata={
                "tasks": [],
                "task_count": 0,
                "limit": 0,
            },
        )

    for entry in reversed(entries):
        if entry.undone or entry.task_id in seen_task_ids:
            continue
        task_entries = [
            candidate
            for candidate in entries
            if candidate.task_id == entry.task_id and not candidate.undone
        ]
        if not task_entries:
            continue
        try:
            task_summary = _summarize_undoable_task(task_entries)
        except (TypeError, ValueError):
            continue
        task_summary.update(_task_control_links(entries, task_entries))
        task_summary.update(_task_control_capabilities(base, task_entries))
        tasks.append(task_summary)
        seen_task_ids.add(entry.task_id)
        if len(tasks) >= capped_limit:
            break

    message = (
        f"Listed {len(tasks)} recent undoable task(s)."
        if tasks
        else "No undoable tasks found in the operation journal."
    )
    return OperationResult(
        action=action,
        success=True,
        message=message,
        changed=False,
        path=str(_journal_path(base)),
        items=len(tasks),
        metadata={
            "tasks": tasks,
            "task_count": len(tasks),
            "limit": capped_limit,
        },
    )


def list_recent_tasks(
    base: Path,
    *,
    limit: int = RECENT_UNDOABLE_TASK_LIMIT,
    action: str = "list",
) -> OperationResult:
    base = resolve_base(str(base))
    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return OperationResult(
            action=action,
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )

    tasks: List[Dict[str, object]] = []
    seen_task_ids = set()
    capped_limit = max(limit, 0)
    if capped_limit == 0:
        return OperationResult(
            action=action,
            success=True,
            message="Listed 0 recent task(s).",
            changed=False,
            path=str(_journal_path(base)),
            items=0,
            metadata={"tasks": [], "task_count": 0, "limit": 0},
        )

    for entry in reversed(entries):
        if entry.task_id in seen_task_ids:
            continue
        task_entries = [candidate for candidate in entries if candidate.task_id == entry.task_id]
        if not task_entries:
            continue
        try:
            runtime_record = load_task_runtime(base, entry.task_id)
            task_summary = _task_surface_summary(
                task_entries,
                runtime_record=runtime_record,
            )
        except (TypeError, ValueError):
            continue
        task_summary.update(_task_control_links(entries, task_entries))
        task_summary.update(_task_control_capabilities(base, task_entries))
        tasks.append(task_summary)
        seen_task_ids.add(entry.task_id)
        if len(tasks) >= capped_limit:
            break

    if len(tasks) < capped_limit:
        for runtime_record in sorted(
            list_task_runtime_records(base),
            key=lambda record: (record.updated_at, record.created_at, record.task_id),
            reverse=True,
        ):
            if runtime_record.task_id in seen_task_ids:
                continue
            tasks.append(_build_runtime_only_task_detail(runtime_record))
            seen_task_ids.add(runtime_record.task_id)
            if len(tasks) >= capped_limit:
                break

    message = (
        f"Listed {len(tasks)} recent task(s)."
        if tasks
        else "No tasks found in the operation journal."
    )
    return OperationResult(
        action=action,
        success=True,
        message=message,
        changed=False,
        path=str(_journal_path(base)),
        items=len(tasks),
        metadata={"tasks": tasks, "task_count": len(tasks), "limit": capped_limit},
    )


def show_task_detail(base: Path, task_id: str) -> OperationResult:
    base = resolve_base(str(base))
    if not isinstance(task_id, str) or not task_id.strip():
        return OperationResult(
            action="show",
            success=False,
            message="Task detail lookup requires a non-empty task_id.",
            path=str(_journal_path(base)),
        )

    normalized_task_id = task_id.strip()
    runtime_record = load_task_runtime(base, normalized_task_id)
    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return OperationResult(
            action="show",
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )

    task_entries = [entry for entry in entries if entry.task_id == normalized_task_id]
    if not task_entries and runtime_record is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"No task found for task_id {normalized_task_id}.",
            path=str(_journal_path(base)),
            task_id=normalized_task_id,
        )
    if not task_entries and runtime_record is not None:
        detail = _build_runtime_only_task_detail(runtime_record)
        return OperationResult(
            action="show",
            success=True,
            message=f"Loaded task detail for {normalized_task_id}.",
            changed=False,
            path=str(_task_runtime_path(base, normalized_task_id)),
            task_id=normalized_task_id,
            items=detail["item_count"],
            metadata={"task": detail},
        )

    try:
        detail = _task_surface_summary(
            task_entries,
            runtime_record=runtime_record,
        )
        detail.update(_task_control_links(entries, task_entries))
        detail.update(_task_control_capabilities(base, task_entries))
        detail["items"] = [
            _normalize_task_detail_item(base, entry) for entry in task_entries
        ]
    except (TypeError, ValueError) as exc:
        return OperationResult(
            action="show",
            success=False,
            message=f"Task detail could not be normalized for task {normalized_task_id}: {exc}",
            path=str(_journal_path(base)),
            task_id=normalized_task_id,
        )

    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded task detail for {normalized_task_id}.",
        changed=False,
        path=str(_journal_path(base)),
        task_id=normalized_task_id,
        items=detail["item_count"],
        metadata={"task": detail},
    )


def _is_reserved_runtime_name(name: str) -> bool:
    return name.strip() == RUNTIME_DIR_NAME


def _validate_entry_name(name: str, resource_label: str) -> Optional[str]:
    cleaned = name.strip()
    if not cleaned:
        return f"{resource_label} name cannot be empty."
    if cleaned in {".", ".."}:
        return f"{resource_label} name must stay within the base directory."
    if _is_reserved_runtime_name(cleaned):
        return f"{resource_label} name is reserved for agent runtime state."
    if Path(cleaned).is_absolute() or "/" in cleaned or "\\" in cleaned:
        if resource_label == "Folder":
            return "Folder name must be a single directory name, not a path."
        return f"{resource_label} name must be a single entry name, not a path."
    return None


def _resolve_target(
    base: Path,
    name: str,
    resource_label: str,
) -> tuple[Optional[Path], Optional[OperationResult]]:
    error = _validate_entry_name(name, resource_label)
    if error:
        return None, OperationResult(
            action="validate",
            success=False,
            message=error,
            path=str(base),
        )
    return base / name.strip(), None


def _resolve_source_and_target(
    base: Path,
    source_name: str,
    target_name: str,
    resource_label: str,
) -> tuple[Optional[Path], Optional[Path], Optional[OperationResult]]:
    source_path, error = _resolve_target(base, source_name, resource_label)
    if error:
        return None, None, OperationResult(
            action="validate",
            success=False,
            message=f"Invalid source {resource_label.lower()} name: {error.message}",
            path=error.path,
        )

    target_path, error = _resolve_target(base, target_name, resource_label)
    if error:
        return None, None, OperationResult(
            action="validate",
            success=False,
            message=f"Invalid target {resource_label.lower()} name: {error.message}",
            path=error.path,
        )

    return source_path, target_path, None


def _rename_path(source_path: Path, target_path: Path) -> None:
    source_path.rename(target_path)


def _move_path(source_path: Path, target_path: Path) -> None:
    shutil.move(str(source_path), str(target_path))


def _append_journal_entry(base: Path, entry: JournalEntry) -> None:
    _ensure_runtime_layout(base)
    entries = _load_journal(base)
    entries.append(entry)
    _save_journal(base, entries)


def _read_utf8_text_file(path: Path) -> tuple[Optional[str], Optional[str]]:
    try:
        file_bytes = path.read_bytes()
    except OSError as exc:
        return None, f"Failed to read file content: {exc}"
    if b"\x00" in file_bytes:
        return None, f"Refusing to process binary file content: {path}"
    try:
        return file_bytes.decode("utf-8"), None
    except UnicodeDecodeError:
        return None, f"Refusing to process non-UTF-8 file content: {path}"


def _read_file_bytes(path: Path) -> tuple[Optional[bytes], Optional[str]]:
    try:
        return path.read_bytes(), None
    except OSError as exc:
        return None, f"Failed to read file bytes: {exc}"


def _sha256_hexdigest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _fingerprint_file(path: Path) -> tuple[Optional[int], Optional[str], Optional[str]]:
    payload, read_error = _read_file_bytes(path)
    if read_error is not None or payload is None:
        return None, None, read_error
    return len(payload), _sha256_hexdigest(payload), None


def _fingerprint_folder_tree(path: Path) -> tuple[Optional[Dict[str, object]], Optional[str]]:
    if not path.exists() or not path.is_dir():
        return None, f"Copied target is not a folder: {path}"

    dirs: List[str] = []
    files: List[Dict[str, object]] = []
    for current_root, dir_names, file_names in os.walk(path):
        dir_names.sort()
        file_names.sort()
        current_path = Path(current_root)
        relative_dir = current_path.relative_to(path)
        if relative_dir != Path("."):
            dirs.append(relative_dir.as_posix())
        for file_name in file_names:
            file_path = current_path / file_name
            if not file_path.is_file():
                return None, f"Copied folder contains a non-file entry: {file_path}"
            file_size, file_sha256, fingerprint_error = _fingerprint_file(file_path)
            if fingerprint_error is not None or file_size is None or file_sha256 is None:
                return None, fingerprint_error or f"Failed to fingerprint copied file: {file_path}"
            relative_file = file_path.relative_to(path).as_posix()
            files.append(
                {
                    "path": relative_file,
                    "size": file_size,
                    "sha256": file_sha256,
                }
            )

    return {
        "dirs": dirs,
        "files": files,
    }, None


def _snapshot_folder_tree_for_rollback(path: Path) -> tuple[Optional[Dict[str, object]], Optional[str]]:
    if not path.exists() or not path.is_dir():
        return None, f"Copied target is not a folder: {path}"

    dirs: List[str] = []
    files: List[Dict[str, object]] = []
    for current_root, dir_names, file_names in os.walk(path):
        dir_names.sort()
        file_names.sort()
        current_path = Path(current_root)
        relative_dir = current_path.relative_to(path)
        if relative_dir != Path("."):
            dirs.append(relative_dir.as_posix())
        for file_name in file_names:
            file_path = current_path / file_name
            if not file_path.is_file():
                return None, f"Copied folder contains a non-file entry: {file_path}"
            payload, read_error = _read_file_bytes(file_path)
            if read_error is not None or payload is None:
                return None, read_error or f"Failed to snapshot copied folder file: {file_path}"
            files.append(
                {
                    "path": file_path.relative_to(path).as_posix(),
                    "content_bytes": payload.hex(),
                }
            )

    return {
        "dirs": dirs,
        "files": files,
    }, None


def _restore_folder_tree_from_snapshot(path: Path, snapshot: Dict[str, object]) -> Optional[str]:
    dirs = snapshot.get("dirs")
    files = snapshot.get("files")
    if not isinstance(dirs, list) or not isinstance(files, list):
        return "Folder rollback snapshot metadata was invalid."

    try:
        path.mkdir(parents=True, exist_ok=True)
        for dir_relative in dirs:
            if not isinstance(dir_relative, str):
                return "Folder rollback snapshot metadata was invalid."
            (path / dir_relative).mkdir(parents=True, exist_ok=True)
        for file_item in files:
            if not isinstance(file_item, dict):
                return "Folder rollback snapshot metadata was invalid."
            relative_path = file_item.get("path")
            content_hex = file_item.get("content_bytes")
            if not isinstance(relative_path, str) or not isinstance(content_hex, str):
                return "Folder rollback snapshot metadata was invalid."
            file_path = path / relative_path
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_bytes(bytes.fromhex(content_hex))
    except (OSError, ValueError) as exc:
        return f"Failed to restore copied folder subtree: {exc}"

    return None


def _prepare_edit_target(
    base: Path,
    name: str,
    edit_mode: str,
) -> tuple[Optional[Path], Optional[str], Optional[bool], Optional[str], Optional[OperationResult]]:
    target, error = _resolve_target(base, name, "File")
    if error:
        return None, None, None, None, OperationResult(
            action="edit",
            success=False,
            message=error.message,
            path=error.path,
        )

    normalized_mode = edit_mode.strip().lower()
    if normalized_mode not in {"write", "append", "replace"}:
        return target, None, None, None, OperationResult(
            action="edit",
            success=False,
            message=f"Unsupported edit mode: {edit_mode}",
            path=str(target),
        )

    if target.exists() and target.is_dir():
        return target, None, None, None, OperationResult(
            action="edit",
            success=False,
            message=f"Cannot edit a directory target as a file: {target}",
            path=str(target),
        )

    if normalized_mode == "replace" and not target.exists():
        return target, normalized_mode, None, None, OperationResult(
            action="edit",
            success=False,
            message=f"Replace requires an existing file: {target}",
            path=str(target),
        )

    existed_before = target.exists()
    existing_text: Optional[str] = None
    if existed_before:
        try:
            size = target.stat().st_size
        except OSError as exc:
            return target, normalized_mode, None, None, OperationResult(
                action="edit",
                success=False,
                message=f"Failed to inspect file before editing: {exc}",
                path=str(target),
            )
        if size > MAX_EDIT_FILE_SIZE_BYTES:
            return target, normalized_mode, None, None, OperationResult(
                action="edit",
                success=False,
                message=(
                    f"Refusing to edit files larger than {MAX_EDIT_FILE_SIZE_BYTES} byte(s): "
                    f"{target}"
                ),
                path=str(target),
                items=size,
            )
        existing_text, read_error = _read_utf8_text_file(target)
        if read_error is not None:
            return target, normalized_mode, None, None, OperationResult(
                action="edit",
                success=False,
                message=read_error,
                path=str(target),
            )

    return target, normalized_mode, existed_before, existing_text, None


def preflight_batch_append_files(
    base: Path,
    target_names: List[str],
    content: str,
) -> OperationResult:
    return preflight_batch_edit_files(base, target_names, content, "append")


def preflight_batch_edit_files(
    base: Path,
    target_names: List[str],
    content: str,
    edit_mode: str,
    *,
    allow_missing_for_write: bool = True,
) -> OperationResult:
    if content == "":
        return OperationResult(
            action="batch",
            success=False,
            message="Batch edit requires non-empty content.",
            path=str(base),
        )

    normalized_mode = edit_mode.strip().lower()
    if normalized_mode not in {"write", "append", "replace"}:
        return OperationResult(
            action="batch",
            success=False,
            message=f"Unsupported batch edit mode: {edit_mode}",
            path=str(base),
        )

    validated_targets: List[str] = []
    for target_name in target_names:
        target_path, _, existed_before, _, error = _prepare_edit_target(
            base,
            target_name,
            normalized_mode,
        )
        if error is not None:
            return OperationResult(
                action="batch",
                success=False,
                message=error.message,
                path=error.path,
            )
        if target_path is None:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch edit failed to resolve target: {target_name}",
                path=str(target_path or base / target_name),
            )
        if normalized_mode in {"append", "replace"} and not existed_before:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch edit requires an existing file: {target_path or target_name}",
                path=str(target_path or base / target_name),
            )
        if normalized_mode == "write" and not allow_missing_for_write and not existed_before:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch edit requires an existing file: {target_path or target_name}",
                path=str(target_path or base / target_name),
            )
        validated_targets.append(target_path.name)

    return OperationResult(
        action="batch",
        success=True,
        message=f"Batch {normalized_mode} preflight passed for {len(validated_targets)} file(s).",
        path=str(base),
        items=len(validated_targets),
        metadata={"validated_targets": validated_targets, "edit_mode": normalized_mode},
    )


def preflight_batch_create_entries(
    base: Path,
    target_names: List[str],
    resource_type: str,
) -> OperationResult:
    validated_targets: List[str] = []
    label = "File" if resource_type == "file" else "Folder"

    for target_name in target_names:
        target_path, error = _resolve_target(base, target_name, label)
        if error is not None:
            return OperationResult(
                action="batch",
                success=False,
                message=error.message,
                path=error.path,
            )
        if target_path is None:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch create failed to resolve target: {target_name}",
                path=str(base / target_name),
            )
        if target_path.exists():
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch create target already exists: {target_path}",
                path=str(target_path),
            )
        validated_targets.append(target_path.name)

    return OperationResult(
        action="batch",
        success=True,
        message=f"Batch create preflight passed for {len(validated_targets)} {resource_type}(s).",
        path=str(base),
        items=len(validated_targets),
        metadata={"validated_targets": validated_targets, "resource_type": resource_type},
    )


def preflight_batch_delete_entries(
    base: Path,
    target_names: List[str],
    resource_type: str,
) -> OperationResult:
    validated_targets: List[str] = []
    seen_targets = set()
    label = "File" if resource_type == "file" else "Folder"

    for target_name in target_names:
        normalized_name = target_name.strip()
        if normalized_name in seen_targets:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch delete target is duplicated: {normalized_name}",
                path=str(base / normalized_name),
            )
        seen_targets.add(normalized_name)
        target_path, error = _resolve_target(base, target_name, label)
        if error is not None:
            return OperationResult(
                action="batch",
                success=False,
                message=error.message,
                path=error.path,
            )
        if target_path is None:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch delete failed to resolve target: {target_name}",
                path=str(base / normalized_name),
            )
        exists = target_path.is_file() if resource_type == "file" else target_path.is_dir()
        if not exists:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch delete requires an existing {resource_type}: {target_path}",
                path=str(target_path),
            )
        validated_targets.append(target_path.name)

    return OperationResult(
        action="batch",
        success=True,
        message=f"Batch delete preflight passed for {len(validated_targets)} {resource_type}(s).",
        path=str(base),
        items=len(validated_targets),
        metadata={"validated_targets": validated_targets, "resource_type": resource_type},
    )


def preflight_batch_transfer_to_folder(
    base: Path,
    target_names: List[str],
    destination_name: str,
    resource_type: str,
    *,
    transfer_action: str,
) -> OperationResult:
    destination_path, error = _resolve_target(base, destination_name, "Folder")
    if error is not None:
        return OperationResult(
            action="batch",
            success=False,
            message=f"Invalid destination folder name: {error.message}",
            path=error.path,
        )
    if destination_path is None:
        return OperationResult(
            action="batch",
            success=False,
            message=f"Batch {transfer_action} failed to resolve destination folder: {destination_name}",
            path=str(base / destination_name.strip()),
        )
    if not destination_path.exists() or not destination_path.is_dir():
        return OperationResult(
            action="batch",
            success=False,
            message=f"Destination folder not found: {destination_path}",
            path=str(destination_path),
        )

    validated_targets: List[str] = []
    seen_targets = set()
    source_label = "File" if resource_type == "file" else "Folder"

    for target_name in target_names:
        normalized_name = target_name.strip()
        if normalized_name in seen_targets:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch {transfer_action} target is duplicated: {normalized_name}",
                path=str(base / normalized_name),
            )
        seen_targets.add(normalized_name)

        source_path, error = _resolve_target(base, target_name, source_label)
        if error is not None:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Invalid source {resource_type} name: {error.message}",
                path=error.path,
            )
        if source_path is None:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Batch {transfer_action} failed to resolve source: {target_name}",
                path=str(base / normalized_name),
            )
        exists = source_path.is_file() if resource_type == "file" else source_path.is_dir()
        if not exists:
            return OperationResult(
                action="batch",
                success=False,
                message=f"Source {resource_type} not found: {source_path}",
                path=str(source_path),
            )
        if resource_type == "folder" and _path_is_relative_to(destination_path, source_path):
            return OperationResult(
                action="batch",
                success=False,
                message=f"Cannot {transfer_action} a folder into itself or one of its child folders.",
                path=str(destination_path),
            )

        destination_target = destination_path / source_path.name
        if destination_target.exists():
            return OperationResult(
                action="batch",
                success=False,
                message=f"Target {resource_type} already exists: {destination_target}",
                path=str(destination_target),
            )
        validated_targets.append(source_path.name)

    return OperationResult(
        action="batch",
        success=True,
        message=(
            f"Batch {transfer_action} preflight passed for {len(validated_targets)} "
            f"{resource_type}(s)."
        ),
        path=str(base),
        items=len(validated_targets),
        metadata={
            "validated_targets": validated_targets,
            "resource_type": resource_type,
            "destination": str(destination_path),
            "transfer_action": transfer_action,
        },
    )


def _undo_path_safety_error(
    entry: JournalEntry,
    *,
    path: Path,
    field_name: str,
    expected_parent: Path,
) -> Optional[OperationResult]:
    if not _path_is_relative_to(path, expected_parent):
        return OperationResult(
            action="undo",
            success=False,
            message=(
                f"Journal path '{field_name}' escapes the allowed base for task "
                f"{entry.task_id}: {path}"
            ),
            path=str(path),
            task_id=entry.task_id,
            metadata={"field": field_name},
        )
    return None


def _undo_runtime_path_error(
    entry: JournalEntry,
    *,
    path: Path,
    field_name: str,
    runtime_parent: Path,
) -> Optional[OperationResult]:
    if _path_is_relative_to(path, runtime_parent):
        return OperationResult(
            action="undo",
            success=False,
            message=(
                f"Journal path '{field_name}' targets internal agent runtime state for task "
                f"{entry.task_id}: {path}"
            ),
            path=str(path),
            task_id=entry.task_id,
            metadata={"field": field_name},
        )
    return None


def _validate_edit_undo_metadata(base: Path, entry: JournalEntry) -> Optional[OperationResult]:
    if entry.resource_type != "file":
        return OperationResult(
            action="undo",
            success=False,
            message=f"Edit undo only supports file resources for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.file_existed_before, bool):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Edit journal entry has invalid file_existed_before metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if entry.content_after is None or not isinstance(entry.content_after, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Edit journal entry is missing recovery metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if entry.file_existed_before and not isinstance(entry.content_before, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Edit journal entry has invalid content_before metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not entry.file_existed_before and entry.content_before is not None:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Edit journal entry has invalid content_before metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    return None


def _validate_move_undo_metadata(base: Path, entry: JournalEntry) -> Optional[OperationResult]:
    if entry.resource_type not in {"file", "folder"}:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Move journal entry has invalid resource_type metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.source_path, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Move journal entry has invalid source_path metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.recovery_path, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Move journal entry has invalid recovery_path metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not entry.source_path or not entry.recovery_path:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Move journal entry is missing recovery metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    return None


def _validate_copy_undo_metadata(base: Path, entry: JournalEntry) -> Optional[OperationResult]:
    if entry.resource_type not in {"file", "folder"}:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Copy undo has invalid resource_type metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.source_path, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Copy journal entry has invalid source_path metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.recovery_path, str):
        return OperationResult(
            action="undo",
            success=False,
            message=f"Copy journal entry has invalid recovery_path metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not entry.source_path or not entry.recovery_path:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Copy journal entry is missing recovery metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if entry.resource_type == "file":
        if not isinstance(entry.copy_size_bytes, int) or entry.copy_size_bytes < 0:
            return OperationResult(
                action="undo",
                success=False,
                message=f"Copy journal entry has invalid copy_size_bytes metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
        if not isinstance(entry.copy_sha256, str) or not entry.copy_sha256:
            return OperationResult(
                action="undo",
                success=False,
                message=f"Copy journal entry has invalid copy_sha256 metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
    else:
        manifest = entry.copy_tree_manifest
        if not isinstance(manifest, dict):
            return OperationResult(
                action="undo",
                success=False,
                message=f"Copy journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
        dirs = manifest.get("dirs")
        files = manifest.get("files")
        if not isinstance(dirs, list) or not isinstance(files, list):
            return OperationResult(
                action="undo",
                success=False,
                message=f"Copy journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
        for item in dirs:
            if not isinstance(item, str):
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Copy journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                    path=str(_journal_path(base)),
                    task_id=entry.task_id,
                )
        for item in files:
            if not isinstance(item, dict):
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Copy journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                    path=str(_journal_path(base)),
                    task_id=entry.task_id,
                )
            if (
                not isinstance(item.get("path"), str)
                or not isinstance(item.get("size"), int)
                or item.get("size") < 0
                or not isinstance(item.get("sha256"), str)
                or not item.get("sha256")
            ):
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Copy journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                    path=str(_journal_path(base)),
                    task_id=entry.task_id,
                )
    return None


def _validate_create_undo_metadata(base: Path, entry: JournalEntry) -> Optional[OperationResult]:
    if entry.resource_type not in {"file", "folder"}:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Create undo has invalid resource_type metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if not isinstance(entry.source_path, str) or not entry.source_path:
        return OperationResult(
            action="undo",
            success=False,
            message=f"Create journal entry has invalid source_path metadata for task {entry.task_id}.",
            path=str(_journal_path(base)),
            task_id=entry.task_id,
        )
    if entry.resource_type == "file":
        if not isinstance(entry.copy_size_bytes, int) or entry.copy_size_bytes < 0:
            return OperationResult(
                action="undo",
                success=False,
                message=f"Create journal entry has invalid copy_size_bytes metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
        if not isinstance(entry.copy_sha256, str) or not entry.copy_sha256:
            return OperationResult(
                action="undo",
                success=False,
                message=f"Create journal entry has invalid copy_sha256 metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
    else:
        manifest = entry.copy_tree_manifest
        if not isinstance(manifest, dict):
            return OperationResult(
                action="undo",
                success=False,
                message=f"Create journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
        dirs = manifest.get("dirs")
        files = manifest.get("files")
        if dirs != [] or files != []:
            return OperationResult(
                action="undo",
                success=False,
                message=f"Create journal entry has invalid copy_tree_manifest metadata for task {entry.task_id}.",
                path=str(_journal_path(base)),
                task_id=entry.task_id,
            )
    return None


def create_folder(base: Path, name: str, *, task_id: Optional[str] = None) -> OperationResult:
    target, error = _resolve_target(base, name, "Folder")
    if error:
        return OperationResult(
            action="create",
            success=False,
            message=error.message,
            path=error.path,
        )
    if target.exists():
        return OperationResult(
            action="create",
            success=False,
            message=f"Folder already exists: {target}",
            path=str(target),
        )

    target.mkdir(parents=True)
    task_id = task_id or uuid.uuid4().hex
    manifest, manifest_error = _fingerprint_folder_tree(target)
    if manifest_error is not None or manifest is None:
        shutil.rmtree(target, ignore_errors=True)
        return OperationResult(
            action="create",
            success=False,
            message=manifest_error or f"Failed to fingerprint created folder: {target}",
            path=str(target),
            task_id=task_id,
        )
    try:
        _append_journal_entry(
            base,
            JournalEntry(
                task_id=task_id,
                action="create",
                resource_type="folder",
                source_path=str(target),
                deleted_at=_timestamp(),
                copy_tree_manifest=manifest,
            ),
        )
    except JournalError as exc:
        try:
            shutil.rmtree(target)
        except OSError as rollback_exc:
            return OperationResult(
                action="create",
                success=False,
                message=(
                    "Create made the folder but failed to persist the journal, "
                    f"and rollback also failed: {rollback_exc}"
                ),
                path=str(target),
                task_id=task_id,
                metadata={
                    "source_path": str(target),
                    "journal_error": str(exc),
                    "rollback_failed": True,
                },
            )
        return OperationResult(
            action="create",
            success=False,
            message=f"{exc} Create was rolled back and the folder was removed.",
            path=str(target),
            task_id=task_id,
        )
    return OperationResult(
        action="create",
        success=True,
        message=f"Created: {target}",
        changed=True,
        path=str(target),
        task_id=task_id,
        metadata={
            "source_path": str(target),
            "storage": "create_journal",
        },
    )


def list_folders(base: Path) -> OperationResult:
    if not base.exists():
        return OperationResult(
            action="list",
            success=False,
            message=f"Path does not exist: {base}",
            path=str(base),
        )

    folders = sorted(
        path.name for path in base.iterdir() if path.is_dir() and path.name != RUNTIME_DIR_NAME
    )
    if not folders:
        return OperationResult(
            action="list",
            success=True,
            message="No folders found.",
            path=str(base),
        )

    return OperationResult(
        action="list",
        success=True,
        message=f"Found {len(folders)} folder(s).",
        path=str(base),
        folders=folders,
    )


def _parse_integer_filter(value: object) -> Optional[int]:
    try:
        return int(str(value).strip())
    except (TypeError, ValueError):
        return None


def _parse_datetime_filter(value: object) -> Optional[datetime]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    normalized = text.replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        try:
            parsed = datetime.fromisoformat(f"{normalized}T00:00:00")
        except ValueError:
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _validate_filter_values(filters: Dict[str, object]) -> Optional[str]:
    for key in ("min_size_bytes", "max_size_bytes", "depth_lte", "depth_gte", "modified_within_days", "limit"):
        if key in filters and _parse_integer_filter(filters.get(key)) is None:
            return f"Filter '{key}' requires an integer value."
    for key in ("modified_after", "modified_before"):
        if key in filters and _parse_datetime_filter(filters.get(key)) is None:
            return f"Filter '{key}' requires an ISO date or datetime value."
    for key in ("name_regex", "path_regex"):
        if key not in filters:
            continue
        try:
            re.compile(str(filters.get(key)))
        except re.error:
            return f"Filter '{key}' requires a valid regular expression."
    return None


def _path_depth(relative_path: Path) -> int:
    return max(len(relative_path.parts) - 1, 0)


def _file_contains_text_filter(path: Path, needle: str) -> tuple[bool, Optional[str]]:
    normalized_needle = needle.lower()
    if not normalized_needle:
        return True, None
    try:
        size_bytes = path.stat().st_size
    except OSError as exc:
        return False, f"Failed to inspect file content: {exc}"
    if size_bytes > MAX_CONTENT_SEARCH_FILE_SIZE_BYTES:
        return False, "content_too_large"

    decoder = codecs.getincrementaldecoder("utf-8")()
    overlap = max(len(normalized_needle) - 1, 0)
    buffered = ""
    try:
        with path.open("rb") as handle:
            while True:
                chunk = handle.read(CONTENT_SEARCH_CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                if b"\x00" in chunk:
                    return False, f"Refusing to process binary file content: {path}"
                decoded = decoder.decode(chunk)
                haystack = buffered + decoded
                if normalized_needle in haystack.lower():
                    return True, None
                buffered = haystack[-overlap:] if overlap else ""
            haystack = buffered + decoder.decode(b"", final=True)
    except OSError as exc:
        return False, f"Failed to read file content: {exc}"
    except UnicodeDecodeError:
        return False, f"Refusing to process non-UTF-8 file content: {path}"
    return normalized_needle in haystack.lower(), None


def _matches_filters(
    path: Path,
    relative_path: Path,
    filters: Dict[str, object],
    *,
    warnings: Optional[Dict[str, int]] = None,
) -> bool:
    if not filters:
        return True

    lowered_name = path.name.lower()
    lowered_relative = relative_path.as_posix().lower()
    name_equals = filters.get("name_equals")
    if name_equals is not None and str(name_equals).lower() != lowered_name:
        return False

    name_prefix = filters.get("name_prefix")
    if name_prefix is not None and not lowered_name.startswith(str(name_prefix).lower()):
        return False

    name_contains = filters.get("name_contains")
    if name_contains is not None and str(name_contains).lower() not in lowered_name:
        return False

    name_glob = filters.get("name_glob")
    if name_glob is not None and not fnmatch.fnmatchcase(lowered_name, str(name_glob).lower()):
        return False

    name_regex = filters.get("name_regex")
    if name_regex is not None:
        try:
            if re.search(str(name_regex), path.name, flags=re.IGNORECASE) is None:
                return False
        except re.error:
            return False

    suffix = filters.get("suffix")
    if suffix is not None:
        normalized_suffix = str(suffix).lower().lstrip(".")
        if not normalized_suffix:
            return False
        if not lowered_name.endswith(f".{normalized_suffix}"):
            return False

    path_contains = filters.get("path_contains")
    if path_contains is not None and str(path_contains).lower() not in lowered_relative:
        return False

    path_glob = filters.get("path_glob")
    if path_glob is not None and not fnmatch.fnmatchcase(lowered_relative, str(path_glob).lower()):
        return False

    path_regex = filters.get("path_regex")
    if path_regex is not None:
        try:
            if re.search(str(path_regex), relative_path.as_posix(), flags=re.IGNORECASE) is None:
                return False
        except re.error:
            return False

    min_size_bytes = filters.get("min_size_bytes")
    if min_size_bytes is not None:
        parsed_min_size = _parse_integer_filter(min_size_bytes)
        if parsed_min_size is None or path.stat().st_size < parsed_min_size:
            return False

    max_size_bytes = filters.get("max_size_bytes")
    if max_size_bytes is not None:
        parsed_max_size = _parse_integer_filter(max_size_bytes)
        if parsed_max_size is None or path.stat().st_size > parsed_max_size:
            return False

    modified_after = filters.get("modified_after")
    if modified_after is not None:
        parsed_after = _parse_datetime_filter(modified_after)
        if parsed_after is None:
            return False
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if modified_at < parsed_after:
            return False

    modified_before = filters.get("modified_before")
    if modified_before is not None:
        parsed_before = _parse_datetime_filter(modified_before)
        if parsed_before is None:
            return False
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if modified_at > parsed_before:
            return False

    modified_within_days = filters.get("modified_within_days")
    if modified_within_days is not None:
        parsed_days = _parse_integer_filter(modified_within_days)
        if parsed_days is None or parsed_days < 0:
            return False
        modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        age_seconds = (datetime.now(timezone.utc) - modified_at).total_seconds()
        if age_seconds > parsed_days * 86400:
            return False

    depth_lte = filters.get("depth_lte")
    if depth_lte is not None:
        parsed_depth_lte = _parse_integer_filter(depth_lte)
        if parsed_depth_lte is None or _path_depth(relative_path) > parsed_depth_lte:
            return False

    depth_gte = filters.get("depth_gte")
    if depth_gte is not None:
        parsed_depth_gte = _parse_integer_filter(depth_gte)
        if parsed_depth_gte is None or _path_depth(relative_path) < parsed_depth_gte:
            return False

    content_contains = filters.get("content_contains")
    if content_contains is not None:
        if not path.is_file():
            return False
        matched, read_error = _file_contains_text_filter(path, str(content_contains))
        if read_error == "content_too_large":
            if warnings is not None:
                warnings["content_too_large"] = warnings.get("content_too_large", 0) + 1
            return False
        if read_error is not None:
            return False
        if not matched:
            return False

    return True


def _validate_filters(filters: Dict[str, object]) -> Optional[str]:
    allowed = {
        "name_contains",
        "suffix",
        "name_prefix",
        "name_equals",
        "name_glob",
        "name_regex",
        "path_contains",
        "path_glob",
        "path_regex",
        "min_size_bytes",
        "max_size_bytes",
        "modified_after",
        "modified_before",
        "modified_within_days",
        "depth_lte",
        "depth_gte",
        "content_contains",
        "limit",
    }
    unknown = sorted(str(key) for key in filters if str(key) not in allowed)
    if unknown:
        return f"Unsupported filter keys: {', '.join(unknown)}"
    return _validate_filter_values(filters)


def _iter_search_paths(
    base: Path,
    *,
    want_dirs: bool,
    recursive: bool,
):
    if recursive:
        for root, dir_names, file_names in os.walk(base):
            dir_names[:] = sorted(name for name in dir_names if name != RUNTIME_DIR_NAME)
            root_path = Path(root)
            yield None, root_path, len(dir_names) + len(file_names)
            if want_dirs:
                for name in dir_names:
                    yield root_path / name, root_path, 0
            else:
                for name in sorted(file_names):
                    yield root_path / name, root_path, 0
        return

    entries = sorted(base.iterdir())
    yield None, base, len(entries)
    if want_dirs:
        for path in entries:
            if path.is_dir() and path.name != RUNTIME_DIR_NAME:
                yield path, base, 0
        return
    for path in entries:
        if path.is_file():
            yield path, base, 0


def _search_requires_recursive(filters: Dict[str, object]) -> bool:
    recursive_keys = {
        "path_contains",
        "path_glob",
        "path_regex",
        "min_size_bytes",
        "max_size_bytes",
        "modified_after",
        "modified_before",
        "modified_within_days",
        "depth_lte",
        "depth_gte",
        "content_contains",
    }
    return any(key in filters for key in recursive_keys)


def _search_limit(filters: Dict[str, object]) -> Optional[int]:
    parsed = _parse_integer_filter(filters.get("limit"))
    if parsed is None or parsed <= 0:
        return None
    return parsed


def _build_search_match_metadata(base: Path, path: Path, relative_path: Path, *, want_dirs: bool) -> Dict[str, object]:
    stat_result = path.stat()
    return {
        "path": relative_path.as_posix(),
        "name": path.name,
        "kind": "folder" if want_dirs else "file",
        "depth": _path_depth(relative_path),
        "size_bytes": None if want_dirs else stat_result.st_size,
        "modified_at": datetime.fromtimestamp(stat_result.st_mtime, tz=timezone.utc).isoformat(),
    }


def _relative_match_paths(
    base: Path,
    *,
    want_dirs: bool,
    filters: Dict[str, object],
) -> tuple[List[str], List[Dict[str, object]], Dict[str, object]]:
    matches: List[str] = []
    match_metadata: List[Dict[str, object]] = []
    recursive = _search_requires_recursive(filters)
    scanned_count = 0
    evaluated_count = 0
    walked_directory_count = 0
    limit = _search_limit(filters)
    truncated = False
    warning_counts: Dict[str, int] = {}
    for path, root_path, enumerated_count in _iter_search_paths(
        base,
        want_dirs=want_dirs,
        recursive=recursive,
    ):
        if path is None:
            walked_directory_count += 1
            scanned_count += enumerated_count
            continue
        evaluated_count += 1
        relative_path = path.relative_to(base)
        if _matches_filters(path, relative_path, filters, warnings=warning_counts):
            matches.append(relative_path.as_posix())
            match_metadata.append(
                _build_search_match_metadata(base, path, relative_path, want_dirs=want_dirs)
            )
            if limit is not None and len(matches) >= limit:
                truncated = True
                break
    return matches, match_metadata, {
        "scanned_count": scanned_count,
        "evaluated_count": evaluated_count,
        "recursive": recursive,
        "truncated": truncated,
        "walked_directory_count": walked_directory_count,
        "warning_counts": warning_counts,
    }


def _validate_search_base(base: Path) -> Optional[OperationResult]:
    if not base.exists():
        return OperationResult(
            action="search",
            success=False,
            message=f"Path does not exist: {base}",
            path=str(base),
        )
    if not base.is_dir():
        return OperationResult(
            action="search",
            success=False,
            message=f"Path is not a directory: {base}",
            path=str(base),
        )
    return None


def search_folders(base: Path, filters: Dict[str, object]) -> OperationResult:
    search_base_error = _validate_search_base(base)
    if search_base_error:
        return search_base_error
    filter_error = _validate_filters(filters)
    if filter_error:
        return OperationResult(
            action="search",
            success=False,
            message=filter_error,
            path=str(base),
        )

    matches, match_metadata, scan_metadata = _relative_match_paths(
        base,
        want_dirs=True,
        filters=filters,
    )
    if not matches:
        return OperationResult(
            action="search",
            success=True,
            message="No matching folders found.",
            path=str(base),
            items=0,
            metadata={
                "filters": dict(filters),
                "match_count": 0,
                "matches": [],
                "scanned_count": scan_metadata["scanned_count"],
                "evaluated_count": scan_metadata["evaluated_count"],
                "recursive": scan_metadata["recursive"],
                "limit": _search_limit(filters),
                "truncated": scan_metadata["truncated"],
                "walked_directory_count": scan_metadata["walked_directory_count"],
                "warning_counts": scan_metadata["warning_counts"],
            },
        )

    message = f"Found {len(matches)} matching folder(s)."
    if scan_metadata["truncated"]:
        message += " Results were truncated by the search limit."
    return OperationResult(
        action="search",
        success=True,
        message=message,
        path=str(base),
        folders=matches,
        items=len(matches),
        metadata={
            "filters": dict(filters),
            "match_count": len(matches),
            "matches": match_metadata,
            "scanned_count": scan_metadata["scanned_count"],
            "evaluated_count": scan_metadata["evaluated_count"],
            "recursive": scan_metadata["recursive"],
            "limit": _search_limit(filters),
            "truncated": scan_metadata["truncated"],
            "walked_directory_count": scan_metadata["walked_directory_count"],
            "warning_counts": scan_metadata["warning_counts"],
        },
    )


def create_file(base: Path, name: str, *, task_id: Optional[str] = None) -> OperationResult:
    target, error = _resolve_target(base, name, "File")
    if error:
        return OperationResult(
            action="create",
            success=False,
            message=error.message,
            path=error.path,
        )
    if target.exists():
        return OperationResult(
            action="create",
            success=False,
            message=f"File already exists: {target}",
            path=str(target),
        )

    target.touch()
    task_id = task_id or uuid.uuid4().hex
    size_bytes, sha256, fingerprint_error = _fingerprint_file(target)
    if fingerprint_error is not None or size_bytes is None or sha256 is None:
        try:
            target.unlink()
        except OSError:
            pass
        return OperationResult(
            action="create",
            success=False,
            message=fingerprint_error or f"Failed to fingerprint created file: {target}",
            path=str(target),
            task_id=task_id,
        )
    try:
        _append_journal_entry(
            base,
            JournalEntry(
                task_id=task_id,
                action="create",
                resource_type="file",
                source_path=str(target),
                deleted_at=_timestamp(),
                copy_size_bytes=size_bytes,
                copy_sha256=sha256,
            ),
        )
    except JournalError as exc:
        try:
            target.unlink()
        except OSError as rollback_exc:
            return OperationResult(
                action="create",
                success=False,
                message=(
                    "Create made the file but failed to persist the journal, "
                    f"and rollback also failed: {rollback_exc}"
                ),
                path=str(target),
                task_id=task_id,
                metadata={
                    "source_path": str(target),
                    "journal_error": str(exc),
                    "rollback_failed": True,
                },
            )
        return OperationResult(
            action="create",
            success=False,
            message=f"{exc} Create was rolled back and the file was removed.",
            path=str(target),
            task_id=task_id,
        )
    return OperationResult(
        action="create",
        success=True,
        message=f"Created file: {target}",
        changed=True,
        path=str(target),
        task_id=task_id,
        metadata={
            "source_path": str(target),
            "storage": "create_journal",
        },
    )


def list_files(base: Path) -> OperationResult:
    if not base.exists():
        return OperationResult(
            action="list",
            success=False,
            message=f"Path does not exist: {base}",
            path=str(base),
        )

    files = sorted(path.name for path in base.iterdir() if path.is_file())
    if not files:
        return OperationResult(
            action="list",
            success=True,
            message="No files found.",
            path=str(base),
        )

    return OperationResult(
        action="list",
        success=True,
        message=f"Found {len(files)} file(s).",
        path=str(base),
        files=files,
    )


def search_files(base: Path, filters: Dict[str, object]) -> OperationResult:
    search_base_error = _validate_search_base(base)
    if search_base_error:
        return search_base_error
    filter_error = _validate_filters(filters)
    if filter_error:
        return OperationResult(
            action="search",
            success=False,
            message=filter_error,
            path=str(base),
        )

    matches, match_metadata, scan_metadata = _relative_match_paths(
        base,
        want_dirs=False,
        filters=filters,
    )
    if not matches:
        return OperationResult(
            action="search",
            success=True,
            message="No matching files found.",
            path=str(base),
            items=0,
            metadata={
                "filters": dict(filters),
                "match_count": 0,
                "matches": [],
                "scanned_count": scan_metadata["scanned_count"],
                "evaluated_count": scan_metadata["evaluated_count"],
                "recursive": scan_metadata["recursive"],
                "limit": _search_limit(filters),
                "truncated": scan_metadata["truncated"],
                "walked_directory_count": scan_metadata["walked_directory_count"],
                "warning_counts": scan_metadata["warning_counts"],
            },
        )

    message = f"Found {len(matches)} matching file(s)."
    if scan_metadata["truncated"]:
        message += " Results were truncated by the search limit."
    return OperationResult(
        action="search",
        success=True,
        message=message,
        path=str(base),
        files=matches,
        items=len(matches),
        metadata={
            "filters": dict(filters),
            "match_count": len(matches),
            "matches": match_metadata,
            "scanned_count": scan_metadata["scanned_count"],
            "evaluated_count": scan_metadata["evaluated_count"],
            "recursive": scan_metadata["recursive"],
            "limit": _search_limit(filters),
            "truncated": scan_metadata["truncated"],
            "walked_directory_count": scan_metadata["walked_directory_count"],
            "warning_counts": scan_metadata["warning_counts"],
        },
    )


def show_folder(base: Path, name: str) -> OperationResult:
    target, error = _resolve_target(base, name, "Folder")
    if error:
        return OperationResult(
            action="show",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not target.exists() or not target.is_dir():
        return OperationResult(
            action="show",
            success=False,
            message=f"Folder not found: {target}",
            path=str(target),
        )

    items = len(list(target.iterdir()))
    return OperationResult(
        action="show",
        success=True,
        message=f"Folder {target.name} contains {items} item(s).",
        path=str(target),
        items=items,
    )


def show_file(base: Path, name: str) -> OperationResult:
    target, error = _resolve_target(base, name, "File")
    if error:
        return OperationResult(
            action="show",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not target.exists() or not target.is_file():
        return OperationResult(
            action="show",
            success=False,
            message=f"File not found: {target}",
            path=str(target),
        )

    size = target.stat().st_size
    return OperationResult(
        action="show",
        success=True,
        message=f"File {target.name} is {size} byte(s).",
        path=str(target),
        items=size,
    )


def edit_file_content(
    base: Path,
    name: str,
    content: str,
    edit_mode: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    target, normalized_mode, existed_before, existing_text, error = _prepare_edit_target(
        base,
        name,
        edit_mode,
    )
    if error:
        return error
    if target is None or normalized_mode is None or existed_before is None:
        return OperationResult(
            action="edit",
            success=False,
            message="Failed to prepare the target file for editing.",
            path=str(base),
        )

    try:
        if normalized_mode in {"write", "replace"}:
            # `write` and `replace` both set the full file content using UTF-8.
            target.write_text(content, encoding="utf-8")
        else:
            with target.open("a", encoding="utf-8") as handle:
                handle.write(content)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to edit file: {exc}",
            path=str(target),
        )

    after_content = content if normalized_mode in {"write", "replace"} else (existing_text or "") + content
    edit_task_id = task_id or uuid.uuid4().hex if record_journal else None
    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=edit_task_id or "",
                    action="edit",
                    resource_type="file",
                    source_path=str(target),
                    deleted_at=_timestamp(),
                    file_existed_before=existed_before,
                    content_before=existing_text,
                    content_after=after_content,
                    edit_mode=normalized_mode,
                ),
            )
        except JournalError as exc:
            try:
                if existed_before:
                    target.write_text(existing_text or "", encoding="utf-8")
                elif target.exists():
                    target.unlink()
            except OSError as rollback_exc:
                return OperationResult(
                    action="edit",
                    success=False,
                    message=(
                        "Edit changed the file but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target),
                    task_id=edit_task_id,
                    metadata={
                        "source_path": str(target),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="edit",
                success=False,
                message=f"{exc} Edit was rolled back and the original file state was restored.",
                path=str(target),
                task_id=edit_task_id,
            )

    verb = {
        "write": "Wrote",
        "append": "Appended",
        "replace": "Replaced",
    }[normalized_mode]
    return OperationResult(
        action="edit",
        success=True,
        message=f"{verb} content in file: {target}",
        changed=True,
        path=str(target),
        items=len(content),
        task_id=edit_task_id,
        metadata={
            "source_path": str(target),
            "storage": "edit_journal",
            "edit_mode": normalized_mode,
        },
    )


def append_to_existing_file_content(
    base: Path,
    name: str,
    content: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    target, normalized_mode, existed_before, existing_text, error = _prepare_edit_target(
        base,
        name,
        "append",
    )
    if error:
        return error
    if target is None or normalized_mode != "append" or existed_before is not True:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Batch edit requires an existing file: {target or (base / name)}",
            path=str(target or (base / name)),
        )

    try:
        file_descriptor = os.open(target, os.O_RDWR)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to open existing file for append: {exc}",
            path=str(target),
        )

    try:
        with os.fdopen(file_descriptor, "r+", encoding="utf-8") as handle:
            handle.seek(0, os.SEEK_END)
            handle.write(content)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to edit file: {exc}",
            path=str(target),
        )

    after_content = (existing_text or "") + content
    edit_task_id = task_id or uuid.uuid4().hex if record_journal else None
    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=edit_task_id or "",
                    action="edit",
                    resource_type="file",
                    source_path=str(target),
                    deleted_at=_timestamp(),
                    file_existed_before=True,
                    content_before=existing_text,
                    content_after=after_content,
                    edit_mode="append",
                ),
            )
        except JournalError as exc:
            try:
                target.write_text(existing_text or "", encoding="utf-8")
            except OSError as rollback_exc:
                return OperationResult(
                    action="edit",
                    success=False,
                    message=(
                        "Edit changed the file but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target),
                    task_id=edit_task_id,
                    metadata={
                        "source_path": str(target),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="edit",
                success=False,
                message=f"{exc} Edit was rolled back and the original file state was restored.",
                path=str(target),
                task_id=edit_task_id,
            )

    return OperationResult(
        action="edit",
        success=True,
        message=f"Appended content in file: {target}",
        changed=True,
        path=str(target),
        items=len(content),
        task_id=edit_task_id,
        metadata={
            "source_path": str(target),
            "storage": "edit_journal",
            "edit_mode": "append",
        },
    )


def write_existing_file_content(
    base: Path,
    name: str,
    content: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    target, normalized_mode, existed_before, existing_text, error = _prepare_edit_target(
        base,
        name,
        "write",
    )
    if error:
        return error
    if target is None or normalized_mode != "write" or existed_before is not True:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Batch edit requires an existing file: {target or (base / name)}",
            path=str(target or (base / name)),
        )

    try:
        file_descriptor = os.open(target, os.O_RDWR)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to open existing file for write: {exc}",
            path=str(target),
        )

    try:
        with os.fdopen(file_descriptor, "r+", encoding="utf-8") as handle:
            handle.seek(0)
            handle.truncate()
            handle.write(content)
    except OSError as exc:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Failed to edit file: {exc}",
            path=str(target),
        )

    edit_task_id = task_id or uuid.uuid4().hex if record_journal else None
    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=edit_task_id or "",
                    action="edit",
                    resource_type="file",
                    source_path=str(target),
                    deleted_at=_timestamp(),
                    file_existed_before=True,
                    content_before=existing_text,
                    content_after=content,
                    edit_mode="write",
                ),
            )
        except JournalError as exc:
            try:
                target.write_text(existing_text or "", encoding="utf-8")
            except OSError as rollback_exc:
                return OperationResult(
                    action="edit",
                    success=False,
                    message=(
                        "Edit changed the file but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target),
                    task_id=edit_task_id,
                    metadata={
                        "source_path": str(target),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="edit",
                success=False,
                message=f"{exc} Edit was rolled back and the original file state was restored.",
                path=str(target),
                task_id=edit_task_id,
            )

    return OperationResult(
        action="edit",
        success=True,
        message=f"Wrote content in existing file: {target}",
        changed=True,
        path=str(target),
        items=len(content),
        task_id=edit_task_id,
        metadata={
            "source_path": str(target),
            "storage": "edit_journal",
            "edit_mode": "write",
            "existing_only": True,
        },
    )


def _trash_entry(
    base: Path,
    name: str,
    resource_type: str,
    task_id: Optional[str] = None,
) -> OperationResult:
    label = "Folder" if resource_type == "folder" else "File"
    target, error = _resolve_target(base, name, label)
    if error:
        return OperationResult(
            action="delete",
            success=False,
            message=error.message,
            path=error.path,
        )

    if resource_type == "folder":
        if not target.exists() or not target.is_dir():
            return OperationResult(
                action="delete",
                success=False,
                message=f"Folder not found: {target}",
                path=str(target),
            )
    else:
        if not target.exists() or not target.is_file():
            return OperationResult(
                action="delete",
                success=False,
                message=f"File not found: {target}",
                path=str(target),
            )

    task_id = task_id or uuid.uuid4().hex
    _ensure_runtime_layout(base)
    try:
        _load_journal(base)
    except JournalError as exc:
        return OperationResult(
            action="delete",
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )

    trash_path = _trash_dir(base) / f"{task_id}__{target.name}"
    if trash_path.exists():
        return OperationResult(
            action="delete",
            success=False,
            message=f"Trash target already exists: {trash_path}",
            path=str(trash_path),
        )

    shutil.move(str(target), str(trash_path))
    try:
        _append_journal_entry(
            base,
            JournalEntry(
                task_id=task_id,
                action="delete",
                resource_type=resource_type,
                source_path=str(target),
                deleted_at=_timestamp(),
                trash_path=str(trash_path),
            ),
        )
    except JournalError as exc:
        try:
            shutil.move(str(trash_path), str(target))
        except OSError as rollback_exc:
            return OperationResult(
                action="delete",
                success=False,
                message=(
                    "Delete moved the target into trash but failed to persist the journal, "
                    f"and rollback also failed: {rollback_exc}"
                ),
                path=str(trash_path),
                task_id=task_id,
                metadata={
                    "source_path": str(target),
                    "trash_path": str(trash_path),
                    "journal_error": str(exc),
                    "rollback_failed": True,
                },
            )
        return OperationResult(
            action="delete",
            success=False,
            message=f"{exc} Delete was rolled back and the original target was restored.",
            path=str(target),
            task_id=task_id,
        )
    return OperationResult(
        action="delete",
        success=True,
        message=f"Moved {resource_type} to trash: {target.name}",
        changed=True,
        path=str(trash_path),
        task_id=task_id,
        metadata={
            "source_path": str(target),
            "trash_path": str(trash_path),
            "storage": "trash",
        },
    )


def _undo_task(
    base: Path,
    *,
    target_task_id: Optional[str],
    explicit: bool,
) -> OperationResult:
    try:
        entries = _load_journal(base)
    except JournalError as exc:
        return OperationResult(
            action="undo",
            success=False,
            message=str(exc),
            path=str(_journal_path(base)),
        )
    latest_task_id = None
    if explicit:
        if not isinstance(target_task_id, str) or not target_task_id.strip():
            return OperationResult(
                action="undo",
                success=False,
                message="Undo requires a non-empty task_id.",
                path=str(_journal_path(base)),
            )
        latest_task_id = target_task_id.strip()
    else:
        for entry in reversed(entries):
            if not entry.undone:
                latest_task_id = entry.task_id
                break

        if latest_task_id is None:
            return OperationResult(
                action="undo",
                success=False,
                message="No undoable task found in the operation journal.",
                path=str(_journal_path(base)),
            )

    task_entries = [entry for entry in entries if entry.task_id == latest_task_id and not entry.undone]
    if not task_entries:
        if explicit and any(entry.task_id == latest_task_id for entry in entries):
            return OperationResult(
                action="undo",
                success=False,
                message=f"Task {latest_task_id} is no longer undoable because it was already restored.",
                path=str(_journal_path(base)),
                task_id=latest_task_id,
            )
        return OperationResult(
            action="undo",
            success=False,
            message=(
                f"No undoable task found for task_id {latest_task_id}."
                if explicit
                else "No undoable task found in the operation journal."
            ),
            path=str(_journal_path(base)),
            task_id=latest_task_id if explicit else None,
        )

    task_action = task_entries[0].action if task_entries else ""
    restored_pairs: List[tuple[Path, Path]] = []
    copy_rollback_payloads: List[tuple[Path, bytes]] = []
    copy_folder_rollback_payloads: List[tuple[Path, Dict[str, object]]] = []

    if task_action in {"rename", "move"}:
        for entry in task_entries:
            if task_action == "move":
                move_metadata_error = _validate_move_undo_metadata(base, entry)
                if move_metadata_error is not None:
                    return move_metadata_error
            source_path = Path(entry.source_path)
            source_safety_error = _undo_path_safety_error(
                entry,
                path=source_path,
                field_name="source_path",
                expected_parent=base,
            )
            if source_safety_error is not None:
                return source_safety_error
            source_runtime_error = _undo_runtime_path_error(
                entry,
                path=source_path,
                field_name="source_path",
                runtime_parent=_runtime_dir(base),
            )
            if source_runtime_error is not None:
                return source_runtime_error
            if not entry.recovery_path:
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"{task_action.title()} journal entry is missing recovery metadata for task {entry.task_id}.",
                    path=str(_journal_path(base)),
                    task_id=entry.task_id,
                )
            recovery_path = Path(entry.recovery_path)
            recovery_safety_error = _undo_path_safety_error(
                entry,
                path=recovery_path,
                field_name="recovery_path",
                expected_parent=base,
            )
            if recovery_safety_error is not None:
                return recovery_safety_error
            recovery_runtime_error = _undo_runtime_path_error(
                entry,
                path=recovery_path,
                field_name="recovery_path",
                runtime_parent=_runtime_dir(base),
            )
            if recovery_runtime_error is not None:
                return recovery_runtime_error
            if not recovery_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=(
                        f"{'Moved' if task_action == 'move' else 'Renamed'} target is missing "
                        f"for task {entry.task_id}: {recovery_path}"
                    ),
                    path=str(recovery_path),
                    task_id=entry.task_id,
                )
            if entry.resource_type == "file" and not recovery_path.is_file():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=(
                        f"{'Moved' if task_action == 'move' else 'Renamed'} target is not a file "
                        f"for task {entry.task_id}: {recovery_path}"
                    ),
                    path=str(recovery_path),
                    task_id=entry.task_id,
                )
            if entry.resource_type == "folder" and not recovery_path.is_dir():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=(
                        f"{'Moved' if task_action == 'move' else 'Renamed'} target is not a folder "
                        f"for task {entry.task_id}: {recovery_path}"
                    ),
                    path=str(recovery_path),
                    task_id=entry.task_id,
                )
            if source_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Cannot restore because the original path already exists: {source_path}",
                    path=str(source_path),
                    task_id=entry.task_id,
                )

        for entry in reversed(task_entries):
            source_path = Path(entry.source_path)
            recovery_path = Path(entry.recovery_path or "")
            source_path.parent.mkdir(parents=True, exist_ok=True)
            if task_action == "rename":
                _rename_path(recovery_path, source_path)
            else:
                _move_path(recovery_path, source_path)
            entry.undone = True
            entry.undone_from_task_id = latest_task_id
            entry.restored_at = _timestamp()
            restored_pairs.append((source_path, recovery_path))
    elif task_action == "edit":
        for entry in task_entries:
            source_path = Path(entry.source_path)
            source_safety_error = _undo_path_safety_error(
                entry,
                path=source_path,
                field_name="source_path",
                expected_parent=base,
            )
            if source_safety_error is not None:
                return source_safety_error
            metadata_error = _validate_edit_undo_metadata(base, entry)
            if metadata_error is not None:
                return metadata_error
            if not source_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Edited file is missing for task {entry.task_id}: {source_path}",
                    path=str(source_path),
                    task_id=entry.task_id,
                )
            if not source_path.is_file():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Edited target is not a file for task {entry.task_id}: {source_path}",
                    path=str(source_path),
                    task_id=entry.task_id,
                )
            current_text, read_error = _read_utf8_text_file(source_path)
            if read_error is not None:
                return OperationResult(
                    action="undo",
                    success=False,
                    message=read_error,
                    path=str(source_path),
                    task_id=entry.task_id,
                )
            if current_text != entry.content_after:
                return OperationResult(
                    action="undo",
                    success=False,
                    message=(
                        f"Cannot undo edit because the current file state no longer matches "
                        f"the recorded post-edit content: {source_path}"
                    ),
                    path=str(source_path),
                    task_id=entry.task_id,
                )

        for entry in reversed(task_entries):
            source_path = Path(entry.source_path)
            if entry.file_existed_before:
                source_path.write_text(entry.content_before or "", encoding="utf-8")
            else:
                source_path.unlink()
            entry.undone = True
            entry.undone_from_task_id = latest_task_id
            entry.restored_at = _timestamp()
            restored_pairs.append((source_path, source_path))
    elif task_action == "create":
        for entry in task_entries:
            metadata_error = _validate_create_undo_metadata(base, entry)
            if metadata_error is not None:
                return metadata_error
            source_path = Path(entry.source_path)
            source_safety_error = _undo_path_safety_error(
                entry,
                path=source_path,
                field_name="source_path",
                expected_parent=base,
            )
            if source_safety_error is not None:
                return source_safety_error
            source_runtime_error = _undo_runtime_path_error(
                entry,
                path=source_path,
                field_name="source_path",
                runtime_parent=_runtime_dir(base),
            )
            if source_runtime_error is not None:
                return source_runtime_error
            if not source_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Created target is missing for task {entry.task_id}: {source_path}",
                    path=str(source_path),
                    task_id=entry.task_id,
                )
            if entry.resource_type == "file":
                if not source_path.is_file():
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=f"Created target is not a file for task {entry.task_id}: {source_path}",
                        path=str(source_path),
                        task_id=entry.task_id,
                    )
                current_size, current_sha256, fingerprint_error = _fingerprint_file(source_path)
                if fingerprint_error is not None or current_size is None or current_sha256 is None:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=fingerprint_error or f"Failed to inspect created file target: {source_path}",
                        path=str(source_path),
                        task_id=entry.task_id,
                    )
                if current_size != entry.copy_size_bytes or current_sha256 != entry.copy_sha256:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=(
                            "Cannot undo create because the created file no longer matches the "
                            f"recorded just-created state: {source_path}"
                        ),
                        path=str(source_path),
                        task_id=entry.task_id,
                    )
            else:
                if not source_path.is_dir():
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=f"Created target is not a folder for task {entry.task_id}: {source_path}",
                        path=str(source_path),
                        task_id=entry.task_id,
                    )
                current_manifest, manifest_error = _fingerprint_folder_tree(source_path)
                if manifest_error is not None or current_manifest is None:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=manifest_error or f"Failed to inspect created folder target: {source_path}",
                        path=str(source_path),
                        task_id=entry.task_id,
                    )
                if current_manifest != entry.copy_tree_manifest:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=(
                            "Cannot undo create because the created folder no longer matches the "
                            f"recorded just-created state: {source_path}"
                        ),
                        path=str(source_path),
                        task_id=entry.task_id,
                    )

        for entry in reversed(task_entries):
            source_path = Path(entry.source_path)
            if entry.resource_type == "file":
                source_path.unlink()
            else:
                shutil.rmtree(source_path)
            entry.undone = True
            entry.undone_from_task_id = latest_task_id
            entry.restored_at = _timestamp()
            restored_pairs.append((source_path, source_path))
    elif task_action == "copy":
        source_paths: List[Path] = []
        recovery_paths: List[Path] = []
        for entry in task_entries:
            metadata_error = _validate_copy_undo_metadata(base, entry)
            if metadata_error is not None:
                return metadata_error
            source_path = Path(entry.source_path)
            recovery_path = Path(entry.recovery_path or "")
            source_safety_error = _undo_path_safety_error(
                entry,
                path=source_path,
                field_name="source_path",
                expected_parent=base,
            )
            if source_safety_error is not None:
                return source_safety_error
            source_runtime_error = _undo_runtime_path_error(
                entry,
                path=source_path,
                field_name="source_path",
                runtime_parent=_runtime_dir(base),
            )
            if source_runtime_error is not None:
                return source_runtime_error
            recovery_safety_error = _undo_path_safety_error(
                entry,
                path=recovery_path,
                field_name="recovery_path",
                expected_parent=base,
            )
            if recovery_safety_error is not None:
                return recovery_safety_error
            recovery_runtime_error = _undo_runtime_path_error(
                entry,
                path=recovery_path,
                field_name="recovery_path",
                runtime_parent=_runtime_dir(base),
            )
            if recovery_runtime_error is not None:
                return recovery_runtime_error
            source_paths.append(source_path)
            recovery_paths.append(recovery_path)

        if len({str(path) for path in recovery_paths}) != len(recovery_paths):
            return OperationResult(
                action="undo",
                success=False,
                message=f"Copy undo encountered duplicate recovery paths for task {latest_task_id}.",
                path=str(_journal_path(base)),
                task_id=latest_task_id,
            )
        source_path_strings = {str(path) for path in source_paths}
        for recovery_path in recovery_paths:
            if str(recovery_path) in source_path_strings:
                return OperationResult(
                    action="undo",
                    success=False,
                    message=(
                        "Copy undo encountered an invalid recovery mapping that overlaps "
                        f"an original source path: {recovery_path}"
                    ),
                    path=str(recovery_path),
                    task_id=latest_task_id,
                )

        for entry in task_entries:
            recovery_path = Path(entry.recovery_path or "")
            if not recovery_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Copied target is missing for task {entry.task_id}: {recovery_path}",
                    path=str(recovery_path),
                    task_id=entry.task_id,
                )
            if entry.resource_type == "file":
                if not recovery_path.is_file():
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=f"Copied target is not a file for task {entry.task_id}: {recovery_path}",
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                current_bytes, read_error = _read_file_bytes(recovery_path)
                if read_error is not None or current_bytes is None:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=read_error or f"Failed to inspect copied target: {recovery_path}",
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                current_size = len(current_bytes)
                current_sha256 = _sha256_hexdigest(current_bytes)
                if current_size != entry.copy_size_bytes or current_sha256 != entry.copy_sha256:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=(
                            "Cannot undo copy because the copied file no longer matches the "
                            f"recorded copied-state metadata: {recovery_path}"
                        ),
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                copy_rollback_payloads.append((recovery_path, current_bytes))
            else:
                if not recovery_path.is_dir():
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=f"Copied target is not a folder for task {entry.task_id}: {recovery_path}",
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                current_manifest, manifest_error = _fingerprint_folder_tree(recovery_path)
                if manifest_error is not None or current_manifest is None:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=manifest_error or f"Failed to inspect copied folder target: {recovery_path}",
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                if current_manifest != entry.copy_tree_manifest:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=(
                            "Cannot undo copy because the copied folder subtree no longer matches "
                            f"the recorded copied-state metadata: {recovery_path}"
                        ),
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                snapshot, snapshot_error = _snapshot_folder_tree_for_rollback(recovery_path)
                if snapshot_error is not None or snapshot is None:
                    return OperationResult(
                        action="undo",
                        success=False,
                        message=snapshot_error or f"Failed to snapshot copied folder target: {recovery_path}",
                        path=str(recovery_path),
                        task_id=entry.task_id,
                    )
                copy_folder_rollback_payloads.append((recovery_path, snapshot))

        for entry in reversed(task_entries):
            recovery_path = Path(entry.recovery_path or "")
            if entry.resource_type == "file":
                recovery_path.unlink()
            else:
                shutil.rmtree(recovery_path)
            entry.undone = True
            entry.undone_from_task_id = latest_task_id
            entry.restored_at = _timestamp()
            restored_pairs.append((recovery_path, recovery_path))
    else:
        for entry in task_entries:
            source_path = Path(entry.source_path)
            trash_path = Path(entry.trash_path)
            source_safety_error = _undo_path_safety_error(
                entry,
                path=source_path,
                field_name="source_path",
                expected_parent=base,
            )
            if source_safety_error is not None:
                return source_safety_error
            trash_safety_error = _undo_path_safety_error(
                entry,
                path=trash_path,
                field_name="trash_path",
                expected_parent=_trash_dir(base),
            )
            if trash_safety_error is not None:
                return trash_safety_error
            if not trash_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Trash entry is missing for task {entry.task_id}: {trash_path}",
                    path=str(trash_path),
                    task_id=entry.task_id,
                )
            if source_path.exists():
                return OperationResult(
                    action="undo",
                    success=False,
                    message=f"Cannot restore because the original path already exists: {source_path}",
                    path=str(source_path),
                    task_id=entry.task_id,
                )

        for entry in task_entries:
            source_path = Path(entry.source_path)
            trash_path = Path(entry.trash_path)
            source_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(trash_path), str(source_path))
            entry.undone = True
            entry.undone_from_task_id = latest_task_id
            entry.restored_at = _timestamp()
            restored_pairs.append((source_path, trash_path))

    try:
        _save_journal(base, entries)
    except JournalError as exc:
        for entry in task_entries:
            entry.undone = False
            entry.undone_from_task_id = None
            entry.restored_at = None
        rollback_failed = False
        rollback_path = None
        for source_path, recovery_path in reversed(restored_pairs):
            try:
                if task_action == "rename":
                    _rename_path(source_path, recovery_path)
                elif task_action == "move":
                    _move_path(source_path, recovery_path)
                elif task_action == "edit":
                    matching_entry = next(
                        (
                            entry
                            for entry in task_entries
                            if Path(entry.source_path) == source_path
                        ),
                        None,
                    )
                    if matching_entry is None or matching_entry.content_after is None:
                        raise OSError("Edit rollback metadata was missing.")
                    source_path.write_text(matching_entry.content_after, encoding="utf-8")
                elif task_action == "create":
                    matching_entry = next(
                        (
                            entry
                            for entry in task_entries
                            if Path(entry.source_path) == source_path
                        ),
                        None,
                    )
                    if matching_entry is None:
                        raise OSError("Create rollback metadata was missing.")
                    source_path.parent.mkdir(parents=True, exist_ok=True)
                    if matching_entry.resource_type == "file":
                        source_path.write_bytes(b"")
                    elif matching_entry.resource_type == "folder":
                        source_path.mkdir(parents=True, exist_ok=True)
                    else:
                        raise OSError("Create rollback metadata was invalid.")
                elif task_action == "copy":
                    matching_payload = next(
                        (
                            payload
                            for payload in copy_rollback_payloads
                            if payload[0] == source_path
                        ),
                        None,
                    )
                    if matching_payload is None:
                        matching_folder_payload = next(
                            (
                                payload
                                for payload in copy_folder_rollback_payloads
                                if payload[0] == source_path
                            ),
                            None,
                        )
                        if matching_folder_payload is None:
                            raise OSError("Copy rollback payload was missing.")
                        restore_error = _restore_folder_tree_from_snapshot(
                            source_path,
                            matching_folder_payload[1],
                        )
                        if restore_error is not None:
                            raise OSError(restore_error)
                    else:
                        source_path.parent.mkdir(parents=True, exist_ok=True)
                        source_path.write_bytes(matching_payload[1])
                else:
                    shutil.move(str(source_path), str(recovery_path))
                rollback_path = recovery_path
            except OSError:
                rollback_failed = True
                rollback_path = source_path
                break
        if not rollback_failed:
            try:
                _save_journal(base, entries)
            except JournalError:
                pass
            rollback_message = (
                "Undo was rolled back and the rename state was restored."
                if task_action == "rename"
                else "Undo was rolled back and the move state was restored."
                if task_action == "move"
                else "Undo was rolled back and the edited file state was restored."
                if task_action == "edit"
                else "Undo was rolled back and the created target state was restored."
                if task_action == "create"
                else "Undo was rolled back and the copied file outputs were restored."
                if task_action == "copy"
                else "Undo was rolled back and the target remains in trash."
            )
            return OperationResult(
                action="undo",
                success=False,
                message=f"{exc} {rollback_message}",
                path=str(rollback_path) if rollback_path is not None else str(_journal_path(base)),
                task_id=latest_task_id,
            )
        return OperationResult(
            action="undo",
            success=False,
            message=(
                "Undo restored the target but failed to persist the journal, "
                "and rollback also failed."
            ),
            path=str(rollback_path) if rollback_path is not None else str(_journal_path(base)),
            task_id=latest_task_id,
            metadata={
                "journal_error": str(exc),
                "rollback_failed": True,
            },
        )

    restored_names = [Path(entry.source_path).name for entry in task_entries]
    if task_action == "rename":
        message = (
            f"Reverted rename for {len(restored_names)} item(s): "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
            "restored_action": "rename",
        }
    elif task_action == "move":
        message = (
            f"Reverted move for {len(restored_names)} item(s): "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
            "restored_action": "move",
        }
    elif task_action == "edit":
        message = (
            f"Reverted edit for {len(restored_names)} file(s): "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
            "restored_action": "edit",
        }
    elif task_action == "create":
        message = (
            f"Removed created {len(restored_names)} item(s): "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
            "restored_action": "create",
        }
    elif task_action == "copy":
        message = (
            f"Removed copied file output for {len(restored_names)} item(s): "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
            "restored_action": "copy",
        }
    else:
        message = (
            f"Restored {len(restored_names)} item(s) from trash: "
            + ", ".join(restored_names)
        )
        metadata = {
            "restored": True,
            "restored_names": restored_names,
        }
    return OperationResult(
        action="undo",
        success=True,
        message=message,
        changed=True,
        path=str(base),
        task_id=latest_task_id,
        items=len(restored_names),
        metadata=metadata,
    )


def undo_last_task(base: Path) -> OperationResult:
    return _undo_task(base, target_task_id=None, explicit=False)


def undo_task(base: Path, task_id: str) -> OperationResult:
    return _undo_task(base, target_task_id=task_id, explicit=True)


def _rename_entry(
    base: Path,
    old_name: str,
    new_name: str,
    resource_type: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    label = "Folder" if resource_type == "folder" else "File"
    old_path, error = _resolve_target(base, old_name, label)
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid source {resource_type} name: {error.message}",
            path=error.path,
        )

    new_path, error = _resolve_target(base, new_name, label)
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid target {resource_type} name: {error.message}",
            path=error.path,
        )

    if resource_type == "folder":
        if not old_path.exists() or not old_path.is_dir():
            return OperationResult(
                action="rename",
                success=False,
                message=f"Original folder not found: {old_path}",
                path=str(old_path),
            )
        if new_path.exists():
            return OperationResult(
                action="rename",
                success=False,
                message=f"Target folder already exists: {new_path}",
                path=str(new_path),
            )
    else:
        if not old_path.exists() or not old_path.is_file():
            return OperationResult(
                action="rename",
                success=False,
                message=f"Original file not found: {old_path}",
                path=str(old_path),
            )
        if new_path.exists():
            return OperationResult(
                action="rename",
                success=False,
                message=f"Target file already exists: {new_path}",
                path=str(new_path),
            )

    rename_task_id = task_id or uuid.uuid4().hex if record_journal else None
    try:
        _rename_path(old_path, new_path)
    except OSError as exc:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Failed to rename {resource_type}: {exc}",
            path=str(old_path),
            task_id=rename_task_id,
        )

    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=rename_task_id or "",
                    action="rename",
                    resource_type=resource_type,
                    source_path=str(old_path),
                    deleted_at=_timestamp(),
                    recovery_path=str(new_path),
                ),
            )
        except JournalError as exc:
            try:
                _rename_path(new_path, old_path)
            except OSError as rollback_exc:
                return OperationResult(
                    action="rename",
                    success=False,
                    message=(
                        "Rename moved the target but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(new_path),
                    task_id=rename_task_id,
                    metadata={
                        "source_path": str(old_path),
                        "recovery_path": str(new_path),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="rename",
                success=False,
                message=f"{exc} Rename was rolled back and the original target was restored.",
                path=str(old_path),
                task_id=rename_task_id,
            )

    message = (
        f"Renamed: {old_path.name} -> {new_path.name}"
        if resource_type == "folder"
        else f"Renamed file: {old_path.name} -> {new_path.name}"
    )
    return OperationResult(
        action="rename",
        success=True,
        message=message,
        changed=True,
        path=str(new_path),
        task_id=rename_task_id,
        metadata={
            "source_path": str(old_path),
            "recovery_path": str(new_path),
            "storage": "rename_journal",
        }
        if record_journal
        else {},
    )


def _move_entry(
    base: Path,
    source_path: Path,
    target_path: Path,
    resource_type: str,
    success_message: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    move_task_id = task_id or uuid.uuid4().hex if record_journal else None
    try:
        _move_path(source_path, target_path)
    except OSError as exc:
        return OperationResult(
            action="move",
            success=False,
            message=f"Failed to move {resource_type}: {exc}",
            path=str(source_path),
            task_id=move_task_id,
        )

    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=move_task_id or "",
                    action="move",
                    resource_type=resource_type,
                    source_path=str(source_path),
                    deleted_at=_timestamp(),
                    recovery_path=str(target_path),
                ),
            )
        except JournalError as exc:
            try:
                _move_path(target_path, source_path)
            except OSError as rollback_exc:
                return OperationResult(
                    action="move",
                    success=False,
                    message=(
                        "Move changed the target location but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target_path),
                    task_id=move_task_id,
                    metadata={
                        "source_path": str(source_path),
                        "recovery_path": str(target_path),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="move",
                success=False,
                message=f"{exc} Move was rolled back and the original target was restored.",
                path=str(source_path),
                task_id=move_task_id,
            )

    return OperationResult(
        action="move",
        success=True,
        message=success_message,
        changed=True,
        path=str(target_path),
        task_id=move_task_id,
        metadata={
            "source_path": str(source_path),
            "recovery_path": str(target_path),
            "storage": "move_journal",
        }
        if record_journal
        else {},
    )


def rename_folder(
    base: Path,
    old_name: str,
    new_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    return _rename_entry(
        base,
        old_name,
        new_name,
        "folder",
        task_id=task_id,
        record_journal=record_journal,
    )


def rename_file(
    base: Path,
    old_name: str,
    new_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    return _rename_entry(
        base,
        old_name,
        new_name,
        "file",
        task_id=task_id,
        record_journal=record_journal,
    )

def _copy_folder_entry(
    base: Path,
    source_path: Path,
    target_path: Path,
    success_message: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    copy_task_id = task_id or uuid.uuid4().hex if record_journal else None
    try:
        shutil.copytree(source_path, target_path)
    except OSError as exc:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Failed to copy folder: {exc}",
            path=str(source_path),
            task_id=copy_task_id,
        )

    manifest, manifest_error = _fingerprint_folder_tree(target_path)
    if manifest_error is not None or manifest is None:
        try:
            if target_path.exists():
                shutil.rmtree(target_path)
        except OSError:
            pass
        return OperationResult(
            action="copy",
            success=False,
            message=manifest_error or "Failed to fingerprint copied folder.",
            path=str(target_path),
            task_id=copy_task_id,
        )

    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=copy_task_id or "",
                    action="copy",
                    resource_type="folder",
                    source_path=str(source_path),
                    deleted_at=_timestamp(),
                    recovery_path=str(target_path),
                    copy_tree_manifest=manifest,
                ),
            )
        except JournalError as exc:
            try:
                if target_path.exists():
                    shutil.rmtree(target_path)
            except OSError as rollback_exc:
                return OperationResult(
                    action="copy",
                    success=False,
                    message=(
                        "Copy created the folder target but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target_path),
                    task_id=copy_task_id,
                    metadata={
                        "source_path": str(source_path),
                        "recovery_path": str(target_path),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="copy",
                success=False,
                message=f"{exc} Copy was rolled back and the copied folder target was removed.",
                path=str(target_path),
                task_id=copy_task_id,
            )

    return OperationResult(
        action="copy",
        success=True,
        message=success_message,
        changed=True,
        path=str(target_path),
        task_id=copy_task_id,
        metadata={
            "source_path": str(source_path),
            "recovery_path": str(target_path),
            "storage": "copy_journal",
        }
        if record_journal
        else {},
    )


def copy_folder(
    base: Path,
    source_name: str,
    target_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, target_path, error = _resolve_source_and_target(
        base, source_name, target_name, "Folder"
    )
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_dir():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Source folder not found: {source_path}",
            path=str(source_path),
        )
    if target_path.exists():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Target folder already exists: {target_path}",
            path=str(target_path),
        )

    return _copy_folder_entry(
        base,
        source_path,
        target_path,
        f"Copied folder: {source_path.name} -> {target_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def move_folder(
    base: Path,
    source_name: str,
    target_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, target_path, error = _resolve_source_and_target(
        base, source_name, target_name, "Folder"
    )
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_dir():
        return OperationResult(
            action="move",
            success=False,
            message=f"Source folder not found: {source_path}",
            path=str(source_path),
        )
    if target_path.exists():
        return OperationResult(
            action="move",
            success=False,
            message=f"Target folder already exists: {target_path}",
            path=str(target_path),
        )

    return _move_entry(
        base,
        source_path,
        target_path,
        "folder",
        f"Moved folder: {source_path.name} -> {target_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def move_folder_to_folder(
    base: Path,
    source_name: str,
    destination_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, error = _resolve_target(base, source_name, "Folder")
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=f"Invalid source folder name: {error.message}",
            path=error.path,
        )
    destination_path, error = _resolve_target(base, destination_name, "Folder")
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=f"Invalid destination folder name: {error.message}",
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_dir():
        return OperationResult(
            action="move",
            success=False,
            message=f"Source folder not found: {source_path}",
            path=str(source_path),
        )
    if not destination_path.exists() or not destination_path.is_dir():
        return OperationResult(
            action="move",
            success=False,
            message=f"Destination folder not found: {destination_path}",
            path=str(destination_path),
        )
    if _path_is_relative_to(destination_path, source_path):
        return OperationResult(
            action="move",
            success=False,
            message="Cannot move a folder into itself or one of its child folders.",
            path=str(destination_path),
        )

    target_path = destination_path / source_path.name
    if target_path.exists():
        return OperationResult(
            action="move",
            success=False,
            message=f"Target folder already exists: {target_path}",
            path=str(target_path),
        )

    return _move_entry(
        base,
        source_path,
        target_path,
        "folder",
        f"Moved folder: {source_path.name} -> {destination_path.name}/{source_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def copy_folder_to_folder(
    base: Path,
    source_name: str,
    destination_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, error = _resolve_target(base, source_name, "Folder")
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Invalid source folder name: {error.message}",
            path=error.path,
        )
    destination_path, error = _resolve_target(base, destination_name, "Folder")
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Invalid destination folder name: {error.message}",
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_dir():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Source folder not found: {source_path}",
            path=str(source_path),
        )
    if not destination_path.exists() or not destination_path.is_dir():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Destination folder not found: {destination_path}",
            path=str(destination_path),
        )
    if _path_is_relative_to(destination_path, source_path):
        return OperationResult(
            action="copy",
            success=False,
            message="Cannot copy a folder into itself or one of its child folders.",
            path=str(destination_path),
        )

    target_path = destination_path / source_path.name
    if target_path.exists():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Target folder already exists: {target_path}",
            path=str(target_path),
        )

    return _copy_folder_entry(
        base,
        source_path,
        target_path,
        f"Copied folder: {source_path.name} -> {destination_path.name}/{source_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )

def _copy_file_entry(
    base: Path,
    source_path: Path,
    target_path: Path,
    success_message: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    copy_task_id = task_id or uuid.uuid4().hex if record_journal else None
    try:
        shutil.copy2(source_path, target_path)
    except OSError as exc:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Failed to copy file: {exc}",
            path=str(source_path),
            task_id=copy_task_id,
        )

    copy_size_bytes, copy_sha256, fingerprint_error = _fingerprint_file(target_path)
    if fingerprint_error is not None or copy_size_bytes is None or copy_sha256 is None:
        try:
            if target_path.exists():
                target_path.unlink()
        except OSError:
            pass
        return OperationResult(
            action="copy",
            success=False,
            message=fingerprint_error or "Failed to fingerprint copied file.",
            path=str(target_path),
            task_id=copy_task_id,
        )

    if record_journal:
        try:
            _append_journal_entry(
                base,
                JournalEntry(
                    task_id=copy_task_id or "",
                    action="copy",
                    resource_type="file",
                    source_path=str(source_path),
                    deleted_at=_timestamp(),
                    recovery_path=str(target_path),
                    copy_size_bytes=copy_size_bytes,
                    copy_sha256=copy_sha256,
                ),
            )
        except JournalError as exc:
            try:
                if target_path.exists():
                    target_path.unlink()
            except OSError as rollback_exc:
                return OperationResult(
                    action="copy",
                    success=False,
                    message=(
                        "Copy created the target but failed to persist the journal, "
                        f"and rollback also failed: {rollback_exc}"
                    ),
                    path=str(target_path),
                    task_id=copy_task_id,
                    metadata={
                        "source_path": str(source_path),
                        "recovery_path": str(target_path),
                        "journal_error": str(exc),
                        "rollback_failed": True,
                    },
                )
            return OperationResult(
                action="copy",
                success=False,
                message=f"{exc} Copy was rolled back and the copied target was removed.",
                path=str(target_path),
                task_id=copy_task_id,
            )

    return OperationResult(
        action="copy",
        success=True,
        message=success_message,
        changed=True,
        path=str(target_path),
        task_id=copy_task_id,
        metadata={
            "source_path": str(source_path),
            "recovery_path": str(target_path),
            "storage": "copy_journal",
        }
        if record_journal
        else {},
    )


def copy_file(
    base: Path,
    source_name: str,
    target_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, target_path, error = _resolve_source_and_target(
        base, source_name, target_name, "File"
    )
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_file():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Source file not found: {source_path}",
            path=str(source_path),
        )
    if target_path.exists():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Target file already exists: {target_path}",
            path=str(target_path),
        )

    return _copy_file_entry(
        base,
        source_path,
        target_path,
        f"Copied file: {source_path.name} -> {target_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def move_file(
    base: Path,
    source_name: str,
    target_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, target_path, error = _resolve_source_and_target(
        base, source_name, target_name, "File"
    )
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=error.message,
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_file():
        return OperationResult(
            action="move",
            success=False,
            message=f"Source file not found: {source_path}",
            path=str(source_path),
        )
    if target_path.exists():
        return OperationResult(
            action="move",
            success=False,
            message=f"Target file already exists: {target_path}",
            path=str(target_path),
        )

    return _move_entry(
        base,
        source_path,
        target_path,
        "file",
        f"Moved file: {source_path.name} -> {target_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def move_file_to_folder(
    base: Path,
    source_name: str,
    destination_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, error = _resolve_target(base, source_name, "File")
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=f"Invalid source file name: {error.message}",
            path=error.path,
        )
    destination_path, error = _resolve_target(base, destination_name, "Folder")
    if error:
        return OperationResult(
            action="move",
            success=False,
            message=f"Invalid destination folder name: {error.message}",
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_file():
        return OperationResult(
            action="move",
            success=False,
            message=f"Source file not found: {source_path}",
            path=str(source_path),
        )
    if not destination_path.exists() or not destination_path.is_dir():
        return OperationResult(
            action="move",
            success=False,
            message=f"Destination folder not found: {destination_path}",
            path=str(destination_path),
        )

    target_path = destination_path / source_path.name
    if target_path.exists():
        return OperationResult(
            action="move",
            success=False,
            message=f"Target file already exists: {target_path}",
            path=str(target_path),
        )

    return _move_entry(
        base,
        source_path,
        target_path,
        "file",
        f"Moved file: {source_path.name} -> {destination_path.name}/{source_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def copy_file_to_folder(
    base: Path,
    source_name: str,
    destination_name: str,
    *,
    task_id: Optional[str] = None,
    record_journal: bool = True,
) -> OperationResult:
    source_path, error = _resolve_target(base, source_name, "File")
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Invalid source file name: {error.message}",
            path=error.path,
        )
    destination_path, error = _resolve_target(base, destination_name, "Folder")
    if error:
        return OperationResult(
            action="copy",
            success=False,
            message=f"Invalid destination folder name: {error.message}",
            path=error.path,
        )
    if not source_path.exists() or not source_path.is_file():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Source file not found: {source_path}",
            path=str(source_path),
        )
    if not destination_path.exists() or not destination_path.is_dir():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Destination folder not found: {destination_path}",
            path=str(destination_path),
        )

    target_path = destination_path / source_path.name
    if target_path.exists():
        return OperationResult(
            action="copy",
            success=False,
            message=f"Target file already exists: {target_path}",
            path=str(target_path),
        )

    return _copy_file_entry(
        base,
        source_path,
        target_path,
        f"Copied file: {source_path.name} -> {destination_path.name}/{source_path.name}",
        task_id=task_id,
        record_journal=record_journal,
    )


def delete_folder(
    base: Path,
    name: str,
    force: bool,
    task_id: Optional[str] = None,
) -> OperationResult:
    del force
    return _trash_entry(base, name, "folder", task_id=task_id)


def delete_file(
    base: Path,
    name: str,
    force: bool = False,
    task_id: Optional[str] = None,
) -> OperationResult:
    del force
    return _trash_entry(base, name, "file", task_id=task_id)
