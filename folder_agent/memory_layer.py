"""Unified durable memory store for runtime event snapshots.

Memory Layer V1 intentionally stays lightweight:

- file-backed only
- append-friendly
- boundary modules mirror important runtime events into memory
- existing runtime stores remain the source of truth for current feature behavior

Boundary contract:

- write access belongs to boundary-entry modules only
  - request log boundary in ``observability.py``
  - task runtime boundary in ``executor.py``
  - orchestration boundary in ``orchestration_runtime.py``
  - external interop boundary in ``external_runtime.py``
  - rule/template runtime boundaries in ``rule_runtime.py`` and ``runner.py``
- internal read-side consumers should use the public Memory Layer read APIs
  instead of scanning ``.folder_agent_runtime/memory`` directly
- legacy runtime files such as request logs, task runtime files, orchestration
  runtime files, and external event files remain compatibility inputs, but they
  are not treated as the unified durable-memory source

The goal in this stage is to introduce a stable durable-memory envelope and a
single file-backed store so later Context/Memory integration can build on top
of it without forcing a full migration today.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from folder_core.operations import OperationResult, RUNTIME_DIR_NAME, resolve_base

from .context_layer import (
    as_context_summary,
    build_legacy_context_summary,
    read_external_interop_context_summary,
    read_orchestration_run_context_summary,
    read_request_log_context_summary,
    read_task_runtime_context_summary,
)

MEMORY_DIR_NAME = "memory"
MEMORY_RECORDS_DIR_NAME = "records"
MEMORY_ALL_FILE_NAME = "all.jsonl"
MEMORY_EXTERNAL_TRIGGER_TYPE = "external_trigger"
MEMORY_EXTERNAL_RECEIPT_TYPE = "external_receipt"
MEMORY_DELIVERY_EVENT_TYPE = "delivery_event"
MEMORY_RULE_RUN_TYPE = "rule_run"
MEMORY_TEMPLATE_RUN_TYPE = "template_run"
MEMORY_TYPES = {
    "request",
    "task",
    "orchestration",
    MEMORY_EXTERNAL_TRIGGER_TYPE,
    MEMORY_EXTERNAL_RECEIPT_TYPE,
    MEMORY_DELIVERY_EVENT_TYPE,
    "external_interop",
    MEMORY_RULE_RUN_TYPE,
    MEMORY_TEMPLATE_RUN_TYPE,
}
MEMORY_RETENTION_PROFILES = {
    "request": {"category": "ephemeral", "retention_days": 14},
    "task": {"category": "operational", "retention_days": 30},
    "orchestration": {"category": "audit", "retention_days": 45},
    MEMORY_EXTERNAL_TRIGGER_TYPE: {"category": "interop", "retention_days": 14},
    MEMORY_EXTERNAL_RECEIPT_TYPE: {"category": "interop", "retention_days": 21},
    MEMORY_DELIVERY_EVENT_TYPE: {"category": "interop", "retention_days": 21},
    "external_interop": {"category": "interop", "retention_days": 21},
    MEMORY_RULE_RUN_TYPE: {"category": "automation", "retention_days": 45},
    MEMORY_TEMPLATE_RUN_TYPE: {"category": "automation", "retention_days": 30},
}
MEMORY_INDEX_SOFT_LIMIT_BYTES = 2 * 1024 * 1024
MEMORY_INDEX_HARD_LIMIT_BYTES = 8 * 1024 * 1024
MEMORY_RECORDS_SOFT_LIMIT = 5000


def _unique_non_empty_strings(values: object) -> List[str]:
    if not isinstance(values, list):
        values = [values]
    seen: set[str] = set()
    result: List[str] = []
    for value in values:
        normalized = _string_value(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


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


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _memory_dir(base: Path) -> Path:
    return _runtime_dir(base) / MEMORY_DIR_NAME


def _records_dir(base: Path) -> Path:
    return _memory_dir(base) / MEMORY_RECORDS_DIR_NAME


def _all_records_path(base: Path) -> Path:
    return _memory_dir(base) / MEMORY_ALL_FILE_NAME


def _type_records_path(base: Path, memory_type: str) -> Path:
    return _memory_dir(base) / f"{memory_type}.jsonl"


def _memory_record_file_paths(base: Path) -> List[Path]:
    records_dir = _records_dir(base)
    if not records_dir.exists():
        return []
    return sorted(path for path in records_dir.glob("*.json") if path.is_file())


def _record_filename(memory_id: str) -> str:
    safe = "".join(character if character.isalnum() or character in {"-", "_", "."} else "_" for character in memory_id)
    return f"{safe or 'memory'}.json"


def _record_path(base: Path, memory_id: str) -> Path:
    return _records_dir(base) / _record_filename(memory_id)


def _ensure_layout(base: Path) -> None:
    _records_dir(base).mkdir(parents=True, exist_ok=True)


def _load_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    records: List[Dict[str, object]] = []
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if isinstance(payload, dict):
                records.append(payload)
    except (OSError, json.JSONDecodeError):
        return []
    return records


def _scan_jsonl(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {
            "path": str(path),
            "size_bytes": 0,
            "line_count": 0,
            "valid_count": 0,
            "malformed_count": 0,
            "records": [],
        }
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return {
            "path": str(path),
            "size_bytes": 0,
            "line_count": 0,
            "valid_count": 0,
            "malformed_count": 1,
            "records": [],
        }
    records: List[Dict[str, object]] = []
    malformed_count = 0
    lines = content.splitlines()
    for line in lines:
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            malformed_count += 1
            continue
        if isinstance(payload, dict):
            records.append(payload)
        else:
            malformed_count += 1
    return {
        "path": str(path),
        "size_bytes": len(content.encode("utf-8")),
        "line_count": len([line for line in lines if line.strip()]),
        "valid_count": len(records),
        "malformed_count": malformed_count,
        "records": records,
    }


def _append_jsonl(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def _existing_text(path: Path) -> Optional[str]:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def _existing_size(path: Path) -> Optional[int]:
    if not path.exists():
        return None
    return path.stat().st_size


def _restore_file(path: Path, previous_text: Optional[str]) -> None:
    if previous_text is None:
        if path.exists():
            path.unlink()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(previous_text, encoding="utf-8")


def _rollback_jsonl_append(path: Path, previous_size: Optional[int]) -> None:
    if previous_size is None:
        if path.exists():
            path.unlink()
        return
    if not path.exists():
        return
    with path.open("r+", encoding="utf-8") as handle:
        handle.truncate(previous_size)


def _dict_value(payload: object) -> Dict[str, object]:
    return payload if isinstance(payload, dict) else {}


def _string_value(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalize_memory_type(memory_type: object) -> str:
    normalized = _string_value(memory_type)
    return normalized if normalized in MEMORY_TYPES else ""


def _int_value(value: object, *, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_lineage(payload: object) -> Dict[str, object]:
    data = _dict_value(payload)
    return {
        "workspace_cwd": _string_value(data.get("workspace_cwd")),
        "workspace_source": _string_value(data.get("workspace_source")),
        "request_id": _string_value(data.get("request_id")),
        "task_id": _string_value(data.get("task_id")),
        "run_id": _string_value(data.get("run_id")),
        "source_task_id": _string_value(data.get("source_task_id")),
        "relation_type": _string_value(data.get("relation_type")),
        "parent_memory_id": _string_value(data.get("parent_memory_id")),
        "related_memory_ids": _unique_non_empty_strings(data.get("related_memory_ids")),
    }


def _request_memory_id(request_id: object) -> str:
    normalized = _string_value(request_id)
    return f"request-{normalized}" if normalized else ""


def _task_memory_id(task_id: object) -> str:
    normalized = _string_value(task_id)
    return f"task-{normalized}" if normalized else ""


def _orchestration_memory_id(run_id: object) -> str:
    normalized = _string_value(run_id)
    return f"orchestration-{normalized}" if normalized else ""


def _runtime_run_memory_id(memory_type: str, *, run_id: object = "", request_id: object = "", task_id: object = "") -> str:
    normalized_type = _normalize_memory_type(memory_type)
    primary_key = _string_value(run_id) or _string_value(request_id) or _string_value(task_id)
    return f"{normalized_type}-{primary_key}" if normalized_type and primary_key else ""


def _external_memory_id(memory_type: str, payload: Dict[str, object]) -> str:
    normalized_type = _normalize_memory_type(memory_type)
    primary_key = (
        _string_value(payload.get("event_id"))
        or _string_value(payload.get("receipt_id"))
        or _string_value(payload.get("export_id"))
        or _string_value(payload.get("import_id"))
    )
    return f"{normalized_type}-{primary_key}" if normalized_type and primary_key else ""


def _lineage_ids_from_context(context_summary: Dict[str, object]) -> Dict[str, str]:
    workspace_payload = _dict_value(context_summary.get("workspace"))
    lineage_payload = _dict_value(context_summary.get("lineage"))
    connectors_payload = _dict_value(context_summary.get("connectors"))
    return {
        "request_id": _string_value(workspace_payload.get("request_id")),
        "task_id": _string_value(lineage_payload.get("task_id")),
        "run_id": _string_value(lineage_payload.get("run_id")),
        "source_task_id": _string_value(lineage_payload.get("source_task_id")),
        "source_request_id": _string_value(lineage_payload.get("source_request_id")),
        "relation_type": _string_value(lineage_payload.get("relation_type")),
        "connector_name": (
            _string_value(connectors_payload.get("external_connector_name"))
            or _string_value(connectors_payload.get("receipt_connector_name"))
            or _string_value(connectors_payload.get("delivery_connector_name"))
        ),
    }


def _build_related_memory_ids(
    *,
    parent_memory_id: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    source_task_id: str = "",
    source_request_id: str = "",
    external_memory_ids: Optional[List[str]] = None,
    runtime_memory_ids: Optional[List[str]] = None,
) -> List[str]:
    candidates = [
        _request_memory_id(request_id),
        _task_memory_id(task_id),
        _orchestration_memory_id(run_id),
        _task_memory_id(source_task_id),
        _request_memory_id(source_request_id),
    ]
    if isinstance(external_memory_ids, list):
        candidates.extend(external_memory_ids)
    if isinstance(runtime_memory_ids, list):
        candidates.extend(runtime_memory_ids)
    return [
        memory_id
        for memory_id in _unique_non_empty_strings(candidates)
        if memory_id and memory_id != parent_memory_id
    ]


def _build_memory_lineage(
    *,
    context_summary: Dict[str, object],
    current_memory_id: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    source_task_id: str = "",
    relation_type: str = "",
    parent_memory_id: str = "",
    related_memory_ids: Optional[List[str]] = None,
) -> Dict[str, object]:
    ids = _lineage_ids_from_context(context_summary)
    normalized_request_id = _string_value(request_id) or ids["request_id"]
    normalized_task_id = _string_value(task_id) or ids["task_id"]
    normalized_run_id = _string_value(run_id) or ids["run_id"]
    normalized_source_task_id = _string_value(source_task_id) or ids["source_task_id"]
    normalized_relation_type = _string_value(relation_type) or ids["relation_type"]
    normalized_parent = _string_value(parent_memory_id)
    normalized_related = _build_related_memory_ids(
        parent_memory_id=normalized_parent,
        request_id=normalized_request_id,
        task_id=normalized_task_id,
        run_id=normalized_run_id,
        source_task_id=normalized_source_task_id,
        source_request_id=ids["source_request_id"],
        runtime_memory_ids=related_memory_ids or [],
    )
    normalized_current_memory_id = _string_value(current_memory_id)
    return {
        "request_id": normalized_request_id,
        "task_id": normalized_task_id,
        "run_id": normalized_run_id,
        "source_task_id": normalized_source_task_id,
        "relation_type": normalized_relation_type,
        "parent_memory_id": normalized_parent,
        "related_memory_ids": [
            memory_id
            for memory_id in normalized_related
            if memory_id != normalized_current_memory_id
        ],
    }


@dataclass(frozen=True)
class MemoryRecord:
    memory_id: str
    memory_type: str
    created_at: str
    updated_at: str
    lineage: Dict[str, object] = field(default_factory=dict)
    context_summary: Dict[str, object] = field(default_factory=dict)
    payload: Dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self)
        payload["lineage"] = _normalize_lineage(payload.get("lineage"))
        payload["context_summary"] = as_context_summary(payload.get("context_summary"))
        payload["payload"] = _dict_value(payload.get("payload"))
        return payload


def normalize_memory_record(payload: object) -> Dict[str, object]:
    record = _dict_value(payload)
    memory_type = _normalize_memory_type(record.get("memory_type")) or "request"
    memory_id = _string_value(record.get("memory_id")) or f"{memory_type}-{uuid4().hex}"
    created_at = _string_value(record.get("created_at")) or _timestamp()
    updated_at = _string_value(record.get("updated_at")) or created_at
    return MemoryRecord(
        memory_id=memory_id,
        memory_type=memory_type,
        created_at=created_at,
        updated_at=updated_at,
        lineage=_normalize_lineage(record.get("lineage")),
        context_summary=as_context_summary(record.get("context_summary")),
        payload=_dict_value(record.get("payload")),
    ).to_dict()


def build_memory_record(
    *,
    memory_type: str,
    payload: Optional[Dict[str, object]] = None,
    context_summary: Optional[Dict[str, object]] = None,
    memory_id: str = "",
    created_at: str = "",
    updated_at: str = "",
    lineage: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    normalized_type = _normalize_memory_type(memory_type) or "request"
    normalized_context = as_context_summary(context_summary)
    normalized_lineage = _normalize_lineage(lineage)
    normalized_lineage.setdefault("workspace_cwd", "")
    normalized_lineage.setdefault("workspace_source", "")
    normalized_lineage.setdefault("request_id", "")
    normalized_lineage.setdefault("task_id", "")
    normalized_lineage.setdefault("run_id", "")
    normalized_lineage.setdefault("source_task_id", "")
    normalized_lineage.setdefault("relation_type", "")
    normalized_lineage.setdefault("parent_memory_id", "")
    normalized_lineage.setdefault("related_memory_ids", [])
    workspace_payload = _dict_value(normalized_context.get("workspace"))
    lineage_payload = _dict_value(normalized_context.get("lineage"))
    normalized_lineage["workspace_cwd"] = normalized_lineage["workspace_cwd"] or _string_value(workspace_payload.get("cwd"))
    normalized_lineage["workspace_source"] = normalized_lineage["workspace_source"] or _string_value(workspace_payload.get("source"))
    normalized_lineage["request_id"] = normalized_lineage["request_id"] or _string_value(workspace_payload.get("request_id"))
    normalized_lineage["source_task_id"] = normalized_lineage["source_task_id"] or _string_value(lineage_payload.get("source_task_id"))
    normalized_lineage["relation_type"] = normalized_lineage["relation_type"] or _string_value(lineage_payload.get("relation_type"))
    normalized_lineage["parent_memory_id"] = _string_value(normalized_lineage.get("parent_memory_id"))
    normalized_lineage["related_memory_ids"] = _unique_non_empty_strings(normalized_lineage.get("related_memory_ids"))
    return normalize_memory_record(
        {
            "memory_id": memory_id or f"{normalized_type}-{uuid4().hex}",
            "memory_type": normalized_type,
            "created_at": created_at or _timestamp(),
            "updated_at": updated_at or created_at or _timestamp(),
            "lineage": normalized_lineage,
            "context_summary": normalized_context,
            "payload": _dict_value(payload),
        }
    )


def write_memory_record(base: Path, record: object) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    _ensure_layout(normalized_base)
    normalized = normalize_memory_record(record)
    path = _record_path(normalized_base, _string_value(normalized.get("memory_id")))
    created_at = _string_value(normalized.get("created_at"))
    if path.exists():
        existing = get_memory_record(normalized_base, _string_value(normalized.get("memory_id")))
        if isinstance(existing, dict):
            created_at = _string_value(existing.get("created_at")) or created_at
    normalized["created_at"] = created_at or _timestamp()
    normalized["updated_at"] = _timestamp()
    previous_record_text = _existing_text(path)
    all_path = _all_records_path(normalized_base)
    type_path = _type_records_path(normalized_base, _string_value(normalized.get("memory_type")))
    previous_all_size = _existing_size(all_path)
    previous_type_size = _existing_size(type_path)
    temp_path = path.with_suffix(".json.tmp")
    canonical_written = False
    try:
        temp_path.write_text(json.dumps(normalized, indent=2, ensure_ascii=False), encoding="utf-8")
        temp_path.replace(path)
        canonical_written = True
        _append_jsonl(all_path, normalized)
        _append_jsonl(type_path, normalized)
    except OSError:
        _rollback_jsonl_append(all_path, previous_all_size)
        _rollback_jsonl_append(type_path, previous_type_size)
        if canonical_written:
            _restore_file(path, previous_record_text)
        if temp_path.exists():
            temp_path.unlink()
        raise
    return normalized


def append_memory_record(base: Path, record: object) -> Dict[str, object]:
    return write_memory_record(base, record)


def get_memory_record(base: Path, memory_id: str) -> Optional[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    normalized_id = _string_value(memory_id)
    if not normalized_id:
        return None
    path = _record_path(normalized_base, normalized_id)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return normalize_memory_record(payload)


def _dedupe_recent(records: List[Dict[str, object]], *, limit: int) -> List[Dict[str, object]]:
    deduped: List[Dict[str, object]] = []
    seen: set[str] = set()
    for record in reversed(records):
        normalized = normalize_memory_record(record)
        memory_id = _string_value(normalized.get("memory_id"))
        if not memory_id or memory_id in seen:
            continue
        deduped.append(normalized)
        seen.add(memory_id)
        if len(deduped) >= limit:
            break
    return deduped


def _dedupe_records(
    records: List[Dict[str, object]],
    *,
    limit: int = 20,
    offset: int = 0,
) -> List[Dict[str, object]]:
    if limit <= 0:
        return []
    deduped: List[Dict[str, object]] = []
    seen: set[str] = set()
    skipped = 0
    for record in reversed(records):
        normalized = normalize_memory_record(record)
        memory_id = _string_value(normalized.get("memory_id"))
        if not memory_id or memory_id in seen:
            continue
        seen.add(memory_id)
        if skipped < max(offset, 0):
            skipped += 1
            continue
        deduped.append(normalized)
        if len(deduped) >= limit:
            break
    return deduped


def _merge_memory_record_sets(
    record_sets: List[List[Dict[str, object]]],
    *,
    limit: int,
) -> List[Dict[str, object]]:
    merged: List[Dict[str, object]] = []
    for records in record_sets:
        for record in records:
            if isinstance(record, dict):
                merged.append(normalize_memory_record(record))
    merged.sort(
        key=lambda record: (
            _string_value(record.get("updated_at")),
            _string_value(record.get("created_at")),
            _string_value(record.get("memory_id")),
        ),
        reverse=True,
    )
    return _dedupe_records(merged, limit=limit, offset=0)


def _load_all_memory_records(base: Path) -> List[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    return _load_jsonl(_all_records_path(normalized_base))


def _record_connector_name(record: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    if _string_value(payload.get("connector_name")):
        return _string_value(payload.get("connector_name"))
    delivery_payload = _dict_value(payload.get("delivery_summary"))
    if _string_value(delivery_payload.get("connector_name")):
        return _string_value(delivery_payload.get("connector_name"))
    connectors = _dict_value(_dict_value(record.get("context_summary")).get("connectors"))
    return (
        _string_value(connectors.get("external_connector_name"))
        or _string_value(connectors.get("receipt_connector_name"))
        or _string_value(connectors.get("delivery_connector_name"))
    )


def _memory_anchor_ids(record: Dict[str, object]) -> List[str]:
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    return _unique_non_empty_strings(
        [
            _request_memory_id(_string_value(lineage.get("request_id")) or _string_value(payload.get("request_id"))),
            _task_memory_id(_string_value(lineage.get("task_id")) or _string_value(payload.get("task_id"))),
            _orchestration_memory_id(_string_value(lineage.get("run_id")) or _string_value(payload.get("run_id"))),
        ]
    )


def _memory_relation_ids(record: Dict[str, object]) -> List[str]:
    lineage = _dict_value(record.get("lineage"))
    return _unique_non_empty_strings(
        [_string_value(lineage.get("parent_memory_id"))] + _unique_non_empty_strings(lineage.get("related_memory_ids"))
    )


def _matches_memory_filters(
    record: Dict[str, object],
    *,
    memory_type: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    connector_name: str = "",
    rule_name: str = "",
    template_name: str = "",
) -> bool:
    normalized_type = _normalize_memory_type(memory_type)
    if normalized_type and _string_value(record.get("memory_type")) != normalized_type:
        return False
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    if request_id and _string_value(lineage.get("request_id")) != _string_value(request_id):
        payload_request_id = _string_value(payload.get("request_id"))
        if payload_request_id != _string_value(request_id):
            return False
    if task_id and _string_value(lineage.get("task_id")) != _string_value(task_id):
        payload_task_id = _string_value(payload.get("task_id"))
        compensation_payload = _dict_value(payload.get("compensation_summary"))
        if payload_task_id != _string_value(task_id) and _string_value(compensation_payload.get("task_id")) != _string_value(task_id):
            return False
    if run_id and _string_value(lineage.get("run_id")) != _string_value(run_id):
        payload_run_id = _string_value(payload.get("run_id"))
        if payload_run_id != _string_value(run_id):
            return False
    if connector_name and _record_connector_name(record) != _string_value(connector_name):
        return False
    if rule_name and _string_value(payload.get("rule_name")) != _string_value(rule_name):
        return False
    if template_name and _string_value(payload.get("template_name")) != _string_value(template_name):
        return False
    return True


def list_recent_memory_records(base: Path, *, limit: int = 20) -> List[Dict[str, object]]:
    return list_recent_memory(base, limit=limit)


def list_memory_records_by_type(base: Path, memory_type: str, *, limit: int = 20) -> List[Dict[str, object]]:
    return list_memory_by_type(base, memory_type, limit=limit)


def get_memory(base: Path, memory_id: str) -> Optional[Dict[str, object]]:
    return get_memory_record(base, memory_id)


def read_recent_memory_records(
    base: Path,
    *,
    limit: int = 20,
    offset: int = 0,
    memory_type: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    connector_name: str = "",
    rule_name: str = "",
    template_name: str = "",
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> List[Dict[str, object]]:
    return list_recent_memory(
        base,
        limit=limit,
        offset=offset,
        memory_type=memory_type,
        request_id=request_id,
        task_id=task_id,
        run_id=run_id,
        connector_name=connector_name,
        rule_name=rule_name,
        template_name=template_name,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )


def list_recent_memory(
    base: Path,
    *,
    limit: int = 20,
    offset: int = 0,
    memory_type: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    connector_name: str = "",
    rule_name: str = "",
    template_name: str = "",
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> List[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    normalized_type = _normalize_memory_type(memory_type)
    if limit <= 0:
        return []
    source_records = (
        _load_jsonl(_type_records_path(normalized_base, normalized_type))
        if normalized_type
        else _load_all_memory_records(normalized_base)
    )
    filtered = [
        normalize_memory_record(record)
        for record in source_records
        if _matches_memory_filters(
            normalize_memory_record(record),
            memory_type=normalized_type,
            request_id=request_id,
            task_id=task_id,
            run_id=run_id,
            connector_name=connector_name,
            rule_name=rule_name,
            template_name=template_name,
        )
        and not _exclude_operational_record(
            normalize_memory_record(record),
            exclude_request_id=exclude_request_id,
            exclude_task_id=exclude_task_id,
            exclude_run_id=exclude_run_id,
        )
    ]
    return _dedupe_records(filtered, limit=limit, offset=offset)


def list_memory_by_type(
    base: Path,
    memory_type: str,
    *,
    limit: int = 20,
    offset: int = 0,
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    connector_name: str = "",
    rule_name: str = "",
    template_name: str = "",
) -> List[Dict[str, object]]:
    return list_recent_memory(
        base,
        limit=limit,
        offset=offset,
        memory_type=memory_type,
        request_id=request_id,
        task_id=task_id,
        run_id=run_id,
        connector_name=connector_name,
        rule_name=rule_name,
        template_name=template_name,
    )


def list_memory_for_request(
    base: Path,
    request_id: str,
    *,
    limit: int = 20,
    offset: int = 0,
    memory_type: str = "",
) -> List[Dict[str, object]]:
    return list_recent_memory(
        base,
        limit=limit,
        offset=offset,
        memory_type=memory_type,
        request_id=request_id,
    )


def list_memory_for_task(
    base: Path,
    task_id: str,
    *,
    limit: int = 20,
    offset: int = 0,
    memory_type: str = "",
) -> List[Dict[str, object]]:
    return list_recent_memory(
        base,
        limit=limit,
        offset=offset,
        memory_type=memory_type,
        task_id=task_id,
    )


def list_memory_for_orchestration(
    base: Path,
    run_id: str,
    *,
    limit: int = 20,
    offset: int = 0,
    memory_type: str = "",
) -> List[Dict[str, object]]:
    return list_recent_memory(
        base,
        limit=limit,
        offset=offset,
        memory_type=memory_type,
        run_id=run_id,
    )


def list_related_memory(
    base: Path,
    memory_id: str,
    *,
    limit: int = 20,
) -> List[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    if limit <= 0:
        return []
    anchor_record = get_memory_record(normalized_base, memory_id)
    if anchor_record is None:
        return []
    anchor_ids = set(_memory_anchor_ids(anchor_record))
    explicit_ids = set(_memory_relation_ids(anchor_record))
    target_ids = explicit_ids | anchor_ids | {_string_value(anchor_record.get("memory_id"))}
    related: List[Dict[str, object]] = []
    for record in _load_all_memory_records(normalized_base):
        normalized = normalize_memory_record(record)
        candidate_id = _string_value(normalized.get("memory_id"))
        if not candidate_id or candidate_id == _string_value(anchor_record.get("memory_id")):
            continue
        candidate_relation_ids = set(_memory_relation_ids(normalized))
        candidate_anchor_ids = set(_memory_anchor_ids(normalized))
        if (
            candidate_id in explicit_ids
            or bool(candidate_relation_ids & target_ids)
            or bool(candidate_anchor_ids & anchor_ids)
        ):
            related.append(normalized)
    return _merge_memory_record_sets([related], limit=limit)


def build_memory_lineage(
    base: Path,
    *,
    memory_id: str = "",
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    limit: int = 50,
) -> Dict[str, object]:
    anchor_memory = get_memory_record(base, memory_id) if _string_value(memory_id) else None
    anchor_request_id = _string_value(request_id)
    anchor_task_id = _string_value(task_id)
    anchor_run_id = _string_value(run_id)
    if anchor_memory is not None:
        lineage = _dict_value(anchor_memory.get("lineage"))
        payload = _dict_value(anchor_memory.get("payload"))
        anchor_request_id = (
            anchor_request_id
            or _string_value(lineage.get("request_id"))
            or _string_value(payload.get("request_id"))
        )
        anchor_task_id = (
            anchor_task_id
            or _string_value(lineage.get("task_id"))
            or _string_value(payload.get("task_id"))
        )
        anchor_run_id = (
            anchor_run_id
            or _string_value(lineage.get("run_id"))
            or _string_value(payload.get("run_id"))
        )
    stitched = stitch_memory_lineage(
        base,
        request_id=anchor_request_id,
        task_id=anchor_task_id,
        run_id=anchor_run_id,
        limit=limit,
    )
    seed_memory_id = _string_value(memory_id)
    if not seed_memory_id:
        if anchor_task_id:
            seed_memory_id = _task_memory_id(anchor_task_id)
        elif anchor_run_id:
            seed_memory_id = _orchestration_memory_id(anchor_run_id)
        elif anchor_request_id:
            seed_memory_id = _request_memory_id(anchor_request_id)
    related_records = list_related_memory(base, seed_memory_id, limit=limit) if seed_memory_id else []
    return {
        **stitched,
        "seed_memory_id": seed_memory_id,
        "related_records": related_records,
        "related_counts": {
            "total": len(related_records),
            "by_type": {
                memory_type: len([record for record in related_records if _string_value(record.get("memory_type")) == memory_type])
                for memory_type in sorted({_string_value(record.get("memory_type")) for record in related_records if _string_value(record.get("memory_type"))})
            },
        },
    }


def _status_value(record: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    execution_summary = _dict_value(payload.get("execution_summary"))
    delivery_summary = _dict_value(payload.get("delivery_summary"))
    receipt_summary = _dict_value(payload.get("receipt_summary"))
    compensation_summary = _dict_value(payload.get("compensation_summary"))
    return (
        _string_value(payload.get("status"))
        or _string_value(execution_summary.get("status"))
        or _string_value(delivery_summary.get("status"))
        or _string_value(receipt_summary.get("receipt_status"))
        or _string_value(compensation_summary.get("state"))
    )


def _outcome_value(record: Dict[str, object]) -> str:
    payload = _dict_value(record.get("payload"))
    execution_summary = _dict_value(payload.get("execution_summary"))
    return (
        _string_value(execution_summary.get("outcome"))
        or _string_value(payload.get("execution_status"))
        or _status_value(record)
        or "unknown"
    )


def _activity_summary(record: Dict[str, object]) -> Dict[str, object]:
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    return {
        "memory_id": _string_value(record.get("memory_id")),
        "memory_type": _string_value(record.get("memory_type")),
        "updated_at": _string_value(record.get("updated_at")) or _string_value(record.get("created_at")),
        "status": _status_value(record),
        "outcome": _outcome_value(record),
        "request_id": _string_value(lineage.get("request_id")) or _string_value(payload.get("request_id")),
        "task_id": _string_value(lineage.get("task_id")) or _string_value(payload.get("task_id")),
        "run_id": _string_value(lineage.get("run_id")) or _string_value(payload.get("run_id")),
        "relation_type": _string_value(lineage.get("relation_type")),
        "connector_name": _record_connector_name(record),
    }


def _parse_record_file(path: Path) -> Optional[Dict[str, object]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    return normalize_memory_record(payload)


def _load_canonical_memory_records(base: Path) -> List[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    records: List[Dict[str, object]] = []
    for path in _memory_record_file_paths(normalized_base):
        record = _parse_record_file(path)
        if isinstance(record, dict):
            records.append(record)
    records.sort(
        key=lambda record: (
            _string_value(record.get("updated_at")),
            _string_value(record.get("created_at")),
            _string_value(record.get("memory_id")),
        ),
        reverse=True,
    )
    return records


def _exclude_operational_record(
    record: Dict[str, object],
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> bool:
    if not any([exclude_request_id, exclude_task_id, exclude_run_id]):
        return False
    lineage = _dict_value(record.get("lineage"))
    payload = _dict_value(record.get("payload"))
    if exclude_request_id:
        record_request_id = _string_value(lineage.get("request_id")) or _string_value(payload.get("request_id"))
        if record_request_id == _string_value(exclude_request_id):
            return True
    if exclude_task_id:
        record_task_id = _string_value(lineage.get("task_id")) or _string_value(payload.get("task_id"))
        if record_task_id == _string_value(exclude_task_id):
            return True
    if exclude_run_id:
        record_run_id = _string_value(lineage.get("run_id")) or _string_value(payload.get("run_id"))
        if record_run_id == _string_value(exclude_run_id):
            return True
    return False


def _safe_memory_write(write_fn, *args, **kwargs) -> Optional[Dict[str, object]]:
    try:
        return write_fn(*args, **kwargs)
    except OSError:
        return None


def _load_operational_memory_records(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> List[Dict[str, object]]:
    return [
        record
        for record in _load_canonical_memory_records(base)
        if not _exclude_operational_record(
            record,
            exclude_request_id=exclude_request_id,
            exclude_task_id=exclude_task_id,
            exclude_run_id=exclude_run_id,
        )
    ]


def _memory_growth_payload(base: Path) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    memory_dir = _memory_dir(normalized_base)
    type_files = {
        memory_type: _type_records_path(normalized_base, memory_type)
        for memory_type in sorted(MEMORY_TYPES)
    }
    file_sizes = {
        "all": _all_records_path(normalized_base).stat().st_size if _all_records_path(normalized_base).exists() else 0,
        **{
            memory_type: path.stat().st_size if path.exists() else 0
            for memory_type, path in type_files.items()
        },
    }
    records_dir_size = sum(path.stat().st_size for path in _memory_record_file_paths(normalized_base))
    index_size_bytes = sum(file_sizes.values())
    largest_name, largest_size = max(file_sizes.items(), key=lambda item: item[1], default=("all", 0))
    oversized_files = [
        {"file": name, "size_bytes": size}
        for name, size in file_sizes.items()
        if size >= MEMORY_INDEX_SOFT_LIMIT_BYTES
    ]
    return {
        "memory_dir": str(memory_dir),
        "index_size_bytes": index_size_bytes,
        "records_dir_size_bytes": records_dir_size,
        "total_size_bytes": index_size_bytes + records_dir_size,
        "index_file_sizes": file_sizes,
        "largest_file": {"name": largest_name, "size_bytes": largest_size},
        "oversized_files": oversized_files,
    }


def _memory_summary_payload(
    base: Path,
    *,
    recent_limit: int = 10,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    canonical_records = _load_operational_memory_records(
        base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    type_counts: Dict[str, int] = {}
    status_counts: Dict[str, int] = {}
    outcome_counts: Dict[str, int] = {}
    for record in canonical_records:
        memory_type = _string_value(record.get("memory_type")) or "unknown"
        type_counts[memory_type] = type_counts.get(memory_type, 0) + 1
        status = _status_value(record)
        if status:
            status_counts[status] = status_counts.get(status, 0) + 1
        outcome = _outcome_value(record)
        if outcome:
            outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
    growth = _memory_growth_payload(base)
    return {
        "record_count": len(canonical_records),
        "type_counts": type_counts,
        "status_counts": status_counts,
        "outcome_counts": outcome_counts,
        "recent_activity": [_activity_summary(record) for record in canonical_records[: max(recent_limit, 0)]],
        "growth": growth,
    }


def _memory_health_payload(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    canonical_records = _load_operational_memory_records(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    canonical_ids = {
        _string_value(record.get("memory_id"))
        for record in canonical_records
        if _string_value(record.get("memory_id"))
    }
    all_index_scan = _scan_jsonl(_all_records_path(normalized_base))
    type_scans = {
        memory_type: _scan_jsonl(_type_records_path(normalized_base, memory_type))
        for memory_type in sorted(MEMORY_TYPES)
    }
    stale_all_index_ids = sorted(
        canonical_ids.symmetric_difference(
            {
                _string_value(normalized_record.get("memory_id"))
                for record in all_index_scan["records"]
                if isinstance(record, dict)
                for normalized_record in [normalize_memory_record(record)]
                if not _exclude_operational_record(
                    normalized_record,
                    exclude_request_id=exclude_request_id,
                    exclude_task_id=exclude_task_id,
                    exclude_run_id=exclude_run_id,
                )
            }
        )
    )
    stale_type_indexes: Dict[str, List[str]] = {}
    for memory_type, scan in type_scans.items():
        type_canonical_ids = {
            _string_value(record.get("memory_id"))
            for record in canonical_records
            if _string_value(record.get("memory_type")) == memory_type
        }
        type_index_ids = {
            _string_value(normalized_record.get("memory_id"))
            for record in scan["records"]
            if isinstance(record, dict)
            for normalized_record in [normalize_memory_record(record)]
            if not _exclude_operational_record(
                normalized_record,
                exclude_request_id=exclude_request_id,
                exclude_task_id=exclude_task_id,
                exclude_run_id=exclude_run_id,
            )
        }
        mismatch = sorted(type_canonical_ids.symmetric_difference(type_index_ids))
        if mismatch:
            stale_type_indexes[memory_type] = mismatch
    orphaned_references: List[Dict[str, object]] = []
    for record in canonical_records:
        lineage = _dict_value(record.get("lineage"))
        missing_refs = [
            memory_id
            for memory_id in _unique_non_empty_strings(
                [_string_value(lineage.get("parent_memory_id"))] + _unique_non_empty_strings(lineage.get("related_memory_ids"))
            )
            if memory_id not in canonical_ids
        ]
        if missing_refs:
            orphaned_references.append(
                {
                    "memory_id": _string_value(record.get("memory_id")),
                    "missing_memory_ids": missing_refs,
                }
            )
    malformed_record_files = 0
    for path in _memory_record_file_paths(normalized_base):
        if _parse_record_file(path) is None:
            malformed_record_files += 1
    growth = _memory_growth_payload(normalized_base)
    oversized_files = growth["oversized_files"]
    health_status = "ready"
    if stale_all_index_ids or stale_type_indexes or malformed_record_files or all_index_scan["malformed_count"]:
        health_status = "degraded"
    elif orphaned_references or oversized_files:
        health_status = "watch"
    return {
        "status": health_status,
        "malformed": {
            "all_index_count": int(all_index_scan["malformed_count"]),
            "type_index_count": sum(int(scan["malformed_count"]) for scan in type_scans.values()),
            "record_file_count": malformed_record_files,
        },
        "stale_indexes": {
            "all_index_memory_ids": stale_all_index_ids,
            "type_indexes": stale_type_indexes,
        },
        "orphaned_correlations": {
            "count": len(orphaned_references),
            "records": orphaned_references[:20],
        },
        "oversized_files": oversized_files,
    }


def _memory_retention_payload(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    canonical_records = _load_operational_memory_records(
        base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    now = datetime.now(timezone.utc)
    archive_candidates: List[Dict[str, object]] = []
    by_type: Dict[str, Dict[str, object]] = {}
    for memory_type in sorted(MEMORY_TYPES):
        profile = MEMORY_RETENTION_PROFILES.get(memory_type, {"category": "standard", "retention_days": 30})
        matching = [record for record in canonical_records if _string_value(record.get("memory_type")) == memory_type]
        stale_count = 0
        for record in matching:
            age_days = 0
            retention_anchor = _string_value(record.get("created_at")) or _string_value(record.get("updated_at"))
            parsed = _parse_timestamp(retention_anchor)
            if parsed is not None:
                age_days = max(int((now - parsed).total_seconds() // 86400), 0)
            if age_days >= int(profile["retention_days"]):
                stale_count += 1
                archive_candidates.append(
                    {
                        "memory_id": _string_value(record.get("memory_id")),
                        "memory_type": memory_type,
                        "age_days": age_days,
                        "recommended_action": "archive",
                    }
                )
        by_type[memory_type] = {
            "category": profile["category"],
            "retention_days": profile["retention_days"],
            "record_count": len(matching),
            "archive_candidate_count": stale_count,
        }
    growth = _memory_growth_payload(base)
    rotation_candidates = [
        {
            "file": item["file"],
            "size_bytes": item["size_bytes"],
            "recommended_action": "rotate",
        }
        for item in growth["oversized_files"]
    ]
    recommendations: List[str] = []
    if archive_candidates:
        recommendations.append("Older memory records exceed type retention windows; archive candidates are ready for manual review.")
    if rotation_candidates:
        recommendations.append("Memory index files are growing; rotate JSONL indexes before they become expensive to scan.")
    if not recommendations:
        recommendations.append("Memory retention is within the current soft limits; keep monitoring file growth.")
    return {
        "profiles": by_type,
        "archive_candidate_count": len(archive_candidates),
        "archive_candidates": archive_candidates[:50],
        "rotation_candidate_count": len(rotation_candidates),
        "rotation_candidates": rotation_candidates,
        "recommendations": recommendations,
    }


def build_memory_summary(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    summary = _memory_summary_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    return OperationResult(
        action="show",
        success=True,
        message="Loaded memory operational summary.",
        changed=False,
        path=str(normalized_base),
        metadata={"memory": summary},
    )


def read_memory_summary_payload(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    return _memory_summary_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )


def build_memory_health_report(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    health = _memory_health_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    return OperationResult(
        action="show",
        success=True,
        message="Loaded memory health report.",
        changed=False,
        path=str(normalized_base),
        metadata={"memory_health": health},
    )


def read_memory_health_payload(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    return _memory_health_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )


def build_memory_retention_report(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    retention = _memory_retention_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )
    return OperationResult(
        action="show",
        success=True,
        message="Loaded memory retention report.",
        changed=False,
        path=str(normalized_base),
        metadata={"memory_retention": retention},
    )


def read_memory_retention_payload(
    base: Path,
    *,
    exclude_request_id: str = "",
    exclude_task_id: str = "",
    exclude_run_id: str = "",
) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    return _memory_retention_payload(
        normalized_base,
        exclude_request_id=exclude_request_id,
        exclude_task_id=exclude_task_id,
        exclude_run_id=exclude_run_id,
    )


def stitch_memory_lineage(
    base: Path,
    *,
    request_id: str = "",
    task_id: str = "",
    run_id: str = "",
    limit: int = 50,
) -> Dict[str, object]:
    direct_sets: List[List[Dict[str, object]]] = []
    if request_id:
        direct_sets.append(list_memory_for_request(base, request_id, limit=limit))
    if task_id:
        direct_sets.append(list_memory_for_task(base, task_id, limit=limit))
    if run_id:
        direct_sets.append(list_memory_for_orchestration(base, run_id, limit=limit))
    if not direct_sets:
        direct_sets.append(list_recent_memory(base, limit=limit))
    direct_records = _merge_memory_record_sets(direct_sets, limit=limit)
    anchor_request_id = _string_value(request_id)
    anchor_task_id = _string_value(task_id)
    anchor_run_id = _string_value(run_id)
    if not anchor_request_id:
        for record in direct_records:
            if _string_value(record.get("memory_type")) != "request":
                continue
            lineage = _dict_value(record.get("lineage"))
            payload = _dict_value(record.get("payload"))
            anchor_request_id = _string_value(lineage.get("request_id")) or _string_value(payload.get("request_id"))
            if anchor_request_id:
                break
    if not anchor_task_id:
        for record in direct_records:
            if _string_value(record.get("memory_type")) != "task":
                continue
            lineage = _dict_value(record.get("lineage"))
            payload = _dict_value(record.get("payload"))
            anchor_task_id = _string_value(lineage.get("task_id")) or _string_value(payload.get("task_id"))
            if anchor_task_id:
                break
    if not anchor_run_id:
        for record in direct_records:
            if _string_value(record.get("memory_type")) != "orchestration":
                continue
            lineage = _dict_value(record.get("lineage"))
            payload = _dict_value(record.get("payload"))
            anchor_run_id = _string_value(lineage.get("run_id")) or _string_value(payload.get("run_id"))
            if anchor_run_id:
                break
    for record in direct_records:
        lineage = _dict_value(record.get("lineage"))
        payload = _dict_value(record.get("payload"))
        anchor_request_id = anchor_request_id or _string_value(lineage.get("request_id")) or _string_value(payload.get("request_id"))
        anchor_task_id = anchor_task_id or _string_value(lineage.get("task_id")) or _string_value(payload.get("task_id"))
        anchor_run_id = anchor_run_id or _string_value(lineage.get("run_id")) or _string_value(payload.get("run_id"))
        if anchor_task_id and anchor_request_id and anchor_run_id:
            break
    related_sets: List[List[Dict[str, object]]] = []
    if anchor_request_id:
        related_sets.append(list_memory_for_request(base, anchor_request_id, limit=max(limit, 100)))
    if anchor_task_id:
        related_sets.append(list_memory_for_task(base, anchor_task_id, limit=max(limit, 100)))
    if anchor_run_id:
        related_sets.append(list_memory_for_orchestration(base, anchor_run_id, limit=max(limit, 100)))
    related_records = _merge_memory_record_sets(related_sets, limit=max(limit, 100)) if related_sets else []
    by_type: Dict[str, List[Dict[str, object]]] = {}
    for record in related_records:
        by_type.setdefault(_string_value(record.get("memory_type")) or "unknown", []).append(record)
    return {
        "anchor": {
            "request_id": anchor_request_id,
            "task_id": anchor_task_id,
            "run_id": anchor_run_id,
        },
        "records": related_records[:limit],
        "by_type": by_type,
        "counts": {
            "total": len(related_records[:limit]),
            "by_type": {memory_type: len(records) for memory_type, records in by_type.items()},
        },
    }


def _rule_run_context_summary(base: Path, payload: Dict[str, object], *, memory_type: str) -> Dict[str, object]:
    target_key = "rule_name" if memory_type == MEMORY_RULE_RUN_TYPE else "template_name"
    resource_type = "rule" if memory_type == MEMORY_RULE_RUN_TYPE else "template"
    return build_legacy_context_summary(
        cwd=str(resolve_base(str(base))),
        source="rule_runtime",
        request_id=_string_value(payload.get("run_id")),
        action="apply",
        resource_type=resource_type,
        target=_string_value(payload.get(target_key)),
    )


def _request_memory_payload(payload: Dict[str, object]) -> Dict[str, object]:
    return {
        "request_id": _string_value(payload.get("request_id")),
        "input_summary": {
            "cwd": _string_value(payload.get("cwd")),
            "source": _string_value(payload.get("source")),
            "created_at": _string_value(payload.get("created_at")),
        },
        "structured_request": _dict_value(payload.get("structured_request_summary")),
        "plan_summary": _dict_value(payload.get("plan_summary")),
        "policy_summary": _dict_value(payload.get("policy_summary")),
        "execution_summary": _dict_value(payload.get("execution_summary")),
    }


def _task_memory_payload(payload: Dict[str, object], context_summary: Dict[str, object]) -> Dict[str, object]:
    lineage_payload = _dict_value(context_summary.get("lineage"))
    return {
        "task_id": _string_value(payload.get("task_id")),
        "status": _string_value(payload.get("status")),
        "message": _string_value(payload.get("message")),
        "action": _string_value(payload.get("action")),
        "resource_type": _string_value(payload.get("resource_type")),
        "flow_type": _string_value(payload.get("flow_type")),
        "linkage": {
            "relation_type": _string_value(lineage_payload.get("relation_type")),
            "source_task_id": _string_value(lineage_payload.get("source_task_id")),
            "source_request_id": _string_value(lineage_payload.get("source_request_id")),
        },
        "execution_summary": {
            "status": _string_value(payload.get("status")),
            "message": _string_value(payload.get("message")),
            "task_id": _string_value(payload.get("task_id")),
            "step_count": len(payload.get("step_results")) if isinstance(payload.get("step_results"), list) else 0,
            "dry_run": bool(payload.get("dry_run", False)),
            "rollback_supported": bool(payload.get("rollback_supported", False)),
        },
        "runtime_context_summary": context_summary,
    }


def _orchestration_memory_payload(payload: Dict[str, object]) -> Dict[str, object]:
    delivery_payload = _dict_value(payload.get("delivery"))
    compensation_payload = _dict_value(payload.get("compensation"))
    retry_payload = _dict_value(payload.get("retry"))
    return {
        "run_id": _string_value(payload.get("run_id")),
        "status": _string_value(payload.get("status")),
        "origin": _dict_value(payload.get("origin")),
        "delivery_summary": {
            "connector_name": _string_value(delivery_payload.get("connector_name")),
            "callback_connector": _string_value(delivery_payload.get("callback_connector")),
            "bundle_name": _string_value(delivery_payload.get("bundle_name")),
            "status": _string_value(delivery_payload.get("status")),
            "receipt_status": _string_value(delivery_payload.get("receipt_status")),
        },
        "receipt_summary": {
            "last_receipt_id": _string_value(delivery_payload.get("last_receipt_id")),
            "last_receipt_at": _string_value(delivery_payload.get("last_receipt_at")),
            "receipt_status": _string_value(delivery_payload.get("receipt_status")),
        },
        "compensation_summary": {
            "task_id": _string_value(compensation_payload.get("task_id")),
            "state": _string_value(compensation_payload.get("state")),
            "required": bool(compensation_payload.get("required", False)),
            "last_compensated_at": _string_value(compensation_payload.get("last_compensated_at")),
        },
        "retry_summary": {
            "attempt_count": _int_value(retry_payload.get("attempt_count"), default=0),
            "max_attempt_count": _int_value(retry_payload.get("max_attempt_count"), default=0),
            "retryable": bool(retry_payload.get("retryable", False)),
        },
    }


def _orchestration_external_memory_ids(payload: Dict[str, object]) -> List[str]:
    delivery_payload = _dict_value(payload.get("delivery"))
    return _unique_non_empty_strings(
        [
            _external_memory_id(MEMORY_DELIVERY_EVENT_TYPE, {"export_id": delivery_payload.get("export_id"), "import_id": delivery_payload.get("import_id")}),
            _external_memory_id(MEMORY_EXTERNAL_RECEIPT_TYPE, {"receipt_id": delivery_payload.get("last_receipt_id")}),
        ]
    )


def _external_related_runtime_ids(payload: Dict[str, object], context_summary: Dict[str, object]) -> Dict[str, str]:
    metadata_payload = _dict_value(payload.get("metadata"))
    lineage_ids = _lineage_ids_from_context(context_summary)
    return {
        "run_id": (
            _string_value(payload.get("run_id"))
            or _string_value(payload.get("orchestration_run_id"))
            or _string_value(metadata_payload.get("run_id"))
            or _string_value(metadata_payload.get("orchestration_run_id"))
            or lineage_ids["run_id"]
        ),
        "source_task_id": (
            _string_value(payload.get("task_id"))
            or _string_value(payload.get("source_task_id"))
            or _string_value(metadata_payload.get("task_id"))
            or _string_value(metadata_payload.get("source_task_id"))
            or lineage_ids["source_task_id"]
        ),
    }


def _external_memory_payload(payload: Dict[str, object], *, memory_type: str) -> Dict[str, object]:
    if memory_type == MEMORY_EXTERNAL_TRIGGER_TYPE:
        return {
            "event_id": _string_value(payload.get("event_id")),
            "request_id": _string_value(payload.get("request_id")),
            "source": _string_value(payload.get("source")),
            "connector_name": _string_value(payload.get("connector_name")),
            "accepted": bool(payload.get("accepted", False)),
            "action": _string_value(payload.get("action")),
            "resource_type": _string_value(payload.get("resource_type")),
            "target": _string_value(payload.get("target")),
            "metadata": _dict_value(payload.get("metadata")),
        }
    if memory_type == MEMORY_EXTERNAL_RECEIPT_TYPE:
        return {
            "receipt_id": _string_value(payload.get("receipt_id")),
            "request_id": _string_value(payload.get("request_id")),
            "connector_name": _string_value(payload.get("connector_name")),
            "status": _string_value(payload.get("status")),
            "bundle_id": _string_value(payload.get("bundle_id")),
            "execution_status": _string_value(payload.get("execution_status")),
            "execution_message": _string_value(payload.get("execution_message")),
            "metadata": _dict_value(payload.get("metadata")),
        }
    return {
        "delivery_id": _string_value(payload.get("export_id")) or _string_value(payload.get("import_id")),
        "direction": "export" if _string_value(payload.get("export_id")) else "import",
        "bundle_name": _string_value(payload.get("bundle_name")),
        "connector_name": _string_value(payload.get("connector_name")),
        "status": _string_value(payload.get("status")),
        "receipt_status": _string_value(payload.get("receipt_status")),
        "bundle_size_bytes": _int_value(payload.get("bundle_size_bytes"), default=0),
        "source_path": _string_value(payload.get("source_path")),
        "destination_path": _string_value(payload.get("destination_path")),
        "rule_count": _int_value(payload.get("rule_count"), default=0),
        "has_user_report": bool(payload.get("has_user_report", False)),
        "has_recovery": bool(payload.get("has_recovery", False)),
    }


def _runtime_run_memory_payload(payload: Dict[str, object], *, memory_type: str) -> Dict[str, object]:
    if memory_type == MEMORY_RULE_RUN_TYPE:
        return {
            "run_id": _string_value(payload.get("run_id")),
            "rule_name": _string_value(payload.get("rule_name")),
            "rule_version": _int_value(payload.get("rule_version"), default=0),
            "trigger": _string_value(payload.get("trigger")),
            "status": _string_value(payload.get("status")),
            "message": _string_value(payload.get("message")),
            "dry_run": bool(payload.get("dry_run", False)),
            "duplicate_of_run_id": _string_value(payload.get("duplicate_of_run_id")),
            "task_id": _string_value(payload.get("task_id")),
            "target_count": _int_value(payload.get("target_count"), default=0),
            "execution_summary": _dict_value(payload.get("execution_summary")),
            "policy_summary": _dict_value(payload.get("policy_summary")),
            "plan_summary": _dict_value(payload.get("plan_summary")),
        }
    return {
        "request_id": _string_value(payload.get("request_id")),
        "template_name": _string_value(payload.get("template_name")),
        "status": _string_value(payload.get("status")),
        "message": _string_value(payload.get("message")),
        "task_id": _string_value(payload.get("task_id")),
        "execution_summary": _dict_value(payload.get("execution_summary")),
        "policy_summary": _dict_value(payload.get("policy_summary")),
        "plan_summary": _dict_value(payload.get("plan_summary")),
        "structured_request": _dict_value(payload.get("structured_request")),
    }


def record_request_memory(base: Path, request_record: object) -> Dict[str, object]:
    payload = _dict_value(request_record)
    context_summary = read_request_log_context_summary(payload)
    request_id = _string_value(payload.get("request_id")) or _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    memory_id = _request_memory_id(request_id)
    return write_memory_record(
        base,
        build_memory_record(
            memory_type="request",
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                relation_type="request",
            ),
            payload=_request_memory_payload(payload),
        ),
    )


def safe_record_request_memory(base: Path, request_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_request_memory, base, request_record)


def record_task_memory(base: Path, runtime_record: object) -> Dict[str, object]:
    payload = runtime_record.to_dict() if hasattr(runtime_record, "to_dict") else _dict_value(runtime_record)
    context_summary = read_task_runtime_context_summary(payload)
    task_id = _string_value(payload.get("task_id"))
    lineage = _dict_value(context_summary.get("lineage"))
    request_id = _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    source_task_id = _string_value(lineage.get("source_task_id"))
    source_request_id = _string_value(lineage.get("source_request_id"))
    relation_type = _string_value(lineage.get("relation_type"))
    parent_memory_id = _task_memory_id(source_task_id) if source_task_id else _request_memory_id(request_id)
    memory_id = _task_memory_id(task_id)
    return write_memory_record(
        base,
        build_memory_record(
            memory_type="task",
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                task_id=task_id,
                source_task_id=source_task_id,
                relation_type=relation_type or "task_execution",
                parent_memory_id=parent_memory_id,
                related_memory_ids=[
                    _request_memory_id(request_id),
                    _request_memory_id(source_request_id),
                    _task_memory_id(source_task_id),
                ],
            ),
            payload=_task_memory_payload(payload, context_summary),
        ),
    )


def safe_record_task_memory(base: Path, runtime_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_task_memory, base, runtime_record)


def record_orchestration_memory(base: Path, run_record: object) -> Dict[str, object]:
    payload = _dict_value(run_record)
    context_summary = read_orchestration_run_context_summary(payload)
    run_id = _string_value(payload.get("run_id"))
    local_execution = _dict_value(payload.get("local_execution"))
    task_ids = local_execution.get("task_ids")
    primary_task_id = ""
    if isinstance(task_ids, list) and task_ids:
        primary_task_id = _string_value(task_ids[0])
    request_id = _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    origin_payload = _dict_value(payload.get("origin"))
    origin_kind = _string_value(origin_payload.get("kind"))
    parent_memory_id = _task_memory_id(primary_task_id) if primary_task_id else _request_memory_id(request_id)
    memory_id = _orchestration_memory_id(run_id)
    return write_memory_record(
        base,
        build_memory_record(
            memory_type="orchestration",
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                task_id=primary_task_id,
                run_id=run_id,
                relation_type=origin_kind or "orchestration",
                parent_memory_id=parent_memory_id,
                related_memory_ids=[
                    _request_memory_id(request_id),
                    _task_memory_id(primary_task_id),
                    *_orchestration_external_memory_ids(payload),
                ],
            ),
            payload=_orchestration_memory_payload(payload),
        ),
    )


def safe_record_orchestration_memory(base: Path, run_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_orchestration_memory, base, run_record)


def record_external_interop_memory(base: Path, interop_record: object) -> Dict[str, object]:
    payload = _dict_value(interop_record)
    context_summary = read_external_interop_context_summary(payload)
    event_id = _string_value(payload.get("event_id"))
    receipt_id = _string_value(payload.get("receipt_id"))
    memory_key = event_id or receipt_id
    request_id = _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    related_ids = _external_related_runtime_ids(payload, context_summary)
    memory_id = f"external_interop-{memory_key}" if memory_key else ""
    return write_memory_record(
        base,
        build_memory_record(
            memory_type="external_interop",
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                run_id=related_ids["run_id"],
                source_task_id=related_ids["source_task_id"],
                relation_type="external_interop",
                parent_memory_id=_request_memory_id(request_id),
                related_memory_ids=[
                    _orchestration_memory_id(related_ids["run_id"]),
                    _task_memory_id(related_ids["source_task_id"]),
                ],
            ),
            payload=payload,
        ),
    )


def safe_record_external_interop_memory(base: Path, interop_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_external_interop_memory, base, interop_record)


def _record_external_memory(base: Path, interop_record: object, *, memory_type: str) -> Dict[str, object]:
    payload = _dict_value(interop_record)
    normalized_type = _normalize_memory_type(memory_type) or MEMORY_EXTERNAL_TRIGGER_TYPE
    context_summary = read_external_interop_context_summary(payload)
    record_id = (
        _string_value(payload.get("event_id"))
        or _string_value(payload.get("receipt_id"))
        or _string_value(payload.get("export_id"))
        or _string_value(payload.get("import_id"))
    )
    request_id = _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    related_ids = _external_related_runtime_ids(payload, context_summary)
    memory_id = f"{normalized_type}-{record_id}" if record_id else ""
    return write_memory_record(
        base,
        build_memory_record(
            memory_type=normalized_type,
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                run_id=related_ids["run_id"],
                source_task_id=related_ids["source_task_id"],
                relation_type=normalized_type,
                parent_memory_id=_request_memory_id(request_id),
                related_memory_ids=[
                    _orchestration_memory_id(related_ids["run_id"]),
                    _task_memory_id(related_ids["source_task_id"]),
                ],
            ),
            payload=_external_memory_payload(payload, memory_type=normalized_type),
        ),
    )


def record_external_trigger_memory(base: Path, interop_record: object) -> Dict[str, object]:
    return _record_external_memory(base, interop_record, memory_type=MEMORY_EXTERNAL_TRIGGER_TYPE)


def safe_record_external_trigger_memory(base: Path, interop_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_external_trigger_memory, base, interop_record)


def record_external_receipt_memory(base: Path, interop_record: object) -> Dict[str, object]:
    return _record_external_memory(base, interop_record, memory_type=MEMORY_EXTERNAL_RECEIPT_TYPE)


def safe_record_external_receipt_memory(base: Path, interop_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_external_receipt_memory, base, interop_record)


def record_delivery_event_memory(base: Path, interop_record: object) -> Dict[str, object]:
    return _record_external_memory(base, interop_record, memory_type=MEMORY_DELIVERY_EVENT_TYPE)


def safe_record_delivery_event_memory(base: Path, interop_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_delivery_event_memory, base, interop_record)


def record_runtime_run_memory(
    base: Path,
    run_record: object,
    *,
    memory_type: str = MEMORY_RULE_RUN_TYPE,
) -> Dict[str, object]:
    payload = _dict_value(run_record)
    normalized_type = _normalize_memory_type(memory_type) or MEMORY_RULE_RUN_TYPE
    context_summary = as_context_summary(payload.get("context_summary"))
    if not any(
        value
        for section in context_summary.values()
        if isinstance(section, dict)
        for value in section.values()
    ):
        context_summary = _rule_run_context_summary(base, payload, memory_type=normalized_type)
    run_id = _string_value(payload.get("run_id"))
    task_id = _string_value(payload.get("task_id"))
    request_id = _string_value(_dict_value(context_summary.get("workspace")).get("request_id"))
    relation_type = "rule_run" if normalized_type == MEMORY_RULE_RUN_TYPE else "template_run"
    parent_memory_id = _request_memory_id(request_id)
    memory_id = _runtime_run_memory_id(normalized_type, run_id=run_id, request_id=request_id, task_id=task_id)
    return write_memory_record(
        base,
        build_memory_record(
            memory_type=normalized_type,
            memory_id=memory_id,
            context_summary=context_summary,
            lineage=_build_memory_lineage(
                context_summary=context_summary,
                current_memory_id=memory_id,
                request_id=request_id,
                task_id=task_id,
                run_id=run_id,
                relation_type=relation_type,
                parent_memory_id=parent_memory_id,
                related_memory_ids=[_task_memory_id(task_id)],
            ),
            payload=_runtime_run_memory_payload(payload, memory_type=normalized_type),
        ),
    )


def record_rule_run_memory(base: Path, run_record: object) -> Dict[str, object]:
    return record_runtime_run_memory(base, run_record, memory_type=MEMORY_RULE_RUN_TYPE)


def safe_record_rule_run_memory(base: Path, run_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_rule_run_memory, base, run_record)


def record_template_run_memory(base: Path, run_record: object) -> Dict[str, object]:
    return record_runtime_run_memory(base, run_record, memory_type=MEMORY_TEMPLATE_RUN_TYPE)


def safe_record_template_run_memory(base: Path, run_record: object) -> Optional[Dict[str, object]]:
    return _safe_memory_write(record_template_run_memory, base, run_record)
