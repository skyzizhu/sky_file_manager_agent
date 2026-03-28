import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from uuid import uuid4

from folder_core.operations import OperationResult, RUNTIME_DIR_NAME, resolve_base

from .context_layer import (
    build_legacy_context_summary,
    normalize_context_summary,
    read_external_interop_context_summary,
)
from .memory_layer import (
    safe_record_delivery_event_memory,
    safe_record_external_receipt_memory,
    safe_record_external_trigger_memory,
)


EXTERNAL_RUNTIME_DIR_NAME = "external"
EXTERNAL_CONNECTORS_FILE_NAME = "connectors.json"
EXTERNAL_EXPORTS_FILE_NAME = "exports.json"
EXTERNAL_IMPORTS_FILE_NAME = "imports.json"
EXTERNAL_EVENTS_FILE_NAME = "events.jsonl"
EXTERNAL_RECEIPTS_FILE_NAME = "receipts.jsonl"
EXTERNAL_EXPORT_BUNDLES_DIR_NAME = "bundles"
EXTERNAL_IMPORT_BUNDLES_DIR_NAME = "imports"
DEFAULT_CONNECTOR_SCOPE = "."
DEFAULT_MAX_BUNDLE_BYTES = 5 * 1024 * 1024
DIRECTORY_CONNECTOR_KINDS = {"directory", "shared_directory", "cloud_mirror", "receipt_inbox"}
ACTIVE_CONNECTOR_STATUS = "active"
SENSITIVE_METADATA_VALUE = "[redacted]"
SENSITIVE_METADATA_PATTERN = re.compile(
    r"(?i)(\b(?:token|secret|password|passwd|api[_-]?key|access[_-]?token|private[_-]?key|signing[_-]?key|session[_-]?key|client[_-]?secret|key)\b\s*[:=]\s*)([^\s,;]+)"
)


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _external_dir(base: Path) -> Path:
    return _runtime_dir(base) / EXTERNAL_RUNTIME_DIR_NAME


def _connectors_path(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_CONNECTORS_FILE_NAME


def _exports_path(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_EXPORTS_FILE_NAME


def _imports_path(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_IMPORTS_FILE_NAME


def _events_path(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_EVENTS_FILE_NAME


def _receipts_path(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_RECEIPTS_FILE_NAME


def _export_bundles_dir(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_EXPORT_BUNDLES_DIR_NAME


def _import_bundles_dir(base: Path) -> Path:
    return _external_dir(base) / EXTERNAL_IMPORT_BUNDLES_DIR_NAME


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


def _append_jsonl(path: Path, record: Dict[str, object]) -> None:
    _ensure_parent(path)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _load_jsonl(path: Path, *, limit: Optional[int] = None) -> List[Dict[str, object]]:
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
    if limit is None:
        return records
    return records[-limit:]


def _normalize_scope_paths(scope_paths: Optional[List[str]]) -> List[str]:
    normalized: List[str] = []
    for raw_value in scope_paths or []:
        if not isinstance(raw_value, str):
            continue
        cleaned = raw_value.strip()
        if not cleaned:
            continue
        candidate = Path(cleaned)
        if candidate.is_absolute() or ".." in candidate.parts:
            continue
        normalized.append(str(candidate))
    return normalized or [DEFAULT_CONNECTOR_SCOPE]


def _permissions_payload() -> Dict[str, List[str]]:
    return {
        "view_roles": ["workspace_viewer", "workspace_operator", "workspace_owner"],
        "import_roles": ["workspace_operator", "workspace_owner"],
        "export_roles": ["workspace_operator", "workspace_owner"],
        "trigger_roles": ["external_system", "workspace_operator", "workspace_owner"],
        "receipt_roles": ["workspace_operator", "workspace_owner"],
    }


def _connector_findings(base: Path, kind: str, target: str, scope_paths: List[str], max_bundle_bytes: int) -> List[str]:
    findings: List[str] = []
    if not kind.strip():
        findings.append("Connector kind is required.")
    if not target.strip():
        findings.append("Connector target is required.")
    if max_bundle_bytes <= 0:
        findings.append("Connector max_bundle_bytes must be greater than zero.")
    if kind in DIRECTORY_CONNECTOR_KINDS:
        target_path = Path(target).expanduser()
        if not target_path.is_absolute():
            findings.append("Directory-based connectors require an absolute target path.")
        else:
            resolved_target = target_path.resolve(strict=False)
            runtime_dir = _runtime_dir(base).resolve(strict=False)
            try:
                resolved_target.relative_to(runtime_dir)
            except ValueError:
                pass
            else:
                findings.append("Connector target cannot point into the internal runtime directory.")
            for scope_path in scope_paths:
                scoped_dir = resolved_target / scope_path
                try:
                    scoped_dir.mkdir(parents=True, exist_ok=True)
                except OSError:
                    findings.append(f"Connector scope could not be prepared: {scope_path}")
                    break
    return findings


def _connector_record(
    *,
    base: Path,
    name: str,
    kind: str,
    target: str,
    scope_paths: List[str],
    allow_import: bool,
    allow_export: bool,
    allow_trigger: bool,
    allow_receipt: bool,
    max_bundle_bytes: int,
    existing: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    created_at = str(existing.get("created_at")) if isinstance(existing, dict) and existing.get("created_at") else _timestamp()
    findings = _connector_findings(base, kind, target, scope_paths, max_bundle_bytes)
    return {
        "name": name,
        "kind": kind,
        "target": target,
        "scope_paths": list(scope_paths),
        "status": "invalid" if findings else str(existing.get("status", "active")) if isinstance(existing, dict) else "active",
        "allow_import": allow_import,
        "allow_export": allow_export,
        "allow_trigger": allow_trigger,
        "allow_receipt": allow_receipt,
        "max_bundle_bytes": max_bundle_bytes,
        "created_at": created_at,
        "updated_at": _timestamp(),
        "last_used_at": str(existing.get("last_used_at", "")) if isinstance(existing, dict) else "",
        "permissions": _permissions_payload(),
        "governance": {
            "scope_paths": list(scope_paths),
            "max_bundle_bytes": max_bundle_bytes,
            "requires_receipt_audit": allow_receipt,
            "requires_trigger_audit": allow_trigger,
        },
        "findings": findings,
    }


def _connector_index(connectors: List[Dict[str, object]], name: str) -> Optional[int]:
    for index, connector in enumerate(connectors):
        if str(connector.get("name", "")) == name:
            return index
    return None


def _connector_lookup(base: Path, name: str) -> Optional[Dict[str, object]]:
    connectors = _load_json_list(_connectors_path(base))
    index = _connector_index(connectors, name)
    if index is None:
        return None
    return connectors[index]


def _connector_status(connector: Dict[str, object]) -> str:
    return str(connector.get("status", "")).strip().lower()


def _connector_is_active(connector: Dict[str, object]) -> bool:
    return _connector_status(connector) == ACTIVE_CONNECTOR_STATUS


def _connector_capability_label(capability: str) -> str:
    labels = {
        "allow_export": "exports",
        "allow_import": "imports",
        "allow_trigger": "triggers",
        "allow_receipt": "receipts",
    }
    return labels.get(capability, capability.replace("allow_", ""))


def _connector_availability_error(name: str, connector: Dict[str, object], capability: str) -> str:
    if not _connector_is_active(connector):
        status = _connector_status(connector) or "inactive"
        return f"External connector {name} is not active for {_connector_capability_label(capability)} (status: {status})."
    return f"External connector {name} does not allow {_connector_capability_label(capability)}."


def _connector_ready_for(connector: Optional[Dict[str, object]], capability: str) -> bool:
    if connector is None or not _connector_is_active(connector):
        return False
    return bool(connector.get(capability))


def _update_connector_usage(base: Path, connector_name: str) -> None:
    connectors = _load_json_list(_connectors_path(base))
    index = _connector_index(connectors, connector_name)
    if index is None:
        return
    connectors[index]["last_used_at"] = _timestamp()
    connectors[index]["updated_at"] = _timestamp()
    _save_json_list(_connectors_path(base), connectors)


def _connector_allowed_path(connector: Dict[str, object], candidate_path: Path) -> bool:
    target = str(connector.get("target", ""))
    kind = str(connector.get("kind", ""))
    if kind not in DIRECTORY_CONNECTOR_KINDS or not target:
        return False
    root = Path(target).expanduser().resolve(strict=False)
    candidate = candidate_path.expanduser().resolve(strict=False)
    scope_paths = connector.get("scope_paths", [])
    if not isinstance(scope_paths, list):
        scope_paths = [DEFAULT_CONNECTOR_SCOPE]
    for scope_path in _normalize_scope_paths([str(item) for item in scope_paths if isinstance(item, str)]):
        scope_root = (root / scope_path).resolve(strict=False)
        try:
            candidate.relative_to(scope_root)
        except ValueError:
            continue
        return True
    return False


def register_external_connector(
    base: Path,
    name: str,
    *,
    kind: str,
    target: str,
    scope_paths: Optional[List[str]] = None,
    allow_import: bool = True,
    allow_export: bool = True,
    allow_trigger: bool = True,
    allow_receipt: bool = True,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
) -> OperationResult:
    normalized_base = resolve_base(str(base))
    normalized_name = name.strip()
    if not normalized_name:
        return OperationResult(
            action="create",
            success=False,
            message="External connector name must be non-empty.",
            path=str(_connectors_path(normalized_base)),
        )
    connectors = _load_json_list(_connectors_path(normalized_base))
    index = _connector_index(connectors, normalized_name)
    existing = connectors[index] if index is not None else None
    record = _connector_record(
        base=normalized_base,
        name=normalized_name,
        kind=kind.strip(),
        target=target.strip(),
        scope_paths=_normalize_scope_paths(scope_paths),
        allow_import=allow_import,
        allow_export=allow_export,
        allow_trigger=allow_trigger,
        allow_receipt=allow_receipt,
        max_bundle_bytes=max_bundle_bytes,
        existing=existing,
    )
    if index is None:
        connectors.append(record)
    else:
        connectors[index] = record
    _save_json_list(_connectors_path(normalized_base), connectors)
    success = record["status"] != "invalid"
    return OperationResult(
        action="create",
        success=success,
        message=(
            f"Registered external connector {normalized_name}."
            if success
            else f"External connector {normalized_name} has invalid governance settings."
        ),
        changed=True,
        path=str(_connectors_path(normalized_base)),
        metadata={"connector": record},
    )


def list_external_connectors(base: Path) -> OperationResult:
    normalized_base = resolve_base(str(base))
    connectors = _load_json_list(_connectors_path(normalized_base))
    kind_counts: Dict[str, int] = {}
    for connector in connectors:
        kind = str(connector.get("kind", ""))
        kind_counts[kind] = kind_counts.get(kind, 0) + 1
    metadata = {
        "connectors": connectors,
        "summary": {
            "connector_count": len(connectors),
            "active_count": sum(1 for connector in connectors if connector.get("status") == "active"),
            "paused_count": sum(1 for connector in connectors if connector.get("status") == "paused"),
            "invalid_count": sum(1 for connector in connectors if connector.get("status") == "invalid"),
            "kind_counts": kind_counts,
        },
    }
    return OperationResult(
        action="list",
        success=True,
        message=f"Listed {len(connectors)} external connector(s).",
        changed=False,
        path=str(_connectors_path(normalized_base)),
        items=len(connectors),
        metadata=metadata,
    )


def show_external_connector(base: Path, name: str) -> OperationResult:
    normalized_base = resolve_base(str(base))
    connector = _connector_lookup(normalized_base, name.strip())
    if connector is None:
        return OperationResult(
            action="show",
            success=False,
            message=f"External connector not found: {name.strip()}",
            path=str(_connectors_path(normalized_base)),
        )
    return OperationResult(
        action="show",
        success=True,
        message=f"Loaded external connector {name.strip()}.",
        changed=False,
        path=str(_connectors_path(normalized_base)),
        metadata={"connector": connector},
    )


def _bundle_payload(base: Path, bundle_id: str, bundle_name: str, connector_name: str) -> Dict[str, object]:
    from .system_runtime import build_system_dashboard
    from .task_catalog import list_rules
    from .workbench import build_recovery_center, build_user_report, build_workbench_report

    rules_result = list_rules(base)
    system_result = build_system_dashboard(base)
    workbench_result = build_workbench_report(base)
    report_result = build_user_report(base)
    recovery_result = build_recovery_center(base)
    return {
        "schema_version": "1.0",
        "bundle_id": bundle_id,
        "bundle_name": bundle_name,
        "created_at": _timestamp(),
        "workspace": str(base),
        "connector_name": connector_name,
        "contents": {
            "rules": rules_result.metadata.get("rules", []) if rules_result.success else [],
            "system_summary": (
                system_result.metadata.get("system", {}).get("summary", {})
                if isinstance(system_result.metadata, dict)
                else {}
            ),
            "workbench_summary": (
                workbench_result.metadata.get("workbench", {}).get("summary", {})
                if isinstance(workbench_result.metadata, dict)
                else {}
            ),
            "user_report": report_result.metadata.get("report", {}) if report_result.success else {},
            "recovery": recovery_result.metadata.get("recovery", {}) if recovery_result.success else {},
        },
    }


def export_workspace_bundle(base: Path, bundle_name: str, *, connector_name: str = "") -> OperationResult:
    normalized_base = resolve_base(str(base))
    normalized_bundle_name = bundle_name.strip()
    if not normalized_bundle_name:
        return OperationResult(
            action="create",
            success=False,
            message="Bundle name must be non-empty.",
            path=str(_export_bundles_dir(normalized_base)),
        )
    connector: Optional[Dict[str, object]] = None
    if connector_name:
        connector = _connector_lookup(normalized_base, connector_name)
        if connector is None:
            return OperationResult(
                action="create",
                success=False,
                message=f"External connector not found: {connector_name}",
                path=str(_connectors_path(normalized_base)),
            )
        if not _connector_ready_for(connector, "allow_export"):
            return OperationResult(
                action="create",
                success=False,
                message=_connector_availability_error(connector_name, connector, "allow_export"),
                path=str(_connectors_path(normalized_base)),
            )

    bundle_id = f"bundle-{uuid4().hex}"
    bundle = _bundle_payload(normalized_base, bundle_id, normalized_bundle_name, connector_name)
    bundle_json = json.dumps(bundle, indent=2, ensure_ascii=False)
    bundle_size_bytes = len(bundle_json.encode("utf-8"))
    if connector is not None and bundle_size_bytes > int(connector.get("max_bundle_bytes", DEFAULT_MAX_BUNDLE_BYTES)):
        return OperationResult(
            action="create",
            success=False,
            message=f"Bundle size exceeds connector budget for {connector_name}.",
            path=str(_connectors_path(normalized_base)),
        )

    local_bundle_path = _export_bundles_dir(normalized_base) / f"{bundle_id}.json"
    _ensure_parent(local_bundle_path)
    local_bundle_path.write_text(bundle_json, encoding="utf-8")

    destination_path = ""
    status = "staged"
    receipt_status = "not_requested"
    if connector is not None:
        target_root = Path(str(connector.get("target", ""))).expanduser().resolve(strict=False)
        scope_paths = _normalize_scope_paths(
            [str(item) for item in connector.get("scope_paths", []) if isinstance(item, str)]
        )
        destination_dir = target_root / scope_paths[0] / "folder_agent_exports"
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination_file = destination_dir / local_bundle_path.name
        shutil.copy2(local_bundle_path, destination_file)
        destination_path = str(destination_file)
        status = "delivered"
        receipt_status = "pending" if bool(connector.get("allow_receipt")) else "not_requested"
        _update_connector_usage(normalized_base, connector_name)

    record = {
        "export_id": bundle_id,
        "bundle_name": normalized_bundle_name,
        "bundle_path": str(local_bundle_path),
        "connector_name": connector_name,
        "bundle_size_bytes": bundle_size_bytes,
        "status": status,
        "receipt_status": receipt_status,
        "destination_path": destination_path,
        "created_at": _timestamp(),
    }
    exports = _load_json_list(_exports_path(normalized_base))
    exports.append(record)
    _save_json_list(_exports_path(normalized_base), exports)
    safe_record_delivery_event_memory(
        normalized_base,
        {
            **record,
            "context": build_legacy_context_summary(
                cwd=str(normalized_base),
                source="external",
                action="export",
                resource_type="interop",
                target=normalized_bundle_name,
                external_connector_name=connector_name,
                bundle_name=normalized_bundle_name,
            ),
        },
    )
    return OperationResult(
        action="create",
        success=True,
        message=f"Exported workspace bundle {normalized_bundle_name}.",
        changed=True,
        path=str(local_bundle_path),
        metadata={"export": record, "bundle": bundle},
    )


def import_external_bundle(base: Path, bundle_path: str, *, connector_name: str = "") -> OperationResult:
    normalized_base = resolve_base(str(base))
    source_path = Path(bundle_path).expanduser().resolve(strict=False)
    if not source_path.exists() or not source_path.is_file():
        return OperationResult(
            action="create",
            success=False,
            message=f"External bundle not found: {bundle_path}",
            path=str(source_path),
        )
    connector: Optional[Dict[str, object]] = None
    if connector_name:
        connector = _connector_lookup(normalized_base, connector_name)
        if connector is None:
            return OperationResult(
                action="create",
                success=False,
                message=f"External connector not found: {connector_name}",
                path=str(_connectors_path(normalized_base)),
            )
        if not _connector_ready_for(connector, "allow_import"):
            return OperationResult(
                action="create",
                success=False,
                message=_connector_availability_error(connector_name, connector, "allow_import"),
                path=str(_connectors_path(normalized_base)),
            )
        if not _connector_allowed_path(connector, source_path):
            return OperationResult(
                action="create",
                success=False,
                message="External bundle path is outside the connector scope.",
                path=str(source_path),
            )

    bundle_size_bytes = source_path.stat().st_size
    if connector is not None and bundle_size_bytes > int(connector.get("max_bundle_bytes", DEFAULT_MAX_BUNDLE_BYTES)):
        return OperationResult(
            action="create",
            success=False,
            message=f"External bundle exceeds connector budget for {connector_name}.",
            path=str(source_path),
        )
    try:
        bundle = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return OperationResult(
            action="create",
            success=False,
            message="External bundle is not valid JSON.",
            path=str(source_path),
        )
    if not isinstance(bundle, dict):
        return OperationResult(
            action="create",
            success=False,
            message="External bundle payload must be a JSON object.",
            path=str(source_path),
        )

    import_id = f"import-{uuid4().hex}"
    staged_bundle_path = _import_bundles_dir(normalized_base) / f"{import_id}.json"
    _ensure_parent(staged_bundle_path)
    shutil.copy2(source_path, staged_bundle_path)

    contents = bundle.get("contents", {})
    content_payload = contents if isinstance(contents, dict) else {}
    rules_payload = content_payload.get("rules", [])
    record = {
        "import_id": import_id,
        "bundle_name": str(bundle.get("bundle_name", source_path.stem)),
        "source_path": str(source_path),
        "staged_path": str(staged_bundle_path),
        "connector_name": connector_name,
        "status": "review_required",
        "bundle_size_bytes": bundle_size_bytes,
        "created_at": _timestamp(),
        "rule_count": len(rules_payload) if isinstance(rules_payload, list) else 0,
        "has_user_report": isinstance(content_payload.get("user_report"), dict),
        "has_recovery": isinstance(content_payload.get("recovery"), dict),
    }
    imports = _load_json_list(_imports_path(normalized_base))
    imports.append(record)
    _save_json_list(_imports_path(normalized_base), imports)
    safe_record_delivery_event_memory(
        normalized_base,
        {
            **record,
            "context": build_legacy_context_summary(
                cwd=str(normalized_base),
                source="external",
                action="import",
                resource_type="interop",
                target=str(record["bundle_name"]),
                external_connector_name=connector_name,
                bundle_name=str(record["bundle_name"]),
            ),
        },
    )
    if connector_name:
        _update_connector_usage(normalized_base, connector_name)
    return OperationResult(
        action="create",
        success=True,
        message=f"Imported external bundle {record['bundle_name']}.",
        changed=True,
        path=str(staged_bundle_path),
        metadata={"import": record, "bundle": bundle},
    )


def _is_sensitive_metadata_key(key: str) -> bool:
    normalized = key.strip().lower().replace("-", "_")
    if not normalized:
        return False
    if any(term in normalized for term in ("token", "secret", "password", "passwd")):
        return True
    return normalized == "key" or normalized.endswith("_key")


def _redact_metadata_string(value: str) -> str:
    redacted = SENSITIVE_METADATA_PATTERN.sub(r"\1" + SENSITIVE_METADATA_VALUE, value)
    return redacted[:120]


def _summarize_metadata_value(value: Any, *, key: str = "", depth: int = 0) -> Optional[object]:
    if depth > 2:
        return None
    if isinstance(value, str):
        if _is_sensitive_metadata_key(key):
            return SENSITIVE_METADATA_VALUE
        return _redact_metadata_string(value)
    if isinstance(value, (int, float, bool)):
        return value
    if isinstance(value, dict):
        summary: Dict[str, object] = {}
        for child_key, child_value in value.items():
            if not isinstance(child_key, str):
                continue
            summarized = _summarize_metadata_value(child_value, key=child_key, depth=depth + 1)
            if summarized is not None:
                summary[child_key] = summarized
        return summary
    if isinstance(value, list):
        summary_list: List[object] = []
        for item in value[:10]:
            summarized = _summarize_metadata_value(item, key=key, depth=depth + 1)
            if summarized is not None:
                summary_list.append(summarized)
        return summary_list
    return None


def _summarize_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, object]:
    summary: Dict[str, object] = {}
    for key, value in (metadata or {}).items():
        if not isinstance(key, str):
            continue
        summarized = _summarize_metadata_value(value, key=key)
        if summarized is not None:
            summary[key] = summarized
    return summary


def record_external_trigger(
    base: Path,
    *,
    request_id: str,
    source: str,
    connector_name: str = "",
    action: object = None,
    resource_type: object = None,
    target: object = None,
    metadata: Optional[Dict[str, Any]] = None,
    accepted: bool = True,
    context_summary: Optional[Dict[str, object]] = None,
) -> Optional[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    connector = _connector_lookup(normalized_base, connector_name) if connector_name else None
    if connector_name and not _connector_ready_for(connector, "allow_trigger"):
        return None
    record = {
        "event_id": f"event-{uuid4().hex}",
        "request_id": request_id,
        "source": source,
        "connector_name": connector_name,
        "created_at": _timestamp(),
        "accepted": accepted,
        "action": str(action) if action is not None else "",
        "resource_type": str(resource_type) if resource_type is not None else "",
        "target": str(target) if target is not None else "",
        "metadata": _summarize_metadata(metadata),
        "context": normalize_context_summary(
            context_summary
            if isinstance(context_summary, dict)
            else build_legacy_context_summary(
                request_id=request_id,
                source=source,
                action=str(action) if action is not None else "",
                resource_type=str(resource_type) if resource_type is not None else "",
                target=str(target) if target is not None else "",
                external_connector_name=connector_name,
                metadata_keys=sorted(
                    key
                    for key in (metadata or {}).keys()
                    if isinstance(key, str) and key.strip()
                ),
            )
        ),
    }
    _append_jsonl(_events_path(normalized_base), record)
    safe_record_external_trigger_memory(normalized_base, record)
    if connector_name:
        _update_connector_usage(normalized_base, connector_name)
    return record


def record_external_receipt(
    base: Path,
    *,
    request_id: str,
    connector_name: str = "",
    status: str,
    execution: Optional[Dict[str, object]] = None,
    bundle_id: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    context_summary: Optional[Dict[str, object]] = None,
) -> Optional[Dict[str, object]]:
    normalized_base = resolve_base(str(base))
    connector = _connector_lookup(normalized_base, connector_name) if connector_name else None
    if connector_name and not _connector_ready_for(connector, "allow_receipt"):
        return None
    execution_payload = execution if isinstance(execution, dict) else {}
    record = {
        "receipt_id": f"receipt-{uuid4().hex}",
        "request_id": request_id,
        "connector_name": connector_name,
        "status": status,
        "bundle_id": bundle_id,
        "created_at": _timestamp(),
        "execution_status": str(execution_payload.get("status", "")),
        "execution_message": str(execution_payload.get("message", ""))[:200],
        "metadata": _summarize_metadata(metadata),
        "context": normalize_context_summary(
            context_summary
            if isinstance(context_summary, dict)
            else build_legacy_context_summary(
                request_id=request_id,
                source="receipt",
                action="confirm_receipt",
                resource_type="interop",
                target=bundle_id or connector_name,
                receipt_connector_name=connector_name,
                metadata_keys=sorted(
                    key
                    for key in (metadata or {}).keys()
                    if isinstance(key, str) and key.strip()
                ),
            )
        ),
    }
    _append_jsonl(_receipts_path(normalized_base), record)
    safe_record_external_receipt_memory(normalized_base, record)
    if connector_name:
        _update_connector_usage(normalized_base, connector_name)
    if connector is not None and str(connector.get("kind", "")) in DIRECTORY_CONNECTOR_KINDS:
        target_root = Path(str(connector.get("target", ""))).expanduser().resolve(strict=False)
        scope_paths = _normalize_scope_paths(
            [str(item) for item in connector.get("scope_paths", []) if isinstance(item, str)]
        )
        receipt_dir = target_root / scope_paths[0] / "folder_agent_receipts"
        receipt_dir.mkdir(parents=True, exist_ok=True)
        (receipt_dir / f"{record['receipt_id']}.json").write_text(
            json.dumps(record, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    try:
        from .orchestration_runtime import apply_external_receipt_to_orchestration

        apply_external_receipt_to_orchestration(normalized_base, record)
    except OSError:
        pass
    return record


def load_external_runtime_snapshot(base: Path) -> Dict[str, object]:
    normalized_base = resolve_base(str(base))
    connectors = _load_json_list(_connectors_path(normalized_base))
    exports = _load_json_list(_exports_path(normalized_base))
    imports = _load_json_list(_imports_path(normalized_base))
    events = _load_jsonl(_events_path(normalized_base))
    receipts = _load_jsonl(_receipts_path(normalized_base))
    for record in events:
        record["context"] = read_external_interop_context_summary(record)
    for record in receipts:
        record["context"] = read_external_interop_context_summary(record)

    connector_kind_counts: Dict[str, int] = {}
    for connector in connectors:
        kind = str(connector.get("kind", ""))
        connector_kind_counts[kind] = connector_kind_counts.get(kind, 0) + 1

    export_pending_count = sum(
        1
        for record in exports
        if str(record.get("status", "")) == "staged" or str(record.get("receipt_status", "")) == "pending"
    )
    import_review_count = sum(
        1 for record in imports if str(record.get("status", "")) == "review_required"
    )
    failed_receipt_count = sum(
        1 for record in receipts if str(record.get("status", "")) == "failed"
    )
    invalid_connector_count = sum(
        1 for connector in connectors if str(connector.get("status", "")) == "invalid"
    )

    return {
        "base": normalized_base,
        "connectors": connectors,
        "exports": exports,
        "imports": imports,
        "events": events,
        "receipts": receipts,
        "summary": {
            "connector_count": len(connectors),
            "active_connector_count": sum(1 for connector in connectors if connector.get("status") == "active"),
            "invalid_connector_count": invalid_connector_count,
            "export_count": len(exports),
            "export_pending_count": export_pending_count,
            "import_count": len(imports),
            "import_review_count": import_review_count,
            "trigger_count": len(events),
            "rejected_trigger_count": sum(1 for record in events if not bool(record.get("accepted", True))),
            "receipt_count": len(receipts),
            "failed_receipt_count": failed_receipt_count,
            "outbound_pending_count": export_pending_count + failed_receipt_count,
            "inbound_pending_count": import_review_count,
            "pending_handoff_count": export_pending_count + import_review_count + failed_receipt_count + invalid_connector_count,
            "connector_kind_counts": connector_kind_counts,
        },
    }


def build_external_interop_report(base: Path) -> OperationResult:
    snapshot = load_external_runtime_snapshot(base)
    metadata = {
        "interop": {
            "summary": snapshot["summary"],
            "connectors": snapshot["connectors"],
            "exports": snapshot["exports"][-20:],
            "imports": snapshot["imports"][-20:],
            "recent_triggers": snapshot["events"][-20:],
            "recent_receipts": snapshot["receipts"][-20:],
        }
    }
    return OperationResult(
        action="show",
        success=True,
        message="Loaded external interoperability report.",
        changed=False,
        path=str(snapshot["base"]),
        metadata=metadata,
    )
