import json
import shutil
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

MAX_EDIT_FILE_SIZE_BYTES = 1024 * 1024
RUNTIME_DIR_NAME = ".folder_agent_runtime"
TRASH_DIR_NAME = "trash"
JOURNAL_FILE_NAME = "journal.json"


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
    trash_path: str
    deleted_at: str
    undone: bool = False
    restored_at: Optional[str] = None


class JournalError(RuntimeError):
    pass


def resolve_base(base: str) -> Path:
    return Path(base).expanduser().resolve()


def _runtime_dir(base: Path) -> Path:
    return base / RUNTIME_DIR_NAME


def _trash_dir(base: Path) -> Path:
    return _runtime_dir(base) / TRASH_DIR_NAME


def _journal_path(base: Path) -> Path:
    return _runtime_dir(base) / JOURNAL_FILE_NAME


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


def create_folder(base: Path, name: str) -> OperationResult:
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
    return OperationResult(
        action="create",
        success=True,
        message=f"Created: {target}",
        changed=True,
        path=str(target),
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


def _matches_filters(name: str, filters: Dict[str, object]) -> bool:
    if not filters:
        return True

    lowered_name = name.lower()
    name_contains = filters.get("name_contains")
    if name_contains is not None and str(name_contains).lower() not in lowered_name:
        return False

    suffix = filters.get("suffix")
    if suffix is not None:
        normalized_suffix = str(suffix).lower().lstrip(".")
        if not normalized_suffix:
            return False
        if not lowered_name.endswith(f".{normalized_suffix}"):
            return False

    return True


def _validate_filters(filters: Dict[str, object]) -> Optional[str]:
    allowed = {"name_contains", "suffix"}
    unknown = sorted(str(key) for key in filters if str(key) not in allowed)
    if unknown:
        return f"Unsupported filter keys: {', '.join(unknown)}"
    return None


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

    matches = sorted(
        path.name
        for path in base.iterdir()
        if path.is_dir() and path.name != RUNTIME_DIR_NAME and _matches_filters(path.name, filters)
    )
    if not matches:
        return OperationResult(
            action="search",
            success=True,
            message="No matching folders found.",
            path=str(base),
            items=0,
        )

    return OperationResult(
        action="search",
        success=True,
        message=f"Found {len(matches)} matching folder(s).",
        path=str(base),
        folders=matches,
        items=len(matches),
    )


def create_file(base: Path, name: str) -> OperationResult:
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
    return OperationResult(
        action="create",
        success=True,
        message=f"Created file: {target}",
        changed=True,
        path=str(target),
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

    matches = sorted(
        path.name
        for path in base.iterdir()
        if path.is_file() and _matches_filters(path.name, filters)
    )
    if not matches:
        return OperationResult(
            action="search",
            success=True,
            message="No matching files found.",
            path=str(base),
            items=0,
        )

    return OperationResult(
        action="search",
        success=True,
        message=f"Found {len(matches)} matching file(s).",
        path=str(base),
        files=matches,
        items=len(matches),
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
) -> OperationResult:
    target, error = _resolve_target(base, name, "File")
    if error:
        return OperationResult(
            action="edit",
            success=False,
            message=error.message,
            path=error.path,
        )

    normalized_mode = edit_mode.strip().lower()
    if normalized_mode not in {"write", "append", "replace"}:
        return OperationResult(
            action="edit",
            success=False,
            message=f"Unsupported edit mode: {edit_mode}",
            path=str(target),
        )

    if target.exists() and target.is_dir():
        return OperationResult(
            action="edit",
            success=False,
            message=f"Cannot edit a directory target as a file: {target}",
            path=str(target),
        )

    if normalized_mode == "replace" and not target.exists():
        return OperationResult(
            action="edit",
            success=False,
            message=f"Replace requires an existing file: {target}",
            path=str(target),
        )

    if target.exists():
        try:
            size = target.stat().st_size
        except OSError as exc:
            return OperationResult(
                action="edit",
                success=False,
                message=f"Failed to inspect file before editing: {exc}",
                path=str(target),
            )
        if size > MAX_EDIT_FILE_SIZE_BYTES:
            return OperationResult(
                action="edit",
                success=False,
                message=(
                    f"Refusing to edit files larger than {MAX_EDIT_FILE_SIZE_BYTES} byte(s): "
                    f"{target}"
                ),
                path=str(target),
                items=size,
            )
        try:
            existing_bytes = target.read_bytes()
        except OSError as exc:
            return OperationResult(
                action="edit",
                success=False,
                message=f"Failed to read file before editing: {exc}",
                path=str(target),
            )
        if b"\x00" in existing_bytes:
            return OperationResult(
                action="edit",
                success=False,
                message=f"Refusing to edit binary file content: {target}",
                path=str(target),
                items=len(existing_bytes),
            )
        try:
            existing_bytes.decode("utf-8")
        except UnicodeDecodeError:
            return OperationResult(
                action="edit",
                success=False,
                message=f"Refusing to edit non-UTF-8 file content: {target}",
                path=str(target),
                items=len(existing_bytes),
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
        entries = _load_journal(base)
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
    entries.append(
        JournalEntry(
            task_id=task_id,
            action="delete",
            resource_type=resource_type,
            source_path=str(target),
            trash_path=str(trash_path),
            deleted_at=_timestamp(),
        )
    )
    try:
        _save_journal(base, entries)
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


def undo_last_task(base: Path) -> OperationResult:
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
    restored_pairs: List[tuple[Path, Path]] = []

    for entry in task_entries:
        source_path = Path(entry.source_path)
        trash_path = Path(entry.trash_path)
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
        entry.restored_at = _timestamp()
        restored_pairs.append((source_path, trash_path))

    try:
        _save_journal(base, entries)
    except JournalError as exc:
        for entry in task_entries:
            entry.undone = False
            entry.restored_at = None
        rollback_failed = False
        rollback_path = None
        for source_path, trash_path in reversed(restored_pairs):
            try:
                shutil.move(str(source_path), str(trash_path))
                rollback_path = trash_path
            except OSError:
                rollback_failed = True
                rollback_path = source_path
                break
        if not rollback_failed:
            try:
                _save_journal(base, entries)
            except JournalError:
                pass
            return OperationResult(
                action="undo",
                success=False,
                message=f"{exc} Undo was rolled back and the target remains in trash.",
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
    return OperationResult(
        action="undo",
        success=True,
        message=(
            f"Restored {len(restored_names)} item(s) from trash: "
            + ", ".join(restored_names)
        ),
        changed=True,
        path=str(base),
        task_id=latest_task_id,
        items=len(restored_names),
        metadata={
            "restored": True,
            "restored_names": restored_names,
        },
    )


def rename_folder(base: Path, old_name: str, new_name: str) -> OperationResult:
    old_path, error = _resolve_target(base, old_name, "Folder")
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid source folder name: {error.message}",
            path=error.path,
        )

    new_path, error = _resolve_target(base, new_name, "Folder")
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid target folder name: {error.message}",
            path=error.path,
        )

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

    old_path.rename(new_path)
    return OperationResult(
        action="rename",
        success=True,
        message=f"Renamed: {old_path.name} -> {new_path.name}",
        changed=True,
        path=str(new_path),
    )


def rename_file(base: Path, old_name: str, new_name: str) -> OperationResult:
    old_path, error = _resolve_target(base, old_name, "File")
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid source file name: {error.message}",
            path=error.path,
        )

    new_path, error = _resolve_target(base, new_name, "File")
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid target file name: {error.message}",
            path=error.path,
        )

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

    old_path.rename(new_path)
    return OperationResult(
        action="rename",
        success=True,
        message=f"Renamed file: {old_path.name} -> {new_path.name}",
        changed=True,
        path=str(new_path),
    )


def copy_folder(base: Path, source_name: str, target_name: str) -> OperationResult:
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

    shutil.copytree(source_path, target_path)
    return OperationResult(
        action="copy",
        success=True,
        message=f"Copied folder: {source_path.name} -> {target_path.name}",
        changed=True,
        path=str(target_path),
    )


def move_folder(base: Path, source_name: str, target_name: str) -> OperationResult:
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

    shutil.move(str(source_path), str(target_path))
    return OperationResult(
        action="move",
        success=True,
        message=f"Moved folder: {source_path.name} -> {target_path.name}",
        changed=True,
        path=str(target_path),
    )


def move_folder_to_folder(base: Path, source_name: str, destination_name: str) -> OperationResult:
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

    shutil.move(str(source_path), str(target_path))
    return OperationResult(
        action="move",
        success=True,
        message=f"Moved folder: {source_path.name} -> {destination_path.name}/{source_path.name}",
        changed=True,
        path=str(target_path),
    )


def copy_file(base: Path, source_name: str, target_name: str) -> OperationResult:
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

    shutil.copy2(source_path, target_path)
    return OperationResult(
        action="copy",
        success=True,
        message=f"Copied file: {source_path.name} -> {target_path.name}",
        changed=True,
        path=str(target_path),
    )


def move_file(base: Path, source_name: str, target_name: str) -> OperationResult:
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

    shutil.move(str(source_path), str(target_path))
    return OperationResult(
        action="move",
        success=True,
        message=f"Moved file: {source_path.name} -> {target_path.name}",
        changed=True,
        path=str(target_path),
    )


def move_file_to_folder(base: Path, source_name: str, destination_name: str) -> OperationResult:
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

    shutil.move(str(source_path), str(target_path))
    return OperationResult(
        action="move",
        success=True,
        message=f"Moved file: {source_path.name} -> {destination_path.name}/{source_path.name}",
        changed=True,
        path=str(target_path),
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
