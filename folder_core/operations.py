from dataclasses import dataclass, field
from pathlib import Path
import shutil
from typing import List, Optional


@dataclass(frozen=True)
class OperationResult:
    action: str
    success: bool
    message: str
    changed: bool = False
    path: Optional[str] = None
    folders: List[str] = field(default_factory=list)
    items: Optional[int] = None


def resolve_base(base: str) -> Path:
    return Path(base).expanduser().resolve()


def _validate_folder_name(name: str) -> Optional[str]:
    cleaned = name.strip()
    if not cleaned:
        return "Folder name cannot be empty."
    if cleaned in {".", ".."}:
        return "Folder name must stay within the base directory."
    if Path(cleaned).is_absolute() or "/" in cleaned or "\\" in cleaned:
        return "Folder name must be a single directory name, not a path."
    return None


def _resolve_target(base: Path, name: str) -> tuple[Optional[Path], Optional[OperationResult]]:
    error = _validate_folder_name(name)
    if error:
        return None, OperationResult(
            action="validate",
            success=False,
            message=error,
            path=str(base),
        )
    return base / name.strip(), None


def create_folder(base: Path, name: str) -> OperationResult:
    target, error = _resolve_target(base, name)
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

    folders = sorted(path.name for path in base.iterdir() if path.is_dir())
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


def show_folder(base: Path, name: str) -> OperationResult:
    target, error = _resolve_target(base, name)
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


def rename_folder(base: Path, old_name: str, new_name: str) -> OperationResult:
    old_path, error = _resolve_target(base, old_name)
    if error:
        return OperationResult(
            action="rename",
            success=False,
            message=f"Invalid source folder name: {error.message}",
            path=error.path,
        )

    new_path, error = _resolve_target(base, new_name)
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


def delete_folder(base: Path, name: str, force: bool) -> OperationResult:
    target, error = _resolve_target(base, name)
    if error:
        return OperationResult(
            action="delete",
            success=False,
            message=error.message,
            path=error.path,
        )

    if not target.exists() or not target.is_dir():
        return OperationResult(
            action="delete",
            success=False,
            message=f"Folder not found: {target}",
            path=str(target),
        )

    if force:
        shutil.rmtree(target)
        return OperationResult(
            action="delete",
            success=True,
            message=f"Deleted recursively: {target}",
            changed=True,
            path=str(target),
        )

    try:
        target.rmdir()
    except OSError:
        return OperationResult(
            action="delete",
            success=False,
            message="Folder is not empty. Re-run with --force to delete it.",
            path=str(target),
        )

    return OperationResult(
        action="delete",
        success=True,
        message=f"Deleted empty folder: {target}",
        changed=True,
        path=str(target),
    )
