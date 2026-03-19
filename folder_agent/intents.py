import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


SUPPORTED_ACTIONS = (
    "list",
    "show",
    "create",
    "rename",
    "delete",
    "copy",
    "move",
    "search",
    "edit",
    "undo",
    "batch",
    "flow",
)
SUPPORTED_RESOURCE_TYPES = ("folder", "file", "task")
SUPPORTED_FILTER_KEYS = ("name_contains", "suffix")
SUPPORTED_EDIT_MODES = ("write", "append", "replace")
SUPPORTED_BATCH_ACTIONS = ("delete", "move")
SUPPORTED_FLOW_TYPES = ("search_then_move", "search_then_delete")
RESOURCE_PATTERN = r"(?:folder|directory|file)"
RESOURCE_GROUP_PATTERN = r"(?:folders?|directories?|files?)"


@dataclass(frozen=True)
class AgentIntent:
    action: str
    resource_type: str = "folder"
    target: Optional[str] = None
    new_target: Optional[str] = None
    filters: Dict[str, str] = field(default_factory=dict)
    flow_type: Optional[str] = None
    batch_action: Optional[str] = None
    batch_targets: List[str] = field(default_factory=list)
    content: Optional[str] = None
    edit_mode: Optional[str] = None
    confidence: float = 0.0
    reason: str = ""


def _strip_quotes(value: str) -> str:
    return value.strip().strip("'").strip('"').strip()


def _strip_wrapping_quotes(value: str) -> str:
    cleaned = value.strip()
    if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}:
        return cleaned[1:-1]
    return cleaned


def _detect_resource_type(normalized: str, fallback: str = "folder") -> str:
    lowered = normalized.lower()
    if any(token in lowered for token in (" file ", " files ", "file ", "files ")):
        return "file"
    if any(token in lowered for token in (" folder ", " folders ", "directory", "directories")):
        return "folder"
    return fallback


def _resource_type_from_token(token: str, fallback: str = "folder") -> str:
    lowered = token.strip().lower()
    if lowered.startswith("file"):
        return "file"
    if lowered.startswith("folder") or lowered.startswith("director"):
        return "folder"
    return fallback


def _looks_like_file_name(value: str) -> bool:
    cleaned = _strip_quotes(value)
    if not cleaned or cleaned.endswith("."):
        return False
    return bool(re.search(r"\.[A-Za-z0-9]{1,10}$", cleaned))


def _infer_transfer_resource_type(
    normalized: str, source: str, target: str
) -> str:
    explicit = _detect_resource_type(normalized, fallback="")
    if explicit:
        return explicit
    if _looks_like_file_name(source) or _looks_like_file_name(target):
        return "file"
    return "folder"


def _normalize_suffix(value: str) -> str:
    cleaned = _strip_quotes(value).strip()
    if cleaned.startswith("."):
        cleaned = cleaned[1:]
    return cleaned.lower()


def _build_search_intent(
    resource_type: str,
    filters: Dict[str, str],
    reason: str,
    confidence: float = 0.88,
) -> AgentIntent:
    target = filters.get("name_contains") or filters.get("suffix")
    return AgentIntent(
        action="search",
        resource_type=resource_type,
        target=target,
        filters=filters,
        confidence=confidence,
        reason=reason,
    )


def _build_edit_intent(
    target: str,
    content: str,
    edit_mode: str,
    reason: str,
    confidence: float = 0.9,
) -> AgentIntent:
    return AgentIntent(
        action="edit",
        resource_type="file",
        target=target,
        content=content,
        edit_mode=edit_mode,
        confidence=confidence,
        reason=reason,
    )


def _is_wrapped_in_matching_quotes(value: str) -> bool:
    cleaned = value.strip()
    return len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"'}


def _split_target_names(raw: str, resource_type: str) -> List[str]:
    raw_parts: List[str] = []
    current: List[str] = []
    quote_char = ""

    for char in raw:
        if char in {"'", '"'}:
            if quote_char == char:
                quote_char = ""
            elif not quote_char:
                quote_char = char
            current.append(char)
            continue

        if char == "," and not quote_char:
            candidate = "".join(current).strip()
            if candidate:
                raw_parts.append(candidate)
            current = []
            continue

        current.append(char)

    candidate = "".join(current).strip()
    if candidate:
        raw_parts.append(candidate)

    parts: List[str] = []
    for raw_part in raw_parts:
        if _is_wrapped_in_matching_quotes(raw_part):
            parts.append(_strip_quotes(raw_part))
            continue
        if "'" in raw_part or '"' in raw_part:
            parts.append(_strip_quotes(raw_part))
            continue

        and_parts = [part.strip() for part in re.split(r"\s+and\s+", raw_part, flags=re.IGNORECASE) if part.strip()]
        if len(and_parts) > 1:
            if resource_type == "file" and all(_looks_like_file_name(part) for part in and_parts):
                parts.extend(_strip_quotes(part) for part in and_parts)
                continue
            if resource_type == "folder":
                parts.extend(_strip_quotes(part) for part in and_parts)
                continue

        parts.append(_strip_quotes(raw_part))
    return parts


def _build_batch_intent(
    resource_type: str,
    batch_action: str,
    batch_targets: List[str],
    filters: Dict[str, str],
    destination: Optional[str],
    reason: str,
    confidence: float = 0.9,
) -> AgentIntent:
    normalized_destination = _strip_quotes(destination or "")
    return AgentIntent(
        action="batch",
        resource_type=resource_type,
        target=batch_targets[0] if batch_targets else None,
        new_target=normalized_destination or None,
        filters=filters,
        flow_type=None,
        batch_action=batch_action,
        batch_targets=batch_targets,
        content=None,
        edit_mode=None,
        confidence=confidence,
        reason=reason,
    )


def _search_filters_from_text(text: str) -> Optional[tuple[str, Dict[str, str]]]:
    normalized = " ".join(text.split())

    filter_suffix_match = re.search(
        rf"filter\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+by\s+suffix\s+(?P<suffix>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if filter_suffix_match:
        return (
            _resource_type_from_token(filter_suffix_match.group("resource")),
            {"suffix": _normalize_suffix(filter_suffix_match.group("suffix"))},
        )

    filter_name_match = re.search(
        rf"filter\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+by\s+name\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if filter_name_match:
        return (
            _resource_type_from_token(filter_name_match.group("resource")),
            {"name_contains": _strip_quotes(filter_name_match.group("term"))},
        )

    search_named_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+named\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_named_match:
        return (
            _resource_type_from_token(search_named_match.group("resource")),
            {"name_contains": _strip_quotes(search_named_match.group("term"))},
        )

    search_with_name_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+with\s+"
        r"(?P<term>.+?)\s+in\s+the\s+name",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_with_name_match:
        return (
            _resource_type_from_token(search_with_name_match.group("resource")),
            {"name_contains": _strip_quotes(search_with_name_match.group("term"))},
        )

    search_with_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+with\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_with_match:
        resource_type = _resource_type_from_token(search_with_match.group("resource"))
        term = _strip_quotes(search_with_match.group("term"))
        filters = {"name_contains": term}
        if resource_type == "file" and term.startswith(".") and " " not in term:
            filters = {"suffix": _normalize_suffix(term)}
        return resource_type, filters

    return None


def _build_flow_intent(
    flow_type: str,
    resource_type: str,
    filters: Dict[str, str],
    destination: Optional[str],
    reason: str,
    confidence: float = 0.9,
) -> AgentIntent:
    normalized_destination = _strip_quotes(destination or "")
    target = filters.get("name_contains") or filters.get("suffix")
    batch_action = "move" if flow_type == "search_then_move" else "delete"
    return AgentIntent(
        action="flow",
        resource_type=resource_type,
        target=target,
        new_target=normalized_destination or None,
        filters=filters,
        flow_type=flow_type,
        batch_action=batch_action,
        batch_targets=[],
        content=None,
        edit_mode=None,
        confidence=confidence,
        reason=reason,
    )


def infer_intent(text: str) -> AgentIntent:
    normalized = " ".join(text.split())
    lowered = normalized.lower()

    flow_match = re.search(
        r"(?P<search_clause>(?:search|find|filter)\s+.+?)\s+"
        r"(?:then|and)\s+"
        r"(?P<flow_action>move|delete|remove)"
        r"(?:\s+them)?"
        r"(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if flow_match:
        search_match = _search_filters_from_text(flow_match.group("search_clause"))
        if search_match is not None:
            resource_type, filters = search_match
            normalized_flow_action = flow_match.group("flow_action").lower()
            flow_type = (
                "search_then_move"
                if normalized_flow_action == "move"
                else "search_then_delete"
            )
            return _build_flow_intent(
                flow_type=flow_type,
                resource_type=resource_type,
                filters=filters,
                destination=flow_match.group("destination"),
                reason="Matched a two-step search-driven flow request.",
                confidence=0.91,
            )

    batch_by_suffix_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
        r"by\s+suffix\s+(?P<suffix>.+?)(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_by_suffix_match:
        return _build_batch_intent(
            resource_type=_resource_type_from_token(batch_by_suffix_match.group("resource")),
            batch_action=batch_by_suffix_match.group("batch_action").lower(),
            batch_targets=[],
            filters={"suffix": _normalize_suffix(batch_by_suffix_match.group("suffix"))},
            destination=_strip_quotes(batch_by_suffix_match.group("destination") or ""),
            reason="Matched a batch request with suffix materialization.",
            confidence=0.9,
        )

    batch_by_name_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
        r"by\s+name\s+(?P<term>.+?)(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_by_name_match:
        return _build_batch_intent(
            resource_type=_resource_type_from_token(batch_by_name_match.group("resource")),
            batch_action=batch_by_name_match.group("batch_action").lower(),
            batch_targets=[],
            filters={"name_contains": _strip_quotes(batch_by_name_match.group("term"))},
            destination=_strip_quotes(batch_by_name_match.group("destination") or ""),
            reason="Matched a batch request with name-based materialization.",
            confidence=0.89,
        )

    batch_named_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
        r"named\s+(?P<term>.+?)(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_named_match:
        return _build_batch_intent(
            resource_type=_resource_type_from_token(batch_named_match.group("resource")),
            batch_action=batch_named_match.group("batch_action").lower(),
            batch_targets=[],
            filters={"name_contains": _strip_quotes(batch_named_match.group("term"))},
            destination=_strip_quotes(batch_named_match.group("destination") or ""),
            reason="Matched a batch request with named materialization.",
            confidence=0.89,
        )

    batch_with_name_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
        r"with\s+(?P<term>.+?)\s+in\s+the\s+name(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_with_name_match:
        return _build_batch_intent(
            resource_type=_resource_type_from_token(batch_with_name_match.group("resource")),
            batch_action=batch_with_name_match.group("batch_action").lower(),
            batch_targets=[],
            filters={"name_contains": _strip_quotes(batch_with_name_match.group("term"))},
            destination=_strip_quotes(batch_with_name_match.group("destination") or ""),
            reason="Matched a batch request with contains-name materialization.",
            confidence=0.89,
        )

    batch_with_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
        r"with\s+(?P<term>.+?)(?:\s+to\s+(?P<destination>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_with_match:
        resource_type = _resource_type_from_token(batch_with_match.group("resource"))
        term = _strip_quotes(batch_with_match.group("term"))
        filters = {"name_contains": term}
        if resource_type == "file" and term.startswith(".") and " " not in term:
            filters = {"suffix": _normalize_suffix(term)}
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action=batch_with_match.group("batch_action").lower(),
            batch_targets=[],
            filters=filters,
            destination=_strip_quotes(batch_with_match.group("destination") or ""),
            reason="Matched a batch request with filter materialization.",
            confidence=0.88,
        )

    batch_explicit_move_match = re.search(
        rf"batch\s+move\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<targets>.+?)\s+to\s+(?P<destination>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_move_match:
        resource_type = _resource_type_from_token(batch_explicit_move_match.group("resource"))
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="move",
            batch_targets=_split_target_names(
                batch_explicit_move_match.group("targets"),
                resource_type,
            ),
            filters={},
            destination=_strip_quotes(batch_explicit_move_match.group("destination")),
            reason="Matched an explicit batch move request.",
            confidence=0.91,
        )

    batch_explicit_delete_match = re.search(
        rf"batch\s+delete\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<targets>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_delete_match:
        resource_type = _resource_type_from_token(batch_explicit_delete_match.group("resource"))
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="delete",
            batch_targets=_split_target_names(
                batch_explicit_delete_match.group("targets"),
                resource_type,
            ),
            filters={},
            destination=None,
            reason="Matched an explicit batch delete request.",
            confidence=0.91,
        )

    write_match = re.search(
        r'write\s+(?P<content>"[^"]*"|\'[^\']*\'|.+)\s+to\s+(?:file\s+)?(?P<target>.+)',
        normalized,
        flags=re.IGNORECASE,
    )
    if write_match:
        return _build_edit_intent(
            target=_strip_quotes(write_match.group("target")),
            content=_strip_wrapping_quotes(write_match.group("content")),
            edit_mode="write",
            reason="Matched a write-to-file request.",
            confidence=0.92,
        )

    append_match = re.search(
        r'append\s+(?P<content>"[^"]*"|\'[^\']*\'|.+)\s+to\s+(?:file\s+)?(?P<target>.+)',
        normalized,
        flags=re.IGNORECASE,
    )
    if append_match:
        return _build_edit_intent(
            target=_strip_quotes(append_match.group("target")),
            content=_strip_wrapping_quotes(append_match.group("content")),
            edit_mode="append",
            reason="Matched an append-to-file request.",
            confidence=0.92,
        )

    replace_or_update_match = re.search(
        r'(?:replace|update)\s+(?:file\s+)?(?P<target>.+?)\s+with\s+'
        r'(?P<content>"[^"]*"|\'[^\']*\'|.+)',
        normalized,
        flags=re.IGNORECASE,
    )
    if replace_or_update_match:
        return _build_edit_intent(
            target=_strip_quotes(replace_or_update_match.group("target")),
            content=_strip_wrapping_quotes(replace_or_update_match.group("content")),
            edit_mode="replace",
            reason="Matched a replace-file-content request.",
            confidence=0.92,
        )

    undo_match = re.search(
        r"undo\s+(?:the\s+)?last\s+(?:task|action)",
        normalized,
        flags=re.IGNORECASE,
    )
    if undo_match:
        return AgentIntent(
            action="undo",
            resource_type="task",
            target="last",
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.9,
            reason="Matched an undo-last-task request.",
        )

    filter_suffix_match = re.search(
        rf"filter\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+by\s+suffix\s+(?P<suffix>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if filter_suffix_match:
        return _build_search_intent(
            resource_type=_resource_type_from_token(filter_suffix_match.group("resource")),
            filters={"suffix": _normalize_suffix(filter_suffix_match.group("suffix"))},
            reason="Matched a suffix-based filter request.",
            confidence=0.9,
        )

    filter_name_match = re.search(
        rf"filter\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+by\s+name\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if filter_name_match:
        return _build_search_intent(
            resource_type=_resource_type_from_token(filter_name_match.group("resource")),
            filters={"name_contains": _strip_quotes(filter_name_match.group("term"))},
            reason="Matched a name-based filter request.",
            confidence=0.89,
        )

    search_named_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+named\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_named_match:
        return _build_search_intent(
            resource_type=_resource_type_from_token(search_named_match.group("resource")),
            filters={"name_contains": _strip_quotes(search_named_match.group("term"))},
            reason="Matched a search request by name.",
            confidence=0.89,
        )

    search_with_name_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+with\s+"
        r"(?P<term>.+?)\s+in\s+the\s+name",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_with_name_match:
        return _build_search_intent(
            resource_type=_resource_type_from_token(search_with_name_match.group("resource")),
            filters={"name_contains": _strip_quotes(search_with_name_match.group("term"))},
            reason="Matched a contains-name search request.",
            confidence=0.89,
        )

    search_with_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+with\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_with_match:
        resource_type = _resource_type_from_token(search_with_match.group("resource"))
        term = _strip_quotes(search_with_match.group("term"))
        filters = {"name_contains": term}
        if resource_type == "file" and term.startswith(".") and " " not in term:
            filters = {"suffix": _normalize_suffix(term)}
        return _build_search_intent(
            resource_type=resource_type,
            filters=filters,
            reason="Matched a search request with filter conditions.",
            confidence=0.88,
        )

    copy_or_move_match = re.search(
        rf"(?P<action>copy|move)\s+(?:(?:the|a)\s+)?(?:{RESOURCE_PATTERN}\s+)?"
        r"(?P<source>.+?)\s+to\s+(?P<target>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if copy_or_move_match:
        action = copy_or_move_match.group("action").lower()
        source_name = _strip_quotes(copy_or_move_match.group("source"))
        target_name = _strip_quotes(copy_or_move_match.group("target"))
        return AgentIntent(
            action=action,
            resource_type=_infer_transfer_resource_type(
                normalized,
                source_name,
                target_name,
            ),
            target=source_name,
            new_target=target_name,
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.92,
            reason=f"Matched a {action} request with source and target names.",
        )

    rename_match = re.search(
        rf"(?:rename|change)\s+(?:(?:the|a)\s+)?(?:{RESOURCE_PATTERN}\s+)?"
        r"(?P<old>.+?)\s+(?:to|as)\s+(?P<new>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if rename_match:
        return AgentIntent(
            action="rename",
            resource_type=_detect_resource_type(normalized),
            target=_strip_quotes(rename_match.group("old")),
            new_target=_strip_quotes(rename_match.group("new")),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.93,
            reason="Matched a rename request with old and new targets.",
        )

    create_match = re.search(
        rf"(?:create|make|add)\s+(?:a\s+)?(?:new\s+)?(?:{RESOURCE_PATTERN}\s+)?"
        r"(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if create_match:
        return AgentIntent(
            action="create",
            resource_type=_detect_resource_type(normalized),
            target=_strip_quotes(create_match.group("name")),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.9,
            reason="Matched a create request.",
        )

    delete_match = re.search(
        rf"(?:delete|remove)\s+(?:(?:the|a)\s+)?(?:{RESOURCE_PATTERN}\s+)?"
        r"(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if delete_match:
        return AgentIntent(
            action="delete",
            resource_type=_detect_resource_type(normalized),
            target=_strip_quotes(delete_match.group("name")),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.9,
            reason="Matched a delete request.",
        )

    show_match = re.search(
        rf"(?:show|inspect|details?\s+(?:for\s+)?)\s+(?:(?:the|a)\s+)?"
        rf"(?:{RESOURCE_PATTERN}\s+)?(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_match:
        return AgentIntent(
            action="show",
            resource_type=_detect_resource_type(normalized),
            target=_strip_quotes(show_match.group("name")),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.86,
            reason="Matched a show request.",
        )

    if any(keyword in lowered for keyword in ("list", "show folders", "show files", "what folders", "what files")):
        return AgentIntent(
            action="list",
            resource_type=_detect_resource_type(normalized),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.82,
            reason="Matched a listing request.",
        )

    return AgentIntent(
        action="unknown",
        resource_type=_detect_resource_type(normalized),
        filters={},
        content=None,
        edit_mode=None,
        confidence=0.0,
        reason=(
            "Could not map the request to a supported action. "
            f"Supported actions: {', '.join(SUPPORTED_ACTIONS)}."
        ),
    )
