import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional


SUPPORTED_ACTIONS = (
    "list",
    "show",
    "create",
    "apply",
    "retry",
    "compensate",
    "confirm",
    "rename",
    "delete",
    "copy",
    "move",
    "search",
    "edit",
    "undo",
    "redo",
    "replay",
    "batch",
    "flow",
)
SUPPORTED_RESOURCE_TYPES = ("folder", "file", "task", "diagnostic", "rule", "template", "orchestration")
SUPPORTED_FILTER_KEYS = (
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
)
SUPPORTED_EDIT_MODES = ("write", "append", "replace")
SUPPORTED_BATCH_ACTIONS = ("create", "delete", "move", "copy", "rename", "edit")
SUPPORTED_FLOW_TYPES = (
    "search_then_move",
    "search_then_delete",
    "search_then_copy",
    "search_then_rename",
    "search_then_edit",
    "search_then_edit_replace",
    "search_then_edit_write",
)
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
    rename_template: Optional[str] = None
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


def _split_batch_rename_clause(raw: str) -> Optional[tuple[str, str]]:
    lowered = raw.lower()
    quote_char = ""

    for index, char in enumerate(raw):
        if char in {"'", '"'}:
            if quote_char == char:
                quote_char = ""
            elif not quote_char:
                quote_char = char
            continue

        if quote_char:
            continue

        for marker in (" with template ", " using template "):
            if lowered.startswith(marker, index):
                targets = raw[:index].strip()
                template = raw[index + len(marker):].strip()
                if targets and template:
                    return targets, template
                return None

    return None


def _split_batch_append_clause(raw: str) -> Optional[tuple[str, str, str]]:
    lowered = raw.lower()
    quote_char = ""
    split_index: Optional[int] = None
    split_marker = ""

    for index, char in enumerate(raw):
        if char in {"'", '"'}:
            if quote_char == char:
                quote_char = ""
            elif not quote_char:
                quote_char = char
            continue

        if quote_char:
            continue

        for marker in (" to files ", " to file "):
            if lowered.startswith(marker, index):
                split_index = index
                split_marker = marker

    if split_index is None:
        return None

    content = raw[:split_index].strip()
    target_clause = raw[split_index + len(split_marker):].strip()
    if not content or not target_clause:
        return None

    resource = "files" if "files" in split_marker else "file"
    return content, resource, target_clause


def _split_batch_write_clause(raw: str) -> Optional[tuple[str, str, str]]:
    return _split_batch_append_clause(raw)


def _split_batch_replace_clause(raw: str) -> Optional[tuple[str, str]]:
    lowered = raw.lower()
    quote_char = ""

    for index, char in enumerate(raw):
        if char in {"'", '"'}:
            if quote_char == char:
                quote_char = ""
            elif not quote_char:
                quote_char = char
            continue

        if quote_char:
            continue

        marker = " with "
        if lowered.startswith(marker, index):
            targets = raw[:index].strip()
            content = raw[index + len(marker):].strip()
            if targets and content:
                return targets, content
            return None

    return None


def _build_batch_intent(
    resource_type: str,
    batch_action: str,
    batch_targets: List[str],
    filters: Dict[str, str],
    destination: Optional[str],
    rename_template: Optional[str],
    content: Optional[str],
    edit_mode: Optional[str],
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
        rename_template=_strip_quotes(rename_template or "") or None,
        content=content,
        edit_mode=edit_mode,
        confidence=confidence,
        reason=reason,
    )


def _extract_filters_from_clause(
    clause: str,
    *,
    resource_type: str,
) -> Dict[str, str]:
    normalized = " ".join(clause.split())
    filters: Dict[str, str] = {}

    suffix_match = re.search(
        r"(?:suffix|extension)\s+(?P<suffix>\.[^\s]+|[A-Za-z0-9]+)(?:\s|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if suffix_match:
        filters["suffix"] = _normalize_suffix(suffix_match.group("suffix"))

    name_equals_match = re.search(
        r"(?:named\s+exactly|name\s+equals)\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if name_equals_match:
        filters["name_equals"] = _strip_quotes(name_equals_match.group("term"))

    name_prefix_match = re.search(
        r"(?:name\s+(?:starts\s+with|prefix)\s+)(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if name_prefix_match:
        filters["name_prefix"] = _strip_quotes(name_prefix_match.group("term"))

    name_contains_match = re.search(
        r"(?P<term>.+?)\s+in\s+the\s+name(?:\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if name_contains_match:
        filters["name_contains"] = _strip_quotes(name_contains_match.group("term"))

    name_glob_match = re.search(
        r"name\s+glob\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if name_glob_match:
        filters["name_glob"] = _strip_quotes(name_glob_match.group("term"))

    name_regex_match = re.search(
        r"name\s+regex\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if name_regex_match:
        filters["name_regex"] = _strip_quotes(name_regex_match.group("term"))

    path_contains_match = re.search(
        r"path\s+contains\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if path_contains_match:
        filters["path_contains"] = _strip_quotes(path_contains_match.group("term"))

    path_glob_match = re.search(
        r"path\s+glob\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if path_glob_match:
        filters["path_glob"] = _strip_quotes(path_glob_match.group("term"))

    path_regex_match = re.search(
        r"path\s+regex\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if path_regex_match:
        filters["path_regex"] = _strip_quotes(path_regex_match.group("term"))

    content_contains_match = re.search(
        r"content\s+contains\s+(?P<term>.+?)(?:\s+and\s+|$)",
        normalized,
        flags=re.IGNORECASE,
    )
    if content_contains_match:
        filters["content_contains"] = _strip_quotes(content_contains_match.group("term"))

    min_size_match = re.search(
        r"(?:larger\s+than|over|size\s+over|size\s+greater\s+than)\s+(?P<size>\d+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if min_size_match:
        filters["min_size_bytes"] = min_size_match.group("size")

    max_size_match = re.search(
        r"(?:smaller\s+than|under|size\s+under|size\s+less\s+than)\s+(?P<size>\d+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if max_size_match:
        filters["max_size_bytes"] = max_size_match.group("size")

    modified_after_match = re.search(
        r"modified\s+after\s+(?P<value>\d{4}-\d{2}-\d{2}(?:[T ][^ ]+)?)",
        normalized,
        flags=re.IGNORECASE,
    )
    if modified_after_match:
        filters["modified_after"] = modified_after_match.group("value").replace(" ", "T")

    modified_before_match = re.search(
        r"modified\s+before\s+(?P<value>\d{4}-\d{2}-\d{2}(?:[T ][^ ]+)?)",
        normalized,
        flags=re.IGNORECASE,
    )
    if modified_before_match:
        filters["modified_before"] = modified_before_match.group("value").replace(" ", "T")

    modified_within_days_match = re.search(
        r"modified\s+within\s+(?P<value>\d+)\s+days?",
        normalized,
        flags=re.IGNORECASE,
    )
    if modified_within_days_match:
        filters["modified_within_days"] = modified_within_days_match.group("value")

    depth_lte_match = re.search(
        r"(?:within|depth\s*(?:<=|at\s+most))\s+(?P<value>\d+)\s+(?:levels?|deep)?",
        normalized,
        flags=re.IGNORECASE,
    )
    if depth_lte_match:
        filters["depth_lte"] = depth_lte_match.group("value")

    depth_gte_match = re.search(
        r"(?:depth\s*(?:>=|at\s+least))\s+(?P<value>\d+)\s+(?:levels?|deep)?",
        normalized,
        flags=re.IGNORECASE,
    )
    if depth_gte_match:
        filters["depth_gte"] = depth_gte_match.group("value")

    limit_match = re.search(
        r"(?:limit|first|top)\s+(?P<value>\d+)(?:\s+results?)?",
        normalized,
        flags=re.IGNORECASE,
    )
    if limit_match:
        filters["limit"] = limit_match.group("value")

    if filters:
        return filters

    term = _strip_quotes(normalized)
    if not term:
        return {}
    if resource_type == "file" and term.startswith(".") and " " not in term:
        return {"suffix": _normalize_suffix(term)}
    return {"name_contains": term}


def _build_rule_definition_payload(intent: AgentIntent) -> Optional[str]:
    if intent.action not in {"batch", "flow"}:
        return None
    payload = {
        "schema_version": "1.0",
        "action": intent.action,
        "resource_type": intent.resource_type,
        "target": intent.target,
        "new_target": intent.new_target,
        "filters": dict(intent.filters),
        "flow_type": intent.flow_type,
        "batch_action": intent.batch_action,
        "batch_targets": list(intent.batch_targets),
        "rename_template": intent.rename_template,
        "content": intent.content,
        "edit_mode": intent.edit_mode,
    }
    return json.dumps(payload, ensure_ascii=False)


def _template_apply_intent(template_name: str, rest: str) -> Optional[AgentIntent]:
    tail = " ".join(rest.split()).strip()
    if not tail:
        return AgentIntent(
            action="apply",
            resource_type="template",
            target=template_name,
            confidence=0.9,
            reason="Matched a template application request.",
        )

    if template_name == "archive_files_by_suffix":
        first = re.search(
            r"(?:for\s+)?files?\s+with\s+suffix\s+(?P<suffix>\S+)\s+(?:to|into)\s+(?P<dest>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        second = re.search(
            r"(?:to|into)\s+(?P<dest>.+?)\s+(?:for\s+)?files?\s+with\s+suffix\s+(?P<suffix>\S+)",
            tail,
            flags=re.IGNORECASE,
        )
        match = first or second
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                new_target=_strip_quotes(match.group("dest")),
                filters={"suffix": _normalize_suffix(match.group("suffix"))},
                confidence=0.92,
                reason="Matched archive_files_by_suffix template application.",
            )
        return None

    if template_name == "copy_folders_by_name":
        match = re.search(
            r"(?:for\s+)?folders?\s+with\s+(?P<term>.+?)\s+in\s+the\s+name\s+(?:to|into)\s+(?P<dest>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                new_target=_strip_quotes(match.group("dest")),
                filters={"name_contains": _strip_quotes(match.group("term"))},
                confidence=0.92,
                reason="Matched copy_folders_by_name template application.",
            )
        return None

    if template_name == "rename_files_with_template":
        match = re.search(
            r"(?:for\s+)?files?\s+with\s+(?P<search>.+?)\s+(?:with|using)\s+template\s+(?P<template>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                filters=_extract_filters_from_clause(match.group("search"), resource_type="file"),
                rename_template=_strip_quotes(match.group("template")),
                confidence=0.92,
                reason="Matched rename_files_with_template template application.",
            )
        return None

    if template_name == "append_to_files_by_name":
        match = re.search(
            r"(?:for\s+)?files?\s+with\s+(?P<search>.+?)\s+append\s+(?P<content>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                filters=_extract_filters_from_clause(match.group("search"), resource_type="file"),
                content=_strip_wrapping_quotes(match.group("content")),
                edit_mode="append",
                confidence=0.92,
                reason="Matched append_to_files_by_name template application.",
            )
        return None

    if template_name == "move_recent_files_to_folder":
        first = re.search(
            r"(?:for\s+)?files?\s+(?P<search>.+?)\s+(?:to|into)\s+(?P<dest>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        second = re.search(
            r"(?:to|into)\s+(?P<dest>.+?)\s+(?:for\s+)?files?\s+(?P<search>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        match = first or second
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                new_target=_strip_quotes(match.group("dest")),
                filters=_extract_filters_from_clause(match.group("search"), resource_type="file"),
                confidence=0.92,
                reason="Matched move_recent_files_to_folder template application.",
            )
        return None

    if template_name == "copy_files_by_content":
        first = re.search(
            r"(?:for\s+)?files?\s+with\s+(?P<search>.+?)\s+(?:to|into)\s+(?P<dest>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        second = re.search(
            r"(?:to|into)\s+(?P<dest>.+?)\s+(?:for\s+)?files?\s+with\s+(?P<search>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        match = first or second
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                new_target=_strip_quotes(match.group("dest")),
                filters=_extract_filters_from_clause(match.group("search"), resource_type="file"),
                confidence=0.92,
                reason="Matched copy_files_by_content template application.",
            )
        return None

    if template_name == "replace_in_files_by_suffix":
        match = re.search(
            r"(?:for\s+)?files?\s+with\s+(?P<search>.+?)\s+(?:replace|update)\s+(?P<content>.+)",
            tail,
            flags=re.IGNORECASE,
        )
        if match:
            return AgentIntent(
                action="apply",
                resource_type="template",
                target=template_name,
                filters=_extract_filters_from_clause(match.group("search"), resource_type="file"),
                content=_strip_wrapping_quotes(match.group("content")),
                edit_mode="replace",
                confidence=0.92,
                reason="Matched replace_in_files_by_suffix template application.",
            )
        return None

    return None


def _rule_apply_intent(rule_name: str, rest: str) -> AgentIntent:
    tail = " ".join(rest.split()).strip()
    if not tail:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            confidence=0.92,
            reason="Matched a rule application request.",
        )

    resource_hint = _detect_resource_type(f" {tail} ", fallback="file")

    for match in (
        re.search(
            r"(?:for\s+)?(?P<search>.+?)\s+(?:to|into)\s+(?P<dest>.+)",
            tail,
            flags=re.IGNORECASE,
        ),
        re.search(
            r"(?:to|into)\s+(?P<dest>.+?)\s+(?:for\s+)?(?P<search>.+)",
            tail,
            flags=re.IGNORECASE,
        ),
    ):
        if match:
            return AgentIntent(
                action="apply",
                resource_type="rule",
                target=rule_name,
                new_target=_strip_quotes(match.group("dest")),
                filters=_extract_filters_from_clause(
                    match.group("search"),
                    resource_type=resource_hint,
                ),
                confidence=0.93,
                reason="Matched a rule application request with filter overrides.",
            )

    template_match = re.search(
        r"(?:for\s+)?(?P<search>.+?)\s+(?:with|using)\s+template\s+(?P<template>.+)",
        tail,
        flags=re.IGNORECASE,
    )
    if template_match:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            filters=_extract_filters_from_clause(
                template_match.group("search"),
                resource_type=resource_hint,
            ),
            rename_template=_strip_quotes(template_match.group("template")),
            confidence=0.93,
            reason="Matched a rule application request with rename-template overrides.",
        )

    append_match = re.search(
        r"(?:for\s+)?(?P<search>.+?)\s+append\s+(?P<content>.+)",
        tail,
        flags=re.IGNORECASE,
    )
    if append_match:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            filters=_extract_filters_from_clause(
                append_match.group("search"),
                resource_type=resource_hint,
            ),
            content=_strip_wrapping_quotes(append_match.group("content")),
            edit_mode="append",
            confidence=0.93,
            reason="Matched a rule application request with append overrides.",
        )

    write_match = re.search(
        r"(?:for\s+)?(?P<search>.+?)\s+write\s+(?P<content>.+)",
        tail,
        flags=re.IGNORECASE,
    )
    if write_match:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            filters=_extract_filters_from_clause(
                write_match.group("search"),
                resource_type=resource_hint,
            ),
            content=_strip_wrapping_quotes(write_match.group("content")),
            edit_mode="write",
            confidence=0.93,
            reason="Matched a rule application request with write overrides.",
        )

    replace_match = re.search(
        r"(?:for\s+)?(?P<search>.+?)\s+(?:replace|update)(?:\s+them)?\s+with\s+(?P<content>.+)",
        tail,
        flags=re.IGNORECASE,
    )
    if replace_match:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            filters=_extract_filters_from_clause(
                replace_match.group("search"),
                resource_type=resource_hint,
            ),
            content=_strip_wrapping_quotes(replace_match.group("content")),
            edit_mode="replace",
            confidence=0.93,
            reason="Matched a rule application request with replace overrides.",
        )

    destination_only_match = re.search(
        r"(?:to|into)\s+(?P<dest>.+)$",
        tail,
        flags=re.IGNORECASE,
    )
    if destination_only_match:
        return AgentIntent(
            action="apply",
            resource_type="rule",
            target=rule_name,
            new_target=_strip_quotes(destination_only_match.group("dest")),
            confidence=0.92,
            reason="Matched a rule application request with destination overrides.",
        )

    return AgentIntent(
        action="apply",
        resource_type="rule",
        target=rule_name,
        filters=_extract_filters_from_clause(tail, resource_type=resource_hint),
        confidence=0.92,
        reason="Matched a rule application request with filter overrides.",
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
            _extract_filters_from_clause(
                filter_name_match.group("term"),
                resource_type=_resource_type_from_token(filter_name_match.group("resource")),
            ),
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
        return resource_type, _extract_filters_from_clause(
            search_with_match.group("term"),
            resource_type=resource_type,
        )

    search_generic_match = re.search(
        rf"(?:search|find)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<term>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if search_generic_match:
        resource_type = _resource_type_from_token(search_generic_match.group("resource"))
        return resource_type, _extract_filters_from_clause(
            search_generic_match.group("term"),
            resource_type=resource_type,
        )

    return None


def _build_flow_intent(
    flow_type: str,
    resource_type: str,
    filters: Dict[str, str],
    destination: Optional[str],
    rename_template: Optional[str],
    content: Optional[str],
    edit_mode: Optional[str],
    reason: str,
    confidence: float = 0.9,
) -> AgentIntent:
    normalized_destination = _strip_quotes(destination or "")
    target = filters.get("name_contains") or filters.get("suffix")
    if flow_type == "search_then_move":
        batch_action = "move"
    elif flow_type == "search_then_copy":
        batch_action = "copy"
    elif flow_type == "search_then_rename":
        batch_action = "rename"
    elif flow_type in {"search_then_edit", "search_then_edit_replace", "search_then_edit_write"}:
        batch_action = "edit"
    else:
        batch_action = "delete"
    return AgentIntent(
        action="flow",
        resource_type=resource_type,
        target=target,
        new_target=normalized_destination or None,
        filters=filters,
        flow_type=flow_type,
        batch_action=batch_action,
        batch_targets=[],
        rename_template=_strip_quotes(rename_template or "") or None,
        content=content,
        edit_mode=edit_mode,
        confidence=confidence,
        reason=reason,
    )


def infer_intent(text: str) -> AgentIntent:
    normalized = " ".join(text.split())
    lowered = normalized.lower()

    create_rule_match = re.search(
        r"(?:create|save|add)\s+rule\s+(?P<name>[A-Za-z0-9_.-]+)\s*(?::|as)\s+(?P<clause>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if create_rule_match:
        nested_intent = infer_intent(create_rule_match.group("clause"))
        payload = _build_rule_definition_payload(nested_intent)
        if payload is not None:
            return AgentIntent(
                action="create",
                resource_type="rule",
                target=_strip_quotes(create_rule_match.group("name")),
                content=payload,
                confidence=0.93,
                reason="Matched a rule creation request.",
            )

    flow_edit_match = re.search(
        r'(?P<search_clause>(?:search|find|filter)\s+.+?)\s+'
        r'(?:then|and)\s+'
        r'append\s+'
        r'(?P<content>"[^"]*"|\'[^\']*\'|.+?)'
        r'(?:\s+to\s+them)?$',
        normalized,
        flags=re.IGNORECASE,
    )
    if flow_edit_match:
        search_match = _search_filters_from_text(flow_edit_match.group("search_clause"))
        if search_match is not None:
            resource_type, filters = search_match
            return _build_flow_intent(
                flow_type="search_then_edit",
                resource_type=resource_type,
                filters=filters,
                destination=None,
                rename_template=None,
                content=_strip_wrapping_quotes(flow_edit_match.group("content")),
                edit_mode="append",
                reason="Matched a two-step search-driven append flow request.",
                confidence=0.91,
            )

    flow_edit_replace_match = re.search(
        r'(?P<search_clause>(?:search|find|filter)\s+.+?)\s+'
        r'(?:then|and)\s+'
        r'(?:replace|update)'
        r'(?:\s+them)?\s+with\s+'
        r'(?P<content>"[^"]*"|\'[^\']*\'|.+?)$',
        normalized,
        flags=re.IGNORECASE,
    )
    if flow_edit_replace_match:
        search_match = _search_filters_from_text(flow_edit_replace_match.group("search_clause"))
        if search_match is not None:
            resource_type, filters = search_match
            return _build_flow_intent(
                flow_type="search_then_edit_replace",
                resource_type=resource_type,
                filters=filters,
                destination=None,
                rename_template=None,
                content=_strip_wrapping_quotes(flow_edit_replace_match.group("content")),
                edit_mode="replace",
                reason="Matched a two-step search-driven replace flow request.",
                confidence=0.91,
            )

    flow_edit_write_match = re.search(
        r'(?P<search_clause>(?:search|find|filter)\s+.+?)\s+'
        r'(?:then|and)\s+'
        r'write\s+'
        r'(?P<content>"[^"]*"|\'[^\']*\'|.+?)'
        r'(?:\s+to\s+them)?$',
        normalized,
        flags=re.IGNORECASE,
    )
    if flow_edit_write_match:
        search_match = _search_filters_from_text(flow_edit_write_match.group("search_clause"))
        if search_match is not None:
            resource_type, filters = search_match
            return _build_flow_intent(
                flow_type="search_then_edit_write",
                resource_type=resource_type,
                filters=filters,
                destination=None,
                rename_template=None,
                content=_strip_wrapping_quotes(flow_edit_write_match.group("content")),
                edit_mode="write",
                reason="Matched a two-step search-driven write flow request.",
                confidence=0.91,
            )

    flow_rename_match = re.search(
        r"(?P<search_clause>(?:search|find|filter)\s+.+?)\s+"
        r"(?:then|and)\s+"
        r"rename"
        r"(?:\s+them)?"
        r"\s+(?:with|using)\s+template\s+(?P<template>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if flow_rename_match:
        search_match = _search_filters_from_text(flow_rename_match.group("search_clause"))
        if search_match is not None:
            resource_type, filters = search_match
            return _build_flow_intent(
                flow_type="search_then_rename",
                resource_type=resource_type,
                filters=filters,
                destination=None,
                rename_template=flow_rename_match.group("template"),
                content=None,
                edit_mode=None,
                reason="Matched a two-step search-driven rename flow request.",
                confidence=0.91,
            )

    flow_match = re.search(
        r"(?P<search_clause>(?:search|find|filter)\s+.+?)\s+"
        r"(?:then|and)\s+"
        r"(?P<flow_action>move|delete|remove|copy)"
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
                else "search_then_copy"
                if normalized_flow_action == "copy"
                else "search_then_delete"
            )
            return _build_flow_intent(
                flow_type=flow_type,
                resource_type=resource_type,
                filters=filters,
                destination=flow_match.group("destination"),
                rename_template=None,
                content=None,
                edit_mode=None,
                reason="Matched a two-step search-driven flow request.",
                confidence=0.91,
            )

    batch_by_suffix_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move|copy)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched a batch request with suffix materialization.",
            confidence=0.9,
        )

    batch_by_name_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move|copy)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched a batch request with name-based materialization.",
            confidence=0.89,
        )

    batch_named_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move|copy)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched a batch request with named materialization.",
            confidence=0.89,
        )

    batch_with_name_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move|copy)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched a batch request with contains-name materialization.",
            confidence=0.89,
        )

    batch_with_match = re.search(
        rf"batch\s+(?P<batch_action>delete|move|copy)\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+"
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
            rename_template=None,
            content=None,
            edit_mode=None,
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched an explicit batch move request.",
            confidence=0.91,
        )

    batch_explicit_copy_match = re.search(
        rf"batch\s+copy\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<targets>.+?)\s+to\s+(?P<destination>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_copy_match:
        resource_type = _resource_type_from_token(batch_explicit_copy_match.group("resource"))
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="copy",
            batch_targets=_split_target_names(
                batch_explicit_copy_match.group("targets"),
                resource_type,
            ),
            filters={},
            destination=_strip_quotes(batch_explicit_copy_match.group("destination")),
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched an explicit batch copy request.",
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
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched an explicit batch delete request.",
            confidence=0.91,
        )

    batch_explicit_create_match = re.search(
        rf"batch\s+create\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<targets>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_create_match:
        resource_type = _resource_type_from_token(batch_explicit_create_match.group("resource"))
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="create",
            batch_targets=_split_target_names(
                batch_explicit_create_match.group("targets"),
                resource_type,
            ),
            filters={},
            destination=None,
            rename_template=None,
            content=None,
            edit_mode=None,
            reason="Matched an explicit batch create request.",
            confidence=0.91,
        )

    batch_explicit_append_prefix_match = re.search(
        r"batch\s+append\s+(?P<rest>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_append_prefix_match:
        append_clause = _split_batch_append_clause(
            batch_explicit_append_prefix_match.group("rest")
        )
    else:
        append_clause = None

    if batch_explicit_append_prefix_match and append_clause is not None:
        content_text, resource_token, targets_text = append_clause
        resource_type = _resource_type_from_token(
            resource_token,
            fallback="file",
        )
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="edit",
            batch_targets=_split_target_names(
                targets_text,
                resource_type,
            ),
            filters={},
            destination=None,
            rename_template=None,
            content=_strip_wrapping_quotes(content_text),
            edit_mode="append",
            reason="Matched an explicit batch append request.",
            confidence=0.92,
        )

    batch_explicit_write_prefix_match = re.search(
        r"batch\s+write\s+(?P<rest>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_write_prefix_match:
        write_clause = _split_batch_write_clause(
            batch_explicit_write_prefix_match.group("rest")
        )
    else:
        write_clause = None

    if batch_explicit_write_prefix_match and write_clause is not None:
        content_text, resource_token, targets_text = write_clause
        resource_type = _resource_type_from_token(
            resource_token,
            fallback="file",
        )
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="edit",
            batch_targets=_split_target_names(
                targets_text,
                resource_type,
            ),
            filters={},
            destination=None,
            rename_template=None,
            content=_strip_wrapping_quotes(content_text),
            edit_mode="write",
            reason="Matched an explicit batch write request.",
            confidence=0.92,
        )

    batch_explicit_replace_prefix_match = re.search(
        rf"batch\s+replace\s+(?P<resource>files?)\s+(?P<rest>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_replace_prefix_match:
        replace_clause = _split_batch_replace_clause(
            batch_explicit_replace_prefix_match.group("rest")
        )
    else:
        replace_clause = None

    if batch_explicit_replace_prefix_match and replace_clause is not None:
        resource_type = _resource_type_from_token(
            batch_explicit_replace_prefix_match.group("resource"),
            fallback="file",
        )
        targets_text, content_text = replace_clause
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="edit",
            batch_targets=_split_target_names(
                targets_text,
                resource_type,
            ),
            filters={},
            destination=None,
            rename_template=None,
            content=_strip_wrapping_quotes(content_text),
            edit_mode="replace",
            reason="Matched an explicit batch replace request.",
            confidence=0.92,
        )

    batch_explicit_rename_prefix_match = re.search(
        rf"batch\s+rename\s+(?P<resource>{RESOURCE_GROUP_PATTERN})\s+(?P<rest>.+)$",
        normalized,
        flags=re.IGNORECASE,
    )
    if batch_explicit_rename_prefix_match:
        rename_clause = _split_batch_rename_clause(
            batch_explicit_rename_prefix_match.group("rest")
        )
    else:
        rename_clause = None

    if batch_explicit_rename_prefix_match and rename_clause is not None:
        resource_type = _resource_type_from_token(
            batch_explicit_rename_prefix_match.group("resource")
        )
        targets_text, template_text = rename_clause
        return _build_batch_intent(
            resource_type=resource_type,
            batch_action="rename",
            batch_targets=_split_target_names(
                targets_text,
                resource_type,
            ),
            filters={},
            destination=None,
            rename_template=_strip_quotes(template_text),
            content=None,
            edit_mode=None,
            reason="Matched an explicit batch rename request.",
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

    redo_last_match = re.search(
        r"(?:preview\s+)?redo\s+(?:the\s+)?last\s+undone\s+(?:task|action)",
        normalized,
        flags=re.IGNORECASE,
    )
    if redo_last_match:
        return AgentIntent(
            action="redo",
            resource_type="task",
            target="last_undone",
            confidence=0.95,
            reason="Matched a redo-last-undone-task request.",
        )

    undo_task_match = re.search(
        r"undo\s+(?:task|action)\s+(?P<task_id>[^\s]+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if undo_task_match:
        task_id = _strip_quotes(undo_task_match.group("task_id"))
        return AgentIntent(
            action="undo",
            resource_type="task",
            target=task_id,
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.89,
            reason="Matched an explicit undo-by-task-id request.",
        )

    redo_task_match = re.search(
        r"(?:preview\s+)?redo\s+(?:task|action)\s+(?P<task_id>[^\s]+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if redo_task_match:
        task_id = _strip_quotes(redo_task_match.group("task_id"))
        return AgentIntent(
            action="redo",
            resource_type="task",
            target=task_id,
            confidence=0.93,
            reason="Matched an explicit redo-by-task-id request.",
        )

    replay_task_match = re.search(
        r"(?:preview\s+)?replay\s+(?:task|action)\s+(?P<task_id>[^\s]+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if replay_task_match:
        return AgentIntent(
            action="replay",
            resource_type="task",
            target=_strip_quotes(replay_task_match.group("task_id")),
            confidence=0.92,
            reason="Matched an explicit replay-by-task-id request.",
        )

    diagnostic_task_match = re.search(
        r"(?:show|get|explain)\s+diagnostics?\s+(?:for\s+)?(?:task|action)\s+(?P<task_id>[^\s]+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if diagnostic_task_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target=_strip_quotes(diagnostic_task_match.group("task_id")),
            confidence=0.9,
            reason="Matched an explicit diagnostics-by-task-id request.",
        )

    health_match = re.search(
        r"(?:show|get|run)\s+(?:system\s+)?health(?:\s+check)?",
        normalized,
        flags=re.IGNORECASE,
    )
    if health_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="health",
            confidence=0.9,
            reason="Matched a health-check request.",
        )

    metrics_match = re.search(
        r"(?:show|get)\s+(?:system\s+)?metrics",
        normalized,
        flags=re.IGNORECASE,
    )
    if metrics_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="metrics",
            confidence=0.9,
            reason="Matched a metrics-summary request.",
        )

    memory_health_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?memory(?:\s+(?:health|integrity))(?:\s+(?:report|status|summary))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if memory_health_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="memory_health",
            confidence=0.9,
            reason="Matched a memory-health request.",
        )

    memory_retention_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?memory(?:\s+(?:retention|cleanup))(?:\s+(?:report|plan|summary))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if memory_retention_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="memory_retention",
            confidence=0.9,
            reason="Matched a memory-retention request.",
        )

    memory_summary_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?memory(?:\s+(?:summary|dashboard|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if memory_summary_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="memory",
            confidence=0.9,
            reason="Matched a memory-summary request.",
        )

    system_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?system(?:\s+(?:dashboard|status|health))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if system_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="system",
            confidence=0.9,
            reason="Matched a system-dashboard request.",
        )

    capacity_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?capacity(?:\s+(?:report|dashboard|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if capacity_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="capacity",
            confidence=0.9,
            reason="Matched a capacity-report request.",
        )

    assets_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?assets?(?:\s+(?:catalog|inventory|dashboard))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if assets_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="assets",
            confidence=0.9,
            reason="Matched an asset-catalog request.",
        )

    retention_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:retention|archive)(?:\s+(?:report|plan|dashboard))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if retention_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="retention",
            confidence=0.9,
            reason="Matched a retention-report request.",
        )

    boundaries_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:boundaries|permissions|execution\s+boundaries)(?:\s+(?:report|dashboard))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if boundaries_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="boundaries",
            confidence=0.9,
            reason="Matched a boundary-report request.",
        )

    distribution_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:distribution|delivery)(?:\s+(?:report|dashboard|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if distribution_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="distribution",
            confidence=0.9,
            reason="Matched a distribution-report request.",
        )

    stability_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:stability|system\s+stability|reliability)(?:\s+(?:report|dashboard|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if stability_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="stability",
            confidence=0.9,
            reason="Matched a stability-report request.",
        )

    workbench_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?workbench(?:\s+dashboard)?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if workbench_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="workbench",
            confidence=0.9,
            reason="Matched a workbench request.",
        )

    inbox_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?inbox\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if inbox_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="inbox",
            confidence=0.9,
            reason="Matched an inbox request.",
        )

    activity_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?activity(?:\s+(?:view|feed))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if activity_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="activity",
            confidence=0.9,
            reason="Matched an activity-view request.",
        )

    recovery_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:recovery|restore)(?:\s+(?:center|dashboard))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if recovery_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="recovery",
            confidence=0.9,
            reason="Matched a recovery-center request.",
        )

    schedule_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:schedule|scheduler)(?:\s+(?:dashboard|panel))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if schedule_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="schedule",
            confidence=0.9,
            reason="Matched a schedule-dashboard request.",
        )

    governance_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?governance(?:\s+(?:dashboard|panel|summary))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if governance_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="governance",
            confidence=0.9,
            reason="Matched a governance-dashboard request.",
        )

    interop_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:interop(?:erability)?|external(?:\s+connectors?)?|connectors?)(?:\s+(?:report|dashboard|summary|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if interop_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="interop",
            confidence=0.9,
            reason="Matched an external-interop request.",
        )

    show_orchestration_match = re.search(
        r"(?:show|get)\s+(?:details?\s+for\s+)?orchestration\s+(?P<run_id>[^\s]+)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_orchestration_match:
        run_id = _strip_quotes(show_orchestration_match.group("run_id"))
        if run_id.lower() in {"report", "dashboard", "summary", "status"}:
            show_orchestration_match = None
        else:
            return AgentIntent(
                action="show",
                resource_type="orchestration",
                target=run_id,
                confidence=0.88,
                reason="Matched an explicit orchestration-detail request.",
            )

    orchestration_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:orchestration|orchestrations|cross[- ]system(?:\s+chains?)?|task\s+chains?)(?:\s+(?:report|dashboard|summary|status))?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if orchestration_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="orchestration",
            confidence=0.9,
            reason="Matched an orchestration-report request.",
        )

    retry_orchestration_match = re.search(
        r"(?:retry|rerun|re-run)\s+orchestration\s+(?P<run_id>[^\s]+)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if retry_orchestration_match:
        return AgentIntent(
            action="retry",
            resource_type="orchestration",
            target=_strip_quotes(retry_orchestration_match.group("run_id")),
            confidence=0.92,
            reason="Matched an orchestration retry request.",
        )

    compensate_orchestration_match = re.search(
        r"(?:compensate|rollback|roll\s+back)\s+orchestration\s+(?P<run_id>[^\s]+)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if compensate_orchestration_match:
        return AgentIntent(
            action="compensate",
            resource_type="orchestration",
            target=_strip_quotes(compensate_orchestration_match.group("run_id")),
            confidence=0.92,
            reason="Matched an orchestration compensation request.",
        )

    confirm_orchestration_receipt_match = re.search(
        r"(?:confirm\s+(?:the\s+)?)?receipt(?:\s+for)?\s+orchestration\s+(?P<run_id>[^\s]+)\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if confirm_orchestration_receipt_match:
        return AgentIntent(
            action="confirm",
            resource_type="orchestration",
            target=_strip_quotes(confirm_orchestration_receipt_match.group("run_id")),
            confidence=0.92,
            reason="Matched an orchestration receipt confirmation request.",
        )

    report_match = re.search(
        r"(?:show|get|open)\s+(?:the\s+)?(?:workbench\s+|organization\s+)?report\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if report_match:
        return AgentIntent(
            action="show",
            resource_type="diagnostic",
            target="report",
            confidence=0.9,
            reason="Matched a user-report request.",
        )

    show_task_match = re.search(
        r"(?:show|get)\s+(?:details?\s+for\s+)?(?:task|action)\s+(?P<task_id>[^\s]+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_task_match:
        return AgentIntent(
            action="show",
            resource_type="task",
            target=_strip_quotes(show_task_match.group("task_id")),
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.87,
            reason="Matched an explicit task-detail request.",
        )

    task_history_match = re.search(
        r"(?P<verb>list|show)\s+(?:recent\s+)?(?P<undoable>undoable\s+)?tasks?",
        normalized,
        flags=re.IGNORECASE,
    )
    if task_history_match:
        return AgentIntent(
            action=task_history_match.group("verb").lower(),
            resource_type="task",
            target="recent_undoable" if task_history_match.group("undoable") else "recent_all",
            filters={},
            content=None,
            edit_mode=None,
            confidence=0.88,
            reason=(
                "Matched a recent-undoable-task listing request."
                if task_history_match.group("undoable")
                else "Matched a recent-task listing request."
            ),
        )

    list_templates_match = re.search(
        r"(?:list|show)\s+(?:available\s+)?templates?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if list_templates_match:
        return AgentIntent(
            action="list",
            resource_type="template",
            confidence=0.9,
            reason="Matched a template listing request.",
        )

    show_template_match = re.search(
        r"(?:show|get)\s+template\s+(?P<name>[^\s].+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_template_match:
        return AgentIntent(
            action="show",
            resource_type="template",
            target=_strip_quotes(show_template_match.group("name")),
            confidence=0.9,
            reason="Matched a template detail request.",
        )

    apply_template_match = re.search(
        r"apply\s+template\s+(?P<name>[A-Za-z0-9_.-]+)(?:\s+(?P<rest>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if apply_template_match:
        template_intent = _template_apply_intent(
            _strip_quotes(apply_template_match.group("name")),
            apply_template_match.group("rest") or "",
        )
        if template_intent is not None:
            return template_intent

    list_rules_match = re.search(
        r"(?:list|show)\s+(?:saved\s+)?rules?\s*$",
        normalized,
        flags=re.IGNORECASE,
    )
    if list_rules_match:
        return AgentIntent(
            action="list",
            resource_type="rule",
            confidence=0.9,
            reason="Matched a rule listing request.",
        )

    show_rule_match = re.search(
        r"(?:show|get)\s+rule\s+(?P<name>[^\s].+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_rule_match:
        return AgentIntent(
            action="show",
            resource_type="rule",
            target=_strip_quotes(show_rule_match.group("name")),
            confidence=0.9,
            reason="Matched a rule detail request.",
        )

    apply_rule_match = re.search(
        r"apply\s+rule\s+(?P<name>[A-Za-z0-9_.-]+)(?:\s+(?P<rest>.+))?$",
        normalized,
        flags=re.IGNORECASE,
    )
    if apply_rule_match:
        return _rule_apply_intent(
            _strip_quotes(apply_rule_match.group("name")),
            apply_rule_match.group("rest") or "",
        )

    create_rule_match = re.search(
        r"(?:create|save|add)\s+rule\s+(?P<name>[A-Za-z0-9_.-]+)\s*(?::|as)\s+(?P<clause>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if create_rule_match:
        nested_intent = infer_intent(create_rule_match.group("clause"))
        payload = _build_rule_definition_payload(nested_intent)
        if payload is not None:
            return AgentIntent(
                action="create",
                resource_type="rule",
                target=_strip_quotes(create_rule_match.group("name")),
                content=payload,
                confidence=0.93,
                reason="Matched a rule creation request.",
            )

    search_match = _search_filters_from_text(normalized)
    if search_match is not None:
        resource_type, filters = search_match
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
