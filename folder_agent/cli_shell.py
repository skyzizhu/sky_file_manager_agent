"""User-facing CLI shell boundary.

This module is intentionally separate from the core runtime JSON entrypoint.
It only consumes the shell-facing handoff contract and never reads internal
runtime stores, debug payloads, or low-level execution internals directly.
"""

import argparse
import sys
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, TextIO

from .context_layer import (
    normalize_shell_handoff_contract,
    normalize_user_response_render_mode,
    render_user_response_context,
)
from .input_layer import parse_metadata, read_raw_text
from .runner import FolderAgentRunner

SHELL_RENDER_MODES = {"concise", "detailed"}
SHELL_CONTROL_COMMANDS = {"help", "exit", "quit"}


def _string(value: object) -> str:
    if isinstance(value, str):
        return value.strip()
    return ""


def _bool(value: object) -> bool:
    return value is True


def _mapping(value: object) -> Dict[str, object]:
    if isinstance(value, dict):
        return dict(value)
    return {}


def _list_of_dicts(value: object) -> List[Dict[str, object]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, dict)]


@dataclass
class ShellSessionState:
    mode: str = "concise"
    last_handoff_contract: Dict[str, object] = field(
        default_factory=lambda: normalize_shell_handoff_contract({})
    )


def normalize_cli_shell_mode(mode: object) -> str:
    normalized = _string(mode).lower()
    if normalized in SHELL_RENDER_MODES:
        return normalized
    return "concise"


def extract_shell_handoff_contract(payload: object) -> Dict[str, object]:
    if isinstance(payload, dict):
        return normalize_shell_handoff_contract(payload.get("shell_handoff_contract"))
    return normalize_shell_handoff_contract({})


def build_shell_view(payload: object, *, mode: object = "concise") -> Dict[str, object]:
    render_mode = normalize_cli_shell_mode(mode)
    contract = extract_shell_handoff_contract(payload)
    rendered_user_response = render_user_response_context(
        contract.get("user_response_context") or {},
        mode=normalize_user_response_render_mode(render_mode),
    )
    return {
        "status": _string(contract.get("status")) or "empty",
        "contract_version": _string(contract.get("contract_version")) or "1.0",
        "mode": render_mode,
        "primary_result": _mapping(contract.get("primary_result")),
        "user_response_context": rendered_user_response,
        "interaction_affordances": _mapping(contract.get("interaction_affordances")),
        "command_templates": _mapping(contract.get("command_templates")),
        "session_continuity": _mapping(contract.get("session_continuity")),
        "warnings": list(contract.get("warnings", []))
        if isinstance(contract.get("warnings"), list)
        else [],
    }


def _compact_lines(title: str, rows: Iterable[str]) -> List[str]:
    normalized_rows = [row for row in rows if _string(row)]
    if not normalized_rows:
        return [f"{title}:", "  none"]
    return [f"{title}:"] + [f"  - {row}" for row in normalized_rows]


def _render_primary_result(view: Mapping[str, object]) -> List[str]:
    result = _mapping(view.get("primary_result"))
    status = _string(result.get("status")) or "unknown"
    outcome = _string(result.get("outcome"))
    message = _string(result.get("message")) or "No result message."
    summary_parts = [f"status={status}"]
    if outcome:
        summary_parts.append(f"outcome={outcome}")
    action = _string(result.get("action"))
    resource_type = _string(result.get("resource_type"))
    target = _string(result.get("target"))
    if action:
        summary_parts.append(f"action={action}")
    if resource_type:
        summary_parts.append(f"resource={resource_type}")
    if target:
        summary_parts.append(f"target={target}")
    task_id = _string(result.get("task_id"))
    run_id = _string(result.get("run_id"))
    if task_id:
        summary_parts.append(f"task={task_id}")
    if run_id:
        summary_parts.append(f"run={run_id}")
    return [
        "Result:",
        f"  {message}",
        f"  ({', '.join(summary_parts)})",
    ]


def _render_user_response_sections(view: Mapping[str, object], *, mode: str) -> List[str]:
    rendered = _mapping(view.get("user_response_context"))
    sections: List[str] = []
    section_map = {
        "why_this_request_matters": "Why This Request Matters",
        "what_to_watch": "What To Watch",
        "what_happened": "What Happened",
        "what_you_can_check_next": "What You Can Check Next",
    }
    collapsed = set(_mapping(rendered.get("rendering")).get("collapsed_sections") or [])
    for key, label in section_map.items():
        section = _mapping(rendered.get(key))
        if mode == "concise" and key in collapsed:
            continue
        lines: List[str] = []
        for field, value in section.items():
            if field == "_meta":
                continue
            if isinstance(value, dict):
                status = _string(value.get("status"))
                count = value.get("count")
                task_id = _string(value.get("task_id"))
                run_id = _string(value.get("run_id"))
                pieces = []
                if status:
                    pieces.append(f"status={status}")
                if isinstance(count, int):
                    pieces.append(f"count={count}")
                if task_id:
                    pieces.append(f"task={task_id}")
                if run_id:
                    pieces.append(f"run={run_id}")
                if pieces:
                    lines.append(f"{field}: {', '.join(pieces)}")
            elif isinstance(value, list):
                clean_values = [_string(item) for item in value if _string(item)]
                if clean_values:
                    lines.append(f"{field}: {', '.join(clean_values)}")
            elif value not in (None, "", 0):
                lines.append(f"{field}: {value}")
        sections.extend(_compact_lines(label, lines))
    return sections


def _render_affordances(view: Mapping[str, object], *, mode: str) -> List[str]:
    affordances = _mapping(view.get("interaction_affordances"))
    items = _list_of_dicts(affordances.get("items"))
    limit = 3 if mode == "concise" else 8
    rows = []
    for index, item in enumerate(items[:limit], start=1):
        label = _string(item.get("label")) or _string(item.get("affordance_type")) or "affordance"
        target_id = _string(item.get("target_id"))
        reason = _string(item.get("reason"))
        preview = "preview-safe" if _bool(item.get("safe_to_preview")) else "direct"
        confirm = (
            "needs-confirmation"
            if _bool(item.get("requires_explicit_confirmation"))
            else "no-confirmation"
        )
        detail = ", ".join(part for part in [target_id, reason, preview, confirm] if part)
        rows.append(f"{index}. {label} [{detail}]")
    return _compact_lines("Interaction Affordances", rows)


def _render_command_templates(view: Mapping[str, object], *, mode: str) -> List[str]:
    templates = _mapping(view.get("command_templates"))
    items = _list_of_dicts(templates.get("items"))
    limit = 3 if mode == "concise" else 8
    rows = []
    for index, item in enumerate(items[:limit], start=1):
        label = _string(item.get("label")) or _string(item.get("template_type")) or "command"
        command = _string(item.get("command_text"))
        reason = _string(item.get("reason"))
        rows.append(
            f"{index}. {label}: {command}" + (f" ({reason})" if reason else "")
        )
    return _compact_lines("Command Templates", rows)


def _render_session_continuity(view: Mapping[str, object], *, mode: str) -> List[str]:
    continuity = _mapping(view.get("session_continuity"))
    if mode == "concise" and _string(continuity.get("status")) != "ready":
        return _compact_lines("Session Continuity", [])
    focus = _mapping(continuity.get("focus"))
    handoff = _mapping(continuity.get("active_handoff"))
    carry = _mapping(continuity.get("carry_forward_references"))
    template_info = _mapping(continuity.get("carry_forward_command_templates"))
    rows = []
    if _string(focus.get("task_id")):
        rows.append(f"focus task: {_string(focus.get('task_id'))}")
    if _string(focus.get("run_id")):
        rows.append(f"focus orchestration: {_string(focus.get('run_id'))}")
    if _string(focus.get("recovery_entry_id")):
        rows.append(f"focus recovery: {_string(focus.get('recovery_entry_id'))}")
    if _string(focus.get("governance_entry_id")):
        rows.append(f"focus governance: {_string(focus.get('governance_entry_id'))}")
    if _string(focus.get("target")):
        rows.append(f"target focus: {_string(focus.get('target'))}")
    if _string(handoff.get("queue")):
        rows.append(f"handoff queue: {_string(handoff.get('queue'))}")
    if _string(handoff.get("required_action")):
        rows.append(f"required action: {_string(handoff.get('required_action'))}")
    if mode == "detailed":
        if _string(carry.get("related_task_id")):
            rows.append(f"carry task ref: {_string(carry.get('related_task_id'))}")
        if _string(carry.get("related_orchestration_run_id")):
            rows.append(
                f"carry orchestration ref: {_string(carry.get('related_orchestration_run_id'))}"
            )
        if _string(carry.get("recent_similar_request_id")):
            rows.append(
                f"carry similar request: {_string(carry.get('recent_similar_request_id'))}"
            )
        template_count = template_info.get("count")
        if isinstance(template_count, int) and template_count > 0:
            rows.append(f"carry command templates: {template_count}")
    return _compact_lines("Session Continuity", rows)


def render_shell_output(payload: object, *, mode: object = "concise") -> str:
    view = build_shell_view(payload, mode=mode)
    render_mode = _string(view.get("mode")) or "concise"
    lines: List[str] = []
    lines.extend(_render_primary_result(view))
    lines.append("")
    lines.extend(_render_user_response_sections(view, mode=render_mode))
    lines.append("")
    lines.extend(_render_affordances(view, mode=render_mode))
    lines.append("")
    lines.extend(_render_command_templates(view, mode=render_mode))
    lines.append("")
    lines.extend(_render_session_continuity(view, mode=render_mode))
    return "\n".join(line for line in lines if line is not None).rstrip() + "\n"


def _write_line(output_stream: TextIO, text: str = "") -> None:
    output_stream.write(text + "\n")
    output_stream.flush()


def _build_prompt(state: ShellSessionState) -> str:
    continuity = _mapping(state.last_handoff_contract.get("session_continuity"))
    focus = _mapping(continuity.get("focus"))
    tags = []
    if _string(focus.get("task_id")):
        tags.append(f"task:{_string(focus.get('task_id'))}")
    if _string(focus.get("run_id")):
        tags.append(f"run:{_string(focus.get('run_id'))}")
    if _string(focus.get("recovery_entry_id")):
        tags.append("recovery")
    if _string(focus.get("governance_entry_id")):
        tags.append("governance")
    shell_name = "folder-shell"
    if tags:
        return f"{shell_name}[{', '.join(tags)}|{state.mode}]> "
    return f"{shell_name}[{state.mode}]> "


def _render_help_text(state: ShellSessionState) -> str:
    return (
        "Commands:\n"
        "  help                Show this help.\n"
        "  mode concise        Switch to concise rendering.\n"
        "  mode detailed       Switch to detailed rendering.\n"
        "  <number>            Run the numbered command template from the last result.\n"
        "  template <number>   Run the numbered command template from the last result.\n"
        "  template-id <id>    Run the first template that matches a target id.\n"
        "  template-type <t>   Run the first template that matches a template type.\n"
        "  quit / exit         Leave the shell.\n"
        f"Current mode: {state.mode}"
    )


def _current_templates(contract: Mapping[str, object]) -> List[Dict[str, object]]:
    return _list_of_dicts(_mapping(contract.get("command_templates")).get("items"))


def _resolve_template_command(
    contract: Mapping[str, object],
    line: str,
) -> Optional[Dict[str, str]]:
    stripped = _string(line)
    templates = _current_templates(contract)
    if not templates:
        return None

    def build_match(item: Mapping[str, object]) -> Dict[str, str]:
        return {
            "command_text": _string(item.get("command_text")),
            "label": _string(item.get("label")) or _string(item.get("template_type")) or "command",
        }

    lower = stripped.lower()
    if stripped.isdigit():
        index = int(stripped)
        if 1 <= index <= len(templates):
            return build_match(templates[index - 1])
        return None
    if lower.startswith("template "):
        rest = _string(stripped.split(" ", 1)[1])
        if rest.isdigit():
            index = int(rest)
            if 1 <= index <= len(templates):
                return build_match(templates[index - 1])
        return None
    if lower.startswith("template-id "):
        target_id = _string(stripped.split(" ", 1)[1])
        for item in templates:
            if _string(item.get("target_id")) == target_id:
                return build_match(item)
        return None
    if lower.startswith("template-type "):
        template_type = _string(stripped.split(" ", 1)[1])
        for item in templates:
            if _string(item.get("template_type")) == template_type:
                return build_match(item)
        return None
    return None


def _run_shell_request(
    *,
    runner: FolderAgentRunner,
    raw_text: str,
    cwd: str,
    source: str,
    session_id: Optional[str],
    metadata: Optional[Dict[str, object]],
    execute: bool,
    force: bool,
    approve_risky: bool,
) -> Dict[str, object]:
    return runner.run(
        raw_text=raw_text,
        cwd=cwd,
        source=source,
        session_id=session_id,
        metadata=metadata or {},
        execute=execute,
        force=force,
        approve_risky=approve_risky,
        debug_understanding=False,
    )


def run_interactive_shell(
    *,
    runner: Optional[FolderAgentRunner] = None,
    input_stream: Optional[TextIO] = None,
    output_stream: Optional[TextIO] = None,
    cwd: str = ".",
    source: str = "cli_shell",
    session_id: Optional[str] = None,
    metadata: Optional[Dict[str, object]] = None,
    execute: bool = False,
    force: bool = False,
    approve_risky: bool = False,
    mode: object = "concise",
) -> None:
    runtime = runner or FolderAgentRunner()
    reader = input_stream or sys.stdin
    writer = output_stream or sys.stdout
    state = ShellSessionState(mode=normalize_cli_shell_mode(mode))

    _write_line(writer, "Folder agent shell started. Type 'help' for commands, 'quit' to exit.")

    while True:
        writer.write(_build_prompt(state))
        writer.flush()
        line = reader.readline()
        if line == "":
            _write_line(writer, "Exiting shell.")
            return
        raw = _string(line)
        if not raw:
            continue
        lower = raw.lower()
        if lower in {"exit", "quit"}:
            _write_line(writer, "Exiting shell.")
            return
        if lower == "help":
            _write_line(writer, _render_help_text(state))
            continue
        if lower.startswith("mode "):
            next_mode = normalize_cli_shell_mode(raw.split(" ", 1)[1])
            state.mode = next_mode
            _write_line(writer, f"Mode set to {next_mode}.")
            continue

        template_match = _resolve_template_command(state.last_handoff_contract, raw)
        if template_match is not None:
            _write_line(
                writer,
                f"Running template: {template_match['label']} -> {template_match['command_text']}",
            )
            request_text = template_match["command_text"]
            request_source = f"{source}_template"
        elif raw.isdigit() or lower.startswith("template"):
            _write_line(
                writer,
                "No matching command template is available for that reference.",
            )
            continue
        else:
            request_text = raw
            request_source = source

        result = _run_shell_request(
            runner=runtime,
            raw_text=request_text,
            cwd=cwd,
            source=request_source,
            session_id=session_id,
            metadata=metadata,
            execute=execute,
            force=force,
            approve_risky=approve_risky,
        )
        state.last_handoff_contract = extract_shell_handoff_contract(result)
        writer.write(render_shell_output(result, mode=state.mode))
        writer.flush()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="User-facing CLI shell for natural-language folder agent requests."
    )
    parser.add_argument("text", nargs="*", help="Natural-language request.")
    parser.add_argument("--stdin", action="store_true", help="Read the request from standard input.")
    parser.add_argument("--cwd", default=".", help="Base working directory for the request.")
    parser.add_argument("--source", default="cli_shell", help="Request source label.")
    parser.add_argument("--session-id", help="Optional session ID.")
    parser.add_argument("--meta", action="append", help="Extra metadata in key=value form.")
    parser.add_argument("--execute", action="store_true", help="Actually perform mutating actions.")
    parser.add_argument("--force", action="store_true", help="Compatibility flag for delete requests.")
    parser.add_argument("--approve-risky", action="store_true", help="Explicitly approve risky actions.")
    parser.add_argument(
        "--mode",
        choices=sorted(SHELL_RENDER_MODES),
        default="concise",
        help="Shell rendering mode.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run the shell in interactive mode.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    metadata = parse_metadata(args.meta)

    if args.interactive or (not args.text and not args.stdin):
        run_interactive_shell(
            cwd=args.cwd,
            source=args.source,
            session_id=args.session_id,
            metadata=metadata,
            execute=args.execute,
            force=args.force,
            approve_risky=args.approve_risky,
            mode=args.mode,
        )
        return

    raw_text = read_raw_text(args)
    result = _run_shell_request(
        runner=FolderAgentRunner(),
        raw_text=raw_text,
        cwd=args.cwd,
        source=args.source,
        session_id=args.session_id,
        metadata=metadata,
        execute=args.execute,
        force=args.force,
        approve_risky=args.approve_risky,
    )
    print(render_shell_output(result, mode=args.mode), end="")


if __name__ == "__main__":
    main()
