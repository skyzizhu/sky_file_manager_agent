import argparse
import json
import re
from dataclasses import asdict, dataclass
from typing import Dict, Optional

from folder_core.operations import (
    OperationResult,
    create_folder,
    delete_folder,
    list_folders,
    rename_folder,
    resolve_base,
    show_folder,
)

from .input_layer import InputLayer, parse_metadata, read_raw_text


SUPPORTED_ACTIONS = ("list", "show", "create", "rename", "delete")
RISKY_ACTIONS = {"rename", "delete"}


@dataclass(frozen=True)
class AgentIntent:
    action: str
    target: Optional[str] = None
    new_target: Optional[str] = None
    confidence: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class AgentPlan:
    action: str
    base: str
    target: Optional[str]
    new_target: Optional[str]
    force: bool
    dry_run: bool
    requires_confirmation: bool
    summary: str


def _strip_quotes(value: str) -> str:
    return value.strip().strip("'").strip('"').strip()


def infer_intent(text: str) -> AgentIntent:
    normalized = " ".join(text.split())
    lowered = normalized.lower()

    rename_match = re.search(
        r"(?:rename|change)\s+(?:folder\s+)?(?P<old>.+?)\s+(?:to|as)\s+(?P<new>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if rename_match:
        return AgentIntent(
            action="rename",
            target=_strip_quotes(rename_match.group("old")),
            new_target=_strip_quotes(rename_match.group("new")),
            confidence=0.93,
            reason="Matched a rename request with old and new folder names.",
        )

    create_match = re.search(
        r"(?:create|make|add)\s+(?:a\s+)?(?:new\s+)?(?:folder\s+)?(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if create_match:
        return AgentIntent(
            action="create",
            target=_strip_quotes(create_match.group("name")),
            confidence=0.9,
            reason="Matched a create-folder style request.",
        )

    delete_match = re.search(
        r"(?:delete|remove)\s+(?:folder\s+)?(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if delete_match:
        return AgentIntent(
            action="delete",
            target=_strip_quotes(delete_match.group("name")),
            confidence=0.9,
            reason="Matched a delete-folder style request.",
        )

    show_match = re.search(
        r"(?:show|inspect|details?\s+(?:for\s+)?)\s+(?:folder\s+)?(?P<name>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if show_match:
        return AgentIntent(
            action="show",
            target=_strip_quotes(show_match.group("name")),
            confidence=0.86,
            reason="Matched a show-folder style request.",
        )

    if any(keyword in lowered for keyword in ("list", "show folders", "what folders")):
        return AgentIntent(
            action="list",
            confidence=0.82,
            reason="Matched a folder listing request.",
        )

    return AgentIntent(
        action="unknown",
        confidence=0.0,
        reason=(
            "Could not map the request to a supported folder action. "
            f"Supported actions: {', '.join(SUPPORTED_ACTIONS)}."
        ),
    )


def build_plan(intent: AgentIntent, cwd: str, execute: bool, force: bool) -> AgentPlan:
    if intent.action == "unknown":
        raise ValueError(intent.reason)

    base = str(resolve_base(cwd))
    requires_confirmation = intent.action in RISKY_ACTIONS
    summary = f"{intent.action} in {base}"
    if intent.target:
        summary += f" target={intent.target}"
    if intent.new_target:
        summary += f" new_target={intent.new_target}"
    if force:
        summary += " force=True"
    if requires_confirmation:
        summary += " confirmation-required"
    if not execute:
        summary += " (dry-run)"

    return AgentPlan(
        action=intent.action,
        base=base,
        target=intent.target,
        new_target=intent.new_target,
        force=force,
        dry_run=not execute,
        requires_confirmation=requires_confirmation,
        summary=summary,
    )


def _run_operation(plan: AgentPlan) -> OperationResult:
    base = resolve_base(plan.base)
    if plan.action == "list":
        return list_folders(base)
    if plan.action == "show":
        return show_folder(base, plan.target or "")
    if plan.action == "create":
        return create_folder(base, plan.target or "")
    if plan.action == "rename":
        return rename_folder(base, plan.target or "", plan.new_target or "")
    if plan.action == "delete":
        return delete_folder(base, plan.target or "", plan.force)

    return OperationResult(
        action=plan.action,
        success=False,
        message=f"Unsupported plan action: {plan.action}",
    )


def execute_plan(plan: AgentPlan, approve_risky: bool = False) -> Dict[str, object]:
    if plan.dry_run:
        return {
            "status": "dry-run",
            "message": f"Planned action: {plan.summary}",
        }

    if plan.requires_confirmation and not approve_risky:
        return {
            "status": "blocked",
            "message": (
                f"{plan.action} requires explicit approval. "
                "Re-run with --approve-risky to execute this action."
            ),
        }

    result = _run_operation(plan)
    payload: Dict[str, object] = {
        "status": "executed",
        "message": result.message,
        "result": asdict(result),
    }
    if result.action == "list" and result.folders:
        payload["folders"] = result.folders
    return payload


class FolderAgentRunner:
    def __init__(self) -> None:
        self.input_layer = InputLayer()

    def run(
        self,
        raw_text: str,
        cwd: str = ".",
        source: str = "terminal",
        session_id: Optional[str] = None,
        metadata: Optional[Dict[str, str]] = None,
        execute: bool = False,
        force: bool = False,
        approve_risky: bool = False,
    ) -> Dict[str, object]:
        agent_input = self.input_layer.collect(
            raw_text=raw_text,
            cwd=cwd,
            source=source,
            session_id=session_id,
            metadata=metadata,
        )
        intent = infer_intent(agent_input.normalized_text)
        if intent.action == "unknown":
            return {
                "input": asdict(agent_input),
                "intent": asdict(intent),
                "plan": None,
                "execution": {
                    "status": "error",
                    "message": intent.reason,
                },
            }

        plan = build_plan(
            intent=intent,
            cwd=agent_input.cwd,
            execute=execute,
            force=force,
        )
        execution = execute_plan(plan, approve_risky=approve_risky)
        return {
            "input": asdict(agent_input),
            "intent": asdict(intent),
            "plan": asdict(plan),
            "execution": execution,
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Minimal folder agent loop with intent parsing and safe execution."
    )
    parser.add_argument(
        "text",
        nargs="*",
        help="Natural-language request for the folder agent.",
    )
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="Read the request from standard input.",
    )
    parser.add_argument(
        "--cwd",
        default=".",
        help="Base working directory for the request.",
    )
    parser.add_argument(
        "--source",
        default="terminal",
        help="Where the request came from.",
    )
    parser.add_argument(
        "--session-id",
        help="Optional session ID.",
    )
    parser.add_argument(
        "--meta",
        action="append",
        help="Extra metadata in key=value form. Can be repeated.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Actually perform mutating actions. Defaults to dry-run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force recursive deletion for delete requests.",
    )
    parser.add_argument(
        "--approve-risky",
        action="store_true",
        help="Explicitly approve risky actions such as rename and delete.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    raw_text = read_raw_text(args)
    runner = FolderAgentRunner()
    result = runner.run(
        raw_text=raw_text,
        cwd=args.cwd,
        source=args.source,
        session_id=args.session_id,
        metadata=parse_metadata(args.meta),
        execute=args.execute,
        force=args.force,
        approve_risky=args.approve_risky,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
