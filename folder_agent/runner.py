import argparse
import json
import uuid
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

from folder_core.operations import (
    copy_file,
    copy_folder,
    edit_file_content,
    OperationResult,
    undo_last_task,
    create_file,
    create_folder,
    delete_file,
    delete_folder,
    list_files,
    list_folders,
    move_file,
    move_file_to_folder,
    move_folder,
    move_folder_to_folder,
    rename_file,
    rename_folder,
    resolve_base,
    search_files,
    search_folders,
    show_file,
    show_folder,
)

from .input_layer import InputLayer, parse_metadata, read_raw_text
from .intents import AgentIntent, infer_intent
from .planner import PlanStep, PlannerOutput, build_plan as build_planner_output
from .policy import PolicyDecision, PolicyExecutionStep, evaluate_plan
from .understanding import UnderstandingService


@dataclass(frozen=True)
class AgentPlan:
    action: str
    resource_type: str
    base: str
    target: Optional[str]
    new_target: Optional[str]
    filters: Dict[str, object]
    batch_action: Optional[str]
    target_list: List[str]
    selection_source: Optional[str]
    content: Optional[str]
    edit_mode: Optional[str]
    force: bool
    dry_run: bool
    requires_confirmation: bool
    summary: str


def build_plan(intent: AgentIntent, cwd: str, execute: bool, force: bool) -> PlannerOutput:
    return build_planner_output(intent=intent, cwd=cwd, execute=execute, force=force)


def _execution_plan_from_step(step: PolicyExecutionStep) -> AgentPlan:
    return AgentPlan(
        action=step.action,
        resource_type=step.resource_type,
        base=step.base,
        target=step.target,
        new_target=step.new_target,
        filters=step.filters,
        batch_action=step.batch_action,
        target_list=list(step.target_list),
        selection_source=step.selection_source,
        content=step.content,
        edit_mode=step.edit_mode,
        force=step.force,
        dry_run=step.dry_run,
        requires_confirmation=step.requires_confirmation,
        summary=step.summary,
    )


def _run_operation(plan: AgentPlan) -> OperationResult:
    base = resolve_base(plan.base)
    if plan.resource_type == "file":
        if plan.action == "list":
            return list_files(base)
        if plan.action == "show":
            return show_file(base, plan.target or "")
        if plan.action == "create":
            return create_file(base, plan.target or "")
        if plan.action == "rename":
            return rename_file(base, plan.target or "", plan.new_target or "")
        if plan.action == "delete":
            return delete_file(base, plan.target or "", plan.force)
        if plan.action == "copy":
            return copy_file(base, plan.target or "", plan.new_target or "")
        if plan.action == "move":
            return move_file(base, plan.target or "", plan.new_target or "")
        if plan.action == "search":
            return search_files(base, plan.filters)
        if plan.action == "edit":
            return edit_file_content(
                base,
                plan.target or "",
                plan.content or "",
                plan.edit_mode or "",
            )

    if plan.action == "undo":
        return undo_last_task(base)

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
    if plan.action == "copy":
        return copy_folder(base, plan.target or "", plan.new_target or "")
    if plan.action == "move":
        return move_folder(base, plan.target or "", plan.new_target or "")
    if plan.action == "search":
        return search_folders(base, plan.filters)

    return OperationResult(
        action=plan.action,
        success=False,
        message=f"Unsupported plan action: {plan.action}",
    )


def _run_batch_operation(plan: AgentPlan) -> Dict[str, object]:
    base = resolve_base(plan.base)
    if plan.dry_run:
        return {
            "status": "dry-run",
            "message": f"Planned action: {plan.summary}",
        }

    task_id = uuid.uuid4().hex if plan.batch_action == "delete" else None
    item_results: List[Dict[str, object]] = []
    success_count = 0

    for target_name in plan.target_list:
        if plan.batch_action == "delete":
            if plan.resource_type == "file":
                result = delete_file(base, target_name, plan.force, task_id=task_id)
            else:
                result = delete_folder(base, target_name, plan.force, task_id=task_id)
        elif plan.batch_action == "move":
            if plan.resource_type == "file":
                result = move_file_to_folder(base, target_name, plan.new_target or "")
            else:
                result = move_folder_to_folder(base, target_name, plan.new_target or "")
        else:
            result = OperationResult(
                action="batch",
                success=False,
                message=f"Unsupported batch action: {plan.batch_action}",
            )
        if result.success:
            success_count += 1
        item_results.append(asdict(result))

    failed_count = len(item_results) - success_count
    status = "completed" if failed_count == 0 else "partial_failed"
    message = (
        f"Batch {plan.batch_action} finished with {success_count} success(es) and "
        f"{failed_count} failure(s)."
    )
    return {
        "status": status,
        "message": message,
        "result": {
            "success": failed_count == 0,
            "action": "batch",
            "task_id": task_id,
            "resource_type": plan.resource_type,
            "batch_action": plan.batch_action,
            "target_count": len(plan.target_list),
            "completed_count": success_count,
            "failed_count": failed_count,
            "selection_source": plan.selection_source,
        },
        "item_results": item_results,
    }


def execute_plan(plan: AgentPlan) -> Dict[str, object]:
    if plan.action == "batch":
        return _run_batch_operation(plan)
    if plan.dry_run:
        return {
            "status": "dry-run",
            "message": f"Planned action: {plan.summary}",
        }

    result = _run_operation(plan)
    status = "executed" if result.success else "failed"
    payload: Dict[str, object] = {
        "status": status,
        "message": result.message,
        "result": asdict(result),
    }
    if result.action in {"list", "search"}:
        payload["folders"] = result.folders
        payload["files"] = result.files
    return payload


def _step_payload(step: PolicyExecutionStep, execution: Dict[str, object]) -> Dict[str, object]:
    payload = {
        "step_id": step.step_id,
        "action": step.action,
        "resource_type": step.resource_type,
    }
    payload.update(execution)
    return payload


def execute_steps(steps: List[PolicyExecutionStep]) -> Dict[str, object]:
    if not steps:
        return {
            "status": "error",
            "message": "No executable steps were provided.",
        }

    if len(steps) == 1:
        return execute_plan(_execution_plan_from_step(steps[0]))

    if all(step.dry_run for step in steps):
        return {
            "status": "dry-run",
            "message": "Planned multi-step action.",
            "step_results": [
                {
                    "step_id": step.step_id,
                    "action": step.action,
                    "resource_type": step.resource_type,
                    "summary": step.summary,
                }
                for step in steps
            ],
        }

    context: Dict[str, object] = {}
    step_results: List[Dict[str, object]] = []

    for step in steps:
        if step.action == "search":
            search_execution = execute_plan(_execution_plan_from_step(step))
            step_results.append(_step_payload(step, search_execution))
            if search_execution["status"] != "executed":
                return {
                    "status": "failed",
                    "message": search_execution["message"],
                    "step_results": step_results,
                }

            result_payload = search_execution.get("result", {})
            targets = []
            if step.resource_type == "file":
                targets = list(result_payload.get("files", []))
            else:
                targets = list(result_payload.get("folders", []))
            context[step.bind_output or "search_results"] = targets
            if not targets:
                return {
                    "status": "completed_noop",
                    "message": "Search step returned no targets for the next step.",
                    "result": {
                        "success": True,
                        "action": "flow",
                        "completed_count": 0,
                        "failed_count": 0,
                    },
                    "step_results": step_results,
                }
            continue

        if step.action == "batch":
            target_list = list(context.get(step.targets_from, step.target_list))
            batch_plan = AgentPlan(
                action=step.action,
                resource_type=step.resource_type,
                base=step.base,
                target=step.target,
                new_target=step.new_target,
                filters=step.filters,
                batch_action=step.batch_action,
                target_list=target_list,
                selection_source=step.selection_source,
                content=step.content,
                edit_mode=step.edit_mode,
                force=step.force,
                dry_run=step.dry_run,
                requires_confirmation=step.requires_confirmation,
                summary=step.summary,
            )
            batch_execution = execute_plan(batch_plan)
            step_results.append(_step_payload(step, batch_execution))
            batch_execution["step_results"] = step_results
            return batch_execution

        return {
            "status": "failed",
            "message": f"Unsupported multi-step action: {step.action}",
            "step_results": step_results,
        }

    return {
        "status": "failed",
        "message": "Multi-step execution completed without a terminal action.",
        "step_results": step_results,
    }


class FolderAgentRunner:
    def __init__(self, understanding_service: Optional[UnderstandingService] = None) -> None:
        self.input_layer = InputLayer()
        self.understanding_service = understanding_service or UnderstandingService()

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
        debug_understanding: bool = False,
    ) -> Dict[str, object]:
        agent_input = self.input_layer.collect(
            raw_text=raw_text,
            cwd=cwd,
            source=source,
            session_id=session_id,
            metadata=metadata,
        )
        intent, diagnostics = self.understanding_service.understand_with_diagnostics(
            agent_input.normalized_text
        )
        if intent.action == "unknown":
            payload = {
                "input": asdict(agent_input),
                "intent": asdict(intent),
                "plan": None,
                "execution": {
                    "status": "error",
                    "message": intent.reason,
                },
            }
            if debug_understanding:
                payload["understanding"] = diagnostics.to_dict()
            return payload

        plan = build_plan(
            intent=intent,
            cwd=agent_input.cwd,
            execute=execute,
            force=force,
        )
        policy = evaluate_plan(plan, approve_risky=approve_risky)
        if policy.decision == "allow":
            if not policy.normalized_steps and policy.normalized_step is None:
                execution = {
                    "status": "error",
                    "message": "Policy allowed execution without a normalized step.",
                }
            elif policy.normalized_steps:
                execution = execute_steps(policy.normalized_steps)
            else:
                execution = execute_plan(_execution_plan_from_step(policy.normalized_step))
        else:
            execution_status = "blocked" if policy.decision == "block" else policy.decision
            execution = {
                "status": execution_status,
                "message": " ".join(policy.reasons).strip(),
            }
        payload = {
            "input": asdict(agent_input),
            "intent": asdict(intent),
            "plan": asdict(plan),
            "policy": asdict(policy),
            "execution": execution,
        }
        if debug_understanding:
            payload["understanding"] = diagnostics.to_dict()
        return payload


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
        help="Compatibility flag for delete requests. Delete now moves items to trash by default.",
    )
    parser.add_argument(
        "--approve-risky",
        action="store_true",
        help="Explicitly approve risky actions such as rename, delete, move, and edit.",
    )
    parser.add_argument(
        "--debug-understanding",
        action="store_true",
        help="Include understanding source and fallback diagnostics in the JSON output.",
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
        debug_understanding=args.debug_understanding,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
