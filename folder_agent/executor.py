import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from folder_core.operations import (
    MaterializedTaskRequest,
    OperationResult,
    TaskRuntimeRecord,
    append_to_existing_file_content,
    copy_file,
    copy_file_to_folder,
    load_task_runtime,
    copy_folder,
    copy_folder_to_folder,
    create_file,
    create_folder,
    delete_file,
    delete_folder,
    edit_file_content,
    list_files,
    list_folders,
    list_recent_undoable_tasks,
    list_recent_tasks,
    materialize_redo_task_request,
    materialize_task_request,
    move_file,
    move_file_to_folder,
    move_folder,
    move_folder_to_folder,
    preflight_batch_append_files,
    preflight_batch_create_entries,
    preflight_batch_delete_entries,
    preflight_batch_edit_files,
    preflight_batch_transfer_to_folder,
    rename_file,
    rename_folder,
    resolve_base,
    search_files,
    search_folders,
    save_task_runtime,
    show_task_detail,
    task_journal_entries,
    stamp_task_context,
    stamp_task_governance,
    stamp_task_linkage,
    show_file,
    show_folder,
    undo_last_task,
    undo_task,
    write_existing_file_content,
)

from .governance import GovernanceConfig, load_governance_config
from .external_runtime import build_external_interop_report
from .context_layer import (
    as_context_summary,
    build_executor_context_contract,
    build_inherited_context_summary,
    build_pre_execution_context_summary,
    build_planner_context_contract,
    read_task_runtime_context_summary,
)
from .memory_layer import (
    build_memory_health_report,
    build_memory_retention_report,
    build_memory_summary,
    safe_record_task_memory,
)
from .observability import build_health_report, build_metrics_report, show_task_diagnostics
from .orchestration_runtime import (
    build_orchestration_report,
    compensate_orchestration_run,
    confirm_orchestration_receipt,
    retry_orchestration_run,
    show_orchestration_run,
)
from .planner import build_plan as build_planner_output
from .policy import (
    PolicyDecision,
    PolicyExecutionStep,
    evaluate_plan,
    preflight_batch_rename_step,
    revalidate_bound_batch_step,
    revalidate_bound_batch_step_with_governance,
    revalidate_task_control_step,
)
from .structured_request import StructuredRequest
from .system_runtime import (
    build_asset_catalog,
    build_boundary_report,
    build_capacity_report,
    build_distribution_report,
    build_retention_report,
    build_stability_report,
    build_system_dashboard,
    build_system_dashboard_with_memory_exclusions,
)
from .task_catalog import list_rules, list_templates, save_rule, show_rule, show_template
from .workbench import (
    build_activity_view,
    build_governance_dashboard,
    build_inbox_view,
    build_recovery_center,
    build_schedule_dashboard,
    build_user_report,
    build_workbench_report,
)


@dataclass(frozen=True)
class ExecutionTask:
    action: str
    resource_type: str
    steps: List[PolicyExecutionStep] = field(default_factory=list)
    summary: str = ""
    flow_type: str = ""
    dry_run: bool = True
    is_multi_step: bool = False
    governance_risk_level: str = "low"
    governance_policy_profile: str = "balanced"
    governance_confirmation_reasons: List[str] = field(default_factory=list)
    governance_protected_path_hits: List[str] = field(default_factory=list)
    governance_approval_granted: bool = False
    runtime_context_summary: Dict[str, object] = field(default_factory=dict)


@dataclass
class ExecutionContext:
    bindings: Dict[str, object] = field(default_factory=dict)
    step_results: List["StepExecutionResult"] = field(default_factory=list)


@dataclass(frozen=True)
class StepExecutionResult:
    step_id: str
    action: str
    resource_type: str
    status: str
    message: str
    summary: str
    result: Dict[str, object] = field(default_factory=dict)
    folders: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    item_results: List[Dict[str, object]] = field(default_factory=list)

    def to_payload(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "step_id": self.step_id,
            "action": self.action,
            "resource_type": self.resource_type,
            "status": self.status,
            "outcome": _status_outcome(self.status),
            "message": self.message,
        }
        if self.summary:
            payload["summary"] = self.summary
        if self.result:
            payload["result"] = self.result
        if self.folders:
            payload["folders"] = self.folders
        if self.files:
            payload["files"] = self.files
        if self.item_results:
            payload["item_results"] = self.item_results
        return payload


@dataclass(frozen=True)
class TaskExecutionResult:
    status: str
    message: str
    result: Dict[str, object] = field(default_factory=dict)
    step_results: List[StepExecutionResult] = field(default_factory=list)
    folders: List[str] = field(default_factory=list)
    files: List[str] = field(default_factory=list)
    item_results: List[Dict[str, object]] = field(default_factory=list)

    def to_payload(self) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "status": self.status,
            "outcome": _status_outcome(self.status),
            "message": self.message,
        }
        if self.result:
            payload["result"] = self.result
        if self.folders:
            payload["folders"] = self.folders
        if self.files:
            payload["files"] = self.files
        if self.item_results:
            payload["item_results"] = self.item_results
        if self.step_results:
            payload["step_results"] = [step.to_payload() for step in self.step_results]
        return payload


def _status_outcome(status: str) -> str:
    if status == "completed_noop":
        return "no_match"
    if status == "blocked":
        return "blocked"
    if status == "partial_failed":
        return "partial_success"
    if status in {"failed", "error"}:
        return "execution_failed"
    if status in {"executed", "completed", "dry-run"}:
        return "success"
    return "unknown"


def _task_base(task: ExecutionTask) -> Path:
    if not task.steps:
        return resolve_base(".")
    return resolve_base(task.steps[0].base)


def _runtime_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def _exclude_destination_descendants(targets: List[str], destination: Optional[str]) -> List[str]:
    if not destination:
        return list(targets)
    destination_parts = Path(destination).parts
    if not destination_parts:
        return list(targets)
    filtered: List[str] = []
    for target in targets:
        target_parts = Path(target).parts
        if (
            len(target_parts) > len(destination_parts)
            and tuple(target_parts[: len(destination_parts)]) == tuple(destination_parts)
        ):
            continue
        filtered.append(target)
    return filtered


def _task_is_mutating(task: ExecutionTask) -> bool:
    if task.dry_run:
        return False
    for step in task.steps:
        if step.action == "batch" and step.batch_action in {"create", "delete", "move", "copy", "rename", "edit"}:
            return True
        if step.action in {"create", "delete", "rename", "move", "copy", "edit", "undo"}:
            return True
    return False


def _task_runtime_record(
    *,
    task_id: str,
    task: ExecutionTask,
    status: str,
    message: str,
    current_step_index: int,
    context: ExecutionContext,
    result: Optional[Dict[str, object]] = None,
    created_at: Optional[str] = None,
    rolled_back_at: Optional[str] = None,
) -> TaskRuntimeRecord:
    timestamp = _runtime_timestamp()
    created_value = created_at or timestamp
    return TaskRuntimeRecord(
        task_id=task_id,
        base_path=str(_task_base(task)),
        action=task.action,
        resource_type=task.resource_type,
        flow_type=task.flow_type,
        summary=task.summary,
        dry_run=task.dry_run,
        is_multi_step=task.is_multi_step,
        status=status,
        message=message,
        created_at=created_value,
        updated_at=timestamp,
        current_step_index=current_step_index,
        total_steps=len(task.steps),
        bindings=dict(context.bindings),
        step_results=[step_result.to_payload() for step_result in context.step_results],
        serialized_task=asdict(task),
        result=dict(result or {}),
        governance_risk_level=task.governance_risk_level,
        governance_policy_profile=task.governance_policy_profile,
        governance_confirmation_reasons=list(task.governance_confirmation_reasons),
        governance_protected_path_hits=list(task.governance_protected_path_hits),
        rollback_supported=_task_is_mutating(task) and bool(task_journal_entries(_task_base(task), task_id)),
        rolled_back_at=rolled_back_at,
        runtime_context_summary=dict(task.runtime_context_summary),
    )


def _persist_task_runtime(
    *,
    task_id: str,
    task: ExecutionTask,
    status: str,
    message: str,
    current_step_index: int,
    context: ExecutionContext,
    result: Optional[Dict[str, object]] = None,
    created_at: Optional[str] = None,
    rolled_back_at: Optional[str] = None,
) -> None:
    runtime_record = _task_runtime_record(
        task_id=task_id,
        task=task,
        status=status,
        message=message,
        current_step_index=current_step_index,
        context=context,
        result=result,
        created_at=created_at,
        rolled_back_at=rolled_back_at,
    )
    save_task_runtime(
        _task_base(task),
        runtime_record,
    )
    safe_record_task_memory(_task_base(task), runtime_record)


def _step_result_from_payload(payload: Dict[str, object]) -> StepExecutionResult:
    return StepExecutionResult(
        step_id=str(payload.get("step_id", "")),
        action=str(payload.get("action", "")),
        resource_type=str(payload.get("resource_type", "")),
        status=str(payload.get("status", "")),
        message=str(payload.get("message", "")),
        summary=str(payload.get("summary", "")),
        result=dict(payload.get("result", {})) if isinstance(payload.get("result"), dict) else {},
        folders=list(payload.get("folders", [])) if isinstance(payload.get("folders"), list) else [],
        files=list(payload.get("files", [])) if isinstance(payload.get("files"), list) else [],
        item_results=list(payload.get("item_results", [])) if isinstance(payload.get("item_results"), list) else [],
    )


def _deserialize_policy_step(payload: Dict[str, object]) -> PolicyExecutionStep:
    return PolicyExecutionStep(**payload)


def _deserialize_execution_task(payload: Dict[str, object]) -> ExecutionTask:
    steps = [_deserialize_policy_step(step) for step in payload.get("steps", [])]
    return ExecutionTask(
        action=str(payload.get("action", "")),
        resource_type=str(payload.get("resource_type", "")),
        steps=steps,
        summary=str(payload.get("summary", "")),
        flow_type=str(payload.get("flow_type", "")),
        dry_run=bool(payload.get("dry_run", True)),
        is_multi_step=bool(payload.get("is_multi_step", False)),
        governance_risk_level=str(payload.get("governance_risk_level", "low")),
        governance_policy_profile=str(payload.get("governance_policy_profile", "balanced")),
        governance_confirmation_reasons=list(payload.get("governance_confirmation_reasons", [])),
        governance_protected_path_hits=list(payload.get("governance_protected_path_hits", [])),
        governance_approval_granted=bool(payload.get("governance_approval_granted", False)),
        runtime_context_summary=as_context_summary(payload.get("runtime_context_summary")),
    )


def build_execution_task(
    steps: List[PolicyExecutionStep],
    *,
    policy_decision: Optional[PolicyDecision] = None,
    runtime_context_summary: Optional[Dict[str, object]] = None,
) -> ExecutionTask:
    normalized_runtime_context = as_context_summary(runtime_context_summary)
    executor_contract = build_executor_context_contract(normalized_runtime_context)
    first_step = steps[0] if steps else None
    is_multi_step = len(steps) > 1
    action = first_step.action if first_step is not None else ""
    flow_type = ""
    summary = first_step.summary if first_step is not None else ""
    if is_multi_step and len(steps) >= 2:
        batch_step = steps[1]
        if first_step is not None and first_step.action == "search" and batch_step.action == "batch":
            action = "flow"
            if batch_step.batch_action in {"move", "delete", "copy", "rename", "edit"}:
                if batch_step.batch_action == "edit" and batch_step.edit_mode == "replace":
                    flow_type = "search_then_edit_replace"
                elif batch_step.batch_action == "edit" and batch_step.edit_mode == "write":
                    flow_type = "search_then_edit_write"
                else:
                    flow_type = f"search_then_{batch_step.batch_action}"
            summary = " -> ".join(step.summary for step in steps if step.summary)
    return ExecutionTask(
        action=action,
        resource_type=first_step.resource_type if first_step is not None else "",
        steps=list(steps),
        summary=summary,
        flow_type=flow_type,
        dry_run=all(step.dry_run for step in steps) if steps else True,
        is_multi_step=is_multi_step,
        governance_risk_level=(
            policy_decision.effective_risk_level if policy_decision is not None else "low"
        ),
        governance_policy_profile=(
            policy_decision.policy_profile if policy_decision is not None else "balanced"
        ),
        governance_confirmation_reasons=list(
            policy_decision.confirmation.get("why_risky", [])
            if policy_decision is not None
            else []
        ),
        governance_protected_path_hits=list(
            policy_decision.protected_path_hits if policy_decision is not None else []
        ),
        governance_approval_granted=(
            executor_contract.approval_granted
            if runtime_context_summary is not None
            else bool(
                policy_decision is not None
                and policy_decision.decision == "allow"
                and policy_decision.requires_confirmation
            )
        ),
        runtime_context_summary=normalized_runtime_context,
    )


def _allows_bound_edit_mode(task: ExecutionTask, expected_mode: str) -> bool:
    if len(task.steps) != 2 or not task.is_multi_step:
        return False

    search_step, batch_step = task.steps
    if search_step.action != "search" or batch_step.action != "batch":
        return False
    if search_step.resource_type != "file" or batch_step.resource_type != "file":
        return False
    if search_step.resource_type != batch_step.resource_type:
        return False
    if search_step.base != batch_step.base:
        return False
    if search_step.bind_output != "search_results":
        return False
    if batch_step.targets_from != "search_results":
        return False
    if batch_step.selection_source != "bound_search_results":
        return False
    if batch_step.batch_action != "edit" or batch_step.edit_mode != expected_mode:
        return False
    if batch_step.new_target is not None:
        return False
    if batch_step.content is None or batch_step.content == "":
        return False
    if dict(search_step.filters) != dict(batch_step.filters):
        return False

    return True


def _structured_request_from_materialized(
    materialized: MaterializedTaskRequest,
) -> StructuredRequest:
    return StructuredRequest(
        schema_version="1.0",
        action=materialized.action,
        resource_type=materialized.resource_type,
        target=materialized.target,
        new_target=materialized.new_target,
        filters=dict(materialized.filters),
        flow_type=materialized.flow_type,
        batch_action=materialized.batch_action,
        batch_targets=list(materialized.batch_targets),
        rename_template=materialized.rename_template,
        content=materialized.content,
        edit_mode=materialized.edit_mode,
    )


def _stamp_task_governance_metadata(base: str, task_id: Optional[str], task: ExecutionTask) -> None:
    if not isinstance(task_id, str) or not task_id:
        return
    stamp_task_governance(
        resolve_base(base),
        task_id=task_id,
        risk_level=task.governance_risk_level,
        policy_profile=task.governance_policy_profile,
        confirmation_reasons=list(task.governance_confirmation_reasons),
        protected_path_hits=list(task.governance_protected_path_hits),
    )


def _extract_task_id_from_payload(payload: Dict[str, object]) -> Optional[str]:
    result = payload.get("result")
    if isinstance(result, dict):
        task_id = result.get("task_id")
        if isinstance(task_id, str) and task_id:
            return task_id
    for step_payload in reversed(payload.get("step_results", [])):
        if not isinstance(step_payload, dict):
            continue
        nested_result = step_payload.get("result")
        if isinstance(nested_result, dict):
            task_id = nested_result.get("task_id")
            if isinstance(task_id, str) and task_id:
                return task_id
    return None


def _preview_single_operation(step: PolicyExecutionStep) -> Dict[str, object]:
    base = resolve_base(step.base)
    payload: Dict[str, object] = {
        "step_id": step.step_id,
        "action": step.action,
        "resource_type": step.resource_type,
        "executable": True,
        "issues": [],
    }
    if step.resource_type == "file":
        target_name = step.target or ""
        target_path = base / target_name if target_name else base
        if step.action == "create":
            payload["target"] = target_name
            payload["target_exists"] = target_path.exists()
            if target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target already exists: {target_path}")
        elif step.action == "delete":
            payload["target"] = target_name
            payload["target_exists"] = target_path.exists()
            if not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target does not exist: {target_path}")
            elif not target_path.is_file():
                payload["executable"] = False
                payload["issues"].append(f"Target is not a file: {target_path}")
        elif step.action in {"rename", "move", "copy"}:
            destination_name = step.new_target or ""
            destination_path = base / destination_name if destination_name else base
            payload["source"] = target_name
            payload["destination"] = destination_name
            payload["source_exists"] = target_path.exists()
            payload["destination_exists"] = destination_path.exists()
            if not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Source does not exist: {target_path}")
            elif not target_path.is_file():
                payload["executable"] = False
                payload["issues"].append(f"Source is not a file: {target_path}")
            if destination_name and destination_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Destination already exists: {destination_path}")
        elif step.action == "edit":
            payload["target"] = target_name
            payload["target_exists"] = target_path.exists()
            payload["edit_mode"] = step.edit_mode
            if step.edit_mode in {"append", "replace"} and not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target does not exist: {target_path}")
            if step.edit_mode == "write" and step.filters.get("existing_only") and not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target does not exist: {target_path}")
    elif step.resource_type == "folder":
        target_name = step.target or ""
        target_path = base / target_name if target_name else base
        if step.action == "create":
            payload["target"] = target_name
            payload["target_exists"] = target_path.exists()
            if target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target already exists: {target_path}")
        elif step.action == "delete":
            payload["target"] = target_name
            payload["target_exists"] = target_path.exists()
            if not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Target does not exist: {target_path}")
            elif not target_path.is_dir():
                payload["executable"] = False
                payload["issues"].append(f"Target is not a folder: {target_path}")
        elif step.action in {"rename", "move", "copy"}:
            destination_name = step.new_target or ""
            destination_path = base / destination_name if destination_name else base
            payload["source"] = target_name
            payload["destination"] = destination_name
            payload["source_exists"] = target_path.exists()
            payload["destination_exists"] = destination_path.exists()
            if not target_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Source does not exist: {target_path}")
            elif not target_path.is_dir():
                payload["executable"] = False
                payload["issues"].append(f"Source is not a folder: {target_path}")
            if destination_name and destination_path.exists():
                payload["executable"] = False
                payload["issues"].append(f"Destination already exists: {destination_path}")
    return payload


def _preview_execution_task(
    task: ExecutionTask,
    *,
    governance_config: Optional[GovernanceConfig] = None,
) -> Dict[str, object]:
    governance_config = governance_config or load_governance_config()
    pre_execution_context = build_pre_execution_context_summary(task.runtime_context_summary)
    allow_bound_replace = _allows_bound_edit_mode(task, "replace")
    allow_bound_write = _allows_bound_edit_mode(task, "write")
    previews: List[Dict[str, object]] = []
    bindings: Dict[str, object] = {}
    executable = True
    reasons: List[str] = []

    for step in task.steps:
        if step.action == "search":
            base = resolve_base(step.base)
            result = search_files(base, step.filters) if step.resource_type == "file" else search_folders(base, step.filters)
            targets = result.files if step.resource_type == "file" else result.folders
            bindings[step.bind_output] = list(targets)
            step_preview = {
                "step_id": step.step_id,
                "action": "search",
                "resource_type": step.resource_type,
                "matched_targets": list(targets),
                "target_count": len(targets),
                "executable": True,
                "issues": [],
            }
            previews.append(step_preview)
            if task.is_multi_step and not targets:
                return {
                    "status": "completed_noop",
                    "executable": True,
                    "reasons": [],
                    "pre_execution_context": pre_execution_context,
                    "step_previews": previews,
                }
            continue

        if step.action == "batch":
            target_list = list(step.target_list)
            if step.targets_from:
                target_list = list(bindings.get(step.targets_from, []))
            rebound_decision = revalidate_bound_batch_step(
                step,
                target_list,
                allow_bound_replace=allow_bound_replace,
                allow_bound_write=allow_bound_write,
                max_batch_item_count=governance_config.budgets.max_batch_item_count,
            )
            issues: List[str] = []
            step_executable = True
            if rebound_decision is not None:
                step_executable = False
                issues.extend(rebound_decision.reasons)
            elif step.batch_action == "create":
                preflight = preflight_batch_create_entries(
                    resolve_base(step.base),
                    target_list,
                    step.resource_type,
                )
                if not preflight.success:
                    step_executable = False
                    issues.append(preflight.message)
            elif step.batch_action == "edit":
                preflight = preflight_batch_edit_files(
                    resolve_base(step.base),
                    target_list,
                    step.content or "",
                    step.edit_mode or "",
                    allow_missing_for_write=not (
                        allow_bound_write and step.selection_source == "bound_search_results"
                    ) and not bool(step.filters.get("existing_only")),
                )
                if not preflight.success:
                    step_executable = False
                    issues.append(preflight.message)
            elif step.batch_action == "rename":
                _, rename_decision = preflight_batch_rename_step(replace(step, target_list=list(target_list)))
                if rename_decision is not None:
                    step_executable = False
                    issues.extend(rename_decision.reasons)

            previews.append(
                {
                    "step_id": step.step_id,
                    "action": "batch",
                    "resource_type": step.resource_type,
                    "batch_action": step.batch_action,
                    "target_list": list(target_list),
                    "target_count": len(target_list),
                    "executable": step_executable,
                    "issues": issues,
                }
            )
            if not step_executable:
                executable = False
                reasons.extend(issues)
        else:
            step_preview = _preview_single_operation(step)
            previews.append(step_preview)
            if not step_preview["executable"]:
                executable = False
                reasons.extend(step_preview["issues"])

    return {
        "status": "ready" if executable else "blocked",
        "executable": executable,
        "reasons": reasons,
        "pre_execution_context": pre_execution_context,
        "step_previews": previews,
    }


def _materialize_control_request(
    step: PolicyExecutionStep,
) -> tuple[Optional[MaterializedTaskRequest], Optional[TaskExecutionResult]]:
    base = resolve_base(step.base)
    if step.action == "redo":
        materialized, error = materialize_redo_task_request(
            base,
            task_id=None if step.target == "last_undone" else (step.target or ""),
            explicit=step.target != "last_undone",
        )
    else:
        materialized, error = materialize_task_request(base, step.target or "")

    if error is not None or materialized is None:
        return None, TaskExecutionResult(
            status="failed",
            message=error.message if error is not None else f"Failed to materialize {step.action} request.",
            result=asdict(error) if error is not None else {},
            step_results=[
                StepExecutionResult(
                    step_id=step.step_id,
                    action=step.action,
                    resource_type=step.resource_type,
                    status="failed",
                    message=error.message if error is not None else f"Failed to materialize {step.action} request.",
                    summary=step.summary,
                    result=asdict(error) if error is not None else {},
                )
            ],
        )
    return materialized, None


def _execute_task_control(
    step: PolicyExecutionStep,
    *,
    preview: bool,
    governance_config: GovernanceConfig,
    current_task: Optional[ExecutionTask] = None,
) -> TaskExecutionResult:
    base = resolve_base(step.base)
    materialized, error_result = _materialize_control_request(step)
    if error_result is not None or materialized is None:
        return error_result or TaskExecutionResult(status="failed", message="Task control materialization failed.")

    inner_request = _structured_request_from_materialized(materialized)
    source_runtime = load_task_runtime(base, materialized.source_task_id)
    source_context_summary = (
        read_task_runtime_context_summary(source_runtime.to_dict())
        if source_runtime is not None
        else {}
    )
    current_context_summary = (
        current_task.runtime_context_summary
        if current_task is not None
        else {}
    )
    inherited_context_summary = build_inherited_context_summary(
        current_summary=current_context_summary,
        source_summary=source_context_summary,
        action=inner_request.action,
        resource_type=inner_request.resource_type,
        flow_type=inner_request.flow_type,
        target=inner_request.target,
        execute_requested=not preview,
        effective_execute=not preview,
        force=step.force,
        approve_risky=True,
        relation_type="redo" if step.action == "redo" else "replay",
        source_task_id=materialized.source_task_id,
    )
    planner_contract = build_planner_context_contract(inherited_context_summary)
    inner_plan = build_planner_output(
        request=inner_request,
        cwd=step.base,
        execute=planner_contract.execute,
        force=planner_contract.force,
    )
    inner_policy = evaluate_plan(
        inner_plan,
        context_summary=inherited_context_summary,
        governance_config=governance_config,
    )
    if inner_policy.decision != "allow":
        message = " ".join(inner_policy.reasons).strip() or f"{step.action.title()} is blocked by policy."
        return TaskExecutionResult(
            status="blocked" if inner_policy.decision == "block" else inner_policy.decision,
            message=message,
            result={
                "control_action": step.action,
                "source_task_id": materialized.source_task_id,
                "materialized_request": materialized.to_dict(),
                "materialized_plan": asdict(inner_plan),
                "materialized_policy": asdict(inner_policy),
            },
            step_results=[
                StepExecutionResult(
                    step_id=step.step_id,
                    action=step.action,
                    resource_type=step.resource_type,
                    status="blocked" if inner_policy.decision == "block" else inner_policy.decision,
                    message=message,
                    summary=step.summary,
                    result={
                        "control_action": step.action,
                        "source_task_id": materialized.source_task_id,
                    },
                )
            ],
        )
    inner_task = build_execution_task(
        inner_policy.normalized_steps,
        policy_decision=inner_policy,
        runtime_context_summary=build_inherited_context_summary(
            current_summary=inherited_context_summary,
            source_summary=source_context_summary,
            decision=inner_policy.decision,
            policy_profile=inner_policy.policy_profile,
            effective_risk_level=inner_policy.effective_risk_level,
            requires_confirmation=inner_policy.requires_confirmation,
            approval_granted=bool(
                inner_policy.decision == "allow" and inner_policy.requires_confirmation
            ),
            protected_path_hits=inner_policy.protected_path_hits,
            collaboration=inner_policy.confirmation.get("collaboration", {}),
            relation_type="redo" if step.action == "redo" else "replay",
            source_task_id=materialized.source_task_id,
        ),
    )
    if materialized.existing_only:
        adjusted_steps = [
            replace(
                inner_step,
                filters={**inner_step.filters, "existing_only": True},
            )
            if inner_step.action in {"edit", "batch"}
            else inner_step
            for inner_step in inner_task.steps
        ]
        inner_task = replace(inner_task, steps=adjusted_steps)

    if preview:
        preview_payload = _preview_execution_task(
            inner_task,
            governance_config=governance_config,
        )
        message = (
            f"Previewed {step.action} for task {materialized.source_task_id}."
            if preview_payload["status"] != "completed_noop"
            else f"{step.action.title()} preview completed with no matching targets."
        )
        return TaskExecutionResult(
            status="dry-run" if preview_payload["status"] != "completed_noop" else "completed_noop",
            message=message,
            result={
                "control_action": step.action,
                "source_task_id": materialized.source_task_id,
                "materialized_request": materialized.to_dict(),
                "materialized_plan": asdict(inner_plan),
                "materialized_policy": asdict(inner_policy),
                "preview": preview_payload,
            },
            step_results=[
                StepExecutionResult(
                    step_id=step.step_id,
                    action=step.action,
                    resource_type=step.resource_type,
                    status="dry-run" if preview_payload["status"] != "completed_noop" else "completed_noop",
                    message=message,
                    summary=step.summary,
                    result={
                        "control_action": step.action,
                        "source_task_id": materialized.source_task_id,
                        "preview": preview_payload,
                    },
                )
            ],
        )

    nested_result = execute_task(inner_task, governance_config=governance_config)
    nested_payload = nested_result.to_payload()
    new_task_id = _extract_task_id_from_payload(nested_payload)
    if new_task_id:
        stamp_task_context(
            resolve_base(step.base),
            task_id=new_task_id,
            flow_type=materialized.flow_type,
            rename_template=materialized.rename_template,
        )
        stamp_task_linkage(
            resolve_base(step.base),
            task_id=new_task_id,
            relation="redo" if step.action == "redo" else "replay",
            source_task_id=materialized.source_task_id,
        )
        _stamp_task_governance_metadata(step.base, new_task_id, inner_task)
        nested_payload = nested_result.to_payload()

    message = (
        f"{step.action.title()} executed for task {materialized.source_task_id}."
        if nested_result.status in {"executed", "completed", "partial_failed", "completed_noop"}
        else nested_result.message
    )
    result_payload: Dict[str, Any] = {
        "control_action": step.action,
        "source_task_id": materialized.source_task_id,
        "materialized_request": materialized.to_dict(),
        "materialized_plan": asdict(inner_plan),
        "materialized_policy": asdict(inner_policy),
        "replayed_execution": nested_payload,
    }
    if new_task_id:
        result_payload["task_id"] = new_task_id

    return TaskExecutionResult(
        status=nested_result.status,
        message=message,
        result=result_payload,
        folders=list(nested_result.folders),
        files=list(nested_result.files),
        item_results=list(nested_result.item_results),
        step_results=[
            StepExecutionResult(
                step_id=step.step_id,
                action=step.action,
                resource_type=step.resource_type,
                status=nested_result.status,
                message=message,
                summary=step.summary,
                result=result_payload,
            )
        ],
    )


def _operation_result_to_step_result(
    step: PolicyExecutionStep,
    operation_result: OperationResult,
) -> StepExecutionResult:
    status = "executed" if operation_result.success else "failed"
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        resource_type=step.resource_type,
        status=status,
        message=operation_result.message,
        summary=step.summary,
        result=asdict(operation_result),
        folders=list(operation_result.folders),
        files=list(operation_result.files),
    )


def _dry_run_step_result(step: PolicyExecutionStep) -> StepExecutionResult:
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        resource_type=step.resource_type,
        status="dry-run",
        message=f"Planned action: {step.summary}",
        summary=step.summary,
    )


def _policy_decision_to_step_result(
    step: PolicyExecutionStep,
    target_count: int,
    decision_status: str,
    message: str,
) -> StepExecutionResult:
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        resource_type=step.resource_type,
        status=decision_status,
        message=message,
        summary=step.summary,
        result={
            "success": False,
            "action": "batch",
            "task_id": None,
            "resource_type": step.resource_type,
            "batch_action": step.batch_action,
            "target_count": target_count,
            "completed_count": 0,
            "failed_count": target_count,
            "selection_source": step.selection_source,
        },
    )


def _run_single_operation(
    step: PolicyExecutionStep,
    *,
    task_id: Optional[str] = None,
    runtime_context_summary: Optional[Dict[str, object]] = None,
) -> OperationResult:
    base = resolve_base(step.base)
    execution_contract = build_executor_context_contract(runtime_context_summary or {})
    if step.resource_type == "task":
        if step.action == "list":
            if step.target == "recent_undoable":
                return list_recent_undoable_tasks(base, action=step.action)
            return list_recent_tasks(base, action=step.action)
        if step.action == "show":
            if step.target == "recent_undoable":
                return list_recent_undoable_tasks(base, action=step.action)
            if step.target == "recent_all":
                return list_recent_tasks(base, action=step.action)
            return show_task_detail(base, step.target or "")
        if step.action == "undo":
            if step.target == "last":
                return undo_last_task(base)
            return undo_task(base, step.target or "")

    if step.resource_type == "diagnostic":
        operational_request_id = execution_contract.request_id
        operational_task_id = task_id or ""
        operational_run_id = getattr(execution_contract, "orchestration_run_id", "")
        if step.action == "show":
            if step.target == "health":
                return build_health_report(base)
            if step.target == "metrics":
                return build_metrics_report(base)
            if step.target == "memory":
                return build_memory_summary(
                    base,
                    exclude_request_id=operational_request_id,
                    exclude_task_id=operational_task_id,
                    exclude_run_id=operational_run_id,
                )
            if step.target == "memory_health":
                return build_memory_health_report(
                    base,
                    exclude_request_id=operational_request_id,
                    exclude_task_id=operational_task_id,
                    exclude_run_id=operational_run_id,
                )
            if step.target == "memory_retention":
                return build_memory_retention_report(
                    base,
                    exclude_request_id=operational_request_id,
                    exclude_task_id=operational_task_id,
                    exclude_run_id=operational_run_id,
                )
            if step.target == "system":
                return build_system_dashboard_with_memory_exclusions(
                    base,
                    exclude_request_id=operational_request_id,
                    exclude_task_id=operational_task_id,
                    exclude_run_id=operational_run_id,
                )
            if step.target == "capacity":
                return build_capacity_report(base)
            if step.target == "assets":
                return build_asset_catalog(base)
            if step.target == "retention":
                return build_retention_report(base)
            if step.target == "boundaries":
                return build_boundary_report(base)
            if step.target == "distribution":
                return build_distribution_report(base)
            if step.target == "stability":
                return build_stability_report(base)
            if step.target == "workbench":
                return build_workbench_report(base)
            if step.target == "inbox":
                return build_inbox_view(base)
            if step.target == "activity":
                return build_activity_view(base)
            if step.target == "recovery":
                return build_recovery_center(base)
            if step.target == "schedule":
                return build_schedule_dashboard(base)
            if step.target == "governance":
                return build_governance_dashboard(base)
            if step.target in {"interop", "connectors", "external"}:
                return build_external_interop_report(base)
            if step.target in {"orchestration", "orchestrations", "chains"}:
                return build_orchestration_report(base)
            if step.target == "report":
                return build_user_report(base)
            return show_task_diagnostics(base, step.target or "")

    if step.resource_type == "rule":
        if step.action == "list":
            return list_rules(base)
        if step.action == "show":
            return show_rule(base, step.target or "")
        if step.action == "create":
            return save_rule(base, step.target or "", step.content or "")

    if step.resource_type == "template":
        if step.action == "list":
            return list_templates(base)
        if step.action == "show":
            return show_template(base, step.target or "")

    if step.resource_type == "orchestration":
        if step.action == "show":
            return show_orchestration_run(base, step.target or "")
        if step.action == "retry":
            return retry_orchestration_run(base, step.target or "")
        if step.action == "compensate":
            return compensate_orchestration_run(
                base,
                step.target or "",
                approve=execution_contract.approval_granted,
            )
        if step.action == "confirm":
            return confirm_orchestration_receipt(base, step.target or "")

    if step.resource_type == "file":
        if step.action == "list":
            return list_files(base)
        if step.action == "show":
            return show_file(base, step.target or "")
        if step.action == "create":
            return create_file(base, step.target or "", task_id=task_id)
        if step.action == "rename":
            return rename_file(
                base,
                step.target or "",
                step.new_target or "",
                task_id=task_id,
            )
        if step.action == "delete":
            return delete_file(base, step.target or "", step.force, task_id=task_id)
        if step.action == "copy":
            return copy_file(base, step.target or "", step.new_target or "", task_id=task_id)
        if step.action == "move":
            return move_file(base, step.target or "", step.new_target or "", task_id=task_id)
        if step.action == "search":
            return search_files(base, step.filters)
        if step.action == "edit":
            return edit_file_content(
                base,
                step.target or "",
                step.content or "",
                step.edit_mode or "",
                task_id=task_id,
            )

    if step.action == "list":
        return list_folders(base)
    if step.action == "show":
        return show_folder(base, step.target or "")
    if step.action == "create":
        return create_folder(base, step.target or "", task_id=task_id)
    if step.action == "rename":
        return rename_folder(
            base,
            step.target or "",
            step.new_target or "",
            task_id=task_id,
        )
    if step.action == "delete":
        return delete_folder(base, step.target or "", step.force, task_id=task_id)
    if step.action == "copy":
        return copy_folder(base, step.target or "", step.new_target or "", task_id=task_id)
    if step.action == "move":
        return move_folder(base, step.target or "", step.new_target or "", task_id=task_id)
    if step.action == "search":
        return search_folders(base, step.filters)

    return OperationResult(
        action=step.action,
        success=False,
        message=f"Unsupported plan action: {step.action}",
    )


def _run_batch_step(
    step: PolicyExecutionStep,
    target_list: List[str],
    *,
    task_id: Optional[str] = None,
    allow_bound_replace: bool = False,
    allow_bound_write: bool = False,
    max_batch_item_count: int = 20,
) -> StepExecutionResult:
    if step.dry_run:
        return _dry_run_step_result(step)

    base = resolve_base(step.base)
    task_id = task_id or (
        uuid.uuid4().hex
        if step.batch_action in {"create", "delete", "rename", "move", "edit", "copy"}
        else None
    )
    item_results: List[Dict[str, object]] = []
    success_count = 0

    if not target_list:
        return _policy_decision_to_step_result(
            step,
            0,
            "blocked",
            "Batch plan resolved to an empty target list.",
        )

    if step.batch_action == "create":
        rebound_step = replace(step, target_list=list(target_list))
        rebound_decision = revalidate_bound_batch_step(
            rebound_step,
            target_list,
            allow_bound_replace=allow_bound_replace,
            allow_bound_write=allow_bound_write,
            max_batch_item_count=max_batch_item_count,
        )
        if rebound_decision is not None:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked" if rebound_decision.decision == "block" else rebound_decision.decision,
                " ".join(rebound_decision.reasons).strip(),
            )

        preflight_result = preflight_batch_create_entries(
            base,
            target_list,
            rebound_step.resource_type,
        )
        if not preflight_result.success:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked",
                preflight_result.message,
            )

    if step.batch_action == "rename":
        rebound_step = replace(step, target_list=list(target_list))
        rebound_decision = revalidate_bound_batch_step(
            rebound_step,
            target_list,
            allow_bound_replace=allow_bound_replace,
            allow_bound_write=allow_bound_write,
            max_batch_item_count=max_batch_item_count,
        )
        if rebound_decision is not None:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked" if rebound_decision.decision == "block" else rebound_decision.decision,
                " ".join(rebound_decision.reasons).strip(),
            )

        rename_mappings, rename_decision = preflight_batch_rename_step(rebound_step)
        if rename_decision is not None:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked" if rename_decision.decision == "block" else rename_decision.decision,
                " ".join(rename_decision.reasons).strip(),
            )

        for source_name, generated_name in rename_mappings:
            if rebound_step.resource_type == "file":
                result = rename_file(
                    base,
                    source_name,
                    generated_name,
                    task_id=task_id,
                )
            else:
                result = rename_folder(
                    base,
                    source_name,
                    generated_name,
                    task_id=task_id,
                )
            if result.success:
                success_count += 1
            item_results.append(asdict(result))

        failed_count = len(item_results) - success_count
        status = "completed" if failed_count == 0 else "partial_failed"
        message = (
            f"Batch {step.batch_action} finished with {success_count} success(es) and "
            f"{failed_count} failure(s)."
        )
        return StepExecutionResult(
            step_id=step.step_id,
            action=step.action,
            resource_type=step.resource_type,
            status=status,
            message=message,
            summary=step.summary,
            result={
                "success": failed_count == 0,
                "action": "batch",
                "task_id": task_id,
                "resource_type": step.resource_type,
                "batch_action": step.batch_action,
                "target_count": len(target_list),
                "completed_count": success_count,
                "failed_count": failed_count,
                "selection_source": step.selection_source,
            },
            item_results=item_results,
        )

    if step.batch_action == "edit":
        rebound_step = replace(step, target_list=list(target_list))
        rebound_decision = revalidate_bound_batch_step(
            rebound_step,
            target_list,
            allow_bound_replace=allow_bound_replace,
            allow_bound_write=allow_bound_write,
            max_batch_item_count=max_batch_item_count,
        )
        if rebound_decision is not None:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked" if rebound_decision.decision == "block" else rebound_decision.decision,
                " ".join(rebound_decision.reasons).strip(),
            )

        preflight_result = preflight_batch_edit_files(
            base,
            target_list,
            rebound_step.content or "",
            rebound_step.edit_mode or "",
            allow_missing_for_write=not (
                allow_bound_write and rebound_step.selection_source == "bound_search_results"
            ),
        )
        if not preflight_result.success:
            return _policy_decision_to_step_result(
                rebound_step,
                len(target_list),
                "blocked",
                preflight_result.message,
            )

        for target_name in target_list:
            if rebound_step.edit_mode == "append":
                result = append_to_existing_file_content(
                    base,
                    target_name,
                    rebound_step.content or "",
                    task_id=task_id,
                )
            elif rebound_step.edit_mode == "write":
                if allow_bound_write and rebound_step.selection_source == "bound_search_results":
                    result = write_existing_file_content(
                        base,
                        target_name,
                        rebound_step.content or "",
                        task_id=task_id,
                    )
                else:
                    result = edit_file_content(
                        base,
                        target_name,
                        rebound_step.content or "",
                        "write",
                        task_id=task_id,
                    )
            else:
                result = edit_file_content(
                    base,
                    target_name,
                    rebound_step.content or "",
                    "replace",
                    task_id=task_id,
                )
            if result.success:
                success_count += 1
            item_results.append(asdict(result))

        failed_count = len(item_results) - success_count
        status = "completed" if failed_count == 0 else "partial_failed"
        message = (
            f"Batch {step.batch_action} finished with {success_count} success(es) and "
            f"{failed_count} failure(s)."
        )
        return StepExecutionResult(
            step_id=step.step_id,
            action=step.action,
            resource_type=step.resource_type,
            status=status,
            message=message,
            summary=step.summary,
            result={
                "success": failed_count == 0,
                "action": "batch",
                "task_id": task_id,
                "resource_type": step.resource_type,
                "batch_action": step.batch_action,
                "target_count": len(target_list),
                "completed_count": success_count,
                "failed_count": failed_count,
                "selection_source": step.selection_source,
            },
            item_results=item_results,
        )

    if step.batch_action == "delete":
        preflight_result = preflight_batch_delete_entries(
            base,
            target_list,
            step.resource_type,
        )
        if not preflight_result.success:
            return _policy_decision_to_step_result(
                step,
                len(target_list),
                "blocked",
                preflight_result.message,
            )

    if step.batch_action in {"move", "copy"}:
        preflight_result = preflight_batch_transfer_to_folder(
            base,
            target_list,
            step.new_target or "",
            step.resource_type,
            transfer_action=step.batch_action,
        )
        if not preflight_result.success:
            return _policy_decision_to_step_result(
                step,
                len(target_list),
                "blocked",
                preflight_result.message,
            )

    for target_name in target_list:
        if step.batch_action == "create":
            if step.resource_type == "file":
                result = create_file(base, target_name, task_id=task_id)
            else:
                result = create_folder(base, target_name, task_id=task_id)
        elif step.batch_action == "delete":
            if step.resource_type == "file":
                result = delete_file(base, target_name, step.force, task_id=task_id)
            else:
                result = delete_folder(base, target_name, step.force, task_id=task_id)
        elif step.batch_action == "move":
            if step.resource_type == "file":
                result = move_file_to_folder(
                    base,
                    target_name,
                    step.new_target or "",
                    task_id=task_id,
                )
            else:
                result = move_folder_to_folder(
                    base,
                    target_name,
                    step.new_target or "",
                    task_id=task_id,
                )
        elif step.batch_action == "copy":
            if step.resource_type == "file":
                result = copy_file_to_folder(
                    base,
                    target_name,
                    step.new_target or "",
                    task_id=task_id,
                )
            else:
                result = copy_folder_to_folder(
                    base,
                    target_name,
                    step.new_target or "",
                    task_id=task_id,
                )
        else:
            result = OperationResult(
                action="batch",
                success=False,
                message=f"Unsupported batch action: {step.batch_action}",
            )
        if result.success:
            success_count += 1
        item_results.append(asdict(result))

    failed_count = len(item_results) - success_count
    status = "completed" if failed_count == 0 else "partial_failed"
    message = (
        f"Batch {step.batch_action} finished with {success_count} success(es) and "
        f"{failed_count} failure(s)."
    )
    return StepExecutionResult(
        step_id=step.step_id,
        action=step.action,
        resource_type=step.resource_type,
        status=status,
        message=message,
        summary=step.summary,
        result={
                "success": failed_count == 0,
                "action": "batch",
                "task_id": task_id,
            "resource_type": step.resource_type,
            "batch_action": step.batch_action,
            "target_count": len(target_list),
            "completed_count": success_count,
            "failed_count": failed_count,
            "selection_source": step.selection_source,
        },
        item_results=item_results,
    )


def _execute_task_internal(
    task: ExecutionTask,
    *,
    governance_config: GovernanceConfig,
    task_id: str,
    context: ExecutionContext,
    start_index: int,
    created_at: Optional[str],
    pause_before_step_ids: Optional[List[str]],
) -> TaskExecutionResult:
    allow_bound_replace = _allows_bound_edit_mode(task, "replace")
    allow_bound_write = _allows_bound_edit_mode(task, "write")
    pause_set = set(pause_before_step_ids or [])

    for index, step in enumerate(task.steps[start_index:], start=start_index):
        if step.step_id in pause_set:
            message = f"Task paused before step {step.step_id}."
            _persist_task_runtime(
                task_id=task_id,
                task=task,
                status="paused",
                message=message,
                current_step_index=index,
                context=context,
                result={"task_id": task_id, "paused_before_step_id": step.step_id},
                created_at=created_at,
            )
            return TaskExecutionResult(
                status="paused",
                message=message,
                result={"task_id": task_id, "paused_before_step_id": step.step_id},
                step_results=list(context.step_results),
            )

        _persist_task_runtime(
            task_id=task_id,
            task=task,
            status="running",
            message=f"Executing step {step.step_id}.",
            current_step_index=index,
            context=context,
            result={"task_id": task_id},
            created_at=created_at,
        )

        if step.action == "batch":
            if step.targets_from:
                if step.targets_from not in context.bindings:
                    message = (
                        f"Multi-step binding '{step.targets_from}' was not available for "
                        f"{step.step_id}."
                    )
                    _persist_task_runtime(
                        task_id=task_id,
                        task=task,
                        status="failed",
                        message=message,
                        current_step_index=index,
                        context=context,
                        result={"task_id": task_id},
                        created_at=created_at,
                    )
                    return TaskExecutionResult(
                        status="failed",
                        message=message,
                        result={"task_id": task_id},
                        step_results=list(context.step_results),
                    )
                target_list = list(context.bindings[step.targets_from])
                rebound_decision = revalidate_bound_batch_step_with_governance(
                    task_action=task.action,
                    task_resource_type=task.resource_type,
                    task_flow_type=task.flow_type,
                    task_is_multi_step=task.is_multi_step,
                    task_risk_level=task.governance_risk_level,
                    step=step,
                    task_steps=task.steps,
                    target_list=target_list,
                    governance_config=governance_config,
                    allow_bound_replace=allow_bound_replace,
                    allow_bound_write=allow_bound_write,
                    max_batch_item_count=governance_config.budgets.max_batch_item_count,
                )
                if rebound_decision is not None:
                    message = " ".join(rebound_decision.reasons).strip()
                    status = "blocked" if rebound_decision.decision == "block" else rebound_decision.decision
                    _persist_task_runtime(
                        task_id=task_id,
                        task=task,
                        status=status,
                        message=message,
                        current_step_index=index,
                        context=context,
                        result={"task_id": task_id},
                        created_at=created_at,
                    )
                    return TaskExecutionResult(
                        status=status,
                        message=message,
                        result={"task_id": task_id},
                        step_results=list(context.step_results),
                    )
            else:
                target_list = list(step.target_list)

            step_result = _run_batch_step(
                step,
                target_list,
                task_id=task_id,
                allow_bound_replace=allow_bound_replace,
                allow_bound_write=allow_bound_write,
                max_batch_item_count=governance_config.budgets.max_batch_item_count,
            )
            context.step_results.append(step_result)
            status = step_result.status
            payload_result = {**dict(step_result.result), "task_id": task_id}
            stamp_task_context(
                resolve_base(step.base),
                task_id=task_id,
                flow_type=task.flow_type or None,
                rename_template=step.rename_template,
            )
            _stamp_task_governance_metadata(step.base, task_id, task)
            _persist_task_runtime(
                task_id=task_id,
                task=task,
                status=status,
                message=step_result.message,
                current_step_index=index + 1,
                context=context,
                result=payload_result,
                created_at=created_at,
            )
            return TaskExecutionResult(
                status=status,
                message=step_result.message,
                result=payload_result,
                item_results=list(step_result.item_results),
                step_results=list(context.step_results),
            )

        if step.resource_type == "task" and step.action == "undo":
            undo_governance_decision = revalidate_task_control_step(
                step,
                governance_config=governance_config,
            )
            if undo_governance_decision is not None:
                status = "blocked" if undo_governance_decision.decision == "block" else undo_governance_decision.decision
                message = " ".join(undo_governance_decision.reasons).strip()
                _persist_task_runtime(
                    task_id=task_id,
                    task=task,
                    status=status,
                    message=message,
                    current_step_index=index,
                    context=context,
                    result={"task_id": task_id},
                    created_at=created_at,
                )
                return TaskExecutionResult(
                    status=status,
                    message=message,
                    result={"task_id": task_id},
                    step_results=list(context.step_results),
                )

        operation_result = _run_single_operation(
            step,
            task_id=task_id if step.action in {"create", "delete", "rename", "move", "copy", "edit"} else None,
            runtime_context_summary=task.runtime_context_summary,
        )
        step_result = _operation_result_to_step_result(step, operation_result)
        _stamp_task_governance_metadata(
            step.base,
            operation_result.task_id,
            task,
        )
        context.step_results.append(step_result)

        if step.action == "search":
            targets = step_result.files if step.resource_type == "file" else step_result.folders
            if step.bind_output and index + 1 < len(task.steps):
                next_step = task.steps[index + 1]
                if (
                    next_step.action == "batch"
                    and next_step.targets_from == step.bind_output
                    and next_step.batch_action in {"move", "copy"}
                ):
                    targets = _exclude_destination_descendants(targets, next_step.new_target)
            if step.bind_output:
                context.bindings[step.bind_output] = list(targets)
            if step.targets_from == "" and task.is_multi_step and not targets:
                payload_result = {
                    "success": True,
                    "action": task.action or "flow",
                    "flow_type": task.flow_type,
                    "completed_count": 0,
                    "failed_count": 0,
                    "task_id": task_id,
                }
                _persist_task_runtime(
                    task_id=task_id,
                    task=task,
                    status="completed_noop",
                    message="Search step returned no targets for the next step.",
                    current_step_index=index + 1,
                    context=context,
                    result=payload_result,
                    created_at=created_at,
                )
                return TaskExecutionResult(
                    status="completed_noop",
                    message="Search step returned no targets for the next step.",
                    result=payload_result,
                    step_results=list(context.step_results),
                )
            continue

        payload_result = dict(step_result.result)
        payload_result.setdefault("task_id", task_id)
        if not operation_result.success:
            _persist_task_runtime(
                task_id=task_id,
                task=task,
                status=step_result.status,
                message=step_result.message,
                current_step_index=index + 1,
                context=context,
                result=payload_result,
                created_at=created_at,
            )
            return TaskExecutionResult(
                status=step_result.status,
                message=step_result.message,
                result=payload_result,
                folders=list(step_result.folders),
                files=list(step_result.files),
                step_results=list(context.step_results),
            )

    final_step = context.step_results[-1]
    payload_result = dict(final_step.result)
    payload_result.setdefault("task_id", task_id)
    _persist_task_runtime(
        task_id=task_id,
        task=task,
        status=final_step.status,
        message=final_step.message,
        current_step_index=len(task.steps),
        context=context,
        result=payload_result,
        created_at=created_at,
    )
    return TaskExecutionResult(
        status=final_step.status,
        message=final_step.message,
        result=payload_result,
        folders=list(final_step.folders),
        files=list(final_step.files),
        item_results=list(final_step.item_results),
        step_results=list(context.step_results),
    )


def execute_task(
    task: ExecutionTask,
    *,
    governance_config: Optional[GovernanceConfig] = None,
    pause_before_step_ids: Optional[List[str]] = None,
) -> TaskExecutionResult:
    governance_config = governance_config or load_governance_config()
    if not task.steps:
        return TaskExecutionResult(
            status="error",
            message="No executable steps were provided.",
        )

    if (
        len(task.steps) == 1
        and task.steps[0].resource_type == "task"
        and task.steps[0].action in {"redo", "replay"}
    ):
        return _execute_task_control(
            task.steps[0],
            preview=task.dry_run,
            governance_config=governance_config,
            current_task=task,
        )

    context = ExecutionContext()
    allow_bound_replace = _allows_bound_edit_mode(task, "replace")
    allow_bound_write = _allows_bound_edit_mode(task, "write")

    if task.dry_run:
        step_results = [_dry_run_step_result(step) for step in task.steps]
        return TaskExecutionResult(
            status="dry-run",
            message=(
                "Planned multi-step action."
                if task.is_multi_step
                else step_results[0].message
            ),
            step_results=step_results,
        )
    task_id = uuid.uuid4().hex
    _persist_task_runtime(
        task_id=task_id,
        task=task,
        status="running",
        message="Task execution started.",
        current_step_index=0,
        context=context,
        result={"task_id": task_id},
        created_at=None,
    )
    return _execute_task_internal(
        task,
        governance_config=governance_config,
        task_id=task_id,
        context=context,
        start_index=0,
        created_at=load_task_runtime(_task_base(task), task_id).created_at if load_task_runtime(_task_base(task), task_id) is not None else None,
        pause_before_step_ids=pause_before_step_ids,
    )


def resume_task(
    base: str,
    task_id: str,
    *,
    governance_config: Optional[GovernanceConfig] = None,
    pause_before_step_ids: Optional[List[str]] = None,
) -> TaskExecutionResult:
    governance_config = governance_config or load_governance_config()
    runtime_record = load_task_runtime(resolve_base(base), task_id)
    if runtime_record is None:
        return TaskExecutionResult(
            status="failed",
            message=f"No resumable task runtime found for task_id {task_id}.",
            result={"task_id": task_id},
        )
    if runtime_record.status != "paused":
        return TaskExecutionResult(
            status="failed",
            message=f"Task {task_id} is not paused and cannot be resumed.",
            result={"task_id": task_id},
        )
    task = _deserialize_execution_task(runtime_record.serialized_task)
    context = ExecutionContext(
        bindings=dict(runtime_record.bindings),
        step_results=[
            _step_result_from_payload(step_payload)
            for step_payload in runtime_record.step_results
            if isinstance(step_payload, dict)
        ],
    )
    return _execute_task_internal(
        task,
        governance_config=governance_config,
        task_id=task_id,
        context=context,
        start_index=runtime_record.current_step_index,
        created_at=runtime_record.created_at,
        pause_before_step_ids=pause_before_step_ids,
    )


def rollback_task(
    base: str,
    task_id: str,
) -> TaskExecutionResult:
    normalized_base = resolve_base(base)
    runtime_record = load_task_runtime(normalized_base, task_id)
    journal_entries = task_journal_entries(normalized_base, task_id)
    if not journal_entries:
        if runtime_record is None:
            return TaskExecutionResult(
                status="failed",
                message=f"No task found for task_id {task_id}.",
                result={"task_id": task_id},
            )
        task = _deserialize_execution_task(runtime_record.serialized_task)
        context = ExecutionContext(
            bindings=dict(runtime_record.bindings),
            step_results=[
                _step_result_from_payload(step_payload)
                for step_payload in runtime_record.step_results
                if isinstance(step_payload, dict)
            ],
        )
        message = f"Rolled back task {task_id} with no persisted mutations."
        _persist_task_runtime(
            task_id=task_id,
            task=task,
            status="rolled_back",
            message=message,
            current_step_index=runtime_record.current_step_index,
            context=context,
            result={"task_id": task_id, "rolled_back": True},
            created_at=runtime_record.created_at,
            rolled_back_at=_runtime_timestamp(),
        )
        return TaskExecutionResult(
            status="rolled_back",
            message=message,
            result={"task_id": task_id, "rolled_back": True},
            step_results=context.step_results,
        )

    undo_result = undo_task(normalized_base, task_id)
    context = ExecutionContext()
    if runtime_record is not None:
        context = ExecutionContext(
            bindings=dict(runtime_record.bindings),
            step_results=[
                _step_result_from_payload(step_payload)
                for step_payload in runtime_record.step_results
                if isinstance(step_payload, dict)
            ],
        )
        task = _deserialize_execution_task(runtime_record.serialized_task)
        _persist_task_runtime(
            task_id=task_id,
            task=task,
            status="rolled_back" if undo_result.success else "failed",
            message=undo_result.message,
            current_step_index=runtime_record.current_step_index,
            context=context,
            result={"task_id": task_id, "undo_result": asdict(undo_result), "rolled_back": undo_result.success},
            created_at=runtime_record.created_at,
            rolled_back_at=_runtime_timestamp() if undo_result.success else runtime_record.rolled_back_at,
        )
    return TaskExecutionResult(
        status="rolled_back" if undo_result.success else "failed",
        message=undo_result.message,
        result={"task_id": task_id, "undo_result": asdict(undo_result), "rolled_back": undo_result.success},
        step_results=context.step_results,
    )


def execute_steps(
    steps: List[PolicyExecutionStep],
    *,
    governance_config: Optional[GovernanceConfig] = None,
) -> Dict[str, object]:
    return execute_task(
        build_execution_task(steps),
        governance_config=governance_config,
    ).to_payload()
