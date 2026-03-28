import argparse
import inspect
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .executor import (
    ExecutionTask,
    build_execution_task,
    execute_steps,
    execute_task,
)
from .context_layer import (
    AgentRuntimeContext,
    as_context_summary,
    build_command_templates,
    build_interaction_affordances,
    build_executor_context_contract,
    build_follow_up_references,
    build_post_execution_memory_summary,
    build_planner_context_contract,
    build_policy_context_contract,
    build_runtime_context,
    build_shell_primary_result,
    build_session_continuity,
    build_shell_handoff_contract,
    build_user_response_context,
    normalize_context_summary,
)
from .errors import AgentError, classify_error
from .external_runtime import record_external_receipt, record_external_trigger
from .governance import GovernanceConfig, load_governance_config
from .input_layer import InputLayer, parse_metadata, read_raw_text
from .intents import AgentIntent, infer_intent
from .planner import PlannerOutput, build_plan as build_planner_output
from .planning_service import PlanningDiagnostics, PlannerServiceError, PlanningService
from .observability import (
    RequestTrace,
    append_request_log,
    build_compact_memory_view,
    build_debug_snapshot,
    generate_request_id,
    sanitize_structured_request_payload,
    summarize_command_templates_payload,
    summarize_execution_payload,
    summarize_follow_up_references_payload,
    summarize_interaction_affordances_payload,
    summarize_plan_payload,
    summarize_post_execution_memory_summary_payload,
    summarize_policy_payload,
    summarize_session_continuity_payload,
    summarize_shell_handoff_contract_payload,
    summarize_user_response_context_payload,
)
from .orchestration_runtime import register_orchestration_run
from .policy import evaluate_plan
from .structured_request import StructuredRequest, StructuredRequestError, normalize_intent_to_structured_request
from .memory_layer import safe_record_template_run_memory
from .understanding import UnderstandingService


AgentPlan = ExecutionTask
_REDACTED_TEXT_FIELDS = {"raw_text", "normalized_text", "content"}


def _content_summary(value: Optional[str]) -> Optional[Dict[str, object]]:
    if value is None:
        return None
    return {
        "present": True,
        "length": len(value),
    }


def _redact_sensitive_fields(value: object, parent_key: Optional[str] = None) -> object:
    if isinstance(value, dict):
        return {
            key: _redact_sensitive_fields(field_value, key)
            for key, field_value in value.items()
        }
    if isinstance(value, list):
        return [_redact_sensitive_fields(item, parent_key) for item in value]
    if parent_key in _REDACTED_TEXT_FIELDS and isinstance(value, str):
        return _content_summary(value)
    return value


def _safe_asdict(value: object) -> Optional[Dict[str, object]]:
    if value is None or not is_dataclass(value) or isinstance(value, type):
        return None
    return _redact_sensitive_fields(asdict(value))


def build_plan(intent: AgentIntent, cwd: str, execute: bool, force: bool) -> PlannerOutput:
    request = normalize_intent_to_structured_request(intent)
    return build_planner_output(request=request, cwd=cwd, execute=execute, force=force)


def _is_read_only_request(request: StructuredRequest) -> bool:
    return request.action in {"show", "list", "search"}


class FolderAgentRunner:
    def __init__(
        self,
        understanding_service: Optional[UnderstandingService] = None,
        planning_service: Optional[PlanningService] = None,
        governance_config: Optional[GovernanceConfig] = None,
    ) -> None:
        self.input_layer = InputLayer()
        self.understanding_service = understanding_service or UnderstandingService()
        self.planning_service = planning_service or PlanningService()
        self.governance_config = governance_config or load_governance_config()

    @staticmethod
    def _planning_diagnostics_for_external_service() -> PlanningDiagnostics:
        return PlanningDiagnostics(source="external", model_attempted=False)

    @staticmethod
    def _planner_call_supports_hints(callable_obj: object) -> bool:
        try:
            signature = inspect.signature(callable_obj)
        except (TypeError, ValueError):
            return False
        if "planner_hints" in signature.parameters:
            return True
        return any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values())

    @staticmethod
    def _debug_snapshot_with_context(
        debug_snapshot: Dict[str, object],
        context: Optional[AgentRuntimeContext],
        post_execution_memory_summary: Optional[Dict[str, object]] = None,
        follow_up_references: Optional[Dict[str, object]] = None,
        interaction_affordances: Optional[Dict[str, object]] = None,
        command_templates: Optional[Dict[str, object]] = None,
        session_continuity: Optional[Dict[str, object]] = None,
        shell_handoff_contract: Optional[Dict[str, object]] = None,
        user_response_context: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        if context is None:
            enriched = dict(debug_snapshot)
            if post_execution_memory_summary is not None:
                enriched["post_execution_memory_summary"] = summarize_post_execution_memory_summary_payload(
                    post_execution_memory_summary
                )
            if follow_up_references is not None:
                enriched["follow_up_references"] = summarize_follow_up_references_payload(
                    follow_up_references
                )
            if interaction_affordances is not None:
                enriched["interaction_affordances"] = summarize_interaction_affordances_payload(
                    interaction_affordances
                )
            if command_templates is not None:
                enriched["command_templates"] = summarize_command_templates_payload(
                    command_templates
                )
            if session_continuity is not None:
                enriched["session_continuity"] = summarize_session_continuity_payload(
                    session_continuity
                )
            if shell_handoff_contract is not None:
                enriched["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
                    shell_handoff_contract
                )
            if user_response_context is not None:
                enriched["user_response_context"] = summarize_user_response_context_payload(
                    user_response_context,
                    mode="diagnostics",
                )
            return enriched
        enriched = dict(debug_snapshot)
        context_payload = _safe_asdict(context) or {}
        enriched["memory_bootstrap"] = context_payload.get("memory", {})
        enriched["planner_hints"] = context_payload.get("planner_hints", {})
        enriched["policy_signals"] = context_payload.get("policy_signals", {})
        enriched["pre_execution_context"] = context_payload.get("pre_execution_context", {})
        if post_execution_memory_summary is not None:
            enriched["post_execution_memory_summary"] = summarize_post_execution_memory_summary_payload(
                post_execution_memory_summary
            )
        if follow_up_references is not None:
            enriched["follow_up_references"] = summarize_follow_up_references_payload(
                follow_up_references
            )
        if interaction_affordances is not None:
            enriched["interaction_affordances"] = summarize_interaction_affordances_payload(
                interaction_affordances
            )
        if command_templates is not None:
            enriched["command_templates"] = summarize_command_templates_payload(
                command_templates
            )
        if session_continuity is not None:
            enriched["session_continuity"] = summarize_session_continuity_payload(
                session_continuity
            )
        if shell_handoff_contract is not None:
            enriched["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
                shell_handoff_contract
            )
        if user_response_context is not None:
            enriched["user_response_context"] = summarize_user_response_context_payload(
                user_response_context,
                mode="diagnostics",
            )
        return enriched

    @staticmethod
    def _build_payload(
        *,
        request_id: str,
        agent_input: object,
        context: AgentRuntimeContext,
        intent: Optional[AgentIntent],
        structured_request: Optional[object],
        plan: Optional[PlannerOutput],
        policy: Optional[object],
        execution: Dict[str, object],
        trace: RequestTrace,
        error: Optional[AgentError],
        debug_snapshot: Dict[str, object],
        understanding: Optional[Dict[str, object]],
        planning: Optional[Dict[str, object]],
        debug_understanding: bool,
        post_execution_memory_summary: Optional[Dict[str, object]] = None,
        follow_up_references: Optional[Dict[str, object]] = None,
        interaction_affordances: Optional[Dict[str, object]] = None,
        command_templates: Optional[Dict[str, object]] = None,
        session_continuity: Optional[Dict[str, object]] = None,
        shell_handoff_contract: Optional[Dict[str, object]] = None,
        user_response_context: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        enriched_debug_snapshot = FolderAgentRunner._debug_snapshot_with_context(
            debug_snapshot,
            context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
            shell_handoff_contract=shell_handoff_contract,
            user_response_context=user_response_context,
        )
        payload: Dict[str, object] = {
            "request_id": request_id,
            "input": _safe_asdict(agent_input),
            "context": _safe_asdict(context),
            "intent": _safe_asdict(intent),
            "structured_request": _safe_asdict(structured_request),
            "plan": _safe_asdict(plan),
            "policy": _safe_asdict(policy),
            "execution": execution,
            "trace": trace.to_dict(),
            "error": error.to_dict() if error is not None else None,
            "debug_snapshot": enriched_debug_snapshot,
        }
        if user_response_context is not None:
            payload["user_response_context"] = summarize_user_response_context_payload(
                user_response_context,
                mode="concise",
            )
        if interaction_affordances is not None:
            payload["interaction_affordances"] = summarize_interaction_affordances_payload(
                interaction_affordances
            )
        if command_templates is not None:
            payload["command_templates"] = summarize_command_templates_payload(
                command_templates
            )
        if session_continuity is not None:
            payload["session_continuity"] = summarize_session_continuity_payload(
                session_continuity
            )
        if shell_handoff_contract is not None:
            payload["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
                shell_handoff_contract
            )
        if debug_understanding and understanding is not None:
            payload["understanding"] = understanding
        if planning is not None:
            payload["planning"] = planning
        return payload

    @staticmethod
    def _build_request_record(
        *,
        request_id: str,
        agent_input: object,
        context: AgentRuntimeContext,
        intent: Optional[AgentIntent],
        structured_request: Optional[object],
        understanding: Optional[Dict[str, object]],
        planning: Optional[Dict[str, object]],
        plan: Optional[PlannerOutput],
        policy: Optional[object],
        execution: Dict[str, object],
        trace: RequestTrace,
        debug_snapshot: Dict[str, object],
        error: Optional[AgentError],
        post_execution_memory_summary: Optional[Dict[str, object]] = None,
        follow_up_references: Optional[Dict[str, object]] = None,
        interaction_affordances: Optional[Dict[str, object]] = None,
        command_templates: Optional[Dict[str, object]] = None,
        session_continuity: Optional[Dict[str, object]] = None,
        shell_handoff_contract: Optional[Dict[str, object]] = None,
        user_response_context: Optional[Dict[str, object]] = None,
    ) -> Dict[str, object]:
        plan_payload = _safe_asdict(plan)
        policy_payload = _safe_asdict(policy)
        structured_request_payload = sanitize_structured_request_payload(_safe_asdict(structured_request))
        enriched_debug_snapshot = FolderAgentRunner._debug_snapshot_with_context(
            debug_snapshot,
            context,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
            shell_handoff_contract=shell_handoff_contract,
            user_response_context=user_response_context,
        )
        return {
            "request_id": request_id,
            "created_at": trace.events[0].at if trace.events else None,
            "cwd": getattr(agent_input, "cwd", None),
            "source": getattr(agent_input, "source", None),
            "action": getattr(intent, "action", None),
            "resource_type": getattr(intent, "resource_type", None),
            "flow_type": getattr(intent, "flow_type", None),
            "context_summary": _safe_asdict(context),
            "structured_request_summary": structured_request_payload,
            "understanding": understanding,
            "planning": planning,
            "plan_summary": summarize_plan_payload(plan_payload),
            "policy_summary": summarize_policy_payload(policy_payload),
            "execution_summary": summarize_execution_payload(execution),
            "trace": trace.to_dict(),
            "debug_snapshot": enriched_debug_snapshot,
            "error": error.to_dict() if error is not None else None,
        }

    @staticmethod
    def _record_external_interop(
        *,
        agent_input: object,
        request_id: str,
        context: Optional[AgentRuntimeContext],
        execution: Dict[str, object],
    ) -> None:
        if context is None:
            return
        context_summary = as_context_summary(context)
        contract = build_executor_context_contract(context_summary)
        if not contract.should_record_external_interop:
            return
        base = Path(str(getattr(agent_input, "cwd", ".")))
        metadata = getattr(agent_input, "metadata", {})
        metadata_payload = metadata if isinstance(metadata, dict) else None
        connector_name = contract.external_connector_name
        receipt_connector_name = contract.receipt_connector_name
        accepted = bool(contract.action)
        try:
            record_external_trigger(
                base,
                request_id=request_id,
                source=contract.workspace_source,
                connector_name=connector_name,
                action=contract.action,
                resource_type=contract.resource_type,
                target=contract.target,
                metadata=metadata_payload,
                accepted=accepted,
                context_summary=context_summary,
            )
            record_external_receipt(
                base,
                request_id=request_id,
                connector_name=receipt_connector_name,
                status=str(execution.get("status", "")),
                execution=execution,
                metadata=metadata_payload,
                context_summary=context_summary,
            )
        except OSError:
            pass

    @staticmethod
    def _record_orchestration(
        *,
        agent_input: object,
        request_id: str,
        execution: Dict[str, object],
        context: Optional[AgentRuntimeContext] = None,
    ) -> str:
        if context is None:
            return ""
        context_summary = as_context_summary(context)
        contract = build_executor_context_contract(context_summary)
        if not contract.should_record_orchestration:
            return ""
        base = Path(str(getattr(agent_input, "cwd", ".")))
        metadata = getattr(agent_input, "metadata", {})
        metadata_payload = metadata if isinstance(metadata, dict) else {}
        origin_ref = contract.orchestration_origin_ref or request_id
        try:
            result = register_orchestration_run(
                base,
                origin_kind=contract.orchestration_origin_kind,
                origin_ref=origin_ref,
                request_id=contract.request_id or request_id,
                execution_payload=execution,
                delivery_connector=contract.delivery_connector_name,
                callback_connector=contract.receipt_connector_name,
                bundle_name=contract.bundle_name,
                trigger_source=contract.workspace_source,
                metadata=metadata_payload,
                max_retry_attempts=contract.max_retry_attempts,
                runtime_context_summary=context_summary,
            )
            run_payload = result.metadata.get("run", {}) if isinstance(result.metadata, dict) else {}
            if isinstance(run_payload, dict):
                return str(run_payload.get("run_id", "") or "")
        except OSError:
            return ""
        return ""

    @staticmethod
    def _build_post_execution_memory_summary(
        *,
        agent_input: object,
        context: Optional[AgentRuntimeContext],
        execution: Dict[str, object],
        request_id: str,
        orchestration_run_id: str = "",
    ) -> Dict[str, object]:
        if context is None:
            return {}
        execution_summary = summarize_execution_payload(execution) or {}
        task_ids = execution_summary.get("task_ids")
        task_id = (
            str(task_ids[0]).strip()
            if isinstance(task_ids, list) and task_ids and isinstance(task_ids[0], str)
            else ""
        )
        result_payload = execution.get("result")
        result_dict = result_payload if isinstance(result_payload, dict) else {}
        source_task_id = str(result_dict.get("source_task_id", "") or "").strip()
        base = Path(str(getattr(agent_input, "cwd", ".")))
        seed_memory_id = (
            f"orchestration-{orchestration_run_id}"
            if orchestration_run_id
            else (f"task-{task_id}" if task_id else "")
        )
        related_memory = build_compact_memory_view(
            base,
            memory_id=seed_memory_id,
            request_id=request_id,
            task_id=task_id,
            run_id=orchestration_run_id,
        )
        return build_post_execution_memory_summary(
            as_context_summary(context),
            related_memory=related_memory,
            execution_summary=execution_summary,
            task_id=task_id,
            run_id=orchestration_run_id,
            source_task_id=source_task_id,
        )

    @staticmethod
    def _build_follow_up_references(
        *,
        agent_input: object,
        context: Optional[AgentRuntimeContext],
        execution: Dict[str, object],
        request_id: str,
        post_execution_memory_summary: Optional[Dict[str, object]],
        orchestration_run_id: str = "",
    ) -> Dict[str, object]:
        if context is None:
            return {}
        execution_summary = summarize_execution_payload(execution) or {}
        task_ids = execution_summary.get("task_ids")
        task_id = (
            str(task_ids[0]).strip()
            if isinstance(task_ids, list) and task_ids and isinstance(task_ids[0], str)
            else ""
        )
        base = Path(str(getattr(agent_input, "cwd", ".")))
        seed_memory_id = (
            f"orchestration-{orchestration_run_id}"
            if orchestration_run_id
            else (f"task-{task_id}" if task_id else "")
        )
        related_memory = build_compact_memory_view(
            base,
            memory_id=seed_memory_id,
            request_id=request_id,
            task_id=task_id,
            run_id=orchestration_run_id,
        )
        return build_follow_up_references(
            as_context_summary(context),
            post_execution_memory_summary=post_execution_memory_summary,
            related_memory=related_memory,
            task_id=task_id,
            run_id=orchestration_run_id,
        )

    @staticmethod
    def _build_user_response_context(
        *,
        agent_input: object,
        context: Optional[AgentRuntimeContext],
        request_id: str,
        post_execution_memory_summary: Optional[Dict[str, object]],
        follow_up_references: Optional[Dict[str, object]],
        orchestration_run_id: str = "",
    ) -> Dict[str, object]:
        if context is None:
            return {}
        context_summary = as_context_summary(context)
        base = Path(str(getattr(agent_input, "cwd", ".")))
        task_id = ""
        follow_payload = follow_up_references if isinstance(follow_up_references, dict) else {}
        if isinstance(follow_payload.get("undo_candidate_task_id"), str) and follow_payload.get("undo_candidate_task_id"):
            task_id = str(follow_payload.get("undo_candidate_task_id"))
        elif isinstance(follow_payload.get("related_task_id"), str) and follow_payload.get("related_task_id"):
            task_id = str(follow_payload.get("related_task_id"))
        related_memory = build_compact_memory_view(
            base,
            request_id=request_id,
            task_id=task_id,
            run_id=orchestration_run_id,
        )
        return build_user_response_context(
            context_summary,
            related_memory=related_memory,
            pre_execution_context=context_summary.get("pre_execution_context"),
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            planner_hints=context_summary.get("planner_hints"),
            policy_signals=context_summary.get("policy_signals"),
        )

    @staticmethod
    def _build_interaction_affordances(
        *,
        agent_input: object,
        context: Optional[AgentRuntimeContext],
        request_id: str,
        execution: Dict[str, object],
        post_execution_memory_summary: Optional[Dict[str, object]],
        follow_up_references: Optional[Dict[str, object]],
        orchestration_run_id: str = "",
        policy: Optional[object] = None,
    ) -> Dict[str, object]:
        if context is None:
            return {}
        context_summary = as_context_summary(context)
        execution_summary = summarize_execution_payload(execution) or {}
        task_ids = execution_summary.get("task_ids")
        task_id = (
            str(task_ids[0]).strip()
            if isinstance(task_ids, list) and task_ids and isinstance(task_ids[0], str)
            else ""
        )
        policy_payload = _safe_asdict(policy) or {}
        confirmation_payload = policy_payload.get("confirmation", {}) if isinstance(policy_payload, dict) else {}
        confirmation = confirmation_payload if isinstance(confirmation_payload, dict) else {}
        policy_status = str(execution.get("status", ""))
        approval_state = "not_required"
        if bool(confirmation.get("blocked")):
            approval_state = "policy_blocked"
        elif str(confirmation.get("decision", "")) == "confirmable" and policy_status == "blocked":
            approval_state = "awaiting_confirmation"
        elif bool(confirmation.get("required")):
            approval_state = "approved_execution"
        governance_payload = {
            "approval_required": bool(confirmation.get("required")),
            "approval_state": approval_state,
            "protected_constraints_hit": bool(policy_payload.get("protected_path_hits"))
            if isinstance(policy_payload, dict)
            else False,
            "protected_path_hits": (
                list(policy_payload.get("protected_path_hits", []))
                if isinstance(policy_payload, dict) and isinstance(policy_payload.get("protected_path_hits"), list)
                else []
            ),
        }
        return build_interaction_affordances(
            context_summary,
            pre_execution_context=context_summary.get("pre_execution_context"),
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            task_id=task_id,
            run_id=orchestration_run_id,
        )

    @staticmethod
    def _build_command_templates(
        *,
        context: Optional[AgentRuntimeContext],
        follow_up_references: Optional[Dict[str, object]],
        interaction_affordances: Optional[Dict[str, object]],
        post_execution_memory_summary: Optional[Dict[str, object]],
        orchestration_run_id: str = "",
        execution: Optional[Dict[str, object]] = None,
        policy: Optional[object] = None,
    ) -> Dict[str, object]:
        if context is None:
            return {}
        context_summary = as_context_summary(context)
        execution_summary = summarize_execution_payload(execution or {}) or {}
        task_ids = execution_summary.get("task_ids")
        task_id = (
            str(task_ids[0]).strip()
            if isinstance(task_ids, list) and task_ids and isinstance(task_ids[0], str)
            else ""
        )
        policy_payload = _safe_asdict(policy) or {}
        confirmation_payload = policy_payload.get("confirmation", {}) if isinstance(policy_payload, dict) else {}
        confirmation = confirmation_payload if isinstance(confirmation_payload, dict) else {}
        policy_status = str((execution or {}).get("status", ""))
        approval_state = "not_required"
        if bool(confirmation.get("blocked")):
            approval_state = "policy_blocked"
        elif str(confirmation.get("decision", "")) == "confirmable" and policy_status == "blocked":
            approval_state = "awaiting_confirmation"
        elif bool(confirmation.get("required")):
            approval_state = "approved_execution"
        governance_payload = {
            "approval_required": bool(confirmation.get("required")),
            "approval_state": approval_state,
            "protected_constraints_hit": bool(policy_payload.get("protected_path_hits"))
            if isinstance(policy_payload, dict)
            else False,
        }
        return build_command_templates(
            context_summary,
            interaction_affordances=interaction_affordances,
            follow_up_references=follow_up_references,
            pre_execution_context=context_summary.get("pre_execution_context"),
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            task_id=task_id,
            run_id=orchestration_run_id,
        )

    @staticmethod
    def _build_session_continuity(
        *,
        context: Optional[AgentRuntimeContext],
        follow_up_references: Optional[Dict[str, object]],
        command_templates: Optional[Dict[str, object]],
        post_execution_memory_summary: Optional[Dict[str, object]],
        orchestration_run_id: str = "",
        execution: Optional[Dict[str, object]] = None,
        policy: Optional[object] = None,
    ) -> Dict[str, object]:
        if context is None:
            return {}
        context_summary = as_context_summary(context)
        execution_summary = summarize_execution_payload(execution or {}) or {}
        task_ids = execution_summary.get("task_ids")
        task_id = (
            str(task_ids[0]).strip()
            if isinstance(task_ids, list) and task_ids and isinstance(task_ids[0], str)
            else ""
        )
        policy_payload = _safe_asdict(policy) or {}
        confirmation_payload = policy_payload.get("confirmation", {}) if isinstance(policy_payload, dict) else {}
        confirmation = confirmation_payload if isinstance(confirmation_payload, dict) else {}
        policy_status = str((execution or {}).get("status", ""))
        approval_state = "not_required"
        if bool(confirmation.get("blocked")):
            approval_state = "policy_blocked"
        elif str(confirmation.get("decision", "")) == "confirmable" and policy_status == "blocked":
            approval_state = "awaiting_confirmation"
        elif bool(confirmation.get("required")):
            approval_state = "approved_execution"
        governance_payload = {
            "approval_required": bool(confirmation.get("required")),
            "approval_state": approval_state,
            "protected_constraints_hit": bool(policy_payload.get("protected_path_hits"))
            if isinstance(policy_payload, dict)
            else False,
        }
        return build_session_continuity(
            context_summary,
            follow_up_references=follow_up_references,
            command_templates=command_templates,
            pre_execution_context=context_summary.get("pre_execution_context"),
            post_execution_memory_summary=post_execution_memory_summary,
            policy_signals=context_summary.get("policy_signals"),
            governance=governance_payload,
            task_id=task_id,
            run_id=orchestration_run_id,
        )

    @staticmethod
    def _build_shell_handoff_contract(
        *,
        primary_result: Optional[Dict[str, object]],
        user_response_context: Optional[Dict[str, object]],
        interaction_affordances: Optional[Dict[str, object]],
        command_templates: Optional[Dict[str, object]],
        session_continuity: Optional[Dict[str, object]],
    ) -> Dict[str, object]:
        return build_shell_handoff_contract(
            primary_result=primary_result,
            user_response_context=user_response_context,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
        )

    @staticmethod
    def _record_template_run(
        *,
        agent_input: object,
        request_id: str,
        structured_request: Optional[StructuredRequest],
        runtime_context: Optional[AgentRuntimeContext],
        plan: Optional[PlannerOutput],
        policy: Optional[object],
        execution: Dict[str, object],
    ) -> None:
        if structured_request is None:
            return
        if structured_request.action != "apply" or structured_request.resource_type != "template":
            return
        if runtime_context is None:
            return
        execution_result = execution.get("result")
        result_payload = execution_result if isinstance(execution_result, dict) else {}
        task_id = str(result_payload.get("task_id", "")).strip()
        if not task_id:
            task_ids = result_payload.get("task_ids")
            if isinstance(task_ids, list) and task_ids:
                task_id = str(task_ids[0]).strip()
        safe_record_template_run_memory(
            Path(str(getattr(agent_input, "cwd", "."))),
            {
                "request_id": request_id,
                "template_name": structured_request.target or "",
                "status": str(execution.get("status", "")),
                "message": str(execution.get("message", "")),
                "task_id": task_id,
                "structured_request": sanitize_structured_request_payload(asdict(structured_request)),
                "plan_summary": summarize_plan_payload(_safe_asdict(plan)),
                "policy_summary": summarize_policy_payload(_safe_asdict(policy)),
                "execution_summary": summarize_execution_payload(execution),
                "context_summary": runtime_context.to_dict(),
            },
        )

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
        request_id = generate_request_id()
        trace = RequestTrace(request_id=request_id)
        agent_input = self.input_layer.collect(
            raw_text=raw_text,
            cwd=cwd,
            source=source,
            session_id=session_id,
            metadata=metadata,
        )
        trace.add(
            "input",
            "accepted",
            "Accepted input for processing.",
            source=agent_input.source,
            cwd=agent_input.cwd,
            execute=execute,
        )
        intent: Optional[AgentIntent] = None
        structured_request = None
        plan: Optional[PlannerOutput] = None
        policy = None
        execution: Dict[str, object] = {"status": "error", "message": "Request did not execute."}
        diagnostics_dict: Optional[Dict[str, object]] = None
        planning_dict: Optional[Dict[str, object]] = None
        agent_error: Optional[AgentError] = None
        effective_execute: Optional[bool] = execute
        runtime_context: Optional[AgentRuntimeContext] = None
        planning_context: Optional[AgentRuntimeContext] = None

        try:
            intent, structured_request, diagnostics = self.understanding_service.understand_request_with_diagnostics(
                agent_input.normalized_text
            )
            diagnostics_dict = diagnostics.to_dict()
            trace.add(
                "understanding",
                "success",
                "Structured understanding completed.",
                source=diagnostics.source,
                provider=diagnostics.provider,
                model=diagnostics.model_name,
                fallback_reason=diagnostics.fallback_reason,
                selection_strategy=getattr(diagnostics.selection, "strategy", None),
                selection_reason=getattr(diagnostics.selection, "reason", None),
                selected_instance=getattr(diagnostics.selection, "selected_name", None),
                action=intent.action,
                resource_type=intent.resource_type,
            )
        except StructuredRequestError as exc:
            agent_error = classify_error(
                stage="understanding",
                code=exc.code,
                message=str(exc),
                details=exc.to_dict(),
            )
            trace.add(
                "understanding",
                "failed",
                "Structured understanding failed.",
                error=agent_error.to_dict(),
            )
            execution = {
                "status": "error",
                "message": str(exc),
            }
            trace.add(
                "result",
                "error",
                str(exc),
                error=agent_error.to_dict(),
            )
            debug_snapshot = build_debug_snapshot(
                raw_text=raw_text,
                structured_request=None,
                plan=None,
                policy=None,
                execution=execution,
                error=agent_error,
            )
            runtime_context = build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=None,
                policy=None,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=None,
                structured_request=None,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                error=agent_error,
                debug_snapshot=debug_snapshot,
                understanding={
                    "source": "rule",
                    "model_attempted": False,
                    "provider": None,
                    "model_name": None,
                    "fallback_reason": None,
                },
                planning=None,
                debug_understanding=debug_understanding,
            )
            request_record = self._build_request_record(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=None,
                understanding={
                    "source": "rule",
                    "model_attempted": False,
                    "provider": None,
                    "model_name": None,
                    "fallback_reason": None,
                },
                planning=None,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                debug_snapshot=debug_snapshot,
                error=agent_error,
            )
            try:
                append_request_log(agent_input.cwd, request_record)
            except OSError:
                pass
            self._record_external_interop(
                agent_input=agent_input,
                request_id=request_id,
                context=runtime_context,
                execution=execution,
            )
            self._record_orchestration(
                agent_input=agent_input,
                request_id=request_id,
                execution=execution,
                context=runtime_context,
            )
            self._record_template_run(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                runtime_context=runtime_context,
                plan=None,
                policy=None,
                execution=execution,
            )
            payload["structured_request_error"] = exc.to_dict()
            return payload
        if intent.action == "unknown":
            agent_error = classify_error(
                stage="understanding",
                code="unsupported_combination",
                message=intent.reason,
                details={"action": intent.action, "resource_type": intent.resource_type},
            )
            trace.add(
                "understanding",
                "unsupported",
                "Understanding produced an unsupported action.",
                error=agent_error.to_dict(),
            )
            execution = {
                "status": "error",
                "message": intent.reason,
            }
            trace.add(
                "result",
                "error",
                intent.reason,
                error=agent_error.to_dict(),
            )
            debug_snapshot = build_debug_snapshot(
                raw_text=raw_text,
                structured_request=None,
                plan=None,
                policy=None,
                execution=execution,
                error=agent_error,
            )
            runtime_context = build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=None,
                policy=None,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=intent,
                structured_request=None,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                error=agent_error,
                debug_snapshot=debug_snapshot,
                understanding=diagnostics_dict,
                planning=None,
                debug_understanding=debug_understanding,
            )
            request_record = self._build_request_record(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=intent,
                structured_request=None,
                understanding=diagnostics_dict,
                planning=None,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                debug_snapshot=debug_snapshot,
                error=agent_error,
            )
            try:
                append_request_log(agent_input.cwd, request_record)
            except OSError:
                pass
            self._record_external_interop(
                agent_input=agent_input,
                request_id=request_id,
                context=runtime_context,
                execution=execution,
            )
            self._record_orchestration(
                agent_input=agent_input,
                request_id=request_id,
                execution=execution,
                context=runtime_context,
            )
            self._record_template_run(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                runtime_context=runtime_context,
                plan=None,
                policy=None,
                execution=execution,
            )
            return payload

        try:
            effective_execute = execute or _is_read_only_request(structured_request)
            planning_context = build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                policy=None,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )
            planner_contract = build_planner_context_contract(planning_context.to_dict())
            if hasattr(self.planning_service, "plan_with_diagnostics"):
                if self._planner_call_supports_hints(self.planning_service.plan_with_diagnostics):
                    plan, planning_diagnostics = self.planning_service.plan_with_diagnostics(
                        request=structured_request,
                        cwd=agent_input.cwd,
                        execute=planner_contract.execute,
                        force=planner_contract.force,
                        planner_hints=planner_contract.planner_hints,
                    )
                else:
                    plan, planning_diagnostics = self.planning_service.plan_with_diagnostics(
                        request=structured_request,
                        cwd=agent_input.cwd,
                        execute=planner_contract.execute,
                        force=planner_contract.force,
                    )
            else:
                if self._planner_call_supports_hints(self.planning_service.plan):
                    plan = self.planning_service.plan(
                        request=structured_request,
                        cwd=agent_input.cwd,
                        execute=planner_contract.execute,
                        force=planner_contract.force,
                        planner_hints=planner_contract.planner_hints,
                    )
                else:
                    plan = self.planning_service.plan(
                        request=structured_request,
                        cwd=agent_input.cwd,
                        execute=planner_contract.execute,
                        force=planner_contract.force,
                    )
                planning_diagnostics = self._planning_diagnostics_for_external_service()
            planning_dict = planning_diagnostics.to_dict()
            trace.add(
                "planner",
                "success",
                "Planner produced a provider-agnostic plan.",
                source=planning_diagnostics.source,
                provider=planning_diagnostics.provider,
                model=planning_diagnostics.model_name,
                selection_strategy=getattr(planning_diagnostics.selection, "strategy", None),
                selection_reason=getattr(planning_diagnostics.selection, "reason", None),
                selected_instance=getattr(planning_diagnostics.selection, "selected_name", None),
                planner_source=plan.planner_source,
                flow_type=plan.flow_type,
                step_count=len(plan.steps),
                planner_hint_status=(planning_dict or {}).get("planner_hints", {}).get("status"),
                planner_hint_warning_count=(planning_dict or {}).get("hint_usage", {}).get("warning_count"),
                planner_hint_reference_count=(planning_dict or {}).get("hint_usage", {}).get("reference_memory_count"),
                planner_hint_consumed=(planning_dict or {}).get("hint_usage", {}).get("consumed"),
            )
        except PlannerServiceError as exc:
            error_info = exc.to_dict()
            diagnostics_from_error = error_info.get("diagnostics")
            if isinstance(diagnostics_from_error, dict):
                planning_dict = diagnostics_from_error
            agent_error = classify_error(
                stage="planner",
                code=str(error_info.get("code", "planner_error")),
                message=str(exc),
                details=error_info,
            )
            trace.add(
                "planner",
                "failed",
                "Planner failed to produce a plan.",
                error=agent_error.to_dict(),
            )
            execution = {
                "status": "error",
                "message": str(exc),
            }
            trace.add(
                "result",
                "error",
                str(exc),
                error=agent_error.to_dict(),
            )
            debug_snapshot = build_debug_snapshot(
                raw_text=raw_text,
                structured_request=asdict(structured_request),
                plan=None,
                policy=None,
                execution=execution,
                error=agent_error,
            )
            runtime_context = planning_context or build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                policy=None,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=intent,
                structured_request=structured_request,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                error=agent_error,
                debug_snapshot=debug_snapshot,
                understanding=diagnostics_dict,
                planning=planning_dict,
                debug_understanding=debug_understanding,
            )
            payload["planning_error"] = error_info
            request_record = self._build_request_record(
                request_id=request_id,
                agent_input=agent_input,
                context=runtime_context,
                intent=intent,
                structured_request=structured_request,
                understanding=diagnostics_dict,
                planning=planning_dict,
                plan=None,
                policy=None,
                execution=execution,
                trace=trace,
                debug_snapshot=debug_snapshot,
                error=agent_error,
            )
            try:
                append_request_log(agent_input.cwd, request_record)
            except OSError:
                pass
            self._record_external_interop(
                agent_input=agent_input,
                request_id=request_id,
                context=runtime_context,
                execution=execution,
            )
            self._record_orchestration(
                agent_input=agent_input,
                request_id=request_id,
                execution=execution,
                context=runtime_context,
            )
            self._record_template_run(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                runtime_context=runtime_context,
                plan=None,
                policy=None,
                execution=execution,
            )
            return payload
        try:
            policy_context = planning_context or build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                policy=None,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )
            policy_contract = build_policy_context_contract(policy_context.to_dict())
            policy = evaluate_plan(
                plan,
                governance_config=self.governance_config,
                approve_risky=policy_contract.approve_risky,
                context_summary=policy_context.to_dict(),
            )
            trace.add(
                "policy",
                policy.decision,
                "Policy evaluation completed.",
                effective_risk_level=policy.effective_risk_level,
                policy_profile=policy.policy_profile,
                requires_confirmation=policy.requires_confirmation,
                protected_path_hits=policy.protected_path_hits,
                budget_usage=policy.budget_usage,
                policy_signal_status=(policy.signal_usage or {}).get("available") and (policy.policy_signals or {}).get("status"),
                policy_signal_warning_count=(policy.signal_usage or {}).get("warning_count"),
                policy_signal_reference_count=(policy.signal_usage or {}).get("reference_memory_count"),
                policy_signal_blocked_count=(policy.policy_signals or {}).get("recent_blocked_count"),
                policy_signal_confirmation_history_count=(
                    (policy.policy_signals or {}).get("recent_confirmation_required_count")
                ),
                pre_execution_context_status=(
                    ((policy.confirmation or {}).get("pre_execution_context") or {}).get("status")
                ),
                pre_execution_similar_request_count=(
                    ((((policy.confirmation or {}).get("pre_execution_context") or {}).get("recent_similar_requests") or {}).get("count"))
                ),
            )
            if policy.decision == "allow":
                if not policy.normalized_steps and policy.normalized_step is None:
                    execution = {
                        "status": "error",
                        "message": "Policy allowed execution without normalized steps.",
                    }
                    agent_error = classify_error(
                        stage="executor",
                        code="runtime_missing_normalized_steps",
                        message=execution["message"],
                        details={"decision": policy.decision},
                    )
                    trace.add(
                        "executor",
                        "failed",
                        "Executor could not start because normalized steps were missing.",
                        error=agent_error.to_dict(),
                    )
                else:
                    trace.add(
                        "executor",
                        "started",
                        "Executor started task execution.",
                        step_count=len(policy.normalized_steps),
                        flow_type=plan.flow_type,
                    )
                    runtime_context = build_runtime_context(
                        agent_input=agent_input,
                        request_id=request_id,
                        structured_request=structured_request,
                        policy=policy,
                        execute_requested=execute,
                        effective_execute=effective_execute,
                        force=force,
                        approve_risky=approve_risky,
                    )
                    task = build_execution_task(
                        policy.normalized_steps,
                        policy_decision=policy,
                        runtime_context_summary=runtime_context.to_dict(),
                    )
                    execution = execute_task(task, governance_config=self.governance_config).to_payload()
                    trace.add(
                        "executor",
                        str(execution.get("status", "unknown")),
                        str(execution.get("message", "")),
                        execution_summary=summarize_execution_payload(execution),
                    )
            else:
                execution_status = "blocked" if policy.decision == "block" else policy.decision
                execution = {
                    "status": execution_status,
                    "message": " ".join(policy.reasons).strip(),
                }
                agent_error = classify_error(
                    stage="policy",
                code=f"policy_{policy.decision}",
                message=execution["message"],
                details=summarize_policy_payload(_safe_asdict(policy)) or {},
            )
                trace.add(
                    "policy",
                    execution_status,
                    "Policy blocked execution.",
                    error=agent_error.to_dict(),
                )
        except Exception as exc:
            error_stage = "policy" if policy is None else "executor"
            agent_error = classify_error(
                stage=error_stage,
                code="unexpected_runtime_error",
                message=str(exc),
                details={"exception_type": type(exc).__name__},
            )
            execution = {
                "status": "error",
                "message": str(exc),
            }
            trace.add(
                "executor",
                "failed",
                "Executor or policy raised an unexpected internal error.",
                error=agent_error.to_dict(),
            )

        if agent_error is None and execution.get("status") in {"failed", "error", "unsupported", "blocked", "partial_failed"}:
            agent_error = classify_error(
                stage="executor" if execution.get("status") in {"failed", "error", "partial_failed"} else "policy",
                code=f"execution_{execution.get('status', 'error')}",
                message=str(execution.get("message", "")),
                details=summarize_execution_payload(execution) or {},
            )

        debug_snapshot = build_debug_snapshot(
            raw_text=raw_text,
            structured_request=asdict(structured_request),
            plan=asdict(plan) if plan is not None else None,
            policy=asdict(policy) if policy is not None else None,
            execution=execution,
            error=agent_error,
        )

        if runtime_context is None:
            runtime_context = build_runtime_context(
                agent_input=agent_input,
                request_id=request_id,
                structured_request=structured_request,
                policy=policy,
                execute_requested=execute,
                effective_execute=effective_execute,
                force=force,
                approve_risky=approve_risky,
            )

        request_record = self._build_request_record(
            request_id=request_id,
            agent_input=agent_input,
            context=runtime_context,
            intent=intent,
            structured_request=structured_request,
            understanding=diagnostics_dict,
            planning=planning_dict,
            plan=plan,
            policy=policy,
            execution=execution,
            trace=trace,
            debug_snapshot=debug_snapshot,
            error=agent_error,
        )
        try:
            append_request_log(agent_input.cwd, request_record)
        except OSError:
            pass
        self._record_external_interop(
            agent_input=agent_input,
            request_id=request_id,
            execution=execution,
            context=runtime_context,
        )
        orchestration_run_id = self._record_orchestration(
            agent_input=agent_input,
            request_id=request_id,
            execution=execution,
            context=runtime_context,
        )
        post_execution_memory_summary = self._build_post_execution_memory_summary(
            agent_input=agent_input,
            context=runtime_context,
            execution=execution,
            request_id=request_id,
            orchestration_run_id=orchestration_run_id,
        )
        follow_up_references = self._build_follow_up_references(
            agent_input=agent_input,
            context=runtime_context,
            execution=execution,
            request_id=request_id,
            post_execution_memory_summary=post_execution_memory_summary,
            orchestration_run_id=orchestration_run_id,
        )
        interaction_affordances = self._build_interaction_affordances(
            agent_input=agent_input,
            context=runtime_context,
            request_id=request_id,
            execution=execution,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            orchestration_run_id=orchestration_run_id,
            policy=policy,
        )
        command_templates = self._build_command_templates(
            context=runtime_context,
            follow_up_references=follow_up_references,
            interaction_affordances=interaction_affordances,
            post_execution_memory_summary=post_execution_memory_summary,
            orchestration_run_id=orchestration_run_id,
            execution=execution,
            policy=policy,
        )
        session_continuity = self._build_session_continuity(
            context=runtime_context,
            follow_up_references=follow_up_references,
            command_templates=command_templates,
            post_execution_memory_summary=post_execution_memory_summary,
            orchestration_run_id=orchestration_run_id,
            execution=execution,
            policy=policy,
        )
        user_response_context = self._build_user_response_context(
            agent_input=agent_input,
            context=runtime_context,
            request_id=request_id,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            orchestration_run_id=orchestration_run_id,
        )
        shell_handoff_contract = self._build_shell_handoff_contract(
            primary_result=build_shell_primary_result(
                execution,
                context_summary=runtime_context.to_dict(),
                run_id=orchestration_run_id,
            ),
            user_response_context=user_response_context,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
        )
        execution["post_execution_memory_summary"] = summarize_post_execution_memory_summary_payload(
            post_execution_memory_summary
        )
        execution["follow_up_references"] = summarize_follow_up_references_payload(
            follow_up_references
        )
        execution["interaction_affordances"] = summarize_interaction_affordances_payload(
            interaction_affordances
        )
        execution["command_templates"] = summarize_command_templates_payload(
            command_templates
        )
        execution["session_continuity"] = summarize_session_continuity_payload(
            session_continuity
        )
        execution["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
            shell_handoff_contract
        )
        execution_result = execution.get("result")
        if isinstance(execution_result, dict):
            execution_result["post_execution_memory_summary"] = summarize_post_execution_memory_summary_payload(
                post_execution_memory_summary
            )
            execution_result["follow_up_references"] = summarize_follow_up_references_payload(
                follow_up_references
            )
            execution_result["interaction_affordances"] = summarize_interaction_affordances_payload(
                interaction_affordances
            )
            execution_result["command_templates"] = summarize_command_templates_payload(
                command_templates
            )
            execution_result["session_continuity"] = summarize_session_continuity_payload(
                session_continuity
            )
            execution_result["shell_handoff_contract"] = summarize_shell_handoff_contract_payload(
                shell_handoff_contract
            )
        self._record_template_run(
            agent_input=agent_input,
            request_id=request_id,
            structured_request=structured_request,
            runtime_context=runtime_context,
            plan=plan,
            policy=policy,
            execution=execution,
        )
        trace.add(
            "post_execution",
            str(post_execution_memory_summary.get("status", "empty")),
            "Post-execution memory summary prepared.",
            similar_completed_count=(
                ((post_execution_memory_summary.get("recent_similar_completed_actions") or {}).get("count"))
            ),
            target_failure_count=(
                ((post_execution_memory_summary.get("recent_target_failures") or {}).get("count"))
            ),
            related_reference_count=(
                len(post_execution_memory_summary.get("reference_memory_ids", []))
                if isinstance(post_execution_memory_summary.get("reference_memory_ids"), list)
                else 0
            ),
            follow_up_reference_count=(
                len(follow_up_references.get("reference_memory_ids", []))
                if isinstance(follow_up_references.get("reference_memory_ids"), list)
                else 0
            ),
            interaction_affordance_count=(
                len(interaction_affordances.get("items", []))
                if isinstance(interaction_affordances.get("items"), list)
                else 0
            ),
            command_template_count=(
                len(command_templates.get("items", []))
                if isinstance(command_templates.get("items"), list)
                else 0
            ),
            session_continuity_status=str(session_continuity.get("status", "empty")),
            shell_handoff_status=str(shell_handoff_contract.get("status", "empty")),
            user_response_mode="concise",
        )
        trace.add(
            "result",
            str(execution.get("status", "unknown")),
            str(execution.get("message", "")),
            error=agent_error.to_dict() if agent_error is not None else None,
        )
        payload = self._build_payload(
            request_id=request_id,
            agent_input=agent_input,
            context=runtime_context,
            intent=intent,
            structured_request=structured_request,
            plan=plan,
            policy=policy,
            execution=execution,
            trace=trace,
            error=agent_error,
            debug_snapshot=debug_snapshot,
            understanding=diagnostics_dict,
            planning=planning_dict,
            debug_understanding=debug_understanding,
            post_execution_memory_summary=post_execution_memory_summary,
            follow_up_references=follow_up_references,
            interaction_affordances=interaction_affordances,
            command_templates=command_templates,
            session_continuity=session_continuity,
            shell_handoff_contract=shell_handoff_contract,
            user_response_context=user_response_context,
        )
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
