import argparse
import json
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Optional

from .executor import (
    ExecutionTask,
    build_execution_task,
    execute_steps,
    execute_task,
)
from .errors import AgentError, classify_error
from .governance import GovernanceConfig, load_governance_config
from .input_layer import InputLayer, parse_metadata, read_raw_text
from .intents import AgentIntent, infer_intent
from .planner import PlannerOutput, build_plan as build_planner_output
from .planning_service import PlanningDiagnostics, PlannerServiceError, PlanningService
from .observability import (
    RequestTrace,
    append_request_log,
    build_debug_snapshot,
    generate_request_id,
    summarize_execution_payload,
    summarize_plan_payload,
    summarize_policy_payload,
)
from .policy import evaluate_plan
from .structured_request import StructuredRequestError, normalize_intent_to_structured_request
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
    def _build_payload(
        *,
        request_id: str,
        agent_input: object,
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
    ) -> Dict[str, object]:
        payload: Dict[str, object] = {
            "request_id": request_id,
            "input": _safe_asdict(agent_input),
            "intent": _safe_asdict(intent),
            "structured_request": _safe_asdict(structured_request),
            "plan": _safe_asdict(plan),
            "policy": _safe_asdict(policy),
            "execution": execution,
            "trace": trace.to_dict(),
            "error": error.to_dict() if error is not None else None,
            "debug_snapshot": debug_snapshot,
        }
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
        intent: Optional[AgentIntent],
        understanding: Optional[Dict[str, object]],
        planning: Optional[Dict[str, object]],
        plan: Optional[PlannerOutput],
        policy: Optional[object],
        execution: Dict[str, object],
        trace: RequestTrace,
        debug_snapshot: Dict[str, object],
        error: Optional[AgentError],
    ) -> Dict[str, object]:
        plan_payload = _safe_asdict(plan)
        policy_payload = _safe_asdict(policy)
        return {
            "request_id": request_id,
            "created_at": trace.events[0].at if trace.events else None,
            "cwd": getattr(agent_input, "cwd", None),
            "source": getattr(agent_input, "source", None),
            "action": getattr(intent, "action", None),
            "resource_type": getattr(intent, "resource_type", None),
            "flow_type": getattr(intent, "flow_type", None),
            "understanding": understanding,
            "planning": planning,
            "plan_summary": summarize_plan_payload(plan_payload),
            "policy_summary": summarize_policy_payload(policy_payload),
            "execution_summary": summarize_execution_payload(execution),
            "trace": trace.to_dict(),
            "debug_snapshot": debug_snapshot,
            "error": error.to_dict() if error is not None else None,
        }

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
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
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
            try:
                append_request_log(
                    agent_input.cwd,
                    self._build_request_record(
                        request_id=request_id,
                        agent_input=agent_input,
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
                    ),
                )
            except OSError:
                pass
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
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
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
            try:
                append_request_log(
                    agent_input.cwd,
                    self._build_request_record(
                        request_id=request_id,
                        agent_input=agent_input,
                        intent=intent,
                        understanding=diagnostics_dict,
                        planning=None,
                        plan=None,
                        policy=None,
                        execution=execution,
                        trace=trace,
                        debug_snapshot=debug_snapshot,
                        error=agent_error,
                    ),
                )
            except OSError:
                pass
            return payload

        try:
            if hasattr(self.planning_service, "plan_with_diagnostics"):
                plan, planning_diagnostics = self.planning_service.plan_with_diagnostics(
                    request=structured_request,
                    cwd=agent_input.cwd,
                    execute=execute,
                    force=force,
                )
            else:
                plan = self.planning_service.plan(
                    request=structured_request,
                    cwd=agent_input.cwd,
                    execute=execute,
                    force=force,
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
            payload = self._build_payload(
                request_id=request_id,
                agent_input=agent_input,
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
            try:
                append_request_log(
                    agent_input.cwd,
                    self._build_request_record(
                        request_id=request_id,
                        agent_input=agent_input,
                        intent=intent,
                        understanding=diagnostics_dict,
                        planning=planning_dict,
                        plan=None,
                        policy=None,
                        execution=execution,
                        trace=trace,
                        debug_snapshot=debug_snapshot,
                        error=agent_error,
                    ),
                )
            except OSError:
                pass
            return payload
        try:
            policy = evaluate_plan(
                plan,
                approve_risky=approve_risky,
                governance_config=self.governance_config,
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
                    task = build_execution_task(policy.normalized_steps, policy_decision=policy)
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

        trace.add(
            "result",
            str(execution.get("status", "unknown")),
            str(execution.get("message", "")),
            error=agent_error.to_dict() if agent_error is not None else None,
        )

        debug_snapshot = build_debug_snapshot(
            raw_text=raw_text,
            structured_request=asdict(structured_request),
            plan=asdict(plan) if plan is not None else None,
            policy=asdict(policy) if policy is not None else None,
            execution=execution,
            error=agent_error,
        )

        payload = self._build_payload(
            request_id=request_id,
            agent_input=agent_input,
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
        )
        try:
            append_request_log(
                agent_input.cwd,
                self._build_request_record(
                    request_id=request_id,
                    agent_input=agent_input,
                    intent=intent,
                    understanding=diagnostics_dict,
                    planning=planning_dict,
                    plan=plan,
                    policy=policy,
                    execution=execution,
                    trace=trace,
                    debug_snapshot=debug_snapshot,
                    error=agent_error,
                ),
            )
        except OSError:
            pass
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
