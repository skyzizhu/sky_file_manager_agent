"""Minimal agent package for the folder demo."""

__all__ = [
    "AgentIntent",
    "AgentPlan",
    "ExecutionContext",
    "ExecutionTask",
    "StepExecutionResult",
    "TaskExecutionResult",
    "FolderAgentRunner",
    "PlanningService",
    "PlanStep",
    "PolicyDecision",
    "PolicyExecutionStep",
    "PlannerOutput",
    "StructuredRequest",
    "StructuredRequestError",
    "UnderstandingService",
    "SubAgentSpec",
    "build_plan",
    "build_sub_agents",
    "infer_intent",
]


def __getattr__(name: str):
    if name in {
        "AgentPlan",
        "ExecutionContext",
        "ExecutionTask",
        "StepExecutionResult",
        "TaskExecutionResult",
        "FolderAgentRunner",
        "PlanningService",
        "PlanStep",
        "PolicyDecision",
        "PolicyExecutionStep",
        "PlannerOutput",
        "StructuredRequest",
        "StructuredRequestError",
        "UnderstandingService",
        "build_plan",
    }:
        from .runner import (
            AgentPlan,
            FolderAgentRunner,
            build_plan,
        )
        from .executor import (
            ExecutionContext,
            ExecutionTask,
            StepExecutionResult,
            TaskExecutionResult,
        )
        from .planning_service import PlanningService
        from .planner import PlanStep, PlannerOutput
        from .policy import PolicyDecision, PolicyExecutionStep
        from .structured_request import StructuredRequest, StructuredRequestError
        from .understanding import UnderstandingService

        exports = {
            "AgentPlan": AgentPlan,
            "ExecutionContext": ExecutionContext,
            "ExecutionTask": ExecutionTask,
            "StepExecutionResult": StepExecutionResult,
            "TaskExecutionResult": TaskExecutionResult,
            "FolderAgentRunner": FolderAgentRunner,
            "PlanningService": PlanningService,
            "PlanStep": PlanStep,
            "PolicyDecision": PolicyDecision,
            "PolicyExecutionStep": PolicyExecutionStep,
            "PlannerOutput": PlannerOutput,
            "StructuredRequest": StructuredRequest,
            "StructuredRequestError": StructuredRequestError,
            "UnderstandingService": UnderstandingService,
            "build_plan": build_plan,
        }
        return exports[name]

    if name in {"AgentIntent", "infer_intent"}:
        from .intents import AgentIntent, infer_intent

        exports = {
            "AgentIntent": AgentIntent,
            "infer_intent": infer_intent,
        }
        return exports[name]

    if name in {"SubAgentSpec", "build_sub_agents"}:
        from .sub_agents import SubAgentSpec, build_sub_agents

        exports = {
            "SubAgentSpec": SubAgentSpec,
            "build_sub_agents": build_sub_agents,
        }
        return exports[name]

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
