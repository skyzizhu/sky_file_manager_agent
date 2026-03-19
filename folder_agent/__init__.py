"""Minimal agent package for the folder demo."""

__all__ = [
    "AgentIntent",
    "AgentPlan",
    "FolderAgentRunner",
    "PlanStep",
    "PolicyDecision",
    "PolicyExecutionStep",
    "PlannerOutput",
    "UnderstandingService",
    "SubAgentSpec",
    "build_plan",
    "build_sub_agents",
    "infer_intent",
]


def __getattr__(name: str):
    if name in {
        "AgentPlan",
        "FolderAgentRunner",
        "PlanStep",
        "PolicyDecision",
        "PolicyExecutionStep",
        "PlannerOutput",
        "UnderstandingService",
        "build_plan",
    }:
        from .runner import (
            AgentPlan,
            FolderAgentRunner,
            build_plan,
        )
        from .planner import PlanStep, PlannerOutput
        from .policy import PolicyDecision, PolicyExecutionStep
        from .understanding import UnderstandingService

        exports = {
            "AgentPlan": AgentPlan,
            "FolderAgentRunner": FolderAgentRunner,
            "PlanStep": PlanStep,
            "PolicyDecision": PolicyDecision,
            "PolicyExecutionStep": PolicyExecutionStep,
            "PlannerOutput": PlannerOutput,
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
