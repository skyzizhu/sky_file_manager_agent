"""Minimal agent package for the folder demo."""

__all__ = [
    "AgentIntent",
    "AgentPlan",
    "FolderAgentRunner",
    "SubAgentSpec",
    "build_plan",
    "build_sub_agents",
    "infer_intent",
]


def __getattr__(name: str):
    if name in {"AgentIntent", "AgentPlan", "FolderAgentRunner", "build_plan", "infer_intent"}:
        from .runner import (
            AgentIntent,
            AgentPlan,
            FolderAgentRunner,
            build_plan,
            infer_intent,
        )

        exports = {
            "AgentIntent": AgentIntent,
            "AgentPlan": AgentPlan,
            "FolderAgentRunner": FolderAgentRunner,
            "build_plan": build_plan,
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
