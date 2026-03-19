#!/usr/bin/env python3

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass(frozen=True)
class SubAgentSpec:
    key: str
    name: str
    mission: str
    reads: List[str]
    deliverables: List[str]
    constraints: List[str]
    starter_prompt: str


def _repo_paths(project_root: Path) -> dict:
    root = project_root.expanduser().resolve()
    return {
        "root": str(root),
        "readme_cli": str(root / "README_folder_cli.md"),
        "readme_agent": str(root / "README_folder_agent_input.md"),
        "readme_runtime": str(root / "README_folder_agent.md"),
        "pyproject": str(root / "pyproject.toml"),
        "cli": str(root / "folder_cli" / "cli.py"),
        "input_layer": str(root / "folder_agent" / "input_layer.py"),
        "runner": str(root / "folder_agent" / "runner.py"),
        "sub_agents": str(root / "folder_agent" / "sub_agents.py"),
        "core_ops": str(root / "folder_core" / "operations.py"),
    }


def build_sub_agents(project_root: str = ".") -> List[SubAgentSpec]:
    paths = _repo_paths(Path(project_root))

    return [
        SubAgentSpec(
            key="project_planner",
            name="Project Planner",
            mission=(
                "Read the repository and turn the current demo into a practical "
                "technical roadmap for the folder agent."
            ),
            reads=[
                paths["readme_cli"],
                paths["readme_agent"],
                paths["readme_runtime"],
                paths["pyproject"],
                paths["cli"],
                paths["input_layer"],
                paths["runner"],
                paths["core_ops"],
            ],
            deliverables=[
                "Current project positioning and maturity assessment",
                "Recommended agent architecture layers and module boundaries",
                "3-5 ordered milestones with goals, outputs, dependencies, and risks",
                "Guidance for how folder_cli and folder_agent should relate",
            ],
            constraints=[
                "Do not modify files.",
                "Ground conclusions in the current repository.",
                "Prefer concrete module-level advice over generic agent theory.",
            ],
            starter_prompt=(
                "Read the current repository at {root}. Focus on {pyproject}, "
                "{readme_cli}, {readme_agent}, {readme_runtime}, {cli}, "
                "{input_layer}, {runner}, and {core_ops}. Output "
                "a repository-specific technical plan covering: 1) project "
                "positioning and current-state judgment; 2) recommended agent "
                "architecture layers and module responsibilities; 3) the next "
                "3-5 milestones, in order, with goal, deliverable, dependency, "
                "and risk for each; 4) how folder_cli and folder_agent should "
                "interact or share logic. Do not edit files."
            ).format(**paths),
        ),
        SubAgentSpec(
            key="implementation_engineer",
            name="Implementation Engineer",
            mission=(
                "Take the current demo forward by implementing the smallest "
                "useful folder-agent capability beyond raw input collection."
            ),
            reads=[
                paths["pyproject"],
                paths["cli"],
                paths["input_layer"],
                paths["runner"],
                paths["core_ops"],
            ],
            deliverables=[
                "A minimal end-to-end folder_agent increment",
                "Code changes that preserve the existing CLI behavior",
                "Usage notes or README updates for the new flow",
                "A simple verification path, ideally automated",
            ],
            constraints=[
                "Keep the implementation small and runnable.",
                "Reuse folder_cli logic where practical instead of duplicating it.",
                "Do not break current folder CLI commands.",
            ],
            starter_prompt=(
                "Work in the repository at {root}. Inspect the current code, then "
                "implement the most practical next increment so folder_agent moves "
                "beyond input-only behavior. Prefer a minimal closed loop such as "
                "intent recognition plus planning, or planning plus safe execution. "
                "Reuse logic from {cli} and {core_ops} where appropriate, avoid breaking existing "
                "CLI behavior, update documentation if needed, and provide a clear "
                "verification method."
            ).format(**paths),
        ),
        SubAgentSpec(
            key="review_architect",
            name="Review Architect",
            mission=(
                "Review the repository for correctness, maintainability, and "
                "agent-architecture gaps before the next round of development."
            ),
            reads=[
                paths["readme_cli"],
                paths["readme_agent"],
                paths["readme_runtime"],
                paths["pyproject"],
                paths["cli"],
                paths["input_layer"],
                paths["runner"],
                paths["core_ops"],
                paths["sub_agents"],
            ],
            deliverables=[
                "Prioritized findings with file references",
                "Behavioral or safety risks in the current code",
                "Missing layers in the agent architecture",
                "Testing and maintainability gaps",
            ],
            constraints=[
                "Do not modify files.",
                "Prioritize findings over summaries.",
                "Reference concrete files and lines whenever possible.",
            ],
            starter_prompt=(
                "Review the repository at {root} with a code-review and "
                "architecture-review mindset. Prioritize findings about bugs, "
                "behavior risks, missing agent layers, and testing gaps. Use "
                "specific references to {cli}, {input_layer}, {runner}, "
                "{core_ops}, and {sub_agents} where relevant. "
                "If there are no major bugs, state the residual risks clearly. "
                "Do not edit files."
            ).format(**paths),
        ),
    ]


def _filter_agents(
    specs: Iterable[SubAgentSpec], selected: Optional[Iterable[str]]
) -> List[SubAgentSpec]:
    if not selected:
        return list(specs)

    wanted = set(selected)
    return [spec for spec in specs if spec.key in wanted]


def _render_text(specs: Iterable[SubAgentSpec]) -> str:
    blocks = []
    for spec in specs:
        block = [
            f"[{spec.key}] {spec.name}",
            f"Mission: {spec.mission}",
            "Reads:",
            *[f"- {path}" for path in spec.reads],
            "Deliverables:",
            *[f"- {item}" for item in spec.deliverables],
            "Constraints:",
            *[f"- {item}" for item in spec.constraints],
            "Starter prompt:",
            spec.starter_prompt,
        ]
        blocks.append("\n".join(block))
    return "\n\n".join(blocks)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Print reusable sub-agent definitions for this repository."
    )
    parser.add_argument(
        "--project-root",
        default=".",
        help="Repository root used to resolve prompt file paths.",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format for the sub-agent definitions.",
    )
    parser.add_argument(
        "--agent",
        action="append",
        help="Optional agent key to print. Can be repeated.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    specs = _filter_agents(build_sub_agents(args.project_root), args.agent)
    if not specs:
        parser.error("No matching sub-agent definitions were found.")

    if args.format == "json":
        print(
            json.dumps(
                [asdict(spec) for spec in specs],
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    print(_render_text(specs))


if __name__ == "__main__":
    main()
