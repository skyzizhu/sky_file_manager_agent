import json
import subprocess
import sys
import unittest
from pathlib import Path

from folder_agent.sub_agents import build_sub_agents


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class SubAgentSpecTests(unittest.TestCase):
    def test_build_sub_agents_returns_expected_keys(self) -> None:
        specs = build_sub_agents(PROJECT_ROOT)

        self.assertEqual(
            [spec.key for spec in specs],
            ["project_planner", "implementation_engineer", "review_architect"],
        )

    def test_planner_prompt_references_repo_files(self) -> None:
        planner = build_sub_agents(PROJECT_ROOT)[0]

        self.assertIn("pyproject.toml", planner.starter_prompt)
        self.assertIn("folder_cli/cli.py", planner.starter_prompt)
        self.assertIn("folder_agent/input_layer.py", planner.starter_prompt)

    def test_cli_json_output_is_machine_readable(self) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "folder_agent.sub_agents",
                "--project-root",
                str(PROJECT_ROOT),
                "--format",
                "json",
            ],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )

        payload = json.loads(completed.stdout)
        self.assertEqual(len(payload), 3)
        self.assertEqual(payload[0]["key"], "project_planner")


if __name__ == "__main__":
    unittest.main()
