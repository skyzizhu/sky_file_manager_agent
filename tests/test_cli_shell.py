import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from folder_agent.cli_shell import (
    build_shell_view,
    render_shell_output,
    run_interactive_shell,
)


class _FakeRunner:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def run(self, **kwargs):
        self.calls.append(dict(kwargs))
        if self._responses:
            return self._responses.pop(0)
        raise AssertionError("No fake response remaining.")


def _handoff_payload(
    *,
    status="ready",
    message="Created notes.txt",
    task_id="task-1",
    run_id="",
    affordances=None,
    templates=None,
    continuity=None,
):
    return {
        "shell_handoff_contract": {
            "status": status,
            "contract_version": "1.0",
            "mode": "handoff",
            "required_fields": [
                "primary_result",
                "user_response_context",
                "interaction_affordances",
                "command_templates",
                "session_continuity",
            ],
            "primary_result": {
                "status": "executed" if status == "ready" else status,
                "outcome": "success" if status == "ready" else status,
                "message": message,
                "action": "create",
                "resource_type": "file",
                "target": "notes.txt",
                "task_id": task_id,
                "run_id": run_id,
            },
            "user_response_context": {
                "status": "ready" if status == "ready" else "empty",
                "what_happened": {"status": "ready", "similar_completed_count": 1},
                "what_you_can_check_next": {"follow_up_references": {"status": "ready"}},
            },
            "interaction_affordances": affordances
            or {
                "status": "ready",
                "items": [
                    {
                        "affordance_type": "show_task_detail",
                        "label": "Show task detail",
                        "target_id": task_id,
                        "reason": "task_detail_can_be_opened",
                        "recommended_mode": "detailed",
                        "safe_to_preview": True,
                        "requires_explicit_confirmation": False,
                    }
                ],
            },
            "command_templates": templates
            or {
                "status": "ready",
                "items": [
                    {
                        "template_type": "show_task_detail",
                        "label": "Show task detail",
                        "command_text": f"show task {task_id}",
                        "natural_language_form": f"Show task {task_id}",
                        "target_id": task_id,
                        "requires_confirmation": False,
                        "safe_preview_first": True,
                        "reason": "task_detail_can_be_opened",
                    }
                ],
            },
            "session_continuity": continuity
            or {
                "status": "ready",
                "focus": {"task_id": task_id, "run_id": run_id},
                "carry_forward_references": {
                    "related_task_id": task_id,
                    "related_orchestration_run_id": run_id,
                    "recent_similar_request_id": "req-1",
                },
                "carry_forward_command_templates": {
                    "status": "ready",
                    "count": 1,
                    "items": [
                        {
                            "template_type": "show_task_detail",
                            "label": "Show task detail",
                            "command_text": f"show task {task_id}",
                            "target_id": task_id,
                            "reason": "task_detail_can_be_opened",
                        }
                    ],
                },
                "active_handoff": {"status": "ready", "queue": "workbench_activity"},
            },
            "warnings": [],
        },
        "debug_snapshot": {"secret": "should-not-leak"},
        "execution": {"status": "executed", "message": message},
    }


class CliShellTests(unittest.TestCase):
    def test_build_shell_view_only_consumes_shell_handoff_contract(self) -> None:
        payload = _handoff_payload()
        payload["execution"]["message"] = "internal-only"
        payload["debug_snapshot"]["secret"] = "secret"
        view = build_shell_view(payload, mode="concise")
        self.assertEqual(view["primary_result"]["message"], "Created notes.txt")
        self.assertNotIn("debug_snapshot", view)
        self.assertNotIn("execution", view)

    def test_render_shell_output_concise_uses_shell_handoff_contract(self) -> None:
        rendered = render_shell_output(_handoff_payload(), mode="concise")
        self.assertIn("Result:", rendered)
        self.assertIn("Created notes.txt", rendered)
        self.assertIn("Interaction Affordances:", rendered)
        self.assertIn("Command Templates:", rendered)
        self.assertIn("Session Continuity:", rendered)
        self.assertNotIn("debug_snapshot", rendered)
        self.assertNotIn("should-not-leak", rendered)

    def test_render_shell_output_detailed_keeps_stable_empty_state(self) -> None:
        rendered = render_shell_output(
            _handoff_payload(
                status="empty",
                message="No changes.",
                affordances={"status": "empty", "items": []},
                templates={"status": "empty", "items": []},
                continuity={"status": "empty"},
            ),
            mode="detailed",
        )
        self.assertIn("Result:", rendered)
        self.assertIn("No changes.", rendered)
        self.assertIn("Interaction Affordances:\n  none", rendered)
        self.assertIn("Command Templates:\n  none", rendered)
        self.assertIn("Session Continuity:\n  none", rendered)

    def test_interactive_shell_supports_help_mode_and_exit(self) -> None:
        fake_runner = _FakeRunner([])
        input_stream = io.StringIO("help\nmode detailed\nquit\n")
        output_stream = io.StringIO()
        run_interactive_shell(
            runner=fake_runner,
            input_stream=input_stream,
            output_stream=output_stream,
            mode="concise",
        )
        output = output_stream.getvalue()
        self.assertIn("Folder agent shell started", output)
        self.assertIn("Commands:", output)
        self.assertIn("Mode set to detailed.", output)
        self.assertIn("Exiting shell.", output)
        self.assertEqual(fake_runner.calls, [])

    def test_interactive_shell_bridges_numbered_template_via_runner(self) -> None:
        first = _handoff_payload(
            templates={
                "status": "ready",
                "items": [
                    {
                        "template_type": "undo_task",
                        "label": "Undo task",
                        "command_text": "undo task task-1",
                        "natural_language_form": "Undo task task-1",
                        "target_id": "task-1",
                        "requires_confirmation": True,
                        "safe_preview_first": True,
                        "reason": "undoable_task_history_is_available",
                    }
                ],
            },
        )
        second = _handoff_payload(message="Undid task-1", task_id="task-2")
        fake_runner = _FakeRunner([first, second])
        input_stream = io.StringIO("Create file notes.txt\n1\nquit\n")
        output_stream = io.StringIO()
        run_interactive_shell(
            runner=fake_runner,
            input_stream=input_stream,
            output_stream=output_stream,
            cwd="/tmp/workspace",
            source="cli_shell",
        )
        self.assertEqual(len(fake_runner.calls), 2)
        self.assertEqual(fake_runner.calls[0]["raw_text"], "Create file notes.txt")
        self.assertEqual(fake_runner.calls[1]["raw_text"], "undo task task-1")
        self.assertEqual(fake_runner.calls[1]["source"], "cli_shell_template")
        self.assertIn("Running template: Undo task -> undo task task-1", output_stream.getvalue())

    def test_interactive_shell_supports_template_lookup_by_target_id(self) -> None:
        first = _handoff_payload(
            templates={
                "status": "ready",
                "items": [
                    {
                        "template_type": "show_orchestration_detail",
                        "label": "Show orchestration detail",
                        "command_text": "show orchestration run-9",
                        "natural_language_form": "Show orchestration run-9",
                        "target_id": "run-9",
                        "requires_confirmation": False,
                        "safe_preview_first": True,
                        "reason": "orchestration_history_is_available",
                    }
                ],
            },
        )
        second = _handoff_payload(message="Loaded orchestration run-9.", run_id="run-9")
        fake_runner = _FakeRunner([first, second])
        run_interactive_shell(
            runner=fake_runner,
            input_stream=io.StringIO("Show system dashboard\ntemplate-id run-9\nquit\n"),
            output_stream=io.StringIO(),
        )
        self.assertEqual(fake_runner.calls[1]["raw_text"], "show orchestration run-9")

    def test_interactive_shell_handles_missing_template_reference(self) -> None:
        fake_runner = _FakeRunner([_handoff_payload(templates={"status": "empty", "items": []})])
        output_stream = io.StringIO()
        run_interactive_shell(
            runner=fake_runner,
            input_stream=io.StringIO("Show system dashboard\n1\nquit\n"),
            output_stream=output_stream,
        )
        output = output_stream.getvalue()
        self.assertIn("No matching command template is available for that reference.", output)
        self.assertEqual(len(fake_runner.calls), 1)

    def test_interactive_shell_prompt_uses_session_continuity_focus(self) -> None:
        fake_runner = _FakeRunner([_handoff_payload(task_id="task-42", run_id="run-7")])
        output_stream = io.StringIO()
        run_interactive_shell(
            runner=fake_runner,
            input_stream=io.StringIO("Show system dashboard\nquit\n"),
            output_stream=output_stream,
        )
        output = output_stream.getvalue()
        self.assertIn("folder-shell[concise]>", output)
        self.assertIn("folder-shell[task:task-42, run:run-7|concise]>", output)

    def test_cli_shell_module_supports_one_shot_natural_language_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            command = [
                sys.executable,
                "-m",
                "folder_agent.cli_shell",
                "Show",
                "system",
                "dashboard",
                "--cwd",
                tmpdir,
                "--mode",
                "concise",
            ]
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                capture_output=True,
                text=True,
            )
            stdout = completed.stdout
            self.assertIn("Result:", stdout)
            self.assertIn("Interaction Affordances:", stdout)
            self.assertIn("Command Templates:", stdout)
            self.assertNotIn("\"debug_snapshot\"", stdout)
            self.assertNotIn("\"trace\"", stdout)

    def test_cli_shell_module_supports_interactive_loop_subprocess(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            command = [
                sys.executable,
                "-m",
                "folder_agent.cli_shell",
                "--interactive",
                "--cwd",
                tmpdir,
                "--mode",
                "concise",
            ]
            completed = subprocess.run(
                command,
                cwd=Path(__file__).resolve().parents[1],
                check=True,
                input="help\nquit\n",
                capture_output=True,
                text=True,
            )
            stdout = completed.stdout
            self.assertIn("Folder agent shell started", stdout)
            self.assertIn("Commands:", stdout)
            self.assertIn("Exiting shell.", stdout)


if __name__ == "__main__":
    unittest.main()
