import unittest

from folder_agent.context_layer import (
    as_context_summary,
    build_executor_context_contract,
    build_governance_context,
    build_inherited_context_summary,
    build_planner_context_contract,
    build_policy_context_contract,
    normalize_collaboration_context,
    read_context_summary,
    read_orchestration_run_collaboration,
    read_orchestration_run_governance,
    read_external_interop_context_summary,
    read_orchestration_run_context_summary,
    read_request_log_context_summary,
    read_task_detail_context_summary,
    read_task_runtime_context_summary,
    read_workbench_item_context_summary,
)


class ContextLayerTests(unittest.TestCase):
    def test_as_context_summary_normalizes_dataclass_or_mapping_payload(self) -> None:
        payload = as_context_summary(
            {
                "workspace": {"request_id": "req-1"},
                "request": {"action": "show"},
            }
        )

        self.assertEqual(payload["workspace"]["request_id"], "req-1")
        self.assertEqual(payload["request"]["action"], "show")

    def test_context_contracts_share_execution_semantics(self) -> None:
        summary = {
            "workspace": {
                "cwd": "/workspace",
                "source": "external",
                "session_id": "sess-1",
                "request_id": "req-1",
            },
            "request": {
                "action": "delete",
                "resource_type": "file",
                "target": "notes.txt",
                "execute_requested": True,
                "effective_execute": True,
                "force": True,
                "approve_risky": False,
            },
            "connectors": {
                "external_connector_name": "partner_drop",
                "receipt_connector_name": "callback_sink",
                "delivery_connector_name": "delivery_drop",
                "bundle_name": "notes-sync",
                "max_retry_attempts": 4,
            },
            "governance": {
                "decision": "allow",
                "requires_confirmation": True,
                "approval_granted": True,
            },
            "planner_hints": {
                "status": "ready",
                "recent_similar_request_count": 2,
                "reference_memory_ids": ["request-req-1"],
                "warnings": ["recent_related_task_not_successful"],
            },
            "policy_signals": {
                "status": "ready",
                "recent_failure_count": 1,
                "recent_blocked_count": 1,
                "reference_memory_ids": ["request-req-1"],
                "warnings": ["recent_failure_pattern_detected"],
            },
        }

        planner = build_planner_context_contract(summary)
        policy = build_policy_context_contract(summary)
        executor = build_executor_context_contract(summary)

        self.assertTrue(planner.execute)
        self.assertTrue(planner.force)
        self.assertTrue(policy.approve_risky)
        self.assertEqual(policy.approval_state, "approved_execution")
        self.assertEqual(planner.planner_hints["recent_similar_request_count"], 2)
        self.assertEqual(policy.policy_signals["recent_blocked_count"], 1)
        self.assertEqual(policy.policy_signals["recent_failure_count"], 1)
        self.assertTrue(executor.should_record_external_interop)
        self.assertTrue(executor.should_record_orchestration)
        self.assertEqual(executor.orchestration_origin_kind, "external_request")
        self.assertEqual(executor.delivery_connector_name, "delivery_drop")

    def test_normalize_collaboration_context_supports_legacy_workbench_shape(self) -> None:
        payload = normalize_collaboration_context(
            {
                "scope": "workspace_only",
                "permissions": {
                    "view_roles": ["workspace_viewer"],
                    "edit_roles": ["workspace_operator"],
                },
                "handoff": {
                    "queue": "policy_review",
                    "required_action": "review_policy_block",
                    "assignee_role": "workspace_owner",
                },
                "delivery": {
                    "primary_channel": "governance_dashboard",
                    "secondary_channels": ["governance_dashboard", "workspace_inbox"],
                },
                "sharing": {
                    "can_reference": True,
                },
            }
        )

        self.assertEqual(payload["workspace_scope"], "workspace_only")
        self.assertEqual(payload["handoff"]["primary_channel"], "governance_dashboard")
        self.assertEqual(payload["delivery"]["primary_channel"], "governance_dashboard")
        self.assertIn("workspace_viewer", payload["delivery"]["audience_roles"])

    def test_build_governance_context_normalizes_collaboration_shape(self) -> None:
        payload = build_governance_context(
            risk_level="high",
            approval_required=True,
            approval_state="awaiting_confirmation",
            collaboration={
                "workspace_scope": "current_workspace",
                "permissions": {
                    "view_roles": ["workspace_viewer"],
                    "confirm_roles": ["workspace_owner"],
                },
                "handoff": {
                    "queue": "awaiting_confirmation",
                    "required_action": "confirm_execution",
                    "assignee_role": "workspace_owner",
                    "primary_channel": "workspace_inbox",
                },
            },
        )

        self.assertTrue(payload["approval_required"])
        self.assertEqual(payload["approval_state"], "awaiting_confirmation")
        self.assertEqual(
            payload["collaboration"]["delivery"]["primary_channel"],
            "workspace_inbox",
        )
        self.assertIn("workspace_owner", payload["collaboration"]["delivery"]["audience_roles"])

    def test_build_inherited_context_summary_preserves_lineage_and_overrides_request_fields(self) -> None:
        payload = build_inherited_context_summary(
            current_summary={
                "workspace": {
                    "cwd": "/workspace",
                    "source": "terminal",
                    "session_id": "sess-current",
                    "request_id": "req-current",
                },
                "request": {
                    "action": "redo",
                    "resource_type": "task",
                    "execute_requested": True,
                    "effective_execute": True,
                    "force": False,
                    "approve_risky": True,
                },
            },
            source_summary={
                "workspace": {
                    "cwd": "/workspace",
                    "source": "external",
                    "session_id": "sess-source",
                    "request_id": "req-source",
                },
                "request": {
                    "action": "create",
                    "resource_type": "file",
                    "target": "notes.txt",
                    "execute_requested": True,
                    "effective_execute": True,
                },
                "connectors": {
                    "delivery_connector_name": "delivery_drop",
                    "bundle_name": "notes-sync",
                },
            },
            action="create",
            resource_type="file",
            target="notes.txt",
            request_id="req-derived",
            effective_execute=True,
            relation_type="redo",
            source_task_id="task-source",
        )

        self.assertEqual(payload["workspace"]["request_id"], "req-derived")
        self.assertEqual(payload["workspace"]["source"], "terminal")
        self.assertEqual(payload["connectors"]["delivery_connector_name"], "delivery_drop")
        self.assertEqual(payload["lineage"]["relation_type"], "redo")
        self.assertEqual(payload["lineage"]["source_task_id"], "task-source")
        self.assertEqual(payload["lineage"]["source_request_id"], "req-source")
        self.assertEqual(payload["lineage"]["source_workspace_source"], "external")

    def test_generic_read_context_dispatch_and_orchestration_governance_adapter(self) -> None:
        orchestration_record = {
            "origin": {
                "trigger_source": "external",
                "request_id": "req-orch",
            },
            "delivery": {
                "connector_name": "delivery_drop",
                "callback_connector": "callback_sink",
                "bundle_name": "notes-sync",
            },
            "governance": {
                "risk_level": "high",
                "approval_required": True,
                "approval_state": "awaiting_confirmation",
                "collaboration": {
                    "handoff": {"queue": "policy_review"},
                    "delivery": {"primary_channel": "governance_dashboard"},
                },
            },
        }

        context_payload = read_context_summary("orchestration_run", orchestration_record)
        governance_payload = read_orchestration_run_governance(orchestration_record)
        collaboration_payload = read_orchestration_run_collaboration(orchestration_record)

        self.assertEqual(context_payload["workspace"]["request_id"], "req-orch")
        self.assertEqual(governance_payload["approval_state"], "awaiting_confirmation")
        self.assertEqual(collaboration_payload["handoff"]["queue"], "policy_review")
        self.assertEqual(collaboration_payload["delivery"]["primary_channel"], "governance_dashboard")

    def test_read_request_log_context_summary_recovers_legacy_shape(self) -> None:
        payload = read_request_log_context_summary(
            {
                "request_id": "req-legacy",
                "action": "show",
                "resource_type": "diagnostic",
                "input": {
                    "cwd": "/workspace",
                    "source": "external",
                    "session_id": "sess-1",
                },
                "policy_summary": {
                    "decision": "allow",
                    "policy_profile": "balanced",
                    "effective_risk_level": "low",
                    "protected_path_hits": [],
                    "confirmation": {
                        "required": False,
                        "collaboration": {
                            "workspace_scope": "current_workspace",
                            "handoff": {
                                "queue": "ready_for_execution",
                                "required_action": "execute",
                                "assignee_role": "workspace_operator",
                                "primary_channel": "workbench_activity",
                            },
                        },
                    },
                },
            }
        )

        self.assertEqual(payload["workspace"]["request_id"], "req-legacy")
        self.assertEqual(payload["workspace"]["source"], "external")
        self.assertEqual(payload["request"]["action"], "show")
        self.assertEqual(payload["governance"]["decision"], "allow")
        self.assertEqual(payload["collaboration"]["queue"], "ready_for_execution")

    def test_read_runtime_and_task_detail_context_summary_recover_legacy_shapes(self) -> None:
        runtime_payload = read_task_runtime_context_summary(
            {
                "base_path": "/workspace",
                "action": "copy",
                "resource_type": "file",
                "flow_type": "search_then_copy",
                "governance_risk_level": "medium",
                "governance_policy_profile": "strict",
                "governance_protected_path_hits": ["archive"],
                "governance_confirmation_reasons": ["batch_operation"],
            }
        )
        detail_payload = read_task_detail_context_summary(
            {
                "task_id": "task-1",
                "action": "copy",
                "resource_type": "file",
                "flow_type": "search_then_copy",
                "runtime": {
                    "context": {
                        "workspace": {"cwd": "/workspace", "source": "external"},
                        "request": {"action": "copy", "resource_type": "file"},
                    }
                },
            }
        )

        self.assertEqual(runtime_payload["workspace"]["cwd"], "/workspace")
        self.assertEqual(runtime_payload["request"]["flow_type"], "search_then_copy")
        self.assertEqual(runtime_payload["governance"]["policy_profile"], "strict")
        self.assertEqual(detail_payload["workspace"]["source"], "external")
        self.assertEqual(detail_payload["request"]["action"], "copy")

    def test_read_orchestration_external_and_workbench_context_summary_recover_legacy_shapes(self) -> None:
        orchestration_payload = read_orchestration_run_context_summary(
            {
                "origin": {
                    "trigger_source": "external",
                    "request_id": "req-orch",
                },
                "delivery": {
                    "connector_name": "delivery_drop",
                    "callback_connector": "callback_sink",
                    "bundle_name": "notes-sync",
                },
                "retry": {"max_attempt_count": 4},
                "governance": {
                    "risk_level": "high",
                    "approval_required": True,
                    "approval_state": "awaiting_confirmation",
                },
            }
        )
        external_payload = read_external_interop_context_summary(
            {
                "receipt_id": "receipt-1",
                "request_id": "req-orch",
                "connector_name": "callback_sink",
                "bundle_id": "bundle-1",
                "metadata": {"token": "[redacted]"},
            }
        )
        workbench_payload = read_workbench_item_context_summary(
            {
                "entry_id": "orchestration:orch-1",
                "source": {
                    "origin_reference": "sync-notes",
                    "delivery_connector": "delivery_drop",
                    "callback_connector": "callback_sink",
                },
                "collaboration": {
                    "handoff": {
                        "queue": "await_external_receipt",
                        "required_action": "confirm_receipt",
                    }
                },
            }
        )

        self.assertEqual(orchestration_payload["workspace"]["source"], "external")
        self.assertEqual(orchestration_payload["connectors"]["delivery_connector_name"], "delivery_drop")
        self.assertTrue(orchestration_payload["governance"]["requires_confirmation"])
        self.assertEqual(external_payload["request"]["action"], "confirm_receipt")
        self.assertEqual(external_payload["connectors"]["receipt_connector_name"], "callback_sink")
        self.assertEqual(workbench_payload["request"]["target"], "sync-notes")
        self.assertEqual(workbench_payload["collaboration"]["queue"], "await_external_receipt")
