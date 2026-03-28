import json
import unittest

from folder_agent.intents import AgentIntent
from folder_agent.model_adapter import ModelAdapterError, ModelPlannerAdapter
from folder_agent.model_config import ModelConfigError, ModelProviderConfig
from folder_agent.planning_service import PlannerServiceError, PlanningService
from folder_agent.structured_request import StructuredRequest, normalize_intent_to_structured_request


class FakeHttpClient:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def post_json(self, url, headers, payload, timeout):
        self.calls.append(
            {
                "url": url,
                "headers": headers,
                "payload": payload,
                "timeout": timeout,
            }
        )
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class ConfiguredPlannerAdapter:
    def __init__(self, config: ModelProviderConfig):
        self.config = config

    def plan(self, request, cwd, execute, force):
        from folder_agent.planner import build_plan

        return build_plan(request, cwd, execute, force)


class ExplodingConfiguredPlannerAdapter:
    def __init__(self, config: ModelProviderConfig, message: str = "boom"):
        self.config = config
        self.message = message

    def plan(self, request, cwd, execute, force):
        raise ModelAdapterError(
            self.message,
            code="network_error",
            stage="planner",
            provider=self.config.provider,
            model=self.config.model,
            retryable=True,
        )


class HintCapturingDeterministicPlanner:
    def __init__(self) -> None:
        self.last_hints = None

    def __call__(self, request, cwd, execute, force, planner_hints=None):
        from folder_agent.planner import build_plan

        self.last_hints = planner_hints
        return build_plan(request, cwd, execute, force, planner_hints=planner_hints)


def _single_step_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"create",'
        '"resource_type":"folder","flow_type":"","steps":[{"step_id":"step-1",'
        '"action":"create","resource_type":"folder","arguments":{"base":"/tmp","target":"Demo",'
        '"new_target":null,"filters":{},"batch_action":null,"batch_targets":[],"content":null,'
        '"edit_mode":null,"force":false,"dry_run":false},"risk_level":"low",'
        '"requires_confirmation":false,"summary":"create folder Demo","bind_output":"","targets_from":""}],'
        '"risk_level":"low","requires_confirmation":false,"dry_run":false,"summary":"create folder Demo",'
        '"is_multi_step":false}'
    )


def _batch_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":"archive",'
        '"filters":{"suffix":"txt"},"batch_action":"move","batch_targets":[],"target_list":["a.txt"],'
        '"selection_source":"materialized_filters","source_filters":{"suffix":"txt"},"destination":"archive",'
        '"content":null,"edit_mode":null,"force":false,"dry_run":false},"risk_level":"high",'
        '"requires_confirmation":true,"summary":"batch move file","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch move file",'
        '"is_multi_step":false}'
    )


def _batch_create_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":null,'
        '"filters":{},"batch_action":"create","batch_targets":["a.txt","b.txt"],'
        '"target_list":["a.txt","b.txt"],"selection_source":"explicit_targets","source_filters":{},'
        '"destination":null,"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"high","requires_confirmation":true,"summary":"batch create files","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch create files",'
        '"is_multi_step":false}'
    )


def _batch_copy_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"folder","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"folder","arguments":{"base":"/tmp","target":null,"new_target":"archive",'
        '"filters":{"name_contains":"demo"},"batch_action":"copy","batch_targets":[],"target_list":["demo-a"],'
        '"selection_source":"materialized_filters","source_filters":{"name_contains":"demo"},"destination":"archive",'
        '"content":null,"edit_mode":null,"force":false,"dry_run":false},"risk_level":"high",'
        '"requires_confirmation":true,"summary":"batch copy folder","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch copy folder",'
        '"is_multi_step":false}'
    )


def _batch_rename_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":null,'
        '"filters":{},"batch_action":"rename","batch_targets":["a.txt","b.txt"],'
        '"target_list":["a.txt","b.txt"],"selection_source":"explicit_targets","source_filters":{},'
        '"destination":null,"rename_template":"doc-{n}.txt","content":null,"edit_mode":null,'
        '"force":false,"dry_run":false},"risk_level":"high","requires_confirmation":true,'
        '"summary":"batch rename file","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch rename file",'
        '"is_multi_step":false}'
    )


def _batch_edit_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":null,'
        '"filters":{},"batch_action":"edit","batch_targets":["a.txt","b.txt"],'
        '"target_list":["a.txt","b.txt"],"selection_source":"explicit_targets","source_filters":{},'
        '"destination":null,"rename_template":null,"content":" world","edit_mode":"append",'
        '"force":false,"dry_run":false},"risk_level":"high","requires_confirmation":true,'
        '"summary":"batch append files","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch append files",'
        '"is_multi_step":false}'
    )


def _batch_write_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":null,'
        '"filters":{},"batch_action":"edit","batch_targets":["a.txt","b.txt"],'
        '"target_list":["a.txt","b.txt"],"selection_source":"explicit_targets","source_filters":{},'
        '"destination":null,"rename_template":null,"content":"hello","edit_mode":"write",'
        '"force":false,"dry_run":false},"risk_level":"high","requires_confirmation":true,'
        '"summary":"batch write files","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch write files",'
        '"is_multi_step":false}'
    )


def _batch_replace_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"batch",'
        '"resource_type":"file","flow_type":"","steps":[{"step_id":"step-1","action":"batch",'
        '"resource_type":"file","arguments":{"base":"/tmp","target":null,"new_target":null,'
        '"filters":{},"batch_action":"edit","batch_targets":["a.txt","b.txt"],'
        '"target_list":["a.txt","b.txt"],"selection_source":"explicit_targets","source_filters":{},'
        '"destination":null,"rename_template":null,"content":"hello","edit_mode":"replace",'
        '"force":false,"dry_run":false},"risk_level":"high","requires_confirmation":true,'
        '"summary":"batch replace files","bind_output":"","targets_from":""}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"batch replace files",'
        '"is_multi_step":false}'
    )


def _flow_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"folder","flow_type":"search_then_delete","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"folder","arguments":{"base":"/tmp",'
        '"target":"demo","new_target":null,"filters":{"name_contains":"demo"},"batch_action":null,'
        '"batch_targets":[],"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search folders","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"folder","arguments":{"base":"/tmp",'
        '"target":null,"new_target":null,"filters":{"name_contains":"demo"},"batch_action":"delete",'
        '"batch_targets":[],"target_list":["demo-a"],"selection_source":"bound_search_results",'
        '"source_filters":{"name_contains":"demo"},"destination":null,"delete_mode":"trash",'
        '"content":null,"edit_mode":null,"force":false,"dry_run":false},"risk_level":"high",'
        '"requires_confirmation":true,"summary":"batch delete folders","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then delete",'
        '"is_multi_step":true}'
    )


def _flow_copy_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"file","flow_type":"search_then_copy","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":"txt","new_target":null,"filters":{"suffix":"txt"},"batch_action":null,'
        '"batch_targets":[],"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search files","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":null,"new_target":"archive","filters":{"suffix":"txt"},"batch_action":"copy",'
        '"batch_targets":[],"target_list":["demo.txt"],"selection_source":"bound_search_results",'
        '"source_filters":{"suffix":"txt"},"destination":"archive","delete_mode":"",'
        '"content":null,"edit_mode":null,"force":false,"dry_run":false},"risk_level":"high",'
        '"requires_confirmation":true,"summary":"batch copy files","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then copy",'
        '"is_multi_step":true}'
    )


def _flow_rename_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"file","flow_type":"search_then_rename","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":"txt","new_target":null,"filters":{"suffix":"txt"},"batch_action":null,'
        '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search files","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":null,"new_target":null,"filters":{"suffix":"txt"},"batch_action":"rename",'
        '"batch_targets":[],"target_list":["demo.txt"],"selection_source":"bound_search_results",'
        '"source_filters":{"suffix":"txt"},"destination":null,"rename_template":"doc-{n}.txt","delete_mode":"",'
        '"content":null,"edit_mode":null,"force":false,"dry_run":false},"risk_level":"high",'
        '"requires_confirmation":true,"summary":"batch rename files","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then rename",'
        '"is_multi_step":true}'
    )


def _flow_edit_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"file","flow_type":"search_then_edit","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":"report","new_target":null,"filters":{"name_contains":"report"},"batch_action":null,'
        '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search files","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":null,"new_target":null,"filters":{"name_contains":"report"},"batch_action":"edit",'
        '"batch_targets":[],"target_list":["report-a.txt"],"selection_source":"bound_search_results",'
        '"source_filters":{"name_contains":"report"},"destination":null,"delete_mode":"",'
        '"rename_template":null,"content":"!","edit_mode":"append","force":false,"dry_run":false},'
        '"risk_level":"high","requires_confirmation":true,"summary":"batch append files","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then edit",'
        '"is_multi_step":true}'
    )


def _flow_edit_replace_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"file","flow_type":"search_then_edit_replace","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":"report","new_target":null,"filters":{"name_contains":"report"},"batch_action":null,'
        '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search files","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":null,"new_target":null,"filters":{"name_contains":"report"},"batch_action":"edit",'
        '"batch_targets":[],"target_list":["report-a.txt"],"selection_source":"bound_search_results",'
        '"source_filters":{"name_contains":"report"},"destination":null,"delete_mode":"",'
        '"rename_template":null,"content":"hello","edit_mode":"replace","force":false,"dry_run":false},'
        '"risk_level":"high","requires_confirmation":true,"summary":"batch replace files","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then edit replace",'
        '"is_multi_step":true}'
    )


def _flow_edit_write_plan_json() -> str:
    return (
        '{"plan_version":"1.0","planner_source":"model_planner","action":"flow",'
        '"resource_type":"file","flow_type":"search_then_edit_write","steps":['
        '{"step_id":"step-1","action":"search","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":"report","new_target":null,"filters":{"name_contains":"report"},"batch_action":null,'
        '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,"force":false,"dry_run":false},'
        '"risk_level":"low","requires_confirmation":false,"summary":"search files","bind_output":"search_results",'
        '"targets_from":""},'
        '{"step_id":"step-2","action":"batch","resource_type":"file","arguments":{"base":"/tmp",'
        '"target":null,"new_target":null,"filters":{"name_contains":"report"},"batch_action":"edit",'
        '"batch_targets":[],"target_list":["report-a.txt"],"selection_source":"bound_search_results",'
        '"source_filters":{"name_contains":"report"},"destination":null,"delete_mode":"",'
        '"rename_template":null,"content":"hello","edit_mode":"write","force":false,"dry_run":false},'
        '"risk_level":"high","requires_confirmation":true,"summary":"batch write files","bind_output":"","targets_from":"search_results"}],'
        '"risk_level":"high","requires_confirmation":true,"dry_run":false,"summary":"search then edit write",'
        '"is_multi_step":true}'
    )


class PlanningServiceTests(unittest.TestCase):
    def _request(self, intent: AgentIntent):
        return normalize_intent_to_structured_request(intent)

    def test_qwen_planner_can_parse_single_step_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _single_step_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(
                AgentIntent(
                    action="create",
                    resource_type="folder",
                    target="Demo",
                    confidence=0.9,
                    reason="understood",
                )
            ),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.action, "create")
        self.assertEqual(plan.steps[0].action, "create")

    def test_qwen_planner_can_parse_batch_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="move",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "move")

    def test_qwen_planner_can_parse_batch_copy_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_copy_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="copy",
                filters={"name_contains": "demo"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "copy")

    def test_qwen_planner_can_parse_batch_create_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_create_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="create",
                batch_targets=["a.txt", "b.txt"],
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.action, "batch")
        self.assertEqual(plan.steps[0].arguments["batch_action"], "create")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["a.txt", "b.txt"])

    def test_qwen_planner_can_parse_batch_rename_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_rename_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt", "b.txt"],
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "rename")
        self.assertEqual(plan.steps[0].arguments["rename_template"], "doc-{n}.txt")

    def test_qwen_planner_can_parse_batch_append_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_edit_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content=" world",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "append")
        self.assertEqual(plan.steps[0].arguments["content"], " world")

    def test_qwen_planner_can_parse_batch_write_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_write_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "write")
        self.assertEqual(plan.steps[0].arguments["content"], "hello")

    def test_qwen_planner_can_parse_batch_replace_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_replace_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "replace")
        self.assertEqual(plan.steps[0].arguments["content"], "hello")

    def test_qwen_planner_can_parse_flow_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_delete",
                resource_type="folder",
                filters={"name_contains": "demo"},
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_delete")

    def test_qwen_planner_can_parse_search_then_copy_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_copy_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_copy")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "copy")

    def test_qwen_planner_can_parse_search_then_rename_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_rename_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_rename",
                resource_type="file",
                filters={"suffix": "txt"},
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_rename")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "rename")
        self.assertEqual(plan.steps[1].arguments["rename_template"], "doc-{n}.txt")

    def test_qwen_planner_can_parse_search_then_edit_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit",
                resource_type="file",
                filters={"name_contains": "report"},
                content="!",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_edit")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "append")
        self.assertEqual(plan.steps[1].arguments["content"], "!")

    def test_qwen_planner_can_parse_search_then_edit_replace_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_replace_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit_replace",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_edit_replace")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "replace")
        self.assertEqual(plan.steps[1].arguments["content"], "hello")

    def test_qwen_planner_can_parse_search_then_edit_write_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_write_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit_write",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_edit_write")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "write")
        self.assertEqual(plan.steps[1].arguments["content"], "hello")

    def test_glm_planner_can_parse_single_step_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _single_step_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(
                AgentIntent(
                    action="create",
                    resource_type="folder",
                    target="Demo",
                    confidence=0.9,
                    reason="understood",
                )
            ),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.action, "create")

    def test_glm_planner_can_parse_batch_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="move",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["target_list"], ["a.txt"])

    def test_glm_planner_can_parse_batch_copy_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_copy_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="folder",
                batch_action="copy",
                filters={"name_contains": "demo"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "copy")

    def test_glm_planner_can_parse_batch_create_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_create_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="create",
                batch_targets=["a.txt", "b.txt"],
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "create")
        self.assertEqual(plan.steps[0].arguments["target_list"], ["a.txt", "b.txt"])

    def test_glm_planner_can_parse_batch_rename_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_rename_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="rename",
                batch_targets=["a.txt", "b.txt"],
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "rename")
        self.assertEqual(plan.steps[0].arguments["rename_template"], "doc-{n}.txt")

    def test_glm_planner_can_parse_batch_append_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_edit_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content=" world",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "append")
        self.assertEqual(plan.steps[0].arguments["content"], " world")

    def test_glm_planner_can_parse_batch_write_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_write_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "write")
        self.assertEqual(plan.steps[0].arguments["content"], "hello")

    def test_glm_planner_can_parse_batch_replace_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _batch_replace_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="batch",
                resource_type="file",
                batch_action="edit",
                batch_targets=["a.txt", "b.txt"],
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.steps[0].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[0].arguments["edit_mode"], "replace")
        self.assertEqual(plan.steps[0].arguments["content"], "hello")

    def test_glm_planner_can_parse_flow_request(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_delete",
                resource_type="folder",
                filters={"name_contains": "demo"},
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)

    def test_glm_planner_can_parse_search_then_copy_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_copy_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_copy",
                resource_type="file",
                filters={"suffix": "txt"},
                new_target="archive",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.flow_type, "search_then_copy")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "copy")

    def test_glm_planner_can_parse_search_then_rename_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_rename_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_rename",
                resource_type="file",
                filters={"suffix": "txt"},
                rename_template="doc-{n}.txt",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.flow_type, "search_then_rename")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "rename")

    def test_glm_planner_can_parse_search_then_edit_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit",
                resource_type="file",
                filters={"name_contains": "report"},
                content="!",
                edit_mode="append",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertEqual(plan.flow_type, "search_then_edit")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "append")

    def test_glm_planner_can_parse_search_then_edit_replace_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_replace_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit_replace",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="replace",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_edit_replace")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "replace")

    def test_glm_planner_can_parse_search_then_edit_write_flow(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient({"choices": [{"message": {"content": _flow_edit_write_plan_json()}}]})
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(config, http_client=client),
            planner_model_config=config,
        )

        plan = service.plan(
            self._request(AgentIntent(
                action="flow",
                flow_type="search_then_edit_write",
                resource_type="file",
                filters={"name_contains": "report"},
                content="hello",
                edit_mode="write",
                confidence=0.9,
                reason="understood",
            )),
            cwd="/tmp",
            execute=True,
            force=False,
        )

        self.assertTrue(plan.is_multi_step)
        self.assertEqual(plan.flow_type, "search_then_edit_write")
        self.assertEqual(plan.steps[1].arguments["batch_action"], "edit")
        self.assertEqual(plan.steps[1].arguments["edit_mode"], "write")

    def test_planner_service_maps_model_error_without_fallback(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(
                config,
                http_client=FakeHttpClient(
                    ModelAdapterError("boom", code="network_error", stage="planner")
                ),
            ),
            planner_model_config=config,
        )

        with self.assertRaises(PlannerServiceError):
            service.plan(
                self._request(
                    AgentIntent(
                        action="create",
                        resource_type="folder",
                        target="Demo",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd="/tmp",
                execute=True,
                force=False,
            )

    def test_planner_service_rejects_string_boolean_payload(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        invalid_json = _single_step_plan_json().replace('"requires_confirmation":false', '"requires_confirmation":"false"', 1)
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(
                config,
                http_client=FakeHttpClient({"choices": [{"message": {"content": invalid_json}}]}),
            ),
            planner_model_config=config,
        )

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                self._request(
                    AgentIntent(
                        action="create",
                        resource_type="folder",
                        target="Demo",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd="/tmp",
                execute=True,
                force=False,
            )

        self.assertEqual(ctx.exception.to_dict()["code"], "invalid_planner_payload")

    def test_planner_service_rejects_unsupported_action_payload(self) -> None:
        config = ModelProviderConfig(
            name="planner",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        invalid_json = _single_step_plan_json().replace('"action":"create"', '"action":"explode"', 1)
        invalid_json = invalid_json.replace('"action":"create"', '"action":"explode"', 1)
        service = PlanningService(
            planner_adapter=ModelPlannerAdapter(
                config,
                http_client=FakeHttpClient({"choices": [{"message": {"content": invalid_json}}]}),
            ),
            planner_model_config=config,
        )

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                self._request(
                    AgentIntent(
                        action="create",
                        resource_type="folder",
                        target="Demo",
                        confidence=0.9,
                        reason="understood",
                    )
                ),
                cwd="/tmp",
                execute=True,
                force=False,
            )

        self.assertEqual(ctx.exception.to_dict()["code"], "invalid_planner_payload")

    def test_planner_service_rejects_invalid_structured_request_payload(self) -> None:
        service = PlanningService(planner_adapter=None, planner_model_config=None)

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                {"action": "create"},
                cwd="/tmp",
                execute=True,
                force=False,
            )

        self.assertEqual(ctx.exception.to_dict()["code"], "invalid_structured_payload")

    def test_planner_service_rejects_semantically_invalid_typed_structured_request(self) -> None:
        service = PlanningService(planner_adapter=None, planner_model_config=None)

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                StructuredRequest(
                    schema_version="1.0",
                    action="edit",
                    resource_type="folder",
                    target="demo",
                    content="hello",
                    edit_mode="write",
                ),
                cwd="/tmp",
                execute=True,
                force=False,
            )

        self.assertEqual(ctx.exception.to_dict()["code"], "unsupported_combination")
        self.assertEqual(ctx.exception.to_dict()["field"], "resource_type")

    def test_planning_service_includes_model_selection_diagnostics(self) -> None:
        config = ModelProviderConfig(
            name="qwen",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        service = PlanningService(
            planner_adapter=ConfiguredPlannerAdapter(config),
            planner_model_config=config,
        )

        plan = service.plan(
            StructuredRequest(
                schema_version="1.0",
                action="create",
                resource_type="folder",
                target="Demo",
            ),
            cwd=".",
            execute=False,
            force=False,
        )

        self.assertEqual(plan.planner_source, "generic_intent_planner_v1")
        self.assertIsNotNone(service.selection)
        assert service.selection is not None
        self.assertEqual(service.selection.strategy, "explicit_config")
        self.assertEqual(service.selection.selected_name, "qwen")
        self.assertEqual(service.selection.provider, "qwen")

    def test_planning_service_passes_memory_aware_hints_to_deterministic_planner(self) -> None:
        deterministic_planner = HintCapturingDeterministicPlanner()
        service = PlanningService(
            planner_adapter=None,
            planner_model_config=None,
            deterministic_planner=deterministic_planner,
        )
        service.planner_adapters = ()
        service.planner_adapter = None

        plan, diagnostics = service.plan_with_diagnostics(
            StructuredRequest(
                schema_version="1.0",
                action="show",
                resource_type="task",
                target="task-1",
            ),
            cwd=".",
            execute=False,
            force=False,
            planner_hints={
                "status": "ready",
                "recent_similar_request_count": 2,
                "reference_memory_ids": ["request-req-1", "task-task-1"],
                "warnings": ["recent_related_task_not_successful"],
            },
        )

        self.assertEqual(deterministic_planner.last_hints["recent_similar_request_count"], 2)
        self.assertEqual(plan.planner_hints["status"], "ready")
        self.assertTrue(diagnostics.hint_usage["consumed"])
        self.assertEqual(diagnostics.hint_usage["warning_count"], 1)
        self.assertEqual(diagnostics.planner_hints["reference_memory_ids"], ["request-req-1", "task-task-1"])

    def test_planning_service_exposes_diagnostics_when_model_fails(self) -> None:
        config = ModelProviderConfig(
            name="qwen",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        service = PlanningService(
            planner_adapter=ExplodingConfiguredPlannerAdapter(config),
            planner_model_config=config,
        )

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                StructuredRequest(
                    schema_version="1.0",
                    action="create",
                    resource_type="folder",
                    target="Demo",
                ),
                cwd=".",
                execute=False,
                force=False,
            )

        diagnostics = ctx.exception.to_dict()["diagnostics"]
        self.assertEqual(diagnostics["selected_model_name"], "qwen")
        self.assertEqual(diagnostics["failure_policy"], "direct_fail")
        self.assertEqual(diagnostics["selection"]["policy"], "direct_fail")
        self.assertEqual(diagnostics["attempts"][0]["status"], "failed")
        self.assertIn("redacted_message", diagnostics["attempts"][0]["detail"])

    def test_planning_service_redacts_model_error_text_in_diagnostics(self) -> None:
        config = ModelProviderConfig(
            name="qwen",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        service = PlanningService(
            planner_adapter=ExplodingConfiguredPlannerAdapter(
                config,
                message="secret content echoed by planner upstream",
            ),
            planner_model_config=config,
        )

        with self.assertRaises(PlannerServiceError) as ctx:
            service.plan(
                StructuredRequest(
                    schema_version="1.0",
                    action="create",
                    resource_type="folder",
                    target="Demo",
                ),
                cwd=".",
                execute=False,
                force=False,
            )

        payload = ctx.exception.to_dict()
        payload_json = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("secret content", payload_json)
        self.assertIn("redacted_message", payload["message"])
        self.assertIn("redacted_message", payload["diagnostics"]["attempts"][0]["detail"])
        self.assertIn("redacted_message", payload["diagnostics"]["error"]["message"])

    def test_planning_service_fails_fast_when_explicit_model_lacks_planner_role(self) -> None:
        config = ModelProviderConfig(
            name="understanding-only",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
            allowed_roles=("understanding",),
        )

        with self.assertRaises(ModelConfigError):
            PlanningService(planner_model_config=config)


if __name__ == "__main__":
    unittest.main()
