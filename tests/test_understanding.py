import unittest
from unittest import mock

from folder_agent.intents import AgentIntent
from folder_agent.model_adapter import ModelAdapterError, ModelIntentAdapter, build_understanding_prompt
from folder_agent.model_config import ModelConfigError, ModelProviderConfig, load_runtime_model_config
from folder_agent.structured_request import StructuredRequestError, normalize_intent_to_structured_request
from folder_agent.understanding import UnderstandingService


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


class ExplodingAdapter:
    def understand(self, text: str) -> AgentIntent:
        raise ModelAdapterError("boom")


class StaticIntentAdapter:
    def __init__(self, intent: AgentIntent):
        self.intent = intent

    def understand(self, text: str) -> AgentIntent:
        return self.intent


class ConfiguredIntentAdapter:
    def __init__(self, intent: AgentIntent, config: ModelProviderConfig):
        self.intent = intent
        self.config = config

    def understand(self, text: str) -> AgentIntent:
        return self.intent


class ExplodingConfiguredAdapter:
    def __init__(self, config: ModelProviderConfig, message: str = "boom"):
        self.config = config
        self.message = message

    def understand(self, text: str) -> AgentIntent:
        raise ModelAdapterError(
            self.message,
            code="network_error",
            stage="understanding",
            provider=self.config.provider,
            model=self.config.model,
            retryable=True,
        )


class ModelUnderstandingTests(unittest.TestCase):
    def test_openai_style_response_is_parsed(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"create","resource_type":"folder","target":"Demo",'
                    '"new_target":null,"confidence":0.91,"reason":"Model classified it."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "Demo")
        self.assertTrue(client.calls[0]["url"].endswith("/responses"))
        self.assertIn("Authorization", client.calls[0]["headers"])

    def test_claude_style_response_is_parsed(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="claude",
            model="claude-3-5-sonnet",
            api_key="sk-test",
            base_url="https://api.anthropic.com/v1",
            max_tokens=300,
        )
        client = FakeHttpClient(
            {
                "content": [
                    {
                        "type": "text",
                        "text": (
                            '{"action":"delete","resource_type":"folder","target":"demo",'
                            '"new_target":null,"confidence":0.73,"reason":"Model classified it."}'
                        ),
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Delete folder demo")

        self.assertEqual(intent.action, "delete")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "demo")
        self.assertTrue(client.calls[0]["url"].endswith("/messages"))
        self.assertIn("x-api-key", client.calls[0]["headers"])

    def test_understanding_service_falls_back_to_rules_on_model_error(self) -> None:
        service = UnderstandingService(model_adapter=ExplodingAdapter())

        intent = service.understand("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "Demo")

    def test_understanding_service_reports_fallback_diagnostics(self) -> None:
        service = UnderstandingService(model_adapter=ExplodingAdapter())

        intent, diagnostics = service.understand_with_diagnostics("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertEqual(diagnostics.source, "rule_fallback")
        self.assertEqual(diagnostics.failure_policy, "model_fallback_to_rule")
        self.assertTrue(diagnostics.model_attempted)
        self.assertIn("redacted_message", diagnostics.fallback_reason or "")
        self.assertNotIn("boom", diagnostics.fallback_reason or "")

    def test_understanding_service_fails_fast_when_explicit_model_lacks_understanding_role(self) -> None:
        config = ModelProviderConfig(
            name="planner-only",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
            allowed_roles=("planner",),
        )

        with self.assertRaises(ModelConfigError):
            UnderstandingService(model_config=config)

    def test_understanding_runtime_can_fallback_to_secondary_model_before_rules(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "primary,backup",
            "FOLDER_AGENT_MODEL_PRIMARY_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_MODEL_PRIMARY_MODEL": "glm-5",
            "FOLDER_AGENT_MODEL_PRIMARY_API_KEY": "sk-glm",
            "FOLDER_AGENT_MODEL_BACKUP_PROVIDER": "qwen",
            "FOLDER_AGENT_MODEL_BACKUP_MODEL": "qwen-plus",
            "FOLDER_AGENT_MODEL_BACKUP_API_KEY": "sk-qwen",
            "FOLDER_AGENT_UNDERSTANDING_MODEL": "primary",
            "FOLDER_AGENT_UNDERSTANDING_MODEL_FALLBACKS": "backup",
        }
        runtime = load_runtime_model_config(env)
        backup_intent = AgentIntent(
            action="create",
            resource_type="folder",
            target="Demo",
            confidence=0.91,
            reason="Backup model classified it.",
        )

        with mock.patch(
            "folder_agent.understanding.ModelIntentAdapter",
            side_effect=[
                ExplodingConfiguredAdapter(runtime.registry["primary"]),
                ConfiguredIntentAdapter(backup_intent, runtime.registry["backup"]),
            ],
        ):
            service = UnderstandingService(runtime_config=runtime)
            intent, request, diagnostics = service.understand_request_with_diagnostics("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertIsNotNone(request)
        self.assertEqual(diagnostics.source, "model_fallback")
        self.assertTrue(diagnostics.fallback_used)
        self.assertEqual(diagnostics.selected_model_name, "backup")
        self.assertEqual(len(diagnostics.attempts), 2)
        self.assertEqual(diagnostics.attempts[0]["status"], "failed")
        self.assertEqual(diagnostics.attempts[1]["status"], "selected")
        assert diagnostics.selection is not None
        self.assertEqual(diagnostics.selection.selected_name, "backup")
        self.assertEqual(diagnostics.selection.candidate_names, ("primary", "backup"))

    def test_understanding_service_includes_model_selection_diagnostics(self) -> None:
        config = ModelProviderConfig(
            name="glm",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        service = UnderstandingService(
            model_adapter=ConfiguredIntentAdapter(
                AgentIntent(
                    action="create",
                    resource_type="folder",
                    target="Demo",
                    confidence=0.91,
                    reason="Model classified it.",
                ),
                config,
            )
        )

        intent, diagnostics = service.understand_with_diagnostics("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertIsNotNone(diagnostics.selection)
        assert diagnostics.selection is not None
        self.assertEqual(diagnostics.selection.strategy, "direct_adapter")
        self.assertEqual(diagnostics.selection.selected_name, "glm")
        self.assertEqual(diagnostics.selection.provider, "glm_openai_compatible")

    def test_rule_and_model_paths_land_on_same_structured_request(self) -> None:
        text = "Search files named report"
        model_intent = AgentIntent(
            action="search",
            resource_type="file",
            target="report",
            filters={"name_contains": "report"},
            confidence=0.93,
            reason="Model classified it.",
        )
        rule_service = UnderstandingService(model_adapter=None)
        model_service = UnderstandingService(model_adapter=StaticIntentAdapter(model_intent))

        _, rule_request, _ = rule_service.understand_request_with_diagnostics(text)
        _, model_request, diagnostics = model_service.understand_request_with_diagnostics(text)

        self.assertIsNotNone(rule_request)
        self.assertIsNotNone(model_request)
        self.assertEqual(rule_request.to_dict(), model_request.to_dict())
        self.assertEqual(diagnostics.source, "model")

    def test_invalid_model_structured_request_falls_back_to_same_rule_request(self) -> None:
        text = "Create folder Demo"
        service = UnderstandingService(
            model_adapter=StaticIntentAdapter(
                AgentIntent(
                    action="edit",
                    resource_type="folder",
                    target="Demo",
                    content="hello",
                    edit_mode="write",
                    confidence=0.8,
                    reason="Bad model output.",
                )
            )
        )

        intent, request, diagnostics = service.understand_request_with_diagnostics(text)

        self.assertEqual(intent.action, "create")
        self.assertEqual(
            request.to_dict(),
            normalize_intent_to_structured_request(intent).to_dict(),
        )
        self.assertEqual(diagnostics.source, "rule_fallback")
        self.assertIn("unsupported_combination", diagnostics.fallback_reason or "")

    def test_understanding_service_redacts_model_error_text_in_observability(self) -> None:
        config = ModelProviderConfig(
            name="glm",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        service = UnderstandingService(
            model_adapter=ExplodingConfiguredAdapter(config, message="secret content echoed by upstream"),
            model_config=config,
        )

        intent, request, diagnostics = service.understand_request_with_diagnostics("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertIsNotNone(request)
        self.assertEqual(diagnostics.source, "rule_fallback")
        self.assertNotIn("secret content", diagnostics.fallback_reason or "")
        self.assertIn("redacted_message", diagnostics.fallback_reason or "")
        self.assertNotIn("secret content", diagnostics.attempts[0]["detail"])
        self.assertEqual(diagnostics.attempts[0]["error_code"], "network_error")

    def test_understand_request_raises_when_no_structured_request_can_be_built(self) -> None:
        service = UnderstandingService(model_adapter=None)

        with self.assertRaises(StructuredRequestError) as ctx:
            service.understand_request("Compress all folders from last week")

        self.assertEqual(ctx.exception.code, "unsupported_combination")

    def test_model_payload_with_unknown_filter_key_is_rejected(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"search","resource_type":"file","target":"rep",'
                    '"new_target":null,"filters":{"prefix":"rep"},'
                    '"confidence":0.91,"reason":"Model classified it."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        with self.assertRaises(ModelAdapterError):
            adapter.understand("Search files named rep")

    def test_qwen_provider_reuses_openai_style_transport(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="qwen",
            model="qwen-plus",
            api_key="sk-qwen",
            base_url="https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"show","resource_type":"folder","target":"Demo",'
                    '"new_target":null,"confidence":0.88,"reason":"Model classified it."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Show folder Demo")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "Demo")
        self.assertTrue(client.calls[0]["url"].endswith("/chat/completions"))

    def test_model_path_can_normalize_health_diagnostic_request(self) -> None:
        service = UnderstandingService(
            model_adapter=StaticIntentAdapter(
                AgentIntent(
                    action="show",
                    resource_type="diagnostic",
                    target="health",
                    confidence=0.81,
                    reason="Model classified it.",
                )
            )
        )

        intent, request, diagnostics = service.understand_request_with_diagnostics("Show health")

        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertIsNotNone(request)
        self.assertEqual(request.resource_type, "diagnostic")
        self.assertEqual(request.target, "health")
        self.assertEqual(diagnostics.source, "model")

    def test_openai_prompt_contract_supports_diagnostic_resource_type(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"show","resource_type":"diagnostic","target":"health",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.82,"reason":"Diagnostic request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Show health")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "health")
        self.assertIn(
            '"resource_type":"folder|file|task|diagnostic|rule|template"',
            client.calls[0]["payload"]["input"],
        )
        self.assertIn(
            '"resource_type":"folder|file|task|diagnostic|rule|template"',
            build_understanding_prompt("Show health"),
        )

    def test_glm_openai_compatible_chat_completions_response_is_parsed(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"create","resource_type":"folder","target":"Demo",'
                                '"new_target":null,"confidence":0.94,"reason":"Model classified it."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.resource_type, "folder")
        self.assertEqual(intent.target, "Demo")
        self.assertTrue(client.calls[0]["url"].endswith("/chat/completions"))
        self.assertEqual(
            client.calls[0]["payload"]["messages"][0]["role"],
            "user",
        )
        self.assertEqual(
            client.calls[0]["payload"]["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(
            client.calls[0]["payload"]["tool_choice"]["function"]["name"],
            "understand_file_manager_request",
        )

    def test_glm_openai_compatible_tool_call_arguments_are_parsed(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "understand_file_manager_request",
                                        "arguments": (
                                            '{"action":"create","resource_type":"folder","target":"Demo",'
                                            '"new_target":null,"confidence":0.97,"reason":"Tool classified it."}'
                                        ),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Create folder Demo")

        self.assertEqual(intent.action, "create")
        self.assertEqual(intent.target, "Demo")

    def test_glm_tool_schema_supports_diagnostic_resource_type(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "understand_file_manager_request",
                                        "arguments": (
                                            '{"action":"show","resource_type":"diagnostic","target":"metrics",'
                                            '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                                            '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                                            '"confidence":0.96,"reason":"Tool classified it."}'
                                        ),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Show metrics")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "diagnostic")
        self.assertEqual(intent.target, "metrics")
        schema_enum = client.calls[0]["payload"]["tools"][0]["function"]["parameters"]["properties"]["resource_type"]["enum"]
        self.assertIn("diagnostic", schema_enum)

    def test_model_payload_can_request_undo_last_task(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"undo","resource_type":"task","target":"last",'
                    '"new_target":null,"confidence":0.82,"reason":"Recovery request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Undo last task")

        self.assertEqual(intent.action, "undo")
        self.assertEqual(intent.resource_type, "task")

    def test_model_payload_can_request_recent_undoable_tasks(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"list","resource_type":"task","target":"recent_undoable",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.81,"reason":"Task history request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("List recent undoable tasks")

        self.assertEqual(intent.action, "list")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "recent_undoable")

    def test_model_payload_can_request_recent_tasks(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"list","resource_type":"task","target":"recent_all",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.8,"reason":"Recent task history request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("List recent tasks")

        self.assertEqual(intent.action, "list")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "recent_all")

    def test_model_payload_can_request_undo_by_explicit_task_id(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"undo","resource_type":"task","target":"batch-write-task",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.82,"reason":"Explicit undo request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Undo task batch-write-task")

        self.assertEqual(intent.action, "undo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_model_payload_can_request_redo_by_explicit_task_id(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"redo","resource_type":"task","target":"batch-write-task",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.83,"reason":"Explicit redo request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Redo task batch-write-task")

        self.assertEqual(intent.action, "redo")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_model_payload_can_request_replay_by_explicit_task_id(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"replay","resource_type":"task","target":"batch-write-task",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.84,"reason":"Explicit replay request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Replay task batch-write-task")

        self.assertEqual(intent.action, "replay")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_model_payload_can_request_task_detail_by_explicit_task_id(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"show","resource_type":"task","target":"batch-write-task",'
                    '"new_target":null,"filters":{},"flow_type":null,"batch_action":null,'
                    '"batch_targets":[],"rename_template":null,"content":null,"edit_mode":null,'
                    '"confidence":0.8,"reason":"Task detail request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Show task batch-write-task")

        self.assertEqual(intent.action, "show")
        self.assertEqual(intent.resource_type, "task")
        self.assertEqual(intent.target, "batch-write-task")

    def test_model_payload_can_request_batch_move(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"batch","resource_type":"file","target":null,'
                    '"new_target":"archive","filters":{"suffix":"txt"},'
                    '"batch_action":"move","batch_targets":[],'
                    '"content":null,"edit_mode":null,"confidence":0.84,'
                    '"reason":"Batch move request."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Batch move files by suffix txt to archive")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "move")
        self.assertEqual(intent.filters, {"suffix": "txt"})
        self.assertEqual(intent.new_target, "archive")

    def test_glm_model_payload_can_request_batch_copy(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"folder","target":null,'
                                '"new_target":"archive","filters":{"name_contains":"demo"},'
                                '"batch_action":"copy","batch_targets":[],'
                                '"content":null,"edit_mode":null,"confidence":0.84,'
                                '"reason":"Batch copy request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Batch copy folders by name demo to archive")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "copy")
        self.assertEqual(intent.filters, {"name_contains": "demo"})
        self.assertEqual(intent.new_target, "archive")

    def test_glm_model_payload_can_request_batch_create(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{},"batch_action":"create",'
                                '"batch_targets":["a.txt","b.txt"],"rename_template":null,'
                                '"content":null,"edit_mode":null,"confidence":0.84,'
                                '"reason":"Batch create request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Batch create files a.txt, b.txt")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "create")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])

    def test_glm_model_payload_can_request_batch_rename(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{},"batch_action":"rename",'
                                '"batch_targets":["a.txt","b.txt"],"rename_template":"doc-{n}.txt",'
                                '"content":null,"edit_mode":null,"confidence":0.84,'
                                '"reason":"Batch rename request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Batch rename files a.txt, b.txt with template doc-{n}.txt")

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "rename")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.rename_template, "doc-{n}.txt")

    def test_glm_model_payload_can_request_batch_append(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{},"batch_action":"edit",'
                                '"batch_targets":["a.txt","b.txt"],"rename_template":null,'
                                '"content":" world","edit_mode":"append","confidence":0.84,'
                                '"reason":"Batch append request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand('Batch append " world" to files a.txt, b.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.content, " world")
        self.assertEqual(intent.edit_mode, "append")

    def test_glm_model_payload_can_request_batch_write(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{},"batch_action":"edit",'
                                '"batch_targets":["a.txt","b.txt"],"rename_template":null,'
                                '"content":"hello","edit_mode":"write","confidence":0.84,'
                                '"reason":"Batch write request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand('Batch write "hello" to files a.txt, b.txt')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.content, "hello")
        self.assertEqual(intent.edit_mode, "write")

    def test_glm_model_payload_can_request_batch_replace(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"batch","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{},"batch_action":"edit",'
                                '"batch_targets":["a.txt","b.txt"],"rename_template":null,'
                                '"content":"hello","edit_mode":"replace","confidence":0.84,'
                                '"reason":"Batch replace request."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand('Batch replace files a.txt, b.txt with "hello"')

        self.assertEqual(intent.action, "batch")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.batch_targets, ["a.txt", "b.txt"])
        self.assertEqual(intent.content, "hello")
        self.assertEqual(intent.edit_mode, "replace")

    def test_model_payload_can_request_search_then_move_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="openai",
            model="gpt-5-mini",
            api_key="sk-test",
            base_url="https://api.openai.com/v1",
        )
        client = FakeHttpClient(
            {
                "output_text": (
                    '{"action":"flow","resource_type":"file","target":null,'
                    '"new_target":"archive","filters":{"suffix":"txt"},'
                    '"flow_type":"search_then_move","batch_action":"move",'
                    '"batch_targets":[],"content":null,"edit_mode":null,'
                    '"confidence":0.83,"reason":"Two-step flow."}'
                )
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Search files with .txt then move them to archive")

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_move")
        self.assertEqual(intent.new_target, "archive")

    def test_glm_model_payload_can_request_search_then_copy_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"flow","resource_type":"folder","target":null,'
                                '"new_target":"archive","filters":{"name_contains":"demo"},'
                                '"flow_type":"search_then_copy","batch_action":"copy",'
                                '"batch_targets":[],"content":null,"edit_mode":null,'
                                '"confidence":0.83,"reason":"Two-step copy flow."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand("Find folders with demo in the name then copy them to archive")

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_copy")
        self.assertEqual(intent.batch_action, "copy")
        self.assertEqual(intent.new_target, "archive")

    def test_glm_model_payload_can_request_search_then_rename_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"flow","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{"suffix":"txt"},'
                                '"flow_type":"search_then_rename","batch_action":"rename",'
                                '"batch_targets":[],"rename_template":"doc-{n}.txt",'
                                '"content":null,"edit_mode":null,'
                                '"confidence":0.84,"reason":"Two-step rename flow."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand(
            "Search files with .txt then rename them with template doc-{n}.txt"
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_rename")
        self.assertEqual(intent.batch_action, "rename")
        self.assertEqual(intent.rename_template, "doc-{n}.txt")

    def test_glm_model_payload_can_request_search_then_edit_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"flow","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{"name_contains":"report"},'
                                '"flow_type":"search_then_edit","batch_action":"edit",'
                                '"batch_targets":[],"rename_template":null,'
                                '"content":"!","edit_mode":"append",'
                                '"confidence":0.84,"reason":"Two-step append flow."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand(
            'Search files named report then append "!" to them'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "append")
        self.assertEqual(intent.content, "!")

    def test_glm_model_payload_can_request_search_then_edit_replace_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"flow","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{"name_contains":"report"},'
                                '"flow_type":"search_then_edit_replace","batch_action":"edit",'
                                '"batch_targets":[],"rename_template":null,'
                                '"content":"hello","edit_mode":"replace",'
                                '"confidence":0.84,"reason":"Two-step replace flow."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand(
            'Search files named report then replace them with "hello"'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit_replace")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "replace")
        self.assertEqual(intent.content, "hello")

    def test_glm_model_payload_can_request_search_then_edit_write_flow(self) -> None:
        config = ModelProviderConfig(
            name="default",
            provider="glm_openai_compatible",
            model="glm-5",
            api_key="sk-glm",
            base_url="https://open.bigmodel.cn/api/paas/v4",
        )
        client = FakeHttpClient(
            {
                "choices": [
                    {
                        "message": {
                            "content": (
                                '{"action":"flow","resource_type":"file","target":null,'
                                '"new_target":null,"filters":{"name_contains":"report"},'
                                '"flow_type":"search_then_edit_write","batch_action":"edit",'
                                '"batch_targets":[],"rename_template":null,'
                                '"content":"hello","edit_mode":"write",'
                                '"confidence":0.84,"reason":"Two-step write flow."}'
                            )
                        }
                    }
                ]
            }
        )
        adapter = ModelIntentAdapter(config, http_client=client)

        intent = adapter.understand(
            'Search files named report then write "hello" to them'
        )

        self.assertEqual(intent.action, "flow")
        self.assertEqual(intent.flow_type, "search_then_edit_write")
        self.assertEqual(intent.batch_action, "edit")
        self.assertEqual(intent.edit_mode, "write")
        self.assertEqual(intent.content, "hello")
