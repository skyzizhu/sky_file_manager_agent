import unittest

from folder_agent.intents import AgentIntent
from folder_agent.model_adapter import ModelAdapterError, ModelIntentAdapter
from folder_agent.model_config import ModelProviderConfig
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
        self.assertTrue(diagnostics.model_attempted)
        self.assertIn("boom", diagnostics.fallback_reason or "")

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
        self.assertIn("Authorization", client.calls[0]["headers"])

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
