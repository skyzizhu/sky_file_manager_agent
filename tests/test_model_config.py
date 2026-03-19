import unittest

from folder_agent.model_config import load_active_model_config, load_model_registry


class ModelConfigTests(unittest.TestCase):
    def test_loads_single_provider_config_from_env(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_API_KEY_ENV": "OPENAI_API_KEY",
            "OPENAI_API_KEY": "sk-test",
            "FOLDER_AGENT_MODEL_TIMEOUT": "7",
            "FOLDER_AGENT_MODEL_MAX_TOKENS": "250",
        }

        config = load_active_model_config(env)

        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.provider, "openai")
        self.assertEqual(config.base_url, "https://api.openai.com/v1")
        self.assertEqual(config.api_key, "sk-test")
        self.assertEqual(config.timeout, 7.0)
        self.assertEqual(config.max_tokens, 250)

    def test_loads_multi_instance_registry_and_default_selection(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "primary,backup",
            "FOLDER_AGENT_MODEL_DEFAULT": "backup",
            "FOLDER_AGENT_MODEL_PRIMARY_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_PRIMARY_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_PRIMARY_API_KEY": "sk-primary",
            "FOLDER_AGENT_MODEL_BACKUP_PROVIDER": "claude",
            "FOLDER_AGENT_MODEL_BACKUP_MODEL": "claude-3-5-sonnet",
            "FOLDER_AGENT_MODEL_BACKUP_API_KEY": "sk-backup",
        }

        registry = load_model_registry(env)
        config = load_active_model_config(env)

        self.assertEqual(sorted(registry.keys()), ["backup", "primary"])
        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.name, "backup")
        self.assertEqual(config.provider, "claude")

    def test_loads_qwen_provider_with_openai_compatible_defaults(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "qwen",
            "FOLDER_AGENT_MODEL_MODEL": "qwen-plus",
            "FOLDER_AGENT_MODEL_API_KEY_ENV": "DASHSCOPE_API_KEY",
            "DASHSCOPE_API_KEY": "sk-qwen",
        }

        config = load_active_model_config(env)

        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.provider, "qwen")
        self.assertEqual(config.request_style, "openai")
        self.assertEqual(config.openai_path, "chat/completions")
        self.assertEqual(
            config.base_url,
            "https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
        )

    def test_glm_openai_compatible_uses_chat_completions_path(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_MODEL_MODEL": "glm-5",
            "FOLDER_AGENT_MODEL_API_KEY": "sk-glm",
        }

        config = load_active_model_config(env)

        self.assertIsNotNone(config)
        assert config is not None
        self.assertEqual(config.provider, "glm_openai_compatible")
        self.assertEqual(config.request_style, "openai")
        self.assertEqual(config.openai_path, "chat/completions")
