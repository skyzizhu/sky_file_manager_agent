import unittest
from unittest import mock

from folder_agent.model_config import (
    CAPABILITY_PROFILES,
    ModelConfigError,
    ModelCapabilityProfile,
    load_active_model_config,
    load_model_registry,
    load_runtime_model_config,
)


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
        self.assertEqual(config.temperature, 0.0)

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
        self.assertTrue(config.capability_profile.supports_understanding)
        self.assertTrue(config.capability_profile.supports_planner)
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

    def test_loads_dual_model_runtime_from_named_registry(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "glm,qwen",
            "FOLDER_AGENT_MODEL_GLM_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_MODEL_GLM_MODEL": "glm-5",
            "FOLDER_AGENT_MODEL_GLM_API_KEY": "sk-glm",
            "FOLDER_AGENT_MODEL_QWEN_PROVIDER": "qwen",
            "FOLDER_AGENT_MODEL_QWEN_MODEL": "qwen-plus",
            "FOLDER_AGENT_MODEL_QWEN_API_KEY": "sk-qwen",
            "FOLDER_AGENT_UNDERSTANDING_MODEL": "glm",
            "FOLDER_AGENT_PLANNER_MODEL": "qwen",
        }

        runtime = load_runtime_model_config(env)

        self.assertIsNotNone(runtime.understanding_model)
        self.assertIsNotNone(runtime.planner_model)
        assert runtime.understanding_model is not None
        assert runtime.planner_model is not None
        self.assertEqual(runtime.understanding_model.provider, "glm_openai_compatible")
        self.assertEqual(runtime.planner_model.provider, "qwen")
        self.assertEqual(runtime.understanding_selection.strategy, "named_registry")
        self.assertEqual(runtime.planner_selection.strategy, "named_registry")
        self.assertEqual(runtime.understanding_selection.selected_name, "glm")
        self.assertEqual(runtime.planner_selection.selected_name, "qwen")
        assert runtime.understanding_runtime is not None
        self.assertEqual(
            [config.name for config in runtime.understanding_runtime.candidate_models],
            ["glm", "qwen"],
        )

    def test_loads_role_specific_understanding_and_planner_configs(self) -> None:
        env = {
            "FOLDER_AGENT_UNDERSTANDING_MODEL_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_UNDERSTANDING_MODEL_MODEL": "glm-5",
            "FOLDER_AGENT_UNDERSTANDING_MODEL_API_KEY": "sk-glm",
            "FOLDER_AGENT_PLANNER_MODEL_PROVIDER": "qwen",
            "FOLDER_AGENT_PLANNER_MODEL_MODEL": "qwen-plus",
            "FOLDER_AGENT_PLANNER_MODEL_API_KEY": "sk-qwen",
            "FOLDER_AGENT_PLANNER_MODEL_TEMPERATURE": "0.2",
            "FOLDER_AGENT_PLANNER_MODEL_MAX_TOKENS": "800",
        }

        runtime = load_runtime_model_config(env)

        assert runtime.understanding_model is not None
        assert runtime.planner_model is not None
        self.assertEqual(runtime.understanding_model.name, "understanding")
        self.assertEqual(runtime.planner_model.name, "planner")
        self.assertEqual(runtime.planner_model.temperature, 0.2)
        self.assertEqual(runtime.planner_model.max_tokens, 800)
        self.assertEqual(runtime.understanding_selection.strategy, "role_specific_config")
        self.assertEqual(runtime.planner_selection.strategy, "role_specific_config")

    def test_loads_single_runtime_model_for_both_roles_when_only_one_model_is_configured(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_API_KEY": "sk-test",
        }

        runtime = load_runtime_model_config(env)

        assert runtime.understanding_model is not None
        assert runtime.planner_model is not None
        self.assertEqual(runtime.understanding_model.name, "default")
        self.assertEqual(runtime.planner_model.name, "default")
        self.assertEqual(runtime.understanding_selection.strategy, "registry_fallback")
        self.assertEqual(runtime.planner_selection.strategy, "registry_fallback")
        self.assertEqual(runtime.understanding_selection.provider, "openai")
        self.assertEqual(runtime.planner_selection.provider, "openai")
        assert runtime.understanding_runtime is not None
        self.assertEqual(runtime.understanding_runtime.failure_policy, "model_fallback_to_rule")
        self.assertEqual(runtime.understanding_runtime.degradation_target, "rule")
        self.assertTrue(runtime.understanding_runtime.allows_model_fallback)
        self.assertTrue(runtime.understanding_runtime.selection_deterministic)
        assert runtime.planner_runtime is not None
        self.assertEqual(runtime.planner_runtime.failure_policy, "direct_fail")
        self.assertEqual(runtime.planner_runtime.degradation_target, "none")
        self.assertFalse(runtime.planner_runtime.allows_model_fallback)
        self.assertTrue(runtime.planner_runtime.selection_deterministic)

    def test_runtime_config_allows_planner_only_default_model_to_leave_understanding_unconfigured(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_API_KEY": "sk-test",
            "FOLDER_AGENT_MODEL_ROLES": "planner",
        }

        runtime = load_runtime_model_config(env)

        self.assertIsNone(runtime.understanding_model)
        self.assertIsNotNone(runtime.planner_model)
        assert runtime.planner_model is not None
        self.assertEqual(runtime.planner_model.name, "default")
        self.assertEqual(runtime.planner_model.allowed_roles, ("planner",))
        assert runtime.understanding_runtime is not None
        self.assertIsNone(runtime.understanding_runtime.primary_model)
        self.assertEqual(runtime.understanding_runtime.degradation_target, "rule")
        self.assertEqual(runtime.understanding_runtime.candidate_models, ())
        assert runtime.planner_runtime is not None
        self.assertEqual(runtime.planner_runtime.primary_model, runtime.planner_model)

    def test_runtime_config_honors_model_role_constraints(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "understanding_only,planner_only",
            "FOLDER_AGENT_MODEL_UNDERSTANDING_ONLY_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_MODEL_UNDERSTANDING_ONLY_MODEL": "glm-5",
            "FOLDER_AGENT_MODEL_UNDERSTANDING_ONLY_API_KEY": "sk-glm",
            "FOLDER_AGENT_MODEL_UNDERSTANDING_ONLY_ROLES": "understanding",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_PROVIDER": "qwen",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_MODEL": "qwen-plus",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_API_KEY": "sk-qwen",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_ROLES": "planner",
        }

        runtime = load_runtime_model_config(env)

        assert runtime.understanding_model is not None
        assert runtime.planner_model is not None
        self.assertEqual(runtime.understanding_model.name, "understanding_only")
        self.assertEqual(runtime.planner_model.name, "planner_only")
        self.assertEqual(runtime.understanding_model.allowed_roles, ("understanding",))
        self.assertEqual(runtime.planner_model.allowed_roles, ("planner",))

    def test_runtime_config_rejects_planner_model_fallback_chain(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "planner,backup",
            "FOLDER_AGENT_MODEL_PLANNER_PROVIDER": "qwen",
            "FOLDER_AGENT_MODEL_PLANNER_MODEL": "qwen-plus",
            "FOLDER_AGENT_MODEL_PLANNER_API_KEY": "sk-qwen",
            "FOLDER_AGENT_MODEL_BACKUP_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_BACKUP_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_BACKUP_API_KEY": "sk-openai",
            "FOLDER_AGENT_PLANNER_MODEL": "planner",
            "FOLDER_AGENT_PLANNER_MODEL_FALLBACKS": "backup",
        }

        with self.assertRaises(ModelConfigError):
            load_runtime_model_config(env)

    def test_runtime_config_fail_fast_when_named_model_missing(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "glm",
            "FOLDER_AGENT_MODEL_GLM_PROVIDER": "glm_openai_compatible",
            "FOLDER_AGENT_MODEL_GLM_MODEL": "glm-5",
            "FOLDER_AGENT_MODEL_GLM_API_KEY": "sk-glm",
            "FOLDER_AGENT_PLANNER_MODEL": "qwen",
        }

        with self.assertRaises(ModelConfigError):
            load_runtime_model_config(env)

    def test_runtime_config_fail_fast_when_role_bound_model_lacks_role_support(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_INSTANCES": "planner_only",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_PLANNER_ONLY_API_KEY": "sk-test",
            "FOLDER_AGENT_PLANNER_MODEL": "planner_only",
        }

        with mock.patch.dict(
            CAPABILITY_PROFILES,
            {
                **CAPABILITY_PROFILES,
                "openai": ModelCapabilityProfile(
                    provider="openai",
                    request_style="openai",
                    structured_output_mode="responses_json",
                    supports_understanding=True,
                    supports_planner=False,
                ),
            },
            clear=True,
        ):
            with self.assertRaises(ModelConfigError):
                load_runtime_model_config(env)

    def test_runtime_config_fail_fast_when_role_specific_config_is_incomplete(self) -> None:
        env = {
            "FOLDER_AGENT_PLANNER_MODEL_PROVIDER": "qwen",
            "FOLDER_AGENT_PLANNER_MODEL_API_KEY": "sk-qwen",
        }

        with self.assertRaises(ModelConfigError):
            load_runtime_model_config(env)

    def test_runtime_config_fail_fast_on_invalid_numeric_settings(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_API_KEY": "sk-test",
            "FOLDER_AGENT_MODEL_TIMEOUT": "fast",
        }

        with self.assertRaises(ModelConfigError):
            load_runtime_model_config(env)

    def test_runtime_config_fail_fast_when_provider_output_mode_is_incompatible_with_role(self) -> None:
        env = {
            "FOLDER_AGENT_MODEL_PROVIDER": "openai",
            "FOLDER_AGENT_MODEL_MODEL": "gpt-5-mini",
            "FOLDER_AGENT_MODEL_API_KEY": "sk-test",
        }

        with mock.patch.dict(
            CAPABILITY_PROFILES,
            {
                **CAPABILITY_PROFILES,
                "openai": ModelCapabilityProfile(
                    provider="openai",
                    request_style="openai",
                    structured_output_mode="unsupported_json_mode",
                    supports_understanding=True,
                    supports_planner=True,
                ),
            },
            clear=True,
        ):
            with self.assertRaises(ModelConfigError):
                load_runtime_model_config(env)
