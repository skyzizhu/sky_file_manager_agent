import os
from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Tuple


SUPPORTED_PROVIDERS = (
    "openai",
    "claude",
    "qwen",
    "glm_openai_compatible",
    "glm_claude_compatible",
)
MODEL_ROLES = ("understanding", "planner")
ROLE_FAILURE_POLICIES = {
    "understanding": "model_fallback_to_rule",
    "planner": "direct_fail",
}

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "claude": "https://api.anthropic.com/v1",
    "qwen": "https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
    "glm_openai_compatible": "https://open.bigmodel.cn/api/paas/v4",
    "glm_claude_compatible": "https://open.bigmodel.cn/api/anthropic",
}


class ModelConfigError(ValueError):
    pass


@dataclass(frozen=True)
class RoleConstraintProfile:
    role: str
    failure_policy: str
    allows_model_fallback: bool
    degradation_target: str
    compatible_output_modes: Tuple[str, ...]


@dataclass(frozen=True)
class ModelCapabilityProfile:
    provider: str
    request_style: str
    structured_output_mode: str
    supported_roles: Tuple[str, ...] = MODEL_ROLES
    openai_path: str = "responses"
    supports_tools: bool = False
    supports_understanding: Optional[bool] = None
    supports_planner: Optional[bool] = None

    def __post_init__(self) -> None:
        if self.supports_understanding is None:
            object.__setattr__(self, "supports_understanding", "understanding" in self.supported_roles)
        if self.supports_planner is None:
            object.__setattr__(self, "supports_planner", "planner" in self.supported_roles)

    def supports_role(self, role: str) -> bool:
        if role == "understanding":
            return bool(self.supports_understanding)
        if role == "planner":
            return bool(self.supports_planner)
        return role in self.supported_roles


ROLE_CONSTRAINT_PROFILES = {
    "understanding": RoleConstraintProfile(
        role="understanding",
        failure_policy="model_fallback_to_rule",
        allows_model_fallback=True,
        degradation_target="rule",
        compatible_output_modes=(
            "responses_json",
            "messages_json_prompt",
            "chat_completions_json",
            "chat_completions_tool_json",
        ),
    ),
    "planner": RoleConstraintProfile(
        role="planner",
        failure_policy="direct_fail",
        allows_model_fallback=False,
        degradation_target="none",
        compatible_output_modes=(
            "responses_json",
            "messages_json_prompt",
            "chat_completions_json",
            "chat_completions_tool_json",
        ),
    ),
}


CAPABILITY_PROFILES = {
    "openai": ModelCapabilityProfile(
        provider="openai",
        request_style="openai",
        structured_output_mode="responses_json",
        openai_path="responses",
    ),
    "claude": ModelCapabilityProfile(
        provider="claude",
        request_style="claude",
        structured_output_mode="messages_json_prompt",
    ),
    "qwen": ModelCapabilityProfile(
        provider="qwen",
        request_style="openai",
        structured_output_mode="chat_completions_json",
        openai_path="chat/completions",
    ),
    "glm_openai_compatible": ModelCapabilityProfile(
        provider="glm_openai_compatible",
        request_style="openai",
        structured_output_mode="chat_completions_tool_json",
        openai_path="chat/completions",
        supports_tools=True,
    ),
    "glm_claude_compatible": ModelCapabilityProfile(
        provider="glm_claude_compatible",
        request_style="claude",
        structured_output_mode="messages_json_prompt",
    ),
}


@dataclass(frozen=True)
class ModelProviderConfig:
    name: str
    provider: str
    model: str
    api_key: str
    base_url: str
    allowed_roles: Tuple[str, ...] = MODEL_ROLES
    timeout: float = 15.0
    max_tokens: int = 400
    temperature: float = 0.0

    def __post_init__(self) -> None:
        if self.provider not in SUPPORTED_PROVIDERS:
            raise ModelConfigError(f"Unsupported provider '{self.provider}'.")
        if not self.model.strip():
            raise ModelConfigError("Model name cannot be empty.")
        if not self.api_key.strip():
            raise ModelConfigError(f"API key cannot be empty for model '{self.name}'.")
        if not self.base_url.strip():
            raise ModelConfigError(f"Base URL cannot be empty for model '{self.name}'.")
        normalized_roles = tuple(dict.fromkeys(role.strip().lower() for role in self.allowed_roles if str(role).strip()))
        if not normalized_roles:
            raise ModelConfigError(f"Model '{self.name}' must allow at least one runtime role.")
        unsupported_roles = [role for role in normalized_roles if role not in MODEL_ROLES]
        if unsupported_roles:
            raise ModelConfigError(
                f"Model '{self.name}' has unsupported runtime roles: {', '.join(unsupported_roles)}."
            )
        capability_profile = CAPABILITY_PROFILES[self.provider]
        incompatible_roles = [role for role in normalized_roles if not capability_profile.supports_role(role)]
        if incompatible_roles:
            raise ModelConfigError(
                f"Model '{self.name}' with provider '{self.provider}' cannot serve roles: "
                f"{', '.join(incompatible_roles)}."
            )
        if self.timeout <= 0:
            raise ModelConfigError(f"Timeout must be positive for model '{self.name}'.")
        if self.max_tokens <= 0:
            raise ModelConfigError(f"Max tokens must be positive for model '{self.name}'.")
        if self.temperature < 0.0 or self.temperature > 2.0:
            raise ModelConfigError(f"Temperature must be between 0.0 and 2.0 for model '{self.name}'.")
        object.__setattr__(self, "allowed_roles", normalized_roles)

    @property
    def capability_profile(self) -> ModelCapabilityProfile:
        return CAPABILITY_PROFILES[self.provider]

    @property
    def request_style(self) -> str:
        return self.capability_profile.request_style

    @property
    def openai_path(self) -> str:
        return self.capability_profile.openai_path

    def supports_role(self, role: str) -> bool:
        return role in self.allowed_roles and self.capability_profile.supports_role(role)

    def validate_for_role(self, role: str) -> None:
        if role not in MODEL_ROLES:
            raise ModelConfigError(f"Unsupported runtime role '{role}'.")
        if not self.supports_role(role):
            raise ModelConfigError(
                f"Model '{self.name}' with provider '{self.provider}' does not support role '{role}'."
            )
        role_constraint = ROLE_CONSTRAINT_PROFILES[role]
        if self.capability_profile.structured_output_mode not in role_constraint.compatible_output_modes:
            raise ModelConfigError(
                f"Model '{self.name}' with provider '{self.provider}' uses structured output mode "
                f"'{self.capability_profile.structured_output_mode}', which is not compatible with role '{role}'."
            )


@dataclass(frozen=True)
class ModelSelectionInfo:
    role: str
    strategy: str
    selected_name: Optional[str]
    provider: Optional[str]
    model: Optional[str]
    reason: str
    policy: str
    fallback_reason: Optional[str] = None
    registry_names: Tuple[str, ...] = ()
    candidate_names: Tuple[str, ...] = ()


@dataclass(frozen=True)
class ModelRuntimeBinding:
    config: Optional[ModelProviderConfig]
    selection: ModelSelectionInfo


@dataclass(frozen=True)
class RoleRuntimeConfig:
    role: str
    primary_model: Optional[ModelProviderConfig]
    fallback_models: Tuple[ModelProviderConfig, ...] = ()
    candidate_models: Tuple[ModelProviderConfig, ...] = ()
    selection: Optional[ModelSelectionInfo] = None
    failure_policy: str = "direct_fail"
    degradation_target: str = "none"
    allows_model_fallback: bool = False
    selection_deterministic: bool = True
    role_constraint: Optional[RoleConstraintProfile] = None


@dataclass(frozen=True)
class DualModelRuntimeConfig:
    understanding_model: Optional[ModelProviderConfig] = None
    planner_model: Optional[ModelProviderConfig] = None
    registry: Dict[str, ModelProviderConfig] = field(default_factory=dict)
    understanding_selection: Optional[ModelSelectionInfo] = None
    planner_selection: Optional[ModelSelectionInfo] = None
    understanding_runtime: Optional[RoleRuntimeConfig] = None
    planner_runtime: Optional[RoleRuntimeConfig] = None


def _get_env(source: Mapping[str, str], key: str) -> str:
    return source.get(key, "").strip()


def _resolve_api_key(source: Mapping[str, str], prefix: str) -> str:
    direct_key = _get_env(source, f"{prefix}API_KEY")
    if direct_key:
        return direct_key

    indirect_name = _get_env(source, f"{prefix}API_KEY_ENV")
    if indirect_name:
        return _get_env(source, indirect_name)

    return ""


def _safe_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _parse_float_setting(
    source: Mapping[str, str],
    key: str,
    default: float,
    *,
    prefix: str,
    label: str,
) -> float:
    raw_value = _get_env(source, key)
    if not raw_value:
        return default
    try:
        return float(raw_value)
    except (TypeError, ValueError) as exc:
        raise ModelConfigError(
            f"Invalid {label} value '{raw_value}' for model config prefix '{prefix}'."
        ) from exc


def _parse_int_setting(
    source: Mapping[str, str],
    key: str,
    default: int,
    *,
    prefix: str,
    label: str,
) -> int:
    raw_value = _get_env(source, key)
    if not raw_value:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ModelConfigError(
            f"Invalid {label} value '{raw_value}' for model config prefix '{prefix}'."
        ) from exc


def _split_csv(value: str) -> Tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _parse_allowed_roles(source: Mapping[str, str], prefix: str) -> Tuple[str, ...]:
    configured = _get_env(source, f"{prefix}ROLES")
    if not configured:
        return MODEL_ROLES
    roles = _split_csv(configured.lower())
    if not roles:
        raise ModelConfigError(f"Model config prefix '{prefix}' must declare at least one role.")
    return roles


def _validate_config_values(
    *,
    provider: str,
    model: str,
    base_url: str,
    timeout: float,
    max_tokens: int,
    temperature: float,
    prefix: str,
) -> None:
    if not base_url:
        raise ModelConfigError(f"Missing base URL for model config prefix '{prefix}'.")
    if timeout <= 0:
        raise ModelConfigError(f"Timeout must be positive for model config prefix '{prefix}'.")
    if max_tokens <= 0:
        raise ModelConfigError(f"Max tokens must be positive for model config prefix '{prefix}'.")
    if temperature < 0.0 or temperature > 2.0:
        raise ModelConfigError(f"Temperature must be between 0.0 and 2.0 for model config prefix '{prefix}'.")
    if provider not in SUPPORTED_PROVIDERS:
        raise ModelConfigError(f"Unsupported provider '{provider}' for model config prefix '{prefix}'.")
    if not model.strip():
        raise ModelConfigError(f"Missing model name for model config prefix '{prefix}'.")


def _has_role_prefix(source: Mapping[str, str], prefix: str) -> bool:
    expected_suffixes = {
        "PROVIDER",
        "MODEL",
        "API_KEY",
        "API_KEY_ENV",
        "BASE_URL",
        "TIMEOUT",
        "MAX_TOKENS",
        "TEMPERATURE",
        "ROLES",
    }
    return any(
        key.startswith(prefix)
        and key[len(prefix) :] in expected_suffixes
        and str(source[key]).strip()
        for key in source
    )


def _role_env_key(role: str) -> str:
    return f"FOLDER_AGENT_{role.upper()}_MODEL"


def _role_prefix(role: str) -> str:
    return f"FOLDER_AGENT_{role.upper()}_MODEL_"


def _load_instance_config(
    source: Mapping[str, str],
    instance_name: str,
    prefix: str,
    *,
    strict: bool = False,
) -> Optional[ModelProviderConfig]:
    provider = _get_env(source, f"{prefix}PROVIDER")
    if not provider:
        if strict:
            raise ModelConfigError(f"Missing provider for model config prefix '{prefix}'.")
        return None
    if provider not in SUPPORTED_PROVIDERS:
        raise ModelConfigError(f"Unsupported provider '{provider}' for model config prefix '{prefix}'.")

    model = _get_env(source, f"{prefix}MODEL")
    if not model:
        raise ModelConfigError(f"Missing model name for model config prefix '{prefix}'.")

    api_key = _resolve_api_key(source, prefix)
    if not api_key:
        raise ModelConfigError(f"Missing API key for model config prefix '{prefix}'.")

    base_url = _get_env(source, f"{prefix}BASE_URL") or DEFAULT_BASE_URLS[provider]
    timeout = _parse_float_setting(
        source,
        f"{prefix}TIMEOUT",
        15.0,
        prefix=prefix,
        label="timeout",
    )
    max_tokens = _parse_int_setting(
        source,
        f"{prefix}MAX_TOKENS",
        400,
        prefix=prefix,
        label="max_tokens",
    )
    temperature = _parse_float_setting(
        source,
        f"{prefix}TEMPERATURE",
        0.0,
        prefix=prefix,
        label="temperature",
    )
    _validate_config_values(
        provider=provider,
        model=model,
        base_url=base_url,
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
        prefix=prefix,
    )

    return ModelProviderConfig(
        name=instance_name,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        allowed_roles=_parse_allowed_roles(source, prefix),
        timeout=timeout,
        max_tokens=max_tokens,
        temperature=temperature,
    )


def _describe_selection(
    *,
    role: str,
    strategy: str,
    config: Optional[ModelProviderConfig],
    reason: str,
    fallback_reason: Optional[str] = None,
    registry_names: Tuple[str, ...] = (),
) -> ModelSelectionInfo:
    return ModelSelectionInfo(
        role=role,
        strategy=strategy,
        selected_name=getattr(config, "name", None),
        provider=getattr(config, "provider", None),
        model=getattr(config, "model", None),
        reason=reason,
        policy=ROLE_FAILURE_POLICIES[role],
        fallback_reason=fallback_reason,
        registry_names=registry_names,
        candidate_names=(getattr(config, "name", None),) if config is not None else (),
    )


def update_selection_info(
    selection: Optional[ModelSelectionInfo],
    *,
    config: Optional[ModelProviderConfig] = None,
    reason: Optional[str] = None,
    fallback_reason: Optional[str] = None,
) -> Optional[ModelSelectionInfo]:
    if selection is None:
        return None
    return replace(
        selection,
        selected_name=getattr(config, "name", None) if config is not None else selection.selected_name,
        provider=getattr(config, "provider", None) if config is not None else selection.provider,
        model=getattr(config, "model", None) if config is not None else selection.model,
        reason=reason or selection.reason,
        fallback_reason=fallback_reason,
    )


def _select_role_config_from_registry(
    *,
    role: str,
    registry: Dict[str, ModelProviderConfig],
    env: Mapping[str, str],
) -> ModelRuntimeBinding:
    role_prefix = _role_prefix(role)
    role_env_key = _role_env_key(role)

    if _has_role_prefix(env, role_prefix):
        config = _load_instance_config(env, role, role_prefix, strict=True)
        assert config is not None
        config.validate_for_role(role)
        return ModelRuntimeBinding(
            config=config,
            selection=_describe_selection(
                role=role,
                strategy="role_specific_config",
                config=config,
                reason=f"Loaded {role} model from explicit role-specific environment variables.",
                registry_names=tuple(registry.keys()),
            ),
        )

    selected_name = _get_env(env, role_env_key)
    if selected_name:
        if selected_name not in registry:
            raise ModelConfigError(
                f"{role.capitalize()} model '{selected_name}' was not found in the configured model registry."
            )
        config = registry[selected_name]
        config.validate_for_role(role)
        return ModelRuntimeBinding(
            config=config,
            selection=_describe_selection(
                role=role,
                strategy="named_registry",
                config=config,
                reason=f"Selected {role} model '{selected_name}' from the configured registry.",
                registry_names=tuple(registry.keys()),
            ),
        )

    for name, config in registry.items():
        if config.supports_role(role):
            fallback_reason = None
            if name != next(iter(registry)):
                fallback_reason = f"Selected the first registry entry supporting role '{role}'."
            return ModelRuntimeBinding(
                config=config,
                selection=_describe_selection(
                    role=role,
                    strategy="registry_fallback",
                    config=config,
                    reason=f"Selected registry model '{name}' for role '{role}'.",
                    fallback_reason=fallback_reason,
                    registry_names=tuple(registry.keys()),
                ),
            )

    return ModelRuntimeBinding(
        config=None,
        selection=_describe_selection(
            role=role,
            strategy="unconfigured",
            config=None,
            reason=f"No configured model is available for role '{role}'.",
            registry_names=tuple(registry.keys()),
        ),
    )


def _fallback_env_key(role: str) -> str:
    return f"FOLDER_AGENT_{role.upper()}_MODEL_FALLBACKS"


def _resolve_role_fallbacks(
    *,
    role: str,
    primary_config: Optional[ModelProviderConfig],
    registry: Dict[str, ModelProviderConfig],
    env: Mapping[str, str],
) -> Tuple[ModelProviderConfig, ...]:
    configured_fallbacks = _get_env(env, _fallback_env_key(role))
    if role != "understanding" and configured_fallbacks:
        raise ModelConfigError(
            f"Role '{role}' does not support model fallback configuration; remove '{_fallback_env_key(role)}'."
        )

    fallback_configs = []
    seen_names = {getattr(primary_config, "name", None)}

    if configured_fallbacks:
        for fallback_name in _split_csv(configured_fallbacks):
            if fallback_name not in registry:
                raise ModelConfigError(
                    f"{role.capitalize()} fallback model '{fallback_name}' was not found in the configured model registry."
                )
            config = registry[fallback_name]
            config.validate_for_role(role)
            if config.name in seen_names:
                continue
            seen_names.add(config.name)
            fallback_configs.append(config)
        return tuple(fallback_configs)

    if role != "understanding":
        return ()

    for name, config in registry.items():
        if name in seen_names or not config.supports_role(role):
            continue
        seen_names.add(name)
        fallback_configs.append(config)
    return tuple(fallback_configs)


def _build_role_runtime(
    *,
    role: str,
    binding: ModelRuntimeBinding,
    registry: Dict[str, ModelProviderConfig],
    env: Mapping[str, str],
) -> RoleRuntimeConfig:
    role_constraint = ROLE_CONSTRAINT_PROFILES[role]
    if binding.config is not None:
        binding.config.validate_for_role(role)
    fallback_models = _resolve_role_fallbacks(
        role=role,
        primary_config=binding.config,
        registry=registry,
        env=env,
    )
    for fallback_config in fallback_models:
        fallback_config.validate_for_role(role)
    candidate_models = tuple(
        config for config in (binding.config, *fallback_models) if config is not None
    )
    selection = update_selection_info(
        binding.selection,
        fallback_reason=binding.selection.fallback_reason,
    )
    if selection is not None:
        selection = replace(
            selection,
            candidate_names=tuple(config.name for config in candidate_models),
            reason=_compose_role_reason(
                role=role,
                base_reason=selection.reason,
                candidate_models=candidate_models,
            ),
        )
    return RoleRuntimeConfig(
        role=role,
        primary_model=binding.config,
        fallback_models=fallback_models,
        candidate_models=candidate_models,
        selection=selection,
        failure_policy=ROLE_FAILURE_POLICIES[role],
        degradation_target=role_constraint.degradation_target,
        allows_model_fallback=role_constraint.allows_model_fallback,
        selection_deterministic=True,
        role_constraint=role_constraint,
    )


def _compose_role_reason(
    *,
    role: str,
    base_reason: str,
    candidate_models: Tuple[ModelProviderConfig, ...],
) -> str:
    if not candidate_models:
        return base_reason
    candidate_names = ", ".join(config.name for config in candidate_models)
    if role == "understanding" and len(candidate_models) > 1:
        return (
            f"{base_reason} Candidate order is [{candidate_names}]; understanding may fall back "
            "across compatible models before rules."
        )
    return f"{base_reason} Candidate order is [{candidate_names}]."


def load_model_registry(
    env: Optional[Mapping[str, str]] = None,
) -> Dict[str, ModelProviderConfig]:
    source = env or os.environ
    registry: Dict[str, ModelProviderConfig] = {}
    instances = _get_env(source, "FOLDER_AGENT_MODEL_INSTANCES")

    if instances:
        for raw_name in instances.split(","):
            instance_name = raw_name.strip()
            if not instance_name:
                continue
            prefix = f"FOLDER_AGENT_MODEL_{instance_name.upper()}_"
            config = _load_instance_config(source, instance_name, prefix)
            if config is not None:
                registry[instance_name] = config
        return registry

    default_config = _load_instance_config(source, "default", "FOLDER_AGENT_MODEL_")
    if default_config is not None:
        registry["default"] = default_config
    return registry


def load_active_model_config(
    env: Optional[Mapping[str, str]] = None,
) -> Optional[ModelProviderConfig]:
    source = env or os.environ
    registry = load_model_registry(source)
    if not registry:
        return None

    default_name = _get_env(source, "FOLDER_AGENT_MODEL_DEFAULT")
    if default_name:
        if default_name not in registry:
            raise ModelConfigError(
                f"Configured default model instance '{default_name}' was not found in the registry."
            )
        return registry[default_name]

    first_name = next(iter(registry))
    return registry[first_name]


def _select_named_runtime_model(
    source: Mapping[str, str],
    registry: Dict[str, ModelProviderConfig],
    env_key: str,
    role_label: str,
) -> Optional[ModelProviderConfig]:
    selected_name = _get_env(source, env_key)
    if not selected_name:
        return None
    if selected_name not in registry:
        raise ModelConfigError(
            f"{role_label} model '{selected_name}' was not found in the configured model registry."
        )
    return registry[selected_name]


def load_runtime_model_config(
    env: Optional[Mapping[str, str]] = None,
) -> DualModelRuntimeConfig:
    source = env or os.environ
    registry = load_model_registry(source)
    understanding_binding = _select_role_config_from_registry(
        role="understanding",
        registry=registry,
        env=source,
    )

    planner_binding = _select_role_config_from_registry(
        role="planner",
        registry=registry,
        env=source,
    )

    if understanding_binding.config is None:
        active_config = load_active_model_config(source)
        if active_config is not None and active_config.supports_role("understanding"):
            active_config.validate_for_role("understanding")
            understanding_binding = ModelRuntimeBinding(
                config=active_config,
                selection=_describe_selection(
                    role="understanding",
                    strategy="active_default",
                    config=active_config,
                    reason="Selected the active default model for understanding.",
                    registry_names=tuple(registry.keys()),
                ),
            )

    if planner_binding.config is None:
        active_config = load_active_model_config(source)
        if active_config is not None and active_config.supports_role("planner"):
            planner_binding = ModelRuntimeBinding(
                config=active_config,
                selection=_describe_selection(
                    role="planner",
                    strategy="active_default",
                    config=active_config,
                    reason="Selected the active default model for planning.",
                    registry_names=tuple(registry.keys()),
                ),
            )

    understanding_runtime = _build_role_runtime(
        role="understanding",
        binding=understanding_binding,
        registry=registry,
        env=source,
    )
    planner_runtime = _build_role_runtime(
        role="planner",
        binding=planner_binding,
        registry=registry,
        env=source,
    )

    return DualModelRuntimeConfig(
        understanding_model=understanding_runtime.primary_model,
        planner_model=planner_runtime.primary_model,
        registry=registry,
        understanding_selection=understanding_runtime.selection,
        planner_selection=planner_runtime.selection,
        understanding_runtime=understanding_runtime,
        planner_runtime=planner_runtime,
    )
