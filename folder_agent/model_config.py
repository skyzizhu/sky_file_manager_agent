import os
from dataclasses import dataclass
from typing import Dict, Mapping, Optional


SUPPORTED_PROVIDERS = (
    "openai",
    "claude",
    "qwen",
    "glm_openai_compatible",
    "glm_claude_compatible",
)

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "claude": "https://api.anthropic.com/v1",
    "qwen": "https://dashscope.aliyuncs.com/api/v2/apps/protocols/compatible-mode/v1",
    "glm_openai_compatible": "https://open.bigmodel.cn/api/paas/v4",
    "glm_claude_compatible": "https://open.bigmodel.cn/api/anthropic",
}


@dataclass(frozen=True)
class ModelProviderConfig:
    name: str
    provider: str
    model: str
    api_key: str
    base_url: str
    timeout: float = 15.0
    max_tokens: int = 400

    @property
    def request_style(self) -> str:
        if self.provider in {"openai", "qwen", "glm_openai_compatible"}:
            return "openai"
        return "claude"

    @property
    def openai_path(self) -> str:
        if self.provider in {"qwen", "glm_openai_compatible"}:
            return "chat/completions"
        return "responses"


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


def _load_instance_config(
    source: Mapping[str, str], instance_name: str, prefix: str
) -> Optional[ModelProviderConfig]:
    provider = _get_env(source, f"{prefix}PROVIDER")
    if not provider or provider not in SUPPORTED_PROVIDERS:
        return None

    model = _get_env(source, f"{prefix}MODEL")
    api_key = _resolve_api_key(source, prefix)
    if not model or not api_key:
        return None

    base_url = _get_env(source, f"{prefix}BASE_URL") or DEFAULT_BASE_URLS[provider]
    timeout = _safe_float(_get_env(source, f"{prefix}TIMEOUT"), 15.0)
    max_tokens = _safe_int(_get_env(source, f"{prefix}MAX_TOKENS"), 400)

    return ModelProviderConfig(
        name=instance_name,
        provider=provider,
        model=model,
        api_key=api_key,
        base_url=base_url,
        timeout=timeout,
        max_tokens=max_tokens,
    )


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
            if config:
                registry[instance_name] = config
        return registry

    default_config = _load_instance_config(source, "default", "FOLDER_AGENT_MODEL_")
    if default_config:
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
    if default_name and default_name in registry:
        return registry[default_name]

    first_name = next(iter(registry))
    return registry[first_name]
