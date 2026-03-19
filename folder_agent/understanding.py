from dataclasses import asdict, dataclass
from typing import Callable, Optional

from .intents import AgentIntent, infer_intent
from .model_adapter import ModelAdapterError, ModelIntentAdapter
from .model_config import ModelProviderConfig, load_active_model_config


@dataclass(frozen=True)
class UnderstandingDiagnostics:
    source: str
    model_attempted: bool
    provider: Optional[str] = None
    model_name: Optional[str] = None
    fallback_reason: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class UnderstandingService:
    def __init__(
        self,
        model_adapter: Optional[ModelIntentAdapter] = None,
        model_config: Optional[ModelProviderConfig] = None,
        rule_understanding: Callable[[str], AgentIntent] = infer_intent,
    ) -> None:
        self.rule_understanding = rule_understanding
        if model_adapter is not None:
            self.model_adapter = model_adapter
            self.model_config = model_config or getattr(model_adapter, "config", None)
        else:
            self.model_config = model_config
            self.model_adapter = self._load_default_adapter()

    def _adapter_meta(self) -> tuple[Optional[str], Optional[str]]:
        config = getattr(self.model_adapter, "config", None)
        return (
            getattr(config, "provider", None),
            getattr(config, "model", None),
        )

    def understand(self, text: str) -> AgentIntent:
        return self.understand_with_diagnostics(text)[0]

    def understand_with_diagnostics(
        self, text: str
    ) -> tuple[AgentIntent, UnderstandingDiagnostics]:
        fallback_intent = self.rule_understanding(text)
        if self.model_adapter is None:
            return fallback_intent, UnderstandingDiagnostics(
                source="rule",
                model_attempted=False,
                provider=getattr(self.model_config, "provider", None),
                model_name=getattr(self.model_config, "model", None),
                fallback_reason="model_adapter_unconfigured",
            )

        try:
            model_intent = self.model_adapter.understand(text)
        except ModelAdapterError as exc:
            provider, model_name = self._adapter_meta()
            return fallback_intent, UnderstandingDiagnostics(
                source="rule_fallback",
                model_attempted=True,
                provider=provider,
                model_name=model_name,
                fallback_reason=str(exc),
            )
        except Exception as exc:
            provider, model_name = self._adapter_meta()
            return fallback_intent, UnderstandingDiagnostics(
                source="rule_fallback",
                model_attempted=True,
                provider=provider,
                model_name=model_name,
                fallback_reason=f"unexpected_error: {exc}",
            )

        if model_intent.action == "unknown":
            provider, model_name = self._adapter_meta()
            return fallback_intent, UnderstandingDiagnostics(
                source="rule_fallback",
                model_attempted=True,
                provider=provider,
                model_name=model_name,
                fallback_reason="model_returned_unknown_action",
            )

        provider, model_name = self._adapter_meta()
        return model_intent, UnderstandingDiagnostics(
            source="model",
            model_attempted=True,
            provider=provider,
            model_name=model_name,
        )

    def _load_default_adapter(self) -> Optional[ModelIntentAdapter]:
        try:
            config = self.model_config or load_active_model_config()
        except Exception:
            return None
        if config is None:
            return None
        self.model_config = config
        return ModelIntentAdapter(config)
