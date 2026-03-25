from dataclasses import asdict, dataclass
from typing import Callable, Optional, Sequence

from .intents import AgentIntent, infer_intent
from .model_adapter import ModelAdapterError, ModelIntentAdapter, summarize_model_error_text
from .model_config import (
    DualModelRuntimeConfig,
    ModelConfigError,
    ModelProviderConfig,
    ModelSelectionInfo,
    load_runtime_model_config,
    update_selection_info,
)
from .structured_request import (
    StructuredRequest,
    StructuredRequestError,
    normalize_intent_to_structured_request,
)


@dataclass(frozen=True)
class UnderstandingDiagnostics:
    source: str
    model_attempted: bool
    failure_policy: str = "model_fallback_to_rule"
    selected_model_name: Optional[str] = None
    provider: Optional[str] = None
    model_name: Optional[str] = None
    fallback_reason: Optional[str] = None
    fallback_used: bool = False
    attempts: tuple[dict, ...] = ()
    selection: Optional[ModelSelectionInfo] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class _ModelAttempt:
    name: Optional[str]
    provider: Optional[str]
    model: Optional[str]
    status: str
    detail: Optional[str] = None
    error_code: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


class UnderstandingService:
    def __init__(
        self,
        model_adapter: Optional[ModelIntentAdapter] = None,
        model_config: Optional[ModelProviderConfig] = None,
        rule_understanding: Callable[[str], AgentIntent] = infer_intent,
        runtime_config: Optional[DualModelRuntimeConfig] = None,
    ) -> None:
        self.rule_understanding = rule_understanding
        self.runtime_config = runtime_config
        if model_adapter is not None:
            self.model_adapter = model_adapter
            self.model_config = model_config or getattr(model_adapter, "config", None)
            if self.model_config is not None:
                self.model_config.validate_for_role("understanding")
            self.model_adapters = (model_adapter,)
            self.selection = self._selection_from_config(
                role="understanding",
                config=self.model_config,
                strategy="direct_adapter" if model_config is None else "explicit_config",
                reason="Using the caller-supplied understanding adapter."
                if model_config is None
                else "Using the caller-supplied understanding model config.",
            )
        else:
            if runtime_config is None:
                runtime_config = load_runtime_model_config()
            self.runtime_config = runtime_config
            if model_config is not None:
                model_config.validate_for_role("understanding")
                self.model_config = model_config
                self.model_adapter = ModelIntentAdapter(model_config)
                self.model_adapters = (self.model_adapter,)
                self.selection = self._selection_from_config(
                    role="understanding",
                    config=self.model_config,
                    strategy="explicit_config",
                    reason="Using the caller-supplied understanding model config.",
                )
            else:
                self.model_config = runtime_config.understanding_model
                self.model_adapters = self._load_default_adapters()
                self.model_adapter = self.model_adapters[0] if self.model_adapters else None
                self.selection = runtime_config.understanding_selection

    @staticmethod
    def _selection_from_config(
        *,
        role: str,
        config: Optional[ModelProviderConfig],
        strategy: str,
        reason: str,
        fallback_reason: Optional[str] = None,
    ) -> ModelSelectionInfo:
        return ModelSelectionInfo(
            role=role,
            strategy=strategy,
            selected_name=getattr(config, "name", None),
            provider=getattr(config, "provider", None),
            model=getattr(config, "model", None),
            reason=reason,
            policy="model_fallback_to_rule",
            fallback_reason=fallback_reason,
            registry_names=(),
            candidate_names=(getattr(config, "name", None),) if config is not None else (),
        )

    def _adapter_meta(self) -> tuple[Optional[str], Optional[str]]:
        config = getattr(self.model_adapter, "config", None)
        return (
            getattr(config, "provider", None),
            getattr(config, "model", None),
        )

    def understand(self, text: str) -> AgentIntent:
        return self.understand_with_diagnostics(text)[0]

    def understand_request(self, text: str) -> StructuredRequest:
        intent, request, _ = self.understand_request_with_diagnostics(text)
        if request is None:
            raise StructuredRequestError(
                f"No structured request available for action '{intent.action}'.",
                code="unsupported_combination",
                field_name="action",
            )
        return request

    def understand_request_with_diagnostics(
        self,
        text: str,
    ) -> tuple[AgentIntent, Optional[StructuredRequest], UnderstandingDiagnostics]:
        fallback_intent = self.rule_understanding(text)

        def normalize_or_raise(intent: AgentIntent) -> StructuredRequest:
            return normalize_intent_to_structured_request(intent)

        if not self.model_adapters:
            if fallback_intent.action == "unknown":
                return fallback_intent, None, UnderstandingDiagnostics(
                    source="rule",
                    model_attempted=False,
                    failure_policy="model_fallback_to_rule",
                    selected_model_name=None,
                    provider=None,
                    model_name=None,
                    fallback_reason="model_adapter_unconfigured",
                    selection=self.selection,
                )
            try:
                request = normalize_or_raise(fallback_intent)
            except StructuredRequestError as exc:
                raise exc
            return fallback_intent, request, UnderstandingDiagnostics(
                source="rule",
                model_attempted=False,
                failure_policy="model_fallback_to_rule",
                selected_model_name=None,
                provider=None,
                model_name=None,
                fallback_reason="model_adapter_unconfigured",
                selection=self.selection,
            )

        attempts: list[_ModelAttempt] = []
        model_failure_reasons: list[str] = []
        for index, adapter in enumerate(self.model_adapters):
            config = getattr(adapter, "config", None)
            fallback_used = index > 0
            try:
                model_intent = adapter.understand(text)
                if model_intent.action == "unknown":
                    reason = "model_returned_unknown_action"
                    attempts.append(
                        _ModelAttempt(
                            name=getattr(config, "name", None),
                            provider=getattr(config, "provider", None),
                            model=getattr(config, "model", None),
                            status="unknown",
                            detail=reason,
                        )
                    )
                    model_failure_reasons.append(reason)
                    continue
                model_request = normalize_or_raise(model_intent)
                attempts.append(
                    _ModelAttempt(
                        name=getattr(config, "name", None),
                        provider=getattr(config, "provider", None),
                        model=getattr(config, "model", None),
                        status="selected",
                        detail="model_selected",
                    )
                )
                attempt_reason = "Primary understanding model handled the request."
                if fallback_used:
                    attempt_reason = (
                        f"Primary understanding model failed, so runtime selected fallback model "
                        f"'{getattr(config, 'name', None)}'."
                    )
                return model_intent, model_request, UnderstandingDiagnostics(
                    source="model_fallback" if fallback_used else "model",
                    model_attempted=True,
                    failure_policy="model_fallback_to_rule",
                    selected_model_name=getattr(config, "name", None),
                    provider=getattr(config, "provider", None),
                    model_name=getattr(config, "model", None),
                    fallback_reason=" | ".join(model_failure_reasons) or None,
                    fallback_used=fallback_used,
                    attempts=tuple(attempt.to_dict() for attempt in attempts),
                    selection=update_selection_info(
                        self.selection,
                        config=config,
                        reason=attempt_reason,
                        fallback_reason=" | ".join(model_failure_reasons) or None,
                    ),
                )
            except StructuredRequestError as exc:
                reason = f"{exc.code}: {exc}"
                attempts.append(
                    _ModelAttempt(
                        name=getattr(config, "name", None),
                        provider=getattr(config, "provider", None),
                        model=getattr(config, "model", None),
                        status="rejected",
                        detail=str(exc),
                        error_code=exc.code,
                    )
                )
                model_failure_reasons.append(reason)
            except ModelAdapterError as exc:
                reason = summarize_model_error_text(
                    str(exc),
                    code=exc.info.code,
                    stage=exc.info.stage,
                )
                attempts.append(
                    _ModelAttempt(
                        name=getattr(config, "name", None),
                        provider=getattr(config, "provider", None),
                        model=getattr(config, "model", None),
                        status="failed",
                        detail=reason,
                        error_code=exc.info.code,
                    )
                )
                model_failure_reasons.append(reason)
            except Exception as exc:
                reason = summarize_model_error_text(
                    str(exc),
                    code="unexpected_error",
                    stage="understanding",
                )
                attempts.append(
                    _ModelAttempt(
                        name=getattr(config, "name", None),
                        provider=getattr(config, "provider", None),
                        model=getattr(config, "model", None),
                        status="failed",
                        detail=reason,
                        error_code="unexpected_error",
                    )
                )
                model_failure_reasons.append(reason)

        fallback_reason = " | ".join(model_failure_reasons) or "model_returned_unknown_action"

        if fallback_intent.action == "unknown":
            return fallback_intent, None, UnderstandingDiagnostics(
                source="rule_fallback",
                model_attempted=True,
                failure_policy="model_fallback_to_rule",
                selected_model_name=None,
                provider=None,
                model_name=None,
                fallback_reason=fallback_reason,
                fallback_used=bool(attempts),
                attempts=tuple(attempt.to_dict() for attempt in attempts),
                selection=update_selection_info(
                    self.selection,
                    reason="All configured understanding models failed, so runtime fell back to rules.",
                    fallback_reason=fallback_reason,
                ),
            )

        fallback_request = normalize_or_raise(fallback_intent)
        return fallback_intent, fallback_request, UnderstandingDiagnostics(
            source="rule_fallback",
            model_attempted=True,
            failure_policy="model_fallback_to_rule",
            selected_model_name=None,
            provider=None,
            model_name=None,
            fallback_reason=fallback_reason,
            fallback_used=bool(attempts),
            attempts=tuple(attempt.to_dict() for attempt in attempts),
            selection=update_selection_info(
                self.selection,
                reason="All configured understanding models failed, so runtime fell back to rules.",
                fallback_reason=fallback_reason,
            ),
        )

    def understand_with_diagnostics(
        self, text: str
    ) -> tuple[AgentIntent, UnderstandingDiagnostics]:
        intent, _, diagnostics = self.understand_request_with_diagnostics(text)
        return intent, diagnostics

    def _load_default_adapters(self) -> tuple[ModelIntentAdapter, ...]:
        runtime = self.runtime_config
        if runtime is None or runtime.understanding_runtime is None:
            return ()
        adapters = []
        for config in runtime.understanding_runtime.candidate_models:
            config.validate_for_role("understanding")
            adapters.append(ModelIntentAdapter(config))
        return tuple(adapters)
