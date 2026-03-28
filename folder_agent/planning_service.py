import inspect
from dataclasses import asdict, dataclass
from typing import Callable, Optional

from .model_adapter import ModelAdapterError, ModelPlannerAdapter, summarize_model_error_text
from .model_config import (
    DualModelRuntimeConfig,
    ModelConfigError,
    ModelProviderConfig,
    ModelSelectionInfo,
    load_runtime_model_config,
    update_selection_info,
)
from .planner import PlannerOutput, build_plan
from .structured_request import StructuredRequest, StructuredRequestError, validate_structured_request


@dataclass(frozen=True)
class PlanningDiagnostics:
    source: str
    model_attempted: bool
    failure_policy: str = "direct_fail"
    selected_model_name: Optional[str] = None
    provider: Optional[str] = None
    model_name: Optional[str] = None
    fallback_used: bool = False
    attempts: tuple[dict, ...] = ()
    error: Optional[dict] = None
    selection: Optional[ModelSelectionInfo] = None
    planner_hints: Optional[dict] = None
    hint_usage: Optional[dict] = None

    def to_dict(self) -> dict:
        return asdict(self)


class PlannerServiceError(RuntimeError):
    def __init__(self, message: str, *, error_info: Optional[dict] = None) -> None:
        super().__init__(message)
        self.error_info = error_info or {"code": "planner_error", "message": message}

    def to_dict(self) -> dict:
        return dict(self.error_info)


class PlanningService:
    def __init__(
        self,
        planner_adapter: Optional[ModelPlannerAdapter] = None,
        planner_model_config: Optional[ModelProviderConfig] = None,
        deterministic_planner: Callable[[StructuredRequest, str, bool, bool], PlannerOutput] = build_plan,
        runtime_config: Optional[DualModelRuntimeConfig] = None,
    ) -> None:
        self.deterministic_planner = deterministic_planner
        self.runtime_config = runtime_config
        if planner_adapter is not None:
            self.planner_adapter = planner_adapter
            self.planner_model_config = planner_model_config or getattr(planner_adapter, "config", None)
            if self.planner_model_config is not None:
                self.planner_model_config.validate_for_role("planner")
            self.planner_adapters = (planner_adapter,)
            self.selection = self._selection_from_config(
                role="planner",
                config=self.planner_model_config,
                strategy="direct_adapter" if planner_model_config is None else "explicit_config",
                reason="Using the caller-supplied planner adapter."
                if planner_model_config is None
                else "Using the caller-supplied planner model config.",
            )
            return

        if runtime_config is None:
            runtime_config = load_runtime_model_config()
        self.runtime_config = runtime_config
        if planner_model_config is not None:
            planner_model_config.validate_for_role("planner")
            self.planner_model_config = planner_model_config
            self.planner_adapter = ModelPlannerAdapter(planner_model_config)
            self.planner_adapters = (self.planner_adapter,)
            self.selection = self._selection_from_config(
                role="planner",
                config=self.planner_model_config,
                strategy="explicit_config",
                reason="Using the caller-supplied planner model config.",
            )
        else:
            self.planner_model_config = runtime_config.planner_model
            self.planner_adapters = self._load_default_adapters()
            self.planner_adapter = self.planner_adapters[0] if self.planner_adapters else None
            self.selection = runtime_config.planner_selection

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
            policy="direct_fail",
            fallback_reason=fallback_reason,
            registry_names=(),
            candidate_names=(getattr(config, "name", None),) if config is not None else (),
        )

    def plan(
        self,
        request: StructuredRequest,
        cwd: str,
        execute: bool,
        force: bool,
        planner_hints: Optional[dict] = None,
    ) -> PlannerOutput:
        return self.plan_with_diagnostics(request, cwd, execute, force, planner_hints=planner_hints)[0]

    def plan_with_diagnostics(
        self,
        request: StructuredRequest,
        cwd: str,
        execute: bool,
        force: bool,
        planner_hints: Optional[dict] = None,
    ) -> tuple[PlannerOutput, PlanningDiagnostics]:
        normalized_hints = self._normalize_planner_hints(planner_hints)
        try:
            request = validate_structured_request(request)
        except StructuredRequestError as exc:
            raise PlannerServiceError(str(exc), error_info=exc.to_dict()) from exc

        if not self.planner_adapters:
            try:
                plan = self._invoke_deterministic_planner(
                    request,
                    cwd,
                    execute,
                    force,
                    planner_hints=normalized_hints,
                )
            except StructuredRequestError as exc:
                raise PlannerServiceError(str(exc), error_info=exc.to_dict()) from exc
            return plan, PlanningDiagnostics(
                source="deterministic",
                model_attempted=False,
                failure_policy="direct_fail",
                selected_model_name=None,
                provider=None,
                model_name=None,
                selection=self.selection,
                planner_hints=normalized_hints,
                hint_usage=self._hint_usage_payload(normalized_hints, consumed=bool(normalized_hints), mode="deterministic"),
            )

        adapter = self.planner_adapters[0]
        config = getattr(adapter, "config", None)
        attempts = (
            {
                "name": getattr(config, "name", None),
                "provider": getattr(config, "provider", None),
                "model": getattr(config, "model", None),
                "status": "attempted",
            },
        )
        try:
            plan = adapter.plan(request, cwd, execute, force)
        except ModelAdapterError as exc:
            safe_detail = summarize_model_error_text(
                str(exc),
                code=exc.info.code,
                stage=exc.info.stage,
            )
            diagnostics = PlanningDiagnostics(
                source="model",
                model_attempted=True,
                failure_policy="direct_fail",
                selected_model_name=getattr(config, "name", None),
                provider=getattr(config, "provider", None),
                model_name=getattr(config, "model", None),
                attempts=(
                    {
                        **attempts[0],
                        "status": "failed",
                        "detail": safe_detail,
                        "error_code": exc.info.code,
                    },
                ),
                error=exc.to_dict(),
                selection=update_selection_info(
                    self.selection,
                    config=config,
                    reason="Planner runtime selected the configured planner model and failed without fallback.",
                    fallback_reason=safe_detail,
                ),
                planner_hints=normalized_hints,
                hint_usage=self._hint_usage_payload(normalized_hints, consumed=False, mode="model_failed"),
            )
            raise PlannerServiceError(
                f"Planner model request failed: {safe_detail}",
                error_info={
                    **exc.to_dict(),
                    "diagnostics": diagnostics.to_dict(),
                },
            ) from exc
        except Exception as exc:
            safe_detail = summarize_model_error_text(
                str(exc),
                code="unexpected_planner_error",
                stage="planner",
            )
            diagnostics = PlanningDiagnostics(
                source="model",
                model_attempted=True,
                failure_policy="direct_fail",
                selected_model_name=getattr(config, "name", None),
                provider=getattr(config, "provider", None),
                model_name=getattr(config, "model", None),
                attempts=(
                    {
                        **attempts[0],
                        "status": "failed",
                        "detail": safe_detail,
                        "error_code": "unexpected_planner_error",
                    },
                ),
                selection=update_selection_info(
                    self.selection,
                    config=config,
                    reason="Planner runtime selected the configured planner model and failed without fallback.",
                    fallback_reason=safe_detail,
                ),
                planner_hints=normalized_hints,
                hint_usage=self._hint_usage_payload(normalized_hints, consumed=False, mode="model_failed"),
            )
            raise PlannerServiceError(
                f"Planner model raised an unexpected error: {safe_detail}",
                error_info={
                    "code": "unexpected_planner_error",
                    "stage": "planner",
                    "provider": getattr(self.planner_model_config, "provider", None),
                    "model": getattr(self.planner_model_config, "model", None),
                    "retryable": False,
                    "message": safe_detail,
                    "diagnostics": diagnostics.to_dict(),
                },
            ) from exc

        return plan, PlanningDiagnostics(
            source="model",
            model_attempted=True,
            failure_policy="direct_fail",
            selected_model_name=getattr(config, "name", None),
            provider=getattr(config, "provider", None),
            model_name=getattr(config, "model", None),
            attempts=(
                {
                    **attempts[0],
                    "status": "selected",
                    "detail": "planner_model_selected",
                },
            ),
            selection=update_selection_info(
                self.selection,
                config=config,
                reason="Planner runtime selected the configured planner model.",
            ),
            planner_hints=normalized_hints,
            hint_usage=self._hint_usage_payload(normalized_hints, consumed=False, mode="model_passthrough"),
        )

    @staticmethod
    def _normalize_planner_hints(planner_hints: Optional[dict]) -> dict:
        payload = planner_hints if isinstance(planner_hints, dict) else {}
        recent_task = payload.get("recent_related_task")
        recent_orchestration = payload.get("recent_orchestration_delivery")
        recent_rule_usage = payload.get("recent_rule_usage")
        recent_template_usage = payload.get("recent_template_usage")
        warnings = payload.get("warnings", [])
        references = payload.get("reference_memory_ids", [])
        return {
            "status": str(payload.get("status", "") or "empty"),
            "recent_similar_request_count": int(payload.get("recent_similar_request_count", 0) or 0),
            "recent_related_task": dict(recent_task) if isinstance(recent_task, dict) else {},
            "recent_orchestration_delivery": dict(recent_orchestration) if isinstance(recent_orchestration, dict) else {},
            "recent_rule_usage": dict(recent_rule_usage) if isinstance(recent_rule_usage, dict) else {},
            "recent_template_usage": dict(recent_template_usage) if isinstance(recent_template_usage, dict) else {},
            "reference_memory_ids": [str(item) for item in references if isinstance(item, str) and item],
            "warnings": [str(item) for item in warnings if isinstance(item, str) and item],
        }

    @staticmethod
    def _hint_usage_payload(planner_hints: dict, *, consumed: bool, mode: str) -> dict:
        warnings = planner_hints.get("warnings", []) if isinstance(planner_hints, dict) else []
        references = planner_hints.get("reference_memory_ids", []) if isinstance(planner_hints, dict) else []
        return {
            "available": bool(planner_hints) and planner_hints.get("status") == "ready",
            "consumed": consumed,
            "mode": mode,
            "warning_count": len(warnings) if isinstance(warnings, list) else 0,
            "reference_memory_count": len(references) if isinstance(references, list) else 0,
        }

    def _invoke_deterministic_planner(
        self,
        request: StructuredRequest,
        cwd: str,
        execute: bool,
        force: bool,
        *,
        planner_hints: dict,
    ) -> PlannerOutput:
        signature = inspect.signature(self.deterministic_planner)
        if "planner_hints" in signature.parameters:
            return self.deterministic_planner(
                request,
                cwd,
                execute,
                force,
                planner_hints=planner_hints,
            )
        return self.deterministic_planner(request, cwd, execute, force)

    def _load_default_adapters(self) -> tuple[ModelPlannerAdapter, ...]:
        runtime = self.runtime_config
        if runtime is None or runtime.planner_runtime is None:
            return ()
        adapters = []
        for config in runtime.planner_runtime.candidate_models:
            config.validate_for_role("planner")
            adapters.append(ModelPlannerAdapter(config))
        return tuple(adapters)
