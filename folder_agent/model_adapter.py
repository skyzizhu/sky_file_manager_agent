import json
from dataclasses import asdict, dataclass
from typing import Dict, Optional
from urllib import error, request

from .intents import (
    AgentIntent,
    SUPPORTED_ACTIONS,
    SUPPORTED_BATCH_ACTIONS,
    SUPPORTED_EDIT_MODES,
    SUPPORTED_FILTER_KEYS,
    SUPPORTED_FLOW_TYPES,
    SUPPORTED_RESOURCE_TYPES,
)
from .model_config import ModelProviderConfig
from .planner import PlannerOutput, planner_output_from_payload
from .structured_request import StructuredRequest


@dataclass(frozen=True)
class ModelErrorInfo:
    code: str
    stage: str
    provider: Optional[str] = None
    model: Optional[str] = None
    retryable: bool = False


class ModelAdapterError(RuntimeError):
    """Raised when a model-backed structured request cannot be completed."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "adapter_error",
        stage: str = "model",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.info = ModelErrorInfo(
            code=code,
            stage=stage,
            provider=provider,
            model=model,
            retryable=retryable,
        )

    def to_dict(self) -> Dict[str, object]:
        payload = asdict(self.info)
        payload["message"] = summarize_model_error_text(
            str(self),
            code=self.info.code,
            stage=self.info.stage,
        )
        return payload


def summarize_model_error_text(
    message: object,
    *,
    code: Optional[str] = None,
    stage: Optional[str] = None,
) -> str:
    text = "" if message is None else str(message)
    normalized_code = (code or "adapter_error").strip().lower() or "adapter_error"
    normalized_stage = (stage or "model").strip().lower() or "model"
    redacted = f"{normalized_code}@{normalized_stage}: redacted_message(len={len(text)})"
    if text == redacted:
        return text
    return redacted


class JsonHttpClient:
    def post_json(
        self,
        url: str,
        headers: Dict[str, str],
        payload: Dict[str, object],
        timeout: float,
    ) -> Dict[str, object]:
        data = json.dumps(payload).encode("utf-8")
        http_request = request.Request(
            url,
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with request.urlopen(http_request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
        except error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise ModelAdapterError(
                f"Model request failed with HTTP {exc.code} (response body redacted; {len(detail)} chars).",
                code="http_error",
                stage="request",
                retryable=exc.code >= 500,
            ) from exc
        except error.URLError as exc:
            reason_type = type(getattr(exc, "reason", None)).__name__ or "URLError"
            raise ModelAdapterError(
                f"Model request failed due to network error ({reason_type}).",
                code="network_error",
                stage="request",
                retryable=True,
            ) from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelAdapterError(
                "Model response was not valid JSON.",
                code="invalid_http_json",
                stage="response",
            ) from exc


def build_understanding_prompt(text: str) -> str:
    return "\n".join(
        [
            "You are a request understanding service for a file manager agent.",
            "Return JSON only, with no markdown and no prose.",
            "Use this schema:",
            (
                '{"action":"list|show|create|apply|rename|delete|copy|move|search|edit|undo|redo|replay|batch|flow|unknown",'
                '"resource_type":"folder|file|task|diagnostic|rule|template",'
                '"target":"string|null",'
                '"new_target":"string|null",'
                '"filters":{"name_contains":"string","suffix":"string","name_prefix":"string","name_equals":"string","name_glob":"string","name_regex":"string","path_contains":"string","path_glob":"string","path_regex":"string","min_size_bytes":"string","max_size_bytes":"string","modified_after":"string","modified_before":"string","modified_within_days":"string","depth_lte":"string","depth_gte":"string","content_contains":"string","limit":"string"}|{},'
                '"flow_type":"search_then_move|search_then_delete|search_then_copy|search_then_rename|search_then_edit|search_then_edit_replace|search_then_edit_write|null",'
                '"batch_action":"create|delete|move|copy|rename|edit|null",'
                '"batch_targets":["string"]|[],'
                '"rename_template":"string|null",'
                '"content":"string|null",'
                '"edit_mode":"write|append|replace|null",'
                '"confidence":0.0,'
                '"reason":"short explanation"}'
            ),
            "If the request is unclear, return action=unknown.",
            f"Request: {text}",
        ]
    )


def build_planner_prompt(request: StructuredRequest, cwd: str, execute: bool, force: bool) -> str:
    return "\n".join(
        [
            "You are a planner for a file manager agent.",
            "Return JSON only, with no markdown and no prose.",
            "The output must match the planner schema exactly.",
            (
                '{"plan_version":"1.0","planner_source":"string","action":"string",'
                '"resource_type":"string","flow_type":"string","steps":['
                '{"step_id":"string","action":"string","resource_type":"string",'
                '"arguments":{},"risk_level":"low|medium|high",'
                '"requires_confirmation":true,"summary":"string",'
                '"bind_output":"string","targets_from":"string"}],'
                '"risk_level":"low|medium|high","requires_confirmation":true,'
                '"dry_run":true,"summary":"string","is_multi_step":true}'
            ),
            "Use the same planner schema for single-step, batch, and supported multi-step flows.",
            "Supported multi-step flows are only search_then_move, search_then_delete, search_then_copy, search_then_rename, search_then_edit, search_then_edit_replace, and search_then_edit_write.",
            f"StructuredRequest: {json.dumps(asdict(request), ensure_ascii=False)}",
            f'Context: {json.dumps({"cwd": cwd, "execute": execute, "force": force}, ensure_ascii=False)}',
        ]
    )


def _understanding_tool_schema() -> Dict[str, object]:
    return {
        "type": "function",
        "function": {
            "name": "understand_file_manager_request",
            "description": "Convert a user request into a structured file-manager intent.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "list",
                            "show",
                            "create",
                            "apply",
                            "rename",
                            "delete",
                            "copy",
                            "move",
                            "search",
                            "edit",
                            "undo",
                            "redo",
                            "replay",
                            "batch",
                            "flow",
                            "unknown",
                        ],
                    },
                    "resource_type": {
                        "type": "string",
                        "enum": ["folder", "file", "task", "diagnostic", "rule", "template"],
                    },
                    "target": {"type": ["string", "null"]},
                    "new_target": {"type": ["string", "null"]},
                    "filters": {
                        "type": ["object", "null"],
                        "properties": {
                            "name_contains": {"type": "string"},
                            "suffix": {"type": "string"},
                            "name_prefix": {"type": "string"},
                            "name_equals": {"type": "string"},
                            "name_glob": {"type": "string"},
                            "name_regex": {"type": "string"},
                            "path_contains": {"type": "string"},
                            "path_glob": {"type": "string"},
                            "path_regex": {"type": "string"},
                            "min_size_bytes": {"type": "string"},
                            "max_size_bytes": {"type": "string"},
                            "modified_after": {"type": "string"},
                            "modified_before": {"type": "string"},
                            "modified_within_days": {"type": "string"},
                            "depth_lte": {"type": "string"},
                            "depth_gte": {"type": "string"},
                            "content_contains": {"type": "string"},
                            "limit": {"type": "string"},
                        },
                    },
                    "flow_type": {
                        "type": ["string", "null"],
                        "enum": ["search_then_move", "search_then_delete", "search_then_copy", "search_then_rename", "search_then_edit", "search_then_edit_replace", "search_then_edit_write", None],
                    },
                    "batch_action": {
                        "type": ["string", "null"],
                        "enum": ["create", "delete", "move", "copy", "rename", "edit", None],
                    },
                    "batch_targets": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                    },
                    "rename_template": {"type": ["string", "null"]},
                    "content": {"type": ["string", "null"]},
                    "edit_mode": {
                        "type": ["string", "null"],
                        "enum": ["write", "append", "replace", None],
                    },
                    "confidence": {"type": "number"},
                    "reason": {"type": "string"},
                },
                "required": [
                    "action",
                    "resource_type",
                    "target",
                    "new_target",
                    "filters",
                    "flow_type",
                    "batch_action",
                    "batch_targets",
                    "rename_template",
                    "content",
                    "edit_mode",
                    "confidence",
                    "reason",
                ],
                "additionalProperties": False,
            },
        },
    }


def _join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


def _strip_code_fence(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


class _StructuredModelAdapter:
    def __init__(
        self,
        config: ModelProviderConfig,
        *,
        role: str,
        http_client: Optional[JsonHttpClient] = None,
    ) -> None:
        config.validate_for_role(role)
        self.config = config
        self.role = role
        self.http_client = http_client or JsonHttpClient()

    def _build_openai_request(
        self,
        prompt: str,
        *,
        glm_tool_schema: Optional[Dict[str, object]],
        glm_tool_name: str,
    ) -> tuple[str, Dict[str, str], Dict[str, object]]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        payload: Dict[str, object]
        mode = self.config.capability_profile.structured_output_mode
        if mode == "responses_json":
            payload = {
                "model": self.config.model,
                "input": prompt,
                "temperature": self.config.temperature,
                "max_output_tokens": self.config.max_tokens,
                "text": {"format": {"type": "json_object"}},
            }
        elif mode in {"chat_completions_json", "chat_completions_tool_json"}:
            payload = {
                "model": self.config.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "response_format": {"type": "json_object"},
            }
            if mode == "chat_completions_tool_json" and glm_tool_schema is not None and glm_tool_name:
                payload["tools"] = [glm_tool_schema]
                payload["tool_choice"] = {
                    "type": "function",
                    "function": {"name": glm_tool_name},
                }
        else:  # pragma: no cover - config validation should prevent this
            raise ModelAdapterError(
                f"Unsupported structured output mode '{mode}'.",
                code="config_error",
                stage="config",
                provider=self.config.provider,
                model=self.config.model,
            )
        return _join_url(self.config.base_url, self.config.openai_path), headers, payload

    def _build_claude_request(self, prompt: str) -> tuple[str, Dict[str, str], Dict[str, object]]:
        return (
            _join_url(self.config.base_url, "messages"),
            {
                "x-api-key": self.config.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "temperature": self.config.temperature,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    def _build_request(
        self,
        prompt: str,
        *,
        glm_tool_schema: Optional[Dict[str, object]] = None,
        glm_tool_name: str = "",
    ) -> tuple[str, Dict[str, str], Dict[str, object]]:
        if self.config.request_style == "openai":
            return self._build_openai_request(
                prompt,
                glm_tool_schema=glm_tool_schema,
                glm_tool_name=glm_tool_name,
            )

        if self.config.request_style == "claude":
            return self._build_claude_request(prompt)

        raise ModelAdapterError(
            f"Unsupported request style '{self.config.request_style}'.",
            code="config_error",
            stage="config",
            provider=self.config.provider,
            model=self.config.model,
        )

    def _request_json(
        self,
        prompt: str,
        *,
        glm_tool_schema: Optional[Dict[str, object]] = None,
        glm_tool_name: str = "",
    ) -> Dict[str, object]:
        url, headers, payload = self._build_request(
            prompt,
            glm_tool_schema=glm_tool_schema,
            glm_tool_name=glm_tool_name,
        )
        try:
            return self.http_client.post_json(
                url=url,
                headers=headers,
                payload=payload,
                timeout=self.config.timeout,
            )
        except ModelAdapterError as exc:
            raise ModelAdapterError(
                str(exc),
                code=exc.info.code,
                stage=exc.info.stage,
                provider=self.config.provider,
                model=self.config.model,
                retryable=exc.info.retryable,
            ) from exc

    def _extract_chat_completion_text(self, response: Dict[str, object]) -> Optional[str]:
        choices = response.get("choices")
        if not isinstance(choices, list):
            return None
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            message = choice.get("message")
            if not isinstance(message, dict):
                continue
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if not isinstance(tool_call, dict):
                        continue
                    function = tool_call.get("function")
                    if not isinstance(function, dict):
                        continue
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        return arguments
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                for block in content:
                    if not isinstance(block, dict):
                        continue
                    if isinstance(block.get("text"), str):
                        return block["text"]
        return None

    def _extract_responses_api_text(self, response: Dict[str, object]) -> Optional[str]:
        if isinstance(response.get("output_text"), str):
            return response["output_text"]
        output = response.get("output")
        if not isinstance(output, list):
            return None
        for item in output:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict):
                    continue
                if isinstance(block.get("text"), str):
                    return block["text"]
        return None

    def _extract_claude_text(self, response: Dict[str, object]) -> Optional[str]:
        content = response.get("content")
        if not isinstance(content, list):
            return None
        for block in content:
            if not isinstance(block, dict):
                continue
            if isinstance(block.get("text"), str):
                return block["text"]
        return None

    def _extract_response_text(self, response: Dict[str, object]) -> str:
        extracted: Optional[str]
        if self.config.request_style == "openai":
            extracted = self._extract_responses_api_text(response)
            if extracted is None:
                extracted = self._extract_chat_completion_text(response)
        elif self.config.request_style == "claude":
            extracted = self._extract_claude_text(response)
        else:
            extracted = None

        if isinstance(extracted, str):
            return extracted

        raise ModelAdapterError(
            "Model response did not include any text content.",
            code="missing_text",
            stage="response",
            provider=self.config.provider,
            model=self.config.model,
        )

    def _parse_model_json(self, raw_text: str) -> Dict[str, object]:
        cleaned = _strip_code_fence(raw_text)
        if "{" in cleaned and "}" in cleaned:
            cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ModelAdapterError(
                "Model text content was not valid JSON.",
                code="invalid_model_json",
                stage="response",
                provider=self.config.provider,
                model=self.config.model,
            ) from exc
        if not isinstance(parsed, dict):
            raise ModelAdapterError(
                "Model JSON payload must be an object.",
                code="invalid_payload_shape",
                stage="response",
                provider=self.config.provider,
                model=self.config.model,
            )
        return parsed


class ModelIntentAdapter(_StructuredModelAdapter):
    def __init__(
        self,
        config: ModelProviderConfig,
        http_client: Optional[JsonHttpClient] = None,
    ) -> None:
        super().__init__(config, role="understanding", http_client=http_client)

    def understand(self, text: str) -> AgentIntent:
        response = self._request_json(
            build_understanding_prompt(text),
            glm_tool_schema=_understanding_tool_schema(),
            glm_tool_name="understand_file_manager_request",
        )
        raw_text = self._extract_response_text(response)
        data = self._parse_model_json(raw_text)
        intent = self._intent_from_payload(data)
        if intent is None:
            raise ModelAdapterError(
                "Model response could not be converted into an intent.",
                code="invalid_intent_payload",
                stage="understanding",
                provider=self.config.provider,
                model=self.config.model,
            )
        return intent

    def _intent_from_payload(self, payload: Dict[str, object]) -> Optional[AgentIntent]:
        action = str(payload.get("action", "unknown")).strip().lower()
        if action not in SUPPORTED_ACTIONS and action != "unknown":
            return None

        resource_type = str(payload.get("resource_type", "folder")).strip().lower()
        if resource_type not in SUPPORTED_RESOURCE_TYPES:
            return None

        target = payload.get("target")
        new_target = payload.get("new_target")
        filters_raw = payload.get("filters", {})
        flow_type_raw = payload.get("flow_type")
        content = payload.get("content")
        edit_mode_raw = payload.get("edit_mode")
        batch_action_raw = payload.get("batch_action")
        batch_targets_raw = payload.get("batch_targets", [])
        rename_template_raw = payload.get("rename_template")
        confidence_raw = payload.get("confidence", 0.0)
        reason = str(payload.get("reason", "")).strip()
        filters = {}

        if isinstance(filters_raw, dict):
            for key, value in filters_raw.items():
                if value is None:
                    continue
                if str(key) not in SUPPORTED_FILTER_KEYS:
                    return None
                filters[str(key)] = str(value)
        elif filters_raw is not None:
            return None

        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.0

        edit_mode = None
        if edit_mode_raw is not None:
            edit_mode = str(edit_mode_raw).strip().lower()
            if edit_mode not in SUPPORTED_EDIT_MODES:
                return None

        batch_action = None
        if batch_action_raw is not None:
            batch_action = str(batch_action_raw).strip().lower()
            if batch_action not in SUPPORTED_BATCH_ACTIONS:
                return None

        flow_type = None
        if flow_type_raw is not None:
            flow_type = str(flow_type_raw).strip().lower()
            if flow_type not in SUPPORTED_FLOW_TYPES:
                return None

        batch_targets = []
        if batch_targets_raw is None:
            batch_targets_raw = []
        if not isinstance(batch_targets_raw, list):
            return None
        for item in batch_targets_raw:
            if item is None:
                continue
            batch_targets.append(str(item))

        rename_template = None
        if rename_template_raw is not None:
            rename_template = str(rename_template_raw)

        if action == "rename" and (not target or not new_target):
            return None
        if action == "list" and resource_type == "task" and not target:
            target = "recent_all"
        if action == "list" and resource_type in {"rule", "template"} and target:
            return None
        if action == "show" and resource_type == "diagnostic":
            if not isinstance(target, str) or not target.strip():
                return None
        if action == "show" and resource_type in {"rule", "template"}:
            if not isinstance(target, str) or not target.strip():
                return None
        if action == "create" and resource_type == "rule":
            if not isinstance(target, str) or not target.strip():
                return None
            if content is None or str(content) == "":
                return None
        if action == "apply":
            if resource_type not in {"rule", "template"}:
                return None
            if not isinstance(target, str) or not target.strip():
                return None
        if action in {"show", "create", "delete"} and not target:
            return None
        if action == "search" and not filters:
            if target:
                filters = {"name_contains": str(target)}
            else:
                return None
        if action == "edit":
            if resource_type != "file":
                return None
            if not target or content is None or edit_mode is None:
                return None
        if action in {"undo", "redo", "replay"}:
            if resource_type != "task":
                return None
            if not isinstance(target, str) or not target.strip():
                return None
            if target in {"recent_undoable", "recent_all"}:
                return None
        if action == "batch":
            if resource_type not in {"folder", "file"}:
                return None
            if batch_action is None:
                return None
            if batch_action == "create":
                if new_target is not None or filters or not batch_targets:
                    return None
            if batch_action in {"move", "copy"} and not new_target:
                return None
            if batch_action == "edit":
                if resource_type != "file":
                    return None
                if new_target is not None or filters:
                    return None
                if not batch_targets:
                    return None
                if content is None or str(content) == "":
                    return None
                if edit_mode not in {"append", "replace", "write"}:
                    return None
            if batch_action == "rename":
                if not batch_targets or filters or not rename_template or "{n}" not in rename_template:
                    return None
            if not batch_targets and not filters:
                return None
        if action == "flow":
            if resource_type not in {"folder", "file"}:
                return None
            if flow_type not in SUPPORTED_FLOW_TYPES:
                return None
            if not filters:
                return None
            if flow_type in {"search_then_move", "search_then_copy"} and not new_target:
                return None
            if flow_type == "search_then_rename":
                if new_target:
                    return None
                if not rename_template or "{n}" not in rename_template:
                    return None
            if flow_type == "search_then_edit":
                if resource_type != "file":
                    return None
                if new_target is not None:
                    return None
                if content is None or str(content) == "":
                    return None
                if edit_mode != "append":
                    return None
            if flow_type == "search_then_edit_replace":
                if resource_type != "file":
                    return None
                if new_target is not None:
                    return None
                if content is None or str(content) == "":
                    return None
                if edit_mode != "replace":
                    return None
            if flow_type == "search_then_edit_write":
                if resource_type != "file":
                    return None
                if new_target is not None:
                    return None
                if content is None or str(content) == "":
                    return None
                if edit_mode != "write":
                    return None

        return AgentIntent(
            action=action,
            resource_type=resource_type,
            target=str(target) if target is not None else None,
            new_target=str(new_target) if new_target is not None else None,
            filters=filters,
            flow_type=flow_type,
            batch_action=batch_action,
            batch_targets=batch_targets,
            rename_template=rename_template,
            content=str(content) if content is not None else None,
            edit_mode=edit_mode,
            confidence=confidence,
            reason=reason or "Model-driven understanding result.",
        )


class ModelPlannerAdapter(_StructuredModelAdapter):
    def __init__(
        self,
        config: ModelProviderConfig,
        http_client: Optional[JsonHttpClient] = None,
    ) -> None:
        super().__init__(config, role="planner", http_client=http_client)

    def plan(
        self,
        request: StructuredRequest,
        cwd: str,
        execute: bool,
        force: bool,
    ) -> PlannerOutput:
        response = self._request_json(build_planner_prompt(request, cwd, execute, force))
        raw_text = self._extract_response_text(response)
        data = self._parse_model_json(raw_text)
        plan = planner_output_from_payload(data)
        if plan is None:
            raise ModelAdapterError(
                "Model response could not be converted into a planner output.",
                code="invalid_planner_payload",
                stage="planner",
                provider=self.config.provider,
                model=self.config.model,
            )
        return plan
