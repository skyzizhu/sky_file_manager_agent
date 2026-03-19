import json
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


class ModelAdapterError(RuntimeError):
    """Raised when a model-backed understanding request cannot be completed."""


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
                f"Model request failed with HTTP {exc.code}: {detail}"
            ) from exc
        except error.URLError as exc:
            raise ModelAdapterError(f"Model request failed: {exc}") from exc

        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ModelAdapterError("Model response was not valid JSON.") from exc


def build_understanding_prompt(text: str) -> str:
    return "\n".join(
        [
            "You are a request understanding service for a file manager agent.",
            "Return JSON only, with no markdown and no prose.",
            "Use this schema:",
            (
                '{"action":"list|show|create|rename|delete|copy|move|search|edit|undo|batch|flow|unknown",'
                '"resource_type":"folder|file|task",'
                '"target":"string|null",'
                '"new_target":"string|null",'
                '"filters":{"name_contains":"string","suffix":"string"}|{},'
                '"flow_type":"search_then_move|search_then_delete|null",'
                '"batch_action":"delete|move|null",'
                '"batch_targets":["string"]|[],'
                '"content":"string|null",'
                '"edit_mode":"write|append|replace|null",'
                '"confidence":0.0,'
                '"reason":"short explanation"}'
            ),
            "If the request is unclear, return action=unknown.",
            f"Request: {text}",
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
                            "rename",
                            "delete",
                            "copy",
                            "move",
                            "search",
                            "edit",
                            "undo",
                            "batch",
                            "flow",
                            "unknown",
                        ],
                    },
                    "resource_type": {
                        "type": "string",
                        "enum": ["folder", "file", "task"],
                    },
                    "target": {
                        "type": ["string", "null"],
                    },
                    "new_target": {
                        "type": ["string", "null"],
                    },
                    "filters": {
                        "type": ["object", "null"],
                        "properties": {
                            "name_contains": {"type": "string"},
                            "suffix": {"type": "string"},
                        },
                    },
                    "flow_type": {
                        "type": ["string", "null"],
                        "enum": ["search_then_move", "search_then_delete", None],
                    },
                    "batch_action": {
                        "type": ["string", "null"],
                        "enum": ["delete", "move", None],
                    },
                    "batch_targets": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                    },
                    "content": {
                        "type": ["string", "null"],
                    },
                    "edit_mode": {
                        "type": ["string", "null"],
                        "enum": ["write", "append", "replace", None],
                    },
                    "confidence": {
                        "type": "number",
                    },
                    "reason": {
                        "type": "string",
                    },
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


class ModelIntentAdapter:
    def __init__(
        self,
        config: ModelProviderConfig,
        http_client: Optional[JsonHttpClient] = None,
    ) -> None:
        self.config = config
        self.http_client = http_client or JsonHttpClient()

    def understand(self, text: str) -> AgentIntent:
        prompt = build_understanding_prompt(text)
        url, headers, payload = self._build_request(prompt)
        response = self.http_client.post_json(
            url=url,
            headers=headers,
            payload=payload,
            timeout=self.config.timeout,
        )
        raw_text = self._extract_response_text(response)
        data = self._parse_model_json(raw_text)
        intent = self._intent_from_payload(data)
        if intent is None:
            raise ModelAdapterError("Model response could not be converted into an intent.")
        return intent

    def _build_request(self, prompt: str) -> tuple[str, Dict[str, str], Dict[str, object]]:
        if self.config.request_style == "openai":
            path = self.config.openai_path
            if path == "chat/completions":
                payload = {
                    "model": self.config.model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt,
                        }
                    ],
                    "max_tokens": self.config.max_tokens,
                }
                if self.config.provider == "glm_openai_compatible":
                    payload["response_format"] = {"type": "json_object"}
                    payload["tools"] = [_understanding_tool_schema()]
                    payload["tool_choice"] = {
                        "type": "function",
                        "function": {
                            "name": "understand_file_manager_request",
                        },
                    }
                return (
                    _join_url(self.config.base_url, path),
                    {
                        "Authorization": f"Bearer {self.config.api_key}",
                        "Content-Type": "application/json",
                    },
                    payload,
                )
            return (
                _join_url(self.config.base_url, path),
                {
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                {
                    "model": self.config.model,
                    "input": prompt,
                },
            )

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
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
            },
        )

    def _extract_response_text(self, response: Dict[str, object]) -> str:
        if isinstance(response.get("output_text"), str):
            return response["output_text"]

        choices = response.get("choices")
        if isinstance(choices, list):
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

        output = response.get("output")
        if isinstance(output, list):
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

        content = response.get("content")
        if isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                if isinstance(block.get("text"), str):
                    return block["text"]

        raise ModelAdapterError("Model response did not include any text content.")

    def _parse_model_json(self, raw_text: str) -> Dict[str, object]:
        cleaned = _strip_code_fence(raw_text)
        if "{" in cleaned and "}" in cleaned:
            cleaned = cleaned[cleaned.find("{") : cleaned.rfind("}") + 1]
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ModelAdapterError("Model text content was not valid JSON.") from exc
        if not isinstance(parsed, dict):
            raise ModelAdapterError("Model JSON payload must be an object.")
        return parsed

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

        if action == "rename" and (not target or not new_target):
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
        if action == "undo" and resource_type != "task":
            return None
        if action == "batch":
            if resource_type not in {"folder", "file"}:
                return None
            if batch_action is None:
                return None
            if batch_action == "move" and not new_target:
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
            if flow_type == "search_then_move" and not new_target:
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
            content=str(content) if content is not None else None,
            edit_mode=edit_mode,
            confidence=confidence,
            reason=reason or "Model-driven understanding result.",
        )
