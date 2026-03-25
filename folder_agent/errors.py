from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Optional


ERROR_CATEGORY_INPUT = "user_input"
ERROR_CATEGORY_POLICY = "policy_block"
ERROR_CATEGORY_MODEL = "model_failure"
ERROR_CATEGORY_CONFIG = "config_failure"
ERROR_CATEGORY_RUNTIME = "runtime_failure"
ERROR_CATEGORY_JOURNAL = "journal_failure"
ERROR_CATEGORY_INTERNAL = "internal_failure"


@dataclass(frozen=True)
class AgentError:
    category: str
    stage: str
    code: str
    message: str
    retryable: bool = False
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        if not payload["details"]:
            payload["details"] = {}
        return payload


def classify_error(
    *,
    stage: str,
    code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> AgentError:
    lowered_code = (code or "").lower()
    if any(token in lowered_code for token in ("missing_required_field", "unsupported_combination", "schema_mismatch", "invalid_structured_payload")):
        category = ERROR_CATEGORY_INPUT
    elif "policy" in lowered_code or lowered_code == "blocked":
        category = ERROR_CATEGORY_POLICY
    elif any(
        token in lowered_code
        for token in (
            "network_error",
            "http_error",
            "invalid_http_json",
            "invalid_model_json",
            "invalid_intent_payload",
            "invalid_planner_payload",
            "missing_text",
            "adapter_error",
            "model",
        )
    ):
        category = ERROR_CATEGORY_MODEL
    elif "config" in lowered_code:
        category = ERROR_CATEGORY_CONFIG
    elif "journal" in lowered_code or "corrupt" in lowered_code:
        category = ERROR_CATEGORY_JOURNAL
    elif any(token in lowered_code for token in ("runtime", "executor", "unexpected")):
        category = ERROR_CATEGORY_RUNTIME
    else:
        category = ERROR_CATEGORY_INTERNAL
    retryable = category in {ERROR_CATEGORY_MODEL, ERROR_CATEGORY_RUNTIME}
    return AgentError(
        category=category,
        stage=stage,
        code=code or "unknown_error",
        message=message,
        retryable=retryable,
        details=details or {},
    )
