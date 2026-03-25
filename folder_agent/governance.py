import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List


DEFAULT_PROFILE = "balanced"
SUPPORTED_POLICY_PROFILES = {"strict", "balanced", "dev"}
DEFAULT_PROTECTED_NAMES = {".folder_agent_runtime", ".git", ".hg", ".svn", ".DS_Store"}


@dataclass(frozen=True)
class GovernanceBudgets:
    max_batch_item_count: int
    max_touched_entries: int
    max_subtree_depth: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "max_batch_item_count": self.max_batch_item_count,
            "max_touched_entries": self.max_touched_entries,
            "max_subtree_depth": self.max_subtree_depth,
        }


@dataclass(frozen=True)
class GovernanceConfig:
    profile: str = DEFAULT_PROFILE
    allowed_roots: List[str] = field(default_factory=list)
    protected_paths: List[str] = field(default_factory=list)
    protected_names: List[str] = field(default_factory=lambda: sorted(DEFAULT_PROTECTED_NAMES))
    protect_hidden_paths: bool = True
    require_confirmation_for_medium: bool = False
    budgets: GovernanceBudgets = field(
        default_factory=lambda: GovernanceBudgets(
            max_batch_item_count=20,
            max_touched_entries=25,
            max_subtree_depth=6,
        )
    )

    def to_dict(self) -> Dict[str, object]:
        return {
            "profile": self.profile,
            "allowed_roots": list(self.allowed_roots),
            "protected_paths": list(self.protected_paths),
            "protected_names": list(self.protected_names),
            "protect_hidden_paths": self.protect_hidden_paths,
            "require_confirmation_for_medium": self.require_confirmation_for_medium,
            "budgets": self.budgets.to_dict(),
        }


def _profile_defaults(profile: str) -> GovernanceConfig:
    if profile == "strict":
        return GovernanceConfig(
            profile="strict",
            protect_hidden_paths=True,
            require_confirmation_for_medium=True,
            budgets=GovernanceBudgets(
                max_batch_item_count=10,
                max_touched_entries=10,
                max_subtree_depth=4,
            ),
        )
    if profile == "dev":
        return GovernanceConfig(
            profile="dev",
            protect_hidden_paths=False,
            require_confirmation_for_medium=False,
            budgets=GovernanceBudgets(
                max_batch_item_count=100,
                max_touched_entries=100,
                max_subtree_depth=20,
            ),
        )
    return GovernanceConfig(
        profile="balanced",
        protect_hidden_paths=True,
        require_confirmation_for_medium=False,
        budgets=GovernanceBudgets(
            max_batch_item_count=20,
            max_touched_entries=25,
            max_subtree_depth=6,
        ),
    )


def _parse_csv_env(name: str) -> List[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError:
        return default
    return parsed if parsed > 0 else default


def resolve_allowed_roots(config: GovernanceConfig, base: Path) -> List[Path]:
    if config.allowed_roots:
        return [Path(root).expanduser().resolve() for root in config.allowed_roots]
    return [Path(base).expanduser().resolve()]


def normalize_relative_protected_paths(config: GovernanceConfig) -> List[str]:
    normalized: List[str] = []
    for item in config.protected_paths:
        cleaned = item.strip().strip("/")
        if cleaned:
            normalized.append(cleaned)
    return normalized


def load_governance_config() -> GovernanceConfig:
    profile = os.getenv("FOLDER_AGENT_POLICY_PROFILE", DEFAULT_PROFILE).strip().lower() or DEFAULT_PROFILE
    if profile not in SUPPORTED_POLICY_PROFILES:
        profile = DEFAULT_PROFILE

    defaults = _profile_defaults(profile)
    protected_names = sorted(set(defaults.protected_names) | set(_parse_csv_env("FOLDER_AGENT_PROTECTED_NAMES")))
    budgets = GovernanceBudgets(
        max_batch_item_count=_parse_int_env(
            "FOLDER_AGENT_MAX_BATCH_ITEM_COUNT",
            defaults.budgets.max_batch_item_count,
        ),
        max_touched_entries=_parse_int_env(
            "FOLDER_AGENT_MAX_TOUCHED_ENTRIES",
            defaults.budgets.max_touched_entries,
        ),
        max_subtree_depth=_parse_int_env(
            "FOLDER_AGENT_MAX_SUBTREE_DEPTH",
            defaults.budgets.max_subtree_depth,
        ),
    )
    return GovernanceConfig(
        profile=profile,
        allowed_roots=_parse_csv_env("FOLDER_AGENT_ALLOWED_ROOTS"),
        protected_paths=_parse_csv_env("FOLDER_AGENT_PROTECTED_PATHS"),
        protected_names=protected_names,
        protect_hidden_paths=_parse_bool_env(
            "FOLDER_AGENT_PROTECT_HIDDEN_PATHS",
            defaults.protect_hidden_paths,
        ),
        require_confirmation_for_medium=_parse_bool_env(
            "FOLDER_AGENT_CONFIRM_MEDIUM_RISK",
            defaults.require_confirmation_for_medium,
        ),
        budgets=budgets,
    )
