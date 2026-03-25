import os
import unittest
from unittest import mock

from folder_agent.governance import load_governance_config


class GovernanceConfigTests(unittest.TestCase):
    def test_load_governance_config_uses_profile_defaults(self) -> None:
        with mock.patch.dict(os.environ, {"FOLDER_AGENT_POLICY_PROFILE": "strict"}, clear=False):
            config = load_governance_config()

        self.assertEqual(config.profile, "strict")
        self.assertTrue(config.protect_hidden_paths)
        self.assertTrue(config.require_confirmation_for_medium)
        self.assertEqual(config.budgets.max_batch_item_count, 10)

    def test_load_governance_config_overrides_limits_and_paths_from_env(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "FOLDER_AGENT_POLICY_PROFILE": "balanced",
                "FOLDER_AGENT_ALLOWED_ROOTS": "/tmp/a,/tmp/b",
                "FOLDER_AGENT_PROTECTED_PATHS": "secrets,.cache",
                "FOLDER_AGENT_PROTECTED_NAMES": ".idea",
                "FOLDER_AGENT_MAX_BATCH_ITEM_COUNT": "7",
                "FOLDER_AGENT_MAX_TOUCHED_ENTRIES": "9",
                "FOLDER_AGENT_MAX_SUBTREE_DEPTH": "3",
                "FOLDER_AGENT_PROTECT_HIDDEN_PATHS": "false",
            },
            clear=False,
        ):
            config = load_governance_config()

        self.assertEqual(config.allowed_roots, ["/tmp/a", "/tmp/b"])
        self.assertIn("secrets", config.protected_paths)
        self.assertIn(".cache", config.protected_paths)
        self.assertIn(".idea", config.protected_names)
        self.assertFalse(config.protect_hidden_paths)
        self.assertEqual(config.budgets.max_batch_item_count, 7)
        self.assertEqual(config.budgets.max_touched_entries, 9)
        self.assertEqual(config.budgets.max_subtree_depth, 3)
