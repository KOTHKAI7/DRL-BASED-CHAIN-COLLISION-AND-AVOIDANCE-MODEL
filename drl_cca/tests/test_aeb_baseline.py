from __future__ import annotations

import unittest

import numpy as np

from agents.heuristic_agent import HeuristicAgent
from envs.risk_features import feature_index, get_obs_dim


class AEBBaselineTests(unittest.TestCase):
    def test_aeb_differs_from_no_agent_under_hazard(self) -> None:
        config = {"heuristic": {"warn_ttc_s": 3.0, "emergency_ttc_s": 1.5}}
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("same_front_ttc_norm")] = 0.08
        obs[feature_index("same_front_gap_norm")] = 0.03
        obs[feature_index("same_front_rel_speed_norm")] = 0.1

        aeb = HeuristicAgent(config, policy_name="aeb_ttc")
        no_agent = HeuristicAgent(config, policy_name="no_agent")
        aeb_action = aeb.select_actions({"V4": obs})[0]["V4"]
        no_action = no_agent.select_actions({"V4": obs})[0]["V4"]

        self.assertFalse(np.array_equal(aeb_action, no_action))
        self.assertEqual(int(aeb_action[0]), 0)
        self.assertEqual(int(no_action[0]), 3)


if __name__ == "__main__":
    unittest.main()
