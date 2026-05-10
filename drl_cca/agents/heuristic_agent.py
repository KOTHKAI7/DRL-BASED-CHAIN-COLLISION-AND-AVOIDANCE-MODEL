"""Simple benchmark heuristics for the flagship observation path."""

from __future__ import annotations

from typing import Dict

import numpy as np

from envs.risk_features import feature_index


class HeuristicAgent:
    def __init__(self, config: dict, policy_name: str = "aeb_ttc") -> None:
        self.config = config
        self.policy_name = str(policy_name)
        self.warn_ttc_s = float(config.get("heuristic", {}).get("warn_ttc_s", 3.0))
        self.emergency_ttc_s = float(config.get("heuristic", {}).get("emergency_ttc_s", 1.5))

    def reset_episode(self, agent_ids) -> None:
        return None

    def select_actions(self, obs_dict: Dict[str, np.ndarray], evaluate: bool = True):
        actions = {}
        for agent_id, obs in obs_dict.items():
            if self.policy_name == "no_agent":
                actions[agent_id] = np.asarray([3, 0, 0], dtype=np.int64)
            elif self.policy_name == "mobil_idm":
                actions[agent_id] = self._mobil_idm_like(obs)
            else:
                actions[agent_id] = self._aeb_ttc(obs)
        metadata = {
            "agent_ids": np.asarray(sorted(obs_dict.keys()), dtype=object),
            "log_probs": np.zeros(len(obs_dict), dtype=np.float32),
            "values": np.zeros(len(obs_dict), dtype=np.float32),
            "rear_end_risk": np.zeros(len(obs_dict), dtype=np.float32),
            "lane_change_risk": np.zeros(len(obs_dict), dtype=np.float32),
            "hazards": np.zeros(len(obs_dict), dtype=np.float32),
        }
        return actions, metadata

    def _aeb_ttc(self, obs: np.ndarray) -> np.ndarray:
        same_front_ttc = float(obs[feature_index("same_front_ttc_norm")]) * 10.0
        same_front_gap = float(obs[feature_index("same_front_gap_norm")]) * 200.0
        rel_speed_norm = float(obs[feature_index("same_front_rel_speed_norm")])
        closing_bias = max(0.0, 0.5 - rel_speed_norm) * 2.0
        emergency_gap = max(6.0, 0.75 * same_front_ttc)
        warning_gap = max(10.0, 1.5 * same_front_ttc)

        if same_front_ttc < self.emergency_ttc_s or same_front_gap < emergency_gap:
            return np.asarray([0, 0, 1], dtype=np.int64)
        if same_front_ttc < self.warn_ttc_s or same_front_gap < warning_gap or closing_bias > 0.25:
            return np.asarray([1, 0, 1], dtype=np.int64)
        if same_front_ttc < self.warn_ttc_s + 1.0:
            return np.asarray([2, 0, 0], dtype=np.int64)
        return np.asarray([3, 0, 0], dtype=np.int64)

    def _mobil_idm_like(self, obs: np.ndarray) -> np.ndarray:
        same_front_ttc = float(obs[feature_index("same_front_ttc_norm")]) * 10.0
        left_front_ttc = float(obs[feature_index("left_front_ttc_norm")]) * 10.0
        left_rear_ttc = float(obs[feature_index("left_rear_ttc_norm")]) * 10.0
        right_front_ttc = float(obs[feature_index("right_front_ttc_norm")]) * 10.0
        right_rear_ttc = float(obs[feature_index("right_rear_ttc_norm")]) * 10.0

        accel = 3
        if same_front_ttc < self.emergency_ttc_s:
            accel = 0
        elif same_front_ttc < self.warn_ttc_s:
            accel = 1

        lateral = 0
        if left_front_ttc > self.warn_ttc_s and left_rear_ttc > self.warn_ttc_s:
            lateral = 1
        elif right_front_ttc > self.warn_ttc_s and right_rear_ttc > self.warn_ttc_s:
            lateral = 2

        comm = 2 if lateral != 0 else (1 if same_front_ttc < self.warn_ttc_s else 0)
        return np.asarray([accel, lateral, comm], dtype=np.int64)
