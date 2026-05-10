from __future__ import annotations

import unittest

import numpy as np

from envs.sumo_env import SumoHighwayEnv
from safety.legality_engine import LaneLegalityEngine
from safety.safety_shield import SafetyShield
from train import _collect_safe_episode
from utils.metric_spec import LEGACY_COLUMNS, cap_ttc, sentinel_ttc_flag
from utils.logger import TrainingLogger


class MetricIntegrityTests(unittest.TestCase):
    def test_ttc_raw_and_capped_are_distinct(self) -> None:
        self.assertEqual(cap_ttc(float("inf"), 10.0), 10.0)
        self.assertEqual(sentinel_ttc_flag(float("inf")), 1)
        self.assertEqual(cap_ttc(1.5, 10.0), 1.5)
        self.assertEqual(sentinel_ttc_flag(1.5), 0)

    def test_legacy_columns_remain_present(self) -> None:
        for column in LEGACY_COLUMNS:
            self.assertIn(column, TrainingLogger.COLUMNS)

    def test_illegal_attempt_mask_and_shield_can_diverge(self) -> None:
        config = {
            "sumo": {"num_lanes": 3},
            "env": {
                "flagship": {"restrictions": []},
                "legality": {
                    "enabled": True,
                    "front_ttc_threshold_s": 3.0,
                    "rear_ttc_threshold_s": 3.5,
                    "min_front_gap_m": 8.0,
                    "min_rear_gap_m": 10.0,
                    "max_speed_diff_ms": 8.0,
                },
                "shield": {"enabled": True, "emergency_ttc_s": 1.5, "caution_ttc_s": 2.5, "target_lane_ttc_s": 2.0},
            },
        }
        legality = LaneLegalityEngine(config)
        shield = SafetyShield(config, [-3.0, -1.0, 0.0, 2.0])
        legality_result = legality.evaluate(
            position_x=0.0,
            current_lane=1,
            proposed_lateral=1,
            left_context={"front_ttc_s": 1.0, "rear_ttc_s": 6.0, "front_gap_m": 4.0, "rear_gap_m": 20.0, "front_rel_speed_ms": 0.0, "rear_rel_speed_ms": 0.0},
            right_context={},
        )
        shield_decision = shield.apply(
            proposed_accel_idx=3,
            proposed_lateral=1,
            legality_applied_lateral=0,
            same_lane_ttc_s=6.0,
            target_lane_ttc_front_s=legality_result.target_lane_ttc_front_raw_s,
            target_lane_ttc_rear_s=legality_result.target_lane_ttc_rear_raw_s,
        )
        self.assertFalse(legality_result.is_legal)
        self.assertEqual(legality_result.legality_mask_applied, 1)
        self.assertFalse(shield_decision.intervened)

    def test_effective_comm_denominator_bounds_false_comm_rate(self) -> None:
        class FakeEnv:
            def __init__(self) -> None:
                self.config = {"regime": "realistic"}
                self.flagship_ttc_cap_s = 10.0

            def reset(self, seed: int | None = None):
                obs = {
                    "V0": np.zeros(4, dtype=np.float32),
                    "V1": np.zeros(4, dtype=np.float32),
                }
                return obs, {"regime": "realistic"}

            def step(self, actions):
                next_obs = {}
                reward_dict = {"V0": 0.0, "V1": 0.0}
                terminated_dict = {"V0": True, "V1": True, "__all__": True}
                truncated_dict = {"V0": False, "V1": False, "__all__": False}
                per_agent = {
                    "packet_success": 0.5,
                    "snr": 10.0,
                    "delay": 50.0,
                    "network_delay_ms": 40.0,
                    "processing_delay_ms": 10.0,
                    "packet_age_ms": 50.0,
                    "comm_action": 1.0,
                    "useful_comm": 0.0,
                    "false_comm": 1.0,
                    "missed_critical_comm": 0.0,
                    "emergency_broadcast_hit": 0.0,
                    "bandwidth_bytes": 24.0,
                    "illegal_lane_change_attempt": 0.0,
                    "masked_lane_change": 0.0,
                    "legality_mask_applied": 0.0,
                    "invalid_maneuver_flag": 0.0,
                    "legality_reasons": {},
                    "shield_intervened": 0.0,
                    "shield_override_magnitude": 0.0,
                    "shield_longitudinal_override_magnitude_ms2": 0.0,
                    "shield_lateral_override_flag": 0.0,
                    "shield_save_candidate": 0.0,
                    "prevented_collision_proxy": 0.0,
                    "shield_reason_codes": {},
                    "target_lane_ttc_front": float("inf"),
                    "target_lane_ttc_rear": float("inf"),
                    "post_shield_ttc": float("inf"),
                    "near_collision": 0.0,
                    "ttc_violation": 0.0,
                    "unsafe_merge": 0.0,
                    "rear_end_risk_label": 0.0,
                    "lane_change_risk_label": 0.0,
                    "collision": False,
                }
                info_dict = {
                    "V0": dict(per_agent),
                    "V1": dict(per_agent),
                    "__common__": {"step_time_ms": 1.0},
                }
                return next_obs, reward_dict, terminated_dict, truncated_dict, info_dict

        class FakeAgent:
            def reset_episode(self, agent_ids) -> None:
                self.agent_ids = list(agent_ids)

            def select_actions(self, obs_dict, evaluate: bool = False):
                actions = {
                    agent_id: {
                        "accel_idx": 3,
                        "lateral_action": 0,
                        "comm_action": 0,
                    }
                    for agent_id in obs_dict
                }
                metadata = {
                    "agent_ids": np.asarray(sorted(obs_dict.keys()), dtype=object),
                    "log_probs": np.zeros(len(obs_dict), dtype=np.float32),
                    "values": np.zeros(len(obs_dict), dtype=np.float32),
                    "hazards": np.zeros(len(obs_dict), dtype=np.float32),
                    "predicted_min_ttc_raw": np.zeros(len(obs_dict), dtype=np.float32),
                    "predicted_min_ttc_capped": np.zeros(len(obs_dict), dtype=np.float32),
                    "risk_uncertainty": np.zeros(len(obs_dict), dtype=np.float32),
                }
                return actions, metadata

        _, summary = _collect_safe_episode(FakeEnv(), FakeAgent(), seed=42, evaluate=True, step_limit=1)
        self.assertEqual(summary["comm_usage_rate"], 1.0)
        self.assertEqual(summary["false_comm_rate"], 1.0)
        self.assertLessEqual(summary["false_comm_rate"], 1.0)

    def test_valid_send_target_stays_zero_for_non_deliverable_candidate(self) -> None:
        env = object.__new__(SumoHighwayEnv)
        env.metric_thresholds = {
            "critical_comm_ttc_s": 2.0,
            "hazard_expiry_ms": 500.0,
            "stale_recovery_age_ms": 250.0,
        }
        env.flagship_packet_age_cap_ms = 500.0
        sender_context = {
            "acceleration": -3.0,
            "hazard_summary": {
                "rear_critical": 1.0,
                "lane_critical": 0.0,
                "critical_event": 1.0,
                "dominant_hazard_type": "rear_end",
            },
            "same_lane": {"front_ttc_s": 1.0},
            "left_lane": {"front_ttc_s": float("inf"), "rear_ttc_s": float("inf")},
            "right_lane": {"front_ttc_s": float("inf"), "rear_ttc_s": float("inf")},
        }
        receiver_context = {
            "hazard_summary": {
                "rear_critical": 1.0,
                "lane_critical": 0.0,
                "critical_event": 1.0,
                "dominant_hazard_type": "rear_end",
            },
            "same_lane": {"front_ttc_s": 1.0},
            "left_lane": {"front_ttc_s": float("inf"), "rear_ttc_s": float("inf")},
            "right_lane": {"front_ttc_s": float("inf"), "rear_ttc_s": float("inf")},
        }
        metrics = {
            "packet_quality": 0.95,
            "delay": 650.0,
            "latency_ms": 650.0,
            "packet_age": 100.0,
            "packet_age_raw_ms": 100.0,
            "message_history_available": True,
        }
        status = env._comm_candidate_status(
            sender_id="V0",
            receiver_id="V1",
            semantic_packet={"send": 1, "message_class": "emergency", "hazard_type": "rear_end"},
            sender_context=sender_context,
            receiver_context=receiver_context,
            metrics=metrics,
        )
        self.assertFalse(status["deliverable_before_expiry"])
        self.assertFalse(status["valid_send_candidate"])


if __name__ == "__main__":
    unittest.main()
