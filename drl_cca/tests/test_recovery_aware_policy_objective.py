from __future__ import annotations

import copy
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from agents.chirp_safegraph_agent import ChirpSafeGraphAgent, ChirpSafeGraphRolloutEpisode
from envs.risk_features import feature_index, get_obs_dim, gap_to_norm, ttc_to_norm
from safety.legality_engine import LaneLegalityEngine
from safety.safety_shield import SafetyShield
from train import FULL_STATE_TRACE_COLUMNS, TRACE_COLUMNS
from utils.metric_spec import DEFAULT_THRESHOLD_VALUES


class RecoveryAwarePolicyObjectiveTests(unittest.TestCase):
    def _config(self, *, enabled: bool = True, weight: float = 0.03) -> dict:
        return {
            "agent": {
                "type": "chirp_safegraph",
                "chirp_safegraph": {
                    "learning_rate": 0.0003,
                    "gamma": 0.99,
                    "gae_lambda": 0.95,
                    "clip_ratio": 0.2,
                    "value_coef": 0.5,
                    "risk_coef": 0.4,
                    "ttc_coef": 0.1,
                    "uncertainty_coef": 0.05,
                    "max_grad_norm": 0.5,
                    "ppo_epochs": 1,
                    "mini_batch_size": 8,
                    "entropy_coef_start": 0.02,
                    "entropy_coef_end": 0.005,
                    "hidden_dim": 24,
                    "hazard_latent_dim": 12,
                    "history_len": 2,
                    "use_relational_attention": False,
                    "rich_semantic_comm": False,
                    "event_triggered_comm": True,
                    "recovery_aux": {
                        "enabled": enabled,
                        "weight": weight,
                        "min_recoverability_advantage": 20.0,
                        "min_target_lane_front_ttc": 3.0,
                        "min_target_lane_rear_ttc": 3.5,
                        "min_target_lane_front_gap": 8.0,
                        "min_target_lane_rear_gap": 10.0,
                        "same_lane_ttc_trigger": 1.5,
                        "debug_logging": True,
                    },
                    "recovery_ranker": {
                        "enabled": enabled,
                        "low_margin_ttc_trigger": 1.8,
                        "min_recoverability_advantage": 20.0,
                        "min_target_front_ttc": 3.0,
                        "min_target_rear_ttc": 3.5,
                        "min_target_front_gap": 8.0,
                        "min_target_rear_gap": 10.0,
                        "horizons_s": [0.5, 1.0, 1.5],
                        "max_activation_rate": 0.02,
                        "preserve_comm_action": True,
                        "debug_logging": True,
                    },
                },
            },
            "env": {
                "flagship": {"ttc_cap_s": 10.0, "packet_age_max_ms": 500.0},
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
            "sumo": {"num_lanes": 3},
            "normalisation": {"d_max": 200.0, "v_max": 33.3},
            "benchmark": {"metrics": {"critical_comm_ttc_s": 2.0, "stale_recovery_age_ms": 250.0}},
        }

    def _agent(self, *, enabled: bool = True, weight: float = 0.03) -> ChirpSafeGraphAgent:
        return ChirpSafeGraphAgent(self._config(enabled=enabled, weight=weight), device="cpu")

    def _bind_fixed_policy(
        self,
        agent: ChirpSafeGraphAgent,
        *,
        long_logits: list[float] | None = None,
        lat_logits: list[float] | None = None,
        send_logits: list[float] | None = None,
        rear_end_risk: float = 0.2,
        lane_change_risk: float = 0.2,
        predicted_ttc: float = 5.0,
        uncertainty: float = 0.1,
    ) -> None:
        long_logits = long_logits or [-5.0, -5.0, -5.0, 5.0, -5.0, -5.0, -5.0]
        lat_logits = lat_logits or [5.0, -5.0, -5.0]
        send_logits = send_logits or [5.0, -5.0]

        def fake_forward(_self, obs, history, include_semantic: bool = False, return_policy_features: bool = False):
            num_agents = obs.shape[0]
            outputs = {
                "longitudinal_logits": torch.tensor([long_logits] * num_agents, dtype=torch.float32),
                "lateral_logits": torch.tensor([lat_logits] * num_agents, dtype=torch.float32),
                "send_logits": torch.tensor([send_logits] * num_agents, dtype=torch.float32),
                "values": torch.zeros(num_agents, dtype=torch.float32),
                "hazard_latent": torch.zeros((num_agents, agent.latent_dim), dtype=torch.float32),
                "rear_end_logits": torch.full((num_agents,), rear_end_risk, dtype=torch.float32),
                "rear_end_risk": torch.full((num_agents,), rear_end_risk, dtype=torch.float32),
                "lane_change_logits": torch.full((num_agents,), lane_change_risk, dtype=torch.float32),
                "lane_change_risk": torch.full((num_agents,), lane_change_risk, dtype=torch.float32),
                "predicted_min_ttc_raw": torch.full((num_agents,), predicted_ttc, dtype=torch.float32),
                "predicted_min_ttc_capped": torch.full((num_agents,), predicted_ttc, dtype=torch.float32),
                "risk_uncertainty": torch.full((num_agents,), uncertainty, dtype=torch.float32),
            }
            if return_policy_features:
                outputs["policy_features"] = torch.zeros((num_agents, agent.hidden_dim + agent.latent_dim + 4), dtype=torch.float32)
            return outputs

        agent.model.forward = types.MethodType(fake_forward, agent.model)

    def _obs(
        self,
        *,
        same_ttc: float = 1.0,
        same_gap: float = 18.0,
        left_exists: bool = False,
        right_exists: bool = True,
        left_front_ttc: float = 10.0,
        left_rear_ttc: float = 10.0,
        right_front_ttc: float = 10.0,
        right_rear_ttc: float = 10.0,
        left_front_gap: float = 80.0,
        left_rear_gap: float = 80.0,
        right_front_gap: float = 80.0,
        right_rear_gap: float = 80.0,
    ) -> np.ndarray:
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("left_lane_exists")] = 1.0 if left_exists else 0.0
        obs[feature_index("right_lane_exists")] = 1.0 if right_exists else 0.0
        obs[feature_index("same_front_ttc_norm")] = ttc_to_norm(same_ttc, 10.0)
        obs[feature_index("same_front_gap_norm")] = gap_to_norm(same_gap, 200.0)
        obs[feature_index("left_front_ttc_norm")] = ttc_to_norm(left_front_ttc, 10.0)
        obs[feature_index("left_rear_ttc_norm")] = ttc_to_norm(left_rear_ttc, 10.0)
        obs[feature_index("right_front_ttc_norm")] = ttc_to_norm(right_front_ttc, 10.0)
        obs[feature_index("right_rear_ttc_norm")] = ttc_to_norm(right_rear_ttc, 10.0)
        obs[feature_index("left_front_gap_norm")] = gap_to_norm(left_front_gap, 200.0)
        obs[feature_index("left_rear_gap_norm")] = gap_to_norm(left_rear_gap, 200.0)
        obs[feature_index("right_front_gap_norm")] = gap_to_norm(right_front_gap, 200.0)
        obs[feature_index("right_rear_gap_norm")] = gap_to_norm(right_rear_gap, 200.0)
        obs[feature_index("packet_success")] = 1.0
        obs[feature_index("channel_confidence")] = 0.9
        return obs

    def _targets(self, obs: np.ndarray, *, enabled: bool = True) -> dict:
        agent = self._agent(enabled=enabled)
        return agent.recovery_targets_from_numpy(obs.reshape(1, -1))

    def _episode(self, obs: np.ndarray) -> ChirpSafeGraphRolloutEpisode:
        obs_batch = obs.reshape(1, 1, -1).astype(np.float32)
        return ChirpSafeGraphRolloutEpisode(
            obs=obs_batch,
            actions=np.zeros((1, 1, 3), dtype=np.int64),
            log_probs=np.zeros((1, 1), dtype=np.float32),
            rewards=np.zeros((1, 1), dtype=np.float32),
            dones=np.ones((1, 1), dtype=np.float32),
            rear_end_labels=np.zeros((1, 1), dtype=np.float32),
            lane_change_labels=np.zeros((1, 1), dtype=np.float32),
            hazards=np.zeros((1, 1), dtype=np.float32),
            valid_send_targets=np.zeros((1, 1), dtype=np.float32),
        )

    def test_recovery_target_not_emitted_when_same_lane_ttc_is_safe(self) -> None:
        targets = self._targets(self._obs(same_ttc=4.0))

        self.assertFalse(bool(targets["target_valid"][0]))
        self.assertEqual(int(targets["target_actions"][0]), 0)

    def test_recovery_target_not_emitted_when_target_lane_is_illegal(self) -> None:
        targets = self._targets(self._obs(right_exists=False, left_exists=False))

        self.assertFalse(bool(targets["target_valid"][0]))

    def test_recovery_target_not_emitted_when_target_lane_front_gap_is_unsafe(self) -> None:
        targets = self._targets(self._obs(right_front_gap=4.0, right_front_ttc=10.0))

        self.assertFalse(bool(targets["target_valid"][0]))

    def test_recovery_target_not_emitted_when_target_lane_rear_gap_is_unsafe(self) -> None:
        targets = self._targets(self._obs(right_rear_gap=6.0, right_rear_ttc=10.0))

        self.assertFalse(bool(targets["target_valid"][0]))

    def test_recovery_target_selects_legal_lane_change_right_for_trace_pattern(self) -> None:
        targets = self._targets(self._obs(same_ttc=1.0, same_gap=18.0, right_exists=True))

        self.assertTrue(bool(targets["target_valid"][0]))
        self.assertEqual(int(targets["target_actions"][0]), 2)
        self.assertGreater(float(targets["selected_advantage"][0]), 20.0)

    def test_recovery_ranker_inactive_when_same_lane_ttc_is_safe(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, lat_logits=[5.0, -5.0, -5.0])

        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=4.0, right_exists=True)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "same_lane_safe")

    def test_recovery_ranker_inactive_above_emergency_ttc_trigger(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, lat_logits=[5.0, -5.0, -5.0])

        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=1.9, same_gap=20.0, right_exists=True)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "same_lane_safe")

    def test_recovery_ranker_inactive_when_target_lane_is_missing(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent)

        actions, metadata = agent.select_actions({"V1": self._obs(right_exists=False, left_exists=False)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "no_valid_recovery_candidate")

    def test_recovery_ranker_inactive_when_target_front_gap_is_unsafe(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent)

        actions, metadata = agent.select_actions({"V1": self._obs(right_front_gap=4.0, right_front_ttc=10.0)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "no_valid_recovery_candidate")

    def test_recovery_ranker_inactive_when_target_rear_gap_is_unsafe(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent)

        actions, metadata = agent.select_actions({"V1": self._obs(right_rear_gap=6.0, right_rear_ttc=10.0)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "no_valid_recovery_candidate")

    def test_recovery_ranker_selects_legal_lane_change_right_for_trace_pattern(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, long_logits=[-5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0], lat_logits=[5.0, -5.0, -5.0], send_logits=[-5.0, 5.0])

        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=1.0, same_gap=18.0, right_exists=True)}, evaluate=True)
        ranker = metadata["recovery_ranker"][0]

        self.assertEqual(actions["V1"]["accel_idx"], 3)
        self.assertEqual(actions["V1"]["lateral_action"], 2)
        self.assertEqual(actions["V1"]["comm_action"], 1)
        self.assertEqual(int(ranker["activated"]), 1)
        self.assertEqual(ranker["best_candidate"], "legal_lane_change_right")
        self.assertEqual(ranker["selected_action"], "accel=3;lateral=2;comm=1")
        self.assertEqual(ranker["raw_policy_action"], "accel=2;lateral=0;comm=1")
        self.assertEqual(int(ranker["raw_to_selected_mismatch"]), 1)

    def test_recovery_ranker_preserves_raw_action_when_advantage_is_below_threshold(self) -> None:
        agent = self._agent(enabled=True)
        agent.recovery_ranker_min_advantage = 500.0
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, long_logits=[-5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0], lat_logits=[5.0, -5.0, -5.0])

        actions, metadata = agent.select_actions(
            {"V1": self._obs(same_ttc=1.7, same_gap=170.0, right_exists=True, right_front_gap=40.0, right_rear_gap=40.0)},
            evaluate=True,
        )

        self.assertEqual(actions["V1"]["accel_idx"], 2)
        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "advantage_below_threshold")

    def test_recovery_ranker_preserves_raw_comm_action(self) -> None:
        agent = self._agent(enabled=True)
        agent.event_triggered_comm = False
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, lat_logits=[5.0, -5.0, -5.0], send_logits=[5.0, -5.0])

        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=1.0, same_gap=18.0, right_exists=True)}, evaluate=True)

        self.assertEqual(actions["V1"]["lateral_action"], 2)
        self.assertEqual(actions["V1"]["comm_action"], 0)
        self.assertEqual(metadata["recovery_ranker"][0]["selected_action"], "accel=3;lateral=2;comm=0")

    def test_ranker_selected_action_is_used_for_stochastic_logprob_and_rollout_storage(self) -> None:
        agent = self._agent(enabled=True)
        agent.event_triggered_comm = False
        agent.reset_episode(["V1"])
        long_logits = [0.0, 0.0, 5.0, 1.0, 0.0, 0.0, 0.0]
        lat_logits = [5.0, 0.0, 1.0]
        send_logits = [0.0, 3.0]
        self._bind_fixed_policy(agent, long_logits=long_logits, lat_logits=lat_logits, send_logits=send_logits)

        with patch(
            "agents.chirp_safegraph_agent.Categorical.sample",
            side_effect=[torch.tensor([2]), torch.tensor([0]), torch.tensor([1])],
        ):
            actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=1.0, same_gap=18.0, right_exists=True)}, evaluate=False)

        selected_action = np.asarray(
            [actions["V1"]["accel_idx"], actions["V1"]["lateral_action"], actions["V1"]["comm_action"]],
            dtype=np.int64,
        )
        selected_logprob = (
            torch.distributions.Categorical(logits=torch.tensor([long_logits], dtype=torch.float32)).log_prob(torch.tensor([3]))
            + torch.distributions.Categorical(logits=torch.tensor([lat_logits], dtype=torch.float32)).log_prob(torch.tensor([2]))
            + torch.distributions.Categorical(logits=torch.tensor([send_logits], dtype=torch.float32)).log_prob(torch.tensor([1]))
        )
        raw_logprob = (
            torch.distributions.Categorical(logits=torch.tensor([long_logits], dtype=torch.float32)).log_prob(torch.tensor([2]))
            + torch.distributions.Categorical(logits=torch.tensor([lat_logits], dtype=torch.float32)).log_prob(torch.tensor([0]))
            + torch.distributions.Categorical(logits=torch.tensor([send_logits], dtype=torch.float32)).log_prob(torch.tensor([1]))
        )

        self.assertEqual(selected_action.tolist(), [3, 2, 1])
        self.assertEqual(metadata["recovery_ranker"][0]["raw_policy_action"], "accel=2;lateral=0;comm=1")
        self.assertEqual(metadata["recovery_ranker"][0]["selected_action"], "accel=3;lateral=2;comm=1")
        self.assertAlmostEqual(float(metadata["log_probs"][0]), float(selected_logprob.item()), places=6)
        self.assertNotAlmostEqual(float(metadata["log_probs"][0]), float(raw_logprob.item()), places=3)

    def test_disabled_ranker_config_preserves_original_chirp_action_behavior(self) -> None:
        agent = self._agent(enabled=False)
        agent.reset_episode(["V1"])
        self._bind_fixed_policy(agent, long_logits=[-5.0, -5.0, 5.0, -5.0, -5.0, -5.0, -5.0], lat_logits=[5.0, -5.0, -5.0])

        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=1.0, same_gap=18.0, right_exists=True)}, evaluate=True)

        self.assertEqual(actions["V1"]["accel_idx"], 2)
        self.assertEqual(actions["V1"]["lateral_action"], 0)
        self.assertEqual(int(metadata["recovery_ranker"][0]["activated"]), 0)
        self.assertEqual(metadata["recovery_ranker"][0]["reason"], "disabled")

    def test_recovery_auxiliary_loss_is_applied_only_when_target_valid(self) -> None:
        agent = self._agent(enabled=True)
        valid_metrics = agent.update([self._episode(self._obs(same_ttc=1.0, right_exists=True))], progress=0.0)
        invalid_metrics = agent.update([self._episode(self._obs(same_ttc=5.0, right_exists=True))], progress=0.0)

        self.assertGreater(valid_metrics["recovery_target_valid_count"], 0.0)
        self.assertGreater(valid_metrics["recovery_aux_loss"], 0.0)
        self.assertEqual(invalid_metrics["recovery_target_valid_count"], 0.0)
        self.assertEqual(invalid_metrics["recovery_aux_loss"], 0.0)

    def test_recovery_auxiliary_loss_does_not_affect_legacy_disabled_config(self) -> None:
        agent = self._agent(enabled=False, weight=0.03)
        metrics = agent.update([self._episode(self._obs(same_ttc=1.0, right_exists=True))], progress=0.0)

        self.assertEqual(metrics["recovery_target_valid_count"], 0.0)
        self.assertEqual(metrics["recovery_aux_loss"], 0.0)

    def test_chirp_action_output_shape_remains_unchanged(self) -> None:
        agent = self._agent(enabled=True)
        agent.reset_episode(["V1"])
        actions, metadata = agent.select_actions({"V1": self._obs(same_ttc=4.0)}, evaluate=True)

        self.assertEqual(set(actions["V1"]).intersection({"accel_idx", "lateral_action", "comm_action"}), {"accel_idx", "lateral_action", "comm_action"})
        self.assertEqual(set(actions["V1"]), {"accel_idx", "lateral_action", "comm_action", "semantic_packet"})
        self.assertEqual(metadata["log_probs"].shape, (1,))
        self.assertEqual(metadata["values"].shape, (1,))

    def test_shield_and_legality_behavior_are_unchanged(self) -> None:
        config = self._config(enabled=True)
        legality = LaneLegalityEngine(config)
        shield = SafetyShield(config, [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])

        legality_result = legality.evaluate(
            position_x=0.0,
            current_lane=1,
            proposed_lateral=2,
            left_context={},
            right_context={"front_ttc_s": 10.0, "rear_ttc_s": 10.0, "front_gap_m": 80.0, "rear_gap_m": 80.0},
        )
        shield_decision = shield.apply(
            proposed_accel_idx=5,
            proposed_lateral=2,
            legality_applied_lateral=2,
            same_lane_ttc_s=1.0,
            target_lane_ttc_front_s=10.0,
            target_lane_ttc_rear_s=10.0,
        )

        self.assertTrue(legality_result.is_legal)
        self.assertEqual(shield_decision.accel_idx, 0)
        self.assertEqual(shield_decision.lateral_action, 2)
        self.assertIn("same_lane_emergency_ttc", shield_decision.reason_codes)

    def test_metrics_thresholds_and_normal_trace_columns_are_unchanged(self) -> None:
        thresholds = copy.deepcopy(DEFAULT_THRESHOLD_VALUES)

        self.assertEqual(thresholds, DEFAULT_THRESHOLD_VALUES)
        self.assertNotIn("recovery_target_valid", TRACE_COLUMNS)
        self.assertIn("recovery_target_valid", FULL_STATE_TRACE_COLUMNS)
        self.assertNotIn("ranker_activated", TRACE_COLUMNS)
        self.assertIn("ranker_activated", FULL_STATE_TRACE_COLUMNS)
        self.assertIn("ranker_selected_action", FULL_STATE_TRACE_COLUMNS)
        self.assertIn("ranker_raw_policy_action", FULL_STATE_TRACE_COLUMNS)


if __name__ == "__main__":
    unittest.main()
