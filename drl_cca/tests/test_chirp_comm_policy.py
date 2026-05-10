from __future__ import annotations

import types
import unittest

import numpy as np
import torch

from agents.chirp_safegraph_agent import ChirpSafeGraphAgent
from envs.risk_features import feature_index, get_obs_dim


class ChirpCommPolicyTests(unittest.TestCase):
    def _make_agent(self, *, rich_semantic_comm: bool = True) -> ChirpSafeGraphAgent:
        config = {
            "agent": {
                "chirp_safegraph": {
                    "hidden_dim": 32,
                    "hazard_latent_dim": 16,
                    "history_len": 3,
                    "rich_semantic_comm": rich_semantic_comm,
                    "event_triggered_comm": True,
                    "use_relational_attention": False,
                    "send_probability_threshold": 0.6,
                }
            },
            "env": {"flagship": {"ttc_cap_s": 10.0, "packet_age_max_ms": 500.0}},
            "benchmark": {"metrics": {"critical_comm_ttc_s": 2.0, "stale_recovery_age_ms": 250.0}},
        }
        return ChirpSafeGraphAgent(config, device="cpu")

    def _bind_fake_model(
        self,
        agent: ChirpSafeGraphAgent,
        *,
        send_logits: tuple[float, float],
        long_idx: int,
        lat_idx: int,
        rear_end_risk: float,
        lane_change_risk: float,
        predicted_ttc: float,
        uncertainty: float,
        decode_counter: dict[str, int] | None = None,
    ) -> None:
        obs_dim = get_obs_dim()

        def fake_forward(_self, obs, history, include_semantic: bool = False, return_policy_features: bool = False):
            num_agents = obs.shape[0]
            outputs = {
                "longitudinal_logits": torch.full((num_agents, 7), -5.0, dtype=torch.float32),
                "lateral_logits": torch.full((num_agents, 3), -5.0, dtype=torch.float32),
                "send_logits": torch.tensor([list(send_logits)] * num_agents, dtype=torch.float32),
                "values": torch.zeros(num_agents, dtype=torch.float32),
                "hazard_latent": torch.zeros((num_agents, 16), dtype=torch.float32),
                "rear_end_logits": torch.full((num_agents,), rear_end_risk, dtype=torch.float32),
                "rear_end_risk": torch.full((num_agents,), rear_end_risk, dtype=torch.float32),
                "lane_change_logits": torch.full((num_agents,), lane_change_risk, dtype=torch.float32),
                "lane_change_risk": torch.full((num_agents,), lane_change_risk, dtype=torch.float32),
                "predicted_min_ttc_raw": torch.full((num_agents,), predicted_ttc, dtype=torch.float32),
                "predicted_min_ttc_capped": torch.full((num_agents,), predicted_ttc, dtype=torch.float32),
                "risk_uncertainty": torch.full((num_agents,), uncertainty, dtype=torch.float32),
            }
            outputs["longitudinal_logits"][:, long_idx] = 5.0
            outputs["lateral_logits"][:, lat_idx] = 5.0
            if return_policy_features:
                outputs["policy_features"] = torch.zeros((num_agents, 52), dtype=torch.float32)
            if include_semantic:
                outputs.update(fake_decode_semantic(_self, outputs["policy_features"]))
            return outputs

        def fake_decode_semantic(_self, actor_input):
            if decode_counter is not None:
                decode_counter["count"] = decode_counter.get("count", 0) + 1
            num_agents = actor_input.shape[0]
            return {
                "urgency_logits": torch.zeros((num_agents, 4), dtype=torch.float32),
                "confidence_logits": torch.zeros((num_agents, 4), dtype=torch.float32),
                "target_gap_logits": torch.zeros((num_agents, 4), dtype=torch.float32),
                "latent_bucket_logits": torch.zeros((num_agents, 4), dtype=torch.float32),
            }

        agent.model.forward = types.MethodType(fake_forward, agent.model)
        agent.model.decode_semantic = types.MethodType(fake_decode_semantic, agent.model)

    def test_non_critical_state_suppresses_default_send(self) -> None:
        agent = self._make_agent(rich_semantic_comm=True)
        agent.reset_episode(["V4"])
        self._bind_fake_model(
            agent,
            send_logits=(0.0, 4.0),
            long_idx=3,
            lat_idx=0,
            rear_end_risk=0.1,
            lane_change_risk=0.1,
            predicted_ttc=8.0,
            uncertainty=0.1,
        )
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("same_front_ttc_norm")] = 1.0
        obs[feature_index("same_front_gap_norm")] = 1.0
        obs[feature_index("left_front_ttc_norm")] = 1.0
        obs[feature_index("left_rear_ttc_norm")] = 1.0
        obs[feature_index("right_front_ttc_norm")] = 1.0
        obs[feature_index("right_rear_ttc_norm")] = 1.0
        obs[feature_index("left_front_gap_norm")] = 1.0
        obs[feature_index("left_rear_gap_norm")] = 1.0
        obs[feature_index("right_front_gap_norm")] = 1.0
        obs[feature_index("right_rear_gap_norm")] = 1.0
        obs[feature_index("channel_confidence")] = 0.9
        actions, _ = agent.select_actions({"V4": obs}, evaluate=True)
        self.assertEqual(actions["V4"]["comm_action"], 0)

    def test_no_send_fast_path_skips_semantic_decode(self) -> None:
        agent = self._make_agent(rich_semantic_comm=True)
        agent.reset_episode(["V4"])
        decode_counter: dict[str, int] = {}
        self._bind_fake_model(
            agent,
            send_logits=(0.0, 4.0),
            long_idx=3,
            lat_idx=0,
            rear_end_risk=0.1,
            lane_change_risk=0.1,
            predicted_ttc=8.0,
            uncertainty=0.1,
            decode_counter=decode_counter,
        )
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("same_front_ttc_norm")] = 1.0
        obs[feature_index("same_front_gap_norm")] = 1.0
        obs[feature_index("left_front_ttc_norm")] = 1.0
        obs[feature_index("left_rear_ttc_norm")] = 1.0
        obs[feature_index("right_front_ttc_norm")] = 1.0
        obs[feature_index("right_rear_ttc_norm")] = 1.0
        obs[feature_index("left_front_gap_norm")] = 1.0
        obs[feature_index("left_rear_gap_norm")] = 1.0
        obs[feature_index("right_front_gap_norm")] = 1.0
        obs[feature_index("right_rear_gap_norm")] = 1.0
        obs[feature_index("channel_confidence")] = 0.95
        actions, _ = agent.select_actions({"V4": obs}, evaluate=True)
        self.assertEqual(actions["V4"]["comm_action"], 0)
        self.assertEqual(decode_counter.get("count", 0), 0)

    def test_rear_end_hazard_forces_send(self) -> None:
        agent = self._make_agent(rich_semantic_comm=True)
        agent.reset_episode(["V4"])
        self._bind_fake_model(
            agent,
            send_logits=(4.0, 0.0),
            long_idx=0,
            lat_idx=0,
            rear_end_risk=0.9,
            lane_change_risk=0.1,
            predicted_ttc=1.2,
            uncertainty=0.2,
        )
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("same_front_ttc_norm")] = 0.08
        obs[feature_index("two_hop_brake_wave_norm")] = 0.8
        actions, _ = agent.select_actions({"V4": obs}, evaluate=True)
        self.assertEqual(actions["V4"]["comm_action"], 1)
        self.assertEqual(actions["V4"]["semantic_packet"]["hazard_type"], "rear_end")
        self.assertEqual(actions["V4"]["semantic_packet"]["message_class"], "emergency")

    def test_stale_features_alone_do_not_force_send(self) -> None:
        agent = self._make_agent(rich_semantic_comm=True)
        agent.reset_episode(["V4"])
        self._bind_fake_model(
            agent,
            send_logits=(4.0, 0.0),
            long_idx=3,
            lat_idx=0,
            rear_end_risk=0.2,
            lane_change_risk=0.2,
            predicted_ttc=2.2,
            uncertainty=0.2,
        )
        obs = np.zeros(get_obs_dim(), dtype=np.float32)
        obs[feature_index("same_front_ttc_norm")] = 1.0
        obs[feature_index("same_front_gap_norm")] = 1.0
        obs[feature_index("left_front_ttc_norm")] = 1.0
        obs[feature_index("left_rear_ttc_norm")] = 1.0
        obs[feature_index("right_front_ttc_norm")] = 1.0
        obs[feature_index("right_rear_ttc_norm")] = 1.0
        obs[feature_index("left_front_gap_norm")] = 1.0
        obs[feature_index("left_rear_gap_norm")] = 1.0
        obs[feature_index("right_front_gap_norm")] = 1.0
        obs[feature_index("right_rear_gap_norm")] = 1.0
        obs[feature_index("packet_age_norm")] = 0.8
        obs[feature_index("channel_confidence")] = 0.1
        obs[feature_index("packet_success")] = 0.5
        actions, _ = agent.select_actions({"V4": obs}, evaluate=True)
        self.assertEqual(actions["V4"]["comm_action"], 0)


if __name__ == "__main__":
    unittest.main()
