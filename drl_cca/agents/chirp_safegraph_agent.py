"""CHIRP-SafeGraph flagship agent."""

from __future__ import annotations

import copy
import logging
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Iterable, List, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from envs.risk_features import feature_index, get_obs_dim
from models.hazard_intent_predictor import HazardIntentPredictor

logger = logging.getLogger(__name__)

SAME_FRONT_TTC_IDX = feature_index("same_front_ttc_norm")
SAME_FRONT_GAP_IDX = feature_index("same_front_gap_norm")
LEFT_LANE_EXISTS_IDX = feature_index("left_lane_exists")
RIGHT_LANE_EXISTS_IDX = feature_index("right_lane_exists")
LEFT_FRONT_TTC_IDX = feature_index("left_front_ttc_norm")
LEFT_REAR_TTC_IDX = feature_index("left_rear_ttc_norm")
RIGHT_FRONT_TTC_IDX = feature_index("right_front_ttc_norm")
RIGHT_REAR_TTC_IDX = feature_index("right_rear_ttc_norm")
LEFT_FRONT_GAP_IDX = feature_index("left_front_gap_norm")
LEFT_REAR_GAP_IDX = feature_index("left_rear_gap_norm")
RIGHT_FRONT_GAP_IDX = feature_index("right_front_gap_norm")
RIGHT_REAR_GAP_IDX = feature_index("right_rear_gap_norm")
SAME_FRONT_REL_SPEED_IDX = feature_index("same_front_rel_speed_norm")
PACKET_AGE_IDX = feature_index("packet_age_norm")
CHANNEL_CONFIDENCE_IDX = feature_index("channel_confidence")
PACKET_SUCCESS_IDX = feature_index("packet_success")
TWO_HOP_BRAKE_WAVE_IDX = feature_index("two_hop_brake_wave_norm")
ACCEL_VALUES = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)


def _mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    dims = [input_dim, *hidden_dims]
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


@dataclass
class ChirpSafeGraphRolloutEpisode:
    obs: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    rear_end_labels: np.ndarray
    lane_change_labels: np.ndarray
    hazards: np.ndarray
    valid_send_targets: np.ndarray


class ChirpSafeGraphModel(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        hidden_dim: int,
        latent_dim: int,
        history_len: int,
        rich_semantic_comm: bool,
        ttc_cap_s: float,
        use_relational_attention: bool,
        disable_hazard_predictor: bool = False,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.rich_semantic_comm = bool(rich_semantic_comm)
        self.disable_hazard_predictor = bool(disable_hazard_predictor)
        self.encoder = _mlp(obs_dim, [128], hidden_dim)
        self.hazard_predictor = HazardIntentPredictor(
            input_dim=obs_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            history_len=history_len,
            ttc_cap_s=ttc_cap_s,
            use_relational_attention=use_relational_attention,
        )
        actor_input_dim = hidden_dim + latent_dim + 4
        critic_input_dim = hidden_dim * 4 + latent_dim + 4
        self.longitudinal_head = nn.Linear(actor_input_dim, 7)
        self.lateral_head = nn.Linear(actor_input_dim, 3)
        self.send_head = nn.Linear(actor_input_dim, 2)
        self.value_head = _mlp(critic_input_dim, [128], 1)
        self.urgency_head = nn.Linear(actor_input_dim, 4)
        self.confidence_head = nn.Linear(actor_input_dim, 4)
        self.target_gap_head = nn.Linear(actor_input_dim, 4)
        self.latent_bucket_head = nn.Linear(actor_input_dim, 4)

    def decode_semantic(self, actor_input: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "urgency_logits": self.urgency_head(actor_input),
            "confidence_logits": self.confidence_head(actor_input),
            "target_gap_logits": self.target_gap_head(actor_input),
            "latent_bucket_logits": self.latent_bucket_head(actor_input),
        }

    def forward(
        self,
        obs: torch.Tensor,
        history: torch.Tensor,
        *,
        include_semantic: bool = False,
        return_policy_features: bool = False,
    ) -> Dict[str, torch.Tensor]:
        single_step = obs.dim() == 2
        if single_step:
            obs = obs.unsqueeze(0)
            history = history.unsqueeze(0)

        batch_size, num_agents, obs_dim = obs.shape
        encoded = self.encoder(obs.reshape(batch_size * num_agents, obs_dim)).reshape(batch_size, num_agents, self.hidden_dim)
        hazard_outputs = self.hazard_predictor(history)
        hazard_latent = hazard_outputs["hazard_latent"]
        rear_end_risk = hazard_outputs["rear_end_risk"]
        lane_change_risk = hazard_outputs["lane_change_risk"]
        predicted_min_ttc_raw = hazard_outputs["predicted_min_ttc_raw"]
        predicted_min_ttc_capped = hazard_outputs["predicted_min_ttc_capped"]
        risk_uncertainty = hazard_outputs["risk_uncertainty"]
        if self.disable_hazard_predictor:
            hazard_latent = torch.zeros_like(hazard_latent)
            rear_end_risk = torch.zeros_like(rear_end_risk)
            lane_change_risk = torch.zeros_like(lane_change_risk)
            predicted_min_ttc_raw = torch.full_like(predicted_min_ttc_raw, float(self.hazard_predictor.ttc_cap_s))
            predicted_min_ttc_capped = torch.full_like(predicted_min_ttc_capped, float(self.hazard_predictor.ttc_cap_s))
            risk_uncertainty = torch.ones_like(risk_uncertainty)
        scalar_stack = torch.stack(
            [
                rear_end_risk,
                lane_change_risk,
                predicted_min_ttc_capped / max(self.hazard_predictor.ttc_cap_s, 1e-6),
                risk_uncertainty,
            ],
            dim=-1,
        )
        actor_input = torch.cat([encoded, hazard_latent, scalar_stack], dim=-1)
        mean_features = encoded.mean(dim=1, keepdim=True).expand(-1, num_agents, -1)
        max_features = encoded.amax(dim=1, keepdim=True).expand(-1, num_agents, -1)
        std_features = encoded.std(dim=1, unbiased=False, keepdim=True).expand(-1, num_agents, -1)
        critic_input = torch.cat([encoded, mean_features, max_features, std_features, hazard_latent, scalar_stack], dim=-1)

        outputs = {
            "longitudinal_logits": self.longitudinal_head(actor_input),
            "lateral_logits": self.lateral_head(actor_input),
            "send_logits": self.send_head(actor_input),
            "values": self.value_head(critic_input).squeeze(-1),
            "hazard_latent": hazard_latent,
            "rear_end_logits": hazard_outputs["rear_end_logits"],
            "rear_end_risk": rear_end_risk,
            "lane_change_logits": hazard_outputs["lane_change_logits"],
            "lane_change_risk": lane_change_risk,
            "predicted_min_ttc_raw": predicted_min_ttc_raw,
            "predicted_min_ttc_capped": predicted_min_ttc_capped,
            "risk_uncertainty": risk_uncertainty,
        }
        if include_semantic:
            outputs.update(self.decode_semantic(actor_input))
        if return_policy_features:
            outputs["policy_features"] = actor_input
        if single_step:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs


class ChirpSafeGraphAgent:
    def __init__(self, config: dict, device: str | None = None) -> None:
        self.config = config
        safe_cfg = config.get("agent", {}).get("chirp_safegraph", {})
        self.gamma = float(safe_cfg.get("gamma", 0.99))
        self.gae_lambda = float(safe_cfg.get("gae_lambda", 0.95))
        self.clip_ratio = float(safe_cfg.get("clip_ratio", 0.2))
        self.value_coef = float(safe_cfg.get("value_coef", 0.5))
        self.risk_coef = float(safe_cfg.get("risk_coef", 0.4))
        self.ttc_coef = float(safe_cfg.get("ttc_coef", 0.1))
        self.uncertainty_coef = float(safe_cfg.get("uncertainty_coef", 0.05))
        self.disable_comm_aux = bool(safe_cfg.get("disable_comm_aux", False))
        self.disable_hazard_predictor = bool(safe_cfg.get("disable_hazard_predictor", False))
        self.disable_receiver_targeting = bool(safe_cfg.get("disable_receiver_targeting", False))
        self.fixed_heuristic_comm = bool(safe_cfg.get("fixed_heuristic_comm", False))
        self.send_aux_coef = 0.0 if self.disable_comm_aux else float(safe_cfg.get("send_aux_coef", 0.05))
        self.max_grad_norm = float(safe_cfg.get("max_grad_norm", 0.5))
        self.ppo_epochs = int(safe_cfg.get("ppo_epochs", 4))
        self.mini_batch_size = int(safe_cfg.get("mini_batch_size", 256))
        self.entropy_coef_start = float(safe_cfg.get("entropy_coef_start", 0.02))
        self.entropy_coef_end = float(safe_cfg.get("entropy_coef_end", 0.005))
        self.history_len = int(safe_cfg.get("history_len", 6))
        self.obs_dim = int(safe_cfg.get("obs_dim", get_obs_dim()))
        self.hidden_dim = int(safe_cfg.get("hidden_dim", 128))
        self.latent_dim = int(safe_cfg.get("hazard_latent_dim", 64))
        self.rich_semantic_comm = bool(safe_cfg.get("rich_semantic_comm", False))
        self.event_triggered_comm = bool(safe_cfg.get("event_triggered_comm", True))
        self.use_relational_attention = bool(safe_cfg.get("use_relational_attention", True))
        self.ttc_cap_s = float(config.get("env", {}).get("flagship", {}).get("ttc_cap_s", 10.0))
        self.distance_cap_m = float(config.get("normalisation", {}).get("d_max", 200.0))
        self.speed_cap_ms = float(config.get("normalisation", {}).get("v_max", 33.3))
        self.stale_recovery_age_ms = float(config.get("benchmark", {}).get("metrics", {}).get("stale_recovery_age_ms", 250.0))
        self.packet_age_cap_ms = float(config.get("env", {}).get("flagship", {}).get("packet_age_max_ms", 500.0))
        self.critical_comm_ttc_s = float(config.get("benchmark", {}).get("metrics", {}).get("critical_comm_ttc_s", 2.0))
        self.force_send_ttc_s = float(safe_cfg.get("force_send_ttc_s", min(1.8, self.critical_comm_ttc_s)))
        self.force_send_risk_threshold = float(safe_cfg.get("force_send_risk_threshold", 0.65))
        self.force_send_uncertainty = float(safe_cfg.get("force_send_uncertainty", 0.78))
        self.send_probability_threshold = float(safe_cfg.get("send_probability_threshold", 0.62))
        self.stale_send_channel_confidence = float(safe_cfg.get("stale_send_channel_confidence", 0.35))
        self.stale_send_age_norm = float(
            safe_cfg.get(
                "stale_send_age_norm",
                min(max(self.stale_recovery_age_ms / max(self.packet_age_cap_ms, 1.0), 0.0), 1.0),
            )
        )
        recovery_cfg = safe_cfg.get("recovery_aux", {}) if isinstance(safe_cfg.get("recovery_aux", {}), dict) else {}
        self.recovery_aux_enabled = bool(recovery_cfg.get("enabled", False))
        self.recovery_aux_weight = float(recovery_cfg.get("weight", 0.0))
        self.recovery_min_advantage = float(recovery_cfg.get("min_recoverability_advantage", 20.0))
        self.recovery_min_target_front_ttc = float(recovery_cfg.get("min_target_lane_front_ttc", 3.0))
        self.recovery_min_target_rear_ttc = float(recovery_cfg.get("min_target_lane_rear_ttc", 3.5))
        self.recovery_min_target_front_gap = float(recovery_cfg.get("min_target_lane_front_gap", 8.0))
        self.recovery_min_target_rear_gap = float(recovery_cfg.get("min_target_lane_rear_gap", 10.0))
        self.recovery_same_lane_ttc_trigger = float(recovery_cfg.get("same_lane_ttc_trigger", 1.5))
        self.recovery_max_target_rate = float(recovery_cfg.get("max_target_rate", 1.0))
        self.recovery_debug_logging = bool(recovery_cfg.get("debug_logging", False))
        ranker_cfg = safe_cfg.get("recovery_ranker", {}) if isinstance(safe_cfg.get("recovery_ranker", {}), dict) else {}
        self.recovery_ranker_enabled = bool(ranker_cfg.get("enabled", False))
        self.recovery_ranker_low_margin_ttc_trigger = float(ranker_cfg.get("low_margin_ttc_trigger", 1.8))
        self.recovery_ranker_min_advantage = float(
            ranker_cfg.get("min_recoverability_advantage", self.recovery_min_advantage)
        )
        self.recovery_ranker_min_target_front_ttc = float(
            ranker_cfg.get("min_target_front_ttc", self.recovery_min_target_front_ttc)
        )
        self.recovery_ranker_min_target_rear_ttc = float(
            ranker_cfg.get("min_target_rear_ttc", self.recovery_min_target_rear_ttc)
        )
        self.recovery_ranker_min_target_front_gap = float(
            ranker_cfg.get("min_target_front_gap", self.recovery_min_target_front_gap)
        )
        self.recovery_ranker_min_target_rear_gap = float(
            ranker_cfg.get("min_target_rear_gap", self.recovery_min_target_rear_gap)
        )
        horizons = ranker_cfg.get("horizons_s", [0.5, 1.0, 1.5])
        self.recovery_ranker_horizons_s = [
            float(value)
            for value in horizons
            if float(value) > 0.0
        ] or [0.5, 1.0, 1.5]
        self.recovery_ranker_max_activation_rate = float(ranker_cfg.get("max_activation_rate", 0.02))
        self.recovery_ranker_preserve_comm_action = bool(ranker_cfg.get("preserve_comm_action", True))
        self.recovery_ranker_debug_logging = bool(ranker_cfg.get("debug_logging", False))

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model = ChirpSafeGraphModel(
            obs_dim=self.obs_dim,
            hidden_dim=self.hidden_dim,
            latent_dim=self.latent_dim,
            history_len=self.history_len,
            rich_semantic_comm=self.rich_semantic_comm,
            ttc_cap_s=self.ttc_cap_s,
            use_relational_attention=self.use_relational_attention,
            disable_hazard_predictor=self.disable_hazard_predictor,
        ).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(safe_cfg.get("learning_rate", 3e-4)),
        )
        self._history: Dict[str, Deque[np.ndarray]] = {}
        logger.info("Initialized CHIRP-SafeGraph on %s", self.device)

    def reset_episode(self, agent_ids: Iterable[str]) -> None:
        self._history = {str(agent_id): deque(maxlen=self.history_len) for agent_id in agent_ids}

    def entropy_coef(self, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        return self.entropy_coef_start + progress * (self.entropy_coef_end - self.entropy_coef_start)

    def _history_tensor(self, agent_ids: Sequence[str], obs_np: np.ndarray) -> torch.Tensor:
        histories = []
        for idx, agent_id in enumerate(agent_ids):
            history = self._history.setdefault(str(agent_id), deque(maxlen=self.history_len))
            history.append(obs_np[idx].copy())
            if len(history) < self.history_len:
                padded = [history[0]] * (self.history_len - len(history)) + list(history)
            else:
                padded = list(history)
            histories.append(np.stack(padded, axis=0))
        return torch.as_tensor(np.asarray(histories, dtype=np.float32), device=self.device)

    def _recovery_lane_score(self, front_ttc: torch.Tensor, rear_ttc: torch.Tensor, front_gap: torch.Tensor, rear_gap: torch.Tensor) -> torch.Tensor:
        min_ttc = torch.minimum(front_ttc, rear_ttc).clamp(min=0.0, max=self.ttc_cap_s)
        min_gap = torch.minimum(front_gap, rear_gap).clamp(min=0.0, max=self.distance_cap_m)
        return min_ttc * 10.0 + min_gap * 0.5

    def _recovery_targets_from_obs_tensor(self, obs: torch.Tensor) -> Dict[str, torch.Tensor]:
        same_ttc = obs[..., SAME_FRONT_TTC_IDX].clamp(0.0, 1.0) * self.ttc_cap_s
        same_gap = obs[..., SAME_FRONT_GAP_IDX].clamp(0.0, 1.0) * self.distance_cap_m
        same_score = same_ttc.clamp(min=0.0, max=self.ttc_cap_s) * 10.0 + same_gap.clamp(min=0.0, max=self.distance_cap_m) * 0.5
        same_lane_trigger = same_ttc <= self.recovery_same_lane_ttc_trigger

        left_front_ttc = obs[..., LEFT_FRONT_TTC_IDX].clamp(0.0, 1.0) * self.ttc_cap_s
        left_rear_ttc = obs[..., LEFT_REAR_TTC_IDX].clamp(0.0, 1.0) * self.ttc_cap_s
        right_front_ttc = obs[..., RIGHT_FRONT_TTC_IDX].clamp(0.0, 1.0) * self.ttc_cap_s
        right_rear_ttc = obs[..., RIGHT_REAR_TTC_IDX].clamp(0.0, 1.0) * self.ttc_cap_s
        left_front_gap = obs[..., LEFT_FRONT_GAP_IDX].clamp(0.0, 1.0) * self.distance_cap_m
        left_rear_gap = obs[..., LEFT_REAR_GAP_IDX].clamp(0.0, 1.0) * self.distance_cap_m
        right_front_gap = obs[..., RIGHT_FRONT_GAP_IDX].clamp(0.0, 1.0) * self.distance_cap_m
        right_rear_gap = obs[..., RIGHT_REAR_GAP_IDX].clamp(0.0, 1.0) * self.distance_cap_m

        left_score = self._recovery_lane_score(left_front_ttc, left_rear_ttc, left_front_gap, left_rear_gap)
        right_score = self._recovery_lane_score(right_front_ttc, right_rear_ttc, right_front_gap, right_rear_gap)
        left_advantage = left_score - same_score
        right_advantage = right_score - same_score

        left_legal_safe = (
            (obs[..., LEFT_LANE_EXISTS_IDX] >= 0.5)
            & (left_front_ttc >= self.recovery_min_target_front_ttc)
            & (left_rear_ttc >= self.recovery_min_target_rear_ttc)
            & (left_front_gap >= self.recovery_min_target_front_gap)
            & (left_rear_gap >= self.recovery_min_target_rear_gap)
        )
        right_legal_safe = (
            (obs[..., RIGHT_LANE_EXISTS_IDX] >= 0.5)
            & (right_front_ttc >= self.recovery_min_target_front_ttc)
            & (right_rear_ttc >= self.recovery_min_target_rear_ttc)
            & (right_front_gap >= self.recovery_min_target_front_gap)
            & (right_rear_gap >= self.recovery_min_target_rear_gap)
        )
        left_valid = same_lane_trigger & left_legal_safe & (left_advantage >= self.recovery_min_advantage)
        right_valid = same_lane_trigger & right_legal_safe & (right_advantage >= self.recovery_min_advantage)
        choose_right = right_valid & (~left_valid | (right_score >= left_score))
        choose_left = left_valid & ~choose_right

        target_actions = torch.zeros_like(same_ttc, dtype=torch.long)
        target_actions = torch.where(choose_left, torch.ones_like(target_actions), target_actions)
        target_actions = torch.where(choose_right, torch.full_like(target_actions, 2), target_actions)
        target_valid = choose_left | choose_right
        selected_score = torch.where(choose_right, right_score, torch.where(choose_left, left_score, same_score))
        selected_advantage = torch.where(choose_right, right_advantage, torch.where(choose_left, left_advantage, torch.zeros_like(same_score)))
        if 0.0 < self.recovery_max_target_rate < 1.0 and bool(torch.any(target_valid).item()):
            flat_valid = target_valid.reshape(-1)
            flat_advantage = selected_advantage.reshape(-1)
            valid_count = int(torch.sum(flat_valid.to(dtype=torch.int64)).item())
            max_count = max(1, int(np.ceil(float(flat_valid.numel()) * self.recovery_max_target_rate)))
            if valid_count > max_count:
                masked_advantage = torch.where(flat_valid, flat_advantage, torch.full_like(flat_advantage, -1.0e9))
                top_indices = torch.topk(masked_advantage, k=max_count).indices
                capped_valid = torch.zeros_like(flat_valid, dtype=torch.bool)
                capped_valid[top_indices] = True
                target_valid = capped_valid.reshape_as(target_valid)
                target_actions = torch.where(target_valid, target_actions, torch.zeros_like(target_actions))
                selected_score = torch.where(target_valid, selected_score, same_score)
                selected_advantage = torch.where(target_valid, selected_advantage, torch.zeros_like(selected_advantage))

        return {
            "target_actions": target_actions,
            "target_valid": target_valid,
            "selected_advantage": selected_advantage,
            "same_lane_score": same_score,
            "target_lane_score": selected_score,
        }

    def recovery_targets_from_numpy(self, obs_np: np.ndarray) -> Dict[str, np.ndarray]:
        obs_tensor = torch.as_tensor(np.asarray(obs_np, dtype=np.float32), device=self.device)
        with torch.no_grad():
            targets = self._recovery_targets_from_obs_tensor(obs_tensor)
        return {
            "target_actions": targets["target_actions"].detach().cpu().numpy().astype(np.int64),
            "target_valid": targets["target_valid"].detach().cpu().numpy().astype(np.float32),
            "selected_advantage": targets["selected_advantage"].detach().cpu().numpy().astype(np.float32),
            "same_lane_score": targets["same_lane_score"].detach().cpu().numpy().astype(np.float32),
            "target_lane_score": targets["target_lane_score"].detach().cpu().numpy().astype(np.float32),
        }

    def _action_trace_string(self, accel_action: int, lateral_action: int, comm_action: int) -> str:
        return f"accel={int(accel_action)};lateral={int(lateral_action)};comm={int(comm_action)}"

    def _ranker_diagnostics(
        self,
        *,
        raw_action: tuple[int, int, int],
        selected_action: tuple[int, int, int],
        activated: bool,
        reason: str,
        best_candidate: str,
        raw_score: float,
        selected_score: float,
        advantage: float,
        components: dict[str, float] | None = None,
    ) -> dict:
        components = components or {}
        return {
            "ranker_activated": int(bool(activated)),
            "activated": int(bool(activated)),
            "ranker_reason": reason,
            "reason": reason,
            "ranker_raw_policy_action": self._action_trace_string(*raw_action),
            "raw_policy_action": self._action_trace_string(*raw_action),
            "ranker_selected_action": self._action_trace_string(*selected_action),
            "selected_action": self._action_trace_string(*selected_action),
            "ranker_best_candidate": best_candidate,
            "best_candidate": best_candidate,
            "ranker_raw_final_score": float(raw_score),
            "ranker_selected_final_score": float(selected_score),
            "ranker_advantage": float(advantage),
            "ranker_ttc_score": float(components.get("ttc_score", 0.0)),
            "ranker_gap_score": float(components.get("gap_score", 0.0)),
            "ranker_front_gap_penalty": float(components.get("front_gap_penalty", 0.0)),
            "ranker_rear_gap_penalty": float(components.get("rear_gap_penalty", 0.0)),
            "ranker_legality_penalty": float(components.get("legality_penalty", 0.0)),
            "ranker_collision_penalty": float(components.get("collision_penalty", 0.0)),
            "ranker_near_collision_penalty": float(components.get("near_collision_penalty", 0.0)),
            "ranker_policy_deviation_penalty": float(components.get("policy_deviation_penalty", 0.0)),
            "ranker_selected_left": int(int(selected_action[1]) == 1),
            "ranker_selected_right": int(int(selected_action[1]) == 2),
            "ranker_raw_to_selected_mismatch": int(tuple(raw_action) != tuple(selected_action)),
            "raw_to_selected_mismatch": int(tuple(raw_action) != tuple(selected_action)),
            "ranker_max_activation_rate": float(self.recovery_ranker_max_activation_rate),
            "ranker_needs_review": 0,
        }

    def _same_lane_ranker_geometry(self, obs_row: np.ndarray, accel_action: int) -> tuple[float, float]:
        same_ttc = float(np.clip(obs_row[SAME_FRONT_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s
        same_gap = float(np.clip(obs_row[SAME_FRONT_GAP_IDX], 0.0, 1.0)) * self.distance_cap_m
        if same_ttc > 1.0e-6 and same_ttc < self.ttc_cap_s:
            rel_speed = same_gap / same_ttc
        else:
            rel_speed_norm = float(np.clip(obs_row[SAME_FRONT_REL_SPEED_IDX], 0.0, 1.0))
            rel_speed = rel_speed_norm * 2.0 * self.speed_cap_ms - self.speed_cap_ms
        rel_speed = max(float(rel_speed), 0.0)
        accel = float(ACCEL_VALUES[int(np.clip(accel_action, 0, len(ACCEL_VALUES) - 1))])
        min_gap = same_gap
        min_ttc = same_ttc
        for horizon_s in self.recovery_ranker_horizons_s:
            horizon = float(horizon_s)
            projected_gap = same_gap - rel_speed * horizon - 0.5 * accel * horizon * horizon
            projected_rel_speed = rel_speed + accel * horizon
            min_gap = min(min_gap, projected_gap)
            if projected_rel_speed > 1.0e-6:
                min_ttc = min(min_ttc, projected_gap / projected_rel_speed)
            elif projected_gap > 0.0:
                min_ttc = min_ttc if np.isfinite(min_ttc) else self.ttc_cap_s
        return float(min_ttc), float(min_gap)

    def _ranker_target_geometry(self, obs_row: np.ndarray, lateral_action: int) -> dict[str, float | bool]:
        if int(lateral_action) == 1:
            return {
                "exists": bool(float(obs_row[LEFT_LANE_EXISTS_IDX]) >= 0.5),
                "front_ttc": float(np.clip(obs_row[LEFT_FRONT_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s,
                "rear_ttc": float(np.clip(obs_row[LEFT_REAR_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s,
                "front_gap": float(np.clip(obs_row[LEFT_FRONT_GAP_IDX], 0.0, 1.0)) * self.distance_cap_m,
                "rear_gap": float(np.clip(obs_row[LEFT_REAR_GAP_IDX], 0.0, 1.0)) * self.distance_cap_m,
            }
        if int(lateral_action) == 2:
            return {
                "exists": bool(float(obs_row[RIGHT_LANE_EXISTS_IDX]) >= 0.5),
                "front_ttc": float(np.clip(obs_row[RIGHT_FRONT_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s,
                "rear_ttc": float(np.clip(obs_row[RIGHT_REAR_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s,
                "front_gap": float(np.clip(obs_row[RIGHT_FRONT_GAP_IDX], 0.0, 1.0)) * self.distance_cap_m,
                "rear_gap": float(np.clip(obs_row[RIGHT_REAR_GAP_IDX], 0.0, 1.0)) * self.distance_cap_m,
            }
        same_ttc, same_gap = self._same_lane_ranker_geometry(obs_row, 3)
        return {
            "exists": True,
            "front_ttc": same_ttc,
            "rear_ttc": self.ttc_cap_s,
            "front_gap": same_gap,
            "rear_gap": self.distance_cap_m,
        }

    def _score_ranker_candidate(
        self,
        *,
        obs_row: np.ndarray,
        name: str,
        action: tuple[int, int, int],
        raw_action: tuple[int, int, int],
    ) -> dict:
        accel_action, lateral_action, _comm_action = action
        if int(lateral_action) == 0:
            min_ttc, min_gap = self._same_lane_ranker_geometry(obs_row, accel_action)
            front_gap = min_gap
            rear_gap = self.distance_cap_m
            legal = True
            selectable = True
            exists = True
        else:
            geometry = self._ranker_target_geometry(obs_row, lateral_action)
            exists = bool(geometry["exists"])
            front_ttc = float(geometry["front_ttc"])
            rear_ttc = float(geometry["rear_ttc"])
            front_gap = float(geometry["front_gap"])
            rear_gap = float(geometry["rear_gap"])
            legal = bool(
                exists
                and front_ttc >= self.recovery_ranker_min_target_front_ttc
                and rear_ttc >= self.recovery_ranker_min_target_rear_ttc
                and front_gap >= self.recovery_ranker_min_target_front_gap
                and rear_gap >= self.recovery_ranker_min_target_rear_gap
            )
            selectable = bool(legal and name.startswith("legal_lane_change"))
            min_ttc = min(front_ttc, rear_ttc)
            min_gap = min(front_gap, rear_gap)

        ttc_score = min(max(float(min_ttc), 0.0), self.ttc_cap_s) * 10.0
        gap_score = min(max(float(min_gap), -20.0), self.distance_cap_m) * 0.5
        front_gap_penalty = max(0.0, self.recovery_ranker_min_target_front_gap - float(front_gap)) * 5.0
        rear_gap_penalty = max(0.0, self.recovery_ranker_min_target_rear_gap - float(rear_gap)) * 5.0
        legality_penalty = 0.0 if legal else 160.0 if not exists else 120.0
        collision_penalty = 1000.0 if float(min_gap) <= 0.0 else 0.0
        near_collision_penalty = 200.0 if float(min_ttc) < 1.0 and collision_penalty == 0.0 else 0.0
        ttc_violation_penalty = 50.0 if float(min_ttc) < 2.0 and collision_penalty == 0.0 else 0.0
        policy_deviation_penalty = (
            abs(float(accel_action) - float(raw_action[0])) * 0.25
            + (2.0 if int(lateral_action) != int(raw_action[1]) else 0.0)
        )
        final_score = (
            ttc_score
            + gap_score
            - front_gap_penalty
            - rear_gap_penalty
            - legality_penalty
            - collision_penalty
            - near_collision_penalty
            - ttc_violation_penalty
            - policy_deviation_penalty
        )
        return {
            "name": name,
            "action": action,
            "score": float(final_score),
            "selectable": bool(selectable),
            "legal": bool(legal),
            "components": {
                "ttc_score": float(ttc_score),
                "gap_score": float(gap_score),
                "front_gap_penalty": float(front_gap_penalty),
                "rear_gap_penalty": float(rear_gap_penalty),
                "legality_penalty": float(legality_penalty),
                "collision_penalty": float(collision_penalty),
                "near_collision_penalty": float(near_collision_penalty),
                "policy_deviation_penalty": float(policy_deviation_penalty),
            },
        }

    def _rank_recovery_action(
        self,
        *,
        obs_row: np.ndarray,
        raw_action: tuple[int, int, int],
    ) -> tuple[tuple[int, int, int], dict]:
        raw_accel, raw_lateral, raw_comm = raw_action
        if not self.recovery_ranker_enabled:
            diagnostics = self._ranker_diagnostics(
                raw_action=raw_action,
                selected_action=raw_action,
                activated=False,
                reason="disabled",
                best_candidate="raw_policy_action",
                raw_score=0.0,
                selected_score=0.0,
                advantage=0.0,
            )
            return raw_action, diagnostics

        same_ttc = float(np.clip(obs_row[SAME_FRONT_TTC_IDX], 0.0, 1.0)) * self.ttc_cap_s
        if same_ttc > self.recovery_ranker_low_margin_ttc_trigger:
            raw_candidate = self._score_ranker_candidate(
                obs_row=obs_row,
                name="raw_policy_action",
                action=raw_action,
                raw_action=raw_action,
            )
            diagnostics = self._ranker_diagnostics(
                raw_action=raw_action,
                selected_action=raw_action,
                activated=False,
                reason="same_lane_safe",
                best_candidate="raw_policy_action",
                raw_score=float(raw_candidate["score"]),
                selected_score=float(raw_candidate["score"]),
                advantage=0.0,
                components=raw_candidate["components"],
            )
            return raw_action, diagnostics

        comm_action = raw_comm if self.recovery_ranker_preserve_comm_action else 0
        candidate_specs = [
            ("raw_policy_action", raw_action),
            ("maintain_lane_keep", (3, 0, comm_action)),
            ("soft_brake_lane_keep", (1, 0, comm_action)),
            ("hard_brake_lane_keep", (0, 0, comm_action)),
            ("legal_lane_change_left", (3, 1, comm_action)),
            ("legal_lane_change_right", (3, 2, comm_action)),
        ]
        candidates = [
            self._score_ranker_candidate(obs_row=obs_row, name=name, action=action, raw_action=raw_action)
            for name, action in candidate_specs
        ]
        raw_candidate = candidates[0]
        lateral_candidates = [
            candidate
            for candidate in candidates
            if bool(candidate["selectable"]) and int(candidate["action"][1]) != 0
        ]
        if not lateral_candidates:
            diagnostics = self._ranker_diagnostics(
                raw_action=raw_action,
                selected_action=raw_action,
                activated=False,
                reason="no_valid_recovery_candidate",
                best_candidate="raw_policy_action",
                raw_score=float(raw_candidate["score"]),
                selected_score=float(raw_candidate["score"]),
                advantage=0.0,
                components=raw_candidate["components"],
            )
            return raw_action, diagnostics

        best_candidate = max(
            lateral_candidates,
            key=lambda candidate: (float(candidate["score"]), -int(candidate["action"][1] != raw_lateral)),
        )
        advantage = float(best_candidate["score"]) - float(raw_candidate["score"])
        if tuple(best_candidate["action"]) == tuple(raw_action):
            diagnostics = self._ranker_diagnostics(
                raw_action=raw_action,
                selected_action=raw_action,
                activated=False,
                reason="raw_policy_best",
                best_candidate=str(best_candidate["name"]),
                raw_score=float(raw_candidate["score"]),
                selected_score=float(raw_candidate["score"]),
                advantage=advantage,
                components=raw_candidate["components"],
            )
            return raw_action, diagnostics
        if advantage <= self.recovery_ranker_min_advantage:
            diagnostics = self._ranker_diagnostics(
                raw_action=raw_action,
                selected_action=raw_action,
                activated=False,
                reason="advantage_below_threshold",
                best_candidate=str(best_candidate["name"]),
                raw_score=float(raw_candidate["score"]),
                selected_score=float(raw_candidate["score"]),
                advantage=advantage,
                components=raw_candidate["components"],
            )
            return raw_action, diagnostics

        selected_action = tuple(int(value) for value in best_candidate["action"])
        diagnostics = self._ranker_diagnostics(
            raw_action=raw_action,
            selected_action=selected_action,
            activated=True,
            reason="selected_recovery_candidate",
            best_candidate=str(best_candidate["name"]),
            raw_score=float(raw_candidate["score"]),
            selected_score=float(best_candidate["score"]),
            advantage=advantage,
            components=best_candidate["components"],
        )
        return selected_action, diagnostics

    def _apply_recovery_ranker(
        self,
        *,
        obs_np: np.ndarray,
        long_action: torch.Tensor,
        lat_action: torch.Tensor,
        send_action: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict], np.ndarray]:
        selected_long = long_action.clone()
        selected_lat = lat_action.clone()
        raw_actions = []
        diagnostics: list[dict] = []
        for idx in range(obs_np.shape[0]):
            raw_action = (
                int(long_action[idx].item()),
                int(lat_action[idx].item()),
                int(send_action[idx].item()),
            )
            raw_actions.append(raw_action)
            selected_action, ranker_diag = self._rank_recovery_action(obs_row=obs_np[idx], raw_action=raw_action)
            selected_long[idx] = int(selected_action[0])
            selected_lat[idx] = int(selected_action[1])
            diagnostics.append(ranker_diag)
        return selected_long, selected_lat, diagnostics, np.asarray(raw_actions, dtype=np.int64)

    def _packet_from_outputs(
        self,
        outputs: Dict[str, torch.Tensor],
        idx: int,
        send_flag: int,
        *,
        long_action: int,
        lateral_action: int,
        obs_row: np.ndarray,
        semantic_outputs: Dict[str, torch.Tensor] | None = None,
    ) -> dict:
        predicted_ttc = float(outputs["predicted_min_ttc_capped"][idx].item())
        uncertainty = float(outputs["risk_uncertainty"][idx].item())
        rear_end_risk = float(outputs["rear_end_risk"][idx].item())
        lane_change_risk = float(outputs["lane_change_risk"][idx].item())
        merge_ttc_norm = float(
            min(
                obs_row[LEFT_FRONT_TTC_IDX],
                obs_row[LEFT_REAR_TTC_IDX],
                obs_row[RIGHT_FRONT_TTC_IDX],
                obs_row[RIGHT_REAR_TTC_IDX],
            )
        )
        merge_gap_norm = float(
            min(
                obs_row[LEFT_FRONT_GAP_IDX],
                obs_row[LEFT_REAR_GAP_IDX],
                obs_row[RIGHT_FRONT_GAP_IDX],
                obs_row[RIGHT_REAR_GAP_IDX],
            )
        )
        packet_age_norm = float(obs_row[PACKET_AGE_IDX])
        merge_intent = int(lateral_action) != 0
        critical_ttc_norm = self.critical_comm_ttc_s / max(self.ttc_cap_s, 1e-6)
        rear_critical = (
            (
                float(obs_row[SAME_FRONT_TTC_IDX]) <= critical_ttc_norm
                and (
                    float(obs_row[SAME_FRONT_GAP_IDX]) <= 0.18
                    or float(obs_row[TWO_HOP_BRAKE_WAVE_IDX]) >= 0.35
                    or rear_end_risk >= 0.45
                )
            )
            or (predicted_ttc <= self.force_send_ttc_s and rear_end_risk >= self.force_send_risk_threshold)
            or float(obs_row[TWO_HOP_BRAKE_WAVE_IDX]) >= 0.6
        )
        merge_critical = (merge_intent or lane_change_risk >= 0.45) and (
            lane_change_risk >= self.force_send_risk_threshold
            or merge_ttc_norm < critical_ttc_norm
            or merge_gap_norm <= 0.18
        )
        if rear_critical:
            hazard_type = "rear_end"
            message_class = "emergency" if predicted_ttc <= self.force_send_ttc_s else "hazard"
        elif merge_critical:
            hazard_type = "merge"
            message_class = "hazard"
        else:
            hazard_type = "status"
            message_class = "status"

        if not self.rich_semantic_comm or int(send_flag) == 0:
            return {
                "send": int(send_flag),
                "message_class": "binary_ping" if int(send_flag) == 0 else message_class,
                "hazard_type": "none" if int(send_flag) == 0 else hazard_type,
                "urgency_bucket": int(np.clip(round((1.0 - min(predicted_ttc / max(self.ttc_cap_s, 1e-6), 1.0)) * 3.0), 0, 3)),
                "confidence_bucket": int(np.clip(round((1.0 - uncertainty) * 3.0), 0, 3)),
                "target_lane_gap_summary": int(np.clip(round((1.0 - merge_ttc_norm) * 3.0), 0, 3)) if merge_intent else 0,
                "latent_bucket": int(np.clip(round(max(rear_end_risk, lane_change_risk) * 3.0), 0, 3)),
            }

        if semantic_outputs is None:
            raise ValueError("semantic_outputs must be provided for rich semantic communication")
        urgency_bucket = int(torch.argmax(semantic_outputs["urgency_logits"][idx]).item())
        confidence_bucket = int(torch.argmax(semantic_outputs["confidence_logits"][idx]).item())
        target_gap_bucket = int(torch.argmax(semantic_outputs["target_gap_logits"][idx]).item())
        latent_bucket = int(torch.argmax(semantic_outputs["latent_bucket_logits"][idx]).item())
        return {
            "send": int(send_flag),
            "message_class": message_class,
            "hazard_type": hazard_type,
            "urgency_bucket": urgency_bucket,
            "confidence_bucket": confidence_bucket,
            "target_lane_gap_summary": target_gap_bucket,
            "latent_bucket": latent_bucket,
        }

    def select_actions(self, obs_dict: Dict[str, np.ndarray], evaluate: bool = False):
        agent_ids = sorted(obs_dict.keys())
        obs_np = np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)
        obs_tensor = torch.as_tensor(obs_np, device=self.device)
        history_tensor = self._history_tensor(agent_ids, obs_np)

        with torch.no_grad():
            outputs = self.model(obs_tensor, history_tensor, return_policy_features=self.rich_semantic_comm)

        long_dist = Categorical(logits=outputs["longitudinal_logits"])
        lat_dist = Categorical(logits=outputs["lateral_logits"])
        send_dist = Categorical(logits=outputs["send_logits"])
        send_probs = torch.softmax(outputs["send_logits"], dim=-1)[..., 1]

        if evaluate:
            long_action = torch.argmax(outputs["longitudinal_logits"], dim=-1)
            lat_action = torch.argmax(outputs["lateral_logits"], dim=-1)
            send_action = torch.argmax(outputs["send_logits"], dim=-1)
        else:
            long_action = long_dist.sample()
            lat_action = lat_dist.sample()
            send_action = send_dist.sample()

        semantic_outputs = None
        packet_actions = []
        for idx, _agent_id in enumerate(agent_ids):
            predicted_ttc = float(outputs["predicted_min_ttc_capped"][idx].item())
            uncertainty = float(outputs["risk_uncertainty"][idx].item())
            rear_end_risk = float(outputs["rear_end_risk"][idx].item())
            lane_change_risk = float(outputs["lane_change_risk"][idx].item())
            packet_age_norm = float(obs_np[idx, PACKET_AGE_IDX])
            channel_confidence = float(obs_np[idx, CHANNEL_CONFIDENCE_IDX])
            packet_success = float(obs_np[idx, PACKET_SUCCESS_IDX])
            merge_ttc_norm = float(
                min(
                    obs_np[idx, LEFT_FRONT_TTC_IDX],
                    obs_np[idx, LEFT_REAR_TTC_IDX],
                    obs_np[idx, RIGHT_FRONT_TTC_IDX],
                    obs_np[idx, RIGHT_REAR_TTC_IDX],
                )
            )
            merge_gap_norm = float(
                min(
                    obs_np[idx, LEFT_FRONT_GAP_IDX],
                    obs_np[idx, LEFT_REAR_GAP_IDX],
                    obs_np[idx, RIGHT_FRONT_GAP_IDX],
                    obs_np[idx, RIGHT_REAR_GAP_IDX],
                )
            )
            merge_intent = int(lat_action[idx].item()) != 0
            critical_ttc_norm = self.critical_comm_ttc_s / max(self.ttc_cap_s, 1e-6)
            rear_critical = (
                (
                    float(obs_np[idx, SAME_FRONT_TTC_IDX]) <= critical_ttc_norm
                    and (
                        float(obs_np[idx, SAME_FRONT_GAP_IDX]) <= 0.18
                        or float(obs_np[idx, TWO_HOP_BRAKE_WAVE_IDX]) >= 0.35
                        or rear_end_risk >= 0.45
                    )
                )
                or (predicted_ttc <= self.force_send_ttc_s and rear_end_risk >= self.force_send_risk_threshold)
                or float(obs_np[idx, TWO_HOP_BRAKE_WAVE_IDX]) >= 0.6
            )
            lane_critical = (merge_intent or lane_change_risk >= 0.45) and (
                lane_change_risk >= self.force_send_risk_threshold
                or merge_ttc_norm < critical_ttc_norm
                or merge_gap_norm <= 0.18
            )
            observed_criticalish = (
                float(obs_np[idx, SAME_FRONT_TTC_IDX]) <= max(critical_ttc_norm * 1.1, 0.25)
                or merge_ttc_norm <= max(critical_ttc_norm * 1.1, 0.25)
                or float(obs_np[idx, SAME_FRONT_GAP_IDX]) <= 0.22
                or merge_gap_norm <= 0.2
                or float(obs_np[idx, TWO_HOP_BRAKE_WAVE_IDX]) >= 0.25
            )
            uncertainty_trigger = (
                uncertainty >= self.force_send_uncertainty
                and predicted_ttc <= (self.critical_comm_ttc_s + 0.5)
                and observed_criticalish
            )
            if self.event_triggered_comm:
                if self.fixed_heuristic_comm:
                    send_action[idx] = int(rear_critical or lane_critical or observed_criticalish)
                elif rear_critical or lane_critical:
                    send_action[idx] = 1
                elif uncertainty_trigger and float(send_probs[idx].item()) >= self.send_probability_threshold:
                    send_action[idx] = 1
                else:
                    send_action[idx] = 0
            elif self.fixed_heuristic_comm:
                send_action[idx] = int(observed_criticalish)
            elif float(send_probs[idx].item()) < self.send_probability_threshold or not observed_criticalish:
                send_action[idx] = 0

        long_action, lat_action, ranker_diagnostics, raw_policy_actions = self._apply_recovery_ranker(
            obs_np=obs_np,
            long_action=long_action,
            lat_action=lat_action,
            send_action=send_action,
        )

        if self.rich_semantic_comm and int(torch.sum(send_action).item()) > 0:
            semantic_outputs = self.model.decode_semantic(outputs["policy_features"])

        for idx, _agent_id in enumerate(agent_ids):
            packet = self._packet_from_outputs(
                outputs,
                idx,
                int(send_action[idx].item()),
                long_action=int(long_action[idx].item()),
                lateral_action=int(lat_action[idx].item()),
                obs_row=obs_np[idx],
                semantic_outputs=semantic_outputs,
            )
            packet_actions.append(packet)

        log_probs = long_dist.log_prob(long_action) + lat_dist.log_prob(lat_action) + send_dist.log_prob(send_action)
        actions = {
            agent_id: {
                "accel_idx": int(long_action[idx].item()),
                "lateral_action": int(lat_action[idx].item()),
                "comm_action": int(send_action[idx].item()),
                "semantic_packet": packet_actions[idx],
            }
            for idx, agent_id in enumerate(agent_ids)
        }
        metadata = {
            "agent_ids": np.asarray(agent_ids, dtype=object),
            "log_probs": log_probs.detach().cpu().numpy().astype(np.float32),
            "values": outputs["values"].detach().cpu().numpy().astype(np.float32),
            "rear_end_risk": outputs["rear_end_risk"].detach().cpu().numpy().astype(np.float32),
            "lane_change_risk": outputs["lane_change_risk"].detach().cpu().numpy().astype(np.float32),
            "hazards": torch.maximum(outputs["rear_end_risk"], outputs["lane_change_risk"]).detach().cpu().numpy().astype(np.float32),
            "predicted_min_ttc_raw": outputs["predicted_min_ttc_raw"].detach().cpu().numpy().astype(np.float32),
            "predicted_min_ttc_capped": outputs["predicted_min_ttc_capped"].detach().cpu().numpy().astype(np.float32),
            "risk_uncertainty": outputs["risk_uncertainty"].detach().cpu().numpy().astype(np.float32),
            "semantic_packets": packet_actions,
            "raw_policy_actions": raw_policy_actions,
            "recovery_ranker": ranker_diagnostics,
        }
        return actions, metadata

    def _build_history_batch(self, obs: np.ndarray) -> np.ndarray:
        time_steps, num_agents, obs_dim = obs.shape
        history = np.zeros((time_steps, num_agents, self.history_len, obs_dim), dtype=np.float32)
        for step_idx in range(time_steps):
            start = max(0, step_idx - self.history_len + 1)
            window = obs[start:step_idx + 1]
            pad_len = self.history_len - window.shape[0]
            if pad_len > 0:
                first_frame = np.repeat(window[0:1], pad_len, axis=0)
                history[step_idx, :, :pad_len, :] = np.transpose(first_frame, (1, 0, 2))
                history[step_idx, :, pad_len:, :] = np.transpose(window, (1, 0, 2))
            else:
                history[step_idx] = np.transpose(window[-self.history_len :], (1, 0, 2))
        return history

    def update(self, episodes: Iterable[ChirpSafeGraphRolloutEpisode], progress: float) -> Dict[str, float]:
        flat_obs: List[np.ndarray] = []
        flat_histories: List[np.ndarray] = []
        flat_actions: List[np.ndarray] = []
        flat_old_log_probs: List[np.ndarray] = []
        flat_advantages: List[np.ndarray] = []
        flat_returns: List[np.ndarray] = []
        flat_rear_end_labels: List[np.ndarray] = []
        flat_lane_change_labels: List[np.ndarray] = []
        flat_valid_send_targets: List[np.ndarray] = []

        for episode in episodes:
            obs_tensor = torch.as_tensor(episode.obs, dtype=torch.float32, device=self.device)
            history_tensor = torch.as_tensor(self._build_history_batch(episode.obs), dtype=torch.float32, device=self.device)
            rewards = torch.as_tensor(episode.rewards, dtype=torch.float32, device=self.device)
            dones = torch.as_tensor(episode.dones, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                values = self.model(obs_tensor, history_tensor)["values"]

            advantages = torch.zeros_like(rewards, device=self.device)
            returns = torch.zeros_like(rewards, device=self.device)
            next_advantage = torch.zeros(rewards.shape[1], device=self.device)
            next_value = torch.zeros(rewards.shape[1], device=self.device)

            for step_idx in range(rewards.shape[0] - 1, -1, -1):
                mask = 1.0 - dones[step_idx]
                delta = rewards[step_idx] + self.gamma * next_value * mask - values[step_idx]
                next_advantage = delta + self.gamma * self.gae_lambda * mask * next_advantage
                advantages[step_idx] = next_advantage
                returns[step_idx] = advantages[step_idx] + values[step_idx]
                next_value = values[step_idx]

            flat_obs.append(episode.obs)
            flat_histories.append(self._build_history_batch(episode.obs))
            flat_actions.append(episode.actions)
            flat_old_log_probs.append(episode.log_probs)
            flat_advantages.append(advantages.detach().cpu().numpy())
            flat_returns.append(returns.detach().cpu().numpy())
            flat_rear_end_labels.append(episode.rear_end_labels)
            flat_lane_change_labels.append(episode.lane_change_labels)
            flat_valid_send_targets.append(episode.valid_send_targets)

        obs_tensor = torch.as_tensor(np.concatenate(flat_obs, axis=0), dtype=torch.float32, device=self.device)
        history_tensor = torch.as_tensor(np.concatenate(flat_histories, axis=0), dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(np.concatenate(flat_actions, axis=0), dtype=torch.int64, device=self.device)
        old_log_probs_tensor = torch.as_tensor(np.concatenate(flat_old_log_probs, axis=0), dtype=torch.float32, device=self.device)
        advantages_tensor = torch.as_tensor(np.concatenate(flat_advantages, axis=0), dtype=torch.float32, device=self.device)
        returns_tensor = torch.as_tensor(np.concatenate(flat_returns, axis=0), dtype=torch.float32, device=self.device)
        rear_end_labels = torch.as_tensor(np.concatenate(flat_rear_end_labels, axis=0), dtype=torch.float32, device=self.device)
        lane_change_labels = torch.as_tensor(np.concatenate(flat_lane_change_labels, axis=0), dtype=torch.float32, device=self.device)
        valid_send_targets = torch.as_tensor(
            np.concatenate(flat_valid_send_targets, axis=0),
            dtype=torch.float32,
            device=self.device,
        )

        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std(unbiased=False) + 1e-8)
        entropy_coef = self.entropy_coef(progress)
        bce_loss = nn.BCEWithLogitsLoss()
        mse_loss = nn.MSELoss()
        num_samples = obs_tensor.shape[0]
        indices = np.arange(num_samples)
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "risk_loss": 0.0,
            "ttc_loss": 0.0,
            "send_aux_loss": 0.0,
            "recovery_aux_loss": 0.0,
            "recovery_target_rate": 0.0,
            "recovery_target_action_rate": 0.0,
            "recovery_target_valid_count": 0.0,
        }
        updates = 0

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, self.mini_batch_size):
                batch_idx = indices[start:start + self.mini_batch_size]
                outputs = self.model(obs_tensor[batch_idx], history_tensor[batch_idx])
                long_dist = Categorical(logits=outputs["longitudinal_logits"])
                lat_dist = Categorical(logits=outputs["lateral_logits"])
                send_dist = Categorical(logits=outputs["send_logits"])

                long_actions = actions_tensor[batch_idx, :, 0]
                lat_actions = actions_tensor[batch_idx, :, 1]
                send_actions = actions_tensor[batch_idx, :, 2]
                new_log_probs = long_dist.log_prob(long_actions) + lat_dist.log_prob(lat_actions) + send_dist.log_prob(send_actions)
                entropy = long_dist.entropy() + lat_dist.entropy() + send_dist.entropy()

                ratio = torch.exp(new_log_probs - old_log_probs_tensor[batch_idx])
                unclipped = ratio * advantages_tensor[batch_idx]
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_tensor[batch_idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(outputs["values"], returns_tensor[batch_idx])
                risk_loss = (
                    bce_loss(outputs["rear_end_logits"], rear_end_labels[batch_idx])
                    + bce_loss(outputs["lane_change_logits"], lane_change_labels[batch_idx])
                )
                send_valid_logits = outputs["send_logits"][..., 1] - outputs["send_logits"][..., 0]
                send_aux_loss = bce_loss(send_valid_logits, valid_send_targets[batch_idx])
                target_ttc = torch.where(
                    rear_end_labels[batch_idx] > lane_change_labels[batch_idx],
                    torch.full_like(outputs["predicted_min_ttc_capped"], 1.5),
                    torch.full_like(outputs["predicted_min_ttc_capped"], 3.5),
                )
                ttc_loss = mse_loss(outputs["predicted_min_ttc_capped"], target_ttc)
                if self.disable_hazard_predictor:
                    risk_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                    ttc_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                if self.disable_comm_aux:
                    send_aux_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                recovery_aux_loss = torch.zeros((), dtype=torch.float32, device=self.device)
                recovery_target_rate = torch.zeros((), dtype=torch.float32, device=self.device)
                recovery_target_action_rate = torch.zeros((), dtype=torch.float32, device=self.device)
                recovery_target_valid_count = torch.zeros((), dtype=torch.float32, device=self.device)
                if self.recovery_aux_enabled:
                    recovery_targets = self._recovery_targets_from_obs_tensor(obs_tensor[batch_idx])
                    recovery_valid = recovery_targets["target_valid"]
                    recovery_target_actions = recovery_targets["target_actions"]
                    recovery_valid_float = recovery_valid.to(dtype=torch.float32)
                    recovery_target_valid_count = recovery_valid_float.sum()
                    sample_count = max(int(recovery_valid.numel()), 1)
                    recovery_target_rate = recovery_target_valid_count / float(sample_count)
                    if float(recovery_target_valid_count.item()) > 0.0:
                        lateral_ce = nn.functional.cross_entropy(
                            outputs["lateral_logits"].reshape(-1, 3),
                            recovery_target_actions.reshape(-1),
                            reduction="none",
                        ).reshape_as(recovery_valid_float)
                        recovery_aux_loss = (lateral_ce * recovery_valid_float).sum() / recovery_target_valid_count
                        recovery_target_action_rate = (
                            ((recovery_target_actions != 0) & recovery_valid).to(dtype=torch.float32).sum()
                            / recovery_target_valid_count
                        )
                uncertainty_reg = outputs["risk_uncertainty"].mean()
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - entropy_coef * entropy.mean()
                    + self.risk_coef * risk_loss
                    + self.ttc_coef * ttc_loss
                    + self.uncertainty_coef * uncertainty_reg
                    + self.send_aux_coef * send_aux_loss
                    + self.recovery_aux_weight * recovery_aux_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.mean().item())
                metrics["risk_loss"] += float(risk_loss.item())
                metrics["ttc_loss"] += float(ttc_loss.item())
                metrics["send_aux_loss"] += float(send_aux_loss.item())
                metrics["recovery_aux_loss"] += float(recovery_aux_loss.item())
                metrics["recovery_target_rate"] += float(recovery_target_rate.item())
                metrics["recovery_target_action_rate"] += float(recovery_target_action_rate.item())
                metrics["recovery_target_valid_count"] += float(recovery_target_valid_count.item())
                updates += 1

        if updates > 0:
            for key in metrics:
                metrics[key] /= updates
        metrics["entropy_coef"] = entropy_coef
        return metrics

    def state_dict(self) -> Dict[str, object]:
        return {"model": copy.deepcopy(self.model.state_dict()), "optimizer": copy.deepcopy(self.optimizer.state_dict())}

    def load_state_dict(self, state: Dict[str, object], strict: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=strict)
        optimizer_state = state.get("optimizer")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

    def save_checkpoint(self, path: str) -> None:
        torch.save({"model_state_dict": self.model.state_dict(), "optimizer_state_dict": self.optimizer.state_dict()}, path)

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.model.to(self.device)
