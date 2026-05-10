"""Flagship safe MAPPO agent with explicit lateral and communication heads."""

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

from envs.risk_features import get_obs_dim
from models.risk_gru import RiskGRU

logger = logging.getLogger(__name__)


def _mlp(input_dim: int, hidden_dims: Sequence[int], output_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    dims = [input_dim, *hidden_dims]
    for in_dim, out_dim in zip(dims[:-1], dims[1:]):
        layers.append(nn.Linear(in_dim, out_dim))
        layers.append(nn.ReLU())
    layers.append(nn.Linear(dims[-1], output_dim))
    return nn.Sequential(*layers)


@dataclass
class SafeMAPPORolloutEpisode:
    obs: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    rear_end_labels: np.ndarray
    lane_change_labels: np.ndarray
    hazards: np.ndarray


class SafeMAPPOModel(nn.Module):
    def __init__(
        self,
        *,
        obs_dim: int,
        hidden_dim: int,
        risk_hidden_dim: int,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.hidden_dim = int(hidden_dim)
        self.encoder = _mlp(obs_dim, [128], hidden_dim)
        self.risk_model = RiskGRU(obs_dim, hidden_dim=risk_hidden_dim)
        actor_input_dim = hidden_dim + 2
        critic_input_dim = hidden_dim * 4 + 2
        self.longitudinal_head = nn.Linear(actor_input_dim, 7)
        self.lateral_head = nn.Linear(actor_input_dim, 3)
        self.communication_head = nn.Linear(actor_input_dim, 5)
        self.value_head = _mlp(critic_input_dim, [128], 1)

    def forward(self, obs: torch.Tensor, history: torch.Tensor) -> Dict[str, torch.Tensor]:
        single_step = obs.dim() == 2
        if single_step:
            obs = obs.unsqueeze(0)
            history = history.unsqueeze(0)

        batch_size, num_agents, obs_dim = obs.shape
        encoded = self.encoder(obs.reshape(batch_size * num_agents, obs_dim)).reshape(batch_size, num_agents, self.hidden_dim)
        risk_outputs = self.risk_model(history.reshape(batch_size * num_agents, history.shape[-2], obs_dim))
        rear_end_risk = risk_outputs["rear_end_risk"].reshape(batch_size, num_agents)
        lane_change_risk = risk_outputs["lane_change_risk"].reshape(batch_size, num_agents)
        risk_features = torch.stack([rear_end_risk, lane_change_risk], dim=-1)
        actor_input = torch.cat([encoded, risk_features], dim=-1)

        mean_features = encoded.mean(dim=1, keepdim=True).expand(-1, num_agents, -1)
        max_features = encoded.amax(dim=1, keepdim=True).expand(-1, num_agents, -1)
        std_features = encoded.std(dim=1, unbiased=False, keepdim=True).expand(-1, num_agents, -1)
        critic_input = torch.cat([encoded, mean_features, max_features, std_features, risk_features], dim=-1)

        outputs = {
            "longitudinal_logits": self.longitudinal_head(actor_input),
            "lateral_logits": self.lateral_head(actor_input),
            "communication_logits": self.communication_head(actor_input),
            "values": self.value_head(critic_input).squeeze(-1),
            "rear_end_logits": risk_outputs["rear_end_logits"].reshape(batch_size, num_agents),
            "lane_change_logits": risk_outputs["lane_change_logits"].reshape(batch_size, num_agents),
            "rear_end_risk": rear_end_risk,
            "lane_change_risk": lane_change_risk,
        }
        if single_step:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs


class SafeMAPPOAgent:
    def __init__(self, config: dict, device: str | None = None) -> None:
        self.config = config
        agent_cfg = config.get("agent", {})
        safe_cfg = agent_cfg.get("safe_mappo", {})
        self.gamma = float(safe_cfg.get("gamma", 0.99))
        self.gae_lambda = float(safe_cfg.get("gae_lambda", 0.95))
        self.clip_ratio = float(safe_cfg.get("clip_ratio", 0.2))
        self.value_coef = float(safe_cfg.get("value_coef", 0.5))
        self.risk_coef = float(safe_cfg.get("risk_coef", 0.4))
        self.max_grad_norm = float(safe_cfg.get("max_grad_norm", 0.5))
        self.ppo_epochs = int(safe_cfg.get("ppo_epochs", 4))
        self.mini_batch_size = int(safe_cfg.get("mini_batch_size", 256))
        self.entropy_coef_start = float(safe_cfg.get("entropy_coef_start", 0.02))
        self.entropy_coef_end = float(safe_cfg.get("entropy_coef_end", 0.005))
        self.history_len = int(safe_cfg.get("history_len", 5))
        self.obs_dim = int(safe_cfg.get("obs_dim", get_obs_dim()))
        hidden_dim = int(safe_cfg.get("hidden_dim", 128))
        risk_hidden_dim = int(safe_cfg.get("risk_hidden_dim", 64))

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model = SafeMAPPOModel(
            obs_dim=self.obs_dim,
            hidden_dim=hidden_dim,
            risk_hidden_dim=risk_hidden_dim,
        ).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(safe_cfg.get("learning_rate", 3e-4)),
        )
        self._history: Dict[str, Deque[np.ndarray]] = {}
        logger.info("Initialized Safe MAPPO on %s", self.device)

    def reset_episode(self, agent_ids: Iterable[str]) -> None:
        self._history = {
            str(agent_id): deque(maxlen=self.history_len)
            for agent_id in agent_ids
        }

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

    def select_actions(self, obs_dict: Dict[str, np.ndarray], evaluate: bool = False) -> tuple[Dict[str, np.ndarray], dict]:
        agent_ids = sorted(obs_dict.keys())
        obs_np = np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)
        obs_tensor = torch.as_tensor(obs_np, device=self.device)
        history_tensor = self._history_tensor(agent_ids, obs_np)

        with torch.no_grad():
            outputs = self.model(obs_tensor, history_tensor)

        long_dist = Categorical(logits=outputs["longitudinal_logits"])
        lat_dist = Categorical(logits=outputs["lateral_logits"])
        comm_dist = Categorical(logits=outputs["communication_logits"])

        if evaluate:
            long_action = torch.argmax(outputs["longitudinal_logits"], dim=-1)
            lat_action = torch.argmax(outputs["lateral_logits"], dim=-1)
            comm_action = torch.argmax(outputs["communication_logits"], dim=-1)
        else:
            long_action = long_dist.sample()
            lat_action = lat_dist.sample()
            comm_action = comm_dist.sample()

        log_probs = (
            long_dist.log_prob(long_action)
            + lat_dist.log_prob(lat_action)
            + comm_dist.log_prob(comm_action)
        )

        actions = {
            agent_id: np.asarray(
                [
                    int(long_action[idx].item()),
                    int(lat_action[idx].item()),
                    int(comm_action[idx].item()),
                ],
                dtype=np.int64,
            )
            for idx, agent_id in enumerate(agent_ids)
        }
        metadata = {
            "agent_ids": np.asarray(agent_ids, dtype=object),
            "log_probs": log_probs.detach().cpu().numpy().astype(np.float32),
            "values": outputs["values"].detach().cpu().numpy().astype(np.float32),
            "rear_end_risk": outputs["rear_end_risk"].detach().cpu().numpy().astype(np.float32),
            "lane_change_risk": outputs["lane_change_risk"].detach().cpu().numpy().astype(np.float32),
            "hazards": outputs["rear_end_risk"].detach().cpu().numpy().astype(np.float32),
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

    def update(self, episodes: Iterable[SafeMAPPORolloutEpisode], progress: float) -> Dict[str, float]:
        flat_obs: List[np.ndarray] = []
        flat_histories: List[np.ndarray] = []
        flat_actions: List[np.ndarray] = []
        flat_old_log_probs: List[np.ndarray] = []
        flat_advantages: List[np.ndarray] = []
        flat_returns: List[np.ndarray] = []
        flat_rear_end_labels: List[np.ndarray] = []
        flat_lane_change_labels: List[np.ndarray] = []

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

        obs_tensor = torch.as_tensor(np.concatenate(flat_obs, axis=0), dtype=torch.float32, device=self.device)
        history_tensor = torch.as_tensor(np.concatenate(flat_histories, axis=0), dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(np.concatenate(flat_actions, axis=0), dtype=torch.int64, device=self.device)
        old_log_probs_tensor = torch.as_tensor(np.concatenate(flat_old_log_probs, axis=0), dtype=torch.float32, device=self.device)
        advantages_tensor = torch.as_tensor(np.concatenate(flat_advantages, axis=0), dtype=torch.float32, device=self.device)
        returns_tensor = torch.as_tensor(np.concatenate(flat_returns, axis=0), dtype=torch.float32, device=self.device)
        rear_end_labels = torch.as_tensor(np.concatenate(flat_rear_end_labels, axis=0), dtype=torch.float32, device=self.device)
        lane_change_labels = torch.as_tensor(np.concatenate(flat_lane_change_labels, axis=0), dtype=torch.float32, device=self.device)

        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std(unbiased=False) + 1e-8)
        entropy_coef = self.entropy_coef(progress)
        bce_loss = nn.BCEWithLogitsLoss()

        num_samples = obs_tensor.shape[0]
        indices = np.arange(num_samples)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "risk_loss": 0.0}
        updates = 0

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, self.mini_batch_size):
                batch_idx = indices[start:start + self.mini_batch_size]
                outputs = self.model(obs_tensor[batch_idx], history_tensor[batch_idx])

                long_dist = Categorical(logits=outputs["longitudinal_logits"])
                lat_dist = Categorical(logits=outputs["lateral_logits"])
                comm_dist = Categorical(logits=outputs["communication_logits"])

                long_actions = actions_tensor[batch_idx, :, 0]
                lat_actions = actions_tensor[batch_idx, :, 1]
                comm_actions = actions_tensor[batch_idx, :, 2]

                new_log_probs = (
                    long_dist.log_prob(long_actions)
                    + lat_dist.log_prob(lat_actions)
                    + comm_dist.log_prob(comm_actions)
                )
                entropy = long_dist.entropy() + lat_dist.entropy() + comm_dist.entropy()

                ratio = torch.exp(new_log_probs - old_log_probs_tensor[batch_idx])
                unclipped = ratio * advantages_tensor[batch_idx]
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_tensor[batch_idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(outputs["values"], returns_tensor[batch_idx])
                risk_loss = (
                    bce_loss(outputs["rear_end_logits"], rear_end_labels[batch_idx])
                    + bce_loss(outputs["lane_change_logits"], lane_change_labels[batch_idx])
                )
                loss = policy_loss + self.value_coef * value_loss - entropy_coef * entropy.mean() + self.risk_coef * risk_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.mean().item())
                metrics["risk_loss"] += float(risk_loss.item())
                updates += 1

        if updates > 0:
            for key in metrics:
                metrics[key] /= updates
        metrics["entropy_coef"] = entropy_coef
        return metrics

    def state_dict(self) -> Dict[str, object]:
        return {
            "model": copy.deepcopy(self.model.state_dict()),
            "optimizer": copy.deepcopy(self.optimizer.state_dict()),
        }

    def load_state_dict(self, state: Dict[str, object], strict: bool = True) -> None:
        self.model.load_state_dict(state["model"], strict=strict)
        optimizer_state = state.get("optimizer")
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)

    def save_checkpoint(self, path: str) -> None:
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str) -> None:
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.model.to(self.device)
