"""MAPPO agent for opt-in v2 training."""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Bernoulli, Categorical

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
class MAPPORolloutEpisode:
    obs: np.ndarray
    actions: np.ndarray
    log_probs: np.ndarray
    rewards: np.ndarray
    dones: np.ndarray
    hazards: np.ndarray


class MAPPOModel(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 128, use_lstm: bool = False) -> None:
        super().__init__()
        self.use_lstm = use_lstm
        self.hidden_dim = hidden_dim
        self.encoder = _mlp(input_dim, [128], hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True) if use_lstm else None
        self.accel_head = nn.Linear(hidden_dim, 7)
        self.comm_head = nn.Linear(hidden_dim, 1)
        self.hazard_head = nn.Linear(hidden_dim, 1)
        self.value_head = _mlp(hidden_dim * 4, [128], 1)

    def forward(
        self,
        obs: torch.Tensor,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, time_steps, num_agents, obs_dim = obs.shape
        encoded = self.encoder(obs.reshape(batch_size * time_steps * num_agents, obs_dim))
        encoded = encoded.reshape(batch_size, time_steps, num_agents, self.hidden_dim)

        if self.use_lstm:
            lstm_input = encoded.permute(0, 2, 1, 3).reshape(batch_size * num_agents, time_steps, self.hidden_dim)
            lstm_output, next_hidden = self.lstm(lstm_input, hidden_state)
            shared_features = lstm_output.reshape(batch_size, num_agents, time_steps, self.hidden_dim).permute(0, 2, 1, 3)
        else:
            shared_features = encoded
            next_hidden = None

        mean_features = shared_features.mean(dim=2)
        max_features = shared_features.amax(dim=2)
        std_features = shared_features.std(dim=2, unbiased=False)
        pooled = torch.cat([mean_features, max_features, std_features], dim=-1)
        pooled_expanded = pooled.unsqueeze(2).expand(-1, -1, num_agents, -1)
        critic_input = torch.cat([shared_features, pooled_expanded], dim=-1)

        accel_logits = self.accel_head(shared_features)
        comm_logits = self.comm_head(shared_features).squeeze(-1)
        values = self.value_head(critic_input).squeeze(-1)
        hazards = self.hazard_head(shared_features).squeeze(-1)
        return accel_logits, comm_logits, values, hazards, next_hidden


class MAPPOAgent:
    def __init__(self, config: dict, device: Optional[str] = None) -> None:
        self.config = config
        self.agent_cfg = config.get("agent", {})
        self.mappo_cfg = self.agent_cfg.get("mappo", {})
        self.training_cfg = config.get("training", {})
        self.use_lstm = bool(self.mappo_cfg.get("use_lstm", False))
        self.gamma = float(self.mappo_cfg.get("gamma", 0.99))
        self.gae_lambda = float(self.mappo_cfg.get("gae_lambda", 0.95))
        self.clip_ratio = float(self.mappo_cfg.get("clip_ratio", 0.2))
        self.value_coef = float(self.mappo_cfg.get("value_coef", 0.5))
        self.alpha_hazard = float(self.mappo_cfg.get("alpha_hazard", 0.2))
        self.max_grad_norm = float(self.mappo_cfg.get("max_grad_norm", 0.5))
        self.ppo_epochs = int(self.mappo_cfg.get("ppo_epochs", 4))
        self.mini_batch_size = int(self.mappo_cfg.get("mini_batch_size", 256))
        self.entropy_coef_start = float(self.mappo_cfg.get("entropy_coef_start", 0.02))
        self.entropy_coef_end = float(self.mappo_cfg.get("entropy_coef_end", 0.005))
        self.obs_dim = int(self.mappo_cfg.get("obs_dim", 11))
        self.hidden_dim = int(self.mappo_cfg.get("hidden_dim", 128))

        if device is not None:
            self.device = torch.device(device)
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        self.model = MAPPOModel(
            input_dim=self.obs_dim,
            hidden_dim=self.hidden_dim,
            use_lstm=self.use_lstm,
        ).to(self.device)
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=float(self.mappo_cfg.get("learning_rate", 3e-4)),
        )
        logger.info("Initialized MAPPO on %s", self.device)

    def initial_hidden(self, num_agents: int) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if not self.use_lstm:
            return None
        shape = (1, num_agents, self.hidden_dim)
        h0 = torch.zeros(shape, device=self.device)
        c0 = torch.zeros(shape, device=self.device)
        return h0, c0

    def entropy_coef(self, progress: float) -> float:
        progress = float(np.clip(progress, 0.0, 1.0))
        return self.entropy_coef_start + progress * (self.entropy_coef_end - self.entropy_coef_start)

    def select_actions(
        self,
        obs_dict: Dict[str, np.ndarray],
        evaluate: bool = False,
        hidden_state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray | Dict[str, float] | Tuple[torch.Tensor, torch.Tensor]]]:
        agent_ids = sorted(obs_dict.keys())
        obs_np = np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)
        obs_tensor = torch.from_numpy(obs_np).to(self.device).unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            accel_logits, comm_logits, values, hazards, next_hidden = self.model(obs_tensor, hidden_state)

        accel_logits = accel_logits[0, 0]
        comm_logits = comm_logits[0, 0]
        values = values[0, 0]
        hazards = hazards[0, 0]

        accel_dist = Categorical(logits=accel_logits)
        comm_dist = Bernoulli(logits=comm_logits)

        if evaluate:
            accel_action = torch.argmax(accel_logits, dim=-1)
            comm_action = (torch.sigmoid(comm_logits) >= 0.5).to(torch.int64)
        else:
            accel_action = accel_dist.sample()
            comm_action = comm_dist.sample().to(torch.int64)

        log_probs = accel_dist.log_prob(accel_action) + comm_dist.log_prob(comm_action.float())
        actions = {
            agent_id: np.asarray([int(accel_action[idx].item()), int(comm_action[idx].item())], dtype=np.int64)
            for idx, agent_id in enumerate(agent_ids)
        }
        metadata = {
            "agent_ids": np.asarray(agent_ids, dtype=object),
            "log_probs": log_probs.detach().cpu().numpy().astype(np.float32),
            "values": values.detach().cpu().numpy().astype(np.float32),
            "hazards": hazards.detach().cpu().numpy().astype(np.float32),
            "hidden_state": next_hidden,
        }
        return actions, metadata

    def update(self, episodes: Iterable[MAPPORolloutEpisode], progress: float) -> Dict[str, float]:
        flat_obs: List[np.ndarray] = []
        flat_actions: List[np.ndarray] = []
        flat_old_log_probs: List[np.ndarray] = []
        flat_advantages: List[np.ndarray] = []
        flat_returns: List[np.ndarray] = []
        flat_hazards: List[np.ndarray] = []

        for episode in episodes:
            obs = torch.as_tensor(episode.obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            actions = torch.as_tensor(episode.actions, dtype=torch.int64, device=self.device)
            rewards = torch.as_tensor(episode.rewards, dtype=torch.float32, device=self.device)
            dones = torch.as_tensor(episode.dones, dtype=torch.float32, device=self.device)

            with torch.no_grad():
                _, _, values, _, _ = self.model(obs)
            values = values.squeeze(0)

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

            flat_obs.append(episode.obs.reshape(-1, episode.obs.shape[-1]))
            flat_actions.append(episode.actions.reshape(-1, episode.actions.shape[-1]))
            flat_old_log_probs.append(episode.log_probs.reshape(-1))
            flat_advantages.append(advantages.detach().cpu().numpy().reshape(-1))
            flat_returns.append(returns.detach().cpu().numpy().reshape(-1))
            flat_hazards.append(episode.hazards.reshape(-1))

        obs_tensor = torch.as_tensor(np.concatenate(flat_obs, axis=0), dtype=torch.float32, device=self.device)
        actions_tensor = torch.as_tensor(np.concatenate(flat_actions, axis=0), dtype=torch.int64, device=self.device)
        old_log_probs_tensor = torch.as_tensor(np.concatenate(flat_old_log_probs, axis=0), dtype=torch.float32, device=self.device)
        advantages_tensor = torch.as_tensor(np.concatenate(flat_advantages, axis=0), dtype=torch.float32, device=self.device)
        returns_tensor = torch.as_tensor(np.concatenate(flat_returns, axis=0), dtype=torch.float32, device=self.device)
        hazard_tensor = torch.as_tensor(np.concatenate(flat_hazards, axis=0), dtype=torch.float32, device=self.device)

        advantages_tensor = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std(unbiased=False) + 1e-8)
        entropy_coef = self.entropy_coef(progress)

        num_samples = obs_tensor.shape[0]
        indices = np.arange(num_samples)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "hazard_loss": 0.0}
        updates = 0

        for _ in range(self.ppo_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, self.mini_batch_size):
                batch_idx = indices[start:start + self.mini_batch_size]
                batch_obs = obs_tensor[batch_idx].unsqueeze(0).unsqueeze(2)
                accel_logits, comm_logits, values, hazards, _ = self.model(batch_obs)
                accel_logits = accel_logits.squeeze(0).squeeze(1)
                comm_logits = comm_logits.squeeze(0).squeeze(1)
                values = values.squeeze(0).squeeze(1)
                hazards = hazards.squeeze(0).squeeze(1)

                accel_dist = Categorical(logits=accel_logits)
                comm_dist = Bernoulli(logits=comm_logits)

                accel_actions = actions_tensor[batch_idx, 0]
                comm_actions = actions_tensor[batch_idx, 1].float()
                new_log_probs = accel_dist.log_prob(accel_actions) + comm_dist.log_prob(comm_actions)
                entropy = accel_dist.entropy() + comm_dist.entropy()

                ratio = torch.exp(new_log_probs - old_log_probs_tensor[batch_idx])
                unclipped = ratio * advantages_tensor[batch_idx]
                clipped = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_tensor[batch_idx]
                policy_loss = -torch.min(unclipped, clipped).mean()
                value_loss = nn.functional.mse_loss(values, returns_tensor[batch_idx])
                hazard_loss = nn.functional.mse_loss(hazards, hazard_tensor[batch_idx])
                loss = (
                    policy_loss
                    + self.value_coef * value_loss
                    - entropy_coef * entropy.mean()
                    + self.alpha_hazard * hazard_loss
                )

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"] += float(policy_loss.item())
                metrics["value_loss"] += float(value_loss.item())
                metrics["entropy"] += float(entropy.mean().item())
                metrics["hazard_loss"] += float(hazard_loss.item())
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
