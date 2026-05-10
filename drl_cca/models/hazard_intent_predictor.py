"""Graph-temporal hazard intent predictor for CHIRP-SafeGraph."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from utils.metric_spec import DEFAULT_THRESHOLD_VALUES


class HazardIntentPredictor(nn.Module):
    """Predict short-horizon safety risk from per-agent histories."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        latent_dim: int = 64,
        history_len: int = 5,
        ttc_cap_s: float | None = None,
        use_relational_attention: bool = True,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.latent_dim = int(latent_dim)
        self.history_len = int(history_len)
        self.ttc_cap_s = float(ttc_cap_s or DEFAULT_THRESHOLD_VALUES["ttc_cap_s"])
        self.use_relational_attention = bool(use_relational_attention)

        self.input_proj = nn.Linear(self.input_dim, self.hidden_dim)
        self.temporal = nn.GRU(self.hidden_dim, self.hidden_dim, batch_first=True)
        if self.use_relational_attention:
            self.query = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.key = nn.Linear(self.hidden_dim, self.hidden_dim)
            self.value = nn.Linear(self.hidden_dim, self.hidden_dim)
            hazard_input_dim = self.hidden_dim * 2
        else:
            self.query = None
            self.key = None
            self.value = None
            hazard_input_dim = self.hidden_dim
        self.hazard_latent_head = nn.Linear(hazard_input_dim, self.latent_dim)
        self.rear_end_head = nn.Linear(self.latent_dim, 1)
        self.lane_change_head = nn.Linear(self.latent_dim, 1)
        self.predicted_ttc_head = nn.Linear(self.latent_dim, 1)
        self.uncertainty_head = nn.Linear(self.latent_dim, 1)

    def forward(self, history: torch.Tensor, agent_mask: torch.Tensor | None = None) -> Dict[str, torch.Tensor]:
        single_batch = history.dim() == 3
        if single_batch:
            history = history.unsqueeze(0)
        batch_size, num_agents, hist_len, obs_dim = history.shape
        projected = self.input_proj(history.reshape(batch_size * num_agents, hist_len, obs_dim))
        _, hidden = self.temporal(projected)
        temporal_latent = hidden[-1].reshape(batch_size, num_agents, self.hidden_dim)

        if agent_mask is None:
            agent_mask = torch.ones(batch_size, num_agents, device=history.device, dtype=history.dtype)
        else:
            agent_mask = agent_mask.to(device=history.device, dtype=history.dtype)

        if self.use_relational_attention:
            query = self.query(temporal_latent)
            key = self.key(temporal_latent)
            value = self.value(temporal_latent)
            logits = torch.matmul(query, key.transpose(-1, -2)) / max(self.hidden_dim ** 0.5, 1.0)
            pair_mask = agent_mask[:, :, None] * agent_mask[:, None, :]
            logits = logits.masked_fill(pair_mask <= 0.0, -1e4)
            attention = torch.softmax(logits, dim=-1)
            relational = torch.matmul(attention, value)
            combined = torch.cat([temporal_latent, relational], dim=-1)
        else:
            combined = temporal_latent

        hazard_latent = torch.tanh(self.hazard_latent_head(combined))
        rear_end_logits = self.rear_end_head(hazard_latent).squeeze(-1)
        lane_change_logits = self.lane_change_head(hazard_latent).squeeze(-1)
        predicted_min_ttc_raw = torch.nn.functional.softplus(self.predicted_ttc_head(hazard_latent).squeeze(-1))
        predicted_min_ttc_capped = torch.clamp(predicted_min_ttc_raw, max=self.ttc_cap_s)
        uncertainty = torch.sigmoid(self.uncertainty_head(hazard_latent).squeeze(-1))

        outputs = {
            "hazard_latent": hazard_latent,
            "rear_end_logits": rear_end_logits,
            "rear_end_risk": torch.sigmoid(rear_end_logits),
            "lane_change_logits": lane_change_logits,
            "lane_change_risk": torch.sigmoid(lane_change_logits),
            "predicted_min_ttc_raw": predicted_min_ttc_raw,
            "predicted_min_ttc_capped": predicted_min_ttc_capped,
            "risk_uncertainty": uncertainty,
        }
        if single_batch:
            return {key: value.squeeze(0) for key, value in outputs.items()}
        return outputs
