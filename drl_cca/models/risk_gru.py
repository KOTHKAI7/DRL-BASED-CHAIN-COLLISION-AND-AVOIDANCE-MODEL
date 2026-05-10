"""Lightweight GRU risk model for the flagship safe MAPPO path."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class RiskGRU(nn.Module):
    """Predict short-horizon rear-end and lane-change risk from observation history."""

    def __init__(self, input_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.rear_end_head = nn.Linear(hidden_dim, 1)
        self.lane_change_head = nn.Linear(hidden_dim, 1)

    def forward(self, history: torch.Tensor) -> Dict[str, torch.Tensor]:
        _, hidden = self.gru(history)
        last_hidden = hidden[-1]
        rear_end_logits = self.rear_end_head(last_hidden).squeeze(-1)
        lane_change_logits = self.lane_change_head(last_hidden).squeeze(-1)
        return {
            "rear_end_logits": rear_end_logits,
            "lane_change_logits": lane_change_logits,
            "rear_end_risk": torch.sigmoid(rear_end_logits),
            "lane_change_risk": torch.sigmoid(lane_change_logits),
        }
