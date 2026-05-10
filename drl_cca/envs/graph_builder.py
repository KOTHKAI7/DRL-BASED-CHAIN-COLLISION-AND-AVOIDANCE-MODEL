"""Graph utilities for v2 bridge observations and the flagship safe path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Tuple

import numpy as np


@dataclass(frozen=True)
class EdgeFeature:
    snr: float
    distance: float
    relative_velocity: float


@dataclass(frozen=True)
class FlagshipEdgeFeature:
    relative_distance: float
    relative_speed: float
    lane_relation: float
    packet_age: float
    delay: float
    snr: float
    packet_quality: float
    two_hop_upstream: float


class GraphBuilder:
    """Build fixed-weight graph aggregation for both legacy and flagship paths."""

    def __init__(self, config: dict) -> None:
        env_cfg = config.get("env", {})
        graph_cfg = env_cfg.get("graph", {})
        flagship_cfg = env_cfg.get("flagship", {})
        channel_cfg = config.get("channel", {})
        self.enabled = bool(graph_cfg.get("enabled", False))
        self.communication_radius = float(graph_cfg.get("communication_radius", 200.0))
        self.w1 = float(graph_cfg.get("w1", 1.0))
        self.w2 = float(graph_cfg.get("w2", 1.0))
        self.w3 = float(graph_cfg.get("w3", 1.0))
        self.packet_age_max_ms = float(flagship_cfg.get("packet_age_max_ms", 500.0))
        self.delay_cap_ms = float(channel_cfg.get("max_delay_ms", 100.0))
        self.snr_ref_db = float(channel_cfg.get("snr_ref_db", 10.0))
        self.eps = 1e-6

    def build_pair_features(
        self,
        agent_states: Mapping[str, Mapping[str, float | np.ndarray]],
        pair_metrics: Mapping[Tuple[str, str], Mapping[str, float]],
    ) -> Dict[Tuple[str, str], EdgeFeature]:
        features: Dict[Tuple[str, str], EdgeFeature] = {}
        for src_id in agent_states:
            for dst_id in agent_states:
                if src_id == dst_id:
                    continue
                metrics = pair_metrics.get((src_id, dst_id))
                if metrics is None:
                    continue
                distance = float(metrics.get("distance", self.communication_radius + 1.0))
                if distance > self.communication_radius:
                    continue
                src_speed = float(agent_states[src_id]["speed"])
                dst_speed = float(agent_states[dst_id]["speed"])
                features[(src_id, dst_id)] = EdgeFeature(
                    snr=float(metrics.get("snr", 0.0)),
                    distance=distance,
                    relative_velocity=abs(src_speed - dst_speed),
                )
        return features

    def aggregate(
        self,
        agent_states: Mapping[str, Mapping[str, float | np.ndarray]],
        pair_metrics: Mapping[Tuple[str, str], Mapping[str, float]],
    ) -> Dict[str, np.ndarray]:
        if not self.enabled:
            return {agent_id: np.zeros(5, dtype=np.float32) for agent_id in agent_states}

        edge_features = self.build_pair_features(agent_states, pair_metrics)
        aggregated: Dict[str, np.ndarray] = {}

        for agent_id in agent_states:
            neighbor_ids = [
                other_id for other_id in agent_states
                if other_id != agent_id and (agent_id, other_id) in edge_features
            ]
            if not neighbor_ids:
                aggregated[agent_id] = np.zeros(5, dtype=np.float32)
                continue

            snr_values = np.asarray(
                [edge_features[(agent_id, other_id)].snr for other_id in neighbor_ids],
                dtype=np.float32,
            )
            distance_values = np.asarray(
                [edge_features[(agent_id, other_id)].distance for other_id in neighbor_ids],
                dtype=np.float32,
            )
            relative_velocity_values = np.asarray(
                [edge_features[(agent_id, other_id)].relative_velocity for other_id in neighbor_ids],
                dtype=np.float32,
            )

            score = (
                self.w1 * self._normalize(snr_values)
                - self.w2 * self._normalize(distance_values)
                + self.w3 * self._normalize(relative_velocity_values)
            )
            weights = self._softmax(score)

            neighbor_states = np.stack(
                [
                    np.asarray(agent_states[other_id]["base_obs"], dtype=np.float32)
                    for other_id in neighbor_ids
                ],
                axis=0,
            )
            aggregated[agent_id] = np.sum(weights[:, None] * neighbor_states, axis=0, dtype=np.float32).astype(np.float32)

        return aggregated

    def aggregate_flagship(
        self,
        agent_states: Mapping[str, Mapping[str, float | np.ndarray]],
        pair_metrics: Mapping[Tuple[str, str], Mapping[str, float]],
    ) -> Dict[str, np.ndarray]:
        aggregated: Dict[str, np.ndarray] = {}
        for agent_id in agent_states:
            feature_vectors = []
            weights = []
            for other_id in agent_states:
                if other_id == agent_id:
                    continue
                metrics = pair_metrics.get((agent_id, other_id))
                if metrics is None:
                    continue
                distance = float(metrics.get("relative_distance", self.communication_radius + 1.0))
                if distance > self.communication_radius:
                    continue
                quality = float(metrics.get("packet_quality", 0.0))
                weight = max(quality, 0.05) / max(distance, 1.0)
                feature_vectors.append(
                    np.asarray(
                        [
                            self._bounded(distance, self.communication_radius),
                            self._symmetric(metrics.get("relative_speed", 0.0), 15.0),
                            self._symmetric(metrics.get("lane_relation", 0.0), 1.0),
                            self._bounded(metrics.get("packet_age", 0.0), self.packet_age_max_ms),
                            self._bounded(metrics.get("delay", 0.0), self.delay_cap_ms),
                            self._snr_to_norm(metrics.get("snr", 0.0)),
                            self._bounded(quality, 1.0),
                            self._bounded(metrics.get("two_hop_upstream", 0.0), 1.0),
                        ],
                        dtype=np.float32,
                    )
                )
                weights.append(weight)

            if not feature_vectors:
                aggregated[agent_id] = np.zeros(8, dtype=np.float32)
                continue

            weight_array = self._softmax(np.asarray(weights, dtype=np.float32))
            stacked = np.stack(feature_vectors, axis=0)
            aggregated[agent_id] = np.sum(weight_array[:, None] * stacked, axis=0, dtype=np.float32).astype(np.float32)

        return aggregated

    def _normalize(self, values: np.ndarray) -> np.ndarray:
        if values.size == 0:
            return values.astype(np.float32)
        min_value = float(np.min(values))
        max_value = float(np.max(values))
        if abs(max_value - min_value) < self.eps:
            return np.zeros_like(values, dtype=np.float32)
        return ((values - min_value) / (max_value - min_value + self.eps)).astype(np.float32)

    def _softmax(self, values: np.ndarray) -> np.ndarray:
        shifted = values - np.max(values)
        exp_values = np.exp(shifted)
        return (exp_values / (np.sum(exp_values) + self.eps)).astype(np.float32)

    def _bounded(self, value: float, cap: float) -> float:
        return float(np.clip(float(value) / max(cap, 1e-6), 0.0, 1.0))

    def _symmetric(self, value: float, cap: float) -> float:
        clipped = np.clip(float(value), -cap, cap)
        return float((clipped + cap) / max(2.0 * cap, 1e-6))

    def _snr_to_norm(self, snr_db: float) -> float:
        return self._bounded(float(snr_db) + self.snr_ref_db, 2.0 * self.snr_ref_db)
