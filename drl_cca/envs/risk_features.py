"""Flagship observation schema and helpers."""

from __future__ import annotations

from typing import Mapping

import numpy as np

LOCAL_FEATURE_NAMES = [
    "ego_speed_norm",
    "ego_accel_norm",
    "lane_index_norm",
    "left_lane_exists",
    "right_lane_exists",
    "same_front_gap_norm",
    "same_rear_gap_norm",
    "left_front_gap_norm",
    "left_rear_gap_norm",
    "right_front_gap_norm",
    "right_rear_gap_norm",
    "same_front_ttc_norm",
    "left_front_ttc_norm",
    "left_rear_ttc_norm",
    "right_front_ttc_norm",
    "right_rear_ttc_norm",
    "same_front_rel_speed_norm",
    "left_front_rel_speed_norm",
    "left_rear_rel_speed_norm",
    "right_front_rel_speed_norm",
    "right_rear_rel_speed_norm",
    "lane_occupancy_left",
    "lane_occupancy_current",
    "lane_occupancy_right",
    "packet_age_norm",
    "delay_norm",
    "snr_norm",
    "packet_success",
    "channel_confidence",
    "two_hop_brake_wave_norm",
]

GRAPH_FEATURE_NAMES = [
    "agg_rel_distance",
    "agg_rel_speed",
    "agg_lane_relation",
    "agg_packet_age",
    "agg_delay",
    "agg_snr",
    "agg_packet_quality",
    "agg_two_hop_upstream",
]

FEATURE_NAMES = [*LOCAL_FEATURE_NAMES, *GRAPH_FEATURE_NAMES]
FEATURE_INDEX = {name: idx for idx, name in enumerate(FEATURE_NAMES)}


def get_feature_names() -> list[str]:
    return list(FEATURE_NAMES)


def get_obs_dim() -> int:
    return len(FEATURE_NAMES)


def feature_index(name: str) -> int:
    if name not in FEATURE_INDEX:
        raise KeyError(f"Unknown flagship feature: {name}")
    return FEATURE_INDEX[name]


def ttc_to_norm(ttc_seconds: float, ttc_cap_seconds: float) -> float:
    if not np.isfinite(ttc_seconds) or ttc_seconds >= ttc_cap_seconds:
        return 1.0
    if ttc_seconds <= 0.0:
        return 0.0
    return float(np.clip(ttc_seconds / max(ttc_cap_seconds, 1e-6), 0.0, 1.0))


def gap_to_norm(gap_m: float, distance_cap_m: float) -> float:
    if not np.isfinite(gap_m):
        return 1.0
    return float(np.clip(gap_m / max(distance_cap_m, 1e-6), 0.0, 1.0))


def signed_rel_speed_to_norm(rel_speed_ms: float, speed_cap_ms: float) -> float:
    rel_speed_ms = float(np.clip(rel_speed_ms, -speed_cap_ms, speed_cap_ms))
    return float((rel_speed_ms + speed_cap_ms) / max(2.0 * speed_cap_ms, 1e-6))


def scalar_to_norm(value: float, cap: float) -> float:
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value / max(cap, 1e-6), 0.0, 1.0))


def assemble_flagship_observation(
    local_features: Mapping[str, float],
    graph_features: Mapping[str, float],
) -> np.ndarray:
    values = [float(local_features.get(name, 0.0)) for name in LOCAL_FEATURE_NAMES]
    values.extend(float(graph_features.get(name, 0.0)) for name in GRAPH_FEATURE_NAMES)
    return np.asarray(values, dtype=np.float32)
