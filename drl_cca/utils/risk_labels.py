"""State-based proxy labels for the flagship risk heads."""

from __future__ import annotations


def rear_end_risk_label(
    *,
    same_front_ttc_s: float,
    collision: bool,
    two_hop_brake_wave: float,
    ttc_threshold_s: float = 2.0,
    brake_wave_threshold: float = 0.4,
) -> float:
    if collision:
        return 1.0
    if same_front_ttc_s < ttc_threshold_s:
        return 1.0
    if two_hop_brake_wave >= brake_wave_threshold:
        return 1.0
    return 0.0


def lane_change_risk_label(
    *,
    left_front_ttc_s: float,
    left_rear_ttc_s: float,
    right_front_ttc_s: float,
    right_rear_ttc_s: float,
    left_front_gap_m: float,
    left_rear_gap_m: float,
    right_front_gap_m: float,
    right_rear_gap_m: float,
    ttc_threshold_s: float = 2.5,
    gap_threshold_m: float = 8.0,
) -> float:
    candidates = (
        left_front_ttc_s,
        left_rear_ttc_s,
        right_front_ttc_s,
        right_rear_ttc_s,
    )
    gaps = (
        left_front_gap_m,
        left_rear_gap_m,
        right_front_gap_m,
        right_rear_gap_m,
    )
    if min(candidates) < ttc_threshold_s:
        return 1.0
    if min(gaps) < gap_threshold_m:
        return 1.0
    return 0.0
