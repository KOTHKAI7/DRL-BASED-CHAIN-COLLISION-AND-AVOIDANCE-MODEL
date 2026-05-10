"""Pure metric detectors shared by the flagship environment and tests."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Mapping


def near_collision_event(observed_min_ttc_raw_s: float, threshold_s: float, collision: bool = False) -> bool:
    return (not collision) and math.isfinite(float(observed_min_ttc_raw_s)) and float(observed_min_ttc_raw_s) < float(threshold_s)


def ttc_violation_event(observed_min_ttc_raw_s: float, threshold_s: float) -> bool:
    return math.isfinite(float(observed_min_ttc_raw_s)) and float(observed_min_ttc_raw_s) < float(threshold_s)


def unsafe_merge_event(executed_lateral: int, target_lane_min_ttc_raw_s: float, threshold_s: float) -> bool:
    return int(executed_lateral) != 0 and math.isfinite(float(target_lane_min_ttc_raw_s)) and float(target_lane_min_ttc_raw_s) < float(threshold_s)


def critical_hazard_event(rear_end_risk: float, lane_change_risk: float, predicted_min_ttc_raw_s: float, critical_ttc_s: float) -> bool:
    return (
        max(float(rear_end_risk), float(lane_change_risk)) >= 0.5
        or (math.isfinite(float(predicted_min_ttc_raw_s)) and float(predicted_min_ttc_raw_s) < float(critical_ttc_s))
    )


def observed_ttc_summary(
    *,
    same_lane_ttc_s: float,
    target_lane_front_ttc_s: float,
    target_lane_rear_ttc_s: float,
    executed_lateral: int,
) -> dict:
    target_lane_min = min(float(target_lane_front_ttc_s), float(target_lane_rear_ttc_s))
    observed_min = float(same_lane_ttc_s) if int(executed_lateral) == 0 else float(target_lane_min)
    return {
        "observed_min_ttc_raw_s": observed_min,
        "target_lane_min_ttc_raw_s": target_lane_min,
    }


@dataclass(frozen=True)
class CommEvaluation:
    attempted: int
    delivered: int
    useful: int
    false: int
    missed_critical: int
    emergency_hit: int
    bandwidth_bytes: int


def evaluate_comm_send(
    *,
    send_flag: bool,
    packet_delivered: bool,
    packet_age_ms: float,
    receiver_ttc_raw_s: float,
    critical_horizon_ttc_s: float,
    hazard_expiry_ms: float,
    decision_window_open: bool,
    hazard_class_matches: bool,
    payload_bytes: int,
    critical_event: bool,
    emergency_event: bool,
) -> CommEvaluation:
    if not send_flag:
        return CommEvaluation(
            attempted=0,
            delivered=0,
            useful=0,
            false=0,
            missed_critical=int(bool(critical_event)),
            emergency_hit=0,
            bandwidth_bytes=0,
        )

    receiver_in_horizon = math.isfinite(float(receiver_ttc_raw_s)) and float(receiver_ttc_raw_s) < float(critical_horizon_ttc_s)
    before_expiry = float(packet_age_ms) <= float(hazard_expiry_ms)
    useful = int(
        bool(packet_delivered)
        and before_expiry
        and bool(decision_window_open)
        and bool(receiver_in_horizon)
        and bool(hazard_class_matches)
    )
    false = int(not useful)
    missed_critical = int(bool(critical_event) and not useful)
    emergency_hit = int(bool(emergency_event) and useful)
    return CommEvaluation(
        attempted=1,
        delivered=int(bool(packet_delivered)),
        useful=useful,
        false=false,
        missed_critical=missed_critical,
        emergency_hit=emergency_hit,
        bandwidth_bytes=int(payload_bytes),
    )


def merge_reason_counts(*reason_maps: Mapping[str, int]) -> dict[str, int]:
    merged: dict[str, int] = {}
    for reason_map in reason_maps:
        for key, value in reason_map.items():
            merged[str(key)] = merged.get(str(key), 0) + int(value)
    return merged
