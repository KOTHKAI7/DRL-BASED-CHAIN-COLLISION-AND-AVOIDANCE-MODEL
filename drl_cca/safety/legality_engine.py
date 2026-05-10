"""Deterministic legality engine for lane-use and maneuver constraints."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np


@dataclass
class LaneLegalityResult:
    is_legal: bool
    target_lane: int
    reasons: list[str] = field(default_factory=list)
    target_lane_ttc_front_raw_s: float = float("inf")
    target_lane_ttc_rear_raw_s: float = float("inf")
    target_lane_front_gap_m: float = float("inf")
    target_lane_rear_gap_m: float = float("inf")
    invalid_maneuver_flag: int = 0
    legality_mask_applied: int = 0

    @property
    def target_lane_ttc_front(self) -> float:
        return self.target_lane_ttc_front_raw_s

    @property
    def target_lane_ttc_rear(self) -> float:
        return self.target_lane_ttc_rear_raw_s

    @property
    def target_lane_front_gap(self) -> float:
        return self.target_lane_front_gap_m

    @property
    def target_lane_rear_gap(self) -> float:
        return self.target_lane_rear_gap_m

    def reason_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for reason in self.reasons:
            counts[reason] = counts.get(reason, 0) + 1
        return counts


class LaneLegalityEngine:
    """Deterministic legality checks applied before the safety shield."""

    def __init__(self, config: dict) -> None:
        env_cfg = config.get("env", {})
        legality_cfg = env_cfg.get("legality", {})
        self.enabled = bool(legality_cfg.get("enabled", True))
        self.front_ttc_threshold = float(legality_cfg.get("front_ttc_threshold_s", 3.0))
        self.rear_ttc_threshold = float(legality_cfg.get("rear_ttc_threshold_s", 3.5))
        self.min_front_gap_m = float(legality_cfg.get("min_front_gap_m", 8.0))
        self.min_rear_gap_m = float(legality_cfg.get("min_rear_gap_m", 10.0))
        self.max_speed_diff_ms = float(legality_cfg.get("max_speed_diff_ms", 8.0))
        self.blocked_segments = list(env_cfg.get("flagship", {}).get("restrictions", []))
        self.num_lanes = int(config.get("sumo", {}).get("num_lanes", 3))

    def evaluate(
        self,
        *,
        position_x: float,
        current_lane: int,
        proposed_lateral: int,
        left_context: dict,
        right_context: dict,
    ) -> LaneLegalityResult:
        target_lane = current_lane if proposed_lateral == 0 else current_lane - 1 if proposed_lateral == 1 else current_lane + 1
        if not self.enabled or proposed_lateral == 0:
            return LaneLegalityResult(is_legal=True, target_lane=target_lane)

        result = LaneLegalityResult(is_legal=True, target_lane=target_lane)

        if target_lane < 0 or target_lane >= self.num_lanes:
            result.is_legal = False
            result.invalid_maneuver_flag = 1
            result.reasons.append("lane_missing")
            result.legality_mask_applied = 1
            return result

        if self._lane_blocked(target_lane, position_x):
            result.is_legal = False
            result.reasons.append("lane_blocked")

        target_context = left_context if proposed_lateral == 1 else right_context
        result.target_lane_ttc_front_raw_s = float(target_context.get("front_ttc_s", float("inf")))
        result.target_lane_ttc_rear_raw_s = float(target_context.get("rear_ttc_s", float("inf")))
        result.target_lane_front_gap_m = float(target_context.get("front_gap_m", float("inf")))
        result.target_lane_rear_gap_m = float(target_context.get("rear_gap_m", float("inf")))

        if result.target_lane_ttc_front_raw_s < self.front_ttc_threshold:
            result.is_legal = False
            result.reasons.append("front_ttc")
        if result.target_lane_ttc_rear_raw_s < self.rear_ttc_threshold:
            result.is_legal = False
            result.reasons.append("rear_ttc")
        if result.target_lane_front_gap_m < self.min_front_gap_m:
            result.is_legal = False
            result.reasons.append("front_gap")
        if result.target_lane_rear_gap_m < self.min_rear_gap_m:
            result.is_legal = False
            result.reasons.append("rear_gap")

        front_rel_speed = abs(float(target_context.get("front_rel_speed_ms", 0.0)))
        rear_rel_speed = abs(float(target_context.get("rear_rel_speed_ms", 0.0)))
        if max(front_rel_speed, rear_rel_speed) > self.max_speed_diff_ms:
            result.is_legal = False
            result.reasons.append("speed_diff")

        if not math.isfinite(result.target_lane_ttc_front_raw_s) and not math.isfinite(result.target_lane_ttc_rear_raw_s):
            result.invalid_maneuver_flag = 0
        result.legality_mask_applied = int(not result.is_legal and proposed_lateral != 0)
        return result

    def _lane_blocked(self, lane_index: int, position_x: float) -> bool:
        for segment in self.blocked_segments:
            if int(segment.get("lane", -1)) != lane_index:
                continue
            if not bool(segment.get("blocked", False)):
                continue
            x_start = float(segment.get("x_start", -np.inf))
            x_end = float(segment.get("x_end", np.inf))
            if x_start <= position_x <= x_end:
                return True
        return False
