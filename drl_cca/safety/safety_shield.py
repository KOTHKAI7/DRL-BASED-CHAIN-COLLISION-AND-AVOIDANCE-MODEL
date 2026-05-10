"""Formal post-legality safety shield for flagship control paths."""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from utils.metric_spec import cap_ttc


@dataclass
class ShieldDecision:
    accel_idx: int
    lateral_action: int
    intervened: bool
    longitudinal_override_magnitude_ms2: float
    lateral_override_flag: int
    composite_override_magnitude: float
    post_shield_ttc_raw_s: float
    post_shield_ttc_capped_s: float
    prevented_collision_proxy: int
    reason_codes: list[str] = field(default_factory=list)

    @property
    def override_magnitude(self) -> float:
        return self.composite_override_magnitude

    @property
    def post_shield_ttc(self) -> float:
        return self.post_shield_ttc_raw_s

    def reason_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for reason in self.reason_codes:
            counts[reason] = counts.get(reason, 0) + 1
        return counts


class SafetyShield:
    """Apply explicit safety overrides after legality validation."""

    def __init__(self, config: dict, accel_values) -> None:
        env_cfg = config.get("env", {})
        shield_cfg = env_cfg.get("shield", {})
        flagship_cfg = env_cfg.get("flagship", {})
        legality_cfg = env_cfg.get("legality", {})
        self.enabled = bool(shield_cfg.get("enabled", True))
        self.emergency_ttc_s = float(shield_cfg.get("emergency_ttc_s", 1.5))
        self.caution_ttc_s = float(shield_cfg.get("caution_ttc_s", 2.5))
        self.target_lane_ttc_s = float(shield_cfg.get("target_lane_ttc_s", 2.0))
        self.min_target_front_gap_m = float(
            shield_cfg.get("min_target_front_gap_m", legality_cfg.get("min_front_gap_m", 8.0))
        )
        self.min_target_rear_gap_m = float(
            shield_cfg.get("min_target_rear_gap_m", legality_cfg.get("min_rear_gap_m", 10.0))
        )
        self.max_target_rear_closing_speed_ms = float(
            shield_cfg.get("max_target_rear_closing_speed_ms", legality_cfg.get("max_speed_diff_ms", 8.0))
        )
        self.ttc_cap_s = float(flagship_cfg.get("ttc_cap_s", 10.0))
        self.hard_brake_idx = int(shield_cfg.get("hard_brake_idx", 0))
        self.soft_brake_idx = int(shield_cfg.get("soft_brake_idx", 1))
        self.accel_values = list(accel_values)

    def apply(
        self,
        *,
        proposed_accel_idx: int,
        proposed_lateral: int,
        legality_applied_lateral: int,
        same_lane_ttc_s: float,
        target_lane_ttc_front_s: float,
        target_lane_ttc_rear_s: float,
        target_lane_front_gap_m: float | None = None,
        target_lane_rear_gap_m: float | None = None,
        target_lane_rear_relative_speed_ms: float | None = None,
    ) -> ShieldDecision:
        final_accel_idx = int(proposed_accel_idx)
        final_lateral = int(legality_applied_lateral)
        reason_codes: list[str] = []

        if self.enabled:
            if float(same_lane_ttc_s) < self.emergency_ttc_s:
                reason_codes.append("same_lane_emergency_ttc")
                recovery_candidate = (
                    int(proposed_lateral) != 0
                    and int(legality_applied_lateral) != 0
                    and int(proposed_lateral) == int(legality_applied_lateral)
                )
                preservation_reasons = (
                    self._lateral_recovery_preservation_reject_reasons(
                        same_lane_ttc_s=same_lane_ttc_s,
                        target_lane_ttc_front_s=target_lane_ttc_front_s,
                        target_lane_ttc_rear_s=target_lane_ttc_rear_s,
                        target_lane_front_gap_m=target_lane_front_gap_m,
                        target_lane_rear_gap_m=target_lane_rear_gap_m,
                        target_lane_rear_relative_speed_ms=target_lane_rear_relative_speed_ms,
                    )
                    if recovery_candidate
                    else ["same_lane_emergency_keep_lane_or_illegal_lateral"]
                )
                if recovery_candidate and not preservation_reasons:
                    reason_codes.append("lateral_recovery_preserved_under_same_lane_emergency")
                else:
                    final_accel_idx = min(final_accel_idx, self.hard_brake_idx)
                    reason_codes.extend(preservation_reasons)
                    if any(
                        reason
                        in {
                            "target_lane_ttc_block",
                            "unsafe_target_front_gap",
                            "unsafe_target_rear_gap",
                            "unsafe_target_rear_closing_speed",
                        }
                        for reason in preservation_reasons
                    ):
                        final_lateral = 0
            elif float(same_lane_ttc_s) < self.caution_ttc_s:
                final_accel_idx = min(final_accel_idx, self.soft_brake_idx)
                reason_codes.append("same_lane_caution_ttc")

            target_lane_min_ttc = min(float(target_lane_ttc_front_s), float(target_lane_ttc_rear_s))
            if final_lateral != 0 and target_lane_min_ttc < self.target_lane_ttc_s:
                final_lateral = 0
                final_accel_idx = min(final_accel_idx, self.soft_brake_idx)
                if "target_lane_ttc_block" not in reason_codes:
                    reason_codes.append("target_lane_ttc_block")

        longitudinal_override = abs(float(self.accel_values[final_accel_idx]) - float(self.accel_values[proposed_accel_idx]))
        lateral_override = int(final_lateral != legality_applied_lateral)
        composite_override = float(longitudinal_override + lateral_override)
        intervened = bool(final_accel_idx != proposed_accel_idx or lateral_override)
        if final_lateral == 0:
            post_shield_ttc_raw_s = float(same_lane_ttc_s)
        else:
            post_shield_ttc_raw_s = float(min(float(target_lane_ttc_front_s), float(target_lane_ttc_rear_s)))
        prevented_collision_proxy = int(intervened and bool(reason_codes))
        return ShieldDecision(
            accel_idx=final_accel_idx,
            lateral_action=final_lateral,
            intervened=intervened,
            longitudinal_override_magnitude_ms2=float(longitudinal_override),
            lateral_override_flag=lateral_override,
            composite_override_magnitude=composite_override,
            post_shield_ttc_raw_s=post_shield_ttc_raw_s,
            post_shield_ttc_capped_s=cap_ttc(post_shield_ttc_raw_s, self.ttc_cap_s),
            prevented_collision_proxy=prevented_collision_proxy,
            reason_codes=reason_codes,
        )

    def _lateral_recovery_preservation_reject_reasons(
        self,
        *,
        same_lane_ttc_s: float,
        target_lane_ttc_front_s: float,
        target_lane_ttc_rear_s: float,
        target_lane_front_gap_m: float | None,
        target_lane_rear_gap_m: float | None,
        target_lane_rear_relative_speed_ms: float | None,
    ) -> list[str]:
        values = (
            target_lane_ttc_front_s,
            target_lane_ttc_rear_s,
            target_lane_front_gap_m,
            target_lane_rear_gap_m,
            target_lane_rear_relative_speed_ms,
        )
        if any(not self._present_number(value) for value in values):
            return ["missing_target_lane_safety_fields"]

        front_ttc = float(target_lane_ttc_front_s)
        rear_ttc = float(target_lane_ttc_rear_s)
        front_gap = float(target_lane_front_gap_m)
        rear_gap = float(target_lane_rear_gap_m)
        rear_relative_speed = float(target_lane_rear_relative_speed_ms)
        reasons: list[str] = []

        if front_ttc < self.target_lane_ttc_s or rear_ttc < self.target_lane_ttc_s:
            reasons.append("target_lane_ttc_block")
        if front_gap < self.min_target_front_gap_m:
            reasons.append("unsafe_target_front_gap")
        if rear_gap < self.min_target_rear_gap_m:
            reasons.append("unsafe_target_rear_gap")
        if rear_relative_speed > self.max_target_rear_closing_speed_ms:
            reasons.append("unsafe_target_rear_closing_speed")
        if min(front_ttc, rear_ttc) <= float(same_lane_ttc_s):
            reasons.append("target_lane_ttc_block")
        return list(dict.fromkeys(reasons))

    @staticmethod
    def _present_number(value: float | None) -> bool:
        if value is None:
            return False
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            return False
        return not math.isnan(numeric)
