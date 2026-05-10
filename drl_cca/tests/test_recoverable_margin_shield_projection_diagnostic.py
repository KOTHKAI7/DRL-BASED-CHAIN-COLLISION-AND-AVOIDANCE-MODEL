from __future__ import annotations

import unittest

from safety.safety_shield import SafetyShield


class RecoverableMarginShieldProjectionDiagnosticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.shield = SafetyShield(_config(), [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0])

    def test_residual_geometry_preserves_ranked_lateral_recovery_action(self) -> None:
        decision = self.shield.apply(
            proposed_accel_idx=3,
            proposed_lateral=2,
            legality_applied_lateral=2,
            same_lane_ttc_s=0.9207156702049494,
            target_lane_ttc_front_s=float("inf"),
            target_lane_ttc_rear_s=float("inf"),
            target_lane_front_gap_m=200.0,
            target_lane_rear_gap_m=200.0,
            target_lane_rear_relative_speed_ms=0.0,
        )

        self.assertFalse(decision.intervened)
        self.assertEqual(
            decision.reason_codes,
            ["same_lane_emergency_ttc", "lateral_recovery_preserved_under_same_lane_emergency"],
        )
        self.assertEqual(decision.accel_idx, 3)
        self.assertEqual(decision.lateral_action, 2)
        self.assertEqual(decision.lateral_override_flag, 0)
        self.assertEqual(decision.post_shield_ttc_raw_s, float("inf"))

    def test_keep_lane_same_lane_emergency_still_hard_brakes(self) -> None:
        decision = self._apply(proposed_lateral=0, legality_applied_lateral=0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("same_lane_emergency_ttc", decision.reason_codes)

    def test_unsafe_target_front_ttc_blocks_lateral_exception(self) -> None:
        decision = self._apply(target_lane_ttc_front_s=1.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("target_lane_ttc_block", decision.reason_codes)

    def test_unsafe_target_rear_ttc_blocks_lateral_exception(self) -> None:
        decision = self._apply(target_lane_ttc_rear_s=1.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("target_lane_ttc_block", decision.reason_codes)

    def test_unsafe_target_front_gap_blocks_lateral_exception(self) -> None:
        decision = self._apply(target_lane_front_gap_m=5.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("unsafe_target_front_gap", decision.reason_codes)

    def test_unsafe_target_rear_gap_blocks_lateral_exception(self) -> None:
        decision = self._apply(target_lane_rear_gap_m=5.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("unsafe_target_rear_gap", decision.reason_codes)

    def test_missing_target_lane_fields_defaults_to_conservative_hard_brake(self) -> None:
        decision = self.shield.apply(
            proposed_accel_idx=3,
            proposed_lateral=2,
            legality_applied_lateral=2,
            same_lane_ttc_s=0.9,
            target_lane_ttc_front_s=float("inf"),
            target_lane_ttc_rear_s=float("inf"),
        )

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 2)
        self.assertIn("missing_target_lane_safety_fields", decision.reason_codes)

    def test_non_emergency_caution_behavior_is_unchanged(self) -> None:
        decision = self._apply(same_lane_ttc_s=2.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 1)
        self.assertEqual(decision.lateral_action, 2)
        self.assertEqual(decision.reason_codes, ["same_lane_caution_ttc"])

    def test_target_rear_closing_dangerously_blocks_lateral_exception(self) -> None:
        decision = self._apply(target_lane_rear_relative_speed_ms=9.0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("unsafe_target_rear_closing_speed", decision.reason_codes)

    def test_illegal_lateral_after_legality_defaults_to_hard_brake(self) -> None:
        decision = self._apply(proposed_lateral=2, legality_applied_lateral=0)

        self.assertTrue(decision.intervened)
        self.assertEqual(decision.accel_idx, 0)
        self.assertEqual(decision.lateral_action, 0)
        self.assertIn("same_lane_emergency_ttc", decision.reason_codes)

    def _apply(self, **overrides):
        kwargs = {
            "proposed_accel_idx": 3,
            "proposed_lateral": 2,
            "legality_applied_lateral": 2,
            "same_lane_ttc_s": 0.9,
            "target_lane_ttc_front_s": float("inf"),
            "target_lane_ttc_rear_s": float("inf"),
            "target_lane_front_gap_m": 200.0,
            "target_lane_rear_gap_m": 200.0,
            "target_lane_rear_relative_speed_ms": 0.0,
        }
        kwargs.update(overrides)
        return self.shield.apply(**kwargs)


def _config() -> dict:
    return {
        "env": {
            "flagship": {"ttc_cap_s": 10.0},
            "shield": {
                "enabled": True,
                "emergency_ttc_s": 1.5,
                "caution_ttc_s": 2.5,
                "target_lane_ttc_s": 2.0,
                "min_target_front_gap_m": 8.0,
                "min_target_rear_gap_m": 10.0,
                "max_target_rear_closing_speed_ms": 8.0,
                "hard_brake_idx": 0,
                "soft_brake_idx": 1,
            },
        }
    }


if __name__ == "__main__":
    unittest.main()
