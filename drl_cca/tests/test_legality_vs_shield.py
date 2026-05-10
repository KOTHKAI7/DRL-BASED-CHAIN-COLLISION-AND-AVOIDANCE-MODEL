from __future__ import annotations

import unittest

from safety.legality_engine import LaneLegalityEngine
from safety.safety_shield import SafetyShield


class LegalityVsShieldTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = {
            "sumo": {"num_lanes": 3},
            "env": {
                "flagship": {"ttc_cap_s": 10.0, "restrictions": []},
                "legality": {
                    "enabled": True,
                    "front_ttc_threshold_s": 3.0,
                    "rear_ttc_threshold_s": 3.5,
                    "min_front_gap_m": 8.0,
                    "min_rear_gap_m": 10.0,
                    "max_speed_diff_ms": 8.0,
                },
                "shield": {"enabled": True, "emergency_ttc_s": 1.5, "caution_ttc_s": 2.5, "target_lane_ttc_s": 2.0},
            },
        }

    def test_shield_only_changes_longitudinal_after_legality(self) -> None:
        legality = LaneLegalityEngine(self.config)
        shield = SafetyShield(self.config, [-3.0, -1.0, 0.0, 2.0])
        legality_result = legality.evaluate(
            position_x=0.0,
            current_lane=1,
            proposed_lateral=1,
            left_context={"front_ttc_s": 6.0, "rear_ttc_s": 6.0, "front_gap_m": 20.0, "rear_gap_m": 20.0, "front_rel_speed_ms": 0.0, "rear_rel_speed_ms": 0.0},
            right_context={},
        )
        shield_decision = shield.apply(
            proposed_accel_idx=3,
            proposed_lateral=1,
            legality_applied_lateral=1,
            same_lane_ttc_s=1.0,
            target_lane_ttc_front_s=legality_result.target_lane_ttc_front_raw_s,
            target_lane_ttc_rear_s=legality_result.target_lane_ttc_rear_raw_s,
        )
        self.assertTrue(legality_result.is_legal)
        self.assertTrue(shield_decision.intervened)
        self.assertEqual(shield_decision.lateral_override_flag, 0)
        self.assertGreater(shield_decision.longitudinal_override_magnitude_ms2, 0.0)


if __name__ == "__main__":
    unittest.main()
