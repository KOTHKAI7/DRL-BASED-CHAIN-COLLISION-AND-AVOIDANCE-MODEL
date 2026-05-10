from __future__ import annotations

import unittest

from envs.detectors import evaluate_comm_send


class SemanticCommMetricTests(unittest.TestCase):
    def test_useful_comm_requires_all_strict_conditions(self) -> None:
        useful = evaluate_comm_send(
            send_flag=True,
            packet_delivered=True,
            packet_age_ms=120.0,
            receiver_ttc_raw_s=1.0,
            critical_horizon_ttc_s=2.0,
            hazard_expiry_ms=500.0,
            decision_window_open=True,
            hazard_class_matches=True,
            payload_bytes=24,
            critical_event=True,
            emergency_event=True,
        )
        late = evaluate_comm_send(
            send_flag=True,
            packet_delivered=True,
            packet_age_ms=700.0,
            receiver_ttc_raw_s=1.0,
            critical_horizon_ttc_s=2.0,
            hazard_expiry_ms=500.0,
            decision_window_open=True,
            hazard_class_matches=True,
            payload_bytes=24,
            critical_event=True,
            emergency_event=True,
        )
        self.assertEqual(useful.useful, 1)
        self.assertEqual(late.useful, 0)
        self.assertEqual(late.false, 1)
        self.assertEqual(late.missed_critical, 1)


if __name__ == "__main__":
    unittest.main()
