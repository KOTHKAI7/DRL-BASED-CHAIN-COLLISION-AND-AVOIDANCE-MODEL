from __future__ import annotations

import types
import unittest

from envs.sumo_env import SumoHighwayEnv


class CommCandidateScreenTests(unittest.TestCase):
    def _make_env(self) -> SumoHighwayEnv:
        env = object.__new__(SumoHighwayEnv)
        env.metric_thresholds = {
            "critical_comm_ttc_s": 2.0,
            "hazard_expiry_ms": 500.0,
            "stale_recovery_age_ms": 250.0,
        }
        env.flagship_packet_age_cap_ms = 500.0
        env.flagship_ttc_cap_s = 10.0
        env.controlled_agent_ids = ["V0", "V1", "V2"]
        env.norm_cfg = {"d_max": 200.0}
        env.channel = types.SimpleNamespace(max_delay_ms=100.0)
        return env

    def _lane(self, *, front_ttc: float = float("inf"), rear_ttc: float = float("inf")) -> dict:
        return {
            "front_ttc_s": float(front_ttc),
            "rear_ttc_s": float(rear_ttc),
            "front_gap_m": 25.0,
            "rear_gap_m": 25.0,
            "front_rel_speed_ms": 0.0,
            "rear_rel_speed_ms": 0.0,
            "front_id": None,
            "rear_id": None,
        }

    def _context(
        self,
        *,
        dominant_hazard: str = "status",
        rear_critical: float = 0.0,
        lane_critical: float = 0.0,
        critical_event: float = 0.0,
        same_front_ttc: float = float("inf"),
        merge_ttc: float = float("inf"),
        acceleration: float = 0.0,
        lane_index: int = 1,
    ) -> dict:
        return {
            "x": 0.0,
            "speed": 20.0,
            "acceleration": float(acceleration),
            "lane_index": int(lane_index),
            "left_lane_exists": True,
            "right_lane_exists": True,
            "same_lane": self._lane(front_ttc=same_front_ttc, rear_ttc=float("inf")),
            "left_lane": self._lane(front_ttc=merge_ttc, rear_ttc=merge_ttc),
            "right_lane": self._lane(front_ttc=merge_ttc, rear_ttc=merge_ttc),
            "occupancy_left": 0.0,
            "occupancy_current": 0.0,
            "occupancy_right": 0.0,
            "primary_sender_id": None,
            "two_hop_upstream_id": None,
            "two_hop_brake_wave": 0.0,
            "primary_metrics": {},
            "channel_confidence": 0.0,
            "hazard_summary": {
                "rear_end_risk_label": float(rear_critical),
                "lane_change_risk_label": float(lane_critical),
                "rear_critical": float(rear_critical),
                "lane_critical": float(lane_critical),
                "critical_event": float(critical_event),
                "dominant_hazard_type": str(dominant_hazard),
            },
            "position": (0.0, 0.0, 0.0),
        }

    def _pair_metrics(
        self,
        *,
        quality: float = 0.9,
        delay_ms: float = 80.0,
        packet_age_ms: float = 100.0,
        history_available: bool = False,
    ) -> dict:
        return {
            "packet_quality": float(quality),
            "delay": float(delay_ms),
            "latency_ms": float(delay_ms),
            "packet_age": float(packet_age_ms),
            "packet_age_raw_ms": float(packet_age_ms),
            "message_history_available": bool(history_available),
        }

    def test_screen_suppresses_send_without_valid_receiver(self) -> None:
        env = self._make_env()
        pre_context = {
            "V0": self._context(dominant_hazard="rear_end", rear_critical=1.0, critical_event=1.0, same_front_ttc=1.1, acceleration=-3.0),
            "V1": self._context(dominant_hazard="status", rear_critical=0.0, critical_event=0.0, same_front_ttc=4.0),
            "V2": self._context(dominant_hazard="status", rear_critical=0.0, critical_event=0.0, same_front_ttc=5.0),
        }
        pair_metrics = {
            ("V1", "V0"): self._pair_metrics(quality=0.95),
            ("V2", "V0"): self._pair_metrics(quality=0.75),
        }
        effective_send, packet, debug = env._receiver_targeted_send_screen(
            sender_id="V0",
            proposed_comm=1,
            semantic_packet={"send": 1, "message_class": "status", "hazard_type": "rear_end"},
            pair_metrics=pair_metrics,
            pre_context=pre_context,
        )
        self.assertEqual(effective_send, 0)
        self.assertEqual(packet["send"], 0)
        self.assertEqual(debug["valid_send_target"], 0.0)
        self.assertEqual(debug["selected_receiver"], None)

    def test_screen_selects_best_valid_receiver(self) -> None:
        env = self._make_env()
        pre_context = {
            "V0": self._context(dominant_hazard="rear_end", rear_critical=1.0, critical_event=1.0, same_front_ttc=1.1, acceleration=-3.0),
            "V1": self._context(dominant_hazard="rear_end", rear_critical=1.0, critical_event=1.0, same_front_ttc=1.0),
            "V2": self._context(dominant_hazard="rear_end", rear_critical=1.0, critical_event=1.0, same_front_ttc=1.4),
        }
        pair_metrics = {
            ("V1", "V0"): self._pair_metrics(quality=0.95, delay_ms=60.0),
            ("V2", "V0"): self._pair_metrics(quality=0.55, delay_ms=120.0),
        }
        effective_send, packet, debug = env._receiver_targeted_send_screen(
            sender_id="V0",
            proposed_comm=0,
            semantic_packet={"send": 0, "message_class": "none", "hazard_type": "none"},
            pair_metrics=pair_metrics,
            pre_context=pre_context,
        )
        self.assertEqual(effective_send, 1)
        self.assertEqual(packet["send"], 1)
        self.assertEqual(packet["hazard_type"], "rear_end")
        self.assertEqual(debug["valid_send_target"], 1.0)
        self.assertEqual(debug["valid_receiver_count"], 2)
        self.assertEqual(debug["selected_receiver"], "V1")
        self.assertEqual(pair_metrics[("V1", "V0")]["valid_send_candidate"], 1.0)

    def test_stale_recovery_requires_real_history_and_stale_age(self) -> None:
        env = self._make_env()
        pre_context = {
            "V0": self._context(dominant_hazard="status", rear_critical=0.0, lane_critical=0.0, critical_event=1.0, same_front_ttc=1.4),
            "V1": self._context(dominant_hazard="status", rear_critical=0.0, critical_event=1.0, same_front_ttc=1.2, merge_ttc=float("inf"), lane_index=0),
            "V2": self._context(),
        }
        packet = {"send": 1, "message_class": "hazard", "hazard_type": "stale_recovery"}
        pair_metrics = {
            ("V1", "V0"): self._pair_metrics(quality=0.9, delay_ms=90.0, packet_age_ms=300.0, history_available=False),
        }
        effective_send, _, debug = env._receiver_targeted_send_screen(
            sender_id="V0",
            proposed_comm=1,
            semantic_packet=packet,
            pair_metrics=pair_metrics,
            pre_context=pre_context,
        )
        self.assertEqual(effective_send, 0)
        self.assertEqual(debug["valid_send_target"], 0.0)

        pair_metrics = {
            ("V1", "V0"): self._pair_metrics(quality=0.9, delay_ms=90.0, packet_age_ms=300.0, history_available=True),
        }
        effective_send, packet, debug = env._receiver_targeted_send_screen(
            sender_id="V0",
            proposed_comm=1,
            semantic_packet={"send": 1, "message_class": "hazard", "hazard_type": "stale_recovery"},
            pair_metrics=pair_metrics,
            pre_context=pre_context,
        )
        self.assertEqual(effective_send, 1)
        self.assertEqual(packet["hazard_type"], "stale_recovery")
        self.assertEqual(debug["valid_send_target"], 1.0)


if __name__ == "__main__":
    unittest.main()
