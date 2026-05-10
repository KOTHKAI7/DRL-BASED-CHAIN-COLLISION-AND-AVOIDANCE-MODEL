from __future__ import annotations

import unittest

import pandas as pd

from scripts.extract_hardened_trace_windows import (
    build_trace_windows,
    classify_recoverable_margin_cause,
)
from scripts.extract_hardened_loss_trace_windows import classify_chirp_loss_from_trace
from scripts.review_hardened_loss_diagnostics import (
    compare_dense_smoke_trace_records,
    classify_mixed_shield_action_event,
    classify_mixed_timing_sequence,
    identify_primary_event_episodes,
)
from scripts.analyze_mixed_vehicle_sizes_blocker import (
    build_geometry_tightness_review,
    build_method_geometry_comparison,
    build_shield_horizon_timing,
    classify_mixed_vehicle_sizes_blocker,
)


class TraceWindowExtractorTests(unittest.TestCase):
    def test_extracts_all_method_rows_around_primary_event_window(self) -> None:
        frame = pd.DataFrame(
            [
                _row(0.0, "V0", method="chirp_safegraph_full", ttc=5.0),
                _row(2.0, "V1", method="chirp_safegraph_full", ttc=0.9, primary=1, near=1),
                _row(2.0, "V2", method="chirp_safegraph_full", ttc=4.0),
                _row(5.0, "V0", method="chirp_safegraph_full", ttc=2.0),
                _row(5.2, "V0", method="chirp_safegraph_full", ttc=2.0),
                _row(2.0, "V1", method="no_agent", ttc=3.0),
            ]
        )

        windows = build_trace_windows(frame, "recoverable_margin", half_width_seconds=3.0)
        primary_window = windows[windows["anchor_type"] == "near_collision_event"]

        self.assertEqual(set(primary_window["method"]), {"chirp_safegraph_full"})
        self.assertEqual(set(primary_window["vehicle_id"]), {"V0", "V1", "V2"})
        self.assertNotIn(5.2, set(primary_window["sim_time"]))
        self.assertEqual(set(primary_window["anchor_vehicle_id"]), {"V1"})

    def test_classifies_recoverable_margin_chirp_event_from_logged_fields(self) -> None:
        frame = pd.DataFrame(
            [
                _row(
                    2.0,
                    "V1",
                    method="chirp_safegraph_full",
                    ttc=0.92,
                    gap=15.5,
                    rel_speed=16.9,
                    primary=1,
                    near=1,
                    shield=1,
                    raw="accel=2;lateral=0;comm=1",
                    post="accel=0;lateral=0;comm=0",
                    brake=True,
                ),
                _row(
                    2.1,
                    "V1",
                    method="chirp_safegraph_full",
                    ttc=0.84,
                    gap=13.9,
                    rel_speed=16.6,
                    primary=1,
                    collision=1,
                    shield=1,
                    raw="accel=2;lateral=1;comm=1",
                    post="accel=0;lateral=0;comm=0",
                    brake=True,
                ),
            ]
        )

        classification = classify_recoverable_margin_cause(frame)

        self.assertEqual(classification["primary_classification"], "shield_geometry_interaction")
        self.assertEqual(classification["shield_override_observed"], "yes")
        self.assertEqual(classification["early_termination_artifact"], "no")
        self.assertEqual(classification["legality_masking_classification"], "not_separately_logged")

    def test_classifies_chirp_loss_trace_as_shield_action_interaction(self) -> None:
        frame = pd.DataFrame(
            [
                _row(
                    1.0,
                    "V4",
                    family="dense_heterogeneous",
                    method="chirp_safegraph_full",
                    ttc=0.95,
                    gap=13.0,
                    rel_speed=14.0,
                    primary=1,
                    shield=1,
                    raw="accel=5;lateral=1;comm=2",
                    post="accel=0;lateral=0;comm=2",
                )
            ]
        )

        classification = classify_chirp_loss_from_trace(frame, "dense_heterogeneous")

        self.assertEqual(classification["classification"], "shield_action_interaction")
        self.assertEqual(classification["shield_intervention_observed"], "yes")
        self.assertEqual(classification["raw_post_action_mismatch"], "yes")

    def test_classifies_mixed_size_trace_as_vehicle_type_dynamics_issue(self) -> None:
        frame = pd.DataFrame(
            [
                _row(
                    1.0,
                    "V4",
                    family="mixed_vehicle_sizes",
                    method="chirp_safegraph_full",
                    ttc=0.95,
                    gap=13.0,
                    rel_speed=14.0,
                    primary=1,
                    vehicle_type="car",
                    leader_vehicle_type="truck",
                )
            ]
        )

        classification = classify_chirp_loss_from_trace(frame, "mixed_vehicle_sizes")

        self.assertEqual(classification["classification"], "vehicle-type dynamics issue")
        self.assertEqual(classification["vehicle_type_interaction_observed"], "yes")

    def test_classifies_non_reproduced_chirp_loss_as_exposure_or_cohort_issue(self) -> None:
        frame = pd.DataFrame(
            [
                _row(
                    1.0,
                    "V4",
                    family="dense_heterogeneous",
                    method="chirp_safegraph_full",
                    ttc=830.0,
                    gap=20.0,
                    rel_speed=0.02,
                    raw="accel=5;lateral=0;comm=2",
                    post="accel=5;lateral=0;comm=2",
                )
            ]
        )

        classification = classify_chirp_loss_from_trace(frame, "dense_heterogeneous")

        self.assertEqual(classification["classification"], "exposure/cohort issue")

    def test_classifies_mixed_shield_window_without_overclaiming(self) -> None:
        event = _row(
            0.7,
            "V1",
            family="mixed_vehicle_sizes",
            method="chirp_safegraph_full",
            ttc=0.901,
            gap=6.706,
            rel_speed=7.439,
            near=1,
            primary=1,
            shield=1,
            raw="accel=6;lateral=0;comm=1",
            post="accel=0;lateral=0;comm=0",
            vehicle_type="motorcycle",
            leader_vehicle_type="truck",
        )

        review = classify_mixed_shield_action_event(event, event_index=2)

        self.assertEqual(review["likely_cause"], "mixed_or_uncertain")
        self.assertEqual(review["raw_post_action_mismatch"], "yes")
        self.assertEqual(review["shield_intervention"], "yes")
        self.assertEqual(review["legality_mask_applied"], "no")
        self.assertIn("raw acceleration", review["evidence_summary"])
        self.assertIn("motorcycle behind truck", review["evidence_summary"])

    def test_dense_repro_check_flags_episode_budget_mismatch(self) -> None:
        rows = compare_dense_smoke_trace_records(
            smoke_manifest={
                "phase": "hardened_smoke",
                "seed": "45",
                "command": "python train.py --override training.max_episodes=10 --max-steps 3000",
                "run_dir": "smoke_dir",
            },
            trace_manifest={
                "phase": "hardened_trace",
                "seed": "45",
                "command": "python train.py --override training.max_episodes=1 --override benchmark.trace.enabled=true --max-steps 3000",
                "run_dir": "trace_dir",
            },
            smoke_metrics={
                "episode_count": 10,
                "episode_length_primary": 70.1,
                "evaluation_cohort_count_primary": 5,
                "risk_exposed_vehicle_count_primary": 5,
                "spawn_success_count_primary": 7.9,
            },
            trace_metrics={
                "episode_count": 1,
                "episode_length_primary": 158,
                "evaluation_cohort_count_primary": 5,
                "risk_exposed_vehicle_count_primary": 5,
                "spawn_success_count_primary": 7.0,
            },
        )

        by_field = {row["field"]: row for row in rows}

        self.assertEqual(by_field["seed"]["match"], "yes")
        self.assertEqual(by_field["episode_budget"]["match"], "no")
        self.assertEqual(by_field["trace_mode_enabled"]["match"], "no")
        self.assertEqual(by_field["evaluation_cohort_count"]["match"], "yes")

    def test_identifies_dense_smoke_episodes_with_primary_events(self) -> None:
        metrics = pd.DataFrame(
            [
                {"Episode": 1, "Collision_Rate": 0.0, "Near_Collision_Rate": 0.0},
                {"Episode": 2, "Collision_Rate": 0.003, "Near_Collision_Rate": 0.0},
                {"Episode": 3, "Collision_Rate": 0.0, "Near_Collision_Rate": 0.02},
            ]
        )

        self.assertEqual(identify_primary_event_episodes(metrics), [2, 3])

    def test_classifies_mixed_timing_as_gap_geometry_with_late_shield(self) -> None:
        sequence = pd.DataFrame(
            [
                _row(
                    0.2,
                    "V1",
                    family="mixed_vehicle_sizes",
                    method="chirp_safegraph_full",
                    ttc=1.2,
                    gap=10.8,
                    rel_speed=9.3,
                    shield=1,
                    raw="accel=4;lateral=2;comm=1",
                    post="accel=0;lateral=2;comm=0",
                    vehicle_type="motorcycle",
                    leader_vehicle_type="truck",
                ),
                _row(
                    0.6,
                    "V1",
                    family="mixed_vehicle_sizes",
                    method="chirp_safegraph_full",
                    ttc=0.95,
                    gap=7.45,
                    rel_speed=7.8,
                    shield=1,
                    near=1,
                    primary=1,
                    raw="accel=3;lateral=0;comm=1",
                    post="accel=0;lateral=0;comm=0",
                    vehicle_type="motorcycle",
                    leader_vehicle_type="truck",
                ),
            ]
        )

        classification = classify_mixed_timing_sequence(sequence)

        self.assertEqual(classification["primary_timing_classification"], "gap_geometry_with_late_shield_intervention")
        self.assertEqual(classification["shield_active_before_first_event"], "yes")
        self.assertEqual(classification["raw_action_primary_cause"], "no")

    def test_compares_mixed_methods_on_same_motorcycle_truck_geometry(self) -> None:
        frame = pd.DataFrame(
            [
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="no_agent", ttc=1.214, gap=11.72, rel_speed=9.65, shield=1, post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="no_agent", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, shield=1, post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="heuristic_aeb_ttc", ttc=1.214, gap=11.72, rel_speed=9.65, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="heuristic_aeb_ttc", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=1.214, gap=11.72, rel_speed=9.65, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.2, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=float("inf"), gap=10.79, rel_speed=9.30, shield=1, raw="accel=4;lateral=2;comm=1", post="accel=0;lateral=2;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, shield=1, raw="accel=3;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
            ]
        )

        comparison = build_method_geometry_comparison(frame)
        by_method = {row["method"]: row for row in comparison.to_dict("records")}

        self.assertEqual(set(by_method), {"no_agent", "heuristic_aeb_ttc", "chirp_safegraph_full"})
        self.assertTrue(all(row["same_geometry_as_chirp"] == "yes" for row in by_method.values()))
        self.assertEqual(by_method["chirp_safegraph_full"]["first_shield_intervention_time"], "0.200")
        self.assertEqual(by_method["heuristic_aeb_ttc"]["first_aeb_brake_time"], "0.100")
        self.assertEqual(by_method["chirp_safegraph_full"]["gap_at_first_intervention"], "10.790")

    def test_classifies_mixed_blocker_as_benchmark_starts_too_tight(self) -> None:
        frame = pd.DataFrame(
            [
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="no_agent", ttc=1.214, gap=11.72, rel_speed=9.65, shield=1, post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="no_agent", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, shield=1, post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="heuristic_aeb_ttc", ttc=1.214, gap=11.72, rel_speed=9.65, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="heuristic_aeb_ttc", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.1, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=1.214, gap=11.72, rel_speed=9.65, raw="accel=0;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
                _row(0.2, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=float("inf"), gap=10.79, rel_speed=9.30, shield=1, raw="accel=4;lateral=2;comm=1", post="accel=0;lateral=2;comm=0", vehicle_type="motorcycle"),
                _row(0.6, "V1", family="mixed_vehicle_sizes", method="chirp_safegraph_full", ttc=0.955, gap=7.45, rel_speed=7.80, near=1, primary=1, shield=1, raw="accel=3;lateral=0;comm=1", post="accel=0;lateral=0;comm=0", vehicle_type="motorcycle"),
            ]
        )

        comparison = build_method_geometry_comparison(frame)
        horizon = build_shield_horizon_timing(frame)
        tightness = build_geometry_tightness_review(frame)
        classification = classify_mixed_vehicle_sizes_blocker(comparison, horizon, tightness)

        self.assertEqual(horizon.iloc[0]["first_shield_time"], "0.200")
        self.assertEqual(horizon.iloc[0]["first_shield_ttc"], "1.160")
        self.assertEqual(horizon.iloc[0]["time_from_shield_to_near_collision"], "0.400")
        self.assertTrue(all(row["starts_too_tight_flag"] == "yes" for row in tightness.to_dict("records")))
        self.assertEqual(classification["final_classification"], "benchmark_starts_too_tight")


def _row(
    sim_time: float,
    vehicle_id: str,
    *,
    method: str,
    family: str = "recoverable_margin",
    ttc: float,
    gap: float = 30.0,
    rel_speed: float = 0.0,
    primary: int = 0,
    collision: int = 0,
    near: int = 0,
    shield: int = 0,
    raw: str = "accel=3;lateral=0;comm=0",
    post: str = "accel=3;lateral=0;comm=0",
    brake: bool = False,
    vehicle_type: str = "car",
    leader_vehicle_type: str = "truck",
) -> dict[str, object]:
    return {
        "run_id": f"trace__{family}__{method}",
        "sim_time": sim_time,
        "vehicle_id": vehicle_id,
        "family": family,
        "seed": 45,
        "method": method,
        "lane_id": 0,
        "vehicle_type": vehicle_type,
        "leader_vehicle_type": leader_vehicle_type,
        "speed": 20.0,
        "acceleration": -3.0 if brake else 0.0,
        "leader_id": "V0",
        "leader_gap": gap,
        "relative_speed_to_leader": rel_speed,
        "ttc": ttc,
        "min_ttc_so_far": ttc,
        "lane_change_state": 0,
        "merge_conflict_flag": 0,
        "brake_event_active": brake,
        "blackout_active": False,
        "packet_age": 500.0,
        "shield_action": shield,
        "legality_mask_applied": 0,
        "raw_action": raw,
        "post_shield_action": post,
        "primary_safety_event": primary,
        "collision_event": collision,
        "near_collision_event": near,
        "blackout_start": -1,
        "blackout_end": -1,
        "critical_event_start": 15,
        "critical_event_end": 33,
        "brake_event_time": 29,
        "whether_critical_event_overlaps_blackout": False,
    }


if __name__ == "__main__":
    unittest.main()
