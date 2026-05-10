from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

import pandas as pd

from scripts.run_blackout_event_timing_trace import (
    DIAGNOSTIC_DIR,
    classify_family,
    cleanup_run_dir,
    read_trace_files,
    summarize_calibration_trace,
    summarize_method_seed_trace,
)


class BlackoutEventTimingTraceTests(unittest.TestCase):
    def test_classifies_reproduced_chirp_event_during_blackout_brake_overlap_as_borderline(self) -> None:
        trace = pd.DataFrame(
            [
                _row(1.0, "V1", ttc=2.4, blackout=True, brake=True),
                _row(
                    1.2,
                    "V1",
                    ttc=0.84,
                    blackout=True,
                    brake=True,
                    near=1,
                    primary=1,
                    raw="accel=5;lateral=1;comm=1",
                    post="accel=0;lateral=0;comm=0",
                ),
            ]
        )

        row = summarize_method_seed_trace(
            trace,
            family="blackout_burst_loss",
            difficulty=4,
            seed=45,
            method="chirp_safegraph_full",
            no_shield_same_seed_primary=True,
            useful_comm_rate=0.0,
            missed_critical_comm_rate=1.0,
            false_comm_rate=0.0,
        )

        self.assertEqual(row["episode_index"], "19")
        self.assertEqual(row["first_primary_event_time"], "1.200")
        self.assertEqual(row["blackout_active_at_first_primary"], "yes")
        self.assertEqual(row["brake_blackout_overlap_at_first_primary"], "yes")
        self.assertEqual(row["raw_post_action_mismatch_before_primary"], "yes")
        self.assertEqual(row["likely_mechanism"], "geometry_timing_borderline")

    def test_classifies_comparator_with_low_ttc_but_no_primary_as_near_boundary(self) -> None:
        trace = pd.DataFrame(
            [
                _row(1.0, "V1", ttc=2.4, blackout=True, brake=True),
                _row(1.2, "V1", ttc=2.85, min_ttc=1.95, blackout=True, brake=True),
            ]
        )

        row = summarize_method_seed_trace(
            trace,
            family="blackout_burst_loss",
            difficulty=4,
            seed=45,
            method="no_agent",
            no_shield_same_seed_primary=False,
            useful_comm_rate=0.0,
            missed_critical_comm_rate=1.0,
            false_comm_rate=0.0,
        )

        self.assertEqual(row["first_primary_event_time"], "")
        self.assertEqual(row["min_ttc"], "1.950000")
        self.assertEqual(row["blackout_active_at_min_ttc"], "yes")
        self.assertEqual(row["likely_mechanism"], "near_boundary_no_primary_event")

    def test_family_collects_more_trace_when_required_events_do_not_reproduce(self) -> None:
        rows = [
            {
                "seed": "45",
                "method": "chirp_safegraph_full",
                "first_primary_event_time": "",
                "likely_mechanism": "near_boundary_no_primary_event",
            },
            {
                "seed": "45",
                "method": "chirp_safegraph_no_shield",
                "first_primary_event_time": "1.200",
                "likely_mechanism": "geometry_timing_borderline",
            },
        ]

        self.assertEqual(classify_family(rows), "collect_more_trace")

    def test_diagnostic_directory_is_isolated_from_confirmatory_runs(self) -> None:
        path_text = str(Path(DIAGNOSTIC_DIR))

        self.assertIn("diagnostics", path_text)
        self.assertIn("blackout_event_timing_trace", path_text)
        self.assertNotIn("runs\\hardened_confirmatory", path_text)

    def test_cleanup_run_dir_tolerates_missing_stale_log(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            (run_dir / "metrics.csv").write_text("x\n1\n", encoding="utf-8")

            cleanup_run_dir(run_dir)

            self.assertFalse((run_dir / "metrics.csv").exists())
            self.assertFalse((run_dir / "run.log").exists())

    def test_read_trace_files_ignores_combined_trace_output(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            run_dir = Path(temp_dir)
            raw = pd.DataFrame([_row(1.0, "V1", ttc=2.0, blackout=False, brake=False)])
            raw.to_csv(run_dir / "blackout_burst_loss_chirp_safegraph_seed_64_trace.csv", index=False)
            raw.assign(source_trace="previous").to_csv(run_dir / "combined_trace.csv", index=False)

            combined = read_trace_files(run_dir, base_seed=45, method="chirp_safegraph_full")

            self.assertEqual(len(combined), 1)
            self.assertEqual(combined.iloc[0]["episode_index"], 19)

    def test_calibration_trace_summary_uses_active_min_ttc_vehicle_initial_geometry(self) -> None:
        trace = pd.DataFrame(
            [
                _row(0.1, "V1", ttc=2.4, blackout=True, brake=True),
                _row(0.1, "V2", ttc=3.1, blackout=True, brake=True),
                _row(0.2, "V1", ttc=1.8, blackout=True, brake=True),
                _row(0.2, "V2", ttc=2.7, blackout=True, brake=True),
            ]
        )
        trace["episode_seed"] = 46
        trace.loc[trace["vehicle_id"] == "V1", "leader_gap"] = [13.0, 12.4]
        trace.loc[trace["vehicle_id"] == "V1", "leader_id"] = "V0"
        trace.loc[trace["vehicle_id"] == "V1", "lane_id"] = 0

        rows = summarize_calibration_trace(trace)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["episode_seed"], "46")
        self.assertEqual(rows[0]["min_ttc_vehicle"], "V1")
        self.assertEqual(rows[0]["initial_lane"], "0")
        self.assertEqual(rows[0]["initial_leader"], "V0")
        self.assertEqual(rows[0]["initial_observed_leader_gap_m"], "13.000000")
        self.assertEqual(rows[0]["blackout_brake_overlap"], "True")
        self.assertEqual(rows[0]["primary_or_ttc_violation_event"], "yes")


def _row(
    sim_time: float,
    vehicle_id: str,
    *,
    ttc: float,
    blackout: bool,
    brake: bool,
    min_ttc: float | None = None,
    primary: int = 0,
    collision: int = 0,
    near: int = 0,
    raw: str = "accel=3;lateral=0;comm=0",
    post: str = "accel=3;lateral=0;comm=0",
) -> dict[str, object]:
    return {
        "episode_index": 19,
        "episode_seed": 64,
        "sim_time": sim_time,
        "vehicle_id": vehicle_id,
        "lane_id": 1,
        "speed": 18.0,
        "acceleration": -4.0 if brake else 0.0,
        "leader_id": "V0",
        "leader_gap": 12.0,
        "relative_speed_to_leader": 10.0,
        "ttc": ttc,
        "min_ttc_so_far": ttc if min_ttc is None else min_ttc,
        "collision_event": collision,
        "near_collision_event": near,
        "primary_safety_event": primary,
        "blackout_active": blackout,
        "blackout_start": 11,
        "blackout_end": 31,
        "brake_event_active": brake,
        "brake_event_time": 12,
        "packet_age": 900.0,
        "shield_action": 1.0 if raw != post else 0.0,
        "raw_action": raw,
        "post_shield_action": post,
        "legality_mask_applied": 0.0,
    }


if __name__ == "__main__":
    unittest.main()
