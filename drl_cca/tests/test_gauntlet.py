from __future__ import annotations

import unittest

from envs.sumo_env import SumoHighwayEnv
from scenarios.safety_gauntlet import (
    GAUNTLET_FAMILIES,
    HARD_DISCRIMINATIVE_FAMILIES,
    TRACE_GUIDED_REPAIR_FAMILIES,
    apply_benchmark_overrides,
    apply_gauntlet_family,
    hardened_scenario_delta_rows,
)


class GauntletTests(unittest.TestCase):
    def test_all_named_families_are_supported(self) -> None:
        base = {"sumo": {}, "env": {"flagship": {}}, "channel": {}, "benchmark": {}}
        for family in GAUNTLET_FAMILIES:
            updated = apply_gauntlet_family(base, family, difficulty=2)
            self.assertEqual(updated["benchmark"]["suite"], "gauntlet")
            self.assertEqual(updated["benchmark"]["family"], family)
            self.assertEqual(updated["benchmark"]["difficulty"], 2)

    def test_benchmark_override_is_noop_for_standard(self) -> None:
        base = {"benchmark": {"suite": "standard"}, "sumo": {"platoon_size_range": [10, 12]}, "env": {"flagship": {}}, "channel": {}}
        updated = apply_benchmark_overrides(base)
        self.assertEqual(updated["sumo"]["platoon_size_range"], [10, 12])

    def test_priority_families_strengthen_difficulty_two(self) -> None:
        base = {
            "sumo": {
                "platoon_size_range": [20, 35],
                "brake_timestep_range": [30, 180],
                "sudden_brake_event_count": 3,
                "initial_gap_mean_m": 10.0,
                "initial_gap_std_m": 2.0,
                "initial_gap_min_m": 5.0,
                "initial_gap_max_m": 16.0,
            },
            "env": {"flagship": {"packet_age_max_ms": 500.0}},
            "channel": {"latency_ms": [20, 80], "processing_delay_ms": [4, 12], "packet_loss_prob": [0.05, 0.15]},
            "benchmark": {},
        }
        brake_wave = apply_gauntlet_family(base, "brake_wave_platoon", difficulty=2)
        forced_merge = apply_gauntlet_family(base, "forced_merge_workzone", difficulty=2)
        stale = apply_gauntlet_family(base, "stale_message", difficulty=2)

        self.assertLess(brake_wave["sumo"]["initial_gap_mean_m"], base["sumo"]["initial_gap_mean_m"])
        self.assertLess(brake_wave["sumo"]["brake_timestep_range"][0], base["sumo"]["brake_timestep_range"][0])
        self.assertGreater(forced_merge["sumo"]["platoon_size_range"][0], base["sumo"]["platoon_size_range"][0])
        self.assertLess(forced_merge["env"]["flagship"]["restrictions"][0]["x_start"], 650)
        self.assertGreater(stale["channel"]["latency_ms"][0], base["channel"]["latency_ms"][0])
        self.assertGreater(stale["env"]["flagship"]["packet_age_max_ms"], base["env"]["flagship"]["packet_age_max_ms"])
        self.assertTrue(brake_wave["sumo"]["disable_speed_safety_checks"])
        self.assertTrue(forced_merge["sumo"]["disable_speed_safety_checks"])
        self.assertTrue(stale["sumo"]["disable_speed_safety_checks"])

    def test_hard_discriminative_tier_targets_only_zero_zero_families(self) -> None:
        base = {
            "sumo": {
                "platoon_size_range": [20, 35],
                "brake_timestep_range": [30, 180],
                "sudden_brake_event_count": 3,
                "initial_gap_mean_m": 10.0,
                "initial_gap_std_m": 2.0,
                "initial_gap_min_m": 5.0,
                "initial_gap_max_m": 16.0,
                "vehicle_mix": {"car": 0.60, "truck": 0.25, "motorcycle": 0.15},
            },
            "env": {"flagship": {"packet_age_max_ms": 500.0}},
            "channel": {"latency_ms": [20, 80], "processing_delay_ms": [4, 12], "packet_loss_prob": [0.05, 0.15]},
            "benchmark": {},
        }

        for family in HARD_DISCRIMINATIVE_FAMILIES:
            hardened = apply_gauntlet_family(base, family, difficulty=4)
            self.assertEqual(hardened["benchmark"]["difficulty"], 4)
            self.assertEqual(hardened["benchmark"]["gauntlet_label"], "hard_discriminative")
            self.assertEqual(hardened["benchmark"]["evidence_role"], "confirmatory")
            self.assertTrue(hardened["benchmark"]["fairness"]["controlled_agent_warmup_enabled"])
            self.assertEqual(hardened["env"]["multi_agent"]["num_controlled_agents"], 5)
            self.assertTrue(hardened["sumo"]["hard_discriminative_enabled"])
            self.assertLessEqual(hardened["sumo"]["initial_gap_min_m"], 3.5)

        for family in {"brake_wave_platoon", "forced_merge_workzone", "stale_message"}:
            with self.assertRaises(ValueError):
                apply_gauntlet_family(base, family, difficulty=4)

    def test_hard_discriminative_tier_does_not_mutate_difficulty_three(self) -> None:
        base = {
            "sumo": {
                "platoon_size_range": [20, 35],
                "brake_timestep_range": [30, 180],
                "sudden_brake_event_count": 3,
                "initial_gap_mean_m": 10.0,
                "initial_gap_std_m": 2.0,
                "initial_gap_min_m": 5.0,
                "initial_gap_max_m": 16.0,
            },
            "env": {"flagship": {"packet_age_max_ms": 500.0}},
            "channel": {"latency_ms": [20, 80], "processing_delay_ms": [4, 12], "packet_loss_prob": [0.05, 0.15]},
            "benchmark": {},
        }
        d3 = apply_gauntlet_family(base, "aggressive_cut_in", difficulty=3)

        self.assertNotIn("gauntlet_label", d3["benchmark"])
        self.assertNotIn("evidence_role", d3["benchmark"])
        self.assertNotIn("hard_discriminative_enabled", d3["sumo"])

    def test_hardened_scenario_delta_documents_all_target_families(self) -> None:
        rows = hardened_scenario_delta_rows()
        families = {row["family"] for row in rows}
        self.assertEqual(families, set(HARD_DISCRIMINATIVE_FAMILIES))
        self.assertTrue(
            {
                "parameter_name",
                "difficulty_3_value",
                "difficulty_4_value",
                "previous_d4_value",
                "repaired_d4_value",
                "reason_from_trace",
                "rationale",
                "plausibility_check",
                "affected_mechanism",
                "expected_primary_safety_effect",
            }.issubset(rows[0])
        )

    def test_trace_guided_repair_targets_only_allowed_families(self) -> None:
        self.assertEqual(
            set(TRACE_GUIDED_REPAIR_FAMILIES),
            {"blackout_burst_loss", "dense_heterogeneous", "mixed_vehicle_sizes"},
        )

    def test_recoverable_margin_hard_discriminative_settings_remain_frozen(self) -> None:
        base = _base_config()
        recoverable = apply_gauntlet_family(base, "recoverable_margin", difficulty=4)

        self.assertEqual(recoverable["sumo"]["platoon_size_range"], [28, 42])
        self.assertEqual(recoverable["sumo"]["initial_gap_mean_m"], 3.7)
        self.assertEqual(recoverable["sumo"]["initial_gap_min_m"], 3.0)
        self.assertEqual(recoverable["sumo"]["brake_timestep_range"], [10, 32])
        self.assertNotIn("initial_gap_by_index_m", recoverable["sumo"])
        self.assertNotIn("initial_speed_by_index_ms", recoverable["sumo"])

    def test_aggressive_cut_in_hard_discriminative_settings_remain_unchanged(self) -> None:
        base = _base_config()
        aggressive = apply_gauntlet_family(base, "aggressive_cut_in", difficulty=4)

        self.assertEqual(aggressive["sumo"]["platoon_size_range"], [34, 48])
        self.assertEqual(aggressive["sumo"]["initial_gap_mean_m"], 3.9)
        self.assertEqual(aggressive["sumo"]["brake_timestep_range"], [10, 38])
        self.assertEqual(aggressive["sumo"]["lane_pattern"], "alternating_pressure")
        self.assertNotIn("initial_gap_by_index_m", aggressive["sumo"])

    def test_dense_heterogeneous_hard_discriminative_adds_deterministic_local_pressure(self) -> None:
        base = _base_config()
        dense = apply_gauntlet_family(base, "dense_heterogeneous", difficulty=4)

        self.assertEqual(dense["sumo"]["platoon_size_range"], [42, 58])
        self.assertEqual(dense["sumo"]["vehicle_type_by_index"]["0"], "truck")
        self.assertEqual(dense["sumo"]["vehicle_type_by_index"]["2"], "motorcycle")
        self.assertEqual(dense["sumo"]["initial_speed_by_index_ms"]["0"], 16.5)
        self.assertEqual(dense["sumo"]["initial_speed_by_index_ms"]["2"], 25.0)
        self.assertEqual(dense["sumo"]["depart_speed_by_index_ms"]["1"], 16.2)
        self.assertEqual(dense["sumo"]["initial_bumper_gap_by_index_m"]["2"], 8.5)
        self.assertTrue(dense["sumo"]["use_initial_speed_as_depart_speed"])
        self.assertTrue(dense["sumo"]["disable_autonomous_lane_changes"])
        self.assertEqual(dense["sumo"]["reset_warmup_steps"], 1)
        self.assertEqual(dense["sumo"]["prewarmup_steps_before_configure"], 1)
        self.assertEqual(dense["sumo"]["speed_factor_by_type"], {"car": 1.08, "truck": 0.78, "motorcycle": 1.18})

    def test_blackout_burst_loss_hard_discriminative_uses_repaired_timing_gap_geometry(self) -> None:
        base = _base_config()
        blackout = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=4)

        self.assertEqual(blackout["channel"]["packet_loss_prob"], [0.74, 0.94])
        self.assertEqual(blackout["sumo"]["initial_gap_by_index_m"], {"1": 3.0, "2": 3.3, "3": 3.7, "4": 3.6, "5": 4.1})
        self.assertEqual(blackout["sumo"]["initial_bumper_gap_by_index_m"], {"1": 11.0, "2": 6.6, "3": 7.1, "4": 7.2, "5": 7.8})
        self.assertEqual(blackout["sumo"]["initial_speed_by_index_ms"], {"0": 16.5, "1": 24.5, "2": 24.0, "3": 23.2, "4": 23.5, "5": 22.8})
        self.assertEqual(blackout["sumo"]["depart_speed_by_index_ms"], {"0": 16.5, "1": 16.0, "2": 16.0, "3": 16.0, "4": 16.0, "5": 16.0})
        self.assertTrue(blackout["sumo"]["use_initial_speed_as_depart_speed"])
        self.assertTrue(blackout["sumo"]["disable_autonomous_lane_changes"])
        self.assertEqual(blackout["sumo"]["reset_warmup_steps"], 1)
        self.assertEqual(blackout["sumo"]["prewarmup_steps_before_configure"], 1)
        self.assertEqual(blackout["sumo"]["brake_timestep_range"], [9, 24])
        self.assertEqual(blackout["sumo"]["brake_duration_range"], [20, 34])
        self.assertEqual(blackout["sumo"]["brake_target_speed_range_ms"], [0.0, 0.8])
        self.assertEqual(blackout["sumo"]["brake_event_spacing_steps"], 5)

    def test_blackout_d4_exposes_same_lane_risk_follower_behind_braking_leader(self) -> None:
        base = _base_config()
        blackout = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=4)

        self.assertEqual(blackout["sumo"]["vehicle_type_by_index"]["0"], "truck")
        self.assertEqual(blackout["sumo"]["depart_lane_by_index"]["0"], 0)
        self.assertEqual(blackout["sumo"]["depart_lane_by_index"]["1"], 0)
        self.assertLess(
            blackout["sumo"]["initial_speed_by_index_ms"]["0"],
            blackout["sumo"]["initial_speed_by_index_ms"]["1"],
        )
        self.assertGreaterEqual(blackout["sumo"]["initial_bumper_gap_by_index_m"]["1"], 10.0)
        self.assertLessEqual(blackout["sumo"]["initial_bumper_gap_by_index_m"]["1"], 12.0)
        self.assertLessEqual(blackout["sumo"]["initial_bumper_gap_by_index_m"]["2"], 7.0)

    def test_blackout_repair_is_limited_to_difficulty_four(self) -> None:
        base = _base_config()
        d2 = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=2)
        d3 = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=3)

        self.assertEqual(d2["channel"]["packet_loss_prob"], [0.35, 0.6075])
        self.assertEqual(d3["channel"]["packet_loss_prob"], [0.35, 0.7875])
        for repaired in (d2, d3):
            self.assertNotIn("initial_gap_by_index_m", repaired["sumo"])
            self.assertNotIn("initial_bumper_gap_by_index_m", repaired["sumo"])
            self.assertNotIn("initial_speed_by_index_ms", repaired["sumo"])
            self.assertNotIn("depart_speed_by_index_ms", repaired["sumo"])
            self.assertNotIn("use_initial_speed_as_depart_speed", repaired["sumo"])
            self.assertNotIn("disable_autonomous_lane_changes", repaired["sumo"])
            self.assertNotIn("reset_warmup_steps", repaired["sumo"])
            self.assertNotIn("prewarmup_steps_before_configure", repaired["sumo"])
            self.assertNotIn("gauntlet_label", repaired["benchmark"])

    def test_blackout_repair_preserves_method_invariant_exposure_metadata(self) -> None:
        base = _base_config()
        blackout = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=4)

        self.assertEqual(blackout["benchmark"]["gauntlet_label"], "hard_discriminative")
        self.assertEqual(blackout["benchmark"]["evidence_role"], "confirmatory")
        self.assertTrue(blackout["benchmark"]["fairness"]["controlled_agent_warmup_enabled"])
        self.assertEqual(blackout["env"]["multi_agent"]["num_controlled_agents"], 5)
        self.assertTrue(blackout["sumo"]["hard_discriminative_enabled"])

    def test_mixed_vehicle_sizes_repair_relaxes_initial_motorcycle_truck_geometry_only(self) -> None:
        base = _base_config()
        mixed = apply_gauntlet_family(base, "mixed_vehicle_sizes", difficulty=4)

        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["0"], "truck")
        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["1"], "motorcycle")
        self.assertEqual(mixed["sumo"]["depart_lane_by_index"]["0"], 0)
        self.assertEqual(mixed["sumo"]["depart_lane_by_index"]["1"], 0)
        self.assertGreaterEqual(mixed["sumo"]["initial_bumper_gap_by_index_m"]["1"], 13.5)
        self.assertLessEqual(mixed["sumo"]["initial_bumper_gap_by_index_m"]["1"], 15.5)
        self.assertLessEqual(mixed["sumo"]["initial_speed_by_index_ms"]["1"] - mixed["sumo"]["initial_speed_by_index_ms"]["0"], 9.0)
        self.assertEqual(mixed["sumo"]["depart_speed_by_index_ms"]["1"], 16.0)
        self.assertTrue(mixed["sumo"]["use_initial_speed_as_depart_speed"])
        self.assertTrue(mixed["sumo"]["disable_autonomous_lane_changes"])
        self.assertEqual(mixed["sumo"]["reset_warmup_steps"], 1)
        self.assertEqual(mixed["sumo"]["initial_gap_by_index_m"]["2"], 4.0)
        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["3"], "truck")
        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["5"], "motorcycle")

    def test_mixed_vehicle_sizes_difficulty_two_and_three_remain_unchanged(self) -> None:
        base = _base_config()
        d2 = apply_gauntlet_family(base, "mixed_vehicle_sizes", difficulty=2)
        d3 = apply_gauntlet_family(base, "mixed_vehicle_sizes", difficulty=3)

        for repaired in (d2, d3):
            self.assertEqual(repaired["sumo"]["vehicle_mix"], {"car": 0.40, "truck": 0.45, "motorcycle": 0.15})
            self.assertEqual(repaired["sumo"]["platoon_size_range"], [22, 36])
            self.assertNotIn("initial_gap_by_index_m", repaired["sumo"])
            self.assertNotIn("initial_bumper_gap_by_index_m", repaired["sumo"])
            self.assertNotIn("initial_speed_by_index_ms", repaired["sumo"])
            self.assertNotIn("depart_speed_by_index_ms", repaired["sumo"])
            self.assertNotIn("gauntlet_label", repaired["benchmark"])

    def test_gauntlet_overrides_preserve_agent_shield_and_legality_configs(self) -> None:
        base = _base_config()
        base["agent"] = {"type": "chirp_safegraph", "chirp_safegraph": {"hidden_dim": 32}}
        base["env"]["shield"] = {"enabled": True, "emergency_ttc_s": 1.5}
        base["env"]["legality"] = {"enabled": True, "front_ttc_threshold_s": 3.0}

        mixed = apply_gauntlet_family(base, "mixed_vehicle_sizes", difficulty=4)

        self.assertEqual(mixed["agent"], base["agent"])
        self.assertEqual(mixed["env"]["shield"], base["env"]["shield"])
        self.assertEqual(mixed["env"]["legality"], base["env"]["legality"])

    def test_trace_guided_repair_adds_mechanism_specific_knobs(self) -> None:
        base = _base_config()
        blackout = apply_gauntlet_family(base, "blackout_burst_loss", difficulty=4)
        dense = apply_gauntlet_family(base, "dense_heterogeneous", difficulty=4)
        mixed = apply_gauntlet_family(base, "mixed_vehicle_sizes", difficulty=4)

        self.assertLess(blackout["sumo"]["initial_gap_mean_m"], 4.2)
        self.assertGreater(
            blackout["sumo"]["initial_speed_by_index_ms"]["1"],
            blackout["sumo"]["initial_speed_by_index_ms"]["0"],
        )
        self.assertLessEqual(blackout["sumo"]["brake_timestep_range"][0], 11)

        self.assertEqual(dense["sumo"]["depart_lane_by_index"]["4"], 0)
        self.assertEqual(dense["sumo"]["vehicle_type_by_index"]["3"], "truck")
        self.assertGreater(dense["sumo"]["initial_speed_by_index_ms"]["4"], dense["sumo"]["initial_speed_by_index_ms"]["3"])
        self.assertIn("4", dense["sumo"]["initial_gap_by_index_m"])

        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["3"], "truck")
        self.assertEqual(mixed["sumo"]["vehicle_type_by_index"]["5"], "motorcycle")
        self.assertGreater(mixed["sumo"]["initial_speed_by_index_ms"]["4"], mixed["sumo"]["initial_speed_by_index_ms"]["3"])
        self.assertIn("truck", mixed["sumo"]["vtype_overrides"])

    def test_trace_guided_delta_marks_new_repair_knobs_as_not_set_before_repair(self) -> None:
        rows = {
            (row["family"], row["parameter_name"]): row
            for row in hardened_scenario_delta_rows()
        }

        self.assertEqual(
            rows[("blackout_burst_loss", "sumo.initial_speed_by_index_ms")]["previous_d4_value"],
            {"0": 17.5, "1": 25.5, "2": 25.0, "3": 24.0, "4": 24.5, "5": 23.5},
        )
        self.assertEqual(rows[("dense_heterogeneous", "sumo.depart_lane_by_index")]["previous_d4_value"], "not_set")
        self.assertEqual(rows[("mixed_vehicle_sizes", "sumo.vehicle_type_by_index")]["previous_d4_value"], "not_set")

    def test_blackout_delta_records_geometry_timing_repair_reason(self) -> None:
        rows = [
            row for row in hardened_scenario_delta_rows()
            if row["family"] == "blackout_burst_loss"
        ]

        self.assertTrue(rows)
        self.assertTrue(any(row["parameter_name"] == "sumo.initial_gap_by_index_m" for row in rows))
        self.assertTrue(any(row["parameter_name"] == "sumo.brake_duration_range" for row in rows))
        self.assertTrue(all("geometry_timing_borderline" in row["reason_from_trace"] for row in rows))
        self.assertTrue(all("blackout_brake_overlap" in row["reason_from_trace"] for row in rows))
        self.assertTrue(all("dynamic_cohort_decoupling_with_insufficient_closing_pressure" in row["reason_from_trace"] for row in rows))
        self.assertTrue(all("observed_v2_gap_32_54m" in row["reason_from_trace"] for row in rows))
        self.assertTrue(all("align_risk_exposed_follower_with_braking_leader" in row["reason_from_trace"] for row in rows))
        self.assertTrue(all("repair_blackout_dynamic_coupling_next" in row["reason_from_trace"] for row in rows))

    def test_mixed_vehicle_sizes_delta_records_benchmark_starts_too_tight_reason(self) -> None:
        rows = [
            row for row in hardened_scenario_delta_rows()
            if row["family"] == "mixed_vehicle_sizes"
        ]

        self.assertTrue(rows)
        self.assertTrue(all("benchmark_starts_too_tight" in row["reason_from_trace"] for row in rows))
        self.assertTrue(any(row["parameter_name"] == "sumo.initial_gap_by_index_m" for row in rows))

    def test_hardened_spawn_spacing_uses_valid_min_gap_guardrail(self) -> None:
        self.assertTrue(SumoHighwayEnv._spawn_spacing_is_valid("car", 3.2, 1.0))
        self.assertFalse(SumoHighwayEnv._spawn_spacing_is_valid("truck", 1.0, 1.0))

    def test_bumper_gap_spawn_geometry_accounts_for_leader_length(self) -> None:
        self.assertEqual(SumoHighwayEnv._front_to_front_gap_from_bumper_gap("truck", 13.0), 25.0)
        self.assertEqual(SumoHighwayEnv._front_to_front_gap_from_bumper_gap("car", 7.0), 12.0)
        self.assertTrue(SumoHighwayEnv._bumper_gap_is_valid("truck", 13.0, 0.82))
        self.assertFalse(SumoHighwayEnv._bumper_gap_is_valid("truck", 1.0, 1.0))

    def test_hardened_evaluation_cohort_is_method_invariant(self) -> None:
        env = object.__new__(SumoHighwayEnv)
        env.multi_agent_enabled = True
        env.num_controlled_agents = 5
        env.ego_id = "V4"
        env.lead_id = "V0"

        cohort = env._select_evaluation_cohort(["V0", "V1", "V2", "V3", "V4", "V5", "V6"])

        self.assertEqual(cohort, ["V4", "V1", "V2", "V3", "V5"])

    def test_scaled_driver_sigma_is_clamped_to_sumo_valid_range(self) -> None:
        self.assertEqual(SumoHighwayEnv._scaled_driver_sigma("0.7", 2.0), 1.0)
        self.assertEqual(SumoHighwayEnv._scaled_driver_sigma("0.5", -1.0), 0.0)

    def test_plausible_initial_speed_is_clamped_to_sumo_valid_range(self) -> None:
        self.assertEqual(SumoHighwayEnv._plausible_initial_speed(-1.0), 0.0)
        self.assertEqual(SumoHighwayEnv._plausible_initial_speed(50.0), 33.3)


def _base_config() -> dict:
    return {
        "sumo": {
            "platoon_size_range": [20, 35],
            "brake_timestep_range": [30, 180],
            "sudden_brake_event_count": 3,
            "initial_gap_mean_m": 10.0,
            "initial_gap_std_m": 2.0,
            "initial_gap_min_m": 5.0,
            "initial_gap_max_m": 16.0,
            "vehicle_mix": {"car": 0.60, "truck": 0.25, "motorcycle": 0.15},
        },
        "env": {"flagship": {"packet_age_max_ms": 500.0}},
        "channel": {"latency_ms": [20, 80], "processing_delay_ms": [4, 12], "packet_loss_prob": [0.05, 0.15]},
        "benchmark": {},
    }


if __name__ == "__main__":
    unittest.main()
