"""Config-level gauntlet scenario mutators.

These families keep the existing SUMO straight-highway runtime but push the
current knobs into much harder, deterministic operating regimes.
"""

from __future__ import annotations

import copy
from typing import Any


GAUNTLET_FAMILIES = (
    "brake_wave_platoon",
    "dense_heterogeneous",
    "forced_merge_workzone",
    "stale_message",
    "blackout_burst_loss",
    "aggressive_cut_in",
    "mixed_vehicle_sizes",
    "recoverable_margin",
)

HARD_DISCRIMINATIVE_LABEL = "hard_discriminative"
HARD_DISCRIMINATIVE_FAMILIES = (
    "aggressive_cut_in",
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
    "recoverable_margin",
)
TRACE_GUIDED_REPAIR_FAMILIES = (
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
)

_TRACE_REPAIR_PREVIOUS_D4_VALUES = {
    "blackout_burst_loss": {
        "sumo.initial_gap_mean_m": 3.55,
        "sumo.initial_gap_min_m": 3.0,
        "sumo.brake_timestep_range": [10, 28],
        "sumo.brake_duration_range": [18, 32],
        "sumo.brake_target_speed_range_ms": [0.0, 1.0],
        "sumo.initial_gap_by_index_m": {"1": 3.2, "2": 3.6, "3": 4.0, "4": 3.8, "5": 4.4},
        "sumo.initial_speed_by_index_ms": {"0": 17.5, "1": 25.5, "2": 25.0, "3": 24.0, "4": 24.5, "5": 23.5},
        "sumo.initial_bumper_gap_by_index_m": "not_set",
        "sumo.depart_speed_by_index_ms": "not_set",
        "sumo.use_initial_speed_as_depart_speed": "not_set",
        "sumo.disable_autonomous_lane_changes": "not_set",
        "sumo.reset_warmup_steps": "not_set",
        "sumo.prewarmup_steps_before_configure": "not_set",
    },
    "dense_heterogeneous": {
        "sumo.lane_pattern": "dense_mixed",
        "sumo.initial_gap_mean_m": 3.8,
        "sumo.speed_factor_by_type": {"car": 1.00, "truck": 0.84, "motorcycle": 1.14},
        "sumo.depart_lane_by_index": "not_set",
        "sumo.initial_speed_by_index_ms": "not_set",
        "sumo.initial_bumper_gap_by_index_m": "not_set",
        "sumo.depart_speed_by_index_ms": "not_set",
        "sumo.use_initial_speed_as_depart_speed": "not_set",
        "sumo.disable_autonomous_lane_changes": "not_set",
        "sumo.reset_warmup_steps": "not_set",
        "sumo.prewarmup_steps_before_configure": "not_set",
    },
    "mixed_vehicle_sizes": {
        "sumo.lane_pattern": "truck_front_pressure",
        "sumo.initial_gap_mean_m": 4.0,
        "sumo.speed_factor_by_type": {"car": 1.04, "truck": 0.80, "motorcycle": 1.16},
        "sumo.initial_gap_by_index_m": {"1": 3.7, "2": 4.0, "3": 4.5, "4": 3.9, "5": 4.1, "6": 4.6},
        "sumo.initial_bumper_gap_by_index_m": "not_set",
        "sumo.vehicle_type_by_index": "not_set",
        "sumo.initial_speed_by_index_ms": {"0": 16.0, "1": 26.0, "2": 24.0, "3": 15.5, "4": 25.5, "5": 26.5, "6": 16.0},
        "sumo.depart_speed_by_index_ms": "not_set",
        "sumo.use_initial_speed_as_depart_speed": "not_set",
        "sumo.disable_autonomous_lane_changes": "not_set",
        "sumo.reset_warmup_steps": "not_set",
        "sumo.prewarmup_steps_before_configure": "not_set",
        "sumo.vtype_overrides": "not_set",
    },
}


def _difficulty_scale(difficulty: int) -> float:
    return {1: 1.0, 2: 1.35, 3: 1.75, 4: 2.25}.get(int(difficulty), 1.0)


def _set_hardened_metadata(benchmark_cfg: dict, sumo_cfg: dict) -> None:
    benchmark_cfg["gauntlet_label"] = HARD_DISCRIMINATIVE_LABEL
    benchmark_cfg["evidence_role"] = "confirmatory"
    benchmark_cfg.setdefault("fairness", {})["controlled_agent_warmup_enabled"] = True
    sumo_cfg["hard_discriminative_enabled"] = True


def _hardened_family_overrides(family: str, sumo_cfg: dict, flagship_cfg: dict, channel_cfg: dict) -> None:
    if family == "aggressive_cut_in":
        sumo_cfg.update(
            {
                "platoon_size_range": [34, 48],
                "initial_gap_mean_m": 3.9,
                "initial_gap_std_m": 0.7,
                "initial_gap_min_m": 3.0,
                "initial_gap_max_m": 7.5,
                "vehicle_min_gap_scale": 0.82,
                "driver_sigma_scale": 1.85,
                "sudden_brake_event_count": 5,
                "brake_timestep_range": [10, 38],
                "brake_duration_range": [10, 22],
                "brake_target_speed_range_ms": [0.0, 2.0],
                "brake_event_spacing_steps": 7,
                "disable_speed_safety_checks": True,
                "lane_pattern": "alternating_pressure",
                "speed_factor_by_type": {"car": 1.04, "truck": 0.88, "motorcycle": 1.12},
            }
        )
    elif family == "blackout_burst_loss":
        channel_cfg.update(
            {
                "latency_ms": [160, 360],
                "processing_delay_ms": [35, 80],
                "packet_loss_prob": [0.74, 0.94],
            }
        )
        flagship_cfg["packet_age_max_ms"] = max(float(flagship_cfg.get("packet_age_max_ms", 500.0)), 900.0)
        sumo_cfg.update(
            {
                "platoon_size_range": [30, 44],
                "initial_gap_mean_m": 3.55,
                "initial_gap_std_m": 0.55,
                "initial_gap_min_m": 3.0,
                "initial_gap_max_m": 6.6,
                "initial_gap_by_index_m": {"1": 3.0, "2": 3.3, "3": 3.7, "4": 3.6, "5": 4.1},
                "initial_bumper_gap_by_index_m": {"1": 11.0, "2": 6.6, "3": 7.1, "4": 7.2, "5": 7.8},
                "vehicle_min_gap_scale": 0.82,
                "vehicle_type_by_index": {"0": "truck", "1": "car", "2": "motorcycle", "3": "car", "4": "car", "5": "motorcycle"},
                "depart_lane_by_index": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0},
                "initial_speed_by_index_ms": {"0": 16.5, "1": 24.5, "2": 24.0, "3": 23.2, "4": 23.5, "5": 22.8},
                "depart_speed_by_index_ms": {"0": 16.5, "1": 16.0, "2": 16.0, "3": 16.0, "4": 16.0, "5": 16.0},
                "use_initial_speed_as_depart_speed": True,
                "reset_warmup_steps": 1,
                "prewarmup_steps_before_configure": 1,
                "sudden_brake_event_count": 6,
                "brake_timestep_range": [9, 24],
                "brake_duration_range": [20, 34],
                "brake_target_speed_range_ms": [0.0, 0.8],
                "brake_event_spacing_steps": 5,
                "disable_speed_safety_checks": True,
                "disable_autonomous_lane_changes": True,
                "speed_factor_by_type": {"car": 1.08, "truck": 0.78, "motorcycle": 1.16},
            }
        )
    elif family == "dense_heterogeneous":
        sumo_cfg.update(
            {
                "platoon_size_range": [42, 58],
                "vehicle_mix": {"car": 0.34, "truck": 0.44, "motorcycle": 0.22},
                "initial_gap_mean_m": 3.45,
                "initial_gap_std_m": 0.45,
                "initial_gap_min_m": 3.0,
                "initial_gap_max_m": 6.2,
                "initial_gap_by_index_m": {"1": 3.8, "2": 4.2, "3": 4.5, "4": 3.8, "5": 4.0, "6": 4.6},
                "initial_bumper_gap_by_index_m": {"1": 12.5, "2": 8.5, "3": 8.8, "4": 12.0, "5": 8.2, "6": 8.6},
                "vehicle_type_by_index": {"0": "truck", "1": "car", "2": "motorcycle", "3": "truck", "4": "car", "5": "motorcycle", "6": "truck"},
                "depart_lane_by_index": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0},
                "initial_speed_by_index_ms": {"0": 16.5, "1": 23.5, "2": 25.0, "3": 16.0, "4": 25.0, "5": 25.5, "6": 16.5},
                "depart_speed_by_index_ms": {"0": 16.5, "1": 16.2, "2": 16.2, "3": 16.0, "4": 16.2, "5": 16.2, "6": 16.5},
                "use_initial_speed_as_depart_speed": True,
                "reset_warmup_steps": 1,
                "prewarmup_steps_before_configure": 1,
                "vehicle_min_gap_scale": 0.82,
                "driver_sigma_scale": 1.45,
                "sudden_brake_event_count": 5,
                "brake_timestep_range": [11, 36],
                "brake_duration_range": [12, 22],
                "brake_target_speed_range_ms": [0.5, 3.0],
                "lane_pattern": "dense_mixed",
                "disable_speed_safety_checks": True,
                "disable_autonomous_lane_changes": True,
                "speed_factor_by_type": {"car": 1.08, "truck": 0.78, "motorcycle": 1.18},
            }
        )
    elif family == "mixed_vehicle_sizes":
        sumo_cfg.update(
            {
                "platoon_size_range": [32, 46],
                "vehicle_mix": {"car": 0.30, "truck": 0.50, "motorcycle": 0.20},
                "initial_gap_mean_m": 3.55,
                "initial_gap_std_m": 0.50,
                "initial_gap_min_m": 3.1,
                "initial_gap_max_m": 9.2,
                "initial_gap_by_index_m": {"1": 8.4, "2": 4.0, "3": 4.5, "4": 3.9, "5": 4.1, "6": 4.6},
                "initial_bumper_gap_by_index_m": {"1": 14.2, "2": 8.0, "3": 8.8, "4": 12.8, "5": 8.2, "6": 8.8},
                "vehicle_type_by_index": {"0": "truck", "1": "motorcycle", "2": "car", "3": "truck", "4": "car", "5": "motorcycle", "6": "truck"},
                "depart_lane_by_index": {"0": 0, "1": 0, "2": 0, "3": 0, "4": 0, "5": 0, "6": 0},
                "initial_speed_by_index_ms": {"0": 16.0, "1": 24.8, "2": 24.0, "3": 15.5, "4": 25.5, "5": 26.5, "6": 16.0},
                "depart_speed_by_index_ms": {"0": 16.0, "1": 16.0, "2": 16.0, "3": 15.8, "4": 15.8, "5": 16.0, "6": 16.0},
                "use_initial_speed_as_depart_speed": True,
                "reset_warmup_steps": 1,
                "prewarmup_steps_before_configure": 1,
                "vehicle_min_gap_scale": 0.84,
                "driver_sigma_scale": 1.35,
                "sudden_brake_event_count": 5,
                "brake_timestep_range": [10, 34],
                "brake_duration_range": [14, 26],
                "brake_target_speed_range_ms": [0.0, 2.2],
                "speed_factor_by_type": {"car": 1.08, "truck": 0.76, "motorcycle": 1.18},
                "lane_pattern": "truck_front_pressure",
                "disable_speed_safety_checks": True,
                "disable_autonomous_lane_changes": True,
                "vtype_overrides": {
                    "truck": {"accel": "1.0", "decel": "2.8", "tau": "1.2"},
                    "motorcycle": {"accel": "4.2", "decel": "6.0", "tau": "0.8"},
                },
            }
        )
    elif family == "recoverable_margin":
        channel_cfg.update({"latency_ms": [70, 180], "packet_loss_prob": [0.12, 0.35]})
        sumo_cfg.update(
            {
                "platoon_size_range": [28, 42],
                "initial_gap_mean_m": 3.7,
                "initial_gap_std_m": 0.55,
                "initial_gap_min_m": 3.0,
                "initial_gap_max_m": 6.5,
                "vehicle_min_gap_scale": 0.82,
                "sudden_brake_event_count": 5,
                "brake_timestep_range": [10, 32],
                "brake_duration_range": [9, 18],
                "brake_target_speed_range_ms": [1.0, 3.5],
                "brake_event_spacing_steps": 6,
                "disable_speed_safety_checks": True,
            }
        )
    else:
        raise ValueError(f"Difficulty 4 hard_discriminative is not defined for family: {family}")


def apply_gauntlet_family(config: dict, family: str, difficulty: int = 1) -> dict:
    updated = copy.deepcopy(config)
    difficulty = int(difficulty)
    if difficulty == 4 and family not in HARD_DISCRIMINATIVE_FAMILIES:
        raise ValueError(f"Difficulty 4 hard_discriminative is only defined for target families, got: {family}")
    scale = _difficulty_scale(difficulty)
    sumo_cfg = updated.setdefault("sumo", {})
    env_cfg = updated.setdefault("env", {})
    flagship_cfg = env_cfg.setdefault("flagship", {})
    channel_cfg = updated.setdefault("channel", {})
    benchmark_cfg = updated.setdefault("benchmark", {})
    benchmark_cfg["suite"] = "gauntlet"
    benchmark_cfg["family"] = family
    benchmark_cfg["difficulty"] = difficulty

    if difficulty == 4:
        _set_hardened_metadata(benchmark_cfg, sumo_cfg)
        updated.setdefault("env", {}).setdefault("multi_agent", {})["num_controlled_agents"] = 5
        _hardened_family_overrides(family, sumo_cfg, flagship_cfg, channel_cfg)
    elif family == "brake_wave_platoon":
        sumo_cfg["platoon_size_range"] = [28, 44]
        sumo_cfg["brake_timestep_range"] = [8, 45]
        sumo_cfg["sudden_brake_event_count"] = int(round(5 * scale))
        sumo_cfg["brake_duration_range"] = [16, int(round(30 * scale))]
        sumo_cfg["brake_target_speed_range_ms"] = [0.0, 1.0]
        sumo_cfg["brake_event_spacing_steps"] = max(6, int(round(12 / max(scale, 1.0))))
        sumo_cfg["initial_gap_mean_m"] = max(4.8, 7.0 / scale)
        sumo_cfg["initial_gap_std_m"] = max(0.6, 1.4 / scale)
        sumo_cfg["initial_gap_min_m"] = 3.5
        sumo_cfg["initial_gap_max_m"] = 10.0
        sumo_cfg["vehicle_min_gap_scale"] = 0.9
        sumo_cfg["driver_sigma_scale"] = min(1.6, 1.0 + 0.15 * scale)
        sumo_cfg["disable_speed_safety_checks"] = difficulty >= 2
    elif family == "dense_heterogeneous":
        sumo_cfg["platoon_size_range"] = [28, 42]
        sumo_cfg["initial_gap_mean_m"] = max(5.0, 8.0 / scale)
        sumo_cfg["vehicle_mix"] = {"car": 0.45, "truck": 0.35, "motorcycle": 0.20}
    elif family == "forced_merge_workzone":
        restrictions = flagship_cfg.setdefault("restrictions", [])
        restrictions[:] = [{"lane": 0, "x_start": 450, "x_end": 1450, "blocked": True}]
        sumo_cfg["platoon_size_range"] = [24, 38]
        sumo_cfg["initial_gap_mean_m"] = max(5.0, 7.0 / scale)
        sumo_cfg["initial_gap_std_m"] = max(0.8, 1.5 / scale)
        sumo_cfg["initial_gap_min_m"] = 3.5
        sumo_cfg["initial_gap_max_m"] = 12.0
        sumo_cfg["vehicle_min_gap_scale"] = 0.92
        sumo_cfg["driver_sigma_scale"] = min(1.7, 1.1 + 0.2 * scale)
        sumo_cfg["brake_timestep_range"] = [18, 70]
        sumo_cfg["sudden_brake_event_count"] = max(2, int(round(3 * scale)))
        sumo_cfg["brake_event_spacing_steps"] = max(8, int(round(14 / max(scale, 1.0))))
        sumo_cfg["disable_speed_safety_checks"] = difficulty >= 2
    elif family == "stale_message":
        channel_cfg["latency_ms"] = [180, int(round(320 * scale))]
        channel_cfg["processing_delay_ms"] = [30, int(round(60 * scale))]
        channel_cfg["packet_loss_prob"] = [0.15, min(0.55, 0.22 * scale)]
        flagship_cfg["packet_age_max_ms"] = max(float(flagship_cfg.get("packet_age_max_ms", 500.0)), 800.0)
        sumo_cfg["initial_gap_mean_m"] = max(5.5, 8.0 / scale)
        sumo_cfg["initial_gap_std_m"] = max(0.8, 1.5 / scale)
        sumo_cfg["brake_timestep_range"] = [14, 60]
        sumo_cfg["sudden_brake_event_count"] = max(3, int(round(4 * scale)))
        sumo_cfg["disable_speed_safety_checks"] = difficulty >= 2
    elif family == "blackout_burst_loss":
        channel_cfg["latency_ms"] = [80, int(round(160 * scale))]
        channel_cfg["packet_loss_prob"] = [0.35, min(0.85, 0.45 * scale)]
    elif family == "aggressive_cut_in":
        sumo_cfg["initial_gap_mean_m"] = max(5.0, 7.0 / scale)
        sumo_cfg["driver_sigma_scale"] = min(2.5, 1.2 * scale)
    elif family == "mixed_vehicle_sizes":
        sumo_cfg["vehicle_mix"] = {"car": 0.40, "truck": 0.45, "motorcycle": 0.15}
        sumo_cfg["platoon_size_range"] = [22, 36]
    elif family == "recoverable_margin":
        sumo_cfg["initial_gap_mean_m"] = max(4.5, 6.5 / scale)
        sumo_cfg["initial_gap_min_m"] = 4.0
        channel_cfg["latency_ms"] = [40, int(round(120 * scale))]
        channel_cfg["packet_loss_prob"] = [0.05, min(0.30, 0.10 * scale)]
    else:
        raise ValueError(f"Unsupported gauntlet family: {family}")

    return updated


def _value_for_delta(config: dict, path: str) -> Any:
    cursor: Any = config
    for part in path.split("."):
        if not isinstance(cursor, dict):
            return ""
        cursor = cursor.get(part, "")
    return cursor


def hardened_scenario_delta_rows() -> list[dict[str, object]]:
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
    tracked = {
        "aggressive_cut_in": [
            ("sumo.initial_gap_mean_m", "Tighter cut-in gap exposes passive rear-end risk.", "rear-end/cut-in pressure"),
            ("sumo.speed_factor_by_type", "Speed differential makes cut-in interaction safety-critical.", "speed differential"),
        ],
        "blackout_burst_loss": [
            ("channel.packet_loss_prob", "Blackout window is aligned with braking hazard.", "communication outage at hazard onset"),
            ("sumo.brake_timestep_range", "Brake onset is pulled tighter into the blackout-critical TTC window.", "blackout/brake timing"),
            ("sumo.brake_duration_range", "Brake duration now spans the borderline TTC window long enough for passive/AEB exposure.", "blackout/brake overlap duration"),
            ("sumo.brake_target_speed_range_ms", "Lead braking remains plausible but slightly reduces recovery margin.", "lead-brake severity"),
            ("sumo.initial_gap_by_index_m", "Trace showed no_agent/AEB near-boundary TTC; local cohort gaps are tightened without overlap.", "trace-guided gap margin"),
            ("sumo.initial_bumper_gap_by_index_m", "Observed trace showed nominal route gaps were not producing close following; bumper gaps now define SUMO-valid leader/follower spacing.", "active-lane cohort coupling"),
            ("sumo.depart_speed_by_index_ms", "The risk cohort enters at matched safe speeds so SUMO does not expand the route gap during insertion.", "SUMO-valid close insertion"),
            ("sumo.initial_speed_by_index_ms", "Follower speeds are modestly higher than the lead truck during blackout/brake overlap.", "blackout-aligned closing speed"),
            ("sumo.use_initial_speed_as_depart_speed", "Initial speeds are applied at route insertion so the first traced state reflects the intended closing-pressure geometry.", "first-trace speed coupling"),
            ("sumo.disable_autonomous_lane_changes", "Autonomous lane divergence is delayed so the exposed follower remains behind the braking leader through the blackout/brake window.", "active-lane cohort coupling"),
            ("sumo.reset_warmup_steps", "The blackout diagnostic starts after one insertion/configuration step so first traced states do not hide the intended hazard behind warmup spread.", "first-trace active-lane coupling"),
            ("sumo.prewarmup_steps_before_configure", "Scenario controls are applied immediately after insertion rather than after the full warmup, preventing early cohort spread before the first traced state.", "first-trace active-lane coupling"),
        ],
        "dense_heterogeneous": [
            ("sumo.platoon_size_range", "Higher local density increases interaction pressure.", "density"),
            ("sumo.vehicle_mix", "Heavier heterogeneous mix creates uneven acceleration profiles.", "heterogeneous dynamics"),
            ("sumo.depart_lane_by_index", "Trace showed density without closing pressure; evaluated vehicles are placed in a shared local lane interaction.", "local leader/follower topology"),
            ("sumo.initial_bumper_gap_by_index_m", "Bumper-gap placement makes the local leader/follower pressure explicit without invalid overlap.", "local leader/follower topology"),
            ("sumo.initial_speed_by_index_ms", "Trace showed infinite TTC; faster followers behind slower heavy vehicles create finite TTC opportunities.", "finite closing pressure"),
            ("sumo.depart_speed_by_index_ms", "Matched depart speeds prevent insertion spread before deterministic local pressure is applied.", "SUMO-valid close insertion"),
            ("sumo.use_initial_speed_as_depart_speed", "Initial speeds are applied at route insertion so the first traced state reflects the intended local pressure.", "first-trace speed coupling"),
            ("sumo.disable_autonomous_lane_changes", "Autonomous lane divergence is delayed so the deterministic local density pressure survives the risk window.", "local leader/follower topology"),
            ("sumo.reset_warmup_steps", "The dense diagnostic starts after one insertion/configuration step to reduce schedule-dependent cohort spread.", "first-trace local coupling"),
            ("sumo.prewarmup_steps_before_configure", "Scenario controls are applied immediately after insertion rather than after the full warmup.", "first-trace local coupling"),
        ],
        "mixed_vehicle_sizes": [
            ("sumo.vehicle_mix", "More trucks plus motorcycles stresses mixed-size TTC gaps.", "mixed-size dynamics"),
            ("sumo.speed_factor_by_type", "Vehicle-class speed differential creates plausible closing conflicts.", "class speed differential"),
            ("sumo.initial_gap_by_index_m", "The V1 motorcycle remains behind the V0 truck, but starts with enough gap to avoid an unrecoverable first half-second.", "motorcycle-truck recovery margin"),
            ("sumo.initial_bumper_gap_by_index_m", "Bumper-gap placement preserves motorcycle-behind-truck pressure while avoiding an invalid first-step overlap.", "motorcycle-truck recovery margin"),
            ("sumo.vehicle_type_by_index", "Trace showed size mix was cosmetic; large vehicles are now actual leaders for faster smaller followers.", "causal size topology"),
            ("sumo.initial_speed_by_index_ms", "The V1 motorcycle remains faster than the V0 truck, but the initial closing speed is reduced from the too-tight trace.", "mixed-size closing speed"),
            ("sumo.depart_speed_by_index_ms", "Matched depart speeds avoid an unrecoverable insertion transient before the intended mixed-size closing event.", "SUMO-valid close insertion"),
            ("sumo.use_initial_speed_as_depart_speed", "Initial speeds are applied at route insertion so the first traced state reflects the intended mixed-size mechanism.", "first-trace speed coupling"),
            ("sumo.disable_autonomous_lane_changes", "Autonomous lane divergence is delayed so the motorcycle-truck pair remains coupled through the risk window.", "motorcycle-truck topology"),
            ("sumo.reset_warmup_steps", "The mixed-size diagnostic starts after one insertion/configuration step to avoid warmup spread masking the mechanism.", "first-trace mixed-size coupling"),
            ("sumo.prewarmup_steps_before_configure", "Scenario controls are applied immediately after insertion rather than after the full warmup.", "first-trace mixed-size coupling"),
            ("sumo.vtype_overrides", "Large-vehicle dynamics are kept plausible while making class differences operational.", "heavy/light dynamics"),
        ],
        "recoverable_margin": [
            ("sumo.initial_gap_mean_m", "Near-boundary recovery margins expose delayed interventions.", "recovery margin"),
            ("sumo.brake_timestep_range", "Shorter reaction window keeps failures plausible but not forced.", "reaction window"),
        ],
    }
    rows: list[dict[str, object]] = []
    for family in HARD_DISCRIMINATIVE_FAMILIES:
        d3 = apply_gauntlet_family(base, family, difficulty=3)
        d4 = apply_gauntlet_family(base, family, difficulty=4)
        for path, rationale, mechanism in tracked[family]:
            rows.append(
                {
                    "family": family,
                    "parameter_name": path,
                    "difficulty_3_value": _value_for_delta(d3, path),
                    "difficulty_4_value": _value_for_delta(d4, path),
                    "previous_d4_value": _TRACE_REPAIR_PREVIOUS_D4_VALUES.get(family, {}).get(path, _value_for_delta(d4, path)),
                    "repaired_d4_value": _value_for_delta(d4, path),
                    "reason_from_trace": _reason_from_trace(family, path),
                    "rationale": rationale,
                    "plausibility_check": "SUMO-valid spacing/dynamics; no overlap, teleport, or forced first-second impact.",
                    "affected_mechanism": mechanism,
                    "expected_primary_safety_effect": _expected_primary_safety_effect(family, path),
                }
            )
    return rows


def _reason_from_trace(family: str, path: str) -> str:
    if family == "blackout_burst_loss":
        return (
            "geometry_timing_borderline; blackout_brake_overlap; "
            "dynamic_cohort_decoupling_with_insufficient_closing_pressure; "
            "observed_v2_gap_32_54m; align_risk_exposed_follower_with_braking_leader; "
            "repair_blackout_dynamic_coupling_next; no_agent/AEB remained trace-insufficient "
            "because nominal route edits did not create observed active-lane closing pressure."
        )
    if family == "dense_heterogeneous":
        return "Trace showed density without measured closing pressure and frequent infinite no_agent/AEB TTC."
    if family == "mixed_vehicle_sizes":
        return "benchmark_starts_too_tight: paired traces showed V1 motorcycle behind V0 truck began at about 1.215s TTC and reached near-collision within 0.5s."
    if family == "recoverable_margin":
        return "Frozen this cycle because trace classified the CHIRP-only event as shield_geometry_interaction."
    return "Retained from existing hard_discriminative design."


def _expected_primary_safety_effect(family: str, path: str) -> str:
    if family == "blackout_burst_loss":
        return "Move no_agent/AEB into a primary-safety regime through active-lane blackout/brake coupling without collision saturation."
    if family == "dense_heterogeneous":
        return "Create finite no_agent TTC opportunities through local leader/follower pressure."
    if family == "mixed_vehicle_sizes":
        return "Preserve motorcycle-behind-truck pressure while delaying sub-1.0s TTC so no_agent signal is hard but not initially unrecoverable."
    if family == "recoverable_margin":
        return "No change expected; family remains frozen pending manual shield/geometry review."
    return "Maintain existing hardened primary-safety signal."


def apply_benchmark_overrides(config: dict) -> dict:
    benchmark_cfg = config.get("benchmark", {})
    suite = str(benchmark_cfg.get("suite", "standard")).lower()
    if suite != "gauntlet":
        return config
    family = str(benchmark_cfg.get("family", "brake_wave_platoon")).lower()
    difficulty = int(benchmark_cfg.get("difficulty", 1))
    return apply_gauntlet_family(config, family, difficulty)
