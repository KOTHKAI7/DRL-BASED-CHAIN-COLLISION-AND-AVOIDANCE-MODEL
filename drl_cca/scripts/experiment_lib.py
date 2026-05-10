"""Shared definitions for experiment execution and analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
RUNS_DIR = EXPERIMENTS_DIR / "runs"
RESULTS_DIR = EXPERIMENTS_DIR / "results"
PLOTS_DIR = EXPERIMENTS_DIR / "plots"
MANIFEST_PATH = EXPERIMENTS_DIR / "manifest.csv"
HARDENED_CONFIRMATORY_DIR = EXPERIMENTS_DIR / "hardened_d4_confirmatory"
HARDENED_RUNS_DIR = HARDENED_CONFIRMATORY_DIR / "runs"
HARDENED_RESULTS_DIR = HARDENED_CONFIRMATORY_DIR / "results"
HARDENED_PLOTS_DIR = HARDENED_CONFIRMATORY_DIR / "hardened_plots"
HARDENED_MANIFEST_PATH = HARDENED_CONFIRMATORY_DIR / "hardened_confirmatory_manifest.csv"
HARDENED_GAUNTLET_LABEL = "hard_discriminative"
FULL_GATE_PATH = EXPERIMENTS_DIR / "m4_full_unlock.json"

WSL_REPO = "/home/asusasus/drl_cca"
WSL_EXPERIMENTS = f"{WSL_REPO}/experiments"
WINDOWS_SOURCE = "/mnt/c/Users/Asus/OneDrive/Desktop/minor project/implementation/drl_cca/"

STANDARD_REGIME_OVERRIDES = {
    "baseline": {"regime": "baseline", "latency_ms": "[0,0]", "packet_loss_prob": "[0.0,0.0]"},
    "realistic": {"regime": "realistic", "latency_ms": "[20,80]", "packet_loss_prob": "[0.05,0.15]"},
    "stress": {"regime": "stress", "latency_ms": "[150,300]", "packet_loss_prob": "[0.30,0.50]"},
}

GAUNTLET_FAMILIES = [
    "brake_wave_platoon",
    "dense_heterogeneous",
    "forced_merge_workzone",
    "stale_message",
    "blackout_burst_loss",
    "aggressive_cut_in",
    "mixed_vehicle_sizes",
    "recoverable_margin",
]

PRIORITY_GAUNTLET_FAMILIES = [
    "brake_wave_platoon",
    "forced_merge_workzone",
    "stale_message",
]

HARDENED_TARGET_FAMILIES = [
    "aggressive_cut_in",
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
    "recoverable_margin",
]

MAIN_METHOD_ORDER = [
    "no_agent",
    "heuristic_aeb_ttc",
    "heuristic_mobil_idm",
    "ddqn",
    "bridge_mappo",
    "safe_mappo_full",
    "chirp_safegraph_no_shield",
    "chirp_safegraph_full",
]

CHIRP_ABLATION_METHODS = [
    "chirp_safegraph_full",
    "chirp_no_hazard_predictor",
    "chirp_no_receiver_targeting",
    "chirp_no_comm_aux",
    "chirp_safegraph_no_shield",
    "chirp_fixed_heuristic_comm",
    "chirp_no_legality",
]

LEGACY_RETAINED_METHODS = [
    "safe_mappo_legality_only",
    "safe_mappo_no_shield",
]

METHOD_ORDER = [
    *MAIN_METHOD_ORDER,
    *LEGACY_RETAINED_METHODS,
    "chirp_no_hazard_predictor",
    "chirp_no_receiver_targeting",
    "chirp_no_comm_aux",
    "chirp_fixed_heuristic_comm",
    "chirp_no_legality",
]
STANDARD_REGIME_ORDER = ["baseline", "realistic", "stress"]
SEEDS = [42, 43, 44]
CONFIRMATORY_SEEDS = [45, 46, 47]
SUITE_ORDER = ["standard", "gauntlet"]

PILOT_METHOD_PRIORITY = [
    "chirp_safegraph_full",
    "chirp_safegraph_no_shield",
    "safe_mappo_full",
    "ddqn",
    "heuristic_aeb_ttc",
    "no_agent",
    "bridge_mappo",
    "heuristic_mobil_idm",
    "safe_mappo_legality_only",
    "safe_mappo_no_shield",
]
PILOT_STANDARD_CASES = [{"suite": "standard", "regime": "realistic"}]
PILOT_GAUNTLET_CASES = [
    {"suite": "gauntlet", "family": "brake_wave_platoon", "difficulty": 2, "regime": "realistic"},
    {"suite": "gauntlet", "family": "forced_merge_workzone", "difficulty": 2, "regime": "realistic"},
    {"suite": "gauntlet", "family": "stale_message", "difficulty": 2, "regime": "realistic"},
]

TRAINING_METHODS = {
    "ddqn",
    "bridge_mappo",
    "safe_mappo_full",
    "safe_mappo_legality_only",
    "safe_mappo_no_shield",
    "chirp_safegraph_no_shield",
    "chirp_safegraph_full",
    "chirp_safegraph_no_ranker",
    "chirp_no_hazard_predictor",
    "chirp_no_receiver_targeting",
    "chirp_no_comm_aux",
    "chirp_fixed_heuristic_comm",
    "chirp_no_legality",
}
EVAL_METHODS = {"no_agent", "heuristic_aeb_ttc", "heuristic_mobil_idm"}

METRIC_GROUPS = {
    "safety": [
        "collision_rate",
        "near_collision_rate",
        "ttc_violation_rate",
        "unsafe_merge_rate",
        "illegal_lane_change_attempt_rate",
        "legality_mask_rate",
        "shield_intervention_rate",
        "shield_save_rate",
        "post_shield_ttc_min",
    ],
    "communication": [
        "comm_usage_rate",
        "useful_comm_rate",
        "false_comm_rate",
        "missed_critical_comm_rate",
        "avg_packet_age_ms",
        "bandwidth_per_episode_bytes",
    ],
    "latency": [
        "avg_network_delay_ms",
        "avg_processing_delay_ms",
        "mean_step_latency_ms",
        "p95_step_latency_ms",
        "episode_length",
        "inference_ms",
    ],
    "hazard_prediction": [
        "rear_end_risk",
        "lane_change_risk",
        "rear_end_critical_label",
        "lane_change_critical_label",
        "observed_future_min_ttc_s",
        "predicted_min_ttc_raw_s",
        "risk_uncertainty",
    ],
    "fairness": [
        "controlled_agent_count",
        "evaluation_cohort_count",
        "risk_exposed_vehicle_count",
        "spawn_success_count",
        "valid_inserted_vehicle_count",
        "candidate_valid_receiver_count",
        "invalid_rollout_skip_count",
        "invalid_rollout_skip_rate",
    ],
    "overall": [
        "reward",
        "collision_rate",
        "near_collision_rate",
        "ttc_violation_rate",
        "unsafe_merge_rate",
        "comm_usage_rate",
        "useful_comm_rate",
        "false_comm_rate",
        "avg_delay",
        "avg_network_delay_ms",
        "avg_processing_delay_ms",
        "mean_step_latency_ms",
        "p95_step_latency_ms",
        "shield_intervention_rate",
        "shield_save_rate",
    ],
}

COLUMN_MAP = {
    "Episode": "episode",
    "Regime": "regime",
    "Reward": "reward",
    "Length": "episode_length",
    "Collision": "collision",
    "Mean_q_t": "mean_q_t",
    "Mean_Loss": "mean_loss",
    "Mean_Q": "mean_q",
    "Latency_ms": "latency_ms",
    "Inference_ms": "inference_ms",
    "Collision_Rate": "collision_rate",
    "Near_Collision_Rate": "near_collision_rate",
    "TTC_Violation_Rate": "ttc_violation_rate",
    "Unsafe_Merge_Rate": "unsafe_merge_rate",
    "Avg_SNR": "avg_snr",
    "Avg_Delay": "avg_delay",
    "Avg_Network_Delay_ms": "avg_network_delay_ms",
    "Avg_Processing_Delay_ms": "avg_processing_delay_ms",
    "Comm_Usage_Rate": "comm_usage_rate",
    "Useful_Comm_Rate": "useful_comm_rate",
    "False_Comm_Rate": "false_comm_rate",
    "Missed_Critical_Comm_Rate": "missed_critical_comm_rate",
    "Avg_Packet_Age_ms": "avg_packet_age_ms",
    "Bandwidth_Per_Episode_Bytes": "bandwidth_per_episode_bytes",
    "Emergency_Broadcast_Recall": "emergency_broadcast_recall",
    "Illegal_Lane_Change_Attempt_Rate": "illegal_lane_change_attempt_rate",
    "Legality_Mask_Rate": "legality_mask_rate",
    "Masked_Lane_Change_Rate": "masked_lane_change_rate",
    "Shield_Intervention_Rate": "shield_intervention_rate",
    "Shield_Override_Magnitude": "shield_override_magnitude",
    "Shield_Longitudinal_Override_Magnitude_ms2": "shield_longitudinal_override_magnitude_ms2",
    "Shield_Lateral_Override_Flag": "shield_lateral_override_flag",
    "Shield_Save_Rate": "shield_save_rate",
    "Prevented_Collision_Proxy_Count": "prevented_collision_proxy_count",
    "Target_Lane_TTC_Front_Min": "target_lane_ttc_front_min",
    "Target_Lane_TTC_Rear_Min": "target_lane_ttc_rear_min",
    "Post_Shield_TTC_Min": "post_shield_ttc_min",
    "Predicted_Min_TTC_Raw_s": "predicted_min_ttc_raw_s",
    "Predicted_Min_TTC_Capped_s": "predicted_min_ttc_capped_s",
    "Risk_Uncertainty": "risk_uncertainty",
    "Mean_Step_Latency_ms": "mean_step_latency_ms",
    "P95_Step_Latency_ms": "p95_step_latency_ms",
    "Rear_End_Risk": "rear_end_risk",
    "Lane_Change_Risk": "lane_change_risk",
    "Rear_End_Critical_Label": "rear_end_critical_label",
    "Lane_Change_Critical_Label": "lane_change_critical_label",
    "Observed_Future_Min_TTC_s": "observed_future_min_ttc_s",
    "Controlled_Agent_Count": "controlled_agent_count",
    "Evaluation_Cohort_Count": "evaluation_cohort_count",
    "Risk_Exposed_Vehicle_Count": "risk_exposed_vehicle_count",
    "Spawn_Success_Count": "spawn_success_count",
    "Valid_Inserted_Vehicle_Count": "valid_inserted_vehicle_count",
    "Candidate_Valid_Receiver_Count": "candidate_valid_receiver_count",
    "Invalid_Rollout_Skip_Count": "invalid_rollout_skip_count",
    "Invalid_Rollout_Skip_Rate": "invalid_rollout_skip_rate",
}

MANIFEST_FIELDS = [
    "run_id",
    "phase",
    "stage",
    "suite",
    "family",
    "difficulty",
    "gauntlet_label",
    "evidence_role",
    "method",
    "category",
    "base_config",
    "regime",
    "seed",
    "command",
    "exact_cli_command",
    "source_repo_path",
    "wsl_repo_path",
    "sync_timestamp",
    "git_commit",
    "git_dirty",
    "config_sha256",
    "metric_spec_sha256",
    "python_version",
    "sumo_version",
    "pytorch_version",
    "sionna_available",
    "cuda_available",
    "gpu_name",
    "start_timestamp",
    "end_timestamp",
    "status",
    "stdout_log_path",
    "raw_csv_path",
    "run_dir",
    "artifact_size_bytes",
    "evaluation_cohort_count",
    "risk_exposed_vehicle_count",
    "spawn_success_count",
    "valid_inserted_vehicle_count",
    "missing_reason",
    "notes",
]


@dataclass(frozen=True)
class MethodSpec:
    key: str
    base_config: str
    category: str


METHOD_SPECS: Dict[str, MethodSpec] = {
    "ddqn": MethodSpec("ddqn", "", "training"),
    "bridge_mappo": MethodSpec("bridge_mappo", "configs/v2_mappo_experiment.yaml", "training"),
    "safe_mappo_full": MethodSpec("safe_mappo_full", "configs/safe_graph_mappo_realistic.yaml", "training"),
    "safe_mappo_legality_only": MethodSpec("safe_mappo_legality_only", "configs/safe_graph_mappo_legality_only.yaml", "training"),
    "safe_mappo_no_shield": MethodSpec("safe_mappo_no_shield", "configs/safe_graph_mappo_no_shield.yaml", "training"),
    "chirp_safegraph_no_shield": MethodSpec("chirp_safegraph_no_shield", "configs/chirp_safegraph_no_shield.yaml", "training"),
    "chirp_safegraph_full": MethodSpec("chirp_safegraph_full", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_safegraph_no_ranker": MethodSpec("chirp_safegraph_no_ranker", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_no_hazard_predictor": MethodSpec("chirp_no_hazard_predictor", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_no_receiver_targeting": MethodSpec("chirp_no_receiver_targeting", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_no_comm_aux": MethodSpec("chirp_no_comm_aux", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_fixed_heuristic_comm": MethodSpec("chirp_fixed_heuristic_comm", "configs/chirp_safegraph_full.yaml", "training"),
    "chirp_no_legality": MethodSpec("chirp_no_legality", "configs/chirp_safegraph_full.yaml", "training"),
    "no_agent": MethodSpec("no_agent", "configs/no_agent.yaml", "evaluation"),
    "heuristic_aeb_ttc": MethodSpec("heuristic_aeb_ttc", "configs/heuristic_aeb_ttc.yaml", "evaluation"),
    "heuristic_mobil_idm": MethodSpec("heuristic_mobil_idm", "configs/heuristic_mobil_idm.yaml", "evaluation"),
}

METHOD_OVERRIDES: Dict[str, tuple[str, ...]] = {
    "chirp_no_hazard_predictor": ("agent.chirp_safegraph.disable_hazard_predictor=true",),
    "chirp_no_receiver_targeting": ("agent.chirp_safegraph.disable_receiver_targeting=true",),
    "chirp_no_comm_aux": ("agent.chirp_safegraph.disable_comm_aux=true",),
    "chirp_fixed_heuristic_comm": ("agent.chirp_safegraph.fixed_heuristic_comm=true",),
    "chirp_no_legality": ("env.legality.enabled=false",),
    "chirp_safegraph_no_ranker": ("agent.chirp_safegraph.recovery_ranker.enabled=false",),
}

DDQN_CONFIG_BY_REGIME = {
    "baseline": "configs/baseline.yaml",
    "realistic": "configs/realistic.yaml",
    "stress": "configs/stress.yaml",
}


def get_base_config(method: str, regime: str) -> str:
    if method == "ddqn":
        return DDQN_CONFIG_BY_REGIME[regime]
    return METHOD_SPECS[method].base_config


def get_method_overrides(method: str) -> tuple[str, ...]:
    return METHOD_OVERRIDES.get(method, ())


def is_training_method(method: str) -> bool:
    return method in TRAINING_METHODS


def pilot_step_budget(method: str) -> int:
    if method == "ddqn":
        return 600
    if method in {"bridge_mappo", "safe_mappo_full", "safe_mappo_legality_only", "safe_mappo_no_shield"}:
        return 1000
    if method in {"chirp_safegraph_no_shield", "chirp_safegraph_full"}:
        return 800
    raise ValueError(f"No pilot step budget for non-training method: {method}")


def full_step_budget(method: str) -> int:
    if not is_training_method(method):
        raise ValueError(f"No full step budget for non-training method: {method}")
    return 3000


def pilot_eval_episodes(method: str) -> int:
    if method in EVAL_METHODS:
        return 2
    raise ValueError(f"No pilot eval budget for method: {method}")


def full_eval_episodes(method: str) -> int:
    if method not in EVAL_METHODS:
        raise ValueError(f"No eval budget for method: {method}")
    return 10


def run_id(
    phase: str,
    suite: str,
    method: str,
    regime: str,
    seed: int,
    family: str = "standard",
    difficulty: int = 1,
    gauntlet_label: str = "",
) -> str:
    if suite == "gauntlet":
        label = f"__{gauntlet_label}" if gauntlet_label else ""
        return f"{phase}__{suite}__{family}__d{difficulty}{label}__{method}__{regime}__seed_{seed}"
    return f"{phase}__{suite}__{method}__{regime}__seed_{seed}"


def _methods_for_stage(stage: str | None) -> list[str]:
    if stage in {"stage_d", "stage_e", "ablations_priority", "ablations"}:
        return list(CHIRP_ABLATION_METHODS)
    return list(MAIN_METHOD_ORDER)


def _families_for_stage(stage: str | None) -> list[str]:
    if stage in {"stage_a", "stage_d", "ablations_priority", "priority"}:
        return list(PRIORITY_GAUNTLET_FAMILIES)
    return list(GAUNTLET_FAMILIES)


def iter_matrix(phase: str, suite: str = "all", stage: str | None = None, seeds: list[int] | None = None) -> Iterable[dict]:
    active_seeds = list(seeds or SEEDS)
    if phase in {"hardened_calibration", "hardened_smoke", "hardened_confirmatory", "hardened_trace"}:
        if suite not in {"all", "gauntlet"}:
            return
        if phase == "hardened_calibration":
            methods = ["no_agent"]
            active_seeds = [45]
        elif phase == "hardened_smoke":
            methods = ["no_agent", "chirp_safegraph_full", "chirp_safegraph_no_shield", "heuristic_aeb_ttc"]
            active_seeds = [45]
        elif phase == "hardened_trace":
            methods = ["no_agent", "chirp_safegraph_full", "heuristic_aeb_ttc"]
            active_seeds = [45]
        else:
            methods = list(MAIN_METHOD_ORDER)
            active_seeds = list(CONFIRMATORY_SEEDS)
        families = HARDENED_TARGET_FAMILIES
        if phase == "hardened_trace":
            families = ["blackout_burst_loss", "dense_heterogeneous", "mixed_vehicle_sizes", "recoverable_margin"]
        for method in methods:
            for family in families:
                for seed in active_seeds:
                    yield {
                        "phase": phase,
                        "stage": "hardened_d4",
                        "suite": "gauntlet",
                        "method": method,
                        "regime": "realistic",
                        "family": family,
                        "difficulty": 4,
                        "seed": seed,
                        "gauntlet_label": HARDENED_GAUNTLET_LABEL,
                        "evidence_role": "confirmatory" if phase == "hardened_confirmatory" else "trace" if phase == "hardened_trace" else "calibration",
                        "run_id": run_id(
                            phase,
                            "gauntlet",
                            method,
                            "realistic",
                            seed,
                            family,
                            4,
                            HARDENED_GAUNTLET_LABEL,
                        ),
                    }
        return

    if phase == "pilot":
        methods = list(PILOT_METHOD_PRIORITY)
        seeds = [42]
        cases = []
        if suite in {"all", "standard"}:
            cases.extend(PILOT_STANDARD_CASES)
        if suite in {"all", "gauntlet"}:
            cases.extend(PILOT_GAUNTLET_CASES)
        for method in methods:
            for case in cases:
                for seed in seeds:
                    family = case.get("family", "standard")
                    difficulty = int(case.get("difficulty", 1))
                    regime = case["regime"]
                    suite_name = case["suite"]
                    yield {
                        "phase": phase,
                        "suite": suite_name,
                        "method": method,
                        "regime": regime,
                        "family": family,
                        "difficulty": difficulty,
                        "seed": seed,
                        "run_id": run_id(phase, suite_name, method, regime, seed, family, difficulty),
                        "gauntlet_label": "",
                        "evidence_role": "diagnostic",
                    }
        return

    if phase != "full":
        raise ValueError(f"Unsupported phase: {phase}")

    methods = _methods_for_stage(stage)
    if suite in {"all", "standard"}:
        for method in methods:
            for regime in STANDARD_REGIME_ORDER:
                for seed in active_seeds:
                    yield {
                        "phase": phase,
                        "stage": stage or "stage_c",
                        "suite": "standard",
                        "method": method,
                        "regime": regime,
                        "family": "standard",
                        "difficulty": 1,
                        "seed": seed,
                        "run_id": run_id(phase, "standard", method, regime, seed),
                        "gauntlet_label": "",
                        "evidence_role": "diagnostic",
                    }
    if suite in {"all", "gauntlet"}:
        for method in methods:
            for family in _families_for_stage(stage):
                for difficulty in (2, 3):
                    for seed in active_seeds:
                        yield {
                            "phase": phase,
                            "stage": stage or "stage_b",
                            "suite": "gauntlet",
                            "method": method,
                            "regime": "realistic",
                            "family": family,
                            "difficulty": difficulty,
                            "seed": seed,
                            "run_id": run_id(phase, "gauntlet", method, "realistic", seed, family, difficulty),
                            "gauntlet_label": "",
                            "evidence_role": "diagnostic",
                        }


def method_label(method: str) -> str:
    labels = {
        "ddqn": "DDQN",
        "bridge_mappo": "Bridge MAPPO",
        "safe_mappo_full": "Safe MAPPO Full",
        "safe_mappo_legality_only": "Safe MAPPO Legality Only",
        "safe_mappo_no_shield": "Safe MAPPO No Shield",
        "chirp_safegraph_no_shield": "CHIRP No Shield",
        "chirp_safegraph_full": "CHIRP Full",
        "chirp_safegraph_no_ranker": "CHIRP No Ranker (diagnostic)",
        "chirp_no_hazard_predictor": "CHIRP No Hazard Predictor",
        "chirp_no_receiver_targeting": "CHIRP No Receiver Targeting",
        "chirp_no_comm_aux": "CHIRP No Comm Aux",
        "chirp_fixed_heuristic_comm": "CHIRP Fixed Heuristic Comm",
        "chirp_no_legality": "CHIRP No Legality",
        "no_agent": "No Agent",
        "heuristic_aeb_ttc": "Heuristic AEB/TTC",
        "heuristic_mobil_idm": "Heuristic MOBIL/IDM-like",
    }
    return labels.get(method, method)


def ensure_experiment_dirs() -> None:
    for path in [EXPERIMENTS_DIR, RUNS_DIR, RESULTS_DIR, PLOTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def ensure_hardened_experiment_dirs() -> None:
    for path in [HARDENED_CONFIRMATORY_DIR, HARDENED_RUNS_DIR, HARDENED_RESULTS_DIR, HARDENED_PLOTS_DIR]:
        path.mkdir(parents=True, exist_ok=True)
