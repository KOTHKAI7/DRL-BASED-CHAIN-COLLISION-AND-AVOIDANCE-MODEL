"""Training entrypoint for baseline DDQN and opt-in v2 MAPPO."""

from __future__ import annotations

import argparse
import copy
import csv
import logging
import multiprocessing as mp
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
import torch
import yaml

from agents.chirp_safegraph_agent import ChirpSafeGraphAgent, ChirpSafeGraphRolloutEpisode
from agents.ddqn_agent import DDQNAgent
from agents.heuristic_agent import HeuristicAgent
from agents.mappo_agent import MAPPOAgent, MAPPORolloutEpisode
from agents.safe_mappo_agent import SafeMAPPOAgent, SafeMAPPORolloutEpisode
from envs.risk_features import get_obs_dim
from envs.sumo_env import SumoHighwayEnv
from utils.logger import TrainingLogger
from utils.metric_spec import ensure_metric_defaults, safe_min_ttc, sentinel_ttc_flag, serialize_reason_counts
from scenarios.safety_gauntlet import apply_benchmark_overrides

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)


def _ensure_finite_array(name: str, values) -> None:
    array = np.asarray(values)
    if not np.all(np.isfinite(array)):
        raise RuntimeError(f"Non-finite values detected in {name}")


def _ensure_finite_scalar(name: str, value: float) -> None:
    if not np.isfinite(float(value)):
        raise RuntimeError(f"Non-finite scalar detected in {name}: {value}")


def enforce_linux_runtime() -> None:
    if platform.system() != "Linux":
        raise RuntimeError("DRL-CCA must be executed inside WSL2 Ubuntu/Linux.")

    project_root = Path(__file__).resolve().parent
    root_str = project_root.as_posix()
    if root_str.startswith("/mnt/"):
        raise RuntimeError(
            f"Project root must live inside the WSL filesystem, not under /mnt: {root_str}"
        )

    if not os.environ.get("SUMO_HOME"):
        os.environ["SUMO_HOME"] = "/usr/share/sumo"


def _set_nested_config_value(config: dict, dotted_key: str, value) -> None:
    cursor = config
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        if part not in cursor or not isinstance(cursor[part], dict):
            cursor[part] = {}
        cursor = cursor[part]
    cursor[parts[-1]] = value


def apply_overrides(config: dict, overrides: Iterable[str] | None) -> dict:
    if not overrides:
        return config
    config = copy.deepcopy(config)
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override '{override}'. Expected dotted.key=value")
        dotted_key, raw_value = override.split("=", 1)
        value = yaml.safe_load(raw_value)
        _set_nested_config_value(config, dotted_key.strip(), value)
    return config


def load_config(path: str, overrides: Iterable[str] | None = None) -> dict:
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with config_path.open("r", encoding="utf-8") as file_handle:
        config = yaml.safe_load(file_handle)
    config = apply_overrides(config, overrides)
    return prepare_config(config)


def prepare_config(config: dict) -> dict:
    config = copy.deepcopy(config)
    ensure_metric_defaults(config)
    config.setdefault("agent", {})
    config["agent"].setdefault("type", "ddqn")
    config["agent"].setdefault(
        "mappo",
        {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_coef": 0.5,
            "max_grad_norm": 0.5,
            "ppo_epochs": 4,
            "mini_batch_size": 256,
            "entropy_coef_start": 0.02,
            "entropy_coef_end": 0.005,
            "alpha_hazard": 0.2,
            "obs_dim": 11,
            "hidden_dim": 128,
            "use_lstm": False,
        },
    )
    config["agent"].setdefault(
        "safe_mappo",
        {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_coef": 0.5,
            "risk_coef": 0.4,
            "max_grad_norm": 0.5,
            "ppo_epochs": 4,
            "mini_batch_size": 256,
            "entropy_coef_start": 0.02,
            "entropy_coef_end": 0.005,
            "obs_dim": get_obs_dim(),
            "hidden_dim": 128,
            "risk_hidden_dim": 64,
            "history_len": 5,
        },
    )
    config["agent"].setdefault(
        "chirp_safegraph",
        {
            "learning_rate": 3e-4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "clip_ratio": 0.2,
            "value_coef": 0.5,
            "risk_coef": 0.4,
            "ttc_coef": 0.1,
            "uncertainty_coef": 0.05,
            "max_grad_norm": 0.5,
            "ppo_epochs": 4,
            "mini_batch_size": 256,
            "entropy_coef_start": 0.02,
            "entropy_coef_end": 0.005,
            "obs_dim": get_obs_dim(),
            "hidden_dim": 128,
            "hazard_latent_dim": 64,
            "history_len": 6,
            "use_relational_attention": True,
            "rich_semantic_comm": False,
            "event_triggered_comm": True,
            "force_send_ttc_s": 1.8,
            "force_send_risk_threshold": 0.65,
            "force_send_uncertainty": 0.78,
            "send_probability_threshold": 0.62,
            "send_aux_coef": 0.05,
            "disable_comm_aux": False,
            "disable_hazard_predictor": False,
            "disable_receiver_targeting": False,
            "fixed_heuristic_comm": False,
            "stale_send_channel_confidence": 0.35,
        },
    )

    channel_cfg = config.setdefault("channel", {})
    channel_cfg.setdefault("mode", "rician")
    channel_cfg.setdefault("rt_scene", "simple_street_canyon_with_cars")
    channel_cfg.setdefault("snr_ref_db", 10.0)
    channel_cfg.setdefault("snr_scale_db", 5.0)
    channel_cfg.setdefault("max_delay_ms", 100.0)
    channel_cfg.setdefault("processing_delay_ms", [0.0, 0.0])
    channel_cfg.setdefault("rt_update_interval", 5)
    channel_cfg.setdefault("skip_rt_recompute_on_latency", True)
    channel_cfg.setdefault(
        "solver",
        {
            "max_depth": 2,
            "max_num_paths_per_src": 100000,
            "samples_per_src": 100000,
            "synthetic_array": True,
            "los": True,
            "specular_reflection": True,
            "diffuse_reflection": False,
            "refraction": False,
            "diffraction": False,
            "edge_diffraction": False,
            "diffraction_lit_region": True,
            "seed": int(config.get("seed", 42)),
        },
    )

    training_cfg = config.setdefault("training", {})
    training_cfg.setdefault("num_envs", 1)
    training_cfg.setdefault("rollout_horizon", 256)
    training_cfg.setdefault("curriculum_stage", "single_agent_rt")

    env_cfg = config.setdefault("env", {})
    env_cfg.setdefault("multi_agent", {"enabled": False, "num_controlled_agents": 5})
    env_cfg.setdefault(
        "graph",
        {
            "enabled": False,
            "communication_radius": 200.0,
            "w1": 1.0,
            "w2": 1.0,
            "w3": 1.0,
        },
    )
    env_cfg.setdefault(
        "flagship",
        {
            "enabled": False,
            "ttc_cap_s": 10.0,
            "packet_age_max_ms": 500.0,
            "occupancy_radius_m": 40.0,
            "comm_action_dim": 5,
            "restrictions": [],
        },
    )
    env_cfg.setdefault(
        "legality",
        {
            "enabled": True,
            "front_ttc_threshold_s": 3.0,
            "rear_ttc_threshold_s": 3.5,
            "min_front_gap_m": 8.0,
            "min_rear_gap_m": 10.0,
            "max_speed_diff_ms": 8.0,
        },
    )
    env_cfg.setdefault(
        "shield",
        {
            "enabled": True,
            "emergency_ttc_s": 1.5,
            "caution_ttc_s": 2.5,
            "target_lane_ttc_s": 2.0,
            "hard_brake_idx": 0,
            "soft_brake_idx": 1,
        },
    )
    env_cfg.setdefault("baseline", {"disable_v2x_observation": False})

    communication_cfg = config.setdefault("communication", {})
    communication_cfg.setdefault("enabled", False)
    benchmark_cfg = config.setdefault("benchmark", {})
    benchmark_cfg.setdefault("fairness", {"controlled_agent_warmup_enabled": config["agent"].get("type") == "chirp_safegraph"})
    config.setdefault(
        "heuristic",
        {
            "policy": "aeb_ttc",
            "warn_ttc_s": 3.0,
            "emergency_ttc_s": 1.5,
        },
    )

    reward_cfg = config.setdefault("reward", {})
    reward_cfg.setdefault("w_comm_cost", 0.1)
    reward_cfg.setdefault("w_latency", 0.1)
    reward_cfg.setdefault("w_comm_useful", 0.3)
    reward_cfg.setdefault("w_false_comm", 0.2)
    reward_cfg.setdefault("w_illegal_lane_change", 0.5)
    reward_cfg.setdefault("w_shield_intervention", 0.25)

    agent_type = str(config["agent"]["type"]).lower()
    if agent_type == "mappo":
        apply_curriculum_stage(config)
    elif agent_type in {"safe_mappo", "chirp_safegraph", "heuristic", "no_agent"}:
        env_cfg["multi_agent"]["enabled"] = True
        env_cfg["graph"]["enabled"] = True
        env_cfg["flagship"]["enabled"] = True
        communication_cfg["enabled"] = True
        if agent_type == "chirp_safegraph":
            rich_comm = bool(config["agent"]["chirp_safegraph"].get("rich_semantic_comm", False))
            env_cfg["flagship"]["comm_action_dim"] = 16 if rich_comm else 2
        if agent_type not in {"safe_mappo", "chirp_safegraph"}:
            training_cfg["num_envs"] = 1

    config = apply_benchmark_overrides(config)
    return config


def apply_curriculum_stage(config: dict) -> None:
    stage = str(config["training"].get("curriculum_stage", "single_agent_rt")).lower()
    multi_agent_cfg = config["env"]["multi_agent"]
    graph_cfg = config["env"]["graph"]
    communication_cfg = config["communication"]

    multi_agent_cfg["enabled"] = True
    if stage == "single_agent_rt":
        multi_agent_cfg["num_controlled_agents"] = 1
        graph_cfg["enabled"] = False
        communication_cfg["enabled"] = False
        config["channel"]["mode"] = "rt"
    elif stage == "multi_agent_no_graph":
        graph_cfg["enabled"] = False
        communication_cfg["enabled"] = False
    elif stage == "multi_agent_graph":
        graph_cfg["enabled"] = True
        communication_cfg["enabled"] = False
    elif stage == "multi_agent_graph_comm":
        graph_cfg["enabled"] = True
        communication_cfg["enabled"] = True
    else:
        raise ValueError(f"Unsupported curriculum stage: {stage}")


def _set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mappo_rollout_invalid_reason(rollout: MAPPORolloutEpisode) -> str:
    if rollout.obs.size == 0:
        return "empty_mappo_rollout"
    if rollout.obs.ndim != 3:
        return f"invalid_mappo_obs_shape:{tuple(rollout.obs.shape)}"
    time_steps, num_agents, obs_dim = rollout.obs.shape
    if time_steps <= 0 or num_agents <= 0 or obs_dim <= 0:
        return f"invalid_mappo_obs_shape:{tuple(rollout.obs.shape)}"
    if rollout.actions.ndim != 3 or rollout.actions.shape[:2] != (time_steps, num_agents) or rollout.actions.shape[-1] < 2:
        return f"invalid_mappo_action_shape:{tuple(rollout.actions.shape)}"
    for name, values in {
        "log_probs": rollout.log_probs,
        "rewards": rollout.rewards,
        "dones": rollout.dones,
        "hazards": rollout.hazards,
    }.items():
        if values.ndim != 2 or values.shape != (time_steps, num_agents):
            return f"invalid_mappo_{name}_shape:{tuple(values.shape)}"
    return ""


def _is_valid_mappo_rollout(rollout: MAPPORolloutEpisode) -> bool:
    return _mappo_rollout_invalid_reason(rollout) == ""


def _empty_mappo_update_metrics() -> dict[str, float]:
    return {"policy_loss": 0.0, "value_loss": 0.0, "hazard_loss": 0.0}


def _mark_mappo_summary_invalid(summary: dict, invalid_reason: str) -> dict:
    updated = dict(summary)
    updated["invalid_rollout_skip_count"] = 1.0
    updated["invalid_rollout_skip_rate"] = 1.0
    updated["invalid_rollout_skip_reason_counts"] = serialize_reason_counts({invalid_reason: 1})
    return updated


def _env_exposure_summary(env: SumoHighwayEnv) -> dict[str, float]:
    return {
        "controlled_agent_count": float(len(getattr(env, "controlled_agent_ids", []))),
        "evaluation_cohort_count": float(len(getattr(env, "evaluation_cohort_ids", []))),
        "risk_exposed_vehicle_count": float(len(getattr(env, "risk_exposed_vehicle_ids", []))),
        "spawn_success_count": float(getattr(env, "spawn_success_count", 0.0)),
        "valid_inserted_vehicle_count": float(getattr(env, "valid_inserted_vehicle_count", 0.0)),
    }


def _collect_mappo_episode(
    env: SumoHighwayEnv,
    agent: MAPPOAgent,
    seed: int,
    evaluate: bool = False,
    step_limit: int = 0,
) -> Tuple[MAPPORolloutEpisode, dict]:
    obs_dict, reset_info = env.reset(seed=seed)
    hidden_state = agent.initial_hidden(len(obs_dict))
    done = False

    obs_steps = []
    action_steps = []
    log_prob_steps = []
    reward_steps = []
    done_steps = []
    hazard_steps = []
    value_steps = []
    packet_success = []
    snr_values = []
    delay_values = []
    comm_flags = []
    false_comm_values = []
    step_latencies = []
    inference_latencies = []
    controlled_agent_count_values = []
    evaluation_cohort_count_values = []
    risk_exposed_vehicle_count_values = []
    spawn_success_count_values = []
    valid_inserted_vehicle_count_values = []
    episode_reward = 0.0
    episode_length = 0
    collisions = 0
    collision_events = 0
    total_agent_steps = 0

    while not done:
        if not obs_dict:
            logger.warning("Bridge MAPPO episode ended early because the observation dict is empty")
            done = True
            break
        if step_limit > 0 and episode_length >= step_limit:
            break
        inference_start = time.perf_counter()
        actions, metadata = agent.select_actions(obs_dict, evaluate=evaluate, hidden_state=hidden_state)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        next_obs, reward_dict, terminated_dict, truncated_dict, info_dict = env.step(actions)
        agent_ids = list(metadata["agent_ids"])
        obs_array = np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)
        action_array = np.stack([actions[agent_id] for agent_id in agent_ids], axis=0).astype(np.int64)
        reward_array = np.asarray([reward_dict.get(agent_id, 0.0) for agent_id in agent_ids], dtype=np.float32)
        done_array = np.asarray(
            [terminated_dict.get(agent_id, False) or truncated_dict.get(agent_id, False) for agent_id in agent_ids],
            dtype=np.float32,
        )
        hazard_array = np.asarray(
            [info_dict.get(agent_id, {}).get("hazard_score", 0.0) for agent_id in agent_ids],
            dtype=np.float32,
        )
        comm_array = np.asarray([actions[agent_id][1] for agent_id in agent_ids], dtype=np.float32)

        _ensure_finite_array("obs", obs_array)
        _ensure_finite_array("rewards", reward_array)
        _ensure_finite_array("dones", done_array)
        _ensure_finite_array("hazards", hazard_array)
        _ensure_finite_array("log_probs", metadata["log_probs"])
        _ensure_finite_array("values", metadata["values"])
        _ensure_finite_scalar("inference_ms", inference_ms)

        obs_steps.append(obs_array)
        action_steps.append(action_array)
        log_prob_steps.append(np.asarray(metadata["log_probs"], dtype=np.float32))
        reward_steps.append(reward_array)
        done_steps.append(done_array)
        hazard_steps.append(hazard_array)
        value_steps.append(np.asarray(metadata["values"], dtype=np.float32))

        packet_success.extend(
            [float(info_dict.get(agent_id, {}).get("packet_success", 0.0)) for agent_id in agent_ids]
        )
        snr_values.extend([float(info_dict.get(agent_id, {}).get("snr", 0.0)) for agent_id in agent_ids])
        delay_values.extend([float(info_dict.get(agent_id, {}).get("delay", 0.0)) for agent_id in agent_ids])
        comm_flags.extend(comm_array.tolist())
        false_comm_values.extend((comm_array * (1.0 - hazard_array)).tolist())
        common_info = info_dict.get("__common__", {})
        step_latencies.append(float(common_info.get("step_time_ms", 0.0)))
        controlled_agent_count_values.append(float(common_info.get("controlled_agent_count", len(agent_ids))))
        evaluation_cohort_count_values.append(float(common_info.get("evaluation_cohort_count", len(agent_ids))))
        risk_exposed_vehicle_count_values.append(float(common_info.get("risk_exposed_vehicle_count", len(agent_ids))))
        spawn_success_count_values.append(float(common_info.get("spawn_success_count", 0.0)))
        valid_inserted_vehicle_count_values.append(float(common_info.get("valid_inserted_vehicle_count", 0.0)))
        inference_latencies.append(inference_ms)
        episode_reward += float(np.mean(reward_array))
        collisions += int(any(info_dict.get(agent_id, {}).get("collision", False) for agent_id in agent_ids))
        collision_events += int(sum(bool(info_dict.get(agent_id, {}).get("collision", False)) for agent_id in agent_ids))
        total_agent_steps += len(agent_ids)
        episode_length += 1

        obs_dict = next_obs
        hidden_state = metadata.get("hidden_state")
        done = bool(terminated_dict.get("__all__", False) or truncated_dict.get("__all__", False))
        if step_limit > 0 and episode_length >= step_limit:
            done = True

    mean_step_latency_ms, p95_step_latency_ms = _latency_stats(step_latencies)
    episode = MAPPORolloutEpisode(
        obs=np.asarray(obs_steps, dtype=np.float32),
        actions=np.asarray(action_steps, dtype=np.int64),
        log_probs=np.asarray(log_prob_steps, dtype=np.float32),
        rewards=np.asarray(reward_steps, dtype=np.float32),
        dones=np.asarray(done_steps, dtype=np.float32),
        hazards=np.asarray(hazard_steps, dtype=np.float32),
    )
    ttc_cap = float(getattr(env, "flagship_ttc_cap_s", 10.0))
    summary = {
        "regime": reset_info.get("regime", env.config.get("regime", "unknown")),
        "reward": episode_reward,
        "length": episode_length,
        "collision": collisions > 0,
        "collision_rate": float(collision_events / max(total_agent_steps, 1)),
        "avg_q_t": float(np.mean(packet_success)) if packet_success else 0.0,
        "avg_snr": float(np.mean(snr_values)) if snr_values else 0.0,
        "avg_delay": float(np.mean(delay_values)) if delay_values else 0.0,
        "comm_usage_rate": float(np.mean(comm_flags)) if comm_flags else 0.0,
        "false_comm_rate": float(np.mean(false_comm_values)) if false_comm_values else 0.0,
        "avg_value": float(np.mean(np.asarray(value_steps, dtype=np.float32))) if value_steps else 0.0,
        "latency_ms": mean_step_latency_ms,
        "mean_step_latency_ms": mean_step_latency_ms,
        "p95_step_latency_ms": p95_step_latency_ms,
        "inference_ms": float(np.mean(inference_latencies)) if inference_latencies else 0.0,
        "controlled_agent_count": float(np.mean(controlled_agent_count_values)) if controlled_agent_count_values else 0.0,
        "evaluation_cohort_count": float(np.mean(evaluation_cohort_count_values)) if evaluation_cohort_count_values else 0.0,
        "risk_exposed_vehicle_count": float(np.mean(risk_exposed_vehicle_count_values)) if risk_exposed_vehicle_count_values else 0.0,
        "spawn_success_count": float(np.mean(spawn_success_count_values)) if spawn_success_count_values else 0.0,
        "valid_inserted_vehicle_count": float(np.mean(valid_inserted_vehicle_count_values)) if valid_inserted_vehicle_count_values else 0.0,
        "invalid_rollout_skip_count": 0.0,
        "invalid_rollout_skip_rate": 0.0,
        "invalid_rollout_skip_reason_counts": "{}",
    }
    for key, value in summary.items():
        if key not in {"regime", "legality_rule_trigger_counts", "shield_reason_code_counts", "invalid_rollout_skip_reason_counts"}:
            _ensure_finite_scalar(f"summary.{key}", float(value))
    return episode, summary


def _mappo_worker_once(worker_id: int, config: dict, model_state: dict, evaluate: bool, seed: int, queue) -> None:
    try:
        env = SumoHighwayEnv(config)
        agent = MAPPOAgent(config, device="cpu")
        agent.load_state_dict({"model": model_state}, strict=False)
        rollout, summary = _collect_mappo_episode(env, agent, seed=seed, evaluate=evaluate)
        env.close()
        queue.put({"worker_id": worker_id, "rollout": rollout, "summary": summary})
    except Exception as exc:
        queue.put({"worker_id": worker_id, "error": str(exc)})


def _training_progress(current_episodes: int, total_episodes: int, current_steps: int, max_total_steps: int) -> float:
    if max_total_steps > 0:
        return min(current_steps / max(max_total_steps, 1), 1.0)
    return min(current_episodes / max(total_episodes, 1), 1.0)


def _latency_stats(step_latencies: list[float]) -> tuple[float, float]:
    if not step_latencies:
        return 0.0, 0.0
    latency_array = np.asarray(step_latencies, dtype=np.float32)
    return float(np.mean(latency_array)), float(np.percentile(latency_array, 95))


def _remaining_step_budget(max_total_steps: int, total_env_steps: int) -> int:
    if max_total_steps <= 0:
        return 0
    return max(max_total_steps - total_env_steps, 0)


def _action_to_array(action) -> np.ndarray:
    if isinstance(action, dict):
        return np.asarray(
            [
                int(action.get("accel_idx", 3)),
                int(action.get("lateral_action", 0)),
                int(action.get("comm_action", 0)),
            ],
            dtype=np.int64,
        )
    return np.asarray(action, dtype=np.int64)


TRACE_COLUMNS = [
    "sim_time",
    "vehicle_id",
    "family",
    "seed",
    "method",
    "lane_id",
    "vehicle_type",
    "leader_vehicle_type",
    "speed",
    "acceleration",
    "leader_id",
    "leader_gap",
    "relative_speed_to_leader",
    "ttc",
    "min_ttc_so_far",
    "lane_change_state",
    "merge_conflict_flag",
    "brake_event_active",
    "blackout_active",
    "packet_age",
    "shield_action",
    "legality_mask_applied",
    "raw_action",
    "post_shield_action",
    "primary_safety_event",
    "collision_event",
    "near_collision_event",
    "blackout_start",
    "blackout_end",
    "critical_event_start",
    "critical_event_end",
    "brake_event_time",
    "whether_critical_event_overlaps_blackout",
]

FULL_STATE_TRACE_EXTRA_COLUMNS = [
    "difficulty",
    "episode_index",
    "vehicle_type",
    "lane_index",
    "route_id",
    "position_x",
    "position_y",
    "length",
    "current_leader_id",
    "current_leader_type",
    "current_leader_lane",
    "current_leader_x",
    "current_leader_y",
    "current_leader_speed",
    "current_leader_gap",
    "current_leader_relative_speed",
    "current_leader_ttc",
    "current_follower_id",
    "current_follower_gap",
    "current_follower_relative_speed",
    "current_follower_ttc",
    "left_lane_exists",
    "left_leader_id",
    "left_leader_gap",
    "left_leader_relative_speed",
    "left_leader_ttc",
    "left_follower_id",
    "left_follower_gap",
    "left_follower_relative_speed",
    "left_follower_ttc",
    "right_lane_exists",
    "right_leader_id",
    "right_leader_gap",
    "right_leader_relative_speed",
    "right_leader_ttc",
    "right_follower_id",
    "right_follower_gap",
    "right_follower_relative_speed",
    "right_follower_ttc",
    "raw_accel_action",
    "raw_lateral_action",
    "raw_comm_action",
    "legality_allowed_actions",
    "legality_block_reason",
    "shield_intervention",
    "shield_reason",
    "post_shield_accel_action",
    "post_shield_lateral_action",
    "post_shield_comm_action",
    "executed_accel_action",
    "executed_lateral_action",
    "executed_comm_action",
    "ttc_violation_event",
    "min_ttc_step",
    "min_gap_step",
    "primary_event",
    "event_vehicle_flag",
    "useful_comm_event",
    "missed_critical_comm_event",
    "false_comm_event",
    "recovery_target_valid",
    "recovery_target_lateral_action",
    "recovery_target_advantage",
    "same_lane_recoverability_score",
    "target_lane_recoverability_score",
    "selected_lateral_matches_recovery_target",
    "ranker_activated",
    "ranker_reason",
    "ranker_raw_policy_action",
    "ranker_selected_action",
    "ranker_best_candidate",
    "ranker_raw_final_score",
    "ranker_selected_final_score",
    "ranker_advantage",
    "ranker_ttc_score",
    "ranker_gap_score",
    "ranker_front_gap_penalty",
    "ranker_rear_gap_penalty",
    "ranker_legality_penalty",
    "ranker_collision_penalty",
    "ranker_near_collision_penalty",
    "ranker_policy_deviation_penalty",
    "ranker_selected_left",
    "ranker_selected_right",
    "ranker_raw_to_selected_mismatch",
    "ranker_max_activation_rate",
    "ranker_needs_review",
]

FULL_STATE_TRACE_COLUMNS = TRACE_COLUMNS + [
    column for column in FULL_STATE_TRACE_EXTRA_COLUMNS if column not in TRACE_COLUMNS
]


def _trace_enabled(config: dict) -> bool:
    benchmark_cfg = config.get("benchmark", {}) if isinstance(config.get("benchmark", {}), dict) else {}
    trace_cfg = benchmark_cfg.get("trace", {}) if isinstance(benchmark_cfg.get("trace", {}), dict) else {}
    return bool(trace_cfg.get("enabled", False))


def _full_state_trace_enabled(config: dict) -> bool:
    benchmark_cfg = config.get("benchmark", {}) if isinstance(config.get("benchmark", {}), dict) else {}
    trace_cfg = benchmark_cfg.get("trace", {}) if isinstance(benchmark_cfg.get("trace", {}), dict) else {}
    return bool(trace_cfg.get("full_state_enabled", False))


def _trace_columns_for_config(config: dict) -> list[str]:
    return FULL_STATE_TRACE_COLUMNS if _full_state_trace_enabled(config) else TRACE_COLUMNS


def _write_trace_rows(config: dict, seed: int, rows: list[dict]) -> None:
    if not rows:
        return
    log_dir = Path(config["training"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    family = str(config.get("benchmark", {}).get("family", "standard"))
    method = str(config.get("agent", {}).get("type", "unknown"))
    trace_path = log_dir / f"{family}_{method}_seed_{seed}_trace.csv"
    write_header = not trace_path.exists()
    trace_columns = _trace_columns_for_config(config)
    with trace_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=trace_columns, extrasaction="ignore")
        if write_header:
            writer.writeheader()
        writer.writerows([{column: row.get(column, "") for column in trace_columns} for row in rows])


def _collect_safe_episode(
    env: SumoHighwayEnv,
    agent,
    seed: int,
    evaluate: bool = False,
    step_limit: int = 0,
) -> Tuple[SafeMAPPORolloutEpisode | ChirpSafeGraphRolloutEpisode, dict]:
    obs_dict, reset_info = env.reset(seed=seed)
    agent.reset_episode(obs_dict.keys())
    done = False
    trace_rows: list[dict] = []
    trace_on = _trace_enabled(env.config)
    full_state_trace_on = _full_state_trace_enabled(env.config)
    trace_cfg = env.config.get("benchmark", {}).get("trace", {}) if isinstance(env.config.get("benchmark", {}), dict) else {}
    trace_method = str(trace_cfg.get("method", env.config.get("agent", {}).get("type", "unknown")))

    obs_steps = []
    action_steps = []
    log_prob_steps = []
    reward_steps = []
    done_steps = []
    hazard_steps = []
    rear_end_label_steps = []
    lane_change_label_steps = []
    valid_send_target_steps = []
    value_steps = []
    packet_success = []
    snr_values = []
    delay_values = []
    network_delay_values = []
    processing_delay_values = []
    packet_age_values = []
    comm_actions = []
    effective_comm_actions = []
    useful_comm_values = []
    false_comm_values = []
    missed_critical_comm_values = []
    emergency_broadcast_hits = []
    bandwidth_values = []
    illegal_lane_change_attempts = []
    masked_lane_change_values = []
    legality_mask_values = []
    invalid_maneuver_flags = []
    legality_reason_counts: dict[str, int] = {}
    shield_interventions = []
    shield_override_magnitudes = []
    shield_longitudinal_override_values = []
    shield_lateral_override_values = []
    shield_reason_counts: dict[str, int] = {}
    shield_save_candidates = []
    prevented_collision_proxy_counts = []
    target_lane_ttc_front_values = []
    target_lane_ttc_rear_values = []
    post_shield_ttc_values = []
    predicted_ttc_raw_values = []
    predicted_ttc_capped_values = []
    rear_end_risk_values = []
    lane_change_risk_values = []
    risk_uncertainty_values = []
    observed_future_min_ttc_values = []
    controlled_agent_count_values = []
    evaluation_cohort_count_values = []
    risk_exposed_vehicle_count_values = []
    spawn_success_count_values = []
    valid_inserted_vehicle_count_values = []
    candidate_valid_receiver_count_values = []
    near_collision_values = []
    ttc_violation_values = []
    unsafe_merge_values = []
    step_latencies = []
    inference_latencies = []
    episode_reward = 0.0
    episode_length = 0
    collisions = 0
    collision_events = 0
    total_agent_steps = 0

    while not done:
        if not obs_dict:
            logger.warning("Safe MAPPO episode ended early because the observation dict is empty")
            done = True
            break
        if step_limit > 0 and episode_length >= step_limit:
            break
        inference_start = time.perf_counter()
        actions, metadata = agent.select_actions(obs_dict, evaluate=evaluate)
        inference_ms = (time.perf_counter() - inference_start) * 1000.0

        next_obs, reward_dict, terminated_dict, truncated_dict, info_dict = env.step(actions)
        agent_ids = list(metadata["agent_ids"])
        obs_array = np.stack([obs_dict[agent_id] for agent_id in agent_ids], axis=0).astype(np.float32)
        action_array = np.stack([_action_to_array(actions[agent_id]) for agent_id in agent_ids], axis=0).astype(np.int64)
        recovery_trace_targets: dict[str, np.ndarray] = {}
        if full_state_trace_on and hasattr(agent, "recovery_targets_from_numpy"):
            recovery_trace_targets = agent.recovery_targets_from_numpy(obs_array)
        reward_array = np.asarray([reward_dict.get(agent_id, 0.0) for agent_id in agent_ids], dtype=np.float32)
        done_array = np.asarray(
            [terminated_dict.get(agent_id, False) or truncated_dict.get(agent_id, False) for agent_id in agent_ids],
            dtype=np.float32,
        )
        hazard_array = np.asarray(metadata.get("hazards", np.zeros(len(agent_ids))), dtype=np.float32)
        rear_end_labels = np.asarray(
            [info_dict.get(agent_id, {}).get("rear_end_risk_label", 0.0) for agent_id in agent_ids],
            dtype=np.float32,
        )
        lane_change_labels = np.asarray(
            [info_dict.get(agent_id, {}).get("lane_change_risk_label", 0.0) for agent_id in agent_ids],
            dtype=np.float32,
        )
        valid_send_targets = np.asarray(
            [info_dict.get(agent_id, {}).get("valid_send_target", 0.0) for agent_id in agent_ids],
            dtype=np.float32,
        )
        comm_array = np.asarray([_action_to_array(actions[agent_id])[2] for agent_id in agent_ids], dtype=np.float32)

        _ensure_finite_array("safe_obs", obs_array)
        _ensure_finite_array("safe_rewards", reward_array)
        _ensure_finite_array("safe_dones", done_array)
        _ensure_finite_array("safe_hazards", hazard_array)
        _ensure_finite_array("safe_valid_send_targets", valid_send_targets)
        _ensure_finite_array("safe_log_probs", metadata["log_probs"])
        _ensure_finite_array("safe_values", metadata["values"])
        _ensure_finite_scalar("safe_inference_ms", inference_ms)

        obs_steps.append(obs_array)
        action_steps.append(action_array)
        log_prob_steps.append(np.asarray(metadata["log_probs"], dtype=np.float32))
        reward_steps.append(reward_array)
        done_steps.append(done_array)
        hazard_steps.append(hazard_array)
        rear_end_label_steps.append(rear_end_labels)
        lane_change_label_steps.append(lane_change_labels)
        valid_send_target_steps.append(valid_send_targets)
        value_steps.append(np.asarray(metadata["values"], dtype=np.float32))

        packet_success.extend([float(info_dict.get(agent_id, {}).get("packet_success", 0.0)) for agent_id in agent_ids])
        snr_values.extend([float(info_dict.get(agent_id, {}).get("snr", 0.0)) for agent_id in agent_ids])
        delay_values.extend([float(info_dict.get(agent_id, {}).get("delay", 0.0)) for agent_id in agent_ids])
        network_delay_values.extend([float(info_dict.get(agent_id, {}).get("network_delay_ms", 0.0)) for agent_id in agent_ids])
        processing_delay_values.extend([float(info_dict.get(agent_id, {}).get("processing_delay_ms", 0.0)) for agent_id in agent_ids])
        packet_age_values.extend([float(info_dict.get(agent_id, {}).get("packet_age_ms", 0.0)) for agent_id in agent_ids])
        comm_actions.extend(comm_array.tolist())
        effective_comm_actions.extend(
            [float(info_dict.get(agent_id, {}).get("comm_action", 0.0)) for agent_id in agent_ids]
        )
        useful_comm_values.extend([float(info_dict.get(agent_id, {}).get("useful_comm", 0.0)) for agent_id in agent_ids])
        false_comm_values.extend([float(info_dict.get(agent_id, {}).get("false_comm", 0.0)) for agent_id in agent_ids])
        missed_critical_comm_values.extend(
            [float(info_dict.get(agent_id, {}).get("missed_critical_comm", 0.0)) for agent_id in agent_ids]
        )
        emergency_broadcast_hits.extend(
            [float(info_dict.get(agent_id, {}).get("emergency_broadcast_hit", 0.0)) for agent_id in agent_ids]
        )
        bandwidth_values.extend([float(info_dict.get(agent_id, {}).get("bandwidth_bytes", 0.0)) for agent_id in agent_ids])
        illegal_lane_change_attempts.extend(
            [float(info_dict.get(agent_id, {}).get("illegal_lane_change_attempt", 0.0)) for agent_id in agent_ids]
        )
        masked_lane_change_values.extend(
            [float(info_dict.get(agent_id, {}).get("masked_lane_change", 0.0)) for agent_id in agent_ids]
        )
        legality_mask_values.extend(
            [float(info_dict.get(agent_id, {}).get("legality_mask_applied", 0.0)) for agent_id in agent_ids]
        )
        invalid_maneuver_flags.extend(
            [float(info_dict.get(agent_id, {}).get("invalid_maneuver_flag", 0.0)) for agent_id in agent_ids]
        )
        for agent_id in agent_ids:
            for reason, count in info_dict.get(agent_id, {}).get("legality_reasons", {}).items():
                legality_reason_counts[str(reason)] = legality_reason_counts.get(str(reason), 0) + int(count)
        shield_interventions.extend(
            [float(info_dict.get(agent_id, {}).get("shield_intervened", 0.0)) for agent_id in agent_ids]
        )
        shield_override_magnitudes.extend(
            [float(info_dict.get(agent_id, {}).get("shield_override_magnitude", 0.0)) for agent_id in agent_ids]
        )
        shield_longitudinal_override_values.extend(
            [float(info_dict.get(agent_id, {}).get("shield_longitudinal_override_magnitude_ms2", 0.0)) for agent_id in agent_ids]
        )
        shield_lateral_override_values.extend(
            [float(info_dict.get(agent_id, {}).get("shield_lateral_override_flag", 0.0)) for agent_id in agent_ids]
        )
        shield_save_candidates.extend(
            [float(info_dict.get(agent_id, {}).get("shield_save_candidate", 0.0)) for agent_id in agent_ids]
        )
        prevented_collision_proxy_counts.extend(
            [float(info_dict.get(agent_id, {}).get("prevented_collision_proxy", 0.0)) for agent_id in agent_ids]
        )
        for agent_id in agent_ids:
            for reason, count in info_dict.get(agent_id, {}).get("shield_reason_codes", {}).items():
                shield_reason_counts[str(reason)] = shield_reason_counts.get(str(reason), 0) + int(count)
        target_lane_ttc_front_values.extend(
            [float(info_dict.get(agent_id, {}).get("target_lane_ttc_front", float("inf"))) for agent_id in agent_ids]
        )
        target_lane_ttc_rear_values.extend(
            [float(info_dict.get(agent_id, {}).get("target_lane_ttc_rear", float("inf"))) for agent_id in agent_ids]
        )
        post_shield_ttc_values.extend(
            [float(info_dict.get(agent_id, {}).get("post_shield_ttc", float("inf"))) for agent_id in agent_ids]
        )
        predicted_ttc_raw_values.extend(np.asarray(metadata.get("predicted_min_ttc_raw", np.zeros(len(agent_ids))), dtype=np.float32).tolist())
        predicted_ttc_capped_values.extend(np.asarray(metadata.get("predicted_min_ttc_capped", np.zeros(len(agent_ids))), dtype=np.float32).tolist())
        rear_end_risk_values.extend(np.asarray(metadata.get("rear_end_risk", hazard_array), dtype=np.float32).tolist())
        lane_change_risk_values.extend(np.asarray(metadata.get("lane_change_risk", np.zeros(len(agent_ids))), dtype=np.float32).tolist())
        risk_uncertainty_values.extend(np.asarray(metadata.get("risk_uncertainty", np.zeros(len(agent_ids))), dtype=np.float32).tolist())
        observed_future_min_ttc_values.extend(
            [
                min(
                    float(info_dict.get(agent_id, {}).get("post_shield_ttc", float("inf"))),
                    float(info_dict.get(agent_id, {}).get("target_lane_ttc_front", float("inf"))),
                    float(info_dict.get(agent_id, {}).get("target_lane_ttc_rear", float("inf"))),
                )
                for agent_id in agent_ids
            ]
        )
        common_info = info_dict.get("__common__", {})
        if trace_on:
            for agent_idx, agent_id in enumerate(agent_ids):
                agent_info = info_dict.get(agent_id, {})
                trace_row = {
                    "sim_time": common_info.get("sim_time", episode_length),
                    "vehicle_id": agent_info.get("vehicle_id", agent_id),
                    "family": common_info.get("family", env.config.get("benchmark", {}).get("family", "standard")),
                    "seed": seed,
                    "method": trace_method,
                    "lane_id": agent_info.get("lane_id", ""),
                    "vehicle_type": agent_info.get("vehicle_type", ""),
                    "leader_vehicle_type": agent_info.get("leader_vehicle_type", ""),
                    "speed": agent_info.get("speed", ""),
                    "acceleration": agent_info.get("acceleration", ""),
                    "leader_id": agent_info.get("leader_id", ""),
                    "leader_gap": agent_info.get("leader_gap", agent_info.get("gap", "")),
                    "relative_speed_to_leader": agent_info.get("relative_speed_to_leader", ""),
                    "ttc": agent_info.get("ttc", ""),
                    "min_ttc_so_far": agent_info.get("min_ttc_so_far", ""),
                    "lane_change_state": agent_info.get("lane_change_state", ""),
                    "merge_conflict_flag": agent_info.get("merge_conflict_flag", agent_info.get("unsafe_merge", "")),
                    "brake_event_active": common_info.get("brake_event_active", ""),
                    "blackout_active": common_info.get("blackout_active", ""),
                    "packet_age": agent_info.get("packet_age_ms", ""),
                    "shield_action": agent_info.get("shield_intervened", ""),
                    "legality_mask_applied": agent_info.get("legality_mask_applied", ""),
                    "raw_action": agent_info.get("raw_action", ""),
                    "post_shield_action": agent_info.get("post_shield_action", ""),
                    "primary_safety_event": agent_info.get("primary_safety_event", ""),
                    "collision_event": agent_info.get("collision_event", agent_info.get("collision", "")),
                    "near_collision_event": agent_info.get("near_collision_event", agent_info.get("near_collision", "")),
                    "blackout_start": common_info.get("blackout_start", ""),
                    "blackout_end": common_info.get("blackout_end", ""),
                    "critical_event_start": common_info.get("critical_event_start", ""),
                    "critical_event_end": common_info.get("critical_event_end", ""),
                    "brake_event_time": common_info.get("brake_event_time", ""),
                    "whether_critical_event_overlaps_blackout": common_info.get(
                        "whether_critical_event_overlaps_blackout", ""
                    ),
                }
                if full_state_trace_on:
                    trace_row.update(
                        {
                            "difficulty": env.config.get("benchmark", {}).get("difficulty", ""),
                            "episode_index": 0,
                        }
                    )
                    if recovery_trace_targets:
                        target_valid = float(recovery_trace_targets["target_valid"][agent_idx])
                        target_action = int(recovery_trace_targets["target_actions"][agent_idx])
                        selected_matches = bool(target_valid > 0.0 and int(action_array[agent_idx, 1]) == target_action)
                        trace_row.update(
                            {
                                "recovery_target_valid": target_valid,
                                "recovery_target_lateral_action": target_action,
                                "recovery_target_advantage": float(recovery_trace_targets["selected_advantage"][agent_idx]),
                                "same_lane_recoverability_score": float(recovery_trace_targets["same_lane_score"][agent_idx]),
                                "target_lane_recoverability_score": float(recovery_trace_targets["target_lane_score"][agent_idx]),
                                "selected_lateral_matches_recovery_target": float(selected_matches),
                            }
                        )
                    ranker_diagnostics = metadata.get("recovery_ranker", [])
                    if agent_idx < len(ranker_diagnostics):
                        trace_row.update(ranker_diagnostics[agent_idx])
                    for column in FULL_STATE_TRACE_EXTRA_COLUMNS:
                        trace_row.setdefault(column, agent_info.get(column, ""))
                trace_rows.append(trace_row)
        controlled_agent_count_values.append(float(common_info.get("controlled_agent_count", len(agent_ids))))
        evaluation_cohort_count_values.append(float(common_info.get("evaluation_cohort_count", len(agent_ids))))
        risk_exposed_vehicle_count_values.append(float(common_info.get("risk_exposed_vehicle_count", len(agent_ids))))
        spawn_success_count_values.append(float(common_info.get("spawn_success_count", 0.0)))
        valid_inserted_vehicle_count_values.append(float(common_info.get("valid_inserted_vehicle_count", 0.0)))
        candidate_valid_receiver_count_values.extend(
            [float(info_dict.get(agent_id, {}).get("candidate_valid_receiver_count", 0.0)) for agent_id in agent_ids]
        )
        near_collision_values.extend([float(info_dict.get(agent_id, {}).get("near_collision", 0.0)) for agent_id in agent_ids])
        ttc_violation_values.extend([float(info_dict.get(agent_id, {}).get("ttc_violation", 0.0)) for agent_id in agent_ids])
        unsafe_merge_values.extend([float(info_dict.get(agent_id, {}).get("unsafe_merge", 0.0)) for agent_id in agent_ids])
        step_latencies.append(float(info_dict.get("__common__", {}).get("step_time_ms", 0.0)))
        inference_latencies.append(inference_ms)
        episode_reward += float(np.mean(reward_array))
        collisions += int(any(info_dict.get(agent_id, {}).get("collision", False) for agent_id in agent_ids))
        collision_events += int(sum(bool(info_dict.get(agent_id, {}).get("collision", False)) for agent_id in agent_ids))
        total_agent_steps += len(agent_ids)
        episode_length += 1

        obs_dict = next_obs
        done = bool(terminated_dict.get("__all__", False) or truncated_dict.get("__all__", False))
        if not obs_dict:
            done = True
        if step_limit > 0 and episode_length >= step_limit:
            done = True

    mean_step_latency_ms, p95_step_latency_ms = _latency_stats(step_latencies)
    rollout_cls = ChirpSafeGraphRolloutEpisode if isinstance(agent, ChirpSafeGraphAgent) else SafeMAPPORolloutEpisode
    rollout_kwargs = dict(
        obs=np.asarray(obs_steps, dtype=np.float32),
        actions=np.asarray(action_steps, dtype=np.int64),
        log_probs=np.asarray(log_prob_steps, dtype=np.float32),
        rewards=np.asarray(reward_steps, dtype=np.float32),
        dones=np.asarray(done_steps, dtype=np.float32),
        rear_end_labels=np.asarray(rear_end_label_steps, dtype=np.float32),
        lane_change_labels=np.asarray(lane_change_label_steps, dtype=np.float32),
        hazards=np.asarray(hazard_steps, dtype=np.float32),
    )
    if rollout_cls is ChirpSafeGraphRolloutEpisode:
        rollout_kwargs["valid_send_targets"] = np.asarray(valid_send_target_steps, dtype=np.float32)
    episode = rollout_cls(**rollout_kwargs)
    ttc_cap = float(getattr(env, "flagship_ttc_cap_s", 10.0))
    predicted_raw_min = safe_min_ttc(predicted_ttc_raw_values, ttc_cap)
    attempted_sends = (
        float(np.sum((np.asarray(effective_comm_actions) != 0).astype(np.float32)))
        if effective_comm_actions
        else 0.0
    )
    critical_event_count = float(np.sum(missed_critical_comm_values) + np.sum(useful_comm_values)) if (missed_critical_comm_values or useful_comm_values) else 0.0
    emergency_event_count = float(np.sum(emergency_broadcast_hits) + np.sum(missed_critical_comm_values)) if (emergency_broadcast_hits or missed_critical_comm_values) else 0.0
    summary = {
        "regime": reset_info.get("regime", env.config.get("regime", "unknown")),
        "reward": episode_reward,
        "length": episode_length,
        "collision": collisions > 0,
        "collision_rate": float(collision_events / max(total_agent_steps, 1)),
        "near_collision_rate": float(np.mean(near_collision_values)) if near_collision_values else 0.0,
        "ttc_violation_rate": float(np.mean(ttc_violation_values)) if ttc_violation_values else 0.0,
        "unsafe_merge_rate": float(np.mean(unsafe_merge_values)) if unsafe_merge_values else 0.0,
        "avg_q_t": float(np.mean(packet_success)) if packet_success else 0.0,
        "avg_snr": float(np.mean(snr_values)) if snr_values else 0.0,
        "avg_delay": float(np.mean(delay_values)) if delay_values else 0.0,
        "avg_network_delay_ms": float(np.mean(network_delay_values)) if network_delay_values else 0.0,
        "avg_processing_delay_ms": float(np.mean(processing_delay_values)) if processing_delay_values else 0.0,
        "avg_packet_age_ms": float(np.mean(packet_age_values)) if packet_age_values else 0.0,
        "comm_usage_rate": float(attempted_sends / max(total_agent_steps, 1)) if effective_comm_actions else 0.0,
        "useful_comm_rate": float(np.sum(useful_comm_values) / max(attempted_sends, 1.0))
        if effective_comm_actions
        else 0.0,
        "false_comm_rate": float(np.sum(false_comm_values) / max(attempted_sends, 1.0)) if false_comm_values else 0.0,
        "missed_critical_comm_rate": float(np.sum(missed_critical_comm_values) / max(critical_event_count, 1.0)) if missed_critical_comm_values else 0.0,
        "bandwidth_per_episode_bytes": float(np.sum(bandwidth_values)) if bandwidth_values else 0.0,
        "emergency_broadcast_recall": float(np.sum(emergency_broadcast_hits) / max(emergency_event_count, 1.0)) if emergency_broadcast_hits else 0.0,
        "avg_value": float(np.mean(np.asarray(value_steps, dtype=np.float32))) if value_steps else 0.0,
        "latency_ms": mean_step_latency_ms,
        "mean_step_latency_ms": mean_step_latency_ms,
        "p95_step_latency_ms": p95_step_latency_ms,
        "inference_ms": float(np.mean(inference_latencies)) if inference_latencies else 0.0,
        "illegal_lane_change_attempt_rate": float(np.mean(illegal_lane_change_attempts)) if illegal_lane_change_attempts else 0.0,
        "legality_mask_rate": float(np.mean(legality_mask_values)) if legality_mask_values else 0.0,
        "masked_lane_change_rate": float(np.mean(masked_lane_change_values)) if masked_lane_change_values else 0.0,
        "legality_rule_trigger_counts": serialize_reason_counts(legality_reason_counts),
        "invalid_maneuver_flag": float(np.mean(invalid_maneuver_flags)) if invalid_maneuver_flags else 0.0,
        "shield_intervention_rate": float(np.mean(shield_interventions)) if shield_interventions else 0.0,
        "shield_override_magnitude": float(np.mean(shield_override_magnitudes)) if shield_override_magnitudes else 0.0,
        "shield_longitudinal_override_magnitude_ms2": float(np.mean(shield_longitudinal_override_values)) if shield_longitudinal_override_values else 0.0,
        "shield_lateral_override_flag": float(np.mean(shield_lateral_override_values)) if shield_lateral_override_values else 0.0,
        "shield_reason_code_counts": serialize_reason_counts(shield_reason_counts),
        "shield_save_rate": float(np.sum(shield_save_candidates) / max(np.sum(shield_interventions), 1.0)) if shield_interventions else 0.0,
        "prevented_collision_proxy_count": float(np.sum(prevented_collision_proxy_counts)) if prevented_collision_proxy_counts else 0.0,
        "target_lane_ttc_front_min": safe_min_ttc(target_lane_ttc_front_values, ttc_cap),
        "target_lane_ttc_rear_min": safe_min_ttc(target_lane_ttc_rear_values, ttc_cap),
        "post_shield_ttc_min": safe_min_ttc(post_shield_ttc_values, ttc_cap),
        "predicted_min_ttc_raw_s": predicted_raw_min,
        "predicted_min_ttc_capped_s": safe_min_ttc(predicted_ttc_capped_values, ttc_cap),
        "predicted_min_ttc_raw_sentinel": float(sentinel_ttc_flag(predicted_raw_min)),
        "rear_end_risk": float(np.mean(rear_end_risk_values)) if rear_end_risk_values else 0.0,
        "lane_change_risk": float(np.mean(lane_change_risk_values)) if lane_change_risk_values else 0.0,
        "rear_end_critical_label": float(np.mean(np.concatenate(rear_end_label_steps))) if rear_end_label_steps else 0.0,
        "lane_change_critical_label": float(np.mean(np.concatenate(lane_change_label_steps))) if lane_change_label_steps else 0.0,
        "observed_future_min_ttc_s": safe_min_ttc(observed_future_min_ttc_values, ttc_cap),
        "risk_uncertainty": float(np.mean(risk_uncertainty_values)) if risk_uncertainty_values else 0.0,
        "controlled_agent_count": float(np.mean(controlled_agent_count_values)) if controlled_agent_count_values else 0.0,
        "evaluation_cohort_count": float(np.mean(evaluation_cohort_count_values)) if evaluation_cohort_count_values else 0.0,
        "risk_exposed_vehicle_count": float(np.mean(risk_exposed_vehicle_count_values)) if risk_exposed_vehicle_count_values else 0.0,
        "spawn_success_count": float(np.mean(spawn_success_count_values)) if spawn_success_count_values else 0.0,
        "valid_inserted_vehicle_count": float(np.mean(valid_inserted_vehicle_count_values)) if valid_inserted_vehicle_count_values else 0.0,
        "candidate_valid_receiver_count": float(np.mean(candidate_valid_receiver_count_values)) if candidate_valid_receiver_count_values else 0.0,
    }
    for key, value in summary.items():
        if key not in {"regime", "legality_rule_trigger_counts", "shield_reason_code_counts"}:
            _ensure_finite_scalar(f"summary.{key}", float(value))
    if trace_on:
        _write_trace_rows(env.config, seed, trace_rows)
    return episode, summary


def run_ddqn_experiment(config: dict, config_path: str, test_episodes: int = 0) -> None:
    seed = int(config.get("seed", 42))
    _set_global_seed(seed)

    logger.info("Building environment and DDQN agent")
    env = SumoHighwayEnv(config)
    agent = DDQNAgent(config)
    metric_logger = TrainingLogger(config, experiment_name="ddqn_training")

    is_evaluate = test_episodes > 0
    total_episodes = test_episodes if is_evaluate else int(config["training"]["max_episodes"])
    max_total_steps = 0 if is_evaluate else int(config["training"].get("max_total_steps", 0))
    total_env_steps = 0
    checkpoint_dir = Path(__file__).parent / config["training"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Starting DDQN run: %d episodes | config=%s", total_episodes, config_path)
    for episode_idx in range(1, total_episodes + 1):
        obs, reset_info = env.reset(seed=seed + episode_idx)
        episode_exposure = _env_exposure_summary(env)
        regime = reset_info.get("regime", config.get("regime", "unknown"))
        metric_logger.set_regime(regime)

        done = False
        episode_reward = 0.0
        episode_length = 0
        qt_values = []
        losses = []
        q_values = []
        last_info = {}
        episode_start = time.perf_counter()
        step_latencies = []

        while not done:
            if max_total_steps > 0 and total_env_steps + episode_length >= max_total_steps:
                done = True
                break
            action = agent.select_action(obs, evaluate=is_evaluate)
            next_obs, reward, terminated, truncated, step_info = env.step(action)
            done = terminated or truncated

            if not is_evaluate:
                agent.store_transition(obs, action, reward, next_obs, done)
                loss_value, q_mean = agent.train_step()
                if loss_value > 0:
                    losses.append(loss_value)
                    q_values.append(q_mean)

            obs = next_obs
            episode_reward += reward
            episode_length += 1
            qt_values.append(step_info.get("q_t", 0.0))
            step_latencies.append(float(step_info.get("step_time_ms", 0.0)))
            last_info = step_info

        latency_ms = (time.perf_counter() - episode_start) * 1000.0 / max(episode_length, 1)
        mean_step_latency_ms, p95_step_latency_ms = _latency_stats(step_latencies)
        total_env_steps += episode_length
        metric_logger.log_episode(
            episode=episode_idx,
            regime=regime,
            total_reward=episode_reward,
            length=episode_length,
            collision=last_info.get("collision", False),
            avg_q_t=float(np.mean(qt_values)) if qt_values else 0.0,
            avg_loss=float(np.mean(losses)) if losses else 0.0,
            avg_q_value=float(np.mean(q_values)) if q_values else 0.0,
            latency_ms=latency_ms,
            collision_rate=float(last_info.get("collision", False)),
            avg_snr=float(last_info.get("snr", 0.0)),
            avg_delay=float(last_info.get("delay", 0.0)),
            mean_step_latency_ms=mean_step_latency_ms,
            p95_step_latency_ms=p95_step_latency_ms,
            controlled_agent_count=episode_exposure["controlled_agent_count"],
            evaluation_cohort_count=episode_exposure["evaluation_cohort_count"],
            risk_exposed_vehicle_count=episode_exposure["risk_exposed_vehicle_count"],
            spawn_success_count=episode_exposure["spawn_success_count"],
            valid_inserted_vehicle_count=episode_exposure["valid_inserted_vehicle_count"],
        )

        if episode_idx % config["training"]["log_freq"] == 0:
            logger.info("[%s] %s", regime, metric_logger.summary())
            metric_logger.flush()

        if not is_evaluate and episode_idx % config["training"]["checkpoint_freq"] == 0:
            checkpoint_path = checkpoint_dir / f"ddqn_{regime}_ep{episode_idx:04d}.pth"
            agent.save_checkpoint(str(checkpoint_path))
            logger.info("Checkpoint saved: %s", checkpoint_path)

        if max_total_steps > 0 and total_env_steps >= max_total_steps:
            logger.info("Stopping DDQN run at step budget %d/%d", total_env_steps, max_total_steps)
            break

    env.close()
    metric_logger.flush()
    logger.info("DDQN run complete. Metrics at: %s", metric_logger.csv_path)


def run_mappo_experiment(config: dict, config_path: str, test_episodes: int = 0) -> None:
    seed = int(config.get("seed", 42))
    _set_global_seed(seed)

    is_evaluate = test_episodes > 0
    total_episodes = test_episodes if is_evaluate else int(config["training"]["max_episodes"])
    max_total_steps = 0 if is_evaluate else int(config["training"].get("max_total_steps", 0))
    total_env_steps = 0
    checkpoint_dir = Path(__file__).parent / config["training"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metric_logger = TrainingLogger(config, experiment_name="mappo_training")

    logger.info(
        "Starting MAPPO run: %d episodes | stage=%s | config=%s",
        total_episodes,
        config["training"].get("curriculum_stage", "unknown"),
        config_path,
    )

    num_envs = int(config["training"].get("num_envs", 1))
    agent = MAPPOAgent(config)

    if num_envs <= 1 or is_evaluate:
        env = SumoHighwayEnv(config)
        for episode_idx in range(1, total_episodes + 1):
            step_limit = _remaining_step_budget(max_total_steps, total_env_steps)
            if max_total_steps > 0 and step_limit == 0:
                logger.info("Stopping MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
                break
            rollout, summary = _collect_mappo_episode(
                env,
                agent,
                seed=seed + episode_idx,
                evaluate=is_evaluate,
                step_limit=step_limit,
            )
            update_metrics = _empty_mappo_update_metrics()
            if not is_evaluate:
                invalid_reason = _mappo_rollout_invalid_reason(rollout)
                if invalid_reason:
                    summary = _mark_mappo_summary_invalid(summary, invalid_reason)
                    logger.warning(
                        "Skipping invalid Bridge MAPPO rollout at episode %d (seed=%d): %s",
                        episode_idx,
                        seed + episode_idx,
                        invalid_reason,
                    )
                    metric_logger.set_regime(summary["regime"])
                    metric_logger.log_episode(
                        episode=episode_idx,
                        regime=summary["regime"],
                        total_reward=summary["reward"],
                        length=summary["length"],
                        collision=summary["collision"],
                        avg_q_t=summary["avg_q_t"],
                        avg_loss=0.0,
                        avg_q_value=summary["avg_value"],
                        latency_ms=summary["latency_ms"],
                        inference_ms=summary["inference_ms"],
                        collision_rate=summary["collision_rate"],
                        avg_snr=summary["avg_snr"],
                        avg_delay=summary["avg_delay"],
                        comm_usage_rate=summary["comm_usage_rate"],
                        false_comm_rate=summary["false_comm_rate"],
                        mean_step_latency_ms=summary["mean_step_latency_ms"],
                        p95_step_latency_ms=summary["p95_step_latency_ms"],
                        controlled_agent_count=summary["controlled_agent_count"],
                        evaluation_cohort_count=summary["evaluation_cohort_count"],
                        risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
                        spawn_success_count=summary["spawn_success_count"],
                        valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
                        invalid_rollout_skip_count=summary["invalid_rollout_skip_count"],
                        invalid_rollout_skip_rate=summary["invalid_rollout_skip_rate"],
                        invalid_rollout_skip_reason_counts=summary["invalid_rollout_skip_reason_counts"],
                    )
                    continue
                total_env_steps += summary["length"]
                progress = _training_progress(episode_idx, total_episodes, total_env_steps, max_total_steps)
                update_metrics = agent.update([rollout], progress=progress)
                for name, value in update_metrics.items():
                    _ensure_finite_scalar(f"update.{name}", float(value))
            else:
                total_env_steps += summary["length"]

            metric_logger.set_regime(summary["regime"])
            metric_logger.log_episode(
                episode=episode_idx,
                regime=summary["regime"],
                total_reward=summary["reward"],
                length=summary["length"],
                collision=summary["collision"],
                avg_q_t=summary["avg_q_t"],
                avg_loss=update_metrics["policy_loss"] + update_metrics["value_loss"] + update_metrics["hazard_loss"],
                avg_q_value=summary["avg_value"],
                latency_ms=summary["latency_ms"],
                inference_ms=summary["inference_ms"],
                collision_rate=summary["collision_rate"],
                avg_snr=summary["avg_snr"],
                avg_delay=summary["avg_delay"],
                comm_usage_rate=summary["comm_usage_rate"],
                false_comm_rate=summary["false_comm_rate"],
                mean_step_latency_ms=summary["mean_step_latency_ms"],
                p95_step_latency_ms=summary["p95_step_latency_ms"],
                controlled_agent_count=summary["controlled_agent_count"],
                evaluation_cohort_count=summary["evaluation_cohort_count"],
                risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
                spawn_success_count=summary["spawn_success_count"],
                valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
                invalid_rollout_skip_count=summary["invalid_rollout_skip_count"],
                invalid_rollout_skip_rate=summary["invalid_rollout_skip_rate"],
                invalid_rollout_skip_reason_counts=summary["invalid_rollout_skip_reason_counts"],
            )

            if episode_idx % config["training"]["log_freq"] == 0:
                logger.info("[%s] %s", summary["regime"], metric_logger.summary())
                metric_logger.flush()

            if not is_evaluate and episode_idx % config["training"]["checkpoint_freq"] == 0:
                checkpoint_path = checkpoint_dir / f"mappo_ep{episode_idx:04d}.pth"
                agent.save_checkpoint(str(checkpoint_path))
                logger.info("Checkpoint saved: %s", checkpoint_path)

            if max_total_steps > 0 and total_env_steps >= max_total_steps:
                logger.info("Stopping MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
                break

        env.close()
        metric_logger.flush()
        logger.info("MAPPO run complete. Metrics at: %s", metric_logger.csv_path)
        return

    mp_ctx = mp.get_context("spawn")
    completed_episodes = 0
    batch_index = 0

    while completed_episodes < total_episodes:
        remaining_steps = _remaining_step_budget(max_total_steps, total_env_steps)
        if max_total_steps > 0 and remaining_steps == 0:
            logger.info("Stopping MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
            break
        if max_total_steps > 0:
            logger.info("Strict max-steps with parallel MAPPO falls back to a single worker batch")
            active_workers = 1
        else:
            active_workers = min(num_envs, total_episodes - completed_episodes)
        queue = mp_ctx.Queue()
        processes = []
        current_state = agent.state_dict()["model"]

        for worker_idx in range(active_workers):
            worker_seed = seed + completed_episodes + worker_idx + 1
            process = mp_ctx.Process(
                target=_mappo_worker_once,
                args=(worker_idx, config, current_state, False, worker_seed, queue),
            )
            process.start()
            processes.append(process)

        rollouts = []
        summaries = []
        for _ in range(active_workers):
            result = queue.get()
            if "error" in result:
                raise RuntimeError(f"MAPPO worker {result['worker_id']} failed: {result['error']}")
            rollouts.append(result["rollout"])
            summaries.append(result["summary"])

        for process in processes:
            process.join()
        queue.close()

        batch_index += 1
        total_env_steps += int(sum(summary["length"] for summary in summaries))
        progress = _training_progress(
            completed_episodes + active_workers,
            total_episodes,
            total_env_steps,
            max_total_steps,
        )
        valid_rollouts = []
        invalid_reasons = []
        invalid_reasons_by_index: dict[int, str] = {}
        for idx, rollout in enumerate(rollouts):
            invalid_reason = _mappo_rollout_invalid_reason(rollout)
            if invalid_reason:
                invalid_reasons.append(invalid_reason)
                invalid_reasons_by_index[idx] = invalid_reason
            else:
                valid_rollouts.append(rollout)
        if invalid_reasons:
            logger.warning("Skipping %d invalid Bridge MAPPO rollout(s) in batch %d: %s", len(invalid_reasons), batch_index, ",".join(invalid_reasons))
        update_metrics = _empty_mappo_update_metrics()
        if valid_rollouts:
            update_metrics = agent.update(valid_rollouts, progress=progress)
        else:
            logger.warning("Skipping Bridge MAPPO update batch %d because no valid rollouts were collected", batch_index)
        for name, value in update_metrics.items():
            _ensure_finite_scalar(f"update.{name}", float(value))

        for summary_idx, summary in enumerate(summaries):
            if summary_idx in invalid_reasons_by_index:
                summary = _mark_mappo_summary_invalid(summary, invalid_reasons_by_index[summary_idx])
            completed_episodes += 1
            metric_logger.set_regime(summary["regime"])
            metric_logger.log_episode(
                episode=completed_episodes,
                regime=summary["regime"],
                total_reward=summary["reward"],
                length=summary["length"],
                collision=summary["collision"],
                avg_q_t=summary["avg_q_t"],
                avg_loss=update_metrics["policy_loss"] + update_metrics["value_loss"] + update_metrics["hazard_loss"],
                avg_q_value=summary["avg_value"],
                latency_ms=summary["latency_ms"],
                inference_ms=summary["inference_ms"],
                collision_rate=summary["collision_rate"],
                avg_snr=summary["avg_snr"],
                avg_delay=summary["avg_delay"],
                comm_usage_rate=summary["comm_usage_rate"],
                false_comm_rate=summary["false_comm_rate"],
                mean_step_latency_ms=summary["mean_step_latency_ms"],
                p95_step_latency_ms=summary["p95_step_latency_ms"],
                controlled_agent_count=summary["controlled_agent_count"],
                evaluation_cohort_count=summary["evaluation_cohort_count"],
                risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
                spawn_success_count=summary["spawn_success_count"],
                valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
                invalid_rollout_skip_count=summary["invalid_rollout_skip_count"],
                invalid_rollout_skip_rate=summary["invalid_rollout_skip_rate"],
                invalid_rollout_skip_reason_counts=summary["invalid_rollout_skip_reason_counts"],
            )

            if completed_episodes % config["training"]["log_freq"] == 0:
                logger.info("[%s] %s", summary["regime"], metric_logger.summary())
                metric_logger.flush()

            if completed_episodes % config["training"]["checkpoint_freq"] == 0:
                checkpoint_path = checkpoint_dir / f"mappo_ep{completed_episodes:04d}.pth"
                agent.save_checkpoint(str(checkpoint_path))
                logger.info("Checkpoint saved: %s", checkpoint_path)

        if max_total_steps > 0 and total_env_steps >= max_total_steps:
            logger.info("Stopping MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
            break

    metric_logger.flush()
    logger.info("MAPPO run complete. Metrics at: %s", metric_logger.csv_path)


def run_safe_mappo_experiment(config: dict, config_path: str, test_episodes: int = 0) -> None:
    seed = int(config.get("seed", 42))
    _set_global_seed(seed)

    is_evaluate = test_episodes > 0
    total_episodes = test_episodes if is_evaluate else int(config["training"]["max_episodes"])
    max_total_steps = 0 if is_evaluate else int(config["training"].get("max_total_steps", 0))

    checkpoint_dir = Path(__file__).parent / config["training"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metric_logger = TrainingLogger(config, experiment_name="safe_mappo_training")
    env = SumoHighwayEnv(config)
    agent = SafeMAPPOAgent(config)
    total_env_steps = 0

    logger.info("Starting Safe MAPPO run: %d episodes | config=%s", total_episodes, config_path)
    for episode_idx in range(1, total_episodes + 1):
        step_limit = _remaining_step_budget(max_total_steps, total_env_steps)
        if max_total_steps > 0 and step_limit == 0:
            logger.info("Stopping Safe MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
            break
        rollout, summary = _collect_safe_episode(
            env,
            agent,
            seed=seed + episode_idx,
            evaluate=is_evaluate,
            step_limit=step_limit,
        )
        if rollout.obs.size == 0:
            logger.warning("Skipping empty Safe MAPPO rollout at episode %d (seed=%d)", episode_idx, seed + episode_idx)
            continue
        update_metrics = {"policy_loss": 0.0, "value_loss": 0.0, "risk_loss": 0.0}
        total_env_steps += summary["length"]
        if not is_evaluate:
            progress = _training_progress(episode_idx, total_episodes, total_env_steps, max_total_steps)
            update_metrics = agent.update([rollout], progress=progress)
            for name, value in update_metrics.items():
                _ensure_finite_scalar(f"safe_update.{name}", float(value))

        metric_logger.set_regime(summary["regime"])
        metric_logger.log_episode(
            episode=episode_idx,
            regime=summary["regime"],
            total_reward=summary["reward"],
            length=summary["length"],
            collision=summary["collision"],
            avg_q_t=summary["avg_q_t"],
            avg_loss=update_metrics["policy_loss"] + update_metrics["value_loss"] + update_metrics["risk_loss"],
            avg_q_value=summary["avg_value"],
            latency_ms=summary["latency_ms"],
            inference_ms=summary["inference_ms"],
            collision_rate=summary["collision_rate"],
            avg_snr=summary["avg_snr"],
            avg_delay=summary["avg_delay"],
            comm_usage_rate=summary["comm_usage_rate"],
            false_comm_rate=summary["false_comm_rate"],
            illegal_lane_change_attempt_rate=summary["illegal_lane_change_attempt_rate"],
            near_collision_rate=summary["near_collision_rate"],
            ttc_violation_rate=summary["ttc_violation_rate"],
            unsafe_merge_rate=summary["unsafe_merge_rate"],
            legality_mask_rate=summary["legality_mask_rate"],
            legality_rule_trigger_counts=summary["legality_rule_trigger_counts"],
            invalid_maneuver_flag=summary["invalid_maneuver_flag"],
            masked_lane_change_rate=summary["masked_lane_change_rate"],
            shield_intervention_rate=summary["shield_intervention_rate"],
            shield_override_magnitude=summary["shield_override_magnitude"],
            shield_longitudinal_override_magnitude_ms2=summary["shield_longitudinal_override_magnitude_ms2"],
            shield_lateral_override_flag=summary["shield_lateral_override_flag"],
            shield_reason_code_counts=summary["shield_reason_code_counts"],
            shield_save_rate=summary["shield_save_rate"],
            prevented_collision_proxy_count=summary["prevented_collision_proxy_count"],
            target_lane_ttc_front_min=summary["target_lane_ttc_front_min"],
            target_lane_ttc_rear_min=summary["target_lane_ttc_rear_min"],
            post_shield_ttc_min=summary["post_shield_ttc_min"],
            predicted_min_ttc_raw_s=summary["predicted_min_ttc_raw_s"],
            predicted_min_ttc_capped_s=summary["predicted_min_ttc_capped_s"],
            predicted_min_ttc_raw_sentinel=summary["predicted_min_ttc_raw_sentinel"],
            rear_end_risk=summary["rear_end_risk"],
            lane_change_risk=summary["lane_change_risk"],
            rear_end_critical_label=summary["rear_end_critical_label"],
            lane_change_critical_label=summary["lane_change_critical_label"],
            observed_future_min_ttc_s=summary["observed_future_min_ttc_s"],
            risk_uncertainty=summary["risk_uncertainty"],
            useful_comm_rate=summary["useful_comm_rate"],
            missed_critical_comm_rate=summary["missed_critical_comm_rate"],
            avg_packet_age_ms=summary["avg_packet_age_ms"],
            bandwidth_per_episode_bytes=summary["bandwidth_per_episode_bytes"],
            emergency_broadcast_recall=summary["emergency_broadcast_recall"],
            avg_network_delay_ms=summary["avg_network_delay_ms"],
            avg_processing_delay_ms=summary["avg_processing_delay_ms"],
            controlled_agent_count=summary["controlled_agent_count"],
            evaluation_cohort_count=summary["evaluation_cohort_count"],
            risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
            spawn_success_count=summary["spawn_success_count"],
            valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
            candidate_valid_receiver_count=summary["candidate_valid_receiver_count"],
            mean_step_latency_ms=summary["mean_step_latency_ms"],
            p95_step_latency_ms=summary["p95_step_latency_ms"],
        )

        if episode_idx % config["training"]["log_freq"] == 0:
            logger.info("[%s] %s", summary["regime"], metric_logger.summary())
            metric_logger.flush()

        if not is_evaluate and episode_idx % config["training"]["checkpoint_freq"] == 0:
            checkpoint_path = checkpoint_dir / f"safe_mappo_ep{episode_idx:04d}.pth"
            agent.save_checkpoint(str(checkpoint_path))
            logger.info("Checkpoint saved: %s", checkpoint_path)

        if max_total_steps > 0 and total_env_steps >= max_total_steps:
            logger.info("Stopping Safe MAPPO run at step budget %d/%d", total_env_steps, max_total_steps)
            break

    env.close()
    metric_logger.flush()
    logger.info("Safe MAPPO run complete. Metrics at: %s", metric_logger.csv_path)


def run_chirp_experiment(config: dict, config_path: str, test_episodes: int = 0) -> None:
    seed = int(config.get("seed", 42))
    _set_global_seed(seed)

    is_evaluate = test_episodes > 0
    total_episodes = test_episodes if is_evaluate else int(config["training"]["max_episodes"])
    max_total_steps = 0 if is_evaluate else int(config["training"].get("max_total_steps", 0))

    checkpoint_dir = Path(__file__).parent / config["training"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metric_logger = TrainingLogger(config, experiment_name="chirp_safegraph_training")
    env = SumoHighwayEnv(config)
    agent = ChirpSafeGraphAgent(config)
    total_env_steps = 0

    logger.info("Starting CHIRP-SafeGraph run: %d episodes | config=%s", total_episodes, config_path)
    for episode_idx in range(1, total_episodes + 1):
        step_limit = _remaining_step_budget(max_total_steps, total_env_steps)
        if max_total_steps > 0 and step_limit == 0:
            logger.info("Stopping CHIRP-SafeGraph run at step budget %d/%d", total_env_steps, max_total_steps)
            break
        rollout, summary = _collect_safe_episode(
            env,
            agent,
            seed=seed + episode_idx,
            evaluate=is_evaluate,
            step_limit=step_limit,
        )
        if rollout.obs.size == 0:
            logger.warning("Skipping empty CHIRP rollout at episode %d (seed=%d)", episode_idx, seed + episode_idx)
            continue
        update_metrics = {"policy_loss": 0.0, "value_loss": 0.0, "risk_loss": 0.0, "ttc_loss": 0.0}
        total_env_steps += summary["length"]
        if not is_evaluate:
            progress = _training_progress(episode_idx, total_episodes, total_env_steps, max_total_steps)
            update_metrics = agent.update([rollout], progress=progress)
            for name, value in update_metrics.items():
                _ensure_finite_scalar(f"chirp_update.{name}", float(value))
            if getattr(agent, "recovery_debug_logging", False):
                logger.info(
                    "CHIRP recovery_aux: loss=%.6f target_rate=%.6f target_action_rate=%.6f valid_count=%.1f",
                    float(update_metrics.get("recovery_aux_loss", 0.0)),
                    float(update_metrics.get("recovery_target_rate", 0.0)),
                    float(update_metrics.get("recovery_target_action_rate", 0.0)),
                    float(update_metrics.get("recovery_target_valid_count", 0.0)),
                )

        metric_logger.set_regime(summary["regime"])
        metric_logger.log_episode(
            episode=episode_idx,
            regime=summary["regime"],
            total_reward=summary["reward"],
            length=summary["length"],
            collision=summary["collision"],
            avg_q_t=summary["avg_q_t"],
            avg_loss=update_metrics["policy_loss"] + update_metrics["value_loss"] + update_metrics["risk_loss"] + update_metrics.get("ttc_loss", 0.0),
            avg_q_value=summary["avg_value"],
            latency_ms=summary["latency_ms"],
            inference_ms=summary["inference_ms"],
            collision_rate=summary["collision_rate"],
            avg_snr=summary["avg_snr"],
            avg_delay=summary["avg_delay"],
            comm_usage_rate=summary["comm_usage_rate"],
            false_comm_rate=summary["false_comm_rate"],
            illegal_lane_change_attempt_rate=summary["illegal_lane_change_attempt_rate"],
            near_collision_rate=summary["near_collision_rate"],
            ttc_violation_rate=summary["ttc_violation_rate"],
            unsafe_merge_rate=summary["unsafe_merge_rate"],
            legality_mask_rate=summary["legality_mask_rate"],
            legality_rule_trigger_counts=summary["legality_rule_trigger_counts"],
            invalid_maneuver_flag=summary["invalid_maneuver_flag"],
            masked_lane_change_rate=summary["masked_lane_change_rate"],
            shield_intervention_rate=summary["shield_intervention_rate"],
            shield_override_magnitude=summary["shield_override_magnitude"],
            shield_longitudinal_override_magnitude_ms2=summary["shield_longitudinal_override_magnitude_ms2"],
            shield_lateral_override_flag=summary["shield_lateral_override_flag"],
            shield_reason_code_counts=summary["shield_reason_code_counts"],
            shield_save_rate=summary["shield_save_rate"],
            prevented_collision_proxy_count=summary["prevented_collision_proxy_count"],
            target_lane_ttc_front_min=summary["target_lane_ttc_front_min"],
            target_lane_ttc_rear_min=summary["target_lane_ttc_rear_min"],
            post_shield_ttc_min=summary["post_shield_ttc_min"],
            predicted_min_ttc_raw_s=summary["predicted_min_ttc_raw_s"],
            predicted_min_ttc_capped_s=summary["predicted_min_ttc_capped_s"],
            predicted_min_ttc_raw_sentinel=summary["predicted_min_ttc_raw_sentinel"],
            rear_end_risk=summary["rear_end_risk"],
            lane_change_risk=summary["lane_change_risk"],
            rear_end_critical_label=summary["rear_end_critical_label"],
            lane_change_critical_label=summary["lane_change_critical_label"],
            observed_future_min_ttc_s=summary["observed_future_min_ttc_s"],
            risk_uncertainty=summary["risk_uncertainty"],
            useful_comm_rate=summary["useful_comm_rate"],
            missed_critical_comm_rate=summary["missed_critical_comm_rate"],
            avg_packet_age_ms=summary["avg_packet_age_ms"],
            bandwidth_per_episode_bytes=summary["bandwidth_per_episode_bytes"],
            emergency_broadcast_recall=summary["emergency_broadcast_recall"],
            avg_network_delay_ms=summary["avg_network_delay_ms"],
            avg_processing_delay_ms=summary["avg_processing_delay_ms"],
            controlled_agent_count=summary["controlled_agent_count"],
            evaluation_cohort_count=summary["evaluation_cohort_count"],
            risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
            spawn_success_count=summary["spawn_success_count"],
            valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
            candidate_valid_receiver_count=summary["candidate_valid_receiver_count"],
            mean_step_latency_ms=summary["mean_step_latency_ms"],
            p95_step_latency_ms=summary["p95_step_latency_ms"],
        )

        if episode_idx % config["training"]["log_freq"] == 0:
            logger.info("[%s] %s", summary["regime"], metric_logger.summary())
            metric_logger.flush()

        if not is_evaluate and episode_idx % config["training"]["checkpoint_freq"] == 0:
            checkpoint_path = checkpoint_dir / f"chirp_safegraph_ep{episode_idx:04d}.pth"
            agent.save_checkpoint(str(checkpoint_path))
            logger.info("Checkpoint saved: %s", checkpoint_path)

        if max_total_steps > 0 and total_env_steps >= max_total_steps:
            logger.info("Stopping CHIRP-SafeGraph run at step budget %d/%d", total_env_steps, max_total_steps)
            break

    env.close()
    metric_logger.flush()
    logger.info("CHIRP-SafeGraph run complete. Metrics at: %s", metric_logger.csv_path)


def run_heuristic_experiment(config: dict, config_path: str, test_episodes: int = 0) -> None:
    seed = int(config.get("seed", 42))
    _set_global_seed(seed)

    total_episodes = test_episodes if test_episodes > 0 else int(config["training"]["max_episodes"])
    checkpoint_dir = Path(__file__).parent / config["training"]["checkpoint_dir"]
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    experiment_name = "no_agent" if str(config["agent"]["type"]).lower() == "no_agent" else "heuristic"
    metric_logger = TrainingLogger(config, experiment_name=experiment_name)
    env = SumoHighwayEnv(config)
    heuristic_name = "no_agent" if experiment_name == "no_agent" else str(config.get("heuristic", {}).get("policy", "aeb_ttc"))
    agent = HeuristicAgent(config, policy_name=heuristic_name)

    logger.info("Starting heuristic run: %d episodes | config=%s", total_episodes, config_path)
    for episode_idx in range(1, total_episodes + 1):
        _, summary = _collect_safe_episode(env, agent, seed=seed + episode_idx, evaluate=True)
        metric_logger.set_regime(summary["regime"])
        metric_logger.log_episode(
            episode=episode_idx,
            regime=summary["regime"],
            total_reward=summary["reward"],
            length=summary["length"],
            collision=summary["collision"],
            avg_q_t=summary["avg_q_t"],
            avg_loss=0.0,
            avg_q_value=summary["avg_value"],
            latency_ms=summary["latency_ms"],
            inference_ms=summary["inference_ms"],
            collision_rate=summary["collision_rate"],
            avg_snr=summary["avg_snr"],
            avg_delay=summary["avg_delay"],
            comm_usage_rate=summary["comm_usage_rate"],
            false_comm_rate=summary["false_comm_rate"],
            illegal_lane_change_attempt_rate=summary["illegal_lane_change_attempt_rate"],
            near_collision_rate=summary["near_collision_rate"],
            ttc_violation_rate=summary["ttc_violation_rate"],
            unsafe_merge_rate=summary["unsafe_merge_rate"],
            legality_mask_rate=summary["legality_mask_rate"],
            legality_rule_trigger_counts=summary["legality_rule_trigger_counts"],
            invalid_maneuver_flag=summary["invalid_maneuver_flag"],
            masked_lane_change_rate=summary["masked_lane_change_rate"],
            shield_intervention_rate=summary["shield_intervention_rate"],
            shield_override_magnitude=summary["shield_override_magnitude"],
            shield_longitudinal_override_magnitude_ms2=summary["shield_longitudinal_override_magnitude_ms2"],
            shield_lateral_override_flag=summary["shield_lateral_override_flag"],
            shield_reason_code_counts=summary["shield_reason_code_counts"],
            shield_save_rate=summary["shield_save_rate"],
            prevented_collision_proxy_count=summary["prevented_collision_proxy_count"],
            target_lane_ttc_front_min=summary["target_lane_ttc_front_min"],
            target_lane_ttc_rear_min=summary["target_lane_ttc_rear_min"],
            post_shield_ttc_min=summary["post_shield_ttc_min"],
            predicted_min_ttc_raw_s=summary["predicted_min_ttc_raw_s"],
            predicted_min_ttc_capped_s=summary["predicted_min_ttc_capped_s"],
            predicted_min_ttc_raw_sentinel=summary["predicted_min_ttc_raw_sentinel"],
            rear_end_risk=summary["rear_end_risk"],
            lane_change_risk=summary["lane_change_risk"],
            rear_end_critical_label=summary["rear_end_critical_label"],
            lane_change_critical_label=summary["lane_change_critical_label"],
            observed_future_min_ttc_s=summary["observed_future_min_ttc_s"],
            risk_uncertainty=summary["risk_uncertainty"],
            useful_comm_rate=summary["useful_comm_rate"],
            missed_critical_comm_rate=summary["missed_critical_comm_rate"],
            avg_packet_age_ms=summary["avg_packet_age_ms"],
            bandwidth_per_episode_bytes=summary["bandwidth_per_episode_bytes"],
            emergency_broadcast_recall=summary["emergency_broadcast_recall"],
            avg_network_delay_ms=summary["avg_network_delay_ms"],
            avg_processing_delay_ms=summary["avg_processing_delay_ms"],
            controlled_agent_count=summary["controlled_agent_count"],
            evaluation_cohort_count=summary["evaluation_cohort_count"],
            risk_exposed_vehicle_count=summary["risk_exposed_vehicle_count"],
            spawn_success_count=summary["spawn_success_count"],
            valid_inserted_vehicle_count=summary["valid_inserted_vehicle_count"],
            candidate_valid_receiver_count=summary["candidate_valid_receiver_count"],
            mean_step_latency_ms=summary["mean_step_latency_ms"],
            p95_step_latency_ms=summary["p95_step_latency_ms"],
        )
        metric_logger.flush()

    env.close()
    logger.info("Heuristic run complete. Metrics at: %s", metric_logger.csv_path)


def run_experiment(
    config_path: str,
    test_episodes: int = 0,
    max_steps: int = 0,
    overrides: Iterable[str] | None = None,
) -> None:
    enforce_linux_runtime()
    logger.info("Loading config: %s", config_path)
    config = load_config(config_path, overrides=overrides)
    if max_steps > 0:
        config["training"]["max_total_steps"] = int(max_steps)
    agent_type = str(config.get("agent", {}).get("type", "ddqn")).lower()

    if agent_type == "ddqn":
        run_ddqn_experiment(config, config_path, test_episodes=test_episodes)
        return
    if agent_type == "mappo":
        run_mappo_experiment(config, config_path, test_episodes=test_episodes)
        return
    if agent_type == "safe_mappo":
        run_safe_mappo_experiment(config, config_path, test_episodes=test_episodes)
        return
    if agent_type == "chirp_safegraph":
        run_chirp_experiment(config, config_path, test_episodes=test_episodes)
        return
    if agent_type in {"heuristic", "no_agent"}:
        run_heuristic_experiment(config, config_path, test_episodes=test_episodes)
        return
    raise ValueError(f"Unsupported agent.type: {agent_type}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DRL-CCA Training / Evaluation")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    parser.add_argument("--test-episodes", type=int, default=0, help="Run evaluation-only episodes")
    parser.add_argument("--max-steps", type=int, default=0, help="Optional total environment-step budget")
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="Override config values with dotted.key=value",
    )
    arguments = parser.parse_args()
    run_experiment(arguments.config, arguments.test_episodes, arguments.max_steps, arguments.override)
