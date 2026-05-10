"""SUMO environment for DRL-CCA baseline and opt-in v2 modes."""

from __future__ import annotations

import logging
import math
import os
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

_SUMO_HOME = os.environ.get("SUMO_HOME", "/usr/share/sumo")
if not os.path.isdir(_SUMO_HOME):
    raise EnvironmentError(
        f"SUMO_HOME='{_SUMO_HOME}' is not a valid directory. Set SUMO_HOME before running."
    )
_tools = os.path.join(_SUMO_HOME, "tools")
if _tools not in sys.path:
    sys.path.insert(0, _tools)

import traci
import traci.exceptions

from envs.channel import SionnaV2VChannel, V2VChannel
from envs.detectors import (
    CommEvaluation,
    critical_hazard_event,
    evaluate_comm_send,
    merge_reason_counts,
    near_collision_event,
    observed_ttc_summary,
    ttc_violation_event,
    unsafe_merge_event,
)
from envs.graph_builder import GraphBuilder
from envs.lane_rules import LaneLegalityEngine
from envs.risk_features import (
    assemble_flagship_observation,
    gap_to_norm,
    get_obs_dim,
    scalar_to_norm,
    signed_rel_speed_to_norm,
    ttc_to_norm,
)
from envs.safety_shield import SafetyShield
from utils.metric_spec import cap_ttc, metric_thresholds
from utils.risk_labels import lane_change_risk_label, rear_end_risk_label

logger = logging.getLogger(__name__)

_REGIMES = ("baseline", "realistic", "stress")
_VTYPES: dict[str, dict] = {
    "car": dict(accel="2.6", decel="4.5", sigma="0.5", length="5.0", minGap="2.5", maxSpeed="33.3", vClass="passenger"),
    "truck": dict(accel="1.2", decel="3.0", sigma="0.5", length="12.0", minGap="3.0", maxSpeed="25.0", vClass="truck"),
    "motorcycle": dict(accel="4.0", decel="6.0", sigma="0.5", length="2.5", minGap="1.5", maxSpeed="33.3", vClass="motorcycle"),
}


class SumoHighwayEnv(gym.Env):
    metadata = {"render_modes": []}

    LEGACY_ACTION_MAP = {
        0: ("hard_brake", -8.0),
        1: ("soft_brake", -3.0),
        2: ("maintain", 0.0),
        3: ("accelerate", 2.0),
        4: ("change_lane", 0.0),
    }
    MAPPO_ACCEL_VALUES = np.asarray([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32)

    def __init__(self, config: dict) -> None:
        super().__init__()
        self.config = config
        self.sumo_cfg = config["sumo"]
        self.norm_cfg = config["normalisation"]
        self.reward_cfg = config["reward"]
        self.training_cfg = config["training"]
        self.agent_type = str(config.get("agent", {}).get("type", "ddqn")).lower()

        env_cfg = config.get("env", {})
        self.multi_agent_cfg = env_cfg.get("multi_agent", {})
        self.graph_cfg = env_cfg.get("graph", {})
        self.flagship_cfg = env_cfg.get("flagship", {})
        self.legality_cfg = env_cfg.get("legality", {})
        self.shield_cfg = env_cfg.get("shield", {})
        self.communication_cfg = config.get("communication", {})
        benchmark_cfg = config.get("benchmark", {})
        fairness_cfg = benchmark_cfg.get("fairness", {}) if isinstance(benchmark_cfg, dict) else {}
        self.flagship_enabled = bool(self.flagship_cfg.get("enabled", False)) or self.agent_type in {
            "safe_mappo",
            "chirp_safegraph",
            "heuristic",
            "no_agent",
        }
        self.multi_agent_enabled = bool(self.multi_agent_cfg.get("enabled", False)) or self.flagship_enabled
        self.graph_enabled = bool(self.graph_cfg.get("enabled", False))
        self.communication_enabled = bool(self.communication_cfg.get("enabled", False))
        self.num_controlled_agents = int(self.multi_agent_cfg.get("num_controlled_agents", 5))
        self.flagship_obs_dim = int(get_obs_dim())
        self.flagship_ttc_cap_s = float(self.flagship_cfg.get("ttc_cap_s", 10.0))
        self.flagship_packet_age_cap_ms = float(self.flagship_cfg.get("packet_age_max_ms", 500.0))
        self.flagship_occupancy_radius_m = float(self.flagship_cfg.get("occupancy_radius_m", 40.0))
        self.flagship_comm_action_dim = int(self.flagship_cfg.get("comm_action_dim", 5))
        self.metric_thresholds = metric_thresholds(config)
        chirp_cfg = config.get("agent", {}).get("chirp_safegraph", {})
        self.disable_receiver_targeting = bool(chirp_cfg.get("disable_receiver_targeting", False))
        self.controlled_agent_warmup_enabled = bool(
            fairness_cfg.get("controlled_agent_warmup_enabled", self.agent_type == "chirp_safegraph")
        )
        self._controlled_warmup_steps = 0
        self.disable_baseline_v2x_observation = bool(
            env_cfg.get("baseline", {}).get("disable_v2x_observation", False)
        )

        if self.flagship_enabled:
            self.observation_space = spaces.Box(0.0, 1.0, shape=(self.flagship_obs_dim,), dtype=np.float32)
            self.action_space = spaces.MultiDiscrete([7, 3, self.flagship_comm_action_dim])
        elif self.multi_agent_enabled:
            self.observation_space = spaces.Box(0.0, 1.0, shape=(11,), dtype=np.float32)
            self.action_space = spaces.MultiDiscrete([7, 2])
        else:
            self.observation_space = spaces.Box(0.0, 1.0, shape=(5,), dtype=np.float32)
            self.action_space = spaces.Discrete(5)

        self.ego_id = self.sumo_cfg["ego_vehicle_id"]
        self.lead_id = self.sumo_cfg["lead_vehicle_id"]
        self.dt = float(self.sumo_cfg["timestep"])
        self.max_steps = int(self.training_cfg["max_steps_per_episode"])

        base_dir = Path(__file__).resolve().parent.parent
        self._net_dir = base_dir / "temp_net"
        self._net_file = self._net_dir / "highway.net.xml"
        self._route_file = self._net_dir / "routes.rou.xml"
        self._sumocfg_file = self._net_dir / "sim.sumocfg"
        self._net_dir.mkdir(parents=True, exist_ok=True)
        self._build_network_once()
        self._write_sumocfg()

        if self.multi_agent_enabled:
            self.channel = V2VChannel(config, config.get("regime", "baseline"))
        else:
            self.channel = SionnaV2VChannel(config, config.get("regime", "baseline"))
        self.graph_builder = GraphBuilder(config)
        self.lane_legality_engine = LaneLegalityEngine(config)
        self.safety_shield = SafetyShield(config, self.MAPPO_ACCEL_VALUES)

        self._sumo_proc: Optional[subprocess.Popen] = None
        self._port: Optional[int] = None
        self._step_idx = 0
        self._brake_timestep = -1
        self._leader_braking = False
        self._brake_events: list[tuple[int, int, float]] = []
        self._trace_min_ttc_by_vehicle: Dict[str, float] = {}
        self.controlled_agent_ids: list[str] = []
        self.evaluation_cohort_ids: list[str] = []
        self.risk_exposed_vehicle_ids: list[str] = []
        self.spawn_success_count = 0
        self.valid_inserted_vehicle_count = 0
        self.prev_comm_flags: Dict[str, float] = {}
        self.prev_comm_actions: Dict[str, int] = {}
        self._last_single_metrics: Dict[str, float] = {
            "snr": 0.0,
            "delay": 0.0,
            "packet_success": 0.0,
            "doppler": 0.0,
            "latency_ms": 0.0,
        }
        self._message_age_ms: Dict[tuple[str, str], float] = {}
        self._message_history_available: Dict[tuple[str, str], bool] = {}
        self._last_delivery_map: Dict[tuple[str, str], bool] = {}
        self._last_flagship_context: Dict[str, dict] = {}
        self._last_flagship_pair_metrics: Dict[tuple[str, str], dict] = {}
        self._vehicle_step_snapshot: Dict[str, dict] = {}
        self._lane_vehicle_order: Dict[int, list[str]] = {}
        self._vehicle_comm_state_cache: Dict[str, dict] = {}
        self._episode_rng = np.random.default_rng(int(config.get("seed", 42)))

    def _build_network_once(self) -> None:
        if self._net_file.exists():
            return

        road_len = int(self.sumo_cfg["road_length_m"])
        num_lanes = int(self.sumo_cfg["num_lanes"])
        speed = float(self.sumo_cfg["speed_limit_ms"])

        node_file = self._net_dir / "straight.nod.xml"
        edge_file = self._net_dir / "straight.edg.xml"

        nodes = ET.Element("nodes")
        ET.SubElement(nodes, "node", id="n0", x="0", y="0")
        ET.SubElement(nodes, "node", id="n1", x=str(road_len), y="0")
        ET.ElementTree(nodes).write(str(node_file))

        edges = ET.Element("edges")
        ET.SubElement(
            edges,
            "edge",
            attrib={
                "id": "E0",
                "from": "n0",
                "to": "n1",
                "numLanes": str(num_lanes),
                "speed": str(speed),
            },
        )
        ET.ElementTree(edges).write(str(edge_file))

        subprocess.run(
            ["netconvert", "--node-files", str(node_file), "--edge-files", str(edge_file), "-o", str(self._net_file)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def _write_routes(self, rng: np.random.Generator) -> None:
        lo, hi = self.sumo_cfg["platoon_size_range"]
        platoon_size = int(rng.integers(lo, hi + 1))

        root = ET.Element("routes")
        min_gap_scale = float(self.sumo_cfg.get("vehicle_min_gap_scale", 1.0))
        sigma_scale = float(self.sumo_cfg.get("driver_sigma_scale", 1.0))
        vtype_overrides = self.sumo_cfg.get("vtype_overrides", {})
        speed_factor_by_type = self.sumo_cfg.get("speed_factor_by_type", {})
        for vtype_id, params in _VTYPES.items():
            element = ET.SubElement(root, "vType", id=vtype_id)
            for key, value in params.items():
                if key == "minGap":
                    scaled_value = max(float(value) * min_gap_scale, 0.5)
                    element.set(key, f"{scaled_value:.3f}")
                elif key == "sigma":
                    scaled_value = self._scaled_driver_sigma(value, sigma_scale)
                    element.set(key, f"{scaled_value:.3f}")
                else:
                    element.set(key, value)
            for key, value in dict(vtype_overrides.get(vtype_id, {})).items():
                element.set(str(key), str(value))
            if vtype_id in speed_factor_by_type:
                element.set("speedFactor", f"{self._plausible_speed_factor(speed_factor_by_type[vtype_id]):.3f}")
            if bool(self.sumo_cfg.get("disable_autonomous_lane_changes", False)):
                for key in ("lcStrategic", "lcCooperative", "lcSpeedGain", "lcKeepRight"):
                    element.set(key, "0")
        ET.SubElement(root, "route", id="r0", edges="E0")

        vehicle_types = ["car", "truck", "motorcycle"]
        mix_probs = [
            self.sumo_cfg["vehicle_mix"]["car"],
            self.sumo_cfg["vehicle_mix"]["truck"],
            self.sumo_cfg["vehicle_mix"]["motorcycle"],
        ]

        start_x = float(self.sumo_cfg["road_length_m"]) * 0.75
        positions = [start_x]
        gap_mean = float(self.sumo_cfg.get("initial_gap_mean_m", 20.0))
        gap_std = float(self.sumo_cfg.get("initial_gap_std_m", 5.0))
        gap_min = float(self.sumo_cfg.get("initial_gap_min_m", 8.0))
        gap_max = float(self.sumo_cfg.get("initial_gap_max_m", 60.0))
        for gap_index in range(1, platoon_size):
            gap = self._front_to_front_gap_for_index(gap_index, rng, gap_mean, gap_std, gap_min, gap_max)
            positions.append(positions[-1] - gap)

        for idx in range(platoon_size):
            vehicle_id = f"V{idx}"
            position = max(0.0, positions[idx])
            vehicle_type = self._vehicle_type_for_index(idx, rng, vehicle_types, mix_probs)

            lane = self._depart_lane_for_index(idx)
            depart_speed = self._depart_speed_for_index(idx)
            ET.SubElement(
                root,
                "vehicle",
                id=vehicle_id,
                type=vehicle_type,
                route="r0",
                depart="0",
                departPos=f"{position:.2f}",
                departLane=str(lane),
                departSpeed=depart_speed,
            )

        ET.ElementTree(root).write(str(self._route_file))

    @staticmethod
    def _scaled_driver_sigma(value: str, sigma_scale: float) -> float:
        return float(np.clip(float(value) * float(sigma_scale), 0.0, 1.0))

    @staticmethod
    def _plausible_speed_factor(value: float) -> float:
        return float(np.clip(float(value), 0.75, 1.20))

    @staticmethod
    def _plausible_initial_speed(value: float) -> float:
        return float(np.clip(float(value), 0.0, 33.3))

    @staticmethod
    def _spawn_spacing_is_valid(vehicle_type: str, gap_m: float, min_gap_scale: float) -> bool:
        params = _VTYPES.get(str(vehicle_type), _VTYPES["car"])
        min_gap = max(float(params["minGap"]) * float(min_gap_scale), 0.5)
        return float(gap_m) >= min_gap

    @staticmethod
    def _front_to_front_gap_from_bumper_gap(leader_vehicle_type: str, bumper_gap_m: float) -> float:
        params = _VTYPES.get(str(leader_vehicle_type), _VTYPES["car"])
        return float(params["length"]) + float(bumper_gap_m)

    @staticmethod
    def _bumper_gap_is_valid(follower_vehicle_type: str, bumper_gap_m: float, min_gap_scale: float) -> bool:
        params = _VTYPES.get(str(follower_vehicle_type), _VTYPES["car"])
        min_gap = max(float(params["minGap"]) * float(min_gap_scale), 0.5)
        return float(bumper_gap_m) >= min_gap

    def _depart_lane_for_index(self, idx: int) -> int:
        num_lanes = max(1, int(self.sumo_cfg["num_lanes"]))
        lane_overrides = self.sumo_cfg.get("depart_lane_by_index", {})
        lane_key = str(idx)
        if lane_key in lane_overrides:
            return int(np.clip(int(lane_overrides[lane_key]), 0, num_lanes - 1))
        pattern = str(self.sumo_cfg.get("lane_pattern", "")).lower()
        if pattern == "alternating_pressure":
            return int(idx % num_lanes)
        if pattern == "dense_mixed":
            return int((idx // 2) % num_lanes)
        if pattern == "truck_front_pressure":
            return int(0 if idx % 3 == 0 else min(1, num_lanes - 1))
        return 0

    def _vehicle_type_for_index(
        self,
        idx: int,
        rng: np.random.Generator,
        vehicle_types: list[str],
        mix_probs: list[float],
    ) -> str:
        type_overrides = self.sumo_cfg.get("vehicle_type_by_index", {})
        type_key = str(idx)
        if type_key in type_overrides:
            candidate = str(type_overrides[type_key])
            if candidate in _VTYPES:
                return candidate
        vehicle_id = f"V{idx}"
        if vehicle_id == self.lead_id:
            return "truck"
        if vehicle_id == self.ego_id:
            return "car"
        return str(rng.choice(vehicle_types, p=mix_probs))

    def _configured_vehicle_type_for_index(self, idx: int) -> str:
        type_overrides = self.sumo_cfg.get("vehicle_type_by_index", {})
        type_key = str(idx)
        if type_key in type_overrides and str(type_overrides[type_key]) in _VTYPES:
            return str(type_overrides[type_key])
        vehicle_id = f"V{idx}"
        if vehicle_id == self.lead_id:
            return "truck"
        if vehicle_id == self.ego_id:
            return "car"
        return "car"

    def _depart_speed_for_index(self, idx: int) -> str:
        depart_speed_overrides = self.sumo_cfg.get("depart_speed_by_index_ms", {})
        speed_key = str(idx)
        if isinstance(depart_speed_overrides, dict) and speed_key in depart_speed_overrides:
            try:
                return f"{self._plausible_initial_speed(float(depart_speed_overrides[speed_key])):.3f}"
            except ValueError:
                return "max"
        if not bool(self.sumo_cfg.get("use_initial_speed_as_depart_speed", False)):
            return "max"
        speed_overrides = self.sumo_cfg.get("initial_speed_by_index_ms", {})
        if not isinstance(speed_overrides, dict) or speed_key not in speed_overrides:
            return "max"
        try:
            return f"{self._plausible_initial_speed(float(speed_overrides[speed_key])):.3f}"
        except ValueError:
            return "max"

    def _gap_for_index(
        self,
        gap_index: int,
        rng: np.random.Generator,
        gap_mean: float,
        gap_std: float,
        gap_min: float,
        gap_max: float,
    ) -> float:
        gap_overrides = self.sumo_cfg.get("initial_gap_by_index_m", {})
        gap_key = str(gap_index)
        if gap_key in gap_overrides:
            return float(np.clip(float(gap_overrides[gap_key]), gap_min, gap_max))
        return float(np.clip(rng.normal(gap_mean, gap_std), gap_min, gap_max))

    def _front_to_front_gap_for_index(
        self,
        gap_index: int,
        rng: np.random.Generator,
        gap_mean: float,
        gap_std: float,
        gap_min: float,
        gap_max: float,
    ) -> float:
        bumper_gap_overrides = self.sumo_cfg.get("initial_bumper_gap_by_index_m", {})
        gap_key = str(gap_index)
        if isinstance(bumper_gap_overrides, dict) and gap_key in bumper_gap_overrides:
            bumper_gap = float(bumper_gap_overrides[gap_key])
            leader_type = self._configured_vehicle_type_for_index(gap_index - 1)
            follower_type = self._configured_vehicle_type_for_index(gap_index)
            if self._bumper_gap_is_valid(follower_type, bumper_gap, float(self.sumo_cfg.get("vehicle_min_gap_scale", 1.0))):
                return self._front_to_front_gap_from_bumper_gap(leader_type, bumper_gap)
        return self._gap_for_index(gap_index, rng, gap_mean, gap_std, gap_min, gap_max)

    def _write_sumocfg(self) -> None:
        root = ET.Element("configuration")
        input_element = ET.SubElement(root, "input")
        ET.SubElement(input_element, "net-file", value=str(self._net_file))
        ET.SubElement(input_element, "route-files", value=str(self._route_file))
        time_element = ET.SubElement(root, "time")
        ET.SubElement(time_element, "step-length", value=str(self.dt))
        ET.ElementTree(root).write(str(self._sumocfg_file))

    @staticmethod
    def _free_port() -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            return int(sock.getsockname()[1])

    def _launch_sumo(self) -> None:
        self._port = self._free_port()
        cmd = [
            "sumo",
            "-c",
            str(self._sumocfg_file),
            "--remote-port",
            str(self._port),
            "--no-step-log",
            "true",
            "--no-warnings",
            "true",
            "--collision.action",
            "warn",
        ]
        max_retries = int(self.sumo_cfg.get("max_retries", 3))
        for attempt in range(max_retries):
            try:
                self._sumo_proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                time.sleep(0.25)
                traci.init(port=self._port, host="127.0.0.1")
                return
            except Exception as exc:
                logger.warning("TraCI connect attempt %d/%d failed: %s", attempt + 1, max_retries, exc)
                self._kill_sumo()
                time.sleep(0.5 * (attempt + 1))
        raise RuntimeError(f"Failed to connect to SUMO after {max_retries} retries")

    def _kill_sumo(self) -> None:
        try:
            traci.close()
        except Exception:
            pass
        if self._sumo_proc is not None:
            self._sumo_proc.terminate()
            try:
                self._sumo_proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._sumo_proc.kill()
            self._sumo_proc = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):  # type: ignore[override]
        super().reset(seed=seed)
        rng = np.random.default_rng(seed)
        self._episode_rng = np.random.default_rng(seed)
        configured_regime = str(self.config.get("regime", "baseline")).lower()
        if configured_regime in {"mixed", "random"}:
            regime = str(rng.choice(_REGIMES))
        elif configured_regime in _REGIMES:
            regime = configured_regime
        else:
            logger.warning("Unknown regime '%s'; falling back to baseline", configured_regime)
            regime = "baseline"
        self.config["regime"] = regime
        self.channel.reset(regime)

        self._write_routes(rng)
        self._kill_sumo()
        self._launch_sumo()

        lo, hi = self.sumo_cfg["brake_timestep_range"]
        self._brake_timestep = int(rng.integers(lo, hi))
        self._leader_braking = False
        self._brake_events = self._build_brake_events(rng)
        self._trace_min_ttc_by_vehicle = {}
        self._step_idx = 0
        self.prev_comm_flags = {}
        self.prev_comm_actions = {}
        self._message_age_ms = {}
        self._message_history_available = {}
        self._last_delivery_map = {}
        self._last_flagship_context = {}
        self._last_flagship_pair_metrics = {}
        self._vehicle_step_snapshot = {}
        self._lane_vehicle_order = {}
        self._vehicle_comm_state_cache = {}

        reset_warmup_steps = int(np.clip(int(self.sumo_cfg.get("reset_warmup_steps", 5)), 0, 5))
        prewarmup_before_configure = int(
            np.clip(int(self.sumo_cfg.get("prewarmup_steps_before_configure", reset_warmup_steps)), 0, reset_warmup_steps)
        )
        for _ in range(prewarmup_before_configure):
            traci.simulationStep()

        self._configure_vehicle_behavior()
        for _ in range(max(0, reset_warmup_steps - prewarmup_before_configure)):
            traci.simulationStep()
        if prewarmup_before_configure < reset_warmup_steps:
            self._configure_vehicle_behavior()
        self.controlled_agent_ids = self._select_controlled_agents()
        self._warmup_controlled_agents()
        current_ids = set(traci.vehicle.getIDList())
        self.spawn_success_count = len(current_ids)
        self.valid_inserted_vehicle_count = len(current_ids)
        self.evaluation_cohort_ids = self._select_evaluation_cohort(current_ids)
        self.risk_exposed_vehicle_ids = list(self.evaluation_cohort_ids)
        self.prev_comm_flags = {agent_id: 0.0 for agent_id in self.controlled_agent_ids}
        self.prev_comm_actions = {agent_id: 0 for agent_id in self.controlled_agent_ids}
        if self.flagship_enabled:
            self._initialize_message_age_state()

        info = {"regime": regime, "brake_at": self._brake_timestep}
        if self.flagship_enabled:
            obs, context, pair_metrics = self._get_flagship_obs()
            self._last_flagship_context = context
            self._last_flagship_pair_metrics = pair_metrics
            return obs, info
        if self.multi_agent_enabled:
            obs, _ = self._get_multi_obs()
            return obs, info
        obs, _, _ = self._get_single_obs()
        return obs, info

    def step(self, action):  # type: ignore[override]
        start_time = time.perf_counter()
        if self.flagship_enabled:
            return self._step_flagship(action, start_time)
        if self.multi_agent_enabled:
            return self._step_multi_agent(action, start_time)
        return self._step_single_agent(int(action), start_time)

    def _exposure_count_info(self) -> dict[str, int]:
        return {
            "controlled_agent_count": len(self.controlled_agent_ids),
            "evaluation_cohort_count": len(self.evaluation_cohort_ids),
            "risk_exposed_vehicle_count": len(self.risk_exposed_vehicle_ids),
            "spawn_success_count": int(self.spawn_success_count),
            "valid_inserted_vehicle_count": int(self.valid_inserted_vehicle_count),
        }

    def _trace_common_info(self) -> dict:
        event_starts = [int(start) for start, _end, _speed in self._brake_events]
        event_ends = [int(end) for _start, end, _speed in self._brake_events]
        benchmark_cfg = self.config.get("benchmark", {}) if isinstance(self.config.get("benchmark", {}), dict) else {}
        family = str(benchmark_cfg.get("family", "standard"))
        blackout_family = family == "blackout_burst_loss"
        critical_start = min(event_starts) if event_starts else int(self._brake_timestep)
        critical_end = max(event_ends) if event_ends else int(self._brake_timestep)
        blackout_start = critical_start if blackout_family else -1
        blackout_end = critical_end if blackout_family else -1
        return {
            "sim_time": float(self._step_idx * self.dt),
            "family": family,
            "brake_event_active": bool(self._leader_braking),
            "blackout_active": bool(blackout_family and blackout_start <= self._step_idx <= blackout_end),
            "blackout_start": blackout_start,
            "blackout_end": blackout_end,
            "critical_event_start": critical_start,
            "critical_event_end": critical_end,
            "brake_event_time": int(self._brake_timestep),
            "whether_critical_event_overlaps_blackout": bool(
                blackout_family and not (critical_end < blackout_start or critical_start > blackout_end)
            ),
        }

    def _step_single_agent(self, action: int, start_time: float):
        terminated = False
        truncated = False
        info = {"collision": False, "q_t": 0.0, "gap": 0.0, "regime": self.config.get("regime", "unknown")}

        try:
            vehicle_ids = set(traci.vehicle.getIDList())
            if self.ego_id not in vehicle_ids:
                terminated = True
                obs = np.zeros(5, dtype=np.float32)
                info.update(self._exposure_count_info())
                return obs, -1.0, terminated, truncated, info

            self._apply_legacy_action(action)
            self._apply_emergency_brake(vehicle_ids)
            traci.simulationStep()
            self._step_idx += 1

            obs, metrics, gap = self._get_single_obs()
            collisions = set(traci.simulation.getCollidingVehiclesIDList())
            collision = self.ego_id in collisions
            reward = self._compute_baseline_reward(gap=gap, acceleration=self._denormalize_acceleration(obs[2]), collision=collision)

            info.update(
                {
                    "collision": collision,
                    "q_t": float(obs[4]),
                    "gap": gap,
                    "snr": float(metrics["snr"]),
                    "delay": float(metrics["delay"]),
                    "doppler": float(metrics["doppler"]),
                    "packet_success": float(metrics["packet_success"]),
                    "channel_latency_ms": float(metrics.get("latency_ms", 0.0)),
                }
            )
            terminated = collision
            truncated = self._step_idx >= self.max_steps
        except traci.exceptions.TraCIException as exc:
            logger.error("TraCI error in single-agent step: %s", exc)
            obs = np.zeros(5, dtype=np.float32)
            reward = 0.0
            truncated = True

        step_time_ms = (time.perf_counter() - start_time) * 1000.0
        self.channel.notify_step_latency(step_time_ms)
        info["step_time_ms"] = step_time_ms
        info.update(self._exposure_count_info())
        return obs, reward, terminated, truncated, info

    def _step_multi_agent(self, action_dict, start_time: float):
        terminated_dict: Dict[str, bool] = {}
        truncated_dict: Dict[str, bool] = {}
        reward_dict: Dict[str, float] = {}
        info_dict: Dict[str, dict] = {}

        try:
            current_ids = set(traci.vehicle.getIDList())
            self._apply_multi_actions(action_dict, current_ids)
            self._apply_emergency_brake(current_ids)
            traci.simulationStep()
            self._step_idx += 1

            obs_dict, agent_context = self._get_multi_obs()
            collisions = set(traci.simulation.getCollidingVehiclesIDList())
            truncated_all = self._step_idx >= self.max_steps

            for agent_id in self.controlled_agent_ids:
                agent_missing = agent_id not in traci.vehicle.getIDList()
                collision = agent_id in collisions
                terminated = agent_missing or collision
                terminated_dict[agent_id] = terminated
                truncated_dict[agent_id] = truncated_all

                context = agent_context.get(agent_id, self._empty_agent_context())
                comm_flag = float(self.prev_comm_flags.get(agent_id, 0.0))
                reward = self._compute_baseline_reward(
                    gap=float(context["gap"]),
                    acceleration=float(context["acceleration"]),
                    collision=collision,
                )
                if self.communication_enabled:
                    hazard_score = float(context["hazard_score"])
                    normalized_delay = min(float(context["metrics"]["delay"]) / max(float(self.channel.max_delay_ms), 1.0), 1.0)
                    reward += (
                        -float(self.reward_cfg.get("w_comm_cost", 0.1)) * comm_flag
                        -float(self.reward_cfg.get("w_latency", 0.1)) * normalized_delay
                        +float(self.reward_cfg.get("w_comm_useful", 0.3)) * comm_flag * hazard_score * float(context["metrics"]["packet_success"])
                        -float(self.reward_cfg.get("w_false_comm", 0.2)) * comm_flag * (1.0 - hazard_score)
                    )

                reward_dict[agent_id] = float(reward)
                info_dict[agent_id] = {
                    "snr": float(context["metrics"]["snr"]),
                    "delay": float(context["metrics"]["delay"]),
                    "packet_success": float(context["metrics"]["packet_success"]),
                    "doppler": float(context["metrics"]["doppler"]),
                    "gap": float(context["gap"]),
                    "collision": collision,
                    "hazard_score": float(context["hazard_score"]),
                    "channel_latency_ms": float(context["metrics"].get("latency_ms", 0.0)),
                }

            terminated_dict["__all__"] = any(terminated_dict.values())
            truncated_dict["__all__"] = truncated_all
        except traci.exceptions.TraCIException as exc:
            logger.error("TraCI error in multi-agent step: %s", exc)
            obs_dict = {agent_id: np.zeros(11, dtype=np.float32) for agent_id in self.controlled_agent_ids}
            for agent_id in self.controlled_agent_ids:
                reward_dict[agent_id] = 0.0
                terminated_dict[agent_id] = False
                truncated_dict[agent_id] = True
                info_dict[agent_id] = self._empty_agent_info()
            terminated_dict["__all__"] = False
            truncated_dict["__all__"] = True

        step_time_ms = (time.perf_counter() - start_time) * 1000.0
        self.channel.notify_step_latency(step_time_ms)
        info_dict["__common__"] = {
            "step_time_ms": step_time_ms,
            "regime": self.config.get("regime", "unknown"),
            "controlled_agent_count": len(self.controlled_agent_ids),
            "evaluation_cohort_count": len(self.evaluation_cohort_ids),
            "risk_exposed_vehicle_count": len(self.risk_exposed_vehicle_ids),
            "spawn_success_count": int(self.spawn_success_count),
            "valid_inserted_vehicle_count": int(self.valid_inserted_vehicle_count),
            "controlled_warmup_steps": int(self._controlled_warmup_steps),
        }
        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict

    def _step_flagship(self, action_dict, start_time: float):
        terminated_dict: Dict[str, bool] = {}
        truncated_dict: Dict[str, bool] = {}
        reward_dict: Dict[str, float] = {}
        info_dict: Dict[str, dict] = {}
        pre_context = dict(self._last_flagship_context)
        pre_pair_metrics = dict(self._last_flagship_pair_metrics)

        try:
            current_ids = set(traci.vehicle.getIDList())
            self._increment_message_ages()
            applied_state: Dict[str, dict] = {}

            for agent_id in self.controlled_agent_ids:
                if agent_id not in current_ids:
                    continue
                raw_action = action_dict.get(agent_id, np.asarray([3, 0, 0], dtype=np.int64))
                proposed_accel_idx, proposed_lateral, proposed_comm, semantic_packet = self._parse_flagship_action(raw_action)
                context = pre_context.get(agent_id, self._empty_flagship_context())

                legality_result = self.lane_legality_engine.evaluate(
                    position_x=float(context["x"]),
                    current_lane=int(context["lane_index"]),
                    proposed_lateral=proposed_lateral,
                    left_context=context["left_lane"],
                    right_context=context["right_lane"],
                )
                legality_lateral = proposed_lateral if legality_result.is_legal else 0

                effective_comm, effective_packet, candidate_debug = self._boost_comm_action(
                    sender_id=agent_id,
                    proposed_comm=proposed_comm,
                    proposed_accel_idx=proposed_accel_idx,
                    semantic_packet=semantic_packet,
                    pair_metrics=pre_pair_metrics,
                    pre_context=pre_context,
                )
                if effective_comm != 0:
                    self._apply_message_broadcast(agent_id, effective_comm, pre_pair_metrics)

                shield_target_context = (
                    context["left_lane"]
                    if proposed_lateral == 1
                    else context["right_lane"]
                    if proposed_lateral == 2
                    else self._empty_lane_context()
                )
                shield_decision = self.safety_shield.apply(
                    proposed_accel_idx=proposed_accel_idx,
                    proposed_lateral=proposed_lateral,
                    legality_applied_lateral=legality_lateral,
                    same_lane_ttc_s=float(context["same_lane"]["front_ttc_s"]),
                    target_lane_ttc_front_s=float(legality_result.target_lane_ttc_front),
                    target_lane_ttc_rear_s=float(legality_result.target_lane_ttc_rear),
                    target_lane_front_gap_m=float(legality_result.target_lane_front_gap),
                    target_lane_rear_gap_m=float(legality_result.target_lane_rear_gap),
                    target_lane_rear_relative_speed_ms=float(shield_target_context.get("rear_rel_speed_ms", float("nan"))),
                )

                self._apply_flagship_action(
                    agent_id,
                    accel_idx=shield_decision.accel_idx,
                    lateral_action=shield_decision.lateral_action,
                    current_lane=int(context["lane_index"]),
                    current_speed=float(context["speed"]),
                )
                self.prev_comm_actions[agent_id] = effective_comm
                applied_state[agent_id] = {
                    "proposed_accel_idx": proposed_accel_idx,
                    "proposed_lateral": proposed_lateral,
                    "proposed_comm": proposed_comm,
                    "effective_comm": effective_comm,
                    "legality_result": legality_result,
                    "legality_lateral": legality_lateral,
                    "shield_decision": shield_decision,
                    "context": context,
                    "semantic_packet": effective_packet,
                    "candidate_debug": candidate_debug,
                }

            self._apply_emergency_brake(current_ids)
            traci.simulationStep()
            self._step_idx += 1

            obs_dict, next_context, next_pair_metrics = self._get_flagship_obs()
            self._last_flagship_context = next_context
            self._last_flagship_pair_metrics = next_pair_metrics
            collisions = set(traci.simulation.getCollidingVehiclesIDList())
            current_ids = set(traci.vehicle.getIDList())
            truncated_all = self._step_idx >= self.max_steps

            for agent_id in self.controlled_agent_ids:
                pre_agent_context = pre_context.get(agent_id, self._empty_flagship_context())
                post_agent_context = next_context.get(agent_id, self._empty_flagship_context())
                action_state = applied_state.get(agent_id)
                if action_state is None:
                    reward_dict[agent_id] = 0.0
                    terminated_dict[agent_id] = False
                    truncated_dict[agent_id] = truncated_all
                    info_dict[agent_id] = self._empty_flagship_info()
                    continue

                agent_missing = agent_id not in current_ids
                collision = agent_id in collisions
                terminated = agent_missing or collision
                terminated_dict[agent_id] = terminated
                truncated_dict[agent_id] = truncated_all

                same_lane_gap = float(post_agent_context["same_lane"]["front_gap_m"])
                acceleration = float(self.MAPPO_ACCEL_VALUES[action_state["shield_decision"].accel_idx])
                reward = self._compute_baseline_reward(gap=same_lane_gap, acceleration=acceleration, collision=collision)

                primary_metrics = pre_agent_context["primary_metrics"]
                normalized_delay = min(
                    float(primary_metrics["delay"]) / max(float(self.channel.max_delay_ms), 1.0),
                    1.0,
                )
                hazard_summary = pre_agent_context.get("hazard_summary", {})
                rear_label = float(hazard_summary.get("rear_end_risk_label", 0.0))
                lane_label = float(hazard_summary.get("lane_change_risk_label", 0.0))
                legality_reason_counts = action_state["legality_result"].reason_counts()
                illegal_attempt = float(
                    action_state["proposed_lateral"] != 0
                    and any(reason in {"lane_missing", "lane_blocked"} for reason in legality_reason_counts)
                )

                comm_used = float(action_state["effective_comm"] != 0)
                comm_metrics = self._evaluate_comm_action(
                    sender_id=agent_id,
                    send_flag=comm_used > 0.0,
                    semantic_packet=action_state["semantic_packet"],
                    pair_metrics=pre_pair_metrics,
                    pre_context=pre_context,
                )
                ttc_summary = observed_ttc_summary(
                    same_lane_ttc_s=float(post_agent_context["same_lane"]["front_ttc_s"]),
                    target_lane_front_ttc_s=float(action_state["legality_result"].target_lane_ttc_front),
                    target_lane_rear_ttc_s=float(action_state["legality_result"].target_lane_ttc_rear),
                    executed_lateral=int(action_state["shield_decision"].lateral_action),
                )
                observed_min_ttc_raw_s = float(ttc_summary["observed_min_ttc_raw_s"])
                target_lane_min_ttc_raw_s = float(ttc_summary["target_lane_min_ttc_raw_s"])
                near_collision = near_collision_event(
                    observed_min_ttc_raw_s,
                    self.metric_thresholds["near_collision_ttc_s"],
                    collision=collision,
                )
                ttc_violation = ttc_violation_event(observed_min_ttc_raw_s, self.metric_thresholds["ttc_violation_s"])
                unsafe_merge = unsafe_merge_event(
                    action_state["shield_decision"].lateral_action,
                    target_lane_min_ttc_raw_s,
                    self.metric_thresholds["unsafe_merge_ttc_s"],
                )
                min_ttc_so_far = min(
                    float(self._trace_min_ttc_by_vehicle.get(agent_id, float("inf"))),
                    observed_min_ttc_raw_s,
                )
                self._trace_min_ttc_by_vehicle[agent_id] = min_ttc_so_far
                reward += (
                    -float(self.reward_cfg.get("w_comm_cost", 0.1)) * comm_used
                    -float(self.reward_cfg.get("w_latency", 0.1)) * normalized_delay
                    +float(self.reward_cfg.get("w_comm_useful", 0.3))
                    * float(comm_metrics.useful)
                    -float(self.reward_cfg.get("w_false_comm", 0.2))
                    * float(comm_metrics.false)
                    -float(self.reward_cfg.get("w_illegal_lane_change", 0.5))
                    * illegal_attempt
                    -float(self.reward_cfg.get("w_shield_intervention", 0.25))
                    * float(action_state["shield_decision"].intervened)
                )

                info_dict[agent_id] = {
                    "snr": float(primary_metrics["snr"]),
                    "delay": float(primary_metrics["delay"]),
                    "network_delay_ms": float(primary_metrics.get("network_delay_ms", primary_metrics["delay"])),
                    "processing_delay_ms": float(primary_metrics.get("processing_delay_ms", 0.0)),
                    "packet_success": float(primary_metrics["packet_success"]),
                    "doppler": float(primary_metrics["doppler"]),
                    "gap": same_lane_gap,
                    "collision": collision,
                    "hazard_score": rear_label,
                    "channel_latency_ms": float(primary_metrics.get("latency_ms", 0.0)),
                    "packet_age_ms": float(primary_metrics["packet_age"]),
                    "channel_confidence": float(pre_agent_context["channel_confidence"]),
                    "two_hop_brake_wave": float(pre_agent_context["two_hop_brake_wave"]),
                    "comm_action": int(action_state["effective_comm"]),
                    "illegal_lane_change_attempt": illegal_attempt,
                    "masked_lane_change": float(
                        action_state["proposed_lateral"] != 0 and action_state["legality_lateral"] == 0
                    ),
                    "legality_mask_applied": float(action_state["legality_result"].legality_mask_applied),
                    "legality_reasons": legality_reason_counts,
                    "invalid_maneuver_flag": float(action_state["legality_result"].invalid_maneuver_flag),
                    "shield_intervened": float(action_state["shield_decision"].intervened),
                    "shield_override_magnitude": float(action_state["shield_decision"].override_magnitude),
                    "shield_longitudinal_override_magnitude_ms2": float(
                        action_state["shield_decision"].longitudinal_override_magnitude_ms2
                    ),
                    "shield_lateral_override_flag": float(action_state["shield_decision"].lateral_override_flag),
                    "shield_reason_codes": action_state["shield_decision"].reason_counts(),
                    "shield_save_candidate": float(action_state["shield_decision"].intervened and not collision and not near_collision),
                    "prevented_collision_proxy": float(action_state["shield_decision"].prevented_collision_proxy),
                    "target_lane_ttc_front": float(action_state["legality_result"].target_lane_ttc_front),
                    "target_lane_ttc_rear": float(action_state["legality_result"].target_lane_ttc_rear),
                    "post_shield_ttc": float(action_state["shield_decision"].post_shield_ttc),
                    "post_shield_ttc_capped": float(action_state["shield_decision"].post_shield_ttc_capped_s),
                    "observed_min_ttc_raw_s": observed_min_ttc_raw_s,
                    "observed_min_ttc_capped_s": cap_ttc(observed_min_ttc_raw_s, self.flagship_ttc_cap_s),
                    "near_collision": float(near_collision),
                    "ttc_violation": float(ttc_violation),
                    "unsafe_merge": float(unsafe_merge),
                    "useful_comm": float(comm_metrics.useful),
                    "false_comm": float(comm_metrics.false),
                    "missed_critical_comm": float(comm_metrics.missed_critical),
                    "emergency_broadcast_hit": float(comm_metrics.emergency_hit),
                    "bandwidth_bytes": float(comm_metrics.bandwidth_bytes),
                    "semantic_packet": action_state["semantic_packet"],
                    "rear_end_risk_label": float(rear_label),
                    "lane_change_risk_label": float(lane_label),
                    "valid_send_target": float(action_state["candidate_debug"].get("valid_send_target", 0.0)),
                    "proposed_send": int(action_state["candidate_debug"].get("proposed_send", 0)),
                    "effective_send": int(action_state["candidate_debug"].get("effective_send", 0)),
                    "candidate_dominant_hazard": str(action_state["candidate_debug"].get("dominant_hazard", "status")),
                    "candidate_valid_receiver_count": int(action_state["candidate_debug"].get("valid_receiver_count", 0)),
                    "candidate_selected_receiver": action_state["candidate_debug"].get("selected_receiver"),
                    "candidate_failure_reason": str(action_state["candidate_debug"].get("failure_reason", "none")),
                    "vehicle_id": agent_id,
                    "lane_id": int(post_agent_context["lane_index"]),
                    "vehicle_type": self._vehicle_type_id(agent_id),
                    "leader_vehicle_type": self._vehicle_type_id(post_agent_context["same_lane"]["front_id"]),
                    "speed": float(post_agent_context["speed"]),
                    "acceleration": float(post_agent_context["acceleration"]),
                    "leader_id": post_agent_context["same_lane"]["front_id"] or "",
                    "leader_gap": float(post_agent_context["same_lane"]["front_gap_m"]),
                    "relative_speed_to_leader": float(post_agent_context["same_lane"]["front_rel_speed_ms"]),
                    "ttc": observed_min_ttc_raw_s,
                    "min_ttc_so_far": min_ttc_so_far,
                    "lane_change_state": int(action_state["shield_decision"].lateral_action),
                    "merge_conflict_flag": float(unsafe_merge),
                    "raw_action": (
                        f"accel={int(action_state['proposed_accel_idx'])};"
                        f"lateral={int(action_state['proposed_lateral'])};"
                        f"comm={int(action_state['proposed_comm'])}"
                    ),
                    "post_shield_action": (
                        f"accel={int(action_state['shield_decision'].accel_idx)};"
                        f"lateral={int(action_state['shield_decision'].lateral_action)};"
                        f"comm={int(action_state['effective_comm'])}"
                    ),
                    "primary_safety_event": float(collision or near_collision),
                    "collision_event": float(collision),
                    "near_collision_event": float(near_collision),
                }
                if self._diagnostic_full_state_trace_enabled():
                    info_dict[agent_id].update(
                        self._full_state_trace_fields(
                            agent_id=agent_id,
                            pre_agent_context=pre_agent_context,
                            action_state=action_state,
                            collision=collision,
                            near_collision=near_collision,
                            ttc_violation=ttc_violation,
                            observed_min_ttc_raw_s=observed_min_ttc_raw_s,
                            min_gap_step=same_lane_gap,
                            comm_metrics=comm_metrics,
                        )
                    )
                reward_dict[agent_id] = float(reward)

            terminated_dict["__all__"] = any(terminated_dict.values())
            truncated_dict["__all__"] = truncated_all
        except traci.exceptions.TraCIException as exc:
            logger.error("TraCI error in flagship step: %s", exc)
            obs_dict = {agent_id: np.zeros(self.flagship_obs_dim, dtype=np.float32) for agent_id in self.controlled_agent_ids}
            for agent_id in self.controlled_agent_ids:
                reward_dict[agent_id] = 0.0
                terminated_dict[agent_id] = False
                truncated_dict[agent_id] = True
                info_dict[agent_id] = self._empty_flagship_info()
            terminated_dict["__all__"] = False
            truncated_dict["__all__"] = True

        step_time_ms = (time.perf_counter() - start_time) * 1000.0
        self.channel.notify_step_latency(step_time_ms)
        info_dict["__common__"] = {
            "step_time_ms": step_time_ms,
            "regime": self.config.get("regime", "unknown"),
            "controlled_agent_count": len(self.controlled_agent_ids),
            "evaluation_cohort_count": len(self.evaluation_cohort_ids),
            "risk_exposed_vehicle_count": len(self.risk_exposed_vehicle_ids),
            "spawn_success_count": int(self.spawn_success_count),
            "valid_inserted_vehicle_count": int(self.valid_inserted_vehicle_count),
            "controlled_warmup_steps": int(self._controlled_warmup_steps),
            **self._trace_common_info(),
        }
        return obs_dict, reward_dict, terminated_dict, truncated_dict, info_dict

    def close(self) -> None:
        self._kill_sumo()

    def _apply_legacy_action(self, action: int) -> None:
        action_name, delta_v = self.LEGACY_ACTION_MAP[int(action)]
        speed = traci.vehicle.getSpeed(self.ego_id)
        if action_name == "change_lane":
            current_lane = traci.vehicle.getLaneIndex(self.ego_id)
            target_lane = min(current_lane + 1, int(self.sumo_cfg["num_lanes"]) - 1)
            if target_lane != current_lane:
                traci.vehicle.changeLane(self.ego_id, target_lane, 1.0)
            traci.vehicle.setSpeed(self.ego_id, speed)
            return

        new_speed = float(np.clip(speed + delta_v * self.dt, 0.0, self.norm_cfg["v_max"]))
        traci.vehicle.setSpeed(self.ego_id, new_speed)

    def _configure_vehicle_behavior(self) -> None:
        if bool(self.sumo_cfg.get("disable_speed_safety_checks", False)):
            for vehicle_id in traci.vehicle.getIDList():
                try:
                    traci.vehicle.setSpeedMode(vehicle_id, 0)
                except traci.exceptions.TraCIException:
                    continue
        self._apply_initial_speed_overrides()

    def _apply_initial_speed_overrides(self) -> None:
        speed_overrides = self.sumo_cfg.get("initial_speed_by_index_ms", {})
        if not isinstance(speed_overrides, dict) or not speed_overrides:
            return
        for idx_text, speed in speed_overrides.items():
            vehicle_id = f"V{idx_text}"
            if vehicle_id not in traci.vehicle.getIDList():
                continue
            try:
                traci.vehicle.setSpeed(vehicle_id, self._plausible_initial_speed(float(speed)))
            except (ValueError, traci.exceptions.TraCIException):
                continue

    @staticmethod
    def _vehicle_type_id(vehicle_id: str | None) -> str:
        if not vehicle_id:
            return ""
        try:
            return str(traci.vehicle.getTypeID(vehicle_id))
        except traci.exceptions.TraCIException:
            return ""

    def _apply_multi_actions(self, action_dict, current_ids: set[str]) -> None:
        for agent_id in self.controlled_agent_ids:
            if agent_id not in current_ids:
                continue
            raw_action = action_dict.get(agent_id, np.asarray([3, 0], dtype=np.int64))
            accel_idx = int(np.clip(int(raw_action[0]), 0, len(self.MAPPO_ACCEL_VALUES) - 1))
            comm_flag = int(np.clip(int(raw_action[1]), 0, 1))
            speed = traci.vehicle.getSpeed(agent_id)
            acceleration = float(self.MAPPO_ACCEL_VALUES[accel_idx])
            new_speed = float(np.clip(speed + acceleration * self.dt, 0.0, self.norm_cfg["v_max"]))
            traci.vehicle.setSpeed(agent_id, new_speed)
            self.prev_comm_flags[agent_id] = float(comm_flag)

    def _apply_emergency_brake(self, vehicle_ids: set[str]) -> None:
        if self.lead_id not in vehicle_ids:
            return
        active_speed = None
        for start_step, end_step, target_speed in self._brake_events:
            if start_step <= self._step_idx <= end_step:
                active_speed = target_speed
                break

        if active_speed is not None:
            self._leader_braking = True
            traci.vehicle.setSpeed(self.lead_id, active_speed)
            return

        if self._step_idx >= self._brake_timestep and not self._brake_events:
            self._leader_braking = True
            traci.vehicle.setSpeed(self.lead_id, 0.0)
            return

        self._leader_braking = False
        traci.vehicle.setSpeed(self.lead_id, -1.0)

    def _build_brake_events(self, rng: np.random.Generator) -> list[tuple[int, int, float]]:
        event_count = int(self.sumo_cfg.get("sudden_brake_event_count", 0))
        if event_count <= 0:
            return []

        lo, hi = self.sumo_cfg["brake_timestep_range"]
        duration_range = self.sumo_cfg.get("brake_duration_range", [10, 25])
        decel_range = self.sumo_cfg.get("brake_target_speed_range_ms", [0.0, 4.0])
        min_spacing = int(self.sumo_cfg.get("brake_event_spacing_steps", 20))

        current_start = int(rng.integers(lo, max(lo + 1, hi - min_spacing)))
        events: list[tuple[int, int, float]] = []
        for _ in range(event_count):
            duration = int(rng.integers(int(duration_range[0]), int(duration_range[1]) + 1))
            target_speed = float(rng.uniform(float(decel_range[0]), float(decel_range[1])))
            end_step = min(current_start + duration, self.max_steps - 1)
            events.append((current_start, end_step, target_speed))
            next_start_low = end_step + min_spacing
            next_start_high = max(next_start_low + 1, hi)
            if next_start_low >= hi:
                break
            current_start = int(rng.integers(next_start_low, next_start_high))
        return events

    def _select_controlled_agents(self) -> list[str]:
        if not self.multi_agent_enabled:
            return [self.ego_id]
        vehicle_ids = self._sorted_vehicle_ids(traci.vehicle.getIDList())
        selected: list[str] = []
        if self.ego_id in vehicle_ids:
            selected.append(self.ego_id)
        for vehicle_id in vehicle_ids:
            if vehicle_id == self.lead_id:
                continue
            if vehicle_id not in selected:
                selected.append(vehicle_id)
            if len(selected) >= self.num_controlled_agents:
                break
        return selected[: self.num_controlled_agents]

    def _select_evaluation_cohort(self, vehicle_ids) -> list[str]:
        vehicle_ids = self._sorted_vehicle_ids(vehicle_ids)
        selected: list[str] = []
        if self.ego_id in vehicle_ids and self.ego_id != self.lead_id:
            selected.append(self.ego_id)
        for vehicle_id in vehicle_ids:
            if vehicle_id == self.lead_id or vehicle_id in selected:
                continue
            selected.append(vehicle_id)
            if len(selected) >= self.num_controlled_agents:
                break
        return selected[: self.num_controlled_agents]

    def _warmup_controlled_agents(self) -> None:
        if not self.controlled_agent_warmup_enabled:
            return
        target_count = max(2, int(self.num_controlled_agents))
        warmup_steps = 0
        selected = self._select_controlled_agents()
        evaluation = self._select_evaluation_cohort(set(traci.vehicle.getIDList()))
        while len(evaluation) < target_count and warmup_steps < 80:
            traci.simulationStep()
            warmup_steps += 1
            selected = self._select_controlled_agents()
            evaluation = self._select_evaluation_cohort(set(traci.vehicle.getIDList()))
        if warmup_steps > 0:
            logger.debug(
                "Extended evaluation-cohort warmup by %d steps to expose %d evaluation vehicles",
                warmup_steps,
                len(evaluation),
            )
        self._controlled_warmup_steps = int(warmup_steps)
        self.controlled_agent_ids = selected

    def _initialize_message_age_state(self) -> None:
        for receiver_id in self.controlled_agent_ids:
            for sender_id in self.controlled_agent_ids:
                if receiver_id == sender_id:
                    continue
                self._message_age_ms[(receiver_id, sender_id)] = float(self.flagship_packet_age_cap_ms)
                self._message_history_available[(receiver_id, sender_id)] = False

    def _increment_message_ages(self) -> None:
        dt_ms = self.dt * 1000.0
        for key in list(self._message_age_ms.keys()):
            self._message_age_ms[key] = float(self._message_age_ms[key] + dt_ms)

    def _parse_flagship_action(self, raw_action) -> tuple[int, int, int, dict]:
        if isinstance(raw_action, dict):
            proposed_accel_idx = int(np.clip(int(raw_action.get("accel_idx", 3)), 0, len(self.MAPPO_ACCEL_VALUES) - 1))
            proposed_lateral = int(np.clip(int(raw_action.get("lateral_action", 0)), 0, 2))
            proposed_comm = int(np.clip(int(raw_action.get("comm_action", 0)), 0, self.flagship_comm_action_dim - 1))
            semantic_packet = dict(raw_action.get("semantic_packet", self._legacy_semantic_packet(proposed_comm)))
            return proposed_accel_idx, proposed_lateral, proposed_comm, semantic_packet

        action_array = np.asarray(raw_action, dtype=np.int64).reshape(-1)
        proposed_accel_idx = int(np.clip(int(action_array[0]), 0, len(self.MAPPO_ACCEL_VALUES) - 1))
        proposed_lateral = int(np.clip(int(action_array[1]), 0, 2))
        proposed_comm = int(np.clip(int(action_array[2]), 0, self.flagship_comm_action_dim - 1))
        return proposed_accel_idx, proposed_lateral, proposed_comm, self._legacy_semantic_packet(proposed_comm)

    def _legacy_semantic_packet(self, comm_action: int) -> dict:
        mapping = {
            0: {"send": 0, "message_class": "none", "hazard_type": "none", "urgency_bucket": 0, "confidence_bucket": 0, "target_lane_gap_summary": 0, "latent_bucket": 0},
            1: {"send": 1, "message_class": "status", "hazard_type": "rear_end", "urgency_bucket": 1, "confidence_bucket": 2, "target_lane_gap_summary": 0, "latent_bucket": 0},
            2: {"send": 1, "message_class": "hazard", "hazard_type": "rear_end", "urgency_bucket": 2, "confidence_bucket": 2, "target_lane_gap_summary": 0, "latent_bucket": 0},
            3: {"send": 1, "message_class": "hazard", "hazard_type": "lane_change", "urgency_bucket": 2, "confidence_bucket": 2, "target_lane_gap_summary": 1, "latent_bucket": 0},
            4: {"send": 1, "message_class": "emergency", "hazard_type": "rear_end", "urgency_bucket": 3, "confidence_bucket": 3, "target_lane_gap_summary": 0, "latent_bucket": 0},
        }
        if comm_action in mapping:
            return dict(mapping[comm_action])
        return {
            "send": int(comm_action != 0),
            "message_class": "hazard" if comm_action != 0 else "none",
            "hazard_type": "merge" if comm_action % 3 == 0 else "rear_end",
            "urgency_bucket": int(comm_action % 4),
            "confidence_bucket": int((comm_action // 2) % 4),
            "target_lane_gap_summary": int((comm_action // 3) % 4),
            "latent_bucket": int((comm_action // 4) % 4),
        }

    def _packet_payload_bytes(self, semantic_packet: dict) -> int:
        if not semantic_packet or not int(semantic_packet.get("send", 0)):
            return 0
        return 16 + 4 * int(bool(semantic_packet.get("latent_bucket", 0))) + 2 * int(bool(semantic_packet.get("target_lane_gap_summary", 0)))

    def _build_vehicle_snapshot(self, current_ids: set[str]) -> tuple[Dict[str, dict], Dict[int, list[str]]]:
        snapshot: Dict[str, dict] = {}
        lane_order: Dict[int, list[str]] = {lane_idx: [] for lane_idx in range(int(self.sumo_cfg["num_lanes"]))}
        for vehicle_id in current_ids:
            x, y = traci.vehicle.getPosition(vehicle_id)
            lane_index = int(traci.vehicle.getLaneIndex(vehicle_id))
            lane_id = str(traci.vehicle.getLaneID(vehicle_id))
            route_id = str(traci.vehicle.getRouteID(vehicle_id))
            length = float(traci.vehicle.getLength(vehicle_id))
            speed = float(traci.vehicle.getSpeed(vehicle_id))
            acceleration = float(traci.vehicle.getAcceleration(vehicle_id))
            angle_deg = float(traci.vehicle.getAngle(vehicle_id))
            heading = 0.0 if abs(angle_deg) < 1e-6 else angle_deg
            z_pos = 1.5 + 0.1 * lane_index
            snapshot[vehicle_id] = {
                "entity_id": str(vehicle_id),
                "x": float(x),
                "y": float(y),
                "speed": speed,
                "acceleration": acceleration,
                "angle_deg": angle_deg,
                "lane_index": lane_index,
                "lane_id": lane_id,
                "route_id": route_id,
                "length": length,
                "position": (float(x), float(y), float(z_pos)),
                "velocity": (speed, 0.0, 0.0),
                "heading": float(heading),
            }
            lane_order.setdefault(lane_index, []).append(str(vehicle_id))
        for lane_idx in lane_order:
            lane_order[lane_idx].sort(key=lambda vehicle_id: snapshot[vehicle_id]["x"])
        self._vehicle_step_snapshot = snapshot
        self._lane_vehicle_order = lane_order
        self._vehicle_comm_state_cache = {}
        return snapshot, lane_order

    def _hazard_summary(self, context: dict) -> dict:
        rear_label = float(
            rear_end_risk_label(
                same_front_ttc_s=float(context["same_lane"]["front_ttc_s"]),
                collision=False,
                two_hop_brake_wave=float(context["two_hop_brake_wave"]),
            )
        )
        lane_label = float(
            lane_change_risk_label(
                left_front_ttc_s=float(context["left_lane"]["front_ttc_s"]),
                left_rear_ttc_s=float(context["left_lane"]["rear_ttc_s"]),
                right_front_ttc_s=float(context["right_lane"]["front_ttc_s"]),
                right_rear_ttc_s=float(context["right_lane"]["rear_ttc_s"]),
                left_front_gap_m=float(context["left_lane"]["front_gap_m"]),
                left_rear_gap_m=float(context["left_lane"]["rear_gap_m"]),
                right_front_gap_m=float(context["right_lane"]["front_gap_m"]),
                right_rear_gap_m=float(context["right_lane"]["rear_gap_m"]),
            )
        )
        critical_ttc_s = float(self.metric_thresholds["critical_comm_ttc_s"])
        same_lane_ttc = float(context["same_lane"]["front_ttc_s"])
        merge_ttc = min(
            float(context["left_lane"]["front_ttc_s"]),
            float(context["left_lane"]["rear_ttc_s"]),
            float(context["right_lane"]["front_ttc_s"]),
            float(context["right_lane"]["rear_ttc_s"]),
        )
        rear_critical = math.isfinite(same_lane_ttc) and same_lane_ttc < critical_ttc_s
        lane_critical = math.isfinite(merge_ttc) and merge_ttc < critical_ttc_s
        critical_event = critical_hazard_event(
            rear_end_risk=rear_label,
            lane_change_risk=lane_label,
            predicted_min_ttc_raw_s=same_lane_ttc,
            critical_ttc_s=critical_ttc_s,
        )
        if rear_critical or (rear_label >= lane_label and critical_event):
            dominant_hazard = "rear_end"
        elif lane_critical or critical_event:
            dominant_hazard = "merge"
        else:
            dominant_hazard = "status"
        return {
            "rear_end_risk_label": rear_label,
            "lane_change_risk_label": lane_label,
            "rear_critical": float(rear_critical),
            "lane_critical": float(lane_critical),
            "critical_event": float(critical_event),
            "dominant_hazard_type": dominant_hazard,
        }

    def _hazard_class_matches(
        self,
        *,
        semantic_packet: dict,
        sender_context: dict,
        receiver_context: dict,
        receiver_packet_age_ms: float,
        receiver_packet_available: bool,
    ) -> bool:
        sender_summary = sender_context.get("hazard_summary", {})
        packet_hazard = str(semantic_packet.get("hazard_type", "none"))
        message_class = str(semantic_packet.get("message_class", "status"))
        sender_hazard = str(sender_summary.get("dominant_hazard_type", "status"))
        sender_braking = float(sender_context.get("acceleration", 0.0)) <= -2.0
        sender_merge_intent = bool(sender_summary.get("lane_critical", 0.0)) or int(semantic_packet.get("target_lane_gap_summary", 0)) > 0
        same_lane_relevance = int(sender_context.get("lane_index", 0)) == int(receiver_context.get("lane_index", 0))
        adjacent_lane_relevance = abs(int(sender_context.get("lane_index", 0)) - int(receiver_context.get("lane_index", 0))) <= 1

        if packet_hazard == "rear_end":
            return (sender_hazard == "rear_end" or sender_braking or message_class == "emergency") and same_lane_relevance
        if packet_hazard in {"lane_change", "merge"}:
            return (sender_hazard == "merge" or sender_merge_intent) and adjacent_lane_relevance
        if packet_hazard == "stale_recovery":
            return (
                bool(receiver_packet_available)
                and
                float(receiver_packet_age_ms) >= float(self.metric_thresholds["stale_recovery_age_ms"])
                and bool(receiver_context.get("hazard_summary", {}).get("critical_event", 0.0))
            )
        if packet_hazard == "status":
            return False
        return False

    def _receiver_ttc_for_packet_hazard(self, packet_hazard: str, receiver_context: dict) -> float:
        merge_ttc = min(
            float(receiver_context["left_lane"]["front_ttc_s"]),
            float(receiver_context["left_lane"]["rear_ttc_s"]),
            float(receiver_context["right_lane"]["front_ttc_s"]),
            float(receiver_context["right_lane"]["rear_ttc_s"]),
        )
        if packet_hazard in {"lane_change", "merge"}:
            return merge_ttc
        if packet_hazard == "stale_recovery":
            return min(float(receiver_context["same_lane"]["front_ttc_s"]), merge_ttc)
        return float(receiver_context["same_lane"]["front_ttc_s"])

    def _candidate_packet_for_hazard(self, semantic_packet: dict, dominant_hazard: str) -> dict:
        latent_bucket = int(np.clip(int(semantic_packet.get("latent_bucket", 0)), 0, 3))
        target_gap_summary = int(np.clip(int(semantic_packet.get("target_lane_gap_summary", 0)), 0, 3))
        confidence_bucket = int(np.clip(int(semantic_packet.get("confidence_bucket", 2)), 0, 3))
        urgency_bucket = int(np.clip(int(semantic_packet.get("urgency_bucket", 2)), 0, 3))

        if dominant_hazard == "rear_end":
            return {
                "send": 1,
                "message_class": "emergency",
                "hazard_type": "rear_end",
                "urgency_bucket": max(urgency_bucket, 3),
                "confidence_bucket": max(confidence_bucket, 2),
                "target_lane_gap_summary": 0,
                "latent_bucket": latent_bucket,
            }
        if dominant_hazard in {"merge", "lane_change"}:
            return {
                "send": 1,
                "message_class": "hazard",
                "hazard_type": "merge",
                "urgency_bucket": max(urgency_bucket, 2),
                "confidence_bucket": max(confidence_bucket, 2),
                "target_lane_gap_summary": max(target_gap_summary, 1),
                "latent_bucket": latent_bucket,
            }
        if dominant_hazard == "stale_recovery":
            return {
                "send": 1,
                "message_class": "hazard",
                "hazard_type": "stale_recovery",
                "urgency_bucket": max(urgency_bucket, 2),
                "confidence_bucket": max(confidence_bucket, 2),
                "target_lane_gap_summary": 0,
                "latent_bucket": latent_bucket,
            }
        return self._legacy_semantic_packet(0)

    def _candidate_failure_reason(self, packet_hazard: str, status: dict) -> str:
        if not bool(status.get("hazard_match", False)):
            return "no_hazard_match"
        if packet_hazard == "stale_recovery" and not bool(status.get("stale_history_available", False)):
            return "stale_history_unavailable"
        if not bool(status.get("receiver_in_horizon", False)):
            return "receiver_out_of_horizon"
        if not bool(status.get("deliverable_before_expiry", False)):
            return "delivery_too_late"
        if not bool(status.get("decision_window_open", False)):
            return "decision_window_closed"
        return "valid"

    def _comm_candidate_status(
        self,
        *,
        sender_id: str,
        receiver_id: str,
        semantic_packet: dict,
        sender_context: dict,
        receiver_context: dict,
        metrics: dict,
    ) -> dict:
        packet_hazard = str(semantic_packet.get("hazard_type", "none"))
        packet_age_ms = float(metrics.get("packet_age_raw_ms", metrics.get("packet_age", self.flagship_packet_age_cap_ms)))
        receiver_packet_available = bool(metrics.get("message_history_available", False))
        receiver_ttc = self._receiver_ttc_for_packet_hazard(packet_hazard, receiver_context)
        hazard_match = self._hazard_class_matches(
            semantic_packet=semantic_packet,
            sender_context=sender_context,
            receiver_context=receiver_context,
            receiver_packet_age_ms=packet_age_ms,
            receiver_packet_available=receiver_packet_available,
        )
        critical_horizon_ttc_s = float(self.metric_thresholds["critical_comm_ttc_s"])
        receiver_in_horizon = math.isfinite(receiver_ttc) and receiver_ttc < critical_horizon_ttc_s
        latency_ms = float(metrics.get("latency_ms", metrics.get("delay", self.flagship_packet_age_cap_ms)))
        hazard_expiry_ms = float(self.metric_thresholds["hazard_expiry_ms"])
        deliverable_before_expiry = latency_ms <= hazard_expiry_ms and float(metrics.get("packet_quality", 0.0)) > 0.2
        decision_window_open = float(metrics.get("delay", self.flagship_packet_age_cap_ms)) <= hazard_expiry_ms
        stale_history_available = (
            receiver_packet_available
            and packet_age_ms >= float(self.metric_thresholds["stale_recovery_age_ms"])
        )
        valid_send_candidate = (
            hazard_match
            and receiver_in_horizon
            and deliverable_before_expiry
            and decision_window_open
        )
        if packet_hazard == "stale_recovery":
            valid_send_candidate = valid_send_candidate and stale_history_available
        score = (
            2.0 * float(metrics.get("packet_quality", 0.0))
            - latency_ms / max(hazard_expiry_ms, 1.0)
            - min(packet_age_ms / max(self.flagship_packet_age_cap_ms, 1.0), 1.0) * 0.25
        )
        status = {
            "sender_id": str(sender_id),
            "receiver_id": str(receiver_id),
            "packet_hazard": packet_hazard,
            "receiver_ttc_raw_s": float(receiver_ttc),
            "hazard_match": bool(hazard_match),
            "receiver_in_horizon": bool(receiver_in_horizon),
            "deliverable_before_expiry": bool(deliverable_before_expiry),
            "decision_window_open": bool(decision_window_open),
            "stale_history_available": bool(stale_history_available),
            "valid_send_candidate": bool(valid_send_candidate),
            "score": float(score),
        }
        status["failure_reason"] = self._candidate_failure_reason(packet_hazard, status)
        return status

    def _receiver_targeted_send_screen(
        self,
        *,
        sender_id: str,
        proposed_comm: int,
        semantic_packet: dict,
        pair_metrics: Dict[tuple[str, str], dict],
        pre_context: Dict[str, dict],
    ) -> tuple[int, dict, dict]:
        sender_context = pre_context.get(sender_id, self._empty_flagship_context())
        sender_summary = sender_context.get("hazard_summary", {})
        packet_hazard = str(semantic_packet.get("hazard_type", "none"))
        dominant_hazard = str(sender_summary.get("dominant_hazard_type", "status"))
        critical_ttc_s = float(self.metric_thresholds["critical_comm_ttc_s"])
        same_lane_ttc = float(sender_context["same_lane"]["front_ttc_s"])
        merge_ttc = min(
            float(sender_context["left_lane"]["front_ttc_s"]),
            float(sender_context["left_lane"]["rear_ttc_s"]),
            float(sender_context["right_lane"]["front_ttc_s"]),
            float(sender_context["right_lane"]["rear_ttc_s"]),
        )
        rear_label = float(sender_summary.get("rear_end_risk_label", 0.0))
        lane_label = float(sender_summary.get("lane_change_risk_label", 0.0))
        rear_criticalish = (
            math.isfinite(same_lane_ttc)
            and same_lane_ttc <= critical_ttc_s * 1.25
            and (
                float(sender_context.get("acceleration", 0.0)) <= -1.5
                or float(sender_context.get("two_hop_brake_wave", 0.0)) >= 0.2
                or rear_label >= 0.4
                or packet_hazard == "rear_end"
            )
        )
        merge_criticalish = (
            math.isfinite(merge_ttc)
            and merge_ttc <= critical_ttc_s * 1.25
            and (
                lane_label >= 0.4
                or int(semantic_packet.get("target_lane_gap_summary", 0)) > 0
                or packet_hazard in {"merge", "lane_change"}
            )
        )
        if packet_hazard == "stale_recovery" and bool(sender_summary.get("critical_event", 0.0)):
            dominant_hazard = "stale_recovery"
        elif dominant_hazard == "status":
            if rear_criticalish:
                dominant_hazard = "rear_end"
            elif merge_criticalish:
                dominant_hazard = "merge"
            elif bool(sender_summary.get("critical_event", 0.0)) and packet_hazard in {"rear_end", "merge", "lane_change"}:
                dominant_hazard = "merge" if packet_hazard in {"merge", "lane_change"} else "rear_end"

        candidate_hazards: list[str] = []
        stale_candidate_possible = any(
            bool(pair_metrics.get((receiver_id, sender_id), {}).get("message_history_available", False))
            and float(
                pair_metrics.get((receiver_id, sender_id), {}).get(
                    "packet_age_raw_ms",
                    self.flagship_packet_age_cap_ms,
                )
            ) >= float(self.metric_thresholds["stale_recovery_age_ms"])
            for receiver_id in self.controlled_agent_ids
            if receiver_id != sender_id
        )

        def add_candidate_hazard(hazard: str) -> None:
            if hazard in {"rear_end", "merge", "stale_recovery"} and hazard not in candidate_hazards:
                candidate_hazards.append(hazard)

        if packet_hazard == "stale_recovery":
            add_candidate_hazard("stale_recovery")
        elif packet_hazard in {"merge", "lane_change"}:
            add_candidate_hazard("merge")
        elif packet_hazard == "rear_end":
            add_candidate_hazard("rear_end")
        add_candidate_hazard(dominant_hazard)
        if rear_criticalish or (
            math.isfinite(same_lane_ttc)
            and same_lane_ttc <= critical_ttc_s * 1.5
            and (
                float(sender_context.get("two_hop_brake_wave", 0.0)) >= 0.15
                or packet_hazard == "rear_end"
            )
        ):
            add_candidate_hazard("rear_end")
        if merge_criticalish or (
            math.isfinite(merge_ttc)
            and merge_ttc <= critical_ttc_s * 1.5
            and (
                lane_label >= 0.25
                or packet_hazard in {"merge", "lane_change"}
                or int(semantic_packet.get("target_lane_gap_summary", 0)) > 0
            )
        ):
            add_candidate_hazard("merge")
        if packet_hazard == "stale_recovery" or stale_candidate_possible or rear_criticalish or merge_criticalish or bool(sender_summary.get("critical_event", 0.0)):
            add_candidate_hazard("stale_recovery")
        add_candidate_hazard("rear_end")
        add_candidate_hazard("merge")
        add_candidate_hazard("stale_recovery")

        if not candidate_hazards:
            return 0, self._legacy_semantic_packet(0), {
                "proposed_send": int(proposed_comm != 0),
                "effective_send": 0,
                "dominant_hazard": dominant_hazard,
                "valid_receiver_count": 0,
                "selected_receiver": None,
                "failure_reason": "no_sender_hazard",
                "valid_send_target": 0.0,
            }

        valid_candidates: list[dict] = []
        failure_counts: Dict[str, int] = {}
        for candidate_hazard in candidate_hazards:
            candidate_packet = self._candidate_packet_for_hazard(semantic_packet, candidate_hazard)
            if int(candidate_packet.get("send", 0)) == 0:
                continue
            for receiver_id in self.controlled_agent_ids:
                if receiver_id == sender_id:
                    continue
                metrics = pair_metrics.get((receiver_id, sender_id))
                if metrics is None:
                    continue
                receiver_context = pre_context.get(receiver_id, self._empty_flagship_context())
                status = self._comm_candidate_status(
                    sender_id=sender_id,
                    receiver_id=receiver_id,
                    semantic_packet=candidate_packet,
                    sender_context=sender_context,
                    receiver_context=receiver_context,
                    metrics=metrics,
                )
                status["candidate_hazard"] = candidate_hazard
                if status["valid_send_candidate"]:
                    valid_candidates.append(status)
                else:
                    reason = str(status["failure_reason"])
                    failure_counts[reason] = failure_counts.get(reason, 0) + 1

        if not valid_candidates:
            failure_reason = "no_candidate"
            if failure_counts:
                failure_reason = max(
                    sorted(failure_counts),
                    key=lambda reason: (failure_counts[reason], reason),
                )
            return 0, self._legacy_semantic_packet(0), {
                "proposed_send": int(proposed_comm != 0),
                "effective_send": 0,
                "dominant_hazard": dominant_hazard,
                "valid_receiver_count": 0,
                "selected_receiver": None,
                "failure_reason": failure_reason,
                "valid_send_target": 0.0,
            }

        best_candidate = max(valid_candidates, key=lambda item: (item["score"], item["receiver_id"]))
        selected_hazard = str(best_candidate["candidate_hazard"])
        selected_packet = self._candidate_packet_for_hazard(semantic_packet, selected_hazard)
        valid_receiver_count = 0
        for receiver_id in self.controlled_agent_ids:
            if receiver_id == sender_id:
                continue
            metrics = pair_metrics.get((receiver_id, sender_id))
            if metrics is None:
                continue
            receiver_context = pre_context.get(receiver_id, self._empty_flagship_context())
            status = self._comm_candidate_status(
                sender_id=sender_id,
                receiver_id=receiver_id,
                semantic_packet=selected_packet,
                sender_context=sender_context,
                receiver_context=receiver_context,
                metrics=metrics,
            )
            metrics.update(
                {
                    "hazard_match": float(status["hazard_match"]),
                    "receiver_in_horizon": float(status["receiver_in_horizon"]),
                    "deliverable_before_expiry": float(status["deliverable_before_expiry"]),
                    "decision_window_open": float(status["decision_window_open"]),
                    "stale_history_available": float(status["stale_history_available"]),
                    "valid_send_candidate": float(status["valid_send_candidate"]),
                    "candidate_failure_reason": status["failure_reason"],
                    "candidate_packet_hazard": status["packet_hazard"],
                    "candidate_receiver_ttc_raw_s": status["receiver_ttc_raw_s"],
                }
            )
            valid_receiver_count += int(status["valid_send_candidate"])
        return 1, selected_packet, {
            "proposed_send": int(proposed_comm != 0),
            "effective_send": 1,
            "dominant_hazard": selected_hazard,
            "valid_receiver_count": int(valid_receiver_count),
            "selected_receiver": str(best_candidate["receiver_id"]),
            "failure_reason": "valid",
            "valid_send_target": 1.0,
        }

    def _boost_comm_action(
        self,
        *,
        sender_id: str,
        proposed_comm: int,
        proposed_accel_idx: int,
        semantic_packet: dict,
        pair_metrics: Dict[tuple[str, str], dict],
        pre_context: Dict[str, dict],
    ) -> tuple[int, dict, dict]:
        del proposed_accel_idx
        if self.disable_receiver_targeting:
            effective_send = int(proposed_comm != 0)
            selected_packet = dict(semantic_packet if effective_send else self._legacy_semantic_packet(0))
            selected_packet["send"] = effective_send
            return effective_send, selected_packet, {
                "proposed_send": int(proposed_comm != 0),
                "effective_send": effective_send,
                "dominant_hazard": str(selected_packet.get("hazard_type", "none")),
                "valid_receiver_count": 0,
                "selected_receiver": None,
                "failure_reason": "receiver_targeting_disabled",
                "valid_send_target": 0.0,
            }
        return self._receiver_targeted_send_screen(
            sender_id=sender_id,
            proposed_comm=proposed_comm,
            semantic_packet=semantic_packet,
            pair_metrics=pair_metrics,
            pre_context=pre_context,
        )

    def _evaluate_comm_action(
        self,
        *,
        sender_id: str,
        send_flag: bool,
        semantic_packet: dict,
        pair_metrics: Dict[tuple[str, str], dict],
        pre_context: Dict[str, dict],
    ) -> CommEvaluation:
        if not send_flag:
            sender_context = pre_context.get(sender_id, self._empty_flagship_context())
            sender_critical = bool(sender_context.get("hazard_summary", {}).get("critical_event", 0.0))
            return CommEvaluation(0, 0, 0, 0, int(sender_critical), 0, 0)

        evaluations = []
        sender_context = pre_context.get(sender_id, self._empty_flagship_context())
        for receiver_id in self.controlled_agent_ids:
            if receiver_id == sender_id:
                continue
            metrics = pair_metrics.get((receiver_id, sender_id))
            receiver_context = pre_context.get(receiver_id, self._empty_flagship_context())
            if metrics is None:
                continue
            candidate_status = self._comm_candidate_status(
                sender_id=sender_id,
                receiver_id=receiver_id,
                semantic_packet=semantic_packet,
                sender_context=sender_context,
                receiver_context=receiver_context,
                metrics=metrics,
            )
            evaluations.append(
                evaluate_comm_send(
                    send_flag=True,
                    packet_delivered=bool(self._last_delivery_map.get((receiver_id, sender_id), False)),
                    packet_age_ms=float(metrics.get("packet_age_raw_ms", metrics.get("packet_age", self.flagship_packet_age_cap_ms))),
                    receiver_ttc_raw_s=float(candidate_status["receiver_ttc_raw_s"]),
                    critical_horizon_ttc_s=self.metric_thresholds["critical_comm_ttc_s"],
                    hazard_expiry_ms=self.metric_thresholds["hazard_expiry_ms"],
                    decision_window_open=bool(candidate_status["decision_window_open"]),
                    hazard_class_matches=bool(candidate_status["hazard_match"]),
                    payload_bytes=self._packet_payload_bytes(semantic_packet),
                    critical_event=bool(receiver_context.get("hazard_summary", {}).get("critical_event", 0.0)),
                    emergency_event=str(semantic_packet.get("message_class", "")) == "emergency",
                )
            )

        if not evaluations:
            return CommEvaluation(1, 0, 0, 1, 0, 0, self._packet_payload_bytes(semantic_packet))

        return CommEvaluation(
            attempted=1,
            delivered=max(item.delivered for item in evaluations),
            useful=max(item.useful for item in evaluations),
            false=int(not any(item.useful for item in evaluations)),
            missed_critical=max(item.missed_critical for item in evaluations),
            emergency_hit=max(item.emergency_hit for item in evaluations),
            bandwidth_bytes=self._packet_payload_bytes(semantic_packet),
        )

    def _apply_message_broadcast(
        self,
        sender_id: str,
        comm_action: int,
        pair_metrics: Dict[tuple[str, str], dict],
    ) -> None:
        if comm_action == 0:
            return
        self._last_delivery_map = {key: value for key, value in self._last_delivery_map.items() if key[1] != sender_id}
        for receiver_id in self.controlled_agent_ids:
            if receiver_id == sender_id:
                continue
            metrics = pair_metrics.get((receiver_id, sender_id))
            if metrics is None:
                continue
            packet_success = float(metrics.get("packet_quality", 0.0))
            delivered = float(self._episode_rng.random()) < packet_success
            self._last_delivery_map[(receiver_id, sender_id)] = bool(delivered)
            if delivered:
                self._message_age_ms[(receiver_id, sender_id)] = float(metrics.get("delay", 0.0))
                self._message_history_available[(receiver_id, sender_id)] = True

    def _apply_flagship_action(
        self,
        agent_id: str,
        *,
        accel_idx: int,
        lateral_action: int,
        current_lane: int,
        current_speed: float | None = None,
    ) -> None:
        speed = float(current_speed) if current_speed is not None else float(traci.vehicle.getSpeed(agent_id))
        acceleration = float(self.MAPPO_ACCEL_VALUES[int(accel_idx)])
        new_speed = float(np.clip(speed + acceleration * self.dt, 0.0, self.norm_cfg["v_max"]))
        traci.vehicle.setSpeed(agent_id, new_speed)

        if lateral_action == 0:
            return
        target_lane = current_lane - 1 if lateral_action == 1 else current_lane + 1
        target_lane = int(np.clip(target_lane, 0, int(self.sumo_cfg["num_lanes"]) - 1))
        if target_lane != current_lane:
            traci.vehicle.changeLane(agent_id, target_lane, 1.0)

    def _get_flagship_obs(self) -> Tuple[Dict[str, np.ndarray], Dict[str, dict], Dict[tuple[str, str], dict]]:
        current_ids = set(traci.vehicle.getIDList())
        snapshot, _lane_order = self._build_vehicle_snapshot(current_ids)
        agent_states: Dict[str, dict] = {}
        pair_metrics: Dict[tuple[str, str], dict] = {}

        for agent_id in self.controlled_agent_ids:
            if agent_id not in current_ids:
                agent_states[agent_id] = self._empty_flagship_context()
                continue
            agent_states[agent_id] = self._build_flagship_agent_context(agent_id, current_ids, snapshot)

        controlled_comm_states = {
            agent_id: self._vehicle_comm_state(agent_id)
            for agent_id in self.controlled_agent_ids
            if agent_id in current_ids
        }

        for receiver_id in self.controlled_agent_ids:
            if receiver_id not in current_ids:
                continue
            receiver_context = agent_states[receiver_id]
            for sender_id in self.controlled_agent_ids:
                if receiver_id == sender_id or sender_id not in current_ids:
                    continue
                tx_state = controlled_comm_states[sender_id]
                rx_state = controlled_comm_states[receiver_id]
                channel_metrics = self.channel.compute_quality(tx=tx_state, rx=rx_state)
                sender_context = agent_states[sender_id]
                packet_age_raw_ms = float(
                    self._message_age_ms.get((receiver_id, sender_id), self.flagship_packet_age_cap_ms)
                )
                pair_metrics[(receiver_id, sender_id)] = {
                    "relative_distance": float(
                        np.linalg.norm(np.asarray(tx_state["position"]) - np.asarray(rx_state["position"]))
                    ),
                    "relative_speed": float(sender_context["speed"] - receiver_context["speed"]),
                    "lane_relation": float(np.clip(sender_context["lane_index"] - receiver_context["lane_index"], -1, 1)),
                    "packet_age": float(min(packet_age_raw_ms, self.flagship_packet_age_cap_ms)),
                    "packet_age_raw_ms": packet_age_raw_ms,
                    "message_history_available": bool(
                        self._message_history_available.get((receiver_id, sender_id), False)
                    ),
                    "delay": float(channel_metrics["delay"]),
                    "network_delay_ms": float(channel_metrics.get("network_delay_ms", channel_metrics["delay"])),
                    "processing_delay_ms": float(channel_metrics.get("processing_delay_ms", 0.0)),
                    "snr": float(channel_metrics["snr"]),
                    "packet_quality": float(channel_metrics["packet_success"]),
                    "two_hop_upstream": float(sender_id == receiver_context.get("two_hop_upstream_id")),
                    "doppler": float(channel_metrics["doppler"]),
                    "latency_ms": float(channel_metrics.get("latency_ms", 0.0)),
                    "hazard_match": 0.0,
                    "receiver_in_horizon": 0.0,
                    "deliverable_before_expiry": 0.0,
                    "decision_window_open": 0.0,
                    "stale_history_available": 0.0,
                    "valid_send_candidate": 0.0,
                    "candidate_failure_reason": "unscored",
                    "candidate_packet_hazard": "none",
                    "candidate_receiver_ttc_raw_s": float("inf"),
                }

        aggregated = self.graph_builder.aggregate_flagship(agent_states, pair_metrics)
        obs_dict: Dict[str, np.ndarray] = {}
        context_dict: Dict[str, dict] = {}

        for agent_id in self.controlled_agent_ids:
            context = agent_states.get(agent_id, self._empty_flagship_context())
            primary_sender = context.get("primary_sender_id")
            if primary_sender is not None:
                primary_metrics = pair_metrics.get((agent_id, primary_sender), self._empty_primary_metrics())
            else:
                primary_metrics = self._empty_primary_metrics()
            channel_confidence = float(
                primary_metrics["packet_quality"]
                * (1.0 - min(primary_metrics["delay"] / max(float(self.channel.max_delay_ms), 1.0), 1.0))
            )
            local_features = {
                "ego_speed_norm": scalar_to_norm(float(context["speed"]), float(self.norm_cfg["v_max"])),
                "ego_accel_norm": self._normalize_acceleration(float(context["acceleration"])),
                "lane_index_norm": float(context["lane_index"]) / max(int(self.sumo_cfg["num_lanes"]) - 1, 1),
                "left_lane_exists": float(context["left_lane_exists"]),
                "right_lane_exists": float(context["right_lane_exists"]),
                "same_front_gap_norm": gap_to_norm(float(context["same_lane"]["front_gap_m"]), float(self.norm_cfg["d_max"])),
                "same_rear_gap_norm": gap_to_norm(float(context["same_lane"]["rear_gap_m"]), float(self.norm_cfg["d_max"])),
                "left_front_gap_norm": gap_to_norm(float(context["left_lane"]["front_gap_m"]), float(self.norm_cfg["d_max"])),
                "left_rear_gap_norm": gap_to_norm(float(context["left_lane"]["rear_gap_m"]), float(self.norm_cfg["d_max"])),
                "right_front_gap_norm": gap_to_norm(float(context["right_lane"]["front_gap_m"]), float(self.norm_cfg["d_max"])),
                "right_rear_gap_norm": gap_to_norm(float(context["right_lane"]["rear_gap_m"]), float(self.norm_cfg["d_max"])),
                "same_front_ttc_norm": ttc_to_norm(float(context["same_lane"]["front_ttc_s"]), self.flagship_ttc_cap_s),
                "left_front_ttc_norm": ttc_to_norm(float(context["left_lane"]["front_ttc_s"]), self.flagship_ttc_cap_s),
                "left_rear_ttc_norm": ttc_to_norm(float(context["left_lane"]["rear_ttc_s"]), self.flagship_ttc_cap_s),
                "right_front_ttc_norm": ttc_to_norm(float(context["right_lane"]["front_ttc_s"]), self.flagship_ttc_cap_s),
                "right_rear_ttc_norm": ttc_to_norm(float(context["right_lane"]["rear_ttc_s"]), self.flagship_ttc_cap_s),
                "same_front_rel_speed_norm": signed_rel_speed_to_norm(float(context["same_lane"]["front_rel_speed_ms"]), float(self.norm_cfg["v_max"])),
                "left_front_rel_speed_norm": signed_rel_speed_to_norm(float(context["left_lane"]["front_rel_speed_ms"]), float(self.norm_cfg["v_max"])),
                "left_rear_rel_speed_norm": signed_rel_speed_to_norm(float(context["left_lane"]["rear_rel_speed_ms"]), float(self.norm_cfg["v_max"])),
                "right_front_rel_speed_norm": signed_rel_speed_to_norm(float(context["right_lane"]["front_rel_speed_ms"]), float(self.norm_cfg["v_max"])),
                "right_rear_rel_speed_norm": signed_rel_speed_to_norm(float(context["right_lane"]["rear_rel_speed_ms"]), float(self.norm_cfg["v_max"])),
                "lane_occupancy_left": float(context["occupancy_left"]),
                "lane_occupancy_current": float(context["occupancy_current"]),
                "lane_occupancy_right": float(context["occupancy_right"]),
                "packet_age_norm": scalar_to_norm(float(primary_metrics["packet_age"]), self.flagship_packet_age_cap_ms),
                "delay_norm": scalar_to_norm(float(primary_metrics["delay"]), float(self.channel.max_delay_ms)),
                "snr_norm": scalar_to_norm(float(primary_metrics["snr"]) + float(self.channel.snr_ref_db), 2.0 * float(self.channel.snr_ref_db)),
                "packet_success": float(primary_metrics["packet_quality"]),
                "channel_confidence": channel_confidence,
                "two_hop_brake_wave_norm": scalar_to_norm(float(context["two_hop_brake_wave"]), 1.0),
            }
            graph_vector = aggregated.get(agent_id, np.zeros(8, dtype=np.float32))
            graph_features = {
                "agg_rel_distance": float(graph_vector[0]),
                "agg_rel_speed": float(graph_vector[1]),
                "agg_lane_relation": float(graph_vector[2]),
                "agg_packet_age": float(graph_vector[3]),
                "agg_delay": float(graph_vector[4]),
                "agg_snr": float(graph_vector[5]),
                "agg_packet_quality": float(graph_vector[6]),
                "agg_two_hop_upstream": float(graph_vector[7]),
            }
            obs_dict[agent_id] = assemble_flagship_observation(local_features, graph_features)
            context["hazard_summary"] = self._hazard_summary(context)
            context["primary_metrics"] = {
                "packet_age": float(primary_metrics["packet_age"]),
                "packet_age_raw_ms": float(primary_metrics.get("packet_age_raw_ms", primary_metrics["packet_age"])),
                "delay": float(primary_metrics["delay"]),
                "network_delay_ms": float(primary_metrics.get("network_delay_ms", primary_metrics["delay"])),
                "processing_delay_ms": float(primary_metrics.get("processing_delay_ms", 0.0)),
                "snr": float(primary_metrics["snr"]),
                "packet_success": float(primary_metrics["packet_quality"]),
                "packet_quality": float(primary_metrics["packet_quality"]),
                "doppler": float(primary_metrics.get("doppler", 0.0)),
                "latency_ms": float(primary_metrics.get("latency_ms", 0.0)),
            }
            context["channel_confidence"] = channel_confidence
            context["local_features"] = local_features
            context_dict[agent_id] = context

        return obs_dict, context_dict, pair_metrics

    def _build_flagship_agent_context(self, agent_id: str, current_ids: set[str], snapshot: Dict[str, dict]) -> dict:
        vehicle_state = snapshot[agent_id]
        lane_index = int(vehicle_state["lane_index"])
        x = float(vehicle_state["x"])
        y = float(vehicle_state["y"])
        speed = float(vehicle_state["speed"])
        acceleration = float(vehicle_state["acceleration"])
        same_lane = self._lane_neighbor_context(agent_id, lane_index, current_ids, snapshot)
        left_lane_exists = lane_index > 0
        right_lane_exists = lane_index < int(self.sumo_cfg["num_lanes"]) - 1
        left_lane = self._lane_neighbor_context(agent_id, lane_index - 1, current_ids, snapshot) if left_lane_exists else self._empty_lane_context()
        right_lane = self._lane_neighbor_context(agent_id, lane_index + 1, current_ids, snapshot) if right_lane_exists else self._empty_lane_context()
        occupancy_left = float(
            left_lane_exists
            and min(float(left_lane["front_gap_m"]), float(left_lane["rear_gap_m"])) <= self.flagship_occupancy_radius_m
        )
        occupancy_current = float(
            min(float(same_lane["front_gap_m"]), float(same_lane["rear_gap_m"])) <= self.flagship_occupancy_radius_m
        )
        occupancy_right = float(
            right_lane_exists
            and min(float(right_lane["front_gap_m"]), float(right_lane["rear_gap_m"])) <= self.flagship_occupancy_radius_m
        )
        nearby_controlled = []
        for candidate_id in (
            same_lane["front_id"],
            same_lane["rear_id"],
            left_lane["front_id"],
            left_lane["rear_id"],
            right_lane["front_id"],
            right_lane["rear_id"],
        ):
            if candidate_id is None or candidate_id not in self.controlled_agent_ids:
                continue
            nearby_controlled.append(candidate_id)
        primary_sender_id = None
        if nearby_controlled:
            primary_sender_id = min(
                nearby_controlled,
                key=lambda candidate_id: abs(float(snapshot[candidate_id]["x"]) - x),
            )
        two_hop_upstream_id = None
        two_hop_brake_wave = 0.0
        if same_lane["front_id"] is not None:
            leader_two_hop = self._lane_neighbor_context(same_lane["front_id"], lane_index, current_ids, snapshot)
            two_hop_upstream_id = leader_two_hop["front_id"]
            leader_accel = max(0.0, -float(snapshot[same_lane["front_id"]]["acceleration"]))
            two_hop_accel = 0.0
            if two_hop_upstream_id is not None:
                two_hop_accel = max(0.0, -float(snapshot[two_hop_upstream_id]["acceleration"]))
            two_hop_brake_wave = float(np.clip(max(leader_accel, two_hop_accel) / 8.0, 0.0, 1.0))

        return {
            "x": x,
            "y": y,
            "speed": speed,
            "acceleration": acceleration,
            "lane_index": lane_index,
            "lane_id": str(vehicle_state.get("lane_id", "")),
            "route_id": str(vehicle_state.get("route_id", "")),
            "length": float(vehicle_state.get("length", 0.0)),
            "left_lane_exists": left_lane_exists,
            "right_lane_exists": right_lane_exists,
            "same_lane": same_lane,
            "left_lane": left_lane,
            "right_lane": right_lane,
            "occupancy_left": occupancy_left,
            "occupancy_current": occupancy_current,
            "occupancy_right": occupancy_right,
            "primary_sender_id": primary_sender_id,
            "two_hop_upstream_id": two_hop_upstream_id,
            "two_hop_brake_wave": two_hop_brake_wave,
            "position": np.asarray(vehicle_state["position"], dtype=np.float32),
        }

    def _lane_neighbor_context(self, ego_id: str, lane_index: int, current_ids: set[str], snapshot: Dict[str, dict]) -> dict:
        if lane_index < 0 or lane_index >= int(self.sumo_cfg["num_lanes"]):
            return self._empty_lane_context()
        ego_state = snapshot[ego_id]
        ego_x = float(ego_state["x"])
        ego_speed = float(ego_state["speed"])
        lane_members = self._lane_vehicle_order.get(lane_index, [])
        if ego_id not in lane_members:
            return self._empty_lane_context()
        ego_position = lane_members.index(ego_id)
        front_candidate = lane_members[ego_position + 1] if ego_position + 1 < len(lane_members) else None
        rear_candidate = lane_members[ego_position - 1] if ego_position - 1 >= 0 else None
        front_gap = abs(float(snapshot[front_candidate]["x"]) - ego_x) if front_candidate else float(self.norm_cfg["d_max"])
        rear_gap = abs(ego_x - float(snapshot[rear_candidate]["x"])) if rear_candidate else float(self.norm_cfg["d_max"])
        front_speed = float(snapshot[front_candidate]["speed"]) if front_candidate else ego_speed
        rear_speed = float(snapshot[rear_candidate]["speed"]) if rear_candidate else ego_speed
        front_rel_speed = ego_speed - front_speed
        rear_rel_speed = rear_speed - ego_speed
        front_ttc = front_gap / max(front_rel_speed, 1e-6) if front_candidate and front_rel_speed > 0.0 else float("inf")
        rear_ttc = rear_gap / max(rear_rel_speed, 1e-6) if rear_candidate and rear_rel_speed > 0.0 else float("inf")
        return {
            "front_id": front_candidate,
            "rear_id": rear_candidate,
            "front_type": self._vehicle_type_id(front_candidate),
            "rear_type": self._vehicle_type_id(rear_candidate),
            "front_lane_index": int(snapshot[front_candidate]["lane_index"]) if front_candidate else "",
            "rear_lane_index": int(snapshot[rear_candidate]["lane_index"]) if rear_candidate else "",
            "front_x": float(snapshot[front_candidate]["x"]) if front_candidate else "",
            "front_y": float(snapshot[front_candidate]["y"]) if front_candidate else "",
            "rear_x": float(snapshot[rear_candidate]["x"]) if rear_candidate else "",
            "rear_y": float(snapshot[rear_candidate]["y"]) if rear_candidate else "",
            "front_speed": front_speed if front_candidate else "",
            "rear_speed": rear_speed if rear_candidate else "",
            "front_gap_m": float(front_gap),
            "rear_gap_m": float(rear_gap),
            "front_rel_speed_ms": float(front_rel_speed),
            "rear_rel_speed_ms": float(rear_rel_speed),
            "front_ttc_s": float(front_ttc),
            "rear_ttc_s": float(rear_ttc),
        }

    def _diagnostic_full_state_trace_enabled(self) -> bool:
        benchmark_cfg = self.config.get("benchmark", {}) if isinstance(self.config.get("benchmark", {}), dict) else {}
        trace_cfg = benchmark_cfg.get("trace", {}) if isinstance(benchmark_cfg.get("trace", {}), dict) else {}
        return bool(trace_cfg.get("full_state_enabled", False))

    def _legality_allowed_action_summary(self, context: dict) -> str:
        allowed: list[str] = []
        for lateral_action, name in ((0, "lane_keep"), (1, "left"), (2, "right")):
            result = self.lane_legality_engine.evaluate(
                position_x=float(context["x"]),
                current_lane=int(context["lane_index"]),
                proposed_lateral=lateral_action,
                left_context=context["left_lane"],
                right_context=context["right_lane"],
            )
            if result.is_legal:
                allowed.append(name)
        return ";".join(allowed)

    @staticmethod
    def _lane_trace_fields(prefix: str, lane_context: dict, lane_exists: bool | None = None) -> dict:
        fields = {
            f"{prefix}_leader_id": lane_context.get("front_id") or "",
            f"{prefix}_leader_gap": lane_context.get("front_gap_m", ""),
            f"{prefix}_leader_relative_speed": lane_context.get("front_rel_speed_ms", ""),
            f"{prefix}_leader_ttc": lane_context.get("front_ttc_s", ""),
            f"{prefix}_follower_id": lane_context.get("rear_id") or "",
            f"{prefix}_follower_gap": lane_context.get("rear_gap_m", ""),
            f"{prefix}_follower_relative_speed": lane_context.get("rear_rel_speed_ms", ""),
            f"{prefix}_follower_ttc": lane_context.get("rear_ttc_s", ""),
        }
        if lane_exists is not None:
            fields[f"{prefix}_lane_exists"] = bool(lane_exists)
        return fields

    def _full_state_trace_fields(
        self,
        *,
        agent_id: str,
        pre_agent_context: dict,
        action_state: dict,
        collision: bool,
        near_collision: bool,
        ttc_violation: bool,
        observed_min_ttc_raw_s: float,
        min_gap_step: float,
        comm_metrics: CommEvaluation,
    ) -> dict:
        legality_result = action_state["legality_result"]
        shield_decision = action_state["shield_decision"]
        legality_block_reason = "|".join(legality_result.reasons) if not legality_result.is_legal else ""
        fields = {
            "vehicle_id": agent_id,
            "vehicle_type": self._vehicle_type_id(agent_id),
            "lane_id": pre_agent_context.get("lane_id", ""),
            "lane_index": int(pre_agent_context.get("lane_index", 0)),
            "route_id": pre_agent_context.get("route_id", ""),
            "position_x": float(pre_agent_context.get("x", 0.0)),
            "position_y": float(pre_agent_context.get("y", 0.0)),
            "speed": float(pre_agent_context.get("speed", 0.0)),
            "acceleration": float(pre_agent_context.get("acceleration", 0.0)),
            "length": float(pre_agent_context.get("length", 0.0)),
            "current_leader_id": pre_agent_context["same_lane"].get("front_id") or "",
            "current_leader_type": pre_agent_context["same_lane"].get("front_type", ""),
            "current_leader_lane": pre_agent_context["same_lane"].get("front_lane_index", ""),
            "current_leader_x": pre_agent_context["same_lane"].get("front_x", ""),
            "current_leader_y": pre_agent_context["same_lane"].get("front_y", ""),
            "current_leader_speed": pre_agent_context["same_lane"].get("front_speed", ""),
            "raw_accel_action": int(action_state["proposed_accel_idx"]),
            "raw_lateral_action": int(action_state["proposed_lateral"]),
            "raw_comm_action": int(action_state["proposed_comm"]),
            "legality_allowed_actions": self._legality_allowed_action_summary(pre_agent_context),
            "legality_block_reason": legality_block_reason,
            "shield_intervention": float(shield_decision.intervened),
            "shield_reason": "|".join(shield_decision.reason_codes),
            "post_shield_accel_action": int(shield_decision.accel_idx),
            "post_shield_lateral_action": int(shield_decision.lateral_action),
            "post_shield_comm_action": int(action_state["effective_comm"]),
            "executed_accel_action": int(shield_decision.accel_idx),
            "executed_lateral_action": int(shield_decision.lateral_action),
            "executed_comm_action": int(action_state["effective_comm"]),
            "ttc_violation_event": float(ttc_violation),
            "min_ttc_step": float(observed_min_ttc_raw_s),
            "min_gap_step": float(min_gap_step),
            "primary_event": float(collision or near_collision),
            "event_vehicle_flag": float(collision or near_collision),
            "useful_comm_event": float(comm_metrics.useful),
            "missed_critical_comm_event": float(comm_metrics.missed_critical),
            "false_comm_event": float(comm_metrics.false),
        }
        fields.update(self._lane_trace_fields("current", pre_agent_context["same_lane"]))
        fields.update(
            self._lane_trace_fields(
                "left",
                pre_agent_context["left_lane"],
                bool(pre_agent_context.get("left_lane_exists", False)),
            )
        )
        fields.update(
            self._lane_trace_fields(
                "right",
                pre_agent_context["right_lane"],
                bool(pre_agent_context.get("right_lane_exists", False)),
            )
        )
        return fields

    def _empty_primary_metrics(self) -> dict:
        return {
            "packet_age": float(self.flagship_packet_age_cap_ms),
            "packet_age_raw_ms": float(self.flagship_packet_age_cap_ms),
            "delay": float(self.channel.max_delay_ms),
            "network_delay_ms": float(self.channel.max_delay_ms),
            "processing_delay_ms": 0.0,
            "snr": 0.0,
            "packet_quality": 0.0,
            "doppler": 0.0,
            "latency_ms": 0.0,
        }

    def _sorted_vehicle_ids(self, vehicle_ids) -> list[str]:
        def sort_key(vehicle_id: str) -> Tuple[int, str]:
            if vehicle_id.startswith("V") and vehicle_id[1:].isdigit():
                return int(vehicle_id[1:]), vehicle_id
            return 10**9, vehicle_id

        return sorted([str(vehicle_id) for vehicle_id in vehicle_ids], key=sort_key)

    def _get_single_obs(self) -> Tuple[np.ndarray, Dict[str, float], float]:
        state = np.zeros(5, dtype=np.float32)
        metrics = dict(self._last_single_metrics)
        gap = float(self.norm_cfg["d_max"])

        try:
            vehicle_ids = set(traci.vehicle.getIDList())
            if self.ego_id not in vehicle_ids:
                return state, metrics, gap

            x = traci.vehicle.getPosition(self.ego_id)[0]
            speed = traci.vehicle.getSpeed(self.ego_id)
            acceleration = traci.vehicle.getAcceleration(self.ego_id)

            leader_info = traci.vehicle.getLeader(self.ego_id, self.norm_cfg["d_max"])
            gap = float(leader_info[1]) if leader_info else float(self.norm_cfg["d_max"])
            gap = min(gap, float(self.norm_cfg["d_max"]))

            packet_success = 0.0
            if self.lead_id in vehicle_ids:
                tx_state = self._vehicle_comm_state(self.lead_id)
                rx_state = self._vehicle_comm_state(self.ego_id)
                metrics = self.channel.compute_quality(tx=tx_state, rx=rx_state)
                packet_success = float(metrics["packet_success"])
            if self.disable_baseline_v2x_observation:
                packet_success = 0.0

            x_n = float(np.clip(x / self.norm_cfg["x_max"], 0.0, 1.0))
            v_n = float(np.clip(speed / self.norm_cfg["v_max"], 0.0, 1.0))
            a_n = self._normalize_acceleration(acceleration)
            d_n = float(np.clip(gap / self.norm_cfg["d_max"], 0.0, 1.0))

            state = np.asarray([x_n, v_n, a_n, d_n, packet_success], dtype=np.float32)
            self._last_single_metrics = metrics
        except traci.exceptions.TraCIException as exc:
            logger.error("TraCI error while building single-agent observation: %s", exc)

        return state, metrics, gap

    def _get_multi_obs(self) -> Tuple[Dict[str, np.ndarray], Dict[str, dict]]:
        agent_states: Dict[str, dict] = {}
        pair_metrics: Dict[Tuple[str, str], dict] = {}
        current_ids = set(traci.vehicle.getIDList())

        for agent_id in self.controlled_agent_ids:
            if agent_id not in current_ids:
                agent_states[agent_id] = self._empty_agent_context()
                continue

            x = traci.vehicle.getPosition(agent_id)[0]
            speed = traci.vehicle.getSpeed(agent_id)
            acceleration = traci.vehicle.getAcceleration(agent_id)
            leader_info = traci.vehicle.getLeader(agent_id, self.norm_cfg["d_max"])
            leader_id = leader_info[0] if leader_info else None
            gap = float(leader_info[1]) if leader_info else float(self.norm_cfg["d_max"])
            gap = min(gap, float(self.norm_cfg["d_max"]))

            if leader_id and leader_id in current_ids:
                metrics = self.channel.compute_quality(
                    tx=self._vehicle_comm_state(leader_id),
                    rx=self._vehicle_comm_state(agent_id),
                )
            else:
                metrics = {"snr": 0.0, "delay": 0.0, "packet_success": 1.0, "doppler": 0.0, "latency_ms": 0.0}

            base_obs = np.asarray(
                [
                    np.clip(x / self.norm_cfg["x_max"], 0.0, 1.0),
                    np.clip(speed / self.norm_cfg["v_max"], 0.0, 1.0),
                    self._normalize_acceleration(acceleration),
                    np.clip(gap / self.norm_cfg["d_max"], 0.0, 1.0),
                    np.clip(metrics["packet_success"], 0.0, 1.0),
                ],
                dtype=np.float32,
            )
            hazard_score = max(0.0, 1.0 - gap / max(float(self.reward_cfg["d_safe_min"]), 1e-6))
            agent_states[agent_id] = {
                "position": np.asarray(self._vehicle_comm_state(agent_id)["position"], dtype=np.float32),
                "speed": float(speed),
                "acceleration": float(acceleration),
                "gap": float(gap),
                "metrics": metrics,
                "base_obs": base_obs,
                "hazard_score": float(hazard_score),
            }

        if self.graph_enabled:
            for target_id in self.controlled_agent_ids:
                if target_id not in current_ids:
                    continue
                for neighbor_id in self.controlled_agent_ids:
                    if neighbor_id == target_id or neighbor_id not in current_ids:
                        continue
                    tx_state = self._vehicle_comm_state(neighbor_id)
                    rx_state = self._vehicle_comm_state(target_id)
                    metrics = self.channel.compute_quality(tx=tx_state, rx=rx_state)
                    distance = float(np.linalg.norm(np.asarray(tx_state["position"]) - np.asarray(rx_state["position"])))
                    pair_metrics[(target_id, neighbor_id)] = {
                        "snr": float(metrics["snr"]),
                        "distance": distance,
                        "relative_velocity": abs(float(agent_states[target_id]["speed"]) - float(agent_states[neighbor_id]["speed"])),
                    }

        aggregated = self.graph_builder.aggregate(agent_states, pair_metrics)

        obs_dict: Dict[str, np.ndarray] = {}
        context_dict: Dict[str, dict] = {}
        for agent_id in self.controlled_agent_ids:
            context = agent_states.get(agent_id, self._empty_agent_context())
            base_obs = np.asarray(context["base_obs"], dtype=np.float32)
            aggregated_obs = np.asarray(aggregated.get(agent_id, np.zeros(5, dtype=np.float32)), dtype=np.float32)
            prev_comm_flag = np.asarray([self.prev_comm_flags.get(agent_id, 0.0)], dtype=np.float32)
            obs_dict[agent_id] = np.concatenate([base_obs, aggregated_obs, prev_comm_flag]).astype(np.float32)
            context_dict[agent_id] = context

        return obs_dict, context_dict

    def _vehicle_comm_state(self, vehicle_id: str) -> dict:
        cached = self._vehicle_comm_state_cache.get(vehicle_id)
        if cached is not None:
            return cached
        snapshot = self._vehicle_step_snapshot.get(vehicle_id)
        if snapshot is not None:
            state = {
                "entity_id": str(snapshot["entity_id"]),
                "position": tuple(snapshot["position"]),
                "velocity": tuple(snapshot["velocity"]),
                "heading": float(snapshot["heading"]),
            }
            self._vehicle_comm_state_cache[vehicle_id] = state
            return state
        x, y = traci.vehicle.getPosition(vehicle_id)
        speed = traci.vehicle.getSpeed(vehicle_id)
        angle_deg = float(traci.vehicle.getAngle(vehicle_id))
        lane_index = float(traci.vehicle.getLaneIndex(vehicle_id))
        z_pos = 1.5 + 0.1 * lane_index
        heading = 0.0 if abs(angle_deg) < 1e-6 else angle_deg
        state = {
            "entity_id": str(vehicle_id),
            "position": (float(x), float(y), float(z_pos)),
            "velocity": (float(speed), 0.0, 0.0),
            "heading": float(heading),
        }
        self._vehicle_comm_state_cache[vehicle_id] = state
        return state

    def _normalize_acceleration(self, acceleration: float) -> float:
        denom = float(self.norm_cfg["a_max"] - self.norm_cfg["a_min"])
        return float(np.clip((acceleration - self.norm_cfg["a_min"]) / max(denom, 1e-6), 0.0, 1.0))

    def _denormalize_acceleration(self, normalized_acceleration: float) -> float:
        return float(
            normalized_acceleration * (self.norm_cfg["a_max"] - self.norm_cfg["a_min"]) + self.norm_cfg["a_min"]
        )

    def _compute_baseline_reward(self, gap: float, acceleration: float, collision: bool) -> float:
        d_safe = float(self.reward_cfg["d_safe_min"])
        r_safe = 1.0 if gap >= d_safe else (gap / d_safe) - 1.0
        r_smooth = 1.0 - min(abs(acceleration) / 8.0, 1.0)
        r_collision = 1.0 if collision else 0.0
        return float(
            self.reward_cfg["w_safe"] * r_safe
            + self.reward_cfg["w_smooth"] * r_smooth
            - self.reward_cfg["w_collision"] * r_collision
        )

    def _empty_agent_context(self) -> dict:
        return {
            "position": np.zeros(3, dtype=np.float32),
            "speed": 0.0,
            "acceleration": 0.0,
            "gap": float(self.norm_cfg["d_max"]),
            "metrics": {"snr": 0.0, "delay": 0.0, "packet_success": 0.0, "doppler": 0.0, "latency_ms": 0.0},
            "base_obs": np.zeros(5, dtype=np.float32),
            "hazard_score": 0.0,
        }

    def _empty_lane_context(self) -> dict:
        return {
            "front_id": None,
            "rear_id": None,
            "front_type": "",
            "rear_type": "",
            "front_lane_index": "",
            "rear_lane_index": "",
            "front_x": "",
            "front_y": "",
            "rear_x": "",
            "rear_y": "",
            "front_speed": "",
            "rear_speed": "",
            "front_gap_m": float(self.norm_cfg["d_max"]),
            "rear_gap_m": float(self.norm_cfg["d_max"]),
            "front_rel_speed_ms": 0.0,
            "rear_rel_speed_ms": 0.0,
            "front_ttc_s": float("inf"),
            "rear_ttc_s": float("inf"),
        }

    def _empty_flagship_context(self) -> dict:
        return {
            "x": 0.0,
            "y": 0.0,
            "speed": 0.0,
            "acceleration": 0.0,
            "lane_index": 0,
            "lane_id": "",
            "route_id": "",
            "length": 0.0,
            "left_lane_exists": False,
            "right_lane_exists": True,
            "same_lane": self._empty_lane_context(),
            "left_lane": self._empty_lane_context(),
            "right_lane": self._empty_lane_context(),
            "occupancy_left": 0.0,
            "occupancy_current": 0.0,
            "occupancy_right": 0.0,
            "primary_sender_id": None,
            "two_hop_upstream_id": None,
            "two_hop_brake_wave": 0.0,
            "primary_metrics": {
                "packet_age": float(self.flagship_packet_age_cap_ms),
                "packet_age_raw_ms": float(self.flagship_packet_age_cap_ms),
                "delay": float(self.channel.max_delay_ms),
                "network_delay_ms": float(self.channel.max_delay_ms),
                "processing_delay_ms": 0.0,
                "snr": 0.0,
                "packet_success": 0.0,
                "packet_quality": 0.0,
                "doppler": 0.0,
                "latency_ms": 0.0,
            },
            "channel_confidence": 0.0,
            "hazard_summary": {
                "rear_end_risk_label": 0.0,
                "lane_change_risk_label": 0.0,
                "rear_critical": 0.0,
                "lane_critical": 0.0,
                "critical_event": 0.0,
                "dominant_hazard_type": "status",
            },
            "position": np.zeros(3, dtype=np.float32),
        }

    def _empty_agent_info(self) -> dict:
        return {
            "snr": 0.0,
            "delay": 0.0,
            "packet_success": 0.0,
            "doppler": 0.0,
            "gap": float(self.norm_cfg["d_max"]),
            "collision": False,
            "hazard_score": 0.0,
            "channel_latency_ms": 0.0,
        }

    def _empty_flagship_info(self) -> dict:
        return {
            "snr": 0.0,
            "delay": 0.0,
            "network_delay_ms": 0.0,
            "processing_delay_ms": 0.0,
            "packet_success": 0.0,
            "doppler": 0.0,
            "gap": float(self.norm_cfg["d_max"]),
            "collision": False,
            "hazard_score": 0.0,
            "channel_latency_ms": 0.0,
            "packet_age_ms": float(self.flagship_packet_age_cap_ms),
            "channel_confidence": 0.0,
            "two_hop_brake_wave": 0.0,
            "comm_action": 0,
            "illegal_lane_change_attempt": 0.0,
            "masked_lane_change": 0.0,
            "legality_mask_applied": 0.0,
            "legality_reasons": {},
            "invalid_maneuver_flag": 0.0,
            "shield_intervened": 0.0,
            "shield_override_magnitude": 0.0,
            "shield_longitudinal_override_magnitude_ms2": 0.0,
            "shield_lateral_override_flag": 0.0,
            "shield_reason_codes": {},
            "shield_save_candidate": 0.0,
            "prevented_collision_proxy": 0.0,
            "target_lane_ttc_front": float("inf"),
            "target_lane_ttc_rear": float("inf"),
            "post_shield_ttc": float("inf"),
            "post_shield_ttc_capped": float(self.flagship_ttc_cap_s),
            "observed_min_ttc_raw_s": float("inf"),
            "observed_min_ttc_capped_s": float(self.flagship_ttc_cap_s),
            "near_collision": 0.0,
            "ttc_violation": 0.0,
            "unsafe_merge": 0.0,
            "useful_comm": 0.0,
            "false_comm": 0.0,
            "missed_critical_comm": 0.0,
            "emergency_broadcast_hit": 0.0,
            "bandwidth_bytes": 0.0,
            "semantic_packet": self._legacy_semantic_packet(0),
            "rear_end_risk_label": 0.0,
            "lane_change_risk_label": 0.0,
            "valid_send_target": 0.0,
            "proposed_send": 0,
            "effective_send": 0,
            "candidate_dominant_hazard": "status",
            "candidate_valid_receiver_count": 0,
            "candidate_selected_receiver": None,
            "candidate_failure_reason": "none",
        }
