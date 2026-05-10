"""Channel models for DRL-CCA.

Baseline behavior remains available through ``SionnaV2VChannel`` which keeps the
legacy scalar ``q_t`` interface used by the DDQN path. The new ``V2VChannel``
implements the v2 interface and supports:

* ``mode="rician"``: pure NumPy fast fading, no TensorFlow dependency
* ``mode="rt"``: Sionna RT ``PathSolver`` using ``paths.cir(out_type="torch")``

The RT path is optional and only used when explicitly enabled in config.
"""

from __future__ import annotations

import importlib
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)


def _sigmoid(x: float) -> float:
    x = float(np.clip(x, -50.0, 50.0))
    return float(1.0 / (1.0 + np.exp(-x)))


def _as_tuple(values: Any, precision: int = 3) -> Tuple[float, ...]:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return tuple(round(float(v), precision) for v in arr.tolist())


def _safe_mean(value: Any) -> float:
    if value is None:
        return 0.0
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    value = np.asarray(value)
    if value.size == 0:
        return 0.0
    return float(np.mean(value))


@dataclass(frozen=True)
class SolverConfig:
    max_depth: int
    max_num_paths_per_src: int
    samples_per_src: int
    synthetic_array: bool
    los: bool
    specular_reflection: bool
    diffuse_reflection: bool
    refraction: bool
    diffraction: bool
    edge_diffraction: bool
    diffraction_lit_region: bool
    seed: int

    def as_key(self) -> Tuple[Any, ...]:
        return (
            self.max_depth,
            self.max_num_paths_per_src,
            self.samples_per_src,
            self.synthetic_array,
            self.los,
            self.specular_reflection,
            self.diffuse_reflection,
            self.refraction,
            self.diffraction,
            self.edge_diffraction,
            self.diffraction_lit_region,
            self.seed,
        )


class RicianFadingModel:
    """Pure NumPy Rician fading."""

    def __init__(self, k_factor: float = 5.0, seed: int = 42) -> None:
        self.k_factor = float(k_factor)
        self._base_seed = int(seed)
        self._rng = np.random.default_rng(self._base_seed)

    def reset(self, seed: Optional[int] = None) -> None:
        self._rng = np.random.default_rng(self._base_seed if seed is None else int(seed))

    def sample_gain(self, size: int = 1) -> np.ndarray:
        k = self.k_factor
        los = math.sqrt(k / (k + 1.0))
        scatter_scale = math.sqrt(1.0 / (2.0 * (k + 1.0)))
        scatter = scatter_scale * (
            self._rng.standard_normal(size=size) + 1j * self._rng.standard_normal(size=size)
        )
        return np.abs(los + scatter)


class V2VChannel:
    """Opt-in v2 channel abstraction."""

    SPEED_OF_LIGHT = 3.0e8
    BOLTZMANN_DB = -228.6
    TEMPERATURE_K = 290.0
    BANDWIDTH_HZ = 10e6
    MIN_DISTANCE_M = 1.0

    def __init__(self, config: dict, regime: Optional[str] = None, mode: Optional[str] = None) -> None:
        self.config = config
        self.channel_cfg = config.get("channel", {})
        self.regime = regime or config.get("regime", "baseline")
        self.mode = str(mode or self.channel_cfg.get("mode", "rician")).lower()
        self.seed = int(config.get("seed", 42))
        self.frequency_hz = float(self.channel_cfg.get("frequency_ghz", 5.9)) * 1e9
        self.tx_power_dbm = float(self.channel_cfg.get("tx_power_dbm", 23.0))
        self.antenna_gain_dbi = float(self.channel_cfg.get("antenna_gain_dbi", 3.0))
        self.noise_figure_db = float(self.channel_cfg.get("noise_figure_db", 9.0))
        self.latency_ms = list(self.channel_cfg.get("latency_ms", [0.0, 0.0]))
        self.processing_delay_ms = self._parse_delay_range(
            self.channel_cfg.get("processing_delay_ms", [0.0, 0.0])
        )
        self.packet_loss_prob = list(self.channel_cfg.get("packet_loss_prob", [0.0, 0.0]))
        self.snr_ref_db = float(self.channel_cfg.get("snr_ref_db", 10.0))
        self.snr_scale_db = float(self.channel_cfg.get("snr_scale_db", 5.0))
        self.max_delay_ms = float(self.channel_cfg.get("max_delay_ms", 100.0))
        self.rt_scene_name = str(self.channel_cfg.get("rt_scene", "simple_street_canyon_with_cars"))
        self.rt_update_interval = max(1, int(self.channel_cfg.get("rt_update_interval", 5)))
        self.skip_rt_recompute_on_latency = bool(
            self.channel_cfg.get("skip_rt_recompute_on_latency", True)
        )
        self.cache_round_position = int(self.channel_cfg.get("cache_round_position", 2))
        self.cache_round_heading = int(self.channel_cfg.get("cache_round_heading", 1))
        self._rng = np.random.default_rng(self.seed)
        self._rician = RicianFadingModel(
            k_factor=float(self.channel_cfg.get("rician_k_factor", 5.0)),
            seed=self.seed,
        )
        self._last_metrics: Dict[str, float] = {
            "snr": 0.0,
            "delay": 0.0,
            "network_delay_ms": 0.0,
            "processing_delay_ms": 0.0,
            "packet_success": 0.0,
            "doppler": 0.0,
            "latency_ms": 0.0,
        }
        self._rt_cache: dict[Tuple[Any, ...], Dict[str, float]] = {}
        self._rt_pair_cache: dict[Tuple[str, str], Dict[str, float]] = {}
        self._env_step_counter = 0
        self._skip_next_rt = False
        self._rt = None
        self._scene = None
        self._solver = None
        self._mi = None
        self._tx_device = None
        self._rx_device = None
        self._solver_cfg = self._build_solver_config()
        if self.mode == "rt":
            self._setup_rt()

    def _build_solver_config(self) -> SolverConfig:
        solver_cfg = self.channel_cfg.get("solver", {})
        return SolverConfig(
            max_depth=int(solver_cfg.get("max_depth", 2)),
            max_num_paths_per_src=int(solver_cfg.get("max_num_paths_per_src", 100000)),
            samples_per_src=int(solver_cfg.get("samples_per_src", 100000)),
            synthetic_array=bool(solver_cfg.get("synthetic_array", True)),
            los=bool(solver_cfg.get("los", True)),
            specular_reflection=bool(solver_cfg.get("specular_reflection", True)),
            diffuse_reflection=bool(solver_cfg.get("diffuse_reflection", False)),
            refraction=bool(solver_cfg.get("refraction", False)),
            diffraction=bool(solver_cfg.get("diffraction", False)),
            edge_diffraction=bool(solver_cfg.get("edge_diffraction", False)),
            diffraction_lit_region=bool(solver_cfg.get("diffraction_lit_region", True)),
            seed=int(solver_cfg.get("seed", self.seed)),
        )

    def _setup_rt(self) -> None:
        try:
            self._configure_wsl_optix_env()
            self._rt = importlib.import_module("sionna.rt")
            self._mi = importlib.import_module("mitsuba")
            self._scene = self._load_integrated_scene(self.rt_scene_name)
            self._solver = self._rt.PathSolver()
            self._configure_scene_arrays()
            self._tx_device = self._rt.Transmitter(name="drl_tx", position=[0.0, 0.0, 1.5])
            self._rx_device = self._rt.Receiver(name="drl_rx", position=[1.0, 0.0, 1.5])
            self._scene.add(self._tx_device)
            self._scene.add(self._rx_device)
            logger.info("Initialized RT channel with scene '%s'", self.rt_scene_name)
        except Exception as exc:
            raise RuntimeError(
                "channel.mode=rt requires an RT-capable Sionna installation "
                "with mitsuba and PathSolver support."
            ) from exc

    def _configure_wsl_optix_env(self) -> None:
        wsl_lib = "/usr/lib/wsl/lib"
        optix_candidates = (
            os.path.join(wsl_lib, "libnvoptix.so.1"),
            os.path.join(wsl_lib, "libnvoptix_loader.so.1"),
        )
        if os.path.isdir(wsl_lib):
            ld_library_path = os.environ.get("LD_LIBRARY_PATH", "")
            path_entries = [entry for entry in ld_library_path.split(":") if entry]
            if wsl_lib not in path_entries:
                os.environ["LD_LIBRARY_PATH"] = ":".join([wsl_lib, *path_entries]) if path_entries else wsl_lib

            if "DRJIT_LIBOPTIX_PATH" not in os.environ:
                for candidate in optix_candidates:
                    if os.path.exists(candidate):
                        os.environ["DRJIT_LIBOPTIX_PATH"] = candidate
                        break

    def _load_integrated_scene(self, scene_name: str):
        try:
            scene_root = getattr(self._rt, "scene")
            scene_asset = getattr(scene_root, scene_name)
            return self._rt.load_scene(scene_asset)
        except Exception:
            return self._rt.load_scene(scene_name)

    def _configure_scene_arrays(self) -> None:
        if self._scene is None:
            return
        plan_array = getattr(self._rt, "PlanarArray")
        self._scene.tx_array = plan_array(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="tr38901",
            polarization="V",
        )
        self._scene.rx_array = plan_array(
            num_rows=1,
            num_cols=1,
            vertical_spacing=0.5,
            horizontal_spacing=0.5,
            pattern="dipole",
            polarization="V",
        )

    def reset(self, regime: Optional[str] = None) -> None:
        if regime is not None:
            self.regime = regime
        self._rng = np.random.default_rng(self.seed)
        self._rician.reset(self.seed)
        self._rt_cache.clear()
        self._rt_pair_cache.clear()
        self._env_step_counter = 0
        self._skip_next_rt = False

    def get_regime_stats(self) -> dict:
        return {
            "regime": self.regime,
            "packet_loss_prob": list(self.packet_loss_prob),
            "latency_ms": list(self.latency_ms),
            "mode": self.mode,
        }

    def compute_quality(self, tx: dict, rx: dict) -> dict:
        start = time.perf_counter()
        if self.mode == "rt":
            metrics = self._compute_rt(tx, rx)
        else:
            metrics = self._compute_rician(tx, rx)
        metrics["latency_ms"] = (time.perf_counter() - start) * 1000.0
        self._last_metrics = metrics
        return metrics

    def _compute_rician(self, tx: dict, rx: dict) -> Dict[str, float]:
        distance = max(self._distance(tx, rx), self.MIN_DISTANCE_M)
        rel_speed = float(np.linalg.norm(np.asarray(tx["velocity"]) - np.asarray(rx["velocity"])))
        sampled_delay_ms = self._sample_latency_ms()
        processing_delay_ms = self._sample_processing_delay_ms()
        sampled_p_loss = self._sample_packet_loss()
        path_loss_db = self._path_loss_db(distance)
        fading_gain = float(np.mean(self._rician.sample_gain(size=8)))
        fading_db = 20.0 * math.log10(max(fading_gain, 1e-6))
        snr_db = self._received_snr_db(path_loss_db - fading_db)
        propagation_delay_ms = (distance / self.SPEED_OF_LIGHT) * 1000.0
        network_delay_ms = sampled_delay_ms + propagation_delay_ms
        delay_ms = network_delay_ms + processing_delay_ms
        doppler_hz = (rel_speed / self.SPEED_OF_LIGHT) * self.frequency_hz
        packet_success = _sigmoid((snr_db - self.snr_ref_db) / max(self.snr_scale_db, 1e-6))
        if delay_ms > self.max_delay_ms:
            packet_success = 0.0
        packet_success *= (1.0 - sampled_p_loss)
        return {
            "snr": float(snr_db),
            "delay": float(delay_ms),
            "network_delay_ms": float(network_delay_ms),
            "processing_delay_ms": float(processing_delay_ms),
            "packet_success": float(np.clip(packet_success, 0.0, 1.0)),
            "doppler": float(max(doppler_hz, 0.0)),
        }

    def _compute_rt(self, tx: dict, rx: dict) -> Dict[str, float]:
        if self._skip_next_rt:
            self._skip_next_rt = False
            return dict(self._last_metrics)

        pair_key = (
            str(tx.get("entity_id", "tx")),
            str(rx.get("entity_id", "rx")),
        )
        cache_key = self._rt_cache_key(tx, rx)
        eligible_refresh = self._env_step_counter % self.rt_update_interval == 0
        if not eligible_refresh and pair_key in self._rt_pair_cache:
            return dict(self._rt_pair_cache[pair_key])

        if cache_key in self._rt_cache:
            return dict(self._rt_cache[cache_key])

        try:
            self._set_device_pose(self._tx_device, tx)
            self._set_device_pose(self._rx_device, rx)
            self._tx_device.look_at(self._rx_device)
            self._rx_device.look_at(self._tx_device)
            paths = self._solver(
                self._scene,
                max_depth=self._solver_cfg.max_depth,
                max_num_paths_per_src=self._solver_cfg.max_num_paths_per_src,
                samples_per_src=self._solver_cfg.samples_per_src,
                synthetic_array=self._solver_cfg.synthetic_array,
                los=self._solver_cfg.los,
                specular_reflection=self._solver_cfg.specular_reflection,
                diffuse_reflection=self._solver_cfg.diffuse_reflection,
                refraction=self._solver_cfg.refraction,
                diffraction=self._solver_cfg.diffraction,
                edge_diffraction=self._solver_cfg.edge_diffraction,
                diffraction_lit_region=self._solver_cfg.diffraction_lit_region,
                seed=self._solver_cfg.seed,
            )
            a, tau = paths.cir(num_time_steps=1, out_type="torch")
            coeff_power = torch.abs(a) ** 2
            total_power = float(torch.sum(coeff_power).item())
            delay_s = float(
                (
                    torch.sum(coeff_power * tau) / torch.sum(coeff_power).clamp_min(1e-12)
                ).item()
            )
            doppler = _safe_mean(getattr(paths, "doppler", 0.0))
            snr_db = self._received_snr_db(-10.0 * math.log10(max(total_power, 1e-12)))
            packet_success = _sigmoid((snr_db - self.snr_ref_db) / max(self.snr_scale_db, 1e-6))
            propagation_delay_ms = delay_s * 1000.0
            processing_delay_ms = self._sample_processing_delay_ms()
            delay_ms = propagation_delay_ms + processing_delay_ms
            if delay_ms > self.max_delay_ms:
                packet_success = 0.0
            packet_success *= (1.0 - self._sample_packet_loss())
            metrics = {
                "snr": float(snr_db),
                "delay": float(delay_ms),
                "network_delay_ms": float(propagation_delay_ms),
                "processing_delay_ms": float(processing_delay_ms),
                "packet_success": float(np.clip(packet_success, 0.0, 1.0)),
                "doppler": float(abs(doppler)),
            }
            self._rt_cache[cache_key] = metrics
            self._rt_pair_cache[pair_key] = metrics
            return metrics
        except Exception as exc:
            logger.warning("RT channel solve failed, falling back to cached/rician path: %s", exc)
            if cache_key in self._rt_cache:
                return dict(self._rt_cache[cache_key])
            if pair_key in self._rt_pair_cache:
                return dict(self._rt_pair_cache[pair_key])
            return self._compute_rician(tx, rx)

    def notify_step_latency(self, step_time_ms: float) -> None:
        self._env_step_counter += 1
        if step_time_ms > 80.0:
            logger.warning("Step latency exceeded budget: %.2f ms", step_time_ms)
            if self.mode == "rt" and self.skip_rt_recompute_on_latency:
                self._skip_next_rt = True

    def _rt_cache_key(self, tx: dict, rx: dict) -> Tuple[Any, ...]:
        return (
            _as_tuple(tx.get("position", (0.0, 0.0, 0.0)), self.cache_round_position),
            _as_tuple(rx.get("position", (0.0, 0.0, 0.0)), self.cache_round_position),
            round(float(tx.get("heading", 0.0)), self.cache_round_heading),
            round(float(rx.get("heading", 0.0)), self.cache_round_heading),
            self._solver_cfg.as_key(),
        )

    def _set_device_pose(self, device: Any, state: dict) -> None:
        if device is None:
            return
        position = [float(v) for v in state.get("position", (0.0, 0.0, 1.5))]
        heading = float(state.get("heading", 0.0))
        device.position = position
        device.orientation = [0.0, 0.0, math.radians(heading)]
        if hasattr(device, "velocity"):
            device.velocity = [float(v) for v in state.get("velocity", (0.0, 0.0, 0.0))]

    def _distance(self, tx: dict, rx: dict) -> float:
        tx_pos = np.asarray(tx.get("position", (0.0, 0.0, 0.0)), dtype=np.float32)
        rx_pos = np.asarray(rx.get("position", (0.0, 0.0, 0.0)), dtype=np.float32)
        return float(np.linalg.norm(tx_pos - rx_pos))

    def _sample_latency_ms(self) -> float:
        lo, hi = self.latency_ms
        return float(self._rng.uniform(lo, hi) if hi > lo else lo)

    def _sample_processing_delay_ms(self) -> float:
        lo, hi = self.processing_delay_ms
        return float(self._rng.uniform(lo, hi) if hi > lo else lo)

    def _sample_packet_loss(self) -> float:
        lo, hi = self.packet_loss_prob
        return float(self._rng.uniform(lo, hi) if hi > lo else lo)

    def _parse_delay_range(self, value: Any) -> list[float]:
        if isinstance(value, (int, float)):
            scalar = float(value)
            return [scalar, scalar]
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return [float(value[0]), float(value[1])]
        return [0.0, 0.0]

    def _path_loss_db(self, distance_m: float) -> float:
        return 20.0 * math.log10(distance_m) + 20.0 * math.log10(self.frequency_hz) - 147.55

    def _thermal_noise_dbm(self) -> float:
        thermal_noise_dbw = (
            self.BOLTZMANN_DB
            + 10.0 * math.log10(self.TEMPERATURE_K)
            + 10.0 * math.log10(self.BANDWIDTH_HZ)
        )
        return thermal_noise_dbw + 30.0

    def _received_snr_db(self, path_loss_db: float) -> float:
        return (
            self.tx_power_dbm
            + self.antenna_gain_dbi
            - path_loss_db
            - self.noise_figure_db
            - self._thermal_noise_dbm()
        )


class SionnaV2VChannel(V2VChannel):
    """Backward-compatible channel wrapper for the DDQN baseline."""

    def __init__(self, config: dict, regime: str) -> None:
        super().__init__(config=config, regime=regime, mode=config.get("channel", {}).get("mode", "rician"))

    def compute_quality(self, *args, **kwargs):  # type: ignore[override]
        if len(args) == 3 and not kwargs:
            d_v2v, v_ego, v_leader = args
            tx = {
                "position": (0.0, 0.0, 1.5),
                "velocity": (float(v_leader), 0.0, 0.0),
                "heading": 0.0,
            }
            rx = {
                "position": (float(d_v2v), 0.0, 1.5),
                "velocity": (float(v_ego), 0.0, 0.0),
                "heading": 0.0,
            }
            return super().compute_quality(tx=tx, rx=rx)["packet_success"]
        if "tx" in kwargs and "rx" in kwargs:
            return super().compute_quality(kwargs["tx"], kwargs["rx"])
        if len(args) == 2 and isinstance(args[0], dict):
            return super().compute_quality(args[0], args[1])
        raise TypeError("Unsupported compute_quality signature")


if __name__ == "__main__":
    import yaml
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    config_path = Path(__file__).resolve().parent.parent / "configs" / "baseline.yaml"
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    channel = V2VChannel(cfg, regime="baseline", mode=cfg["channel"].get("mode", "rician"))
    tx = {"position": (0.0, 0.0, 1.5), "velocity": (27.8, 0.0, 0.0), "heading": 0.0}
    rx = {"position": (50.0, 0.0, 1.5), "velocity": (26.0, 0.0, 0.0), "heading": 0.0}
    print(channel.compute_quality(tx, rx))
