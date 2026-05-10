"""Targeted blackout_burst_loss event-timing trace diagnostic.

This script is intentionally narrow: it runs only blackout_burst_loss,
difficulty 4, the required comparator/CHIRP methods, and seeds 45/46 with
optional seed 47 control. It writes diagnostic trace artifacts only and does
not modify CHIRP, benchmark parameters, metrics, thresholds, confirmatory
artifacts, or the hardened confirmatory manifest.
"""

from __future__ import annotations

import argparse
import math
import re
import shlex
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from experiment_lib import (
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_GAUNTLET_LABEL,
        HARDENED_RESULTS_DIR,
        METHOD_SPECS,
        ROOT,
        STANDARD_REGIME_OVERRIDES,
        WSL_EXPERIMENTS,
        WSL_REPO,
        get_base_config,
        get_method_overrides,
        is_training_method,
    )
    from run_experiment_matrix import shell_join, sync_code_to_wsl, wsl_run
except ModuleNotFoundError:
    from scripts.experiment_lib import (
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_GAUNTLET_LABEL,
        HARDENED_RESULTS_DIR,
        METHOD_SPECS,
        ROOT,
        STANDARD_REGIME_OVERRIDES,
        WSL_EXPERIMENTS,
        WSL_REPO,
        get_base_config,
        get_method_overrides,
        is_training_method,
    )
    from scripts.run_experiment_matrix import shell_join, sync_code_to_wsl, wsl_run


FAMILY = "blackout_burst_loss"
DIFFICULTY = 4
REGIME = "realistic"
REQUIRED_METHODS = (
    "no_agent",
    "heuristic_aeb_ttc",
    "chirp_safegraph_full",
    "chirp_safegraph_no_shield",
)
REQUIRED_SEEDS = (45, 46)
CONTROL_SEED = 47
EPISODE_BUDGET = 30

DIAGNOSTIC_DIR = (
    HARDENED_CONFIRMATORY_DIR
    / "diagnostics"
    / "blackout_event_timing_trace"
)
CALIBRATION_TRACE_DIR = (
    HARDENED_CONFIRMATORY_DIR
    / "diagnostics"
    / "blackout_calibration_trace"
    / "no_agent"
    / "seed_45"
)
EVENT_TRACE_CSV = HARDENED_RESULTS_DIR / "blackout_burst_loss_event_timing_trace.csv"
EVENT_REVIEW_MD = HARDENED_RESULTS_DIR / "blackout_burst_loss_event_timing_review.md"
RUN_STATUS_CSV = HARDENED_RESULTS_DIR / "blackout_burst_loss_trace_run_status.csv"
CALIBRATION_SUMMARY_CSV = CALIBRATION_TRACE_DIR / "blackout_calibration_trace_summary.csv"
CALIBRATION_DIAGNOSIS_MD = CALIBRATION_TRACE_DIR / "blackout_calibration_trace_diagnosis.md"

EVENT_COLUMNS = [
    "family",
    "difficulty",
    "seed",
    "method",
    "episode_index",
    "vehicle_id",
    "first_primary_event_time",
    "first_collision_time",
    "first_near_collision_time",
    "min_ttc",
    "min_ttc_time",
    "blackout_start",
    "blackout_end",
    "brake_event_time",
    "blackout_active_at_min_ttc",
    "brake_active_at_min_ttc",
    "blackout_active_at_first_primary",
    "brake_active_at_first_primary",
    "brake_blackout_overlap_at_min_ttc",
    "brake_blackout_overlap_at_first_primary",
    "useful_comm_rate",
    "missed_critical_comm_rate",
    "false_comm_rate",
    "shield_intervention_before_primary",
    "raw_post_action_mismatch_before_primary",
    "likely_mechanism",
    "confidence",
    "evidence_summary",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _float(value: object, default: float = math.nan) -> float:
    try:
        text = str(value).strip()
        if not text:
            return default
        if text.lower() == "inf":
            return math.inf
        if text.lower() == "-inf":
            return -math.inf
        return float(text)
    except (TypeError, ValueError):
        return default


def _fmt(value: object, digits: int = 3) -> str:
    number = _float(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def _fmt6(value: object) -> str:
    number = _float(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.6f}"


def _bool(value: object) -> bool:
    return str(value).strip().lower() in {"1", "1.0", "true", "yes"}


def _yes_no(value: bool | object) -> str:
    return "yes" if bool(value) else "no"


def _numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([math.nan] * len(frame), index=frame.index)
    return frame[column].map(_float)


def _bool_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([False] * len(frame), index=frame.index)
    return frame[column].map(_bool)


def _first_event_row(frame: pd.DataFrame, column: str) -> pd.Series | None:
    mask = _numeric_series(frame, column).fillna(0.0) > 0.0
    rows = frame[mask].sort_values(["episode_index", "sim_time", "vehicle_id"], kind="stable")
    if rows.empty:
        return None
    return rows.iloc[0]


def _has_primary(frame: pd.DataFrame) -> bool:
    primary = _numeric_series(frame, "primary_safety_event").fillna(0.0)
    collision = _numeric_series(frame, "collision_event").fillna(0.0)
    near = _numeric_series(frame, "near_collision_event").fillna(0.0)
    return bool(((primary > 0.0) | (collision > 0.0) | (near > 0.0)).any())


def _first_min_ttc_row(frame: pd.DataFrame) -> pd.Series | None:
    source = frame.copy()
    source["ttc_numeric"] = _numeric_series(source, "ttc")
    source["min_ttc_so_far_numeric"] = _numeric_series(source, "min_ttc_so_far")
    source["trace_min_ttc_numeric"] = source[["ttc_numeric", "min_ttc_so_far_numeric"]].min(axis=1, skipna=True)
    finite = source[source["trace_min_ttc_numeric"].map(math.isfinite)].copy()
    if finite.empty:
        return None
    min_value = finite["trace_min_ttc_numeric"].min()
    rows = finite[finite["trace_min_ttc_numeric"] == min_value].sort_values(
        ["episode_index", "sim_time", "vehicle_id"],
        kind="stable",
    )
    if rows.empty:
        return None
    return rows.iloc[0]


def _rate_from_metrics(metrics: pd.DataFrame, column: str) -> float:
    if metrics.empty or column not in metrics.columns:
        return 0.0
    values = pd.to_numeric(metrics[column], errors="coerce").dropna()
    if values.empty:
        return 0.0
    return float(values.mean())


def read_metric_rates(metrics_path: Path) -> dict[str, float]:
    if not metrics_path.exists():
        return {"useful_comm_rate": 0.0, "missed_critical_comm_rate": 0.0, "false_comm_rate": 0.0}
    metrics = pd.read_csv(metrics_path)
    return {
        "useful_comm_rate": _rate_from_metrics(metrics, "Useful_Comm_Rate"),
        "missed_critical_comm_rate": _rate_from_metrics(metrics, "Missed_Critical_Comm_Rate"),
        "false_comm_rate": _rate_from_metrics(metrics, "False_Comm_Rate"),
    }


def _raw_post_mismatch_before(frame: pd.DataFrame, primary_row: pd.Series | None) -> bool:
    if primary_row is None:
        return False
    episode = int(_float(primary_row.get("episode_index"), -1))
    time = _float(primary_row.get("sim_time"), math.inf)
    before = frame[
        (_numeric_series(frame, "episode_index").fillna(-1).astype(int) == episode)
        & (_numeric_series(frame, "sim_time") <= time)
    ]
    if before.empty or "raw_action" not in before.columns or "post_shield_action" not in before.columns:
        return False
    return bool((before["raw_action"].astype(str) != before["post_shield_action"].astype(str)).any())


def _shield_before(frame: pd.DataFrame, primary_row: pd.Series | None) -> bool:
    if primary_row is None:
        return False
    episode = int(_float(primary_row.get("episode_index"), -1))
    time = _float(primary_row.get("sim_time"), math.inf)
    before = frame[
        (_numeric_series(frame, "episode_index").fillna(-1).astype(int) == episode)
        & (_numeric_series(frame, "sim_time") <= time)
    ]
    if before.empty:
        return False
    return bool((_numeric_series(before, "shield_action").fillna(0.0) > 0.0).any())


def _classify_row(
    *,
    method: str,
    primary_row: pd.Series | None,
    min_row: pd.Series | None,
    no_shield_same_seed_primary: bool,
    missed_critical_comm_rate: float,
    raw_post_mismatch: bool,
) -> tuple[str, str]:
    if primary_row is None:
        min_ttc = _float(min_row.get("trace_min_ttc_numeric", min_row.get("ttc")) if min_row is not None else math.nan)
        if math.isfinite(min_ttc) and min_ttc <= 2.0:
            return "near_boundary_no_primary_event", "medium"
        return "trace_insufficient", "low"

    event_blackout = _bool(primary_row.get("blackout_active"))
    event_brake = _bool(primary_row.get("brake_event_active"))
    min_ttc = _float(min_row.get("ttc") if min_row is not None else math.nan)

    if method.startswith("chirp_safegraph") and no_shield_same_seed_primary and (event_blackout or event_brake):
        return "geometry_timing_borderline", "medium_high"
    if raw_post_mismatch and method == "chirp_safegraph_full" and not no_shield_same_seed_primary:
        return "chirp_policy_specific_event", "medium"
    if event_blackout and event_brake:
        return "blackout_brake_overlap_primary_event", "medium"
    if not event_blackout and not event_brake and math.isfinite(min_ttc) and min_ttc <= 2.0:
        return "post_blackout_primary_event", "medium"
    if missed_critical_comm_rate > 0.5:
        return "communication_missed_critical", "medium"
    if method.startswith("chirp_safegraph") and no_shield_same_seed_primary:
        return "no_shield_recurrence_not_shield_only", "medium"
    return "mixed_or_uncertain", "low"


def summarize_method_seed_trace(
    trace: pd.DataFrame,
    *,
    family: str,
    difficulty: int,
    seed: int,
    method: str,
    no_shield_same_seed_primary: bool,
    useful_comm_rate: float,
    missed_critical_comm_rate: float,
    false_comm_rate: float,
) -> dict[str, str]:
    frame = trace.copy()
    if "episode_index" not in frame.columns:
        frame["episode_index"] = 1
    frame["sim_time"] = _numeric_series(frame, "sim_time")
    frame["episode_index"] = _numeric_series(frame, "episode_index").fillna(1).astype(int)

    primary_row = _first_event_row(frame, "primary_safety_event")
    if primary_row is None:
        primary_row = _first_event_row(frame, "collision_event")
    if primary_row is None:
        primary_row = _first_event_row(frame, "near_collision_event")
    collision_row = _first_event_row(frame, "collision_event")
    near_row = _first_event_row(frame, "near_collision_event")
    min_row = _first_min_ttc_row(frame)

    primary_context = primary_row if primary_row is not None else None
    min_context = min_row if min_row is not None else None
    event_episode = primary_context.get("episode_index") if primary_context is not None else ""
    event_vehicle = (
        str(primary_context.get("vehicle_id", ""))
        if primary_context is not None
        else str(min_context.get("vehicle_id", "")) if min_context is not None else ""
    )
    raw_mismatch = _raw_post_mismatch_before(frame, primary_context)
    shield_before = _shield_before(frame, primary_context)
    likely, confidence = _classify_row(
        method=method,
        primary_row=primary_context,
        min_row=min_context,
        no_shield_same_seed_primary=no_shield_same_seed_primary,
        missed_critical_comm_rate=missed_critical_comm_rate,
        raw_post_mismatch=raw_mismatch,
    )

    blackout_at_min = _bool(min_context.get("blackout_active")) if min_context is not None else False
    brake_at_min = _bool(min_context.get("brake_event_active")) if min_context is not None else False
    blackout_at_primary = _bool(primary_context.get("blackout_active")) if primary_context is not None else False
    brake_at_primary = _bool(primary_context.get("brake_event_active")) if primary_context is not None else False
    first_primary = _fmt(primary_context.get("sim_time")) if primary_context is not None else ""
    min_ttc = _fmt6(min_context.get("trace_min_ttc_numeric", min_context.get("ttc"))) if min_context is not None else ""
    min_ttc_time = _fmt(min_context.get("sim_time")) if min_context is not None else ""
    evidence = (
        f"primary_time={first_primary or 'none'}; min_ttc={min_ttc or 'not_logged'} at {min_ttc_time or 'not_logged'}; "
        f"blackout_at_event={_yes_no(blackout_at_primary) if primary_context is not None else 'not_applicable'}; "
        f"brake_at_event={_yes_no(brake_at_primary) if primary_context is not None else 'not_applicable'}; "
        f"no_shield_same_seed_primary={_yes_no(no_shield_same_seed_primary)}; "
        f"useful_comm_rate={useful_comm_rate:.6f}; missed_critical_comm_rate={missed_critical_comm_rate:.6f}; "
        f"false_comm_rate={false_comm_rate:.6f}; raw_post_mismatch_before_primary={_yes_no(raw_mismatch)}"
    )
    return {
        "family": family,
        "difficulty": str(difficulty),
        "seed": str(seed),
        "method": method,
        "episode_index": str(int(_float(event_episode))) if str(event_episode) != "" else "",
        "vehicle_id": event_vehicle,
        "first_primary_event_time": first_primary,
        "first_collision_time": _fmt(collision_row.get("sim_time")) if collision_row is not None else "",
        "first_near_collision_time": _fmt(near_row.get("sim_time")) if near_row is not None else "",
        "min_ttc": min_ttc,
        "min_ttc_time": min_ttc_time,
        "blackout_start": _fmt6(primary_context.get("blackout_start") if primary_context is not None else min_context.get("blackout_start") if min_context is not None else ""),
        "blackout_end": _fmt6(primary_context.get("blackout_end") if primary_context is not None else min_context.get("blackout_end") if min_context is not None else ""),
        "brake_event_time": _fmt6(primary_context.get("brake_event_time") if primary_context is not None else min_context.get("brake_event_time") if min_context is not None else ""),
        "blackout_active_at_min_ttc": _yes_no(blackout_at_min) if min_context is not None else "",
        "brake_active_at_min_ttc": _yes_no(brake_at_min) if min_context is not None else "",
        "blackout_active_at_first_primary": _yes_no(blackout_at_primary) if primary_context is not None else "",
        "brake_active_at_first_primary": _yes_no(brake_at_primary) if primary_context is not None else "",
        "brake_blackout_overlap_at_min_ttc": _yes_no(blackout_at_min and brake_at_min) if min_context is not None else "",
        "brake_blackout_overlap_at_first_primary": _yes_no(blackout_at_primary and brake_at_primary) if primary_context is not None else "",
        "useful_comm_rate": f"{useful_comm_rate:.6f}",
        "missed_critical_comm_rate": f"{missed_critical_comm_rate:.6f}",
        "false_comm_rate": f"{false_comm_rate:.6f}",
        "shield_intervention_before_primary": _yes_no(shield_before) if primary_context is not None else "",
        "raw_post_action_mismatch_before_primary": _yes_no(raw_mismatch) if primary_context is not None else "",
        "likely_mechanism": likely,
        "confidence": confidence,
        "evidence_summary": evidence,
    }


def classify_family(rows: Iterable[dict[str, str]]) -> str:
    row_list = list(rows)
    by_seed_method = {(str(row.get("seed", "")), str(row.get("method", ""))): row for row in row_list}
    required_reproduced = all(
        by_seed_method.get((str(seed), method), {}).get("first_primary_event_time", "") != ""
        for seed in REQUIRED_SEEDS
        for method in ("chirp_safegraph_full", "chirp_safegraph_no_shield")
    )
    if not required_reproduced:
        return "collect_more_trace"

    chirp_rows = [
        by_seed_method[(str(seed), method)]
        for seed in REQUIRED_SEEDS
        for method in ("chirp_safegraph_full", "chirp_safegraph_no_shield")
    ]
    if any(row.get("likely_mechanism") == "chirp_policy_specific_event" for row in chirp_rows):
        return "hold_blackout_due_to_chirp_specific_signal"
    if all(
        row.get("likely_mechanism") in {"geometry_timing_borderline", "blackout_brake_overlap_primary_event", "post_blackout_primary_event"}
        for row in chirp_rows
    ):
        return "repair_blackout_timing_gap_next"
    if any(row.get("likely_mechanism") == "trace_insufficient" for row in chirp_rows):
        return "collect_more_trace"
    return "not_a_priority"


def gate_decision(family_classification: str) -> str:
    mapping = {
        "repair_blackout_timing_gap_next": "benchmark-limited: repair blackout_burst_loss timing/gap next",
        "hold_blackout_due_to_chirp_specific_signal": "benchmark-limited: hold blackout_burst_loss due to CHIRP-specific signal",
        "collect_more_trace": "benchmark-limited: collect more trace before repair",
        "not_a_priority": "benchmark-limited: deprioritize blackout_burst_loss",
    }
    return mapping[family_classification]


def _run_id(method: str, seed: int) -> str:
    return (
        "diagnostic_blackout_event_timing_trace__gauntlet__blackout_burst_loss"
        f"__d4__{HARDENED_GAUNTLET_LABEL}__{method}__realistic__seed_{seed}"
    )


def _calibration_run_id(seed: int) -> str:
    return f"diagnostic_blackout_calibration_trace__gauntlet__blackout_burst_loss__d4__no_agent__realistic__seed_{seed}"


def _run_dir(method: str, seed: int) -> Path:
    return DIAGNOSTIC_DIR / "gauntlet" / FAMILY / "difficulty_4" / method / REGIME / f"seed_{seed}"


def cleanup_run_dir(run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    stale_paths = list(run_dir.glob("*.csv")) + [run_dir / "run.log"]
    for stale in stale_paths:
        try:
            stale.unlink()
        except FileNotFoundError:
            continue


def _build_trace_command(method: str, seed: int, run_id: str) -> str:
    override = STANDARD_REGIME_OVERRIDES[REGIME]
    parts = [
        "python",
        "train.py",
        "--config",
        get_base_config(method, REGIME),
        "--override",
        f"seed={seed}",
        "--override",
        f"regime={override['regime']}",
        "--override",
        f"channel.latency_ms={override['latency_ms']}",
        "--override",
        f"channel.packet_loss_prob={override['packet_loss_prob']}",
        "--override",
        "benchmark.suite=gauntlet",
        "--override",
        f"benchmark.family={FAMILY}",
        "--override",
        f"benchmark.difficulty={DIFFICULTY}",
        "--override",
        f"benchmark.gauntlet_label={HARDENED_GAUNTLET_LABEL}",
        "--override",
        "benchmark.evidence_role=diagnostic_event_timing_trace",
        "--override",
        "benchmark.trace.enabled=true",
        "--override",
        f"benchmark.trace.method={method}",
        "--override",
        f"training.log_dir=experiments/tmp_csv/{run_id}",
        "--override",
        f"training.checkpoint_dir=experiments/tmp_ckpt/{run_id}",
        "--override",
        "training.checkpoint_freq=999999",
    ]
    for override_item in get_method_overrides(method):
        parts.extend(["--override", override_item])
    if is_training_method(method):
        parts.extend(["--override", f"training.max_episodes={EPISODE_BUDGET}"])
    else:
        parts.extend(["--test-episodes", str(EPISODE_BUDGET)])
    return shell_join(parts)


def _build_calibration_trace_command(seed: int, run_id: str) -> str:
    override = STANDARD_REGIME_OVERRIDES[REGIME]
    parts = [
        "python",
        "train.py",
        "--config",
        get_base_config("no_agent", REGIME),
        "--override",
        f"seed={seed}",
        "--override",
        f"regime={override['regime']}",
        "--override",
        f"channel.latency_ms={override['latency_ms']}",
        "--override",
        f"channel.packet_loss_prob={override['packet_loss_prob']}",
        "--override",
        "benchmark.suite=gauntlet",
        "--override",
        f"benchmark.family={FAMILY}",
        "--override",
        f"benchmark.difficulty={DIFFICULTY}",
        "--override",
        f"benchmark.gauntlet_label={HARDENED_GAUNTLET_LABEL}",
        "--override",
        "benchmark.evidence_role=diagnostic_blackout_calibration_trace",
        "--override",
        "benchmark.trace.enabled=true",
        "--override",
        "benchmark.trace.method=no_agent",
        "--override",
        f"training.log_dir=experiments/tmp_csv/{run_id}",
        "--override",
        f"training.checkpoint_dir=experiments/tmp_ckpt/{run_id}",
        "--override",
        "training.checkpoint_freq=999999",
        "--test-episodes",
        "10",
    ]
    return shell_join(parts)


def _windows_path_from_wsl(wsl_path: str) -> Path:
    result = wsl_run(f"wslpath -w {shlex.quote(wsl_path)}", check=True, capture_output=True, cwd=WSL_REPO)
    return Path(result.stdout.strip())


def _copy_tmp_csvs(run_id: str, run_dir: Path) -> list[Path]:
    tmp_dir = f"{WSL_EXPERIMENTS}/tmp_csv/{run_id}"
    command = (
        "source .venv/bin/activate && python - <<'PY'\n"
        "from pathlib import Path\n"
        f"tmp_dir = Path({tmp_dir!r})\n"
        "for path in sorted(tmp_dir.glob('*.csv')):\n"
        "    print(path)\n"
        "PY"
    )
    result = wsl_run(command, check=False, capture_output=True, cwd=WSL_REPO)
    copied: list[Path] = []
    for path_text in [line.strip() for line in result.stdout.splitlines() if line.strip()]:
        source = _windows_path_from_wsl(path_text)
        destination = run_dir / ("metrics.csv" if not source.name.endswith("_trace.csv") else source.name)
        shutil.copy2(source, destination)
        copied.append(destination)
    return copied


def _copy_last_routes(run_dir: Path) -> None:
    try:
        source = _windows_path_from_wsl(f"{WSL_REPO}/temp_net/routes.rou.xml")
    except RuntimeError:
        source = ROOT / "temp_net" / "routes.rou.xml"
    if source.exists():
        shutil.copy2(source, run_dir / "last_routes.rou.xml")


def _clear_wsl_tmp(run_id: str) -> None:
    command = (
        f"rm -rf {shlex.quote(f'{WSL_EXPERIMENTS}/tmp_csv/{run_id}')} "
        f"{shlex.quote(f'{WSL_EXPERIMENTS}/tmp_ckpt/{run_id}')}"
    )
    wsl_run(command, check=False, capture_output=False, cwd=WSL_REPO)


def _run_one_trace(method: str, seed: int) -> dict[str, str]:
    run_id = _run_id(method, seed)
    run_dir = _run_dir(method, seed)
    cleanup_run_dir(run_dir)
    _clear_wsl_tmp(run_id)
    command = _build_trace_command(method, seed, run_id)
    full_command = f"set -euo pipefail; source .venv/bin/activate; export SUMO_HOME=/usr/share/sumo; {command}"
    result = wsl_run(full_command, check=False, capture_output=True, cwd=WSL_REPO)
    log_path = run_dir / "run.log"
    log_path.write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    copied = _copy_tmp_csvs(run_id, run_dir)
    scan = scan_log(log_path)
    trace_files = sorted(path for path in copied if path.name.endswith("_trace.csv"))
    return {
        "family": FAMILY,
        "difficulty": str(DIFFICULTY),
        "seed": str(seed),
        "method": method,
        "run_id": run_id,
        "status": "succeeded" if result.returncode == 0 and trace_files else "failed",
        "return_code": str(result.returncode),
        "run_dir": str(run_dir),
        "trace_file_count": str(len(trace_files)),
        "metrics_present": _yes_no((run_dir / "metrics.csv").exists()),
        **scan,
    }


def _run_calibration_trace(seed: int, skip_runs: bool) -> dict[str, str]:
    run_id = _calibration_run_id(seed)
    run_dir = CALIBRATION_TRACE_DIR
    if not skip_runs:
        cleanup_run_dir(run_dir)
        _clear_wsl_tmp(run_id)
        command = _build_calibration_trace_command(seed, run_id)
        full_command = f"set -euo pipefail; source .venv/bin/activate; export SUMO_HOME=/usr/share/sumo; {command}"
        result = wsl_run(full_command, check=False, capture_output=True, cwd=WSL_REPO)
        log_path = run_dir / "run.log"
        log_path.write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
        copied = _copy_tmp_csvs(run_id, run_dir)
        _copy_last_routes(run_dir)
        trace_files = sorted(path for path in copied if path.name.endswith("_trace.csv"))
        return {
            "family": FAMILY,
            "difficulty": str(DIFFICULTY),
            "seed": str(seed),
            "method": "no_agent",
            "run_id": run_id,
            "status": "succeeded" if result.returncode == 0 and trace_files else "failed",
            "return_code": str(result.returncode),
            "run_dir": str(run_dir),
            "trace_file_count": str(len(trace_files)),
            "metrics_present": _yes_no((run_dir / "metrics.csv").exists()),
            **scan_log(log_path),
        }

    trace_files = [
        path
        for path in run_dir.glob("*_trace.csv")
        if re.search(r"_seed_\d+_trace\.csv$", path.name)
    ]
    return {
        "family": FAMILY,
        "difficulty": str(DIFFICULTY),
        "seed": str(seed),
        "method": "no_agent",
        "run_id": run_id,
        "status": "succeeded" if trace_files else "failed",
        "return_code": "0" if trace_files else "",
        "run_dir": str(run_dir),
        "trace_file_count": str(len(trace_files)),
        "metrics_present": _yes_no((run_dir / "metrics.csv").exists()),
        **scan_log(run_dir / "run.log"),
    }


def _episode_seed_from_path(path: Path) -> int | None:
    match = re.search(r"_seed_(\d+)_trace\.csv$", path.name)
    if match:
        return int(match.group(1))
    return None


def read_trace_files(run_dir: Path, *, base_seed: int, method: str) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    raw_paths = [
        path
        for path in sorted(run_dir.glob("*_trace.csv"))
        if re.search(r"_seed_\d+_trace\.csv$", path.name)
    ]
    for order, path in enumerate(raw_paths, start=1):
        frame = pd.read_csv(path)
        episode_seed = _episode_seed_from_path(path)
        if episode_seed is None and "seed" in frame.columns and not frame.empty:
            episode_seed = int(_float(frame.iloc[0].get("seed"), base_seed + order))
        episode_index = max(int(episode_seed or base_seed + order) - int(base_seed), 1)
        for generated_column in ("source_trace", "base_seed", "episode_index", "episode_seed"):
            if generated_column in frame.columns:
                frame = frame.drop(columns=[generated_column])
        frame.insert(0, "source_trace", path.name)
        frame.insert(1, "base_seed", int(base_seed))
        frame.insert(2, "episode_index", episode_index)
        frame.insert(3, "episode_seed", int(episode_seed or base_seed + episode_index))
        frame["method"] = method
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(run_dir / "combined_trace.csv", index=False)
    return combined


def summarize_calibration_trace(trace: pd.DataFrame) -> list[dict[str, str]]:
    if trace.empty:
        return []
    frame = trace.copy()
    if "episode_seed" not in frame.columns:
        frame["episode_seed"] = frame.get("seed", 0)
    frame["sim_time"] = _numeric_series(frame, "sim_time")
    frame["episode_seed"] = _numeric_series(frame, "episode_seed").fillna(0).astype(int)
    rows: list[dict[str, str]] = []
    for episode_seed, episode in frame.groupby("episode_seed", sort=True):
        source = episode.copy()
        source["ttc_numeric"] = _numeric_series(source, "ttc")
        source["min_ttc_so_far_numeric"] = _numeric_series(source, "min_ttc_so_far")
        source["trace_min_ttc_numeric"] = source[["ttc_numeric", "min_ttc_so_far_numeric"]].min(axis=1, skipna=True)
        finite = source[source["trace_min_ttc_numeric"].map(math.isfinite)].copy()
        if finite.empty:
            continue
        min_value = finite["trace_min_ttc_numeric"].min()
        min_row = finite[finite["trace_min_ttc_numeric"] == min_value].sort_values(
            ["sim_time", "vehicle_id"],
            kind="stable",
        ).iloc[0]
        min_vehicle = str(min_row.get("vehicle_id", ""))
        initial_rows = source[source["vehicle_id"].astype(str) == min_vehicle].sort_values("sim_time", kind="stable")
        initial_row = initial_rows.iloc[0] if not initial_rows.empty else min_row
        primary_or_ttc = bool(
            (
                (_numeric_series(source, "primary_safety_event").fillna(0.0) > 0.0)
                | (_numeric_series(source, "collision_event").fillna(0.0) > 0.0)
                | (_numeric_series(source, "near_collision_event").fillna(0.0) > 0.0)
                | (_numeric_series(source, "ttc").fillna(math.inf) <= 2.0)
                | (_numeric_series(source, "min_ttc_so_far").fillna(math.inf) <= 2.0)
            ).any()
        )
        overlap = bool((_bool_series(source, "blackout_active") & _bool_series(source, "brake_event_active")).any())
        rows.append(
            {
                "episode_seed": str(int(episode_seed)),
                "blackout_start_step": str(int(_float(min_row.get("blackout_start"), -1))),
                "blackout_end_step": str(int(_float(min_row.get("blackout_end"), -1))),
                "brake_event_time_step": str(int(_float(min_row.get("brake_event_time"), -1))),
                "blackout_brake_overlap": str(overlap),
                "min_ttc": _fmt6(min_value),
                "min_ttc_time_s": _fmt(min_row.get("sim_time")),
                "min_ttc_vehicle": min_vehicle,
                "initial_lane": str(initial_row.get("lane_id", "")),
                "initial_leader": str(initial_row.get("leader_id", "")),
                "initial_observed_leader_gap_m": _fmt6(initial_row.get("leader_gap")),
                "primary_or_ttc_violation_event": _yes_no(primary_or_ttc),
                "trace_pass": "yes" if math.isfinite(min_value) and min_value < 2.533773 else "no",
            }
        )
    return rows


def write_calibration_outputs(rows: list[dict[str, str]], status: dict[str, str]) -> None:
    CALIBRATION_TRACE_DIR.mkdir(parents=True, exist_ok=True)
    columns = [
        "episode_seed",
        "blackout_start_step",
        "blackout_end_step",
        "brake_event_time_step",
        "blackout_brake_overlap",
        "min_ttc",
        "min_ttc_time_s",
        "min_ttc_vehicle",
        "initial_lane",
        "initial_leader",
        "initial_observed_leader_gap_m",
        "primary_or_ttc_violation_event",
        "trace_pass",
    ]
    pd.DataFrame(rows, columns=columns).to_csv(CALIBRATION_SUMMARY_CSV, index=False)
    min_values = [_float(row.get("min_ttc")) for row in rows]
    finite_min = [value for value in min_values if math.isfinite(value)]
    gap_values = [_float(row.get("initial_observed_leader_gap_m")) for row in rows]
    finite_gaps = [value for value in gap_values if math.isfinite(value)]
    improved = bool(finite_min and min(finite_min) < 2.533773)
    sub_2 = bool(finite_min and min(finite_min) < 2.0)
    lines = [
        "# Blackout Calibration Trace Diagnosis",
        "",
        "Scope: blackout_burst_loss, difficulty 4 hard_discriminative, no_agent only, seed 45, 10 traced evaluation episodes. Diagnostic only; no CHIRP tuning, no shield/legality/metric change, no confirmatory run.",
        "",
        "## Run Result",
        "",
        f"- status: {status.get('status', '')}",
        f"- route/build or TraCI errors: {status.get('route_build_error', 'no')}/{status.get('traci_error', 'no')}",
        f"- min_ttc_range_s: {min(finite_min):.6f} to {max(finite_min):.6f}" if finite_min else "- min_ttc_range_s: not_logged",
        f"- initial_observed_gap_range_m: {min(finite_gaps):.6f} to {max(finite_gaps):.6f}" if finite_gaps else "- initial_observed_gap_range_m: not_logged",
        "",
        "## Mechanism Classification",
        "",
        (
            "Classification: repaired_blackout_dynamic_coupling_trace_improved."
            if improved
            else "Classification: dynamic_cohort_decoupling_with_insufficient_closing_pressure."
        ),
        "",
        f"Trace gate: {'pass' if sub_2 else 'improved_but_no_sub_2_ttc' if improved else 'fail'}",
        "",
        "## Episode Summary",
        "",
        _markdown_table(rows, columns),
    ]
    CALIBRATION_DIAGNOSIS_MD.write_text("\n".join(lines), encoding="utf-8")


def build_event_rows(status_rows: list[dict[str, str]]) -> list[dict[str, str]]:
    frames_by_seed_method: dict[tuple[int, str], pd.DataFrame] = {}
    rates_by_seed_method: dict[tuple[int, str], dict[str, float]] = {}
    for row in status_rows:
        seed = int(row["seed"])
        method = row["method"]
        run_dir = Path(row["run_dir"])
        trace = read_trace_files(run_dir, base_seed=seed, method=method)
        frames_by_seed_method[(seed, method)] = trace
        rates_by_seed_method[(seed, method)] = read_metric_rates(run_dir / "metrics.csv")

    no_shield_primary = {
        seed: _has_primary(frames_by_seed_method.get((seed, "chirp_safegraph_no_shield"), pd.DataFrame()))
        for seed in sorted({int(row["seed"]) for row in status_rows})
    }
    event_rows: list[dict[str, str]] = []
    for seed in sorted({int(row["seed"]) for row in status_rows}):
        for method in REQUIRED_METHODS:
            trace = frames_by_seed_method.get((seed, method), pd.DataFrame())
            rates = rates_by_seed_method.get((seed, method), {})
            if trace.empty:
                event_rows.append(_missing_event_row(seed, method))
                continue
            event_rows.append(
                summarize_method_seed_trace(
                    trace,
                    family=FAMILY,
                    difficulty=DIFFICULTY,
                    seed=seed,
                    method=method,
                    no_shield_same_seed_primary=no_shield_primary.get(seed, False),
                    useful_comm_rate=float(rates.get("useful_comm_rate", 0.0)),
                    missed_critical_comm_rate=float(rates.get("missed_critical_comm_rate", 0.0)),
                    false_comm_rate=float(rates.get("false_comm_rate", 0.0)),
                )
            )
    return event_rows


def _missing_event_row(seed: int, method: str) -> dict[str, str]:
    row = {column: "" for column in EVENT_COLUMNS}
    row.update(
        {
            "family": FAMILY,
            "difficulty": str(DIFFICULTY),
            "seed": str(seed),
            "method": method,
            "likely_mechanism": "trace_insufficient",
            "confidence": "low",
            "evidence_summary": "Trace file missing or empty for this targeted diagnostic run.",
        }
    )
    return row


def scan_log(log_path: Path) -> dict[str, str]:
    text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    lowered = text.lower()
    return {
        "route_build_error": _yes_no("route build" in lowered or "route/build" in lowered),
        "traci_error": _yes_no("traci" in lowered and "error" in lowered),
        "invalid_route_error": _yes_no("invalid route" in lowered or "route error" in lowered),
        "missing_trace_file": "no",
    }


def _markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    if not rows:
        return "_No rows._"
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def write_outputs(event_rows: list[dict[str, str]], status_rows: list[dict[str, str]]) -> str:
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(event_rows, columns=EVENT_COLUMNS).to_csv(EVENT_TRACE_CSV, index=False)
    pd.DataFrame(status_rows).to_csv(RUN_STATUS_CSV, index=False)
    family_classification = classify_family(event_rows)
    decision = gate_decision(family_classification)
    review = build_review_markdown(event_rows, status_rows, family_classification, decision)
    EVENT_REVIEW_MD.write_text(review, encoding="utf-8")
    return family_classification


def build_review_markdown(
    event_rows: list[dict[str, str]],
    status_rows: list[dict[str, str]],
    family_classification: str,
    decision: str,
) -> str:
    by_seed_method = {(row["seed"], row["method"]): row for row in event_rows}
    reproduced = all(
        by_seed_method.get((str(seed), method), {}).get("first_primary_event_time", "") != ""
        for seed in REQUIRED_SEEDS
        for method in ("chirp_safegraph_full", "chirp_safegraph_no_shield")
    )
    comparator_boundary = [
        row
        for row in event_rows
        if row["method"] in {"no_agent", "heuristic_aeb_ttc"}
        and row.get("likely_mechanism") == "near_boundary_no_primary_event"
    ]
    status_success = [row for row in status_rows if row.get("status") == "succeeded"]
    log_errors = [
        row
        for row in status_rows
        if row.get("route_build_error") == "yes" or row.get("traci_error") == "yes" or row.get("invalid_route_error") == "yes"
    ]
    primary_rows = [row for row in event_rows if row.get("first_primary_event_time")]
    overlap_primary = [
        row
        for row in primary_rows
        if row.get("blackout_active_at_first_primary") == "yes" or row.get("brake_active_at_first_primary") == "yes"
    ]
    required_rows = [row for row in event_rows if row.get("seed") in {str(seed) for seed in REQUIRED_SEEDS}]
    control_rows = [row for row in event_rows if row.get("seed") == str(CONTROL_SEED)]
    required_policy_specific = any(row.get("likely_mechanism") == "chirp_policy_specific_event" for row in required_rows)
    control_policy_specific = any(row.get("likely_mechanism") == "chirp_policy_specific_event" for row in control_rows)
    if not reproduced:
        repair_answer = "No. Required seed/method events were not fully reproduced, so the family needs more trace before any repair."
    elif required_policy_specific:
        repair_answer = "No. The current trace indicates possible CHIRP-specific behavior, so benchmark repair is held."
    elif overlap_primary:
        repair_answer = "Potentially, but not in this cycle. The reproduced CHIRP/no-shield events align with blackout/brake timing and support timing/gap repair as the next benchmark-limited action."
    else:
        repair_answer = "No. The current trace does not tie the signal tightly enough to blackout/brake timing."

    lines = [
        "# Blackout Burst Loss Event Timing Review",
        "",
        "Diagnostic trace-only review for blackout_burst_loss difficulty 4. This artifact does not modify CHIRP, benchmark parameters, metrics, thresholds, or hardened confirmatory evidence.",
        "",
        "## Trace Execution",
        "",
        f"- Methods: `{', '.join(REQUIRED_METHODS)}`",
        f"- Seeds: `{', '.join(str(seed) for seed in sorted({row['seed'] for row in status_rows}))}`",
        f"- Runs succeeded: `{len(status_success)}/{len(status_rows)}`",
        f"- Route/build or TraCI errors: `{len(log_errors)}`",
        "",
        "## Answers",
        "",
        f"1. Are CHIRP events on seeds 45 and 46 reproduced by trace? {'Yes' if reproduced else 'No'}; see the seed-level table.",
        f"2. Do primary events occur during blackout, after blackout, or outside blackout? {len(overlap_primary)} primary rows occur during blackout or braking; rows without overlap are shown explicitly in the CSV.",
        f"3. Do they coincide with braking? {'Yes for at least one reproduced primary row.' if any(row.get('brake_active_at_first_primary') == 'yes' for row in primary_rows) else 'No reproduced primary row coincides with logged braking.'}",
        f"4. Do no_agent and AEB experience similar min-TTC windows without crossing primary-safety thresholds? {'Yes, comparator near-boundary rows are present.' if comparator_boundary else 'Not supported by this trace.'}",
        f"5. Is the issue communication timing, policy behavior, geometry/timing, trace insufficiency, or mixed/uncertain? `{family_classification}` based on seed-level mechanisms.",
        f"6. Is this repairable as benchmark timing/gap adjustment, or should the family remain held? {repair_answer}",
        f"7. Should this family be the next benchmark repair target? {'Yes, as the next benchmark repair target after this trace-only cycle.' if family_classification == 'repair_blackout_timing_gap_next' else 'No; do not repair before additional evidence or hold classification is resolved.'}",
        f"Control seed 47 note: {'A CHIRP-specific control-row signal was observed and should be treated as residual risk, not confirmatory evidence.' if control_policy_specific else 'No CHIRP-specific control-row signal was observed.'}",
        "",
        "## Seed-Level Classification",
        "",
        _markdown_table(
            event_rows,
            [
                "seed",
                "method",
                "episode_index",
                "first_primary_event_time",
                "min_ttc",
                "brake_blackout_overlap_at_first_primary",
                "likely_mechanism",
                "confidence",
            ],
        ),
        "",
        "## Overall Classification",
        "",
        f"- family_classification: `{family_classification}`",
        f"- final_gate_decision: `{decision}`",
        "- external_facing_verdict: `benchmark-limited evidence package`",
    ]
    return "\n".join(lines)


def run_targeted_trace(include_control_seed: bool, skip_runs: bool) -> tuple[list[dict[str, str]], str]:
    seeds = list(REQUIRED_SEEDS) + ([CONTROL_SEED] if include_control_seed else [])
    if not skip_runs:
        sync_code_to_wsl(now_iso())
    status_rows: list[dict[str, str]] = []
    for seed in seeds:
        for method in REQUIRED_METHODS:
            if skip_runs:
                run_dir = _run_dir(method, seed)
                trace_files = [
                    path
                    for path in run_dir.glob("*_trace.csv")
                    if re.search(r"_seed_\d+_trace\.csv$", path.name)
                ]
                status_rows.append(
                    {
                        "family": FAMILY,
                        "difficulty": str(DIFFICULTY),
                        "seed": str(seed),
                        "method": method,
                        "run_id": _run_id(method, seed),
                        "status": "succeeded" if trace_files else "failed",
                        "return_code": "0" if trace_files else "",
                        "run_dir": str(run_dir),
                        "trace_file_count": str(len(trace_files)),
                        "metrics_present": _yes_no((run_dir / "metrics.csv").exists()),
                        **scan_log(run_dir / "run.log"),
                    }
                )
                continue
            status = _run_one_trace(method, seed)
            if status.get("trace_file_count") == "0":
                status["missing_trace_file"] = "yes"
            status_rows.append(status)
    event_rows = build_event_rows(status_rows)
    family_classification = write_outputs(event_rows, status_rows)
    return status_rows, family_classification


def run_calibration_trace(skip_runs: bool) -> tuple[dict[str, str], list[dict[str, str]]]:
    if not skip_runs:
        sync_code_to_wsl(now_iso())
    status = _run_calibration_trace(45, skip_runs=skip_runs)
    trace = read_trace_files(CALIBRATION_TRACE_DIR, base_seed=45, method="no_agent")
    rows = summarize_calibration_trace(trace)
    write_calibration_outputs(rows, status)
    return status, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-control-seed", action="store_true", help="Also trace seed 47 as a control.")
    parser.add_argument("--calibration-no-agent", action="store_true", help="Run only the no_agent 10-episode blackout calibration trace.")
    parser.add_argument("--skip-runs", action="store_true", help="Only rebuild artifacts from existing diagnostic trace files.")
    args = parser.parse_args()
    if args.calibration_no_agent:
        status, rows = run_calibration_trace(skip_runs=args.skip_runs)
        print(f"status={status.get('status', '')}")
        print(f"episode_rows={len(rows)}")
        print(f"summary_csv={CALIBRATION_SUMMARY_CSV}")
        print(f"diagnosis_md={CALIBRATION_DIAGNOSIS_MD}")
        return
    status_rows, family_classification = run_targeted_trace(
        include_control_seed=args.include_control_seed,
        skip_runs=args.skip_runs,
    )
    print(f"status_rows={len(status_rows)}")
    print(f"family_classification={family_classification}")
    print(f"event_csv={EVENT_TRACE_CSV}")
    print(f"review_md={EVENT_REVIEW_MD}")


if __name__ == "__main__":
    main()
