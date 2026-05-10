"""Run the narrow recoverable_margin full-state trace diagnostic.

This script runs only recoverable_margin / difficulty 4 trace jobs with the
opt-in full-state trace flag enabled, then writes isolated full-state artifacts.
It does not modify completed evidence-lock artifacts.
"""

from __future__ import annotations

import csv
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

try:
    from experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_GAUNTLET_LABEL, WSL_REPO
    from run_experiment_matrix import (
        WSL_DISTRO,
        build_command,
        clear_wsl_tmp_dirs,
        collect_metrics_csv,
        copy_if_exists,
        copy_trace_csvs,
        now_iso,
        sync_code_to_wsl,
        verify_wsl_runtime,
    )
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_GAUNTLET_LABEL, WSL_REPO
    from scripts.run_experiment_matrix import (
        WSL_DISTRO,
        build_command,
        clear_wsl_tmp_dirs,
        collect_metrics_csv,
        copy_if_exists,
        copy_trace_csvs,
        now_iso,
        sync_code_to_wsl,
        verify_wsl_runtime,
    )


FAMILY = "recoverable_margin"
DIFFICULTY = 4
REGIME = "realistic"
PHASE = "hardened_trace"
METHODS = ["no_agent", "heuristic_aeb_ttc", "chirp_safegraph_full", "chirp_safegraph_no_shield"]
SEEDS = [45, 46, 47]
EPISODES_PER_RUN = 1

DIAGNOSTIC_DIR = HARDENED_CONFIRMATORY_DIR / "diagnostics" / "recoverable_margin_full_state_trace"
FULL_STATE_TRACE_PATH = HARDENED_CONFIRMATORY_DIR / "results" / "recoverable_margin_full_state_trace.csv"
RUN_STATUS_PATH = HARDENED_CONFIRMATORY_DIR / "results" / "recoverable_margin_full_state_trace_run_status.csv"


def _run_id(method: str, seed: int) -> str:
    return f"recoverable_margin_full_state_trace__{method}__seed_{seed}"


def _run_dir(method: str, seed: int) -> Path:
    return DIAGNOSTIC_DIR / "runs" / method / f"seed_{seed}"


def _full_state_command(method: str, seed: int, run_id: str) -> str:
    command = build_command(
        method=method,
        regime=REGIME,
        seed=seed,
        phase=PHASE,
        run_id=run_id,
        suite="gauntlet",
        family=FAMILY,
        difficulty=DIFFICULTY,
        gauntlet_label=HARDENED_GAUNTLET_LABEL,
        evidence_role="trace",
    )
    return f"{command} --override benchmark.trace.full_state_enabled=true"


def _log_scan_flags(log_text: str) -> dict[str, bool]:
    lower = log_text.lower()
    return {
        "route_build_error": any(token in lower for token in ("failed to build", "route error", "route build")),
        "traci_error": "traci" in lower and ("exception" in lower or "error" in lower),
        "invalid_route": "invalid route" in lower,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _copy_metrics(run_id: str, run_dir: Path) -> Path:
    metrics_path = run_dir / "metrics.csv"
    wsl_metrics = collect_metrics_csv(run_id)
    copy_if_exists(wsl_metrics, metrics_path)
    return metrics_path


def _run_wsl_trace(method: str, seed: int) -> dict[str, object]:
    run_id = _run_id(method, seed)
    run_dir = _run_dir(method, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    clear_wsl_tmp_dirs(run_id)
    command = _full_state_command(method, seed, run_id)
    log_path = run_dir / "run.log"
    full_command = f"cd {shlex.quote(WSL_REPO)} && source .venv/bin/activate && export SUMO_HOME=/usr/share/sumo && {command}"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            ["wsl.exe", "-d", WSL_DISTRO, "bash", "-lc", full_command],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return_code = process.wait()
    metrics_path = run_dir / "metrics.csv"
    trace_path = run_dir / "trace.csv"
    status = "succeeded" if return_code == 0 else "failed"
    if return_code == 0:
        metrics_path = _copy_metrics(run_id, run_dir)
        copy_trace_csvs(run_id, run_dir)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    flags = _log_scan_flags(log_text)
    return {
        "method": method,
        "seed": seed,
        "run_id": run_id,
        "status": status,
        "episodes": EPISODES_PER_RUN,
        "return_code": return_code,
        "trace_rows": len(_read_csv(trace_path)),
        "metrics_rows": len(_read_csv(metrics_path)),
        "run_dir": str(run_dir),
        "trace_path": str(trace_path),
        "metrics_path": str(metrics_path),
        "log_path": str(log_path),
        "missing_trace_file": not trace_path.exists(),
        "missing_metrics_file": not metrics_path.exists(),
        **flags,
    }


def _write_run_status(rows: list[dict[str, object]]) -> None:
    RUN_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "seed",
        "run_id",
        "status",
        "episodes",
        "return_code",
        "trace_rows",
        "metrics_rows",
        "run_dir",
        "trace_path",
        "metrics_path",
        "log_path",
        "missing_trace_file",
        "missing_metrics_file",
        "route_build_error",
        "traci_error",
        "invalid_route",
    ]
    with RUN_STATUS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _combine_trace_rows(status_rows: list[dict[str, object]]) -> int:
    combined: list[dict[str, object]] = []
    field_order: list[str] = []
    for status_row in status_rows:
        trace_path = Path(str(status_row["trace_path"]))
        trace_rows = _read_csv(trace_path)
        for row in trace_rows:
            original_seed = row.get("seed", "")
            row["episode_seed"] = original_seed
            row["run_seed"] = str(status_row["seed"])
            row["seed"] = str(status_row["seed"])
            row["run_id"] = str(status_row["run_id"])
            row["trace_source_path"] = str(trace_path)
            combined.append(row)
            for key in row:
                if key not in field_order:
                    field_order.append(key)
    FULL_STATE_TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FULL_STATE_TRACE_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_order, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    return len(combined)


def run() -> tuple[Path, Path, list[dict[str, object]]]:
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)
    sync_code_to_wsl(now_iso())
    verify_wsl_runtime()
    status_rows: list[dict[str, object]] = []
    for method in METHODS:
        for seed in SEEDS:
            print(f"Running full-state trace: {method} seed {seed}", flush=True)
            status_rows.append(_run_wsl_trace(method, seed))
    _write_run_status(status_rows)
    row_count = _combine_trace_rows(status_rows)
    print(f"Wrote {RUN_STATUS_PATH}")
    print(f"Wrote {FULL_STATE_TRACE_PATH} ({row_count} rows)")
    return FULL_STATE_TRACE_PATH, RUN_STATUS_PATH, status_rows


def main() -> None:
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    print(f"Recoverable-margin full-state trace started: {started}")
    _trace_path, _status_path, status_rows = run()
    failures = [row for row in status_rows if row["status"] != "succeeded"]
    if failures:
        raise SystemExit(f"{len(failures)} full-state trace runs failed; see {RUN_STATUS_PATH}")


if __name__ == "__main__":
    main()
