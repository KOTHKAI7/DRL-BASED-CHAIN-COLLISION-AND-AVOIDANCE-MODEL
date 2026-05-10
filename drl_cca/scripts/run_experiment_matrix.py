"""Run pilot or full DRL-CCA experiment matrices via the accepted WSL runtime."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shlex
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List

try:
    from experiment_lib import (
        EXPERIMENTS_DIR,
        FULL_GATE_PATH,
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_MANIFEST_PATH,
        HARDENED_RUNS_DIR,
        MANIFEST_FIELDS,
        MANIFEST_PATH,
        METHOD_SPECS,
        ROOT,
        STANDARD_REGIME_OVERRIDES,
        RUNS_DIR,
        WINDOWS_SOURCE,
        WSL_EXPERIMENTS,
        WSL_REPO,
        ensure_experiment_dirs,
        ensure_hardened_experiment_dirs,
        full_eval_episodes,
        full_step_budget,
        get_base_config,
        get_method_overrides,
        is_training_method,
        iter_matrix,
        pilot_eval_episodes,
        pilot_step_budget,
    )
    from evidence_tools import file_sha256, git_revision, runtime_fingerprint, validate_unlock_payload
except ModuleNotFoundError:  # Allows importing as scripts.run_experiment_matrix in tests.
    from scripts.experiment_lib import (
        EXPERIMENTS_DIR,
        FULL_GATE_PATH,
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_MANIFEST_PATH,
        HARDENED_RUNS_DIR,
        MANIFEST_FIELDS,
        MANIFEST_PATH,
        METHOD_SPECS,
        ROOT,
        STANDARD_REGIME_OVERRIDES,
        RUNS_DIR,
        WINDOWS_SOURCE,
        WSL_EXPERIMENTS,
        WSL_REPO,
        ensure_experiment_dirs,
        ensure_hardened_experiment_dirs,
        full_eval_episodes,
        full_step_budget,
        get_base_config,
        get_method_overrides,
        is_training_method,
        iter_matrix,
        pilot_eval_episodes,
        pilot_step_budget,
    )
    from scripts.evidence_tools import file_sha256, git_revision, runtime_fingerprint, validate_unlock_payload


WSL_DISTRO = "Ubuntu-24.04"
ACTIVE_MANIFEST_PATH = MANIFEST_PATH


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def shell_join(parts: Iterable[str]) -> str:
    return " ".join(shlex.quote(str(part)) for part in parts)


def wsl_run(command: str, check: bool = True, capture_output: bool = False, cwd: str | None = None) -> subprocess.CompletedProcess:
    if cwd:
        command = f"cd {shlex.quote(cwd)} && {command}"
    result = subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "bash", "-lc", command],
        check=False,
        capture_output=capture_output,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if check and result.returncode != 0:
        raise RuntimeError(f"WSL command failed ({result.returncode}): {command}\n{result.stdout}\n{result.stderr}")
    return result


def run_id_to_run_dir(run_id: str, phase: str, suite: str, method: str, regime: str, seed: int, family: str = "standard", difficulty: int = 1) -> Path:
    if phase.startswith("hardened_"):
        return HARDENED_RUNS_DIR / phase / suite / family / f"difficulty_{difficulty}" / method / regime / f"seed_{seed}"
    if suite == "gauntlet":
        return RUNS_DIR / phase / suite / family / f"difficulty_{difficulty}" / method / regime / f"seed_{seed}"
    return RUNS_DIR / phase / suite / method / regime / f"seed_{seed}"


def load_manifest() -> List[dict]:
    if not ACTIVE_MANIFEST_PATH.exists():
        return []
    with ACTIVE_MANIFEST_PATH.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [{field: row.get(field, "") for field in MANIFEST_FIELDS} for row in rows]


def save_manifest(rows: List[dict]) -> None:
    ensure_hardened_experiment_dirs() if ACTIVE_MANIFEST_PATH == HARDENED_MANIFEST_PATH else ensure_experiment_dirs()
    with ACTIVE_MANIFEST_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows([{field: row.get(field, "") for field in MANIFEST_FIELDS} for row in rows])


def index_manifest(rows: List[dict]) -> Dict[str, dict]:
    return {row["run_id"]: row for row in rows}


def git_commit() -> str | None:
    commit, _dirty = git_revision(ROOT)
    return commit or None


def sync_code_to_wsl(sync_timestamp: str) -> None:
    sync_log = EXPERIMENTS_DIR / "sync.log"
    source = WINDOWS_SOURCE
    destination = f"{WSL_REPO}/"
    exclude_args = [
        "--exclude=.venv",
        "--exclude=.venv_clean",
        "--exclude=.git",
        "--exclude=__pycache__",
        "--exclude=*.pyc",
        "--exclude=.pytest_cache",
        "--exclude=.mypy_cache",
        "--exclude=logs",
        "--exclude=checkpoints",
        "--exclude=temp_net",
        "--exclude=results",
        "--exclude=experiments",
    ]
    command = (
        "set -euo pipefail; "
        f"mkdir -p {shlex.quote(WSL_REPO)}; "
        f"echo 'SYNC_TIMESTAMP={sync_timestamp}'; "
        f"echo 'SOURCE={source}'; "
        f"echo 'DESTINATION={destination}'; "
        f"rsync -a --delete {' '.join(exclude_args)} {shlex.quote(source)} {shlex.quote(destination)}"
    )
    result = wsl_run(command, check=True, capture_output=True)
    sync_log.write_text(result.stdout + result.stderr, encoding="utf-8")


def verify_wsl_runtime() -> None:
    command = "source .venv/bin/activate && export SUMO_HOME=/usr/share/sumo && python setup/verify_setup.py"
    result = wsl_run(command, check=True, capture_output=True, cwd=WSL_REPO)
    (EXPERIMENTS_DIR / "verify_setup.log").write_text(result.stdout + result.stderr, encoding="utf-8")


def ensure_full_gate_passed() -> None:
    if not FULL_GATE_PATH.exists():
        raise RuntimeError(f"Full matrix remains locked until the M4 pilot gate passes. Missing gate file: {FULL_GATE_PATH}")
    payload = json.loads(FULL_GATE_PATH.read_text(encoding='utf-8'))
    if not validate_unlock_payload(payload):
        raise RuntimeError(f"Full matrix remains locked until the M4 pilot gate passes. Gate payload: {payload}")


def build_command(
    method: str,
    regime: str,
    seed: int,
    phase: str,
    run_id: str,
    suite: str,
    family: str,
    difficulty: int,
    gauntlet_label: str = "",
    evidence_role: str = "",
) -> str:
    config_path = get_base_config(method, regime)
    override = STANDARD_REGIME_OVERRIDES[regime]
    common = [
        "python",
        "train.py",
        "--config",
        config_path,
        "--override",
        f"seed={seed}",
        "--override",
        f"regime={override['regime']}",
        "--override",
        f"channel.latency_ms={override['latency_ms']}",
        "--override",
        f"channel.packet_loss_prob={override['packet_loss_prob']}",
        "--override",
        f"benchmark.suite={suite}",
        "--override",
        f"benchmark.family={family}",
        "--override",
        f"benchmark.difficulty={difficulty}",
        "--override",
        f"training.log_dir=experiments/tmp_csv/{run_id}",
        "--override",
        f"training.checkpoint_dir=experiments/tmp_ckpt/{run_id}",
    ]
    if gauntlet_label:
        common.extend(["--override", f"benchmark.gauntlet_label={gauntlet_label}"])
    if evidence_role:
        common.extend(["--override", f"benchmark.evidence_role={evidence_role}"])
    if phase == "hardened_trace":
        common.extend(
            [
                "--override",
                "benchmark.trace.enabled=true",
                "--override",
                f"benchmark.trace.method={method}",
            ]
        )
    for override_item in get_method_overrides(method):
        common.extend(["--override", override_item])
    hardened_exposure_budget = 30 if phase == "hardened_confirmatory" else 1 if phase == "hardened_trace" else 10 if phase in {"hardened_calibration", "hardened_smoke"} else None
    if is_training_method(method):
        step_budget = pilot_step_budget(method) if phase == "pilot" else full_step_budget(method)
        episode_budget = hardened_exposure_budget or 30
        if phase != "hardened_confirmatory":
            common.extend(["--max-steps", str(step_budget)])
        common.extend(
            [
                "--override",
                f"training.max_episodes={episode_budget}",
                "--override",
                "training.checkpoint_freq=999999",
            ]
        )
    else:
        eval_budget = hardened_exposure_budget or (pilot_eval_episodes(method) if phase == "pilot" else full_eval_episodes(method))
        common.extend(["--test-episodes", str(eval_budget)])
    return shell_join(common)


def init_phase_rows(phase: str, sync_timestamp: str, commit: str | None, suite: str, stage: str | None, runtime_context: dict[str, str]) -> None:
    rows = load_manifest()
    by_id = index_manifest(rows)
    changed = False
    _commit, dirty = git_revision(ROOT)
    metric_spec_hash = file_sha256(ROOT / "utils" / "metric_spec.py")
    for item in iter_matrix(phase, suite=suite, stage=stage):
        run_id = item["run_id"]
        method = item["method"]
        regime = item["regime"]
        seed = item["seed"]
        suite_name = item["suite"]
        stage_name = item.get("stage", stage or "")
        family = item.get("family", "standard")
        difficulty = int(item.get("difficulty", 1))
        gauntlet_label = item.get("gauntlet_label", "")
        evidence_role = item.get("evidence_role", "diagnostic")
        run_dir = run_id_to_run_dir(run_id, phase, suite_name, method, regime, seed, family, difficulty)
        command = build_command(method, regime, seed, phase, run_id, suite_name, family, difficulty, gauntlet_label, evidence_role)
        config_path = get_base_config(method, regime)
        if run_id in by_id:
            by_id[run_id].update(
                {
                    "command": command,
                    "exact_cli_command": command,
                    "run_dir": str(run_dir),
                    "stdout_log_path": str(run_dir / "run.log"),
                    "raw_csv_path": str(run_dir / "metrics.csv"),
                    "base_config": config_path,
                    "category": METHOD_SPECS[method].category,
                    "config_sha256": file_sha256(ROOT / config_path),
                    "metric_spec_sha256": metric_spec_hash,
                }
            )
            changed = True
            continue
        row = {
            "run_id": run_id,
            "phase": phase,
            "stage": stage_name,
            "suite": suite_name,
            "family": family,
            "difficulty": str(difficulty),
            "gauntlet_label": gauntlet_label,
            "evidence_role": evidence_role,
            "method": method,
            "category": METHOD_SPECS[method].category,
            "base_config": config_path,
            "regime": regime,
            "seed": str(seed),
            "command": command,
            "exact_cli_command": command,
            "source_repo_path": str(ROOT),
            "wsl_repo_path": WSL_REPO,
            "sync_timestamp": sync_timestamp,
            "git_commit": commit or "",
            "git_dirty": dirty,
            "config_sha256": file_sha256(ROOT / config_path),
            "metric_spec_sha256": metric_spec_hash,
            "python_version": runtime_context.get("python_version", ""),
            "sumo_version": runtime_context.get("sumo_version", ""),
            "pytorch_version": runtime_context.get("pytorch_version", ""),
            "sionna_available": runtime_context.get("sionna_available", ""),
            "cuda_available": runtime_context.get("cuda_available", ""),
            "gpu_name": runtime_context.get("gpu_name", ""),
            "start_timestamp": "",
            "end_timestamp": "",
            "status": "pending",
            "stdout_log_path": str(run_dir / "run.log"),
            "raw_csv_path": str(run_dir / "metrics.csv"),
            "run_dir": str(run_dir),
            "artifact_size_bytes": "",
            "evaluation_cohort_count": "",
            "risk_exposed_vehicle_count": "",
            "spawn_success_count": "",
            "valid_inserted_vehicle_count": "",
            "missing_reason": "",
            "notes": "",
        }
        rows.append(row)
        changed = True
    if changed:
        save_manifest(rows)


def update_manifest(run_id: str, **updates: str) -> dict:
    rows = load_manifest()
    for row in rows:
        if row["run_id"] == run_id:
            row.update({key: value for key, value in updates.items()})
            save_manifest(rows)
            return row
    raise KeyError(run_id)


def wsl_to_windows_path(wsl_path: str) -> Path:
    result = subprocess.run(
        ["wsl.exe", "-d", WSL_DISTRO, "wslpath", "-w", wsl_path],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise RuntimeError(f"Unable to convert WSL path: {wsl_path}\n{result.stdout}\n{result.stderr}")
    return Path(result.stdout.strip())


def copy_if_exists(wsl_path: str, destination: Path) -> bool:
    windows_source = wsl_to_windows_path(wsl_path)
    if not windows_source.exists():
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(windows_source, destination)
    return True


def collect_metrics_csv(run_id: str) -> str:
    tmp_dir = f"{WSL_EXPERIMENTS}/tmp_csv/{run_id}"
    command = (
        "source .venv/bin/activate && python - <<'PY'\n"
        "from pathlib import Path\n"
        f"tmp_dir = Path({tmp_dir!r})\n"
        "files = sorted(path for path in tmp_dir.glob('*.csv') if not path.name.endswith('_trace.csv'))\n"
        "if len(files) != 1:\n"
        "    raise SystemExit(f'Expected exactly one CSV in {tmp_dir}, found {len(files)}')\n"
        "print(files[0])\n"
        "PY"
    )
    result = wsl_run(command, check=True, capture_output=True, cwd=WSL_REPO)
    return result.stdout.strip().splitlines()[-1]


def copy_trace_csvs(run_id: str, run_dir: Path) -> None:
    tmp_dir = f"{WSL_EXPERIMENTS}/tmp_csv/{run_id}"
    command = (
        "source .venv/bin/activate && python - <<'PY'\n"
        "from pathlib import Path\n"
        f"tmp_dir = Path({tmp_dir!r})\n"
        "for path in sorted(tmp_dir.glob('*_trace.csv')):\n"
        "    print(path)\n"
        "PY"
    )
    result = wsl_run(command, check=False, capture_output=True, cwd=WSL_REPO)
    for idx, line in enumerate([line.strip() for line in result.stdout.splitlines() if line.strip()], start=1):
        destination = run_dir / ("trace.csv" if idx == 1 else f"trace_{idx}.csv")
        copy_if_exists(line, destination)


def copy_partial_artifacts(run_id: str, run_dir: Path) -> None:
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
    for idx, line in enumerate([line.strip() for line in result.stdout.splitlines() if line.strip()], start=1):
        copy_if_exists(line, run_dir / f"partial_metrics_{idx}.csv")


def artifact_size_bytes(path: Path) -> int:
    return path.stat().st_size


def artifact_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exposure_counts_from_metrics(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    column_map = {
        "evaluation_cohort_count": "Evaluation_Cohort_Count",
        "risk_exposed_vehicle_count": "Risk_Exposed_Vehicle_Count",
        "spawn_success_count": "Spawn_Success_Count",
        "valid_inserted_vehicle_count": "Valid_Inserted_Vehicle_Count",
    }
    values: dict[str, str] = {}
    for target, column in column_map.items():
        numeric = []
        for row in rows:
            try:
                numeric.append(float(row.get(column, "")))
            except (TypeError, ValueError):
                continue
        if numeric:
            values[target] = f"{sum(numeric) / len(numeric):.6f}"
    return values


def clear_wsl_tmp_dirs(run_id: str) -> None:
    command = (
        f"rm -rf {shlex.quote(f'{WSL_EXPERIMENTS}/tmp_csv/{run_id}')} "
        f"{shlex.quote(f'{WSL_EXPERIMENTS}/tmp_ckpt/{run_id}')}"
    )
    wsl_run(command, check=True, capture_output=False, cwd=WSL_REPO)


def write_meta(run_row: dict, log_path: Path, metrics_path: Path | None) -> None:
    run_dir = Path(run_row["run_dir"])
    payload = {
        "run_id": run_row["run_id"],
        "phase": run_row["phase"],
        "method": run_row["method"],
        "category": run_row["category"],
        "base_config": run_row["base_config"],
        "regime": run_row["regime"],
        "seed": int(run_row["seed"]),
        "command": run_row["command"],
        "exact_cli_command": run_row.get("exact_cli_command", run_row["command"]),
        "source_repo_path": run_row["source_repo_path"],
        "wsl_repo_path": run_row["wsl_repo_path"],
        "sync_timestamp": run_row["sync_timestamp"],
        "git_commit": run_row["git_commit"] or None,
        "git_dirty": run_row.get("git_dirty", ""),
        "config_sha256": run_row.get("config_sha256", ""),
        "metric_spec_sha256": run_row.get("metric_spec_sha256", ""),
        "status": run_row["status"],
        "start_timestamp": run_row["start_timestamp"],
        "end_timestamp": run_row["end_timestamp"],
        "stdout_log_path": str(log_path),
        "metrics_path": str(metrics_path) if metrics_path else None,
        "artifact_size_bytes": artifact_size_bytes(metrics_path) if metrics_path and metrics_path.exists() else None,
        "artifact_sha256": artifact_hash(metrics_path) if metrics_path and metrics_path.exists() else None,
    }
    (run_dir / "meta.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def cleanup_stale_artifacts(run_dir: Path) -> Path:
    """Remove stale run artifacts and return the log path for the new run.

    On Windows, an interrupted parent runner can leave `run.log` briefly locked.
    Metrics/meta files must be clean for reproducibility, but a locked stale log
    can be preserved and superseded by a fresh retry log path.
    """
    log_path = run_dir / "run.log"
    stale_paths = list(run_dir.glob("partial_metrics_*.csv")) + [run_dir / "metrics.csv", run_dir / "meta.json"]
    for stale_path in stale_paths:
        if stale_path.exists():
            stale_path.unlink()
    if log_path.exists():
        try:
            log_path.unlink()
        except PermissionError:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_path = run_dir / f"run_retry_{stamp}.log"
    return log_path


def execute_run(row: dict) -> bool:
    run_dir = Path(row["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = cleanup_stale_artifacts(run_dir)
    clear_wsl_tmp_dirs(row["run_id"])
    start_timestamp = now_iso()
    update_manifest(row["run_id"], status="running", start_timestamp=start_timestamp, stdout_log_path=str(log_path), notes="")
    command = f"source .venv/bin/activate && export SUMO_HOME=/usr/share/sumo && {row['command']}"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            ["wsl.exe", "-d", WSL_DISTRO, "bash", "-lc", f"cd {shlex.quote(WSL_REPO)} && {command}"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return_code = process.wait()

    end_timestamp = now_iso()
    metrics_path: Path | None = None
    notes = ""
    success = return_code == 0
    if success:
        try:
            wsl_metrics_path = collect_metrics_csv(row["run_id"])
            metrics_path = run_dir / "metrics.csv"
            copy_if_exists(wsl_metrics_path, metrics_path)
            copy_trace_csvs(row["run_id"], run_dir)
            update_manifest(
                row["run_id"],
                status="succeeded",
                end_timestamp=end_timestamp,
                raw_csv_path=str(metrics_path),
                artifact_size_bytes=str(artifact_size_bytes(metrics_path)),
                **exposure_counts_from_metrics(metrics_path),
            )
        except Exception as exc:  # pragma: no cover - runtime failure path
            success = False
            notes = f"Run completed but metrics packaging failed: {exc}"
    if not success:
        copy_partial_artifacts(row["run_id"], run_dir)
        notes = notes or f"Process failed with exit code {return_code}"
        update_manifest(row["run_id"], status="failed", end_timestamp=end_timestamp, notes=notes)

    final_row = update_manifest(row["run_id"])
    write_meta(final_row, log_path, metrics_path)
    return success


def rows_for_phase(phase: str, suite: str, stage: str | None) -> List[dict]:
    rows = [row for row in load_manifest() if row["phase"] == phase]
    if suite == "all":
        filtered = rows
    else:
        filtered = [row for row in rows if row.get("suite", "standard") == suite]
    if stage:
        filtered = [row for row in filtered if row.get("stage") == stage]
    return filtered


def filter_rows_by_run_id(rows: List[dict], run_id: str | None) -> List[dict]:
    if not run_id:
        return rows
    return [row for row in rows if row.get("run_id") == run_id]


def run_phase(phase: str, suite: str, force: bool, stage: str | None, run_id: str | None = None) -> None:
    global ACTIVE_MANIFEST_PATH
    ACTIVE_MANIFEST_PATH = HARDENED_MANIFEST_PATH if phase.startswith("hardened_") else MANIFEST_PATH
    ensure_hardened_experiment_dirs() if phase.startswith("hardened_") else ensure_experiment_dirs()
    if phase == "full":
        ensure_full_gate_passed()
    sync_timestamp = now_iso()
    sync_code_to_wsl(sync_timestamp)
    verify_wsl_runtime()
    init_phase_rows(phase, sync_timestamp, git_commit(), suite=suite, stage=stage, runtime_context=runtime_fingerprint(ROOT))
    rows = filter_rows_by_run_id(rows_for_phase(phase, suite=suite, stage=stage), run_id)
    if run_id and not rows:
        raise SystemExit(f"No manifest row found for run_id={run_id}")
    for row in rows:
        if row["status"] == "succeeded" and not force:
            continue
        success = execute_run(row)
        if not success:
            raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot", "full", "hardened_calibration", "hardened_smoke", "hardened_confirmatory", "hardened_trace"], required=True)
    parser.add_argument("--suite", choices=["standard", "gauntlet", "all"], default="all")
    parser.add_argument("--stage", choices=["stage_a", "stage_b", "stage_c", "stage_d", "stage_e"], default=None)
    parser.add_argument("--force", action="store_true", help="Rerun rows already marked as succeeded")
    parser.add_argument("--run-id", default=None, help="Run only one existing manifest row")
    args = parser.parse_args()
    run_phase(args.phase, suite=args.suite, force=args.force, stage=args.stage, run_id=args.run_id)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
