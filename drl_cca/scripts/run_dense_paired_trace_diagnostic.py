"""Run and summarize a dense_heterogeneous paired trace diagnostic.

The diagnostic is intentionally narrow: one family, one method, seed 45, ten
episodes, difficulty 4, trace enabled. It does not run confirmatory evidence
and does not change benchmark or CHIRP parameters.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd

try:
    from experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_RESULTS_DIR, ROOT, WSL_EXPERIMENTS, WSL_REPO
    from review_hardened_loss_diagnostics import (
        DENSE_PAIRED_REPRO_CSV,
        DENSE_PAIRED_REPRO_MD,
        _write_dense_paired_markdown,
        build_dense_paired_trace_repro_check,
    )
    from run_experiment_matrix import copy_if_exists, wsl_run
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_RESULTS_DIR, ROOT, WSL_EXPERIMENTS, WSL_REPO
    from scripts.review_hardened_loss_diagnostics import (
        DENSE_PAIRED_REPRO_CSV,
        DENSE_PAIRED_REPRO_MD,
        _write_dense_paired_markdown,
        build_dense_paired_trace_repro_check,
    )
    from scripts.run_experiment_matrix import copy_if_exists, wsl_run


RUN_ID = "diagnostic_dense_paired_trace__gauntlet__dense_heterogeneous__d4__hard_discriminative__chirp_safegraph_full__realistic__seed_45"
RUN_DIR = (
    HARDENED_CONFIRMATORY_DIR
    / "diagnostics"
    / "dense_paired_trace"
    / "gauntlet"
    / "dense_heterogeneous"
    / "difficulty_4"
    / "chirp_safegraph_full"
    / "realistic"
    / "seed_45"
)
SMOKE_METRICS = (
    HARDENED_CONFIRMATORY_DIR
    / "runs"
    / "hardened_smoke"
    / "gauntlet"
    / "dense_heterogeneous"
    / "difficulty_4"
    / "chirp_safegraph_full"
    / "realistic"
    / "seed_45"
    / "metrics.csv"
)


def _windows_path_from_wsl(wsl_path: str) -> Path:
    result = wsl_run(f"wslpath -w {wsl_path!r}", check=True, capture_output=True, cwd=WSL_REPO)
    return Path(result.stdout.strip())


def _copy_tmp_csvs() -> list[Path]:
    tmp_dir = f"{WSL_EXPERIMENTS}/tmp_csv/{RUN_ID}"
    command = (
        "source .venv/bin/activate && python - <<'PY'\n"
        "from pathlib import Path\n"
        f"tmp_dir = Path({tmp_dir!r})\n"
        "for path in sorted(tmp_dir.glob('*.csv')):\n"
        "    print(path)\n"
        "PY"
    )
    result = wsl_run(command, check=True, capture_output=True, cwd=WSL_REPO)
    copied: list[Path] = []
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    for path_text in [line.strip() for line in result.stdout.splitlines() if line.strip()]:
        source = _windows_path_from_wsl(path_text)
        if path_text.endswith("_trace.csv"):
            destination = RUN_DIR / source.name
        else:
            destination = RUN_DIR / "metrics.csv"
        shutil.copy2(source, destination)
        copied.append(destination)
    return copied


def _run_trace() -> None:
    tmp_csv = f"experiments/tmp_csv/{RUN_ID}"
    tmp_ckpt = f"experiments/tmp_ckpt/{RUN_ID}"
    command = " ".join(
        [
            "set -euo pipefail;",
            "source .venv/bin/activate;",
            "export SUMO_HOME=/usr/share/sumo;",
            f"rm -rf {tmp_csv} {tmp_ckpt};",
            "python train.py",
            "--config configs/chirp_safegraph_full.yaml",
            "--override seed=45",
            "--override regime=realistic",
            "--override 'channel.latency_ms=[20,80]'",
            "--override 'channel.packet_loss_prob=[0.05,0.15]'",
            "--override benchmark.suite=gauntlet",
            "--override benchmark.family=dense_heterogeneous",
            "--override benchmark.difficulty=4",
            "--override benchmark.gauntlet_label=hard_discriminative",
            "--override benchmark.evidence_role=diagnostic_paired_trace",
            "--override benchmark.trace.enabled=true",
            "--override benchmark.trace.method=chirp_safegraph_full",
            f"--override training.log_dir={tmp_csv}",
            f"--override training.checkpoint_dir={tmp_ckpt}",
            "--max-steps 3000",
            "--override training.max_episodes=10",
            "--override training.checkpoint_freq=999999",
        ]
    )
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    result = wsl_run(command, check=False, capture_output=True, cwd=WSL_REPO)
    (RUN_DIR / "run.log").write_text((result.stdout or "") + (result.stderr or ""), encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(f"Dense paired trace diagnostic failed with exit code {result.returncode}. See {RUN_DIR / 'run.log'}")


def _combine_trace_files() -> pd.DataFrame:
    trace_files = sorted(RUN_DIR.glob("*_trace.csv"))
    frames: list[pd.DataFrame] = []
    for path in trace_files:
        frame = pd.read_csv(path)
        frame.insert(0, "trace_file", path.name)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined.to_csv(RUN_DIR / "paired_trace_combined.csv", index=False)
    return combined


def main() -> None:
    if not SMOKE_METRICS.exists():
        raise FileNotFoundError(f"Missing dense smoke metrics: {SMOKE_METRICS}")
    _run_trace()
    _copy_tmp_csvs()
    paired_trace = _combine_trace_files()
    smoke_metrics = pd.read_csv(SMOKE_METRICS)
    check = build_dense_paired_trace_repro_check(smoke_metrics, paired_trace, base_seed=45)
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    check.to_csv(DENSE_PAIRED_REPRO_CSV, index=False)
    _write_dense_paired_markdown(check, DENSE_PAIRED_REPRO_MD)


if __name__ == "__main__":
    main()
