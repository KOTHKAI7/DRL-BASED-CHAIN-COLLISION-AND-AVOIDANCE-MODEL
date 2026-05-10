"""Evidence-package helpers for CHIRP-SafeGraph SOTA reporting."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import platform
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd


EXPECTED_UNLOCK_PAYLOAD = {
    "unlocked": True,
    "reason": "All M4 pilot gates passed: useful communication, CHIRP runtime, gauntlet saturation break, and legacy stability.",
    "scope": "standard_and_gauntlet_full_matrix",
    "do_not_modify_metric_semantics": True,
}


@dataclass(frozen=True)
class ComparisonResult:
    outcome: str
    candidate_mean: float
    baseline_mean: float
    relative_improvement: float
    effect_size: float
    ci_direction_supported: bool


def validate_unlock_payload(payload: Mapping[str, object]) -> bool:
    return dict(payload) == EXPECTED_UNLOCK_PAYLOAD


def file_sha256(path: str | Path) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return ""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_revision(root: str | Path) -> tuple[str, str]:
    repo = str(root)
    commit = subprocess.run(
        ["git", "-C", repo, "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    dirty = subprocess.run(
        ["git", "-C", repo, "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    commit_value = commit.stdout.strip() if commit.returncode == 0 else ""
    dirty_value = "dirty" if dirty.returncode == 0 and dirty.stdout.strip() else "clean"
    if dirty.returncode != 0:
        dirty_value = "unknown"
    return commit_value, dirty_value


def runtime_fingerprint(root: str | Path) -> dict[str, str]:
    del root
    try:
        import torch

        pytorch_version = str(torch.__version__)
        cuda_available = str(bool(torch.cuda.is_available()))
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ""
    except Exception:
        pytorch_version = ""
        cuda_available = "false"
        gpu_name = ""

    try:
        import sionna  # type: ignore

        sionna_available = f"true:{getattr(sionna, '__version__', 'unknown')}"
    except Exception:
        sionna_available = "false"

    sumo = subprocess.run(
        ["sumo", "--version"],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    sumo_version = ""
    if sumo.returncode == 0:
        sumo_version = (sumo.stdout or sumo.stderr).splitlines()[0].strip()

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sumo_version": sumo_version,
        "pytorch_version": pytorch_version,
        "sionna_available": sionna_available,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
    }


def bootstrap_ci(values: Iterable[float], confidence: float = 0.95, n_resamples: int = 2000, seed: int = 0) -> tuple[float, float]:
    data = np.asarray([float(value) for value in values], dtype=float)
    data = data[np.isfinite(data)]
    if data.size == 0:
        return (float("nan"), float("nan"))
    if data.size == 1:
        return (float(data[0]), float(data[0]))
    rng = np.random.default_rng(seed)
    samples = rng.choice(data, size=(int(n_resamples), data.size), replace=True).mean(axis=1)
    alpha = (1.0 - float(confidence)) / 2.0
    return (
        float(np.quantile(samples, alpha)),
        float(np.quantile(samples, 1.0 - alpha)),
    )


def _cohens_d(candidate: np.ndarray, baseline: np.ndarray) -> float:
    paired_len = min(candidate.size, baseline.size)
    if paired_len == 0:
        return 0.0
    diff = baseline[:paired_len] - candidate[:paired_len]
    scale = float(np.std(diff, ddof=0))
    if scale <= 1e-12:
        return float(np.mean(diff) / 1e-12) if abs(float(np.mean(diff))) > 0 else 0.0
    return float(np.mean(diff) / scale)


def compare_lower_better(
    *,
    candidate_values: Iterable[float],
    baseline_values: Iterable[float],
    candidate_ci: tuple[float, float] | None = None,
    baseline_ci: tuple[float, float] | None = None,
    relative_threshold: float = 0.05,
    effect_size_threshold: float = 0.2,
) -> ComparisonResult:
    candidate = np.asarray([float(value) for value in candidate_values], dtype=float)
    baseline = np.asarray([float(value) for value in baseline_values], dtype=float)
    candidate = candidate[np.isfinite(candidate)]
    baseline = baseline[np.isfinite(baseline)]
    candidate_mean = float(np.mean(candidate)) if candidate.size else float("nan")
    baseline_mean = float(np.mean(baseline)) if baseline.size else float("nan")
    if not math.isfinite(candidate_mean) or not math.isfinite(baseline_mean):
        return ComparisonResult("insufficient_data", candidate_mean, baseline_mean, float("nan"), 0.0, False)

    if abs(baseline_mean) <= 1e-12:
        relative_improvement = 0.0 if abs(candidate_mean) <= 1e-12 else -math.inf
        practical_improvement = candidate_mean < baseline_mean
    else:
        relative_improvement = (baseline_mean - candidate_mean) / abs(baseline_mean)
        practical_improvement = relative_improvement >= relative_threshold
    if baseline_mean > 0 and candidate_mean < baseline_mean and baseline_mean < 1e-6:
        practical_improvement = True

    effect_size = _cohens_d(candidate, baseline)
    if candidate_ci is None:
        candidate_ci = bootstrap_ci(candidate)
    if baseline_ci is None:
        baseline_ci = bootstrap_ci(baseline)
    ci_overlap = bool(candidate_ci[0] <= baseline_ci[1] and baseline_ci[0] <= candidate_ci[1])
    ci_direction_supported = bool(candidate_mean < baseline_mean and candidate_ci[0] <= baseline_ci[1])

    rel_diff = abs(candidate_mean - baseline_mean) / max(abs(baseline_mean), 1e-12)
    if practical_improvement and effect_size >= effect_size_threshold and ci_direction_supported:
        outcome = "beat"
    elif rel_diff <= relative_threshold or ci_overlap:
        outcome = "match"
    else:
        outcome = "loss"
    return ComparisonResult(
        outcome=outcome,
        candidate_mean=candidate_mean,
        baseline_mean=baseline_mean,
        relative_improvement=float(relative_improvement),
        effect_size=float(effect_size),
        ci_direction_supported=ci_direction_supported,
    )


def _binary_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(int)
    positives = scores[labels == 1]
    negatives = scores[labels == 0]
    if positives.size == 0 or negatives.size == 0:
        return float("nan")
    wins = 0.0
    total = float(positives.size * negatives.size)
    for score in positives:
        wins += float(np.sum(score > negatives))
        wins += 0.5 * float(np.sum(score == negatives))
    return float(wins / total)


def _binary_auprc(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(int)
    if np.sum(labels) == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    tp = np.cumsum(sorted_labels == 1)
    fp = np.cumsum(sorted_labels == 0)
    recall = tp / max(float(np.sum(labels == 1)), 1.0)
    precision = tp / np.maximum(tp + fp, 1)
    recall = np.concatenate([[0.0], recall])
    precision = np.concatenate([[precision[0] if precision.size else 0.0], precision])
    return float(np.trapz(precision, recall))


def _brier(scores: np.ndarray, labels: np.ndarray) -> float:
    if scores.size == 0:
        return float("nan")
    return float(np.mean((np.clip(scores, 0.0, 1.0) - labels) ** 2))


def hazard_prediction_metrics(frame: pd.DataFrame) -> dict[str, float]:
    required = [
        "rear_end_risk",
        "rear_end_label",
        "lane_change_risk",
        "lane_change_label",
        "predicted_min_ttc_raw_s",
        "observed_future_min_ttc_s",
        "risk_uncertainty",
    ]
    for column in required:
        if column not in frame.columns:
            frame[column] = np.nan
    rear_scores = frame["rear_end_risk"].to_numpy(dtype=float)
    rear_labels = frame["rear_end_label"].to_numpy(dtype=float)
    lane_scores = frame["lane_change_risk"].to_numpy(dtype=float)
    lane_labels = frame["lane_change_label"].to_numpy(dtype=float)
    predicted_ttc = frame["predicted_min_ttc_raw_s"].to_numpy(dtype=float)
    observed_ttc = frame["observed_future_min_ttc_s"].to_numpy(dtype=float)
    uncertainty = frame["risk_uncertainty"].to_numpy(dtype=float)
    ttc_error = np.abs(predicted_ttc - observed_ttc)

    finite_ttc = np.isfinite(ttc_error)
    finite_uncertainty = np.isfinite(uncertainty) & finite_ttc
    if np.sum(finite_uncertainty) >= 2 and np.std(uncertainty[finite_uncertainty]) > 0 and np.std(ttc_error[finite_uncertainty]) > 0:
        uncertainty_corr = float(np.corrcoef(uncertainty[finite_uncertainty], ttc_error[finite_uncertainty])[0, 1])
    else:
        uncertainty_corr = 0.0

    return {
        "rear_end_auroc": _binary_auc(rear_scores, rear_labels),
        "rear_end_auprc": _binary_auprc(rear_scores, rear_labels),
        "rear_end_brier": _brier(rear_scores, rear_labels),
        "lane_change_auroc": _binary_auc(lane_scores, lane_labels),
        "lane_change_auprc": _binary_auprc(lane_scores, lane_labels),
        "lane_change_brier": _brier(lane_scores, lane_labels),
        "predicted_min_ttc_mae_s": float(np.mean(ttc_error[finite_ttc])) if np.any(finite_ttc) else float("nan"),
        "uncertainty_error_correlation": uncertainty_corr,
    }


def summarize_controlled_agent_fairness(per_run: pd.DataFrame) -> pd.DataFrame:
    if per_run.empty:
        return pd.DataFrame()
    frame = per_run.copy()
    for column in ["controlled_agent_count_primary", "candidate_valid_receiver_count_primary"]:
        if column not in frame.columns:
            frame[column] = 0.0
    group_cols = ["method", "suite", "family", "difficulty", "seed"]
    rows = []
    for keys, group in frame.groupby(group_cols, dropna=False):
        method, suite, family, difficulty, seed = keys
        rows.append(
            {
                "method": method,
                "suite": suite,
                "family": family,
                "difficulty": int(difficulty),
                "seed": int(seed),
                "controlled_agent_count_mean": float(group["controlled_agent_count_primary"].mean()),
                "candidate_valid_receiver_count_mean": float(group["candidate_valid_receiver_count_primary"].mean()),
            }
        )
    return pd.DataFrame(rows)
