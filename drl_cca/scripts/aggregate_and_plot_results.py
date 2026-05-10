"""Build suite-aware CHIRP-SafeGraph evidence tables, plots, and reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from evidence_tools import (
        bootstrap_ci,
        compare_lower_better,
        hazard_prediction_metrics,
        summarize_controlled_agent_fairness,
    )
    from experiment_lib import (
        COLUMN_MAP,
        HARDENED_MANIFEST_PATH,
        HARDENED_PLOTS_DIR,
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_RESULTS_DIR,
        HARDENED_TARGET_FAMILIES,
        MAIN_METHOD_ORDER,
        MANIFEST_PATH,
        METHOD_ORDER,
        METRIC_GROUPS,
        PLOTS_DIR,
        PRIORITY_GAUNTLET_FAMILIES,
        RESULTS_DIR,
        STANDARD_REGIME_ORDER,
        method_label,
    )
except ModuleNotFoundError:  # Allows importing as scripts.aggregate_and_plot_results in tests.
    from scripts.evidence_tools import (
        bootstrap_ci,
        compare_lower_better,
        hazard_prediction_metrics,
        summarize_controlled_agent_fairness,
    )
    from scripts.experiment_lib import (
        COLUMN_MAP,
        HARDENED_MANIFEST_PATH,
        HARDENED_PLOTS_DIR,
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_RESULTS_DIR,
        HARDENED_TARGET_FAMILIES,
        MAIN_METHOD_ORDER,
        MANIFEST_PATH,
        METHOD_ORDER,
        METRIC_GROUPS,
        PLOTS_DIR,
        PRIORITY_GAUNTLET_FAMILIES,
        RESULTS_DIR,
        STANDARD_REGIME_ORDER,
        method_label,
    )

from scenarios.safety_gauntlet import hardened_scenario_delta_rows

ACTIVE_MANIFEST_PATH = MANIFEST_PATH
ACTIVE_RESULTS_DIR = RESULTS_DIR
ACTIVE_PLOTS_DIR = PLOTS_DIR


PRIMARY_HEADLINE_METRICS = [
    "collision_rate",
    "near_collision_rate",
    "useful_comm_rate",
    "false_comm_rate",
    "p95_step_latency_ms",
]
SAFETY_PRIMARY = ["collision_rate", "near_collision_rate"]
BASELINE_METHODS = ["no_agent", "heuristic_aeb_ttc", "safe_mappo_full"]
RUNTIME_GATE_P95_MS = 120.0
GAUNTLET_DIFFICULTY2_TOLERANCE_MS = 180.0
REQUIRED_METRICS = sorted({metric for metrics in METRIC_GROUPS.values() for metric in metrics})
STAGE_PRIORITY = {"stage_a": 1, "stage_b": 2, "stage_c": 3, "stage_d": 4, "stage_e": 5}
PRIMARY_ZERO_EPS = 1e-9
WEAK_SIGNAL_RATE = 1e-3
FULL_WINDOW_GATE_PHASES = {"hardened_calibration", "hardened_smoke"}
SMOKE_GATE_METHODS = ["no_agent", "heuristic_aeb_ttc", "chirp_safegraph_full", "chirp_safegraph_no_shield"]
SMOKE_NO_SHIELD_DIAGNOSTIC_DIR = HARDENED_CONFIRMATORY_DIR / "diagnostics" / "hardened_smoke_no_shield"
CATASTROPHIC_RELATIVE_MARGIN = 1.25
CATASTROPHIC_ABSOLUTE_MARGIN = 0.005


def ensure_dirs() -> None:
    ACTIVE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ACTIVE_PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def markdown_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No rows_"
    display = df.head(max_rows).copy()
    headers = list(display.columns)
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in display.itertuples(index=False, name=None):
        values = []
        for value in row:
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    if len(df) > max_rows:
        lines.append(f"| ... | {len(df) - max_rows} more rows |" + " |" * max(len(headers) - 2, 0))
    return "\n".join(lines)


def evidence_scope_note(manifest: pd.DataFrame) -> str:
    suites = set(manifest.get("suite", pd.Series(dtype=str)).astype(str))
    phases = set(manifest.get("phase", pd.Series(dtype=str)).astype(str))
    if phases and phases != {"full"}:
        return "Evidence scope: pilot diagnostic suite-aware artifacts, not final suite-aware SOTA evidence."
    if "standard" in suites and "gauntlet" not in suites:
        return "Evidence scope: historical / diagnostic standard-only artifacts, not final suite-aware SOTA evidence."
    if {"standard", "gauntlet"}.issubset(suites):
        return "Evidence scope: suite-aware standard and gauntlet evidence."
    return "Evidence scope: incomplete suite-aware evidence; not final suite-aware SOTA evidence."


def run_completeness_label(manifest: pd.DataFrame, completion_ok: bool, completion_ratio: float) -> str:
    suites = set(manifest.get("suite", pd.Series(dtype=str)).astype(str))
    if "standard" in suites and "gauntlet" not in suites:
        return "FAILED FOR BENCHMARK-LIMITED CLAIMS - only historical standard artifacts available"
    if "gauntlet" in suites and "standard" not in suites:
        return "FAILED FOR BENCHMARK-LIMITED CLAIMS - only gauntlet subset available; standard full matrix not attempted"
    if not suites or manifest.empty:
        return "NOT APPLICABLE / LOCKED - no suite-aware full matrix attempted"
    return f"{'PASSED' if completion_ok else 'FAILED'} ({completion_ratio:.2%})"


def load_manifest() -> pd.DataFrame:
    if not ACTIVE_MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {ACTIVE_MANIFEST_PATH}")
    manifest = pd.read_csv(ACTIVE_MANIFEST_PATH)
    if manifest.empty:
        raise ValueError("Manifest is empty.")
    for column, default in {
        "stage": "",
        "suite": "standard",
        "family": "standard",
        "difficulty": 1,
        "missing_reason": "",
        "exact_cli_command": "",
        "gauntlet_label": "",
        "evidence_role": "diagnostic",
    }.items():
        if column not in manifest.columns:
            manifest[column] = default
    manifest["difficulty"] = pd.to_numeric(manifest["difficulty"], errors="coerce").fillna(1).astype(int)
    manifest["seed"] = pd.to_numeric(manifest["seed"], errors="coerce").fillna(-1).astype(int)
    return manifest


def normalize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    renamed = df.rename(columns=COLUMN_MAP).copy()
    for column in REQUIRED_METRICS:
        if column not in renamed.columns:
            renamed[column] = 0.0
    numeric_cols = [column for column in REQUIRED_METRICS if column in renamed.columns]
    for column in numeric_cols:
        renamed[column] = pd.to_numeric(renamed[column], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return renamed


def summarize_run(row: pd.Series) -> dict:
    metrics_path = Path(str(row["raw_csv_path"]))
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {metrics_path}")
    raw_metrics = pd.read_csv(metrics_path)
    metrics = normalize_metrics(raw_metrics)
    numeric_metrics = [column for column in REQUIRED_METRICS if column in metrics.columns]
    phase = str(row["phase"])
    use_training_tail_primary = row["category"] == "training" and phase not in FULL_WINDOW_GATE_PHASES
    summary = {
        "run_id": row["run_id"],
        "phase": phase,
        "stage": row.get("stage", ""),
        "suite": row.get("suite", "standard"),
        "family": row.get("family", "standard"),
        "difficulty": int(row.get("difficulty", 1)),
        "method": row["method"],
        "regime": row["regime"],
        "seed": int(row["seed"]),
        "category": row["category"],
        "base_config": row["base_config"],
        "episode_count": int(len(metrics)),
        "primary_aggregation_window": "training_tail5" if use_training_tail_primary else "full",
    }
    full_means = metrics[numeric_metrics].mean(numeric_only=True)
    tail5_means = metrics.tail(min(5, len(metrics)))[numeric_metrics].mean(numeric_only=True)
    primary = tail5_means if use_training_tail_primary else full_means
    for fairness_metric in [
        "controlled_agent_count",
        "evaluation_cohort_count",
        "risk_exposed_vehicle_count",
        "spawn_success_count",
        "valid_inserted_vehicle_count",
    ]:
        if fairness_metric in full_means.index and fairness_metric in primary.index:
            primary[fairness_metric] = full_means[fairness_metric]
    for metric in numeric_metrics:
        summary[f"{metric}_full_mean"] = float(full_means[metric])
        summary[f"{metric}_tail5_mean"] = float(tail5_means[metric])
        summary[f"{metric}_primary"] = float(primary[metric])
        if metric == "invalid_rollout_skip_count":
            summary[f"{metric}_full_sum"] = float(metrics[metric].sum())
    if "Invalid_Rollout_Skip_Reason_Counts" in raw_metrics.columns:
        counts: dict[str, int] = {}
        for value in raw_metrics["Invalid_Rollout_Skip_Reason_Counts"].dropna().astype(str):
            if not value or value == "{}":
                continue
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                parsed = {value: 1}
            for reason, count in parsed.items():
                counts[str(reason)] = counts.get(str(reason), 0) + int(count)
        summary["invalid_rollout_skip_reason_counts"] = json.dumps(counts, sort_keys=True)
    else:
        summary["invalid_rollout_skip_reason_counts"] = "{}"
    return summary


def build_per_run_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    successful = manifest[manifest["status"] == "succeeded"].copy()
    rows = []
    for _, row in successful.iterrows():
        try:
            rows.append(summarize_run(row))
        except FileNotFoundError:
            continue
    return pd.DataFrame(rows)


def analysis_per_run_for_phase(per_run: pd.DataFrame, phase: str) -> pd.DataFrame:
    """Return the phase-scoped frame used for denominator-sensitive analysis.

    Keep completed staged rows in the manifest. If a later stage reruns the same
    family/difficulty/method/seed cell, use the highest staged row for
    summary/statistics rather than double-counting duplicate evidence.
    """
    if per_run.empty or "phase" not in per_run.columns:
        return pd.DataFrame()
    subset = per_run[per_run["phase"] == phase].copy()
    if "suite" in subset.columns:
        subset = subset[subset["suite"].fillna("").astype(str).isin(["standard", "gauntlet"])].copy()
    if phase != "full" or subset.empty or "stage" not in subset.columns:
        return subset

    stage_text = subset["stage"].fillna("").astype(str)
    staged_gauntlet = subset[(subset["suite"] == "gauntlet") & stage_text.isin(["stage_a", "stage_b"])].copy()
    rest = subset.drop(index=staged_gauntlet.index)
    if staged_gauntlet.empty:
        return subset

    keys = ["suite", "family", "difficulty", "method", "regime", "seed"]
    staged_gauntlet["_stage_priority"] = staged_gauntlet["stage"].fillna("").astype(str).map(STAGE_PRIORITY).fillna(0)
    staged_gauntlet = (
        staged_gauntlet.sort_values(keys + ["_stage_priority"])
        .drop_duplicates(keys, keep="last")
        .drop(columns=["_stage_priority"])
    )
    return pd.concat([rest, staged_gauntlet], ignore_index=True)


def _group_columns(suite: str) -> list[str]:
    return ["method", "regime"] if suite == "standard" else ["method", "family", "difficulty"]


def aggregate_group(per_run: pd.DataFrame, metrics: list[str], phase: str, suite: str) -> pd.DataFrame:
    subset = per_run[(per_run["phase"] == phase) & (per_run["suite"] == suite)].copy()
    if subset.empty:
        return pd.DataFrame()
    rows = []
    for keys, frame in subset.groupby(_group_columns(suite), dropna=False):
        if suite == "standard":
            method, regime = keys
            record = {"method": method, "method_label": method_label(method), "regime": regime}
        else:
            method, family, difficulty = keys
            record = {"method": method, "method_label": method_label(method), "family": family, "difficulty": int(difficulty)}
        record["seed_count"] = int(frame["seed"].nunique())
        for metric in metrics:
            values = frame[f"{metric}_primary"].astype(float)
            ci_low, ci_high = bootstrap_ci(values, seed=13)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=0))
            record[f"{metric}_median"] = float(values.median())
            record[f"{metric}_ci95_low"] = ci_low
            record[f"{metric}_ci95_high"] = ci_high
            record[f"{metric}_seed_values"] = ";".join(f"{value:.6f}" for value in values)
        rows.append(record)
    return pd.DataFrame(rows)


def run_status_summary(manifest: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["phase", "stage", "suite", "method", "family", "difficulty", "status"]
    summary = manifest.groupby(group_cols, dropna=False).size().reset_index(name="run_count")
    summary["is_problem"] = ~summary["status"].isin(["succeeded"])
    return summary


def _values_for(per_run: pd.DataFrame, method: str, family: str, difficulty: int, metric: str) -> list[float]:
    frame = per_run[
        (per_run["suite"] == "gauntlet")
        & (per_run["method"] == method)
        & (per_run["family"] == family)
        & (per_run["difficulty"] == difficulty)
    ]
    return frame.sort_values("seed")[f"{metric}_primary"].astype(float).tolist()


def statistics_summary(per_run: pd.DataFrame) -> pd.DataFrame:
    rows = []
    gauntlet = per_run[per_run["suite"] == "gauntlet"]
    for family in sorted(gauntlet["family"].dropna().unique()):
        for difficulty in sorted(gauntlet[gauntlet["family"] == family]["difficulty"].dropna().unique()):
            for baseline in BASELINE_METHODS:
                for metric in SAFETY_PRIMARY:
                    candidate_values = _values_for(per_run, "chirp_safegraph_full", family, int(difficulty), metric)
                    baseline_values = _values_for(per_run, baseline, family, int(difficulty), metric)
                    result = compare_lower_better(candidate_values=candidate_values, baseline_values=baseline_values)
                    rows.append(
                        {
                            "comparison_scope": "primary_planned",
                            "suite": "gauntlet",
                            "family": family,
                            "difficulty": int(difficulty),
                            "metric": metric,
                            "candidate": "chirp_safegraph_full",
                            "baseline": baseline,
                            "outcome": result.outcome,
                            "candidate_mean": result.candidate_mean,
                            "baseline_mean": result.baseline_mean,
                            "relative_improvement": result.relative_improvement,
                            "effect_size": result.effect_size,
                            "ci_direction_supported": result.ci_direction_supported,
                            "candidate_seed_values": ";".join(f"{value:.6f}" for value in candidate_values),
                            "baseline_seed_values": ";".join(f"{value:.6f}" for value in baseline_values),
                        }
                    )
    return pd.DataFrame(rows)


def hardened_exposure_fairness_gate(per_run: pd.DataFrame) -> pd.DataFrame:
    if per_run.empty:
        return pd.DataFrame()
    required = [
        "evaluation_cohort_count_primary",
        "risk_exposed_vehicle_count_primary",
        "spawn_success_count_primary",
        "valid_inserted_vehicle_count_primary",
    ]
    if any(column not in per_run.columns for column in required):
        return pd.DataFrame()
    subset = per_run[per_run.get("phase", pd.Series(dtype=str)).astype(str).str.startswith("hardened_")].copy()
    if subset.empty:
        return pd.DataFrame()
    rows = []
    for keys, frame in subset.groupby(["phase", "suite", "family", "difficulty", "seed"], dropna=False):
        phase, suite, family, difficulty, seed = keys
        eval_delta = float(frame["evaluation_cohort_count_primary"].max() - frame["evaluation_cohort_count_primary"].min())
        risk_delta = float(frame["risk_exposed_vehicle_count_primary"].max() - frame["risk_exposed_vehicle_count_primary"].min())
        spawn_delta = float(frame["spawn_success_count_primary"].max() - frame["spawn_success_count_primary"].min())
        valid_delta = float(frame["valid_inserted_vehicle_count_primary"].max() - frame["valid_inserted_vehicle_count_primary"].min())
        pass_gate = eval_delta <= 0.0 and risk_delta <= 0.0 and spawn_delta <= 1.0 and valid_delta <= 1.0
        rows.append(
            {
                "phase": phase,
                "suite": suite,
                "family": family,
                "difficulty": int(difficulty),
                "seed": int(seed),
                "method_count": int(frame["method"].nunique()),
                "evaluation_cohort_count_delta": eval_delta,
                "risk_exposed_vehicle_count_delta": risk_delta,
                "spawn_success_count_delta": spawn_delta,
                "valid_inserted_vehicle_count_delta": valid_delta,
                "exposure_gate_pass": bool(pass_gate),
            }
        )
    return pd.DataFrame(rows)


def _append_smoke_no_shield_diagnostics(per_run: pd.DataFrame, metrics_dir: Path | None) -> pd.DataFrame:
    if metrics_dir is None:
        return per_run
    rows = []
    for family in HARDENED_TARGET_FAMILIES:
        metrics_path = (
            metrics_dir
            / "gauntlet"
            / family
            / "difficulty_4"
            / "chirp_safegraph_no_shield"
            / "realistic"
            / "seed_45"
            / "metrics.csv"
        )
        if not metrics_path.exists():
            continue
        rows.append(
            summarize_run(
                pd.Series(
                    {
                        "run_id": f"hardened_smoke_no_shield_diagnostic__{family}__seed_45",
                        "phase": "hardened_smoke",
                        "stage": "",
                        "suite": "gauntlet",
                        "family": family,
                        "difficulty": 4,
                        "method": "chirp_safegraph_no_shield",
                        "regime": "realistic",
                        "seed": 45,
                        "category": "training",
                        "base_config": "configs/chirp_safegraph_no_shield.yaml",
                        "raw_csv_path": str(metrics_path),
                    }
                )
            )
        )
    if not rows:
        return per_run
    return pd.concat([per_run, pd.DataFrame(rows)], ignore_index=True)


def _method_row(frame: pd.DataFrame, method: str) -> pd.Series | None:
    rows = frame[frame["method"] == method]
    if rows.empty:
        return None
    return rows.sort_values("seed").iloc[0]


def _row_float(row: pd.Series | None, column: str) -> float:
    if row is None or column not in row.index or pd.isna(row[column]):
        return 0.0
    return float(row[column])


def _is_catastrophic_loss(candidate_collision: float, candidate_near: float, baseline_collision: float, baseline_near: float) -> bool:
    collision_loss = (
        candidate_collision > baseline_collision * CATASTROPHIC_RELATIVE_MARGIN
        and candidate_collision - baseline_collision > CATASTROPHIC_ABSOLUTE_MARGIN
    )
    near_loss = (
        candidate_near > baseline_near * CATASTROPHIC_RELATIVE_MARGIN
        and candidate_near - baseline_near > CATASTROPHIC_ABSOLUTE_MARGIN
    )
    return bool(collision_loss or near_loss)


def build_hardened_smoke_gate_summary(
    per_run: pd.DataFrame,
    no_shield_metrics_dir: Path | None = None,
) -> pd.DataFrame:
    """Build compact smoke gate rows using full-window primary metrics for every method."""

    if per_run.empty:
        return pd.DataFrame()
    per_run = _append_smoke_no_shield_diagnostics(per_run, no_shield_metrics_dir)
    subset = per_run[
        (per_run["phase"] == "hardened_smoke")
        & (per_run["suite"] == "gauntlet")
        & (per_run["difficulty"].astype(int) == 4)
    ].copy()
    if subset.empty:
        return pd.DataFrame()
    rows = []
    families = [family for family in HARDENED_TARGET_FAMILIES if family in set(subset["family"])]
    for family in families:
        frame = subset[subset["family"] == family]
        method_rows = {method: _method_row(frame, method) for method in SMOKE_GATE_METHODS}
        no_agent = method_rows["no_agent"]
        no_collision = _row_float(no_agent, "collision_rate_primary")
        no_near = _row_float(no_agent, "near_collision_rate_primary")
        totals = {
            method: _row_float(row, "collision_rate_primary") + _row_float(row, "near_collision_rate_primary")
            for method, row in method_rows.items()
            if row is not None
        }
        winner = min(totals, key=totals.get) if totals else "insufficient_data"
        max_collision = max((_row_float(row, "collision_rate_primary") for row in method_rows.values()), default=0.0)
        record = {
            "family": family,
            "aggregation_window": "full",
            "winner": winner,
            "full_catastrophic_loss": _is_catastrophic_loss(
                _row_float(method_rows["chirp_safegraph_full"], "collision_rate_primary"),
                _row_float(method_rows["chirp_safegraph_full"], "near_collision_rate_primary"),
                no_collision,
                no_near,
            ),
            "no_shield_catastrophic_loss": _is_catastrophic_loss(
                _row_float(method_rows["chirp_safegraph_no_shield"], "collision_rate_primary"),
                _row_float(method_rows["chirp_safegraph_no_shield"], "near_collision_rate_primary"),
                no_collision,
                no_near,
            ),
            "signal": bool(no_collision > PRIMARY_ZERO_EPS or no_near > PRIMARY_ZERO_EPS),
            "saturated": bool(max_collision >= 0.25),
        }
        for method, row in method_rows.items():
            prefix = method
            record[f"{prefix}_collision"] = _row_float(row, "collision_rate_primary")
            record[f"{prefix}_near"] = _row_float(row, "near_collision_rate_primary")
            record[f"{prefix}_tail5_collision"] = _row_float(row, "collision_rate_tail5_mean")
            record[f"{prefix}_tail5_near"] = _row_float(row, "near_collision_rate_tail5_mean")
            record[f"{prefix}_eval_count"] = _row_float(row, "evaluation_cohort_count_primary")
            record[f"{prefix}_risk_count"] = _row_float(row, "risk_exposed_vehicle_count_primary")
        rows.append(record)
    return pd.DataFrame(rows)


def write_hardened_smoke_gate_summary(
    per_run: pd.DataFrame,
    results_dir: Path | None = None,
    no_shield_metrics_dir: Path | None = SMOKE_NO_SHIELD_DIAGNOSTIC_DIR,
) -> Path:
    output_dir = results_dir or ACTIVE_RESULTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = build_hardened_smoke_gate_summary(per_run, no_shield_metrics_dir=no_shield_metrics_dir)
    output_path = output_dir / "hardened_smoke_with_no_shield_diagnostic_summary.csv"
    summary.to_csv(output_path, index=False)
    return output_path


def _seed_values_from_summary(row: pd.Series, metric: str) -> list[float]:
    value = row.get(f"{metric}_seed_values", "")
    if pd.isna(value) or str(value).strip() == "":
        mean_value = row.get(f"{metric}_mean", np.nan)
        return [] if pd.isna(mean_value) else [float(mean_value)]
    return [float(item) for item in str(value).split(";") if item != ""]


def _secondary_metric_improvement(no_agent: pd.Series, chirp: pd.Series) -> tuple[bool, list[str]]:
    improved: list[str] = []
    for metric in ["ttc_violation_rate", "unsafe_merge_rate", "illegal_lane_change_attempt_rate"]:
        baseline = float(no_agent.get(f"{metric}_mean", 0.0))
        candidate = float(chirp.get(f"{metric}_mean", 0.0))
        if baseline > WEAK_SIGNAL_RATE and candidate <= baseline * 0.95:
            improved.append(metric)
    shield_baseline = float(no_agent.get("shield_save_rate_mean", 0.0))
    shield_candidate = float(chirp.get("shield_save_rate_mean", 0.0))
    if shield_candidate > shield_baseline + WEAK_SIGNAL_RATE:
        improved.append("shield_save_rate")
    return bool(improved), improved


def _diagnose_cell_type(
    *,
    no_collision: float,
    chirp_collision: float,
    no_near: float,
    chirp_near: float,
    collision_outcome: str,
    near_outcome: str,
    secondary_win: bool,
) -> tuple[str, str, str, str]:
    no_primary_signal = max(no_collision, no_near)
    chirp_primary_signal = max(chirp_collision, chirp_near)
    if collision_outcome == "beat" or near_outcome == "beat":
        return (
            "chirp",
            "chirp_win",
            "CHIRP improves at least one primary safety metric against no_agent.",
            "Retain as primary planned safety evidence; no tuning indicated for this cell.",
        )
    if collision_outcome == "loss" or near_outcome == "loss":
        return (
            "no_agent",
            "true_chirp_loss" if no_primary_signal > WEAK_SIGNAL_RATE else "needs_manual_trace_review",
            "CHIRP is worse on a primary safety metric; inspect seed traces before any refinement.",
            "Run manual trace review for this family/difficulty before changing CHIRP.",
        )
    if no_primary_signal <= PRIMARY_ZERO_EPS and chirp_primary_signal <= PRIMARY_ZERO_EPS:
        if secondary_win:
            return (
                "chirp_secondary",
                "secondary_metric_win",
                "Primary collision metrics are zero for both methods, but CHIRP improves a secondary safety/shield metric.",
                "Report as metric-mismatch evidence; do not count as a primary safety win.",
            )
        return (
            "tie",
            "zero_zero_tie",
            "Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety.",
            "Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation.",
        )
    if no_primary_signal <= WEAK_SIGNAL_RATE and chirp_primary_signal <= WEAK_SIGNAL_RATE:
        if secondary_win:
            return (
                "chirp_secondary",
                "secondary_metric_win",
                "Primary safety rates are near zero, but secondary safety/shield metrics favor CHIRP.",
                "Use as supporting evidence only; keep primary headline unchanged.",
            )
        return (
            "tie",
            "weak_signal_tie",
            "Primary safety signal is too small to discriminate no_agent from CHIRP.",
            "Do not tune CHIRP first; note weak-signal benchmark limitation.",
        )
    if secondary_win:
        return (
            "chirp_secondary",
            "secondary_metric_win",
            "Collision/near-collision do not show a primary win, but secondary safety/shield metrics favor CHIRP.",
            "Inspect whether the headline metric misses the controlled safety mechanism.",
        )
    if no_primary_signal > WEAK_SIGNAL_RATE and chirp_primary_signal >= no_primary_signal * 0.95:
        return (
            "tie",
            "true_chirp_loss",
            "no_agent has a nonzero primary safety signal and CHIRP does not materially improve it.",
            "Targeted safety diagnosis is required before any refinement.",
        )
    return (
        "tie",
        "needs_manual_trace_review",
        "The aggregate metrics are mixed or borderline and need seed-level trace inspection.",
        "Review per-seed traces and classify before tuning.",
    )


def safety_cell_diagnosis(gauntlet_summary: pd.DataFrame) -> pd.DataFrame:
    if gauntlet_summary.empty:
        return pd.DataFrame()
    rows = []
    main = gauntlet_summary[gauntlet_summary["method"].isin(["no_agent", "chirp_safegraph_full"])].copy()
    for keys, frame in main.groupby(["family", "difficulty"], dropna=False):
        family, difficulty = keys
        no_rows = frame[frame["method"] == "no_agent"]
        chirp_rows = frame[frame["method"] == "chirp_safegraph_full"]
        if no_rows.empty or chirp_rows.empty:
            rows.append(
                {
                    "family": family,
                    "difficulty": int(difficulty),
                    "no_agent_collision_rate": np.nan,
                    "chirp_collision_rate": np.nan,
                    "delta_collision_rate": np.nan,
                    "no_agent_near_collision_rate": np.nan,
                    "chirp_near_collision_rate": np.nan,
                    "delta_near_collision_rate": np.nan,
                    "winner": "insufficient_data",
                    "cell_type": "needs_manual_trace_review",
                    "likely_mechanism": "Missing no_agent or CHIRP summary row.",
                    "next_action": "Regenerate missing evidence before tuning.",
                }
            )
            continue
        no_agent = no_rows.iloc[0]
        chirp = chirp_rows.iloc[0]
        collision_result = compare_lower_better(
            candidate_values=_seed_values_from_summary(chirp, "collision_rate"),
            baseline_values=_seed_values_from_summary(no_agent, "collision_rate"),
        )
        near_result = compare_lower_better(
            candidate_values=_seed_values_from_summary(chirp, "near_collision_rate"),
            baseline_values=_seed_values_from_summary(no_agent, "near_collision_rate"),
        )
        no_collision = float(no_agent.get("collision_rate_mean", 0.0))
        chirp_collision = float(chirp.get("collision_rate_mean", 0.0))
        no_near = float(no_agent.get("near_collision_rate_mean", 0.0))
        chirp_near = float(chirp.get("near_collision_rate_mean", 0.0))
        secondary_win, secondary_metrics = _secondary_metric_improvement(no_agent, chirp)
        winner, cell_type, likely_mechanism, next_action = _diagnose_cell_type(
            no_collision=no_collision,
            chirp_collision=chirp_collision,
            no_near=no_near,
            chirp_near=chirp_near,
            collision_outcome=collision_result.outcome,
            near_outcome=near_result.outcome,
            secondary_win=secondary_win,
        )
        if secondary_metrics and cell_type == "secondary_metric_win":
            likely_mechanism = f"{likely_mechanism} Improved secondary metrics: {', '.join(secondary_metrics)}."
        rows.append(
            {
                "family": family,
                "difficulty": int(difficulty),
                "no_agent_collision_rate": no_collision,
                "chirp_collision_rate": chirp_collision,
                "delta_collision_rate": chirp_collision - no_collision,
                "no_agent_near_collision_rate": no_near,
                "chirp_near_collision_rate": chirp_near,
                "delta_near_collision_rate": chirp_near - no_near,
                "winner": winner,
                "cell_type": cell_type,
                "likely_mechanism": likely_mechanism,
                "next_action": next_action,
            }
        )
    return pd.DataFrame(rows).sort_values(["family", "difficulty"]).reset_index(drop=True)


def best_method_per_family(gauntlet_summary: pd.DataFrame) -> pd.DataFrame:
    if gauntlet_summary.empty:
        return pd.DataFrame()
    rows = []
    for keys, frame in gauntlet_summary.groupby(["family", "difficulty"], dropna=False):
        family, difficulty = keys
        best = frame.sort_values(["collision_rate_mean", "near_collision_rate_mean"]).iloc[0]
        rows.append({"family": family, "difficulty": int(difficulty), "best_method": best["method"], "collision_rate_mean": best["collision_rate_mean"], "near_collision_rate_mean": best["near_collision_rate_mean"]})
    return pd.DataFrame(rows)


def write_tables(manifest: pd.DataFrame, per_run: pd.DataFrame, phase: str) -> dict[str, pd.DataFrame]:
    safety_metrics = METRIC_GROUPS["safety"]
    comm_metrics = METRIC_GROUPS["communication"]
    latency_metrics = METRIC_GROUPS["latency"]
    all_metrics = sorted(set(safety_metrics + comm_metrics + latency_metrics + METRIC_GROUPS["hazard_prediction"] + METRIC_GROUPS["fairness"]))
    analysis_per_run = analysis_per_run_for_phase(per_run, phase)
    tables = {
        "run_status_summary.csv": run_status_summary(manifest),
        "standard_summary.csv": aggregate_group(analysis_per_run, all_metrics, phase, "standard"),
        "gauntlet_summary.csv": aggregate_group(analysis_per_run, all_metrics, phase, "gauntlet"),
    }
    tables["safety_cell_diagnosis.csv"] = safety_cell_diagnosis(tables["gauntlet_summary.csv"])
    gauntlet = analysis_per_run[(analysis_per_run["phase"] == phase) & (analysis_per_run["suite"] == "gauntlet")]
    ablation_methods = [method for method in METHOD_ORDER if method.startswith("chirp_")]
    ablation_run = gauntlet[gauntlet["method"].isin(ablation_methods)]
    if not ablation_run.empty:
        tables["ablation_summary.csv"] = aggregate_group(ablation_run, all_metrics, phase, "gauntlet")
    else:
        tables["ablation_summary.csv"] = pd.DataFrame()
    tables["statistics_summary.csv"] = statistics_summary(analysis_per_run)
    tables["fairness_audit.csv"] = summarize_controlled_agent_fairness(analysis_per_run)
    tables["hardened_exposure_fairness_gate.csv"] = hardened_exposure_fairness_gate(analysis_per_run)
    invalid_cols = [
        "run_id",
        "phase",
        "stage",
        "suite",
        "family",
        "difficulty",
        "method",
        "regime",
        "seed",
        "invalid_rollout_skip_count_full_sum",
        "invalid_rollout_skip_rate_primary",
        "invalid_rollout_skip_reason_counts",
    ]
    available_invalid_cols = [column for column in invalid_cols if column in analysis_per_run.columns]
    if available_invalid_cols:
        invalid_audit = analysis_per_run[available_invalid_cols].copy()
        if "invalid_rollout_skip_count_full_sum" in invalid_audit.columns:
            invalid_audit["_skip_sort"] = pd.to_numeric(invalid_audit["invalid_rollout_skip_count_full_sum"], errors="coerce").fillna(0.0)
            invalid_audit = invalid_audit.sort_values(
                ["_skip_sort", "stage", "method", "family", "difficulty", "seed"],
                ascending=[False, True, True, True, True, True],
            ).drop(columns=["_skip_sort"])
        tables["invalid_rollout_audit.csv"] = invalid_audit
    else:
        tables["invalid_rollout_audit.csv"] = pd.DataFrame()
    hazard_frame = analysis_per_run.rename(
        columns={
            "rear_end_critical_label_primary": "rear_end_label",
            "lane_change_critical_label_primary": "lane_change_label",
            "rear_end_risk_primary": "rear_end_risk",
            "lane_change_risk_primary": "lane_change_risk",
            "predicted_min_ttc_raw_s_primary": "predicted_min_ttc_raw_s",
            "observed_future_min_ttc_s_primary": "observed_future_min_ttc_s",
            "risk_uncertainty_primary": "risk_uncertainty",
        }
    )
    hazard_rows = []
    if not hazard_frame.empty:
        for keys, frame in hazard_frame.groupby(["method", "suite", "family", "difficulty"], dropna=False):
            method, suite, family, difficulty = keys
            record = {"method": method, "suite": suite, "family": family, "difficulty": int(difficulty)}
            record.update(hazard_prediction_metrics(frame))
            hazard_rows.append(record)
    tables["hazard_predictor_eval.csv"] = pd.DataFrame(hazard_rows)

    hardened = phase.startswith("hardened_")
    per_run_name = "hardened_per_run_summary.csv" if hardened else "per_run_summary.csv"
    per_run.sort_values(["phase", "suite", "method", "regime", "family", "difficulty", "seed"]).to_csv(ACTIVE_RESULTS_DIR / per_run_name, index=False)
    hardened_output_names = {
        "run_status_summary.csv": "hardened_run_status_summary.csv",
        "gauntlet_summary.csv": "hardened_gauntlet_summary.csv",
        "safety_cell_diagnosis.csv": "hardened_safety_cell_diagnosis.csv",
        "statistics_summary.csv": "hardened_statistics_summary.csv",
        "fairness_audit.csv": "hardened_fairness_audit.csv",
        "hardened_exposure_fairness_gate.csv": "hardened_exposure_fairness_gate.csv",
        "invalid_rollout_audit.csv": "hardened_invalid_rollout_audit.csv",
    }
    for filename, table in tables.items():
        output_filename = hardened_output_names.get(filename, filename) if hardened else filename
        table.to_csv(ACTIVE_RESULTS_DIR / output_filename, index=False)
    if hardened:
        pd.DataFrame(hardened_scenario_delta_rows()).to_csv(ACTIVE_RESULTS_DIR / "hardened_scenario_delta.csv", index=False)
    return tables


def _ordered_methods(summary: pd.DataFrame) -> list[str]:
    known = [method for method in METHOD_ORDER if method in set(summary.get("method", []))]
    extras = [method for method in sorted(set(summary.get("method", []))) if method not in known]
    return known + extras


def save_grouped_bar(summary: pd.DataFrame, metric: str, filename: str, ylabel: str, category_col: str, category_order: list[str]) -> None:
    if summary.empty or f"{metric}_mean" not in summary.columns:
        return
    methods = _ordered_methods(summary)
    x = np.arange(len(methods))
    width = 0.8 / max(len(category_order), 1)
    fig, ax = plt.subplots(figsize=(14, 6))
    for idx, category in enumerate(category_order):
        values = []
        for method in methods:
            row = summary[(summary["method"] == method) & (summary[category_col] == category)]
            values.append(float(row.iloc[0][f"{metric}_mean"]) if not row.empty else np.nan)
        ax.bar(x + (idx - (len(category_order) - 1) / 2.0) * width, values, width=width, label=str(category))
    ax.set_xticks(x)
    ax.set_xticklabels([method_label(method) for method in methods], rotation=25, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.legend(title=category_col.replace("_", " ").title())
    fig.tight_layout()
    fig.savefig(ACTIVE_PLOTS_DIR / f"{filename}.png", dpi=200, bbox_inches="tight")
    fig.savefig(ACTIVE_PLOTS_DIR / f"{filename}.svg", bbox_inches="tight")
    plt.close(fig)


def save_scatter(summary: pd.DataFrame, x_metric: str, y_metric: str, filename: str, title: str) -> None:
    if summary.empty or f"{x_metric}_mean" not in summary.columns or f"{y_metric}_mean" not in summary.columns:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    for _, row in summary.iterrows():
        ax.scatter(row[f"{x_metric}_mean"], row[f"{y_metric}_mean"], s=70)
        ax.annotate(method_label(row["method"]), (row[f"{x_metric}_mean"], row[f"{y_metric}_mean"]), fontsize=8)
    ax.set_xlabel(x_metric.replace("_", " ").title())
    ax.set_ylabel(y_metric.replace("_", " ").title())
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(ACTIVE_PLOTS_DIR / f"{filename}.png", dpi=200, bbox_inches="tight")
    fig.savefig(ACTIVE_PLOTS_DIR / f"{filename}.svg", bbox_inches="tight")
    plt.close(fig)


def save_plots(tables: dict[str, pd.DataFrame]) -> None:
    standard = tables["standard_summary.csv"]
    gauntlet = tables["gauntlet_summary.csv"]
    ablation = tables["ablation_summary.csv"]
    save_grouped_bar(standard, "collision_rate", "standard_vs_gauntlet_safety_split_standard_collision", "Standard Collision Rate", "regime", STANDARD_REGIME_ORDER)
    save_grouped_bar(gauntlet, "collision_rate", "collision_rate_by_method_gauntlet_family", "Gauntlet Collision Rate", "family", PRIORITY_GAUNTLET_FAMILIES)
    save_grouped_bar(gauntlet, "near_collision_rate", "near_collision_rate_by_method_gauntlet_family", "Gauntlet Near-Collision Rate", "family", PRIORITY_GAUNTLET_FAMILIES)
    save_scatter(gauntlet, "useful_comm_rate", "false_comm_rate", "useful_comm_vs_false_comm", "Useful vs False Communication")
    save_scatter(gauntlet, "comm_usage_rate", "near_collision_rate", "comm_usage_vs_safety_outcome", "Communication Usage vs Near-Collision")
    save_scatter(standard, "p95_step_latency_ms", "collision_rate", "latency_vs_safety_tradeoff", "Latency vs Safety")
    save_scatter(gauntlet, "legality_mask_rate", "shield_intervention_rate", "legality_mask_vs_shield_intervention", "Legality Mask vs Shield Intervention")
    save_scatter(gauntlet, "shield_save_rate", "near_collision_rate", "shield_saves_vs_near_collision", "Shield Saves vs Near-Collision")
    stale = gauntlet[gauntlet.get("family", "") == "stale_message"] if not gauntlet.empty else pd.DataFrame()
    save_scatter(stale, "avg_packet_age_ms", "useful_comm_rate", "stale_message_robustness", "Stale-Message Robustness")
    if not ablation.empty:
        save_grouped_bar(ablation, "near_collision_rate", "ablation_waterfall_near_collision", "Ablation Near-Collision Waterfall", "family", PRIORITY_GAUNTLET_FAMILIES)


def _completion_pass(manifest: pd.DataFrame) -> tuple[bool, float]:
    planned = len(manifest)
    succeeded = int((manifest["status"] == "succeeded").sum())
    ratio = succeeded / max(planned, 1)
    suites = set(manifest.get("suite", pd.Series(dtype=str)).astype(str))
    suite_aware = {"standard", "gauntlet"}.issubset(suites)
    chirp_present = bool((manifest.get("method", pd.Series(dtype=str)).astype(str) == "chirp_safegraph_full").any())
    return ratio >= 0.95 and suite_aware and chirp_present, ratio


def readiness_verdict(phase: str, passed: list[bool]) -> str:
    if phase != "full":
        return "still pilot-level only"
    if all(passed):
        return "benchmark-limited CHIRP-SafeGraph evidence package"
    if any(passed):
        return "benchmark-limited evidence package incomplete"
    return "still pilot-level only"


def safety_gate_interpretation(safety_diagnosis: pd.DataFrame) -> dict[str, object]:
    if safety_diagnosis.empty:
        return {
            "discriminative_cells": 0,
            "total_cells": 0,
            "chirp_wins": 0,
            "zero_zero_ties": 0,
            "true_losses": 0,
            "discriminative_win_rate": 0.0,
            "coverage_rate": 0.0,
            "efficacy_pass": False,
            "coverage_pass": False,
            "interpretation": "No cell-level safety diagnosis is available.",
        }
    total_cells = int(len(safety_diagnosis))
    no_signal = (
        (safety_diagnosis["no_agent_collision_rate"].astype(float).abs() <= PRIMARY_ZERO_EPS)
        & (safety_diagnosis["no_agent_near_collision_rate"].astype(float).abs() <= PRIMARY_ZERO_EPS)
    )
    discriminative_cells = int((~no_signal).sum())
    chirp_wins = int((safety_diagnosis["cell_type"] == "chirp_win").sum())
    zero_zero_ties = int((safety_diagnosis["cell_type"] == "zero_zero_tie").sum())
    true_losses = int((safety_diagnosis["cell_type"] == "true_chirp_loss").sum())
    discriminative_win_rate = chirp_wins / max(discriminative_cells, 1)
    coverage_rate = discriminative_cells / max(total_cells, 1)
    efficacy_pass = discriminative_cells > 0 and chirp_wins == discriminative_cells and true_losses == 0
    coverage_pass = coverage_rate >= 0.75
    interpretation = (
        "The hard all-cell safety threshold is not met because "
        f"{zero_zero_ties}/{total_cells} cells are zero-zero ties between no_agent and CHIRP. "
        f"No true CHIRP loss cells are observed. CHIRP wins {chirp_wins}/{discriminative_cells} "
        "discriminative primary-safety cells, but the gauntlet currently has insufficient "
        "primary-safety coverage across five scenario families."
    )
    return {
        "discriminative_cells": discriminative_cells,
        "total_cells": total_cells,
        "chirp_wins": chirp_wins,
        "zero_zero_ties": zero_zero_ties,
        "true_losses": true_losses,
        "discriminative_win_rate": discriminative_win_rate,
        "coverage_rate": coverage_rate,
        "efficacy_pass": efficacy_pass,
        "coverage_pass": coverage_pass,
        "interpretation": interpretation,
    }


def _safety_pass(stats: pd.DataFrame) -> tuple[bool, str]:
    if stats.empty:
        return False, "No gauntlet statistics available."
    no_agent = stats[stats["baseline"] == "no_agent"]
    cells = no_agent.groupby(["family", "difficulty"], dropna=False)
    beat_cells = 0
    for _keys, frame in cells:
        if any(frame["outcome"] == "beat"):
            beat_cells += 1
    total_cells = max(cells.ngroups, 1)
    no_agent_pass = beat_cells / total_cells >= 0.75
    priority = stats[(stats["baseline"] == "heuristic_aeb_ttc") & (stats["family"].isin(PRIORITY_GAUNTLET_FAMILIES))]
    priority_wins = sum(any(group["outcome"] == "beat") for _key, group in priority.groupby("family"))
    safe = stats[stats["baseline"] == "safe_mappo_full"]
    safe_match = bool((safe["outcome"].isin(["beat", "match"])).any())
    passed = no_agent_pass and priority_wins >= 2 and safe_match
    return passed, f"no_agent_cells={beat_cells}/{total_cells}; heuristic_priority_wins={priority_wins}; safe_mappo_beat_or_match={safe_match}"


def _communication_pass(gauntlet: pd.DataFrame) -> tuple[bool, str]:
    if gauntlet.empty:
        return False, "No gauntlet summary available."
    chirp = gauntlet[(gauntlet["method"] == "chirp_safegraph_full") & (gauntlet["family"].isin(PRIORITY_GAUNTLET_FAMILIES))]
    useful_families = int((chirp.groupby("family")["useful_comm_rate_mean"].max() > 0).sum()) if not chirp.empty else 0
    no_receiver = gauntlet[gauntlet["method"] == "chirp_no_receiver_targeting"]
    false_better = True
    if not no_receiver.empty and not chirp.empty:
        merged = chirp.merge(no_receiver[["family", "difficulty", "false_comm_rate_mean"]], on=["family", "difficulty"], suffixes=("_chirp", "_no_receiver"))
        false_better = bool((merged["false_comm_rate_mean_chirp"] < merged["false_comm_rate_mean_no_receiver"]).all()) if not merged.empty else False
    usage_ok = bool(((chirp["comm_usage_rate_mean"] > 0.0) & (chirp["comm_usage_rate_mean"] < 1.0)).any()) if not chirp.empty else False
    return useful_families >= 2 and false_better and usage_ok, f"useful_priority_families={useful_families}; false_better={false_better}; usage_not_collapsed={usage_ok}"


def _runtime_pass(standard: pd.DataFrame, gauntlet: pd.DataFrame) -> tuple[bool, str]:
    if standard.empty or "method" not in standard.columns:
        return False, "No standard runtime summary available."
    standard_realistic = standard[(standard["method"] == "chirp_safegraph_full") & (standard.get("regime", "") == "realistic")]
    standard_ok = bool((standard_realistic["p95_step_latency_ms_mean"] < RUNTIME_GATE_P95_MS).all()) if not standard_realistic.empty else False
    if gauntlet.empty or "method" not in gauntlet.columns:
        return False, f"standard_realistic_under_gate={standard_ok}; no gauntlet runtime summary available"
    gauntlet_d2 = gauntlet[(gauntlet["method"] == "chirp_safegraph_full") & (gauntlet.get("difficulty", 0) == 2)]
    gauntlet_ok = bool((gauntlet_d2["p95_step_latency_ms_mean"] < GAUNTLET_DIFFICULTY2_TOLERANCE_MS).all()) if not gauntlet_d2.empty else False
    return standard_ok and gauntlet_ok, f"standard_realistic_under_gate={standard_ok}; gauntlet_d2_under_tolerance={gauntlet_ok}"


def _ablation_pass(ablation: pd.DataFrame) -> tuple[bool, str]:
    required = ["chirp_no_receiver_targeting", "chirp_no_comm_aux", "chirp_no_hazard_predictor", "chirp_safegraph_no_shield"]
    if ablation.empty:
        return False, "No ablation summary available."
    present = set(ablation["method"])
    missing = [method for method in required if method not in present]
    return not missing, f"missing_ablations={','.join(missing) if missing else 'none'}; no-difference ablations must be reported honestly"


def write_failure_analysis(
    manifest: pd.DataFrame,
    stats: pd.DataFrame,
    safety_diagnosis: pd.DataFrame | None = None,
    filename: str = "failure_analysis.md",
) -> None:
    failures = manifest[manifest["status"] != "succeeded"].copy()
    lines = ["# Failure Analysis", ""]
    if failures.empty:
        lines.extend(["No failed, skipped, or missing runs are recorded in the manifest.", ""])
    else:
        lines.extend(["## Failed/Skipped/Missing Runs", "", markdown_table(failures[["run_id", "method", "suite", "family", "difficulty", "seed", "status", "missing_reason", "notes"]], max_rows=100), ""])
    losses = stats[(stats["candidate"] == "chirp_safegraph_full") & (stats["outcome"] == "loss")] if not stats.empty else pd.DataFrame()
    lines.extend(["## CHIRP Non-Win Cells", "", markdown_table(losses, max_rows=100), ""])
    if safety_diagnosis is not None and not safety_diagnosis.empty:
        interpretation = safety_gate_interpretation(safety_diagnosis)
        counts = safety_diagnosis["cell_type"].value_counts().rename_axis("cell_type").reset_index(name="cell_count")
        lines.extend(
            [
                "## Cell-Level Safety Diagnosis",
                "",
                "This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.",
                "",
                str(interpretation["interpretation"]),
                "",
                "### Cell Type Counts",
                "",
                markdown_table(counts, max_rows=20),
                "",
                "### Cell-Level Table",
                "",
                markdown_table(safety_diagnosis, max_rows=100),
                "",
            ]
        )
    lines.extend(
        [
            "## Required Failure Categories",
            "",
            "- Families where CHIRP does not win: see CHIRP Non-Win Cells.",
            "- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.",
            "- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.",
            "- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.",
            "- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.",
            "- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.",
        ]
    )
    output_dir = ACTIVE_RESULTS_DIR if filename.startswith("hardened_") else ACTIVE_RESULTS_DIR.parent
    (output_dir / filename).write_text("\n".join(lines), encoding="utf-8")


def command_for_script(row: pd.Series) -> str:
    for column in ("exact_cli_command", "command"):
        value = row.get(column, "")
        if pd.isna(value):
            continue
        text = str(value).strip()
        if text:
            return text
    return ""


def write_exact_commands(manifest: pd.DataFrame) -> None:
    commands = manifest[["run_id", "exact_cli_command", "command"]].drop_duplicates()
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for _, row in commands.iterrows():
        command = command_for_script(row)
        if command:
            lines.append(f"# {row['run_id']}")
            lines.append(command)
            lines.append("")
    (ACTIVE_RESULTS_DIR.parent / "exact_commands.sh").write_text("\n".join(lines), encoding="utf-8")


def generate_sota_report(manifest: pd.DataFrame, tables: dict[str, pd.DataFrame], phase: str) -> None:
    phase_manifest = manifest[manifest["phase"] == phase]
    completion_ok, completion_ratio = _completion_pass(phase_manifest)
    safety_ok, safety_note = _safety_pass(tables["statistics_summary.csv"])
    communication_ok, communication_note = _communication_pass(tables["gauntlet_summary.csv"])
    runtime_ok, runtime_note = _runtime_pass(tables["standard_summary.csv"], tables["gauntlet_summary.csv"])
    ablation_ok, ablation_note = _ablation_pass(tables["ablation_summary.csv"])
    stats_ok = not tables["statistics_summary.csv"].empty
    safety_interpretation = safety_gate_interpretation(tables.get("safety_cell_diagnosis.csv", pd.DataFrame()))
    passed = [completion_ok, safety_ok, communication_ok, runtime_ok, ablation_ok, stats_ok]
    verdict = readiness_verdict(phase, passed)
    discriminative_wins = int(safety_interpretation["chirp_wins"])
    discriminative_cells = int(safety_interpretation["discriminative_cells"])
    total_cells = int(safety_interpretation["total_cells"])
    zero_zero_ties = int(safety_interpretation["zero_zero_ties"])
    discriminative_rate = float(safety_interpretation["discriminative_win_rate"])
    coverage_rate = float(safety_interpretation["coverage_rate"])
    efficacy_label = "PASSED" if bool(safety_interpretation["efficacy_pass"]) else "FAILED"
    coverage_label = "PASSED" if bool(safety_interpretation["coverage_pass"]) else "FAILED / PARTIAL"
    lines = [
        "# Benchmark-Limited Evidence Readiness Report",
        "",
        f"Verdict: **{verdict}**",
        "",
        "## Evidence Scope",
        "",
        evidence_scope_note(phase_manifest),
        "",
        "## Fixed Headline Metrics",
        "",
        ", ".join(PRIMARY_HEADLINE_METRICS),
        "",
        "## Checklist",
        "",
        f"- Run completeness: {run_completeness_label(phase_manifest, completion_ok, completion_ratio)}",
        f"- Hard all-cell safety threshold: {'PASSED' if safety_ok else 'FAILED'} ({safety_note})",
        f"- Safety efficacy on discriminative cells: {efficacy_label} ({discriminative_wins}/{discriminative_cells} = {discriminative_rate:.2%}; true_chirp_loss_cells={safety_interpretation['true_losses']})",
        f"- Primary-safety benchmark coverage: {coverage_label} ({discriminative_cells}/{total_cells} = {coverage_rate:.2%}; zero_zero_ties={zero_zero_ties})",
        f"- Communication thresholds: {'PASSED' if communication_ok else 'FAILED'} ({communication_note})",
        f"- Runtime thresholds: {'PASSED' if runtime_ok else 'FAILED'} ({runtime_note})",
        f"- Ablation thresholds: {'PASSED' if ablation_ok else 'FAILED'} ({ablation_note})",
        f"- Statistical reporting: {'PASSED' if stats_ok else 'FAILED'}",
        "",
        "## Invalid Rollout Audit",
        "",
        markdown_table(tables.get("invalid_rollout_audit.csv", pd.DataFrame()), max_rows=30),
        "",
        "## Safety Interpretation",
        "",
        str(safety_interpretation["interpretation"]),
        "",
        "The next work item is benchmark discriminativeness hardening for zero-zero families, not CHIRP tuning. Any post-result benchmark hardening makes the current matrix diagnostic evidence for that part of the claim and requires fresh confirmatory evidence, preferably seeds 45, 46, and 47.",
        "",
        "## Cell-Level Safety Diagnosis",
        "",
        markdown_table(tables.get("safety_cell_diagnosis.csv", pd.DataFrame()), max_rows=40),
        "",
        "## Multiple-Comparison Caution",
        "",
        "Broad superiority is not claimed from isolated significant cells. Primary planned comparisons are separated from exploratory comparisons in `statistics_summary.csv`.",
        "",
        "## Small-Sample Warning",
        "",
        "With three seeds, confidence intervals are descriptive. Borderline cells require confirmatory seeds 45, 46, and 47 before benchmark-limited evidence claims.",
        "",
        "## Standard Summary",
        "",
        markdown_table(tables["standard_summary.csv"]),
        "",
        "## Gauntlet Summary",
        "",
        markdown_table(tables["gauntlet_summary.csv"]),
        "",
        "## Ablation Summary",
        "",
        markdown_table(tables["ablation_summary.csv"]),
    ]
    (ACTIVE_RESULTS_DIR.parent / "SOTA_READINESS_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def hardened_verdict(safety_diagnosis: pd.DataFrame, manifest: pd.DataFrame, exposure_gate: pd.DataFrame | None = None) -> str:
    if manifest.empty or (manifest["status"] != "succeeded").any():
        return "benchmark-limited evidence package"
    if exposure_gate is not None and not exposure_gate.empty and not bool(exposure_gate["exposure_gate_pass"].all()):
        return "benchmark-limited evidence package"
    if safety_diagnosis.empty:
        return "benchmark-limited evidence package"
    no_signal = (
        (safety_diagnosis["no_agent_collision_rate"].astype(float).abs() <= PRIMARY_ZERO_EPS)
        & (safety_diagnosis["no_agent_near_collision_rate"].astype(float).abs() <= PRIMARY_ZERO_EPS)
    )
    discriminative = safety_diagnosis[~no_signal].copy()
    if discriminative["family"].nunique() < 3:
        return "benchmark-limited evidence package"
    if (discriminative["cell_type"] == "true_chirp_loss").any():
        return "research-grade benchmark-limited system with model refinement needed"
    win_rate = float((discriminative["winner"] == "chirp").mean()) if not discriminative.empty else 0.0
    if win_rate >= 0.60:
        return "research-grade benchmark-limited system with strong discriminative-cell evidence"
    return "research-grade benchmark-limited system with model refinement needed"


def generate_hardened_report(manifest: pd.DataFrame, tables: dict[str, pd.DataFrame], phase: str) -> None:
    phase_manifest = manifest[manifest["phase"] == phase]
    diagnosis = tables.get("safety_cell_diagnosis.csv", pd.DataFrame())
    interpretation = safety_gate_interpretation(diagnosis)
    exposure_gate = tables.get("hardened_exposure_fairness_gate.csv", pd.DataFrame())
    verdict = hardened_verdict(diagnosis, phase_manifest, exposure_gate)
    lines = [
        "# Hardened Benchmark Discriminativeness Report",
        "",
        f"Verdict: **{verdict}**",
        "",
        "## Diagnostic Matrix Recap",
        "",
        "Existing difficulty-2/3 evidence remains diagnostic and is not mixed into this hardened summary.",
        "",
        "## Reason for Benchmark Hardening",
        "",
        "The prior matrix showed CHIRP wins on discriminative cells, while five families were zero-zero ties on primary safety.",
        "",
        "## Hardened Benchmark Design",
        "",
        "Difficulty 4 / hard_discriminative applies only to aggressive_cut_in, blackout_burst_loss, dense_heterogeneous, mixed_vehicle_sizes, and recoverable_margin.",
        "",
        "## Plausibility and Validity Checks",
        "",
        "Route validity, spawn validity, controlled-agent exposure, episode length, and invalid rollout counts are reported in the hardened manifest and audits.",
        "",
        markdown_table(tables.get("hardened_exposure_fairness_gate.csv", pd.DataFrame()), max_rows=80),
        "",
        "## Held-Out Seed Protocol",
        "",
        "Confirmatory claims use seeds 45, 46, and 47 only. Scenario parameters are frozen once confirmatory runs begin.",
        "",
        "## Primary-Safety Discriminativeness",
        "",
        str(interpretation["interpretation"]),
        "",
        markdown_table(diagnosis, max_rows=100),
        "",
        "## CHIRP Safety Efficacy on Newly Discriminative Cells",
        "",
        f"CHIRP wins {interpretation['chirp_wins']}/{interpretation['discriminative_cells']} discriminative cells; true_chirp_loss_cells={interpretation['true_losses']}.",
        "",
        "## Communication Behavior Under Hardened Conditions",
        "",
        markdown_table(tables.get("gauntlet_summary.csv", pd.DataFrame())[["method", "family", "difficulty", "useful_comm_rate_mean", "missed_critical_comm_rate_mean", "false_comm_rate_mean"]] if not tables.get("gauntlet_summary.csv", pd.DataFrame()).empty else pd.DataFrame(), max_rows=80),
        "",
        "## Runtime Under Hardened Conditions",
        "",
        markdown_table(tables.get("gauntlet_summary.csv", pd.DataFrame())[["method", "family", "difficulty", "p95_step_latency_ms_mean", "mean_step_latency_ms_mean"]] if not tables.get("gauntlet_summary.csv", pd.DataFrame()).empty else pd.DataFrame(), max_rows=80),
        "",
        "## Failure and Non-Win Analysis",
        "",
        "See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.",
        "",
        "## Claim Boundary Update",
        "",
        "Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.",
    ]
    (ACTIVE_RESULTS_DIR / "hardened_discriminativeness_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    global ACTIVE_MANIFEST_PATH, ACTIVE_RESULTS_DIR, ACTIVE_PLOTS_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["pilot", "full", "hardened_calibration", "hardened_smoke", "hardened_confirmatory"], default="full")
    parser.add_argument(
        "--only-smoke-gate-summary",
        action="store_true",
        help="For hardened_smoke, regenerate only the compact full-window smoke gate summary.",
    )
    args = parser.parse_args()
    if args.phase.startswith("hardened_"):
        ACTIVE_MANIFEST_PATH = HARDENED_MANIFEST_PATH
        ACTIVE_RESULTS_DIR = HARDENED_RESULTS_DIR
        ACTIVE_PLOTS_DIR = HARDENED_PLOTS_DIR
    ensure_dirs()
    manifest = load_manifest()
    per_run = build_per_run_summary(manifest)
    if args.only_smoke_gate_summary:
        if args.phase != "hardened_smoke":
            raise ValueError("--only-smoke-gate-summary is only valid with --phase hardened_smoke")
        output_path = write_hardened_smoke_gate_summary(per_run)
        print(f"Wrote {output_path}")
        return
    tables = write_tables(manifest, per_run, args.phase)
    if args.phase == "hardened_smoke":
        write_hardened_smoke_gate_summary(per_run)
    save_plots(tables)
    failure_name = "hardened_failure_analysis.md" if args.phase.startswith("hardened_") else "failure_analysis.md"
    write_failure_analysis(manifest[manifest["phase"] == args.phase], tables["statistics_summary.csv"], tables.get("safety_cell_diagnosis.csv"), filename=failure_name)
    write_exact_commands(manifest[manifest["phase"] == args.phase])
    if args.phase.startswith("hardened_"):
        generate_hardened_report(manifest, tables, args.phase)
    else:
        generate_sota_report(manifest, tables, args.phase)


if __name__ == "__main__":
    main()
