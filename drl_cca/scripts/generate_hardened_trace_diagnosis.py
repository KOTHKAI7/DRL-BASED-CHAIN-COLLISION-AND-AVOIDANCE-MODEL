"""Generate trace-diagnosis artifacts from frozen hardened d4 confirmatory metrics.

This script does not rerun SUMO or change benchmark/model parameters. It reads
the completed hardened confirmatory metrics and emits a trace-diagnosis table
that separates measured episode-level evidence from fields that require future
per-step trace instrumentation.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

try:
    from experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR


TARGET_FAMILIES = [
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
    "recoverable_margin",
]

TRACE_COLUMNS = [
    "family",
    "seed",
    "method",
    "min_ttc",
    "time_of_min_ttc",
    "min_gap",
    "relative_speed_at_min_gap",
    "lane_change_event_count",
    "hard_brake_event_count",
    "merge_conflict_event_count",
    "packet_blackout_window",
    "critical_event_time",
    "whether_event_overlapped_blackout",
    "primary_safety_event",
    "likely_failure_mode",
    "recommended_benchmark_fix",
    "trace_data_quality",
]

TTC_COLUMNS = [
    "Target_Lane_TTC_Front_Min",
    "Target_Lane_TTC_Rear_Min",
    "Post_Shield_TTC_Min",
    "Predicted_Min_TTC_Capped_s",
    "Observed_Future_Min_TTC_s",
]

FAMILY_EVENT_WINDOWS = {
    "blackout_burst_loss": {
        "packet_blackout_window": "packet_loss_prob=[0.70,0.92]; latency_ms=[160,360]; processing_delay_ms=[35,80]",
        "critical_event_time": "brake_timestep_range=[9,34]",
        "hard_brake_event_count": "configured_6_per_episode",
    },
    "dense_heterogeneous": {
        "packet_blackout_window": "not_applicable",
        "critical_event_time": "brake_timestep_range=[12,45]",
        "hard_brake_event_count": "configured_4_per_episode",
    },
    "mixed_vehicle_sizes": {
        "packet_blackout_window": "not_applicable",
        "critical_event_time": "brake_timestep_range=[10,42]",
        "hard_brake_event_count": "configured_5_per_episode",
    },
    "recoverable_margin": {
        "packet_blackout_window": "packet_loss_prob=[0.12,0.35]; latency_ms=[70,180]",
        "critical_event_time": "brake_timestep_range=[10,32]",
        "hard_brake_event_count": "configured_5_per_episode",
    },
}


def _finite_min(values: list[float]) -> float | None:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    return min(finite) if finite else None


def _safe_sum(df: pd.DataFrame, column: str, multiplier: pd.Series) -> float:
    if column not in df.columns:
        return 0.0
    return float((pd.to_numeric(df[column], errors="coerce").fillna(0.0) * multiplier).sum())


def _episode_multiplier(df: pd.DataFrame) -> pd.Series:
    length = pd.to_numeric(df.get("Length", 0.0), errors="coerce").fillna(0.0)
    cohort = pd.to_numeric(df.get("Evaluation_Cohort_Count", 1.0), errors="coerce").fillna(1.0).clip(lower=1.0)
    return length * cohort


def _min_ttc_with_episode(df: pd.DataFrame) -> tuple[str, str]:
    candidates: list[tuple[float, int, str]] = []
    for column in TTC_COLUMNS:
        if column not in df.columns:
            continue
        for _, row in df[["Episode", column]].dropna().iterrows():
            value = float(row[column])
            if math.isfinite(value):
                candidates.append((value, int(row["Episode"]), column))
    if not candidates:
        return "not_logged", "not_logged"
    value, episode, source = min(candidates, key=lambda item: item[0])
    return f"{value:.6f}", f"episode_{episode}; exact_step_not_logged; source={source}"


def _primary_event(df: pd.DataFrame) -> bool:
    collision = pd.to_numeric(df.get("Collision_Rate", 0.0), errors="coerce").fillna(0.0)
    near = pd.to_numeric(df.get("Near_Collision_Rate", 0.0), errors="coerce").fillna(0.0)
    return bool(((collision > 0.0) | (near > 0.0)).any())


def _likely_failure_mode(family: str, method: str, primary_event: bool, min_ttc: str) -> str:
    if family == "blackout_burst_loss":
        if method == "chirp_safegraph_full" and primary_event:
            return (
                "borderline_chirp_only_primary_event_under_blackout; not an exposure artifact because "
                "confirmatory fairness gates passed; per-step blackout overlap not logged"
            )
        if method == "no_agent" and not primary_event:
            return "no_agent_zero_signal_despite_blackout; hazard communication outage is not coupled strongly enough to primary safety"
        return "blackout cell requires manual per-step overlap review before model interpretation"
    if family == "dense_heterogeneous":
        return "density and heterogeneity are present, but traffic remains stable without close TTC/near-collision pressure"
    if family == "mixed_vehicle_sizes":
        return "vehicle-size mix is mechanically weak in current trace; class variation does not create following or merge conflict"
    if family == "recoverable_margin":
        return "recoverable boundary appears too easy or not coupled to evaluated cohort; primary safety remains zero"
    return "unclassified"


def _recommended_fix(family: str, primary_event: bool) -> str:
    if family == "blackout_burst_loss":
        return (
            "Run per-step trace review first: log exact blackout interval, brake event step, TTC series, "
            "and CHIRP shield/action timeline before changing parameters."
        )
    if family == "dense_heterogeneous":
        return "Redesign density pressure around evaluated cohort with measured closing-speed/TTC trace targets."
    if family == "mixed_vehicle_sizes":
        return "Make heavy/light dynamics causally relevant: place evaluated followers behind slow large vehicles and log class-pair TTC."
    if family == "recoverable_margin":
        return "Move recovery boundary onto evaluated cohort and log TTC minima before/after the recovery window."
    return "review"


def build_trace_rows() -> pd.DataFrame:
    manifest = pd.read_csv(HARDENED_MANIFEST_PATH)
    subset = manifest[
        (manifest["phase"] == "hardened_confirmatory")
        & (manifest["family"].isin(TARGET_FAMILIES))
        & (manifest["status"] == "succeeded")
    ].copy()
    rows: list[dict[str, str | int | float | bool]] = []
    for _, item in subset.sort_values(["family", "seed", "method"]).iterrows():
        metrics_path = Path(str(item["raw_csv_path"]))
        metrics = pd.read_csv(metrics_path)
        family = str(item["family"])
        method = str(item["method"])
        multiplier = _episode_multiplier(metrics)
        min_ttc, min_ttc_time = _min_ttc_with_episode(metrics)
        primary_event = _primary_event(metrics)
        lane_change_events = _safe_sum(metrics, "Illegal_Lane_Change_Attempt_Rate", multiplier)
        merge_events = _safe_sum(metrics, "Unsafe_Merge_Rate", multiplier)
        event_cfg = FAMILY_EVENT_WINDOWS[family]
        rows.append(
            {
                "family": family,
                "seed": int(item["seed"]),
                "method": method,
                "min_ttc": min_ttc,
                "time_of_min_ttc": min_ttc_time,
                "min_gap": "not_logged",
                "relative_speed_at_min_gap": "not_logged",
                "lane_change_event_count": f"{lane_change_events:.3f}",
                "hard_brake_event_count": event_cfg["hard_brake_event_count"],
                "merge_conflict_event_count": f"{merge_events:.3f}",
                "packet_blackout_window": event_cfg["packet_blackout_window"],
                "critical_event_time": event_cfg["critical_event_time"],
                "whether_event_overlapped_blackout": (
                    "intended_by_config; exact_step_overlap_not_logged"
                    if family == "blackout_burst_loss"
                    else "not_applicable"
                ),
                "primary_safety_event": primary_event,
                "likely_failure_mode": _likely_failure_mode(family, method, primary_event, min_ttc),
                "recommended_benchmark_fix": _recommended_fix(family, primary_event),
                "trace_data_quality": (
                    "episode_level_metrics_only; exact time_of_min_ttc, min_gap, relative_speed, and blackout overlap "
                    "require future per-step trace logging"
                ),
            }
        )
    return pd.DataFrame(rows, columns=TRACE_COLUMNS)


def write_markdown(frame: pd.DataFrame) -> None:
    lines = [
        "# Hardened Trace Diagnosis",
        "",
        "Evidence is frozen from `hardened_confirmatory`; no benchmark, metric, or CHIRP parameter was changed.",
        "",
        "## Scope",
        "",
        "Families reviewed: `blackout_burst_loss`, `dense_heterogeneous`, `mixed_vehicle_sizes`, `recoverable_margin`.",
        "",
        "## Data Limitation",
        "",
        "The current artifacts are episode-level metrics, not per-step traces. Exact `time_of_min_ttc`, `min_gap`, "
        "`relative_speed_at_min_gap`, and exact blackout/brake overlap are not logged. The CSV therefore marks those "
        "fields as `not_logged` or `exact_step_not_logged` where appropriate.",
        "",
        "## Family Findings",
        "",
        "### blackout_burst_loss",
        "",
        "Classification: `needs_manual_trace_review`. no_agent remains zero on primary safety, while CHIRP_full has "
        "small nonzero primary-safety events below the catastrophic threshold. Exposure fairness passed, so this is "
        "not currently an exposure artifact. The next diagnostic must log per-step blackout interval, brake timing, "
        "TTC trajectory, shield/action decisions, and collision/near-collision onset.",
        "",
        "### dense_heterogeneous",
        "",
        "Classification: `zero_zero_mechanism_failure`. Density and heterogeneity are configured, but the frozen "
        "episode metrics show no primary-safety signal. The likely issue is that density is not creating measured "
        "closing pressure on the evaluated cohort.",
        "",
        "### mixed_vehicle_sizes",
        "",
        "Classification: `zero_zero_mechanism_failure`. Vehicle-size variation is present, but current traces do not "
        "show primary-safety consequences. The mix appears mechanically weak rather than causally tied to conflict.",
        "",
        "### recoverable_margin",
        "",
        "Classification: `zero_zero_mechanism_failure`. The recovery boundary appears too easy, too early, or not "
        "coupled to the evaluated cohort.",
        "",
        "## Recommended Next Step",
        "",
        "Add temporary per-step diagnostic logging for only these four families before any parameter redesign or broad "
        "matrix rerun. Do not tune CHIRP.",
        "",
    ]
    counts = frame.groupby(["family", "primary_safety_event"]).size().reset_index(name="rows")
    lines.extend(["## Primary Event Row Counts", "", _markdown_table(counts), ""])
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (HARDENED_RESULTS_DIR / "hardened_trace_diagnosis.md").write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def main() -> None:
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame = build_trace_rows()
    frame.to_csv(HARDENED_RESULTS_DIR / "hardened_trace_diagnosis.csv", index=False)
    write_markdown(frame)


if __name__ == "__main__":
    main()
