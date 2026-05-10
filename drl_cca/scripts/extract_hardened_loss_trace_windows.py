"""Extract trace windows for non-catastrophic CHIRP smoke-loss cells.

This diagnostic reads tiny trace-mode artifacts only. It does not rerun SUMO,
change scenarios, tune CHIRP, or alter metric semantics.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

try:
    from experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
    from extract_hardened_trace_windows import _markdown_table, _to_numeric, build_trace_windows
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
    from scripts.extract_hardened_trace_windows import _markdown_table, _to_numeric, build_trace_windows


LOSS_FAMILIES = ("dense_heterogeneous", "mixed_vehicle_sizes")
LOSS_METHODS = ("no_agent", "chirp_safegraph_full", "heuristic_aeb_ttc")
LOSS_TRACE_SAMPLES = HARDENED_RESULTS_DIR / "hardened_loss_trace_samples.csv"
DENSE_WINDOWS = HARDENED_RESULTS_DIR / "dense_heterogeneous_loss_trace_windows.csv"
MIXED_WINDOWS = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_loss_trace_windows.csv"
LOSS_REVIEW = HARDENED_RESULTS_DIR / "chirp_loss_trace_window_review.md"


def _read_loss_trace_samples() -> pd.DataFrame:
    manifest = pd.read_csv(HARDENED_MANIFEST_PATH)
    rows = manifest[
        (manifest["phase"].astype(str) == "hardened_trace")
        & (manifest["status"].astype(str) == "succeeded")
        & (manifest["family"].astype(str).isin(LOSS_FAMILIES))
        & (manifest["method"].astype(str).isin(LOSS_METHODS))
    ].copy()
    frames: list[pd.DataFrame] = []
    for _, row in rows.iterrows():
        trace_path = Path(str(row["run_dir"])) / "trace.csv"
        if not trace_path.exists():
            continue
        trace = pd.read_csv(trace_path)
        trace.insert(0, "run_id", row["run_id"])
        frames.append(trace)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def classify_chirp_loss_from_trace(frame: pd.DataFrame, family: str) -> dict[str, str]:
    chirp = frame[
        (frame["family"].astype(str) == family)
        & (frame["method"].astype(str) == "chirp_safegraph_full")
    ].copy()
    if chirp.empty:
        return {"classification": "exposure/cohort issue", "evidence": "No CHIRP trace rows found."}

    chirp["primary_numeric"] = _to_numeric(chirp, "primary_safety_event").fillna(0.0)
    chirp["collision_numeric"] = _to_numeric(chirp, "collision_event").fillna(0.0)
    chirp["near_numeric"] = _to_numeric(chirp, "near_collision_event").fillna(0.0)
    chirp["ttc_numeric"] = _to_numeric(chirp, "ttc")
    chirp["gap_numeric"] = _to_numeric(chirp, "leader_gap")
    chirp["relative_speed_numeric"] = _to_numeric(chirp, "relative_speed_to_leader")
    chirp["shield_numeric"] = _to_numeric(chirp, "shield_action").fillna(0.0)
    chirp["legality_numeric"] = _to_numeric(chirp, "legality_mask_applied").fillna(0.0)

    event_rows = chirp[chirp["primary_numeric"] > 0].copy()
    basis = event_rows if not event_rows.empty else chirp[chirp["ttc_numeric"].apply(math.isfinite)].copy()
    if basis.empty:
        return {
            "classification": "exposure/cohort issue",
            "evidence": "CHIRP trace has no primary events and no finite TTC rows.",
        }
    event_reproduced = not event_rows.empty
    if event_rows.empty:
        basis = basis.loc[[basis["ttc_numeric"].idxmin()]]

    raw_differs = (basis["raw_action"].astype(str) != basis["post_shield_action"].astype(str)).any()
    shield_active = (basis["shield_numeric"] > 0).any()
    legality_active = (basis["legality_numeric"] > 0).any()
    tight_geometry = (
        (basis["ttc_numeric"] < 1.0).any()
        or (basis["gap_numeric"] < 16.0).any()
        or (basis["relative_speed_numeric"] > 10.0).any()
    )
    type_interaction = (
        "vehicle_type" in basis.columns
        and "leader_vehicle_type" in basis.columns
        and (basis["vehicle_type"].astype(str) != basis["leader_vehicle_type"].astype(str)).any()
        and basis["leader_vehicle_type"].astype(str).ne("").any()
    )
    raw_accel_or_lateral = basis["raw_action"].astype(str).str.contains("accel=[456]|lateral=[12]", regex=True).any()

    if not event_reproduced and not tight_geometry:
        classification = "exposure/cohort issue"
    elif shield_active and raw_differs:
        classification = "shield_action_interaction"
    elif legality_active:
        classification = "shield_action_interaction"
    elif family == "mixed_vehicle_sizes" and type_interaction and tight_geometry:
        classification = "vehicle-type dynamics issue"
    elif raw_accel_or_lateral and not raw_differs:
        classification = "policy_action_issue"
    elif tight_geometry:
        classification = "benchmark_geometry_artifact"
    else:
        classification = "legitimate model weakness"

    min_ttc = float(basis["ttc_numeric"].min())
    min_gap = float(basis["gap_numeric"].min())
    max_closing = float(basis["relative_speed_numeric"].max())
    event_count = int(chirp["primary_numeric"].sum())
    collision_count = int(chirp["collision_numeric"].sum())
    near_count = int(chirp["near_numeric"].sum())
    return {
        "classification": classification,
        "primary_event_count": str(event_count),
        "collision_event_count": str(collision_count),
        "near_collision_event_count": str(near_count),
        "shield_intervention_observed": "yes" if shield_active else "no",
        "raw_post_action_mismatch": "yes" if raw_differs else "no",
        "legality_mask_observed": "yes" if legality_active else "no",
        "vehicle_type_interaction_observed": "yes" if type_interaction else "no",
        "tight_geometry_observed": "yes" if tight_geometry else "no",
        "min_ttc": f"{min_ttc:.6g}" if math.isfinite(min_ttc) else "not_finite",
        "min_gap": f"{min_gap:.6g}" if math.isfinite(min_gap) else "not_logged",
        "max_closing_speed": f"{max_closing:.6g}" if math.isfinite(max_closing) else "not_logged",
    }


def _method_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    work = frame.copy()
    work["ttc_numeric"] = _to_numeric(work, "ttc")
    work["primary_numeric"] = _to_numeric(work, "primary_safety_event").fillna(0.0)
    work["collision_numeric"] = _to_numeric(work, "collision_event").fillna(0.0)
    work["near_numeric"] = _to_numeric(work, "near_collision_event").fillna(0.0)
    work["shield_numeric"] = _to_numeric(work, "shield_action").fillna(0.0)
    work["legality_numeric"] = _to_numeric(work, "legality_mask_applied").fillna(0.0)
    finite = work[work["ttc_numeric"].apply(math.isfinite)].copy()
    min_ttc = finite.groupby(["family", "method"], dropna=False)["ttc_numeric"].min().rename("min_ttc")
    summary = (
        work.groupby(["family", "method"], dropna=False)
        .agg(
            trace_rows=("sim_time", "count"),
            primary_events=("primary_numeric", "sum"),
            collision_events=("collision_numeric", "sum"),
            near_collision_events=("near_numeric", "sum"),
            shield_interventions=("shield_numeric", "sum"),
            legality_masks=("legality_numeric", "sum"),
        )
        .join(min_ttc, how="left")
        .reset_index()
    )
    return summary


def write_loss_trace_artifacts(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(LOSS_TRACE_SAMPLES, index=False)
    dense_windows = build_trace_windows(frame, "dense_heterogeneous")
    mixed_windows = build_trace_windows(frame, "mixed_vehicle_sizes")
    dense_windows.to_csv(DENSE_WINDOWS, index=False)
    mixed_windows.to_csv(MIXED_WINDOWS, index=False)

    dense_class = classify_chirp_loss_from_trace(frame, "dense_heterogeneous")
    mixed_class = classify_chirp_loss_from_trace(frame, "mixed_vehicle_sizes")
    lines = [
        "# CHIRP Smoke-Loss Trace Window Review",
        "",
        "This diagnostic reads refreshed tiny trace rows for dense_heterogeneous and mixed_vehicle_sizes only. It does not tune CHIRP, alter scenarios, change metrics, or run confirmatory evidence.",
        "",
        "## Outputs",
        "",
        f"- `dense_heterogeneous_loss_trace_windows.csv`: {len(dense_windows)} rows",
        f"- `mixed_vehicle_sizes_loss_trace_windows.csv`: {len(mixed_windows)} rows",
        f"- `hardened_loss_trace_samples.csv`: {len(frame)} rows",
        "",
        "## Method Summary",
        "",
        _markdown_table(_method_summary(frame)),
        "",
        "## Dense Heterogeneous Classification",
        "",
        _classification_lines(dense_class),
        "",
        "## Mixed Vehicle Sizes Classification",
        "",
        _classification_lines(mixed_class),
        "",
        "## Gate Decision",
        "",
        "Confirmatory remains blocked pending review of these non-catastrophic CHIRP loss mechanisms. The verdict remains benchmark-limited evidence package.",
    ]
    LOSS_REVIEW.write_text("\n".join(lines), encoding="utf-8")
    return dense_windows, mixed_windows


def _classification_lines(classification: dict[str, str]) -> str:
    ordered = [
        "classification",
        "primary_event_count",
        "collision_event_count",
        "near_collision_event_count",
        "shield_intervention_observed",
        "raw_post_action_mismatch",
        "legality_mask_observed",
        "vehicle_type_interaction_observed",
        "tight_geometry_observed",
        "min_ttc",
        "min_gap",
        "max_closing_speed",
    ]
    return "\n".join(f"- {key}: `{classification.get(key, '')}`" for key in ordered if key in classification)


def main() -> None:
    frame = _read_loss_trace_samples()
    write_loss_trace_artifacts(frame)


if __name__ == "__main__":
    main()
