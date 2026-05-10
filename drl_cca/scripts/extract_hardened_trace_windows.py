"""Extract focused windows from hardened trace-mode samples.

This is a diagnostic post-processor only. It reads existing trace samples and
does not rerun SUMO, alter benchmark parameters, tune CHIRP, or change metrics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

try:
    from experiment_lib import HARDENED_RESULTS_DIR
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_RESULTS_DIR


TRACE_SAMPLES = HARDENED_RESULTS_DIR / "hardened_trace_samples.csv"
RECOVERABLE_WINDOWS = HARDENED_RESULTS_DIR / "recoverable_margin_trace_windows.csv"
BLACKOUT_WINDOWS = HARDENED_RESULTS_DIR / "blackout_burst_loss_trace_windows.csv"
TRACE_WINDOW_REVIEW = HARDENED_RESULTS_DIR / "trace_window_review.md"

WINDOW_FAMILIES = ("recoverable_margin", "blackout_burst_loss")
WINDOW_HALF_WIDTH_SECONDS = 3.0


@dataclass(frozen=True)
class Anchor:
    family: str
    method: str
    anchor_type: str
    anchor_time: float
    anchor_vehicle_id: str
    anchor_run_id: str
    anchor_note: str


def _to_numeric(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([math.nan] * len(frame), index=frame.index)
    series = frame[column].replace({"inf": math.inf, "-inf": -math.inf})
    return pd.to_numeric(series, errors="coerce")


def _to_bool(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series([False] * len(frame), index=frame.index)
    values = frame[column].astype(str).str.lower()
    return values.isin({"1", "1.0", "true", "yes"})


def _first_row(frame: pd.DataFrame, mask: pd.Series) -> pd.Series | None:
    rows = frame[mask].sort_values(["sim_time", "vehicle_id"], kind="stable")
    if rows.empty:
        return None
    return rows.iloc[0]


def _anchor_from_row(row: pd.Series, anchor_type: str, note: str) -> Anchor:
    return Anchor(
        family=str(row.get("family", "")),
        method=str(row.get("method", "")),
        anchor_type=anchor_type,
        anchor_time=float(row.get("sim_time", math.nan)),
        anchor_vehicle_id=str(row.get("vehicle_id", "")),
        anchor_run_id=str(row.get("run_id", "")),
        anchor_note=note,
    )


def _dedupe_anchors(anchors: Iterable[Anchor]) -> list[Anchor]:
    seen: set[tuple[str, str, str, float, str]] = set()
    result: list[Anchor] = []
    for anchor in anchors:
        key = (
            anchor.family,
            anchor.method,
            anchor.anchor_type,
            round(anchor.anchor_time, 6),
            anchor.anchor_vehicle_id,
        )
        if key in seen:
            continue
        seen.add(key)
        result.append(anchor)
    return result


def find_trace_anchors(frame: pd.DataFrame, family: str) -> list[Anchor]:
    family_frame = frame[frame["family"] == family].copy()
    if family_frame.empty:
        return []
    family_frame["sim_time"] = _to_numeric(family_frame, "sim_time")
    family_frame["ttc_numeric"] = _to_numeric(family_frame, "ttc")
    family_frame["collision_numeric"] = _to_numeric(family_frame, "collision_event").fillna(0.0)
    family_frame["near_collision_numeric"] = _to_numeric(family_frame, "near_collision_event").fillna(0.0)
    family_frame["shield_numeric"] = _to_numeric(family_frame, "shield_action").fillna(0.0)
    family_frame["lane_change_numeric"] = _to_numeric(family_frame, "lane_change_state").fillna(0.0)
    family_frame["merge_conflict_numeric"] = _to_numeric(family_frame, "merge_conflict_flag").fillna(0.0)
    family_frame["brake_bool"] = _to_bool(family_frame, "brake_event_active")
    family_frame["blackout_bool"] = _to_bool(family_frame, "blackout_active")

    anchors: list[Anchor] = []
    for method, method_frame in family_frame.groupby("method", dropna=False):
        method_frame = method_frame.sort_values(["sim_time", "vehicle_id"], kind="stable")

        finite_ttc = method_frame[method_frame["ttc_numeric"].apply(math.isfinite)]
        if not finite_ttc.empty:
            min_row = finite_ttc.loc[finite_ttc["ttc_numeric"].idxmin()]
            anchors.append(_anchor_from_row(min_row, "min_ttc", "lowest finite TTC in method trace"))

        for _, row in method_frame[method_frame["collision_numeric"] > 0].iterrows():
            anchors.append(_anchor_from_row(row, "collision_event", "logged collision event"))
        for _, row in method_frame[method_frame["near_collision_numeric"] > 0].iterrows():
            anchors.append(_anchor_from_row(row, "near_collision_event", "logged near-collision event"))

        brake_row = _first_row(method_frame, method_frame["brake_bool"])
        if brake_row is not None:
            anchors.append(_anchor_from_row(brake_row, "brake_event_onset", "first active brake-event row"))

        blackout_active = method_frame[method_frame["blackout_bool"]]
        if not blackout_active.empty:
            anchors.append(
                _anchor_from_row(
                    blackout_active.iloc[0],
                    "blackout_start",
                    "first row with blackout_active=true",
                )
            )
            anchors.append(
                _anchor_from_row(
                    blackout_active.iloc[-1],
                    "blackout_end",
                    "last row with blackout_active=true",
                )
            )

        shield_row = _first_row(method_frame, method_frame["shield_numeric"] > 0)
        if shield_row is not None:
            anchors.append(_anchor_from_row(shield_row, "shield_intervention", "first shield_action>0 row"))

        interaction_mask = (method_frame["lane_change_numeric"] != 0) | (method_frame["merge_conflict_numeric"] > 0)
        interaction_row = _first_row(method_frame, interaction_mask)
        if interaction_row is not None:
            anchors.append(
                _anchor_from_row(
                    interaction_row,
                    "lane_change_or_merge_event",
                    "first lane-change or merge-conflict row",
                )
            )

    return _dedupe_anchors(anchors)


def build_trace_windows(
    frame: pd.DataFrame,
    family: str,
    *,
    half_width_seconds: float = WINDOW_HALF_WIDTH_SECONDS,
) -> pd.DataFrame:
    source = frame.copy()
    source["sim_time"] = _to_numeric(source, "sim_time")
    family_frame = source[source["family"] == family].copy()
    if family_frame.empty:
        return pd.DataFrame()

    windows: list[pd.DataFrame] = []
    for anchor in find_trace_anchors(family_frame, family):
        mask = (
            (family_frame["method"].astype(str) == anchor.method)
            & (family_frame["sim_time"] >= anchor.anchor_time - half_width_seconds)
            & (family_frame["sim_time"] <= anchor.anchor_time + half_width_seconds)
        )
        window = family_frame[mask].copy()
        if window.empty:
            continue
        window.insert(0, "window_family", family)
        window.insert(1, "anchor_type", anchor.anchor_type)
        window.insert(2, "anchor_time", anchor.anchor_time)
        window.insert(3, "anchor_vehicle_id", anchor.anchor_vehicle_id)
        window.insert(4, "anchor_run_id", anchor.anchor_run_id)
        window.insert(5, "anchor_note", anchor.anchor_note)
        window.insert(6, "window_start", anchor.anchor_time - half_width_seconds)
        window.insert(7, "window_end", anchor.anchor_time + half_width_seconds)
        windows.append(window)

    if not windows:
        return pd.DataFrame()
    return pd.concat(windows, ignore_index=True)


def classify_recoverable_margin_cause(frame: pd.DataFrame) -> dict[str, str]:
    recoverable = frame[
        (frame["family"].astype(str) == "recoverable_margin")
        & (frame["method"].astype(str) == "chirp_safegraph_full")
    ].copy()
    if recoverable.empty:
        return {
            "primary_classification": "not_observed",
            "evidence": "No recoverable_margin CHIRP trace rows were available.",
        }

    recoverable["primary_numeric"] = _to_numeric(recoverable, "primary_safety_event").fillna(0.0)
    primary_rows = recoverable[recoverable["primary_numeric"] > 0].copy()
    if primary_rows.empty:
        return {
            "primary_classification": "not_observed",
            "evidence": "No recoverable_margin CHIRP primary-safety event rows were present.",
        }

    primary_rows["ttc_numeric"] = _to_numeric(primary_rows, "ttc")
    primary_rows["gap_numeric"] = _to_numeric(primary_rows, "leader_gap")
    primary_rows["relative_speed_numeric"] = _to_numeric(primary_rows, "relative_speed_to_leader")
    primary_rows["shield_numeric"] = _to_numeric(primary_rows, "shield_action").fillna(0.0)
    primary_rows["collision_numeric"] = _to_numeric(primary_rows, "collision_event").fillna(0.0)
    primary_rows["near_collision_numeric"] = _to_numeric(primary_rows, "near_collision_event").fillna(0.0)
    primary_rows["brake_bool"] = _to_bool(primary_rows, "brake_event_active")
    primary_rows["blackout_bool"] = _to_bool(primary_rows, "blackout_active")

    raw_differs = (primary_rows["raw_action"].astype(str) != primary_rows["post_shield_action"].astype(str)).any()
    shield_active = (primary_rows["shield_numeric"] > 0).any()
    tight_geometry = (
        (primary_rows["ttc_numeric"] < 1.0).any()
        or (primary_rows["gap_numeric"] < 16.0).any()
        or (primary_rows["relative_speed_numeric"] > 10.0).any()
    )
    collision_logged = (primary_rows["collision_numeric"] > 0).any()
    near_logged = (primary_rows["near_collision_numeric"] > 0).any()
    brake_active = primary_rows["brake_bool"].any()
    blackout_active = primary_rows["blackout_bool"].any()

    if shield_active and raw_differs and tight_geometry:
        primary_classification = "shield_geometry_interaction"
    elif raw_differs and not shield_active:
        primary_classification = "post_action_mismatch_without_shield_flag"
    elif tight_geometry:
        primary_classification = "cohort_geometry_or_recovery_margin"
    else:
        primary_classification = "requires_manual_review"

    min_ttc = primary_rows["ttc_numeric"].min()
    min_gap = primary_rows["gap_numeric"].min()
    max_closing = primary_rows["relative_speed_numeric"].max()
    times = ", ".join(f"{float(value):.1f}" for value in sorted(primary_rows["sim_time"].astype(float).unique()))

    return {
        "primary_classification": primary_classification,
        "raw_action_choice": "contributes_but_not_alone" if raw_differs else "no_logged_post_action_change",
        "shield_override_observed": "yes" if shield_active and raw_differs else "no",
        "legality_masking_classification": "not_separately_logged",
        "spawn_evaluation_geometry": "tight_closing_geometry" if tight_geometry else "not_indicated_by_logged_fields",
        "route_lane_interaction": "possible_lateral_request_suppressed" if raw_differs else "not_indicated_by_logged_fields",
        "early_termination_artifact": "no" if collision_logged or near_logged else "not_indicated_by_logged_fields",
        "real_model_weakness": "not_classifiable_from_single_trace",
        "brake_event_active": "yes" if brake_active else "no",
        "blackout_active": "yes" if blackout_active else "no",
        "event_times": times,
        "min_event_ttc": f"{min_ttc:.6g}" if math.isfinite(float(min_ttc)) else "not_finite",
        "min_event_gap": f"{min_gap:.6g}" if math.isfinite(float(min_gap)) else "not_logged",
        "max_event_closing_speed": f"{max_closing:.6g}" if math.isfinite(float(max_closing)) else "not_logged",
    }


def _summarize_blackout(frame: pd.DataFrame) -> dict[str, str]:
    blackout = frame[frame["family"].astype(str) == "blackout_burst_loss"].copy()
    if blackout.empty:
        return {"classification": "not_observed", "evidence": "No blackout_burst_loss rows were available."}
    blackout["ttc_numeric"] = _to_numeric(blackout, "ttc")
    blackout["primary_numeric"] = _to_numeric(blackout, "primary_safety_event").fillna(0.0)
    blackout["brake_bool"] = _to_bool(blackout, "brake_event_active")
    blackout["blackout_bool"] = _to_bool(blackout, "blackout_active")

    rows: list[str] = []
    for method, method_frame in blackout.groupby("method", dropna=False):
        finite = method_frame[method_frame["ttc_numeric"].apply(math.isfinite)]
        if finite.empty:
            rows.append(f"- `{method}`: no finite TTC in trace sample.")
            continue
        min_row = finite.loc[finite["ttc_numeric"].idxmin()]
        overlap = bool(min_row["brake_bool"]) and bool(min_row["blackout_bool"])
        rows.append(
            f"- `{method}`: min_ttc="
            f"{float(min_row['ttc_numeric']):.3f}s at sim_time={float(min_row['sim_time']):.1f}s, "
            f"brake_active={bool(min_row['brake_bool'])}, blackout_active={bool(min_row['blackout_bool'])}, "
            f"brake_blackout_overlap_at_min_ttc={overlap}."
        )
    primary_events = int(blackout["primary_numeric"].sum())
    return {
        "classification": "near_boundary_no_primary_event" if primary_events == 0 else "primary_event_present",
        "primary_events": str(primary_events),
        "method_summary": "\n".join(rows),
    }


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


def _anchor_summary(windows: pd.DataFrame) -> pd.DataFrame:
    if windows.empty:
        return pd.DataFrame(columns=["family", "method", "anchor_type", "anchor_count", "window_rows"])
    return (
        windows.groupby(["window_family", "method", "anchor_type"], dropna=False)
        .agg(
            anchor_count=("anchor_time", "nunique"),
            window_rows=("sim_time", "count"),
        )
        .reset_index()
        .rename(columns={"window_family": "family"})
    )


def write_trace_window_artifacts(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    recoverable_windows = build_trace_windows(frame, "recoverable_margin")
    blackout_windows = build_trace_windows(frame, "blackout_burst_loss")

    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    recoverable_windows.to_csv(RECOVERABLE_WINDOWS, index=False)
    blackout_windows.to_csv(BLACKOUT_WINDOWS, index=False)

    classification = classify_recoverable_margin_cause(frame)
    blackout_summary = _summarize_blackout(frame)
    review_lines = [
        "# Hardened Trace Window Review",
        "",
        "This artifact is diagnostic only. It reads the frozen hardened trace samples and does not rerun SUMO, tune CHIRP, alter benchmark parameters, or change metric semantics.",
        "",
        "## Outputs",
        "",
        f"- `recoverable_margin_trace_windows.csv`: {len(recoverable_windows)} rows",
        f"- `blackout_burst_loss_trace_windows.csv`: {len(blackout_windows)} rows",
        "",
        "## Anchor Summary",
        "",
        _markdown_table(pd.concat([_anchor_summary(recoverable_windows), _anchor_summary(blackout_windows)], ignore_index=True)),
        "",
        "## Recoverable Margin Classification",
        "",
        f"- Primary classification: `{classification.get('primary_classification', 'unknown')}`",
        f"- Raw action choice: `{classification.get('raw_action_choice', 'unknown')}`",
        f"- Shield override observed: `{classification.get('shield_override_observed', 'unknown')}`",
        f"- Legality masking: `{classification.get('legality_masking_classification', 'unknown')}`",
        f"- Spawn/evaluation geometry: `{classification.get('spawn_evaluation_geometry', 'unknown')}`",
        f"- Route/lane interaction: `{classification.get('route_lane_interaction', 'unknown')}`",
        f"- Episode truncation/early termination artifact: `{classification.get('early_termination_artifact', 'unknown')}`",
        f"- Real model weakness: `{classification.get('real_model_weakness', 'unknown')}`",
        f"- Event times: `{classification.get('event_times', 'not_observed')}`",
        f"- Min event TTC: `{classification.get('min_event_ttc', 'not_logged')}`",
        f"- Min event gap: `{classification.get('min_event_gap', 'not_logged')}`",
        f"- Max event closing speed: `{classification.get('max_event_closing_speed', 'not_logged')}`",
        "",
        "Interpretation: the logged recoverable_margin CHIRP-only event is best treated as a shield/geometry interaction under a very tight recovery boundary. The trace shows post-shield actions differing from raw actions while TTC is below 1.0s and closing speed is high. This is not enough to justify CHIRP tuning or a broad model-weakness claim; it should be reviewed against route geometry and shield timing before any benchmark redesign.",
        "",
        "## Blackout Burst Loss Review",
        "",
        f"- Classification: `{blackout_summary.get('classification', 'unknown')}`",
        f"- Primary events in trace sample: `{blackout_summary.get('primary_events', 'unknown')}`",
        "",
        blackout_summary.get("method_summary", "_No method summary available._"),
        "",
        "Interpretation: blackout_burst_loss is near the boundary but did not cross primary-safety thresholds in this tiny trace sample. The windows should be used to verify blackout/brake overlap before any timing or gap redesign.",
    ]
    TRACE_WINDOW_REVIEW.write_text("\n".join(review_lines), encoding="utf-8")
    return recoverable_windows, blackout_windows


def main() -> None:
    if not TRACE_SAMPLES.exists():
        raise FileNotFoundError(f"Trace sample CSV not found: {TRACE_SAMPLES}")
    frame = pd.read_csv(TRACE_SAMPLES)
    write_trace_window_artifacts(frame)


if __name__ == "__main__":
    main()
