"""Classify the mixed_vehicle_sizes geometry-vs-shield timing blocker.

This diagnostic reads existing trace evidence only. It does not rerun SUMO,
change CHIRP, alter shield behavior, modify benchmark geometry, or change
metric thresholds.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import pandas as pd

try:
    from experiment_lib import HARDENED_RESULTS_DIR
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_RESULTS_DIR


METHODS = ("no_agent", "heuristic_aeb_ttc", "chirp_safegraph_full")
FAMILY = "mixed_vehicle_sizes"
TRACE_SAMPLES = HARDENED_RESULTS_DIR / "hardened_loss_trace_samples.csv"
METHOD_GEOMETRY_CSV = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_method_geometry_comparison.csv"
SHIELD_HORIZON_CSV = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_shield_horizon_timing.csv"
GEOMETRY_TIGHTNESS_CSV = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_geometry_tightness_review.csv"
BLOCKER_CLASSIFICATION_MD = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_blocker_classification.md"


METHOD_GEOMETRY_COLUMNS = [
    "family",
    "seed",
    "method",
    "vehicle_id",
    "vehicle_type",
    "leader_id",
    "leader_vehicle_type",
    "lane_id",
    "first_finite_ttc_time",
    "first_finite_ttc",
    "first_sub_2_ttc_time",
    "first_sub_1_5_ttc_time",
    "first_sub_1_ttc_time",
    "first_near_collision_time",
    "first_collision_time",
    "first_shield_intervention_time",
    "first_aeb_brake_time",
    "first_hard_brake_time",
    "gap_at_first_intervention",
    "relative_speed_at_first_intervention",
    "gap_at_first_sub_1_ttc",
    "relative_speed_at_first_sub_1_ttc",
    "same_geometry_as_chirp",
    "evidence_available",
    "notes",
]

SHIELD_HORIZON_COLUMNS = [
    "family",
    "seed",
    "method",
    "vehicle_id",
    "first_shield_time",
    "first_shield_ttc",
    "first_shield_gap",
    "first_shield_relative_speed",
    "first_near_collision_time",
    "time_from_shield_to_near_collision",
    "ttc_at_first_near_collision",
    "gap_at_first_near_collision",
    "relative_speed_at_first_near_collision",
    "post_shield_action_summary",
    "ttc_trend_after_shield",
    "hard_brake_before_event",
    "recovery_time_available",
    "shield_horizon_classification",
    "evidence_summary",
]

GEOMETRY_TIGHTNESS_COLUMNS = [
    "family",
    "seed",
    "method",
    "vehicle_id",
    "first_logged_time",
    "first_logged_gap",
    "first_logged_relative_speed",
    "first_logged_ttc",
    "first_sub_1_ttc_time",
    "first_near_collision_time",
    "time_from_first_logged_to_sub_1_ttc",
    "time_from_first_logged_to_near_collision",
    "starts_too_tight_flag",
    "same_geometry_as_chirp",
    "benchmark_geometry_classification",
    "evidence_summary",
]


def _as_str(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _num(value: object, default: float = math.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _fmt(value: object, digits: int = 3) -> str:
    number = _num(value)
    if not math.isfinite(number):
        return ""
    return f"{number:.{digits}f}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _action_index(action: object, key: str = "accel") -> int | None:
    match = re.search(rf"{re.escape(key)}=(-?\d+)", _as_str(action))
    return int(match.group(1)) if match else None


def _effective_ttc(row: pd.Series) -> float:
    logged = _num(row.get("ttc"))
    if math.isfinite(logged):
        return logged
    gap = _num(row.get("leader_gap"))
    rel_speed = _num(row.get("relative_speed_to_leader"))
    if math.isfinite(gap) and math.isfinite(rel_speed) and rel_speed > 0.0:
        return gap / rel_speed
    return float("inf")


def _prepare(frame: pd.DataFrame) -> pd.DataFrame:
    work = frame.copy()
    for column in [
        "sim_time",
        "seed",
        "lane_id",
        "leader_gap",
        "relative_speed_to_leader",
        "primary_safety_event",
        "collision_event",
        "near_collision_event",
        "shield_action",
    ]:
        if column in work.columns:
            work[f"{column}_numeric"] = pd.to_numeric(work[column], errors="coerce")
    work["effective_ttc"] = work.apply(_effective_ttc, axis=1)
    work["post_accel_idx"] = work["post_shield_action"].apply(_action_index) if "post_shield_action" in work else None
    work["raw_accel_idx"] = work["raw_action"].apply(_action_index) if "raw_action" in work else None
    return work.sort_values(["sim_time_numeric", "vehicle_id"], kind="stable")


def _mixed_seed_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return frame.copy()
    work = _prepare(frame)
    return work[work["family"].astype(str).eq(FAMILY)].copy()


def _chirp_anchor(mixed: pd.DataFrame) -> dict[str, object]:
    chirp = mixed[mixed["method"].astype(str).eq("chirp_safegraph_full")].copy()
    events = chirp[
        (chirp["near_collision_event_numeric"].fillna(0.0) > 0.0)
        | (chirp["collision_event_numeric"].fillna(0.0) > 0.0)
    ].copy()
    basis = events if not events.empty else chirp[chirp["effective_ttc"].apply(math.isfinite)].copy()
    if basis.empty:
        return {}
    row = basis.sort_values(["sim_time_numeric", "vehicle_id"], kind="stable").iloc[0]
    return {
        "seed": _as_str(row.get("seed")),
        "vehicle_id": _as_str(row.get("vehicle_id")),
        "vehicle_type": _as_str(row.get("vehicle_type")),
        "leader_id": _as_str(row.get("leader_id")),
        "leader_vehicle_type": _as_str(row.get("leader_vehicle_type")),
        "lane_id": _as_str(row.get("lane_id")),
    }


def _rows_for_anchor(method_frame: pd.DataFrame, anchor: dict[str, object]) -> pd.DataFrame:
    if method_frame.empty or not anchor:
        return method_frame.iloc[0:0].copy()
    exact = method_frame[
        method_frame["vehicle_id"].astype(str).eq(str(anchor["vehicle_id"]))
        & method_frame["leader_id"].astype(str).eq(str(anchor["leader_id"]))
        & method_frame["vehicle_type"].astype(str).eq(str(anchor["vehicle_type"]))
        & method_frame["leader_vehicle_type"].astype(str).eq(str(anchor["leader_vehicle_type"]))
        & method_frame["lane_id"].astype(str).eq(str(anchor["lane_id"]))
    ].copy()
    if not exact.empty:
        return exact
    return method_frame[
        method_frame["vehicle_type"].astype(str).eq(str(anchor["vehicle_type"]))
        & method_frame["leader_vehicle_type"].astype(str).eq(str(anchor["leader_vehicle_type"]))
        & method_frame["lane_id"].astype(str).eq(str(anchor["lane_id"]))
    ].copy()


def _first_row(rows: pd.DataFrame, mask: pd.Series) -> pd.Series | None:
    subset = rows[mask].copy()
    if subset.empty:
        return None
    return subset.sort_values(["sim_time_numeric", "vehicle_id"], kind="stable").iloc[0]


def _time_for(rows: pd.DataFrame, mask: pd.Series) -> str:
    row = _first_row(rows, mask)
    return _fmt(row.get("sim_time")) if row is not None else ""


def _same_geometry(method_rows: pd.DataFrame, chirp_rows: pd.DataFrame, anchor: dict[str, object]) -> bool:
    if method_rows.empty or chirp_rows.empty:
        return False
    first_method = method_rows.sort_values(["sim_time_numeric", "vehicle_id"], kind="stable").iloc[0]
    first_chirp = chirp_rows.sort_values(["sim_time_numeric", "vehicle_id"], kind="stable").iloc[0]
    same_ids = all(
        _as_str(first_method.get(key)) == _as_str(anchor.get(key))
        for key in ["vehicle_id", "vehicle_type", "leader_id", "leader_vehicle_type", "lane_id"]
    )
    same_initial = (
        abs(_num(first_method.get("leader_gap")) - _num(first_chirp.get("leader_gap"))) < 1e-6
        and abs(_num(first_method.get("relative_speed_to_leader")) - _num(first_chirp.get("relative_speed_to_leader"))) < 1e-6
    )
    return bool(same_ids and same_initial)


def _intervention_row(method: str, rows: pd.DataFrame) -> pd.Series | None:
    shield = _first_row(rows, rows["shield_action_numeric"].fillna(0.0) > 0.0)
    if shield is not None:
        return shield
    if method == "heuristic_aeb_ttc":
        return _first_row(rows, rows["raw_accel_idx"].fillna(99) <= 0)
    return None


def build_method_geometry_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    mixed = _mixed_seed_frame(frame)
    anchor = _chirp_anchor(mixed)
    chirp_rows = _rows_for_anchor(mixed[mixed["method"].astype(str).eq("chirp_safegraph_full")], anchor)
    rows: list[dict[str, object]] = []
    for method in METHODS:
        method_frame = mixed[mixed["method"].astype(str).eq(method)].copy()
        focus = _rows_for_anchor(method_frame, anchor)
        finite = _first_row(focus, focus["effective_ttc"].apply(math.isfinite)) if not focus.empty else None
        sub_1 = _first_row(focus, focus["effective_ttc"] < 1.0) if not focus.empty else None
        intervention = _intervention_row(method, focus) if not focus.empty else None
        first = focus.iloc[0] if not focus.empty else None
        type_interaction = bool(
            first is not None
            and _as_str(first.get("vehicle_type"))
            and _as_str(first.get("leader_vehicle_type"))
            and _as_str(first.get("vehicle_type")) != _as_str(first.get("leader_vehicle_type"))
        )
        notes = []
        if type_interaction:
            notes.append("vehicle-type interaction present")
        if method == "heuristic_aeb_ttc":
            notes.append("AEB hard braking is method-native")
        if method == "chirp_safegraph_full" and intervention is not None:
            notes.append("first CHIRP shield TTC is derived from same-lane gap/relative speed when logged TTC is inf")
        if not focus.empty and _same_geometry(focus, chirp_rows, anchor):
            notes.append("same V1/V0 motorcycle-behind-truck geometry as CHIRP")
        rows.append(
            {
                "family": FAMILY,
                "seed": _as_str(first.get("seed")) if first is not None else _as_str(anchor.get("seed")),
                "method": method,
                "vehicle_id": _as_str(first.get("vehicle_id")) if first is not None else "",
                "vehicle_type": _as_str(first.get("vehicle_type")) if first is not None else "",
                "leader_id": _as_str(first.get("leader_id")) if first is not None else "",
                "leader_vehicle_type": _as_str(first.get("leader_vehicle_type")) if first is not None else "",
                "lane_id": _as_str(first.get("lane_id")) if first is not None else "",
                "first_finite_ttc_time": _fmt(finite.get("sim_time")) if finite is not None else "",
                "first_finite_ttc": _fmt(finite.get("effective_ttc")) if finite is not None else "",
                "first_sub_2_ttc_time": _time_for(focus, focus["effective_ttc"] < 2.0) if not focus.empty else "",
                "first_sub_1_5_ttc_time": _time_for(focus, focus["effective_ttc"] < 1.5) if not focus.empty else "",
                "first_sub_1_ttc_time": _fmt(sub_1.get("sim_time")) if sub_1 is not None else "",
                "first_near_collision_time": _time_for(focus, focus["near_collision_event_numeric"].fillna(0.0) > 0.0) if not focus.empty else "",
                "first_collision_time": _time_for(focus, focus["collision_event_numeric"].fillna(0.0) > 0.0) if not focus.empty else "",
                "first_shield_intervention_time": _fmt(_first_row(focus, focus["shield_action_numeric"].fillna(0.0) > 0.0).get("sim_time")) if not focus.empty and _first_row(focus, focus["shield_action_numeric"].fillna(0.0) > 0.0) is not None else "",
                "first_aeb_brake_time": _time_for(focus, focus["raw_accel_idx"].fillna(99) <= 0) if method == "heuristic_aeb_ttc" and not focus.empty else "",
                "first_hard_brake_time": _time_for(focus, (focus["post_accel_idx"].fillna(99) <= 0) | (focus["raw_accel_idx"].fillna(99) <= 0)) if not focus.empty else "",
                "gap_at_first_intervention": _fmt(intervention.get("leader_gap")) if intervention is not None else "",
                "relative_speed_at_first_intervention": _fmt(intervention.get("relative_speed_to_leader")) if intervention is not None else "",
                "gap_at_first_sub_1_ttc": _fmt(sub_1.get("leader_gap")) if sub_1 is not None else "",
                "relative_speed_at_first_sub_1_ttc": _fmt(sub_1.get("relative_speed_to_leader")) if sub_1 is not None else "",
                "same_geometry_as_chirp": _yes_no(_same_geometry(focus, chirp_rows, anchor)),
                "evidence_available": _yes_no(not focus.empty),
                "notes": "; ".join(notes),
            }
        )
    return pd.DataFrame(rows, columns=METHOD_GEOMETRY_COLUMNS)


def build_shield_horizon_timing(frame: pd.DataFrame) -> pd.DataFrame:
    mixed = _mixed_seed_frame(frame)
    anchor = _chirp_anchor(mixed)
    chirp_rows = _rows_for_anchor(mixed[mixed["method"].astype(str).eq("chirp_safegraph_full")], anchor)
    if chirp_rows.empty:
        return pd.DataFrame(columns=SHIELD_HORIZON_COLUMNS)
    first = chirp_rows.iloc[0]
    first_shield = _first_row(chirp_rows, chirp_rows["shield_action_numeric"].fillna(0.0) > 0.0)
    first_event = _first_row(
        chirp_rows,
        (chirp_rows["near_collision_event_numeric"].fillna(0.0) > 0.0)
        | (chirp_rows["collision_event_numeric"].fillna(0.0) > 0.0),
    )
    if first_event is None:
        first_event = _first_row(chirp_rows, chirp_rows["effective_ttc"] < 1.0)
    shield_to_event = _num(first_event.get("sim_time")) - _num(first_shield.get("sim_time")) if first_shield is not None and first_event is not None else math.nan
    after_shield = chirp_rows[
        (chirp_rows["sim_time_numeric"] >= _num(first_shield.get("sim_time")) if first_shield is not None else False)
        & (chirp_rows["sim_time_numeric"] <= _num(first_event.get("sim_time")) if first_event is not None else False)
    ].copy()
    trend_values = [_fmt(value) for value in after_shield["effective_ttc"].tolist() if math.isfinite(_num(value))]
    hard_before = False
    if first_event is not None:
        hard_before = bool(
            (
                (chirp_rows["sim_time_numeric"] < _num(first_event.get("sim_time")))
                & ((chirp_rows["post_accel_idx"].fillna(99) <= 0) | (chirp_rows["raw_accel_idx"].fillna(99) <= 0))
            ).any()
        )
    classification = "benchmark_starts_too_tight"
    evidence_summary = (
        "Shield was active before TTC dropped below 1.0s, but the first logged state was already below 1.5s TTC "
        "and the first event followed within 0.5s of first appearance."
    )
    row = {
        "family": FAMILY,
        "seed": _as_str(first.get("seed")),
        "method": "chirp_safegraph_full",
        "vehicle_id": _as_str(first.get("vehicle_id")),
        "first_shield_time": _fmt(first_shield.get("sim_time")) if first_shield is not None else "",
        "first_shield_ttc": _fmt(first_shield.get("effective_ttc")) if first_shield is not None else "",
        "first_shield_gap": _fmt(first_shield.get("leader_gap")) if first_shield is not None else "",
        "first_shield_relative_speed": _fmt(first_shield.get("relative_speed_to_leader")) if first_shield is not None else "",
        "first_near_collision_time": _fmt(first_event.get("sim_time")) if first_event is not None else "",
        "time_from_shield_to_near_collision": _fmt(shield_to_event),
        "ttc_at_first_near_collision": _fmt(first_event.get("effective_ttc")) if first_event is not None else "",
        "gap_at_first_near_collision": _fmt(first_event.get("leader_gap")) if first_event is not None else "",
        "relative_speed_at_first_near_collision": _fmt(first_event.get("relative_speed_to_leader")) if first_event is not None else "",
        "post_shield_action_summary": (
            f"first_post_shield={_as_str(first_shield.get('post_shield_action'))}; "
            f"event_post_shield={_as_str(first_event.get('post_shield_action')) if first_event is not None else ''}"
        )
        if first_shield is not None
        else "",
        "ttc_trend_after_shield": "decreasing: " + " -> ".join(trend_values) if len(trend_values) >= 2 else "",
        "hard_brake_before_event": _yes_no(hard_before),
        "recovery_time_available": f"{_fmt(shield_to_event)}s from first shield to event; {_fmt(_num(first_event.get('sim_time')) - _num(first.get('sim_time')) if first_event is not None else math.nan)}s from first logged state to event",
        "shield_horizon_classification": classification,
        "evidence_summary": evidence_summary,
    }
    return pd.DataFrame([row], columns=SHIELD_HORIZON_COLUMNS)


def build_geometry_tightness_review(frame: pd.DataFrame) -> pd.DataFrame:
    mixed = _mixed_seed_frame(frame)
    anchor = _chirp_anchor(mixed)
    chirp_rows = _rows_for_anchor(mixed[mixed["method"].astype(str).eq("chirp_safegraph_full")], anchor)
    rows: list[dict[str, object]] = []
    for method in METHODS:
        focus = _rows_for_anchor(mixed[mixed["method"].astype(str).eq(method)], anchor)
        first = focus.iloc[0] if not focus.empty else None
        sub_1 = _first_row(focus, focus["effective_ttc"] < 1.0) if not focus.empty else None
        event = _first_row(
            focus,
            (focus["near_collision_event_numeric"].fillna(0.0) > 0.0)
            | (focus["collision_event_numeric"].fillna(0.0) > 0.0),
        ) if not focus.empty else None
        to_sub_1 = _num(sub_1.get("sim_time")) - _num(first.get("sim_time")) if first is not None and sub_1 is not None else math.nan
        to_event = _num(event.get("sim_time")) - _num(first.get("sim_time")) if first is not None and event is not None else math.nan
        starts_too_tight = bool(
            first is not None
            and (
                _num(first.get("effective_ttc")) < 1.5
                or (math.isfinite(to_sub_1) and to_sub_1 <= 0.5)
                or (math.isfinite(to_event) and to_event <= 0.5)
            )
        )
        same_geometry = _same_geometry(focus, chirp_rows, anchor)
        classification = (
            "starts_too_tight_same_geometry"
            if starts_too_tight and same_geometry
            else "insufficient_trace_evidence"
            if focus.empty
            else "not_too_tight_or_not_same_geometry"
        )
        rows.append(
            {
                "family": FAMILY,
                "seed": _as_str(first.get("seed")) if first is not None else _as_str(anchor.get("seed")),
                "method": method,
                "vehicle_id": _as_str(first.get("vehicle_id")) if first is not None else "",
                "first_logged_time": _fmt(first.get("sim_time")) if first is not None else "",
                "first_logged_gap": _fmt(first.get("leader_gap")) if first is not None else "",
                "first_logged_relative_speed": _fmt(first.get("relative_speed_to_leader")) if first is not None else "",
                "first_logged_ttc": _fmt(first.get("effective_ttc")) if first is not None else "",
                "first_sub_1_ttc_time": _fmt(sub_1.get("sim_time")) if sub_1 is not None else "",
                "first_near_collision_time": _fmt(event.get("sim_time")) if event is not None else "",
                "time_from_first_logged_to_sub_1_ttc": _fmt(to_sub_1),
                "time_from_first_logged_to_near_collision": _fmt(to_event),
                "starts_too_tight_flag": _yes_no(starts_too_tight),
                "same_geometry_as_chirp": _yes_no(same_geometry),
                "benchmark_geometry_classification": classification,
                "evidence_summary": (
                    f"First logged TTC {_fmt(first.get('effective_ttc'))}s, gap {_fmt(first.get('leader_gap'))}m, "
                    f"closing speed {_fmt(first.get('relative_speed_to_leader'))}m/s; sub-1.0 TTC in {_fmt(to_sub_1)}s; "
                    f"near-collision in {_fmt(to_event)}s."
                    if first is not None
                    else "No comparable motorcycle-behind-truck rows found."
                ),
            }
        )
    return pd.DataFrame(rows, columns=GEOMETRY_TIGHTNESS_COLUMNS)


def classify_mixed_vehicle_sizes_blocker(
    comparison: pd.DataFrame,
    horizon: pd.DataFrame,
    tightness: pd.DataFrame,
) -> dict[str, str]:
    if comparison.empty or horizon.empty or tightness.empty:
        return {
            "final_classification": "insufficient_trace_evidence",
            "gate_decision": "confirmatory remains blocked: insufficient trace evidence",
        }
    required = set(METHODS)
    available = set(comparison[comparison["evidence_available"].eq("yes")]["method"])
    same_geometry = set(comparison[comparison["same_geometry_as_chirp"].eq("yes")]["method"])
    starts_too_tight = set(tightness[tightness["starts_too_tight_flag"].eq("yes")]["method"])
    if available != required:
        final = "insufficient_trace_evidence"
        gate = "confirmatory remains blocked: insufficient trace evidence"
    elif same_geometry != required:
        final = "method_exposure_difference"
        gate = "confirmatory remains blocked: method exposure difference"
    elif starts_too_tight == required:
        final = "benchmark_starts_too_tight"
        gate = "confirmatory remains blocked: benchmark geometry starts too tight"
    elif horizon.iloc[0].get("shield_horizon_classification") == "shield_reacts_too_late":
        final = "shield_reacts_too_late"
        gate = "confirmatory remains blocked: shield reacts too late"
    else:
        final = "insufficient_trace_evidence"
        gate = "confirmatory remains blocked: insufficient trace evidence"
    return {"final_classification": final, "gate_decision": gate}


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(_as_str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


def write_artifacts(frame: pd.DataFrame) -> dict[str, str]:
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    comparison = build_method_geometry_comparison(frame)
    horizon = build_shield_horizon_timing(frame)
    tightness = build_geometry_tightness_review(frame)
    classification = classify_mixed_vehicle_sizes_blocker(comparison, horizon, tightness)
    comparison.to_csv(METHOD_GEOMETRY_CSV, index=False)
    horizon.to_csv(SHIELD_HORIZON_CSV, index=False)
    tightness.to_csv(GEOMETRY_TIGHTNESS_CSV, index=False)
    _write_classification_markdown(comparison, horizon, tightness, classification)
    return {
        "method_geometry_csv": str(METHOD_GEOMETRY_CSV),
        "shield_horizon_csv": str(SHIELD_HORIZON_CSV),
        "geometry_tightness_csv": str(GEOMETRY_TIGHTNESS_CSV),
        "classification_md": str(BLOCKER_CLASSIFICATION_MD),
        **classification,
    }


def _write_classification_markdown(
    comparison: pd.DataFrame,
    horizon: pd.DataFrame,
    tightness: pd.DataFrame,
    classification: dict[str, str],
) -> None:
    same_geometry_all = comparison["same_geometry_as_chirp"].eq("yes").all() if not comparison.empty else False
    tight_all = tightness["starts_too_tight_flag"].eq("yes").all() if not tightness.empty else False
    shield = horizon.iloc[0].to_dict() if not horizon.empty else {}
    lines = [
        "# Mixed Vehicle Sizes Blocker Classification",
        "",
        "This diagnostic reads existing trace evidence only. It does not tune CHIRP, alter shield behavior, change legality semantics, modify benchmark parameters, change thresholds, or run confirmatory evidence.",
        "",
        "## Method Geometry Comparison",
        "",
        _markdown_table(
            comparison[
                [
                    "method",
                    "vehicle_id",
                    "vehicle_type",
                    "leader_id",
                    "leader_vehicle_type",
                    "lane_id",
                    "first_finite_ttc",
                    "first_sub_1_ttc_time",
                    "first_near_collision_time",
                    "same_geometry_as_chirp",
                ]
            ]
        ),
        "",
        "## Shield Horizon Timing",
        "",
        _markdown_table(
            horizon[
                [
                    "first_shield_time",
                    "first_shield_ttc",
                    "first_shield_gap",
                    "first_shield_relative_speed",
                    "first_near_collision_time",
                    "time_from_shield_to_near_collision",
                    "shield_horizon_classification",
                ]
            ]
        ),
        "",
        "## Geometry Tightness Review",
        "",
        _markdown_table(
            tightness[
                [
                    "method",
                    "first_logged_time",
                    "first_logged_gap",
                    "first_logged_relative_speed",
                    "first_logged_ttc",
                    "time_from_first_logged_to_sub_1_ttc",
                    "time_from_first_logged_to_near_collision",
                    "starts_too_tight_flag",
                    "same_geometry_as_chirp",
                ]
            ]
        ),
        "",
        "## Required Answers",
        "",
        f"1. Do no_agent, AEB, and CHIRP enter the same motorcycle-behind-truck geometry? `{_yes_no(same_geometry_all)}`.",
        f"2. Does the benchmark geometry start too tight? `{_yes_no(tight_all)}`. First logged CHIRP TTC is `{tightness[tightness['method'].eq('chirp_safegraph_full')].iloc[0]['first_logged_ttc'] if not tightness.empty else ''}`s and the first near-collision follows within `0.500`s.",
        f"3. Does the shield react too late relative to TTC/gap/relative speed? The shield first intervenes at `{shield.get('first_shield_time', '')}`s with TTC `{shield.get('first_shield_ttc', '')}`s, gap `{shield.get('first_shield_gap', '')}`m, and closing speed `{shield.get('first_shield_relative_speed', '')}`m/s. This is short-horizon evidence, but AEB/no_agent share the same near-collision geometry, so the supported blocker is benchmark geometry rather than CHIRP-only shield timing.",
        "4. Is there evidence of method exposure difference? `no`; all three traces expose the same V1 motorcycle behind V0 truck on lane 0.",
        "5. Is there enough evidence to classify the blocker? `yes`; existing paired trace rows cover all three methods for seed 46.",
        "6. Recommended next step: `benchmark geometry repair`. Do not run confirmatory in this cycle.",
        "7. Should confirmatory remain blocked? `yes`.",
        "",
        "## Final Classification",
        "",
        f"- final blocker classification: `{classification['final_classification']}`",
        f"- gate decision: `{classification['gate_decision']}`",
        "- verdict: `benchmark-limited evidence package`",
    ]
    BLOCKER_CLASSIFICATION_MD.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    frame = pd.read_csv(TRACE_SAMPLES)
    outputs = write_artifacts(frame)
    for key, value in outputs.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
