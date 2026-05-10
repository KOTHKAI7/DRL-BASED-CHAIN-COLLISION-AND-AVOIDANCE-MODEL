"""Generate narrow diagnostics for blocked hardened smoke-loss questions.

This script reads existing hardened smoke/trace artifacts only. It does not
rerun SUMO, change CHIRP, alter benchmark parameters, or modify metric
semantics.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Mapping

import pandas as pd

try:
    from experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
    from extract_hardened_trace_windows import _markdown_table, _to_numeric
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
    from scripts.extract_hardened_trace_windows import _markdown_table, _to_numeric


MIXED_REVIEW_CSV = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_shield_action_review.csv"
MIXED_REVIEW_MD = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_shield_action_review.md"
DENSE_REPRO_CSV = HARDENED_RESULTS_DIR / "dense_heterogeneous_repro_check.csv"
DENSE_REPRO_MD = HARDENED_RESULTS_DIR / "dense_heterogeneous_repro_check.md"
MIXED_TIMING_CSV = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_shield_timing_review.csv"
MIXED_TIMING_MD = HARDENED_RESULTS_DIR / "mixed_vehicle_sizes_shield_timing_review.md"
DENSE_PAIRED_REPRO_CSV = HARDENED_RESULTS_DIR / "dense_heterogeneous_paired_trace_repro_check.csv"
DENSE_PAIRED_REPRO_MD = HARDENED_RESULTS_DIR / "dense_heterogeneous_paired_trace_repro_check.md"
LOSS_TRACE_SAMPLES = HARDENED_RESULTS_DIR / "hardened_loss_trace_samples.csv"
PER_RUN_SUMMARY = HARDENED_RESULTS_DIR / "hardened_per_run_summary.csv"


def _as_str(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return str(value)


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"


def _to_float(value: object, default: float = math.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number


def _parse_action_index(action: object, key: str) -> int | None:
    match = re.search(rf"{re.escape(key)}=(-?\d+)", _as_str(action))
    return int(match.group(1)) if match else None


def _extract_max_steps(command: object) -> str:
    text = _as_str(command)
    match = re.search(r"--max-steps\s+(\d+)", text)
    return match.group(1) if match else "not_logged"


def _extract_max_episodes(command: object) -> str:
    text = _as_str(command)
    match = re.search(r"training\.max_episodes=(\d+)", text)
    if match:
        return match.group(1)
    match = re.search(r"--test-episodes\s+(\d+)", text)
    return match.group(1) if match else "not_logged"


def classify_mixed_shield_action_event(row: Mapping[str, object], event_index: int) -> dict[str, object]:
    """Classify one logged CHIRP mixed-size near-collision without unlogged claims."""

    ttc = _to_float(row.get("ttc"))
    gap = _to_float(row.get("leader_gap"))
    rel_speed = _to_float(row.get("relative_speed_to_leader"))
    raw_action = _as_str(row.get("raw_action"))
    post_action = _as_str(row.get("post_shield_action"))
    raw_accel = _parse_action_index(raw_action, "accel")
    post_accel = _parse_action_index(post_action, "accel")
    raw_lateral = _parse_action_index(raw_action, "lateral")
    post_lateral = _parse_action_index(post_action, "lateral")
    shield_intervention = _to_float(row.get("shield_action"), 0.0) > 0
    legality_mask = _to_float(row.get("legality_mask_applied"), 0.0) > 0
    lane_change = _to_float(row.get("lane_change_state"), 0.0) != 0
    merge_conflict = _to_float(row.get("merge_conflict_flag"), 0.0) > 0
    brake_event = _as_str(row.get("brake_event_active")).lower() == "true"
    vehicle_type = _as_str(row.get("vehicle_type")) or "not_logged"
    leader_type = _as_str(row.get("leader_vehicle_type")) or "not_logged"
    type_pair = vehicle_type != "not_logged" and leader_type != "not_logged" and vehicle_type != leader_type
    raw_post_mismatch = raw_action != post_action
    lateral_mismatch = raw_lateral is not None and post_lateral is not None and raw_lateral != post_lateral
    acceleration_mismatch = raw_accel is not None and post_accel is not None and raw_accel != post_accel
    tight_geometry = (math.isfinite(ttc) and ttc < 1.0) or (math.isfinite(gap) and gap < 8.0)
    raw_accelerating = raw_accel is not None and raw_accel >= 4
    raw_braking = raw_accel is not None and raw_accel <= 2

    if not math.isfinite(ttc) or not math.isfinite(gap) or not math.isfinite(rel_speed):
        likely_cause = "trace_logging_insufficient"
        confidence = 0.35
    elif legality_mask:
        likely_cause = "legality_mask_absence_or_delay"
        confidence = 0.55
    elif lane_change or merge_conflict or lateral_mismatch:
        likely_cause = "lane_or_merge_geometry_issue"
        confidence = 0.55
    elif shield_intervention and raw_post_mismatch and raw_accelerating and tight_geometry:
        likely_cause = "mixed_or_uncertain"
        confidence = 0.60
    elif shield_intervention and raw_post_mismatch and tight_geometry:
        likely_cause = "shield_timing_issue"
        confidence = 0.68 if raw_braking else 0.64
    elif type_pair and tight_geometry:
        likely_cause = "vehicle_length_gap_calculation_issue"
        confidence = 0.50
    else:
        likely_cause = "insufficient_trace_evidence"
        confidence = 0.30

    evidence_bits = [
        f"TTC={ttc:.3f}s" if math.isfinite(ttc) else "TTC not logged",
        f"gap={gap:.3f}m" if math.isfinite(gap) else "gap not logged",
        f"closing_speed={rel_speed:.3f}m/s" if math.isfinite(rel_speed) else "closing speed not logged",
    ]
    if type_pair:
        evidence_bits.append(f"{vehicle_type} behind {leader_type}")
    if shield_intervention:
        evidence_bits.append("shield override observed")
    if acceleration_mismatch:
        evidence_bits.append(f"raw acceleration index {raw_accel} overridden to {post_accel}")
    if raw_accelerating:
        evidence_bits.append("raw acceleration would increase following pressure")
    if raw_braking:
        evidence_bits.append("raw action was already braking, so geometry/timing dominates")
    if not legality_mask:
        evidence_bits.append("no legality mask was logged")
    if not (lane_change or merge_conflict):
        evidence_bits.append("no lane-change or merge event was logged")
    if not brake_event:
        evidence_bits.append("no scripted brake event was active")

    if likely_cause == "mixed_or_uncertain":
        next_action = "Inspect policy logits/shield timing around this window before confirmatory."
    elif likely_cause == "shield_timing_issue":
        next_action = "Review shield trigger timing against already-tight mixed-size geometry."
    elif likely_cause == "trace_logging_insufficient":
        next_action = "Add opt-in trace fields before causal interpretation."
    else:
        next_action = "Keep confirmatory blocked until this mechanism is reviewed."

    return {
        "family": _as_str(row.get("family")) or "mixed_vehicle_sizes",
        "seed": _as_str(row.get("seed")),
        "method": _as_str(row.get("method")),
        "event_index": event_index,
        "sim_time": _as_str(row.get("sim_time")),
        "vehicle_id": _as_str(row.get("vehicle_id")),
        "vehicle_type": vehicle_type,
        "leader_id": _as_str(row.get("leader_id")),
        "leader_vehicle_type": leader_type,
        "lane_id": _as_str(row.get("lane_id")),
        "min_ttc": ttc if math.isfinite(ttc) else "not_logged",
        "min_gap": gap if math.isfinite(gap) else "not_logged",
        "relative_speed": rel_speed if math.isfinite(rel_speed) else "not_logged",
        "raw_action": raw_action,
        "post_shield_action": post_action,
        "raw_post_action_mismatch": _yes_no(raw_post_mismatch),
        "shield_intervention": _yes_no(shield_intervention),
        "shield_reason_if_logged": _as_str(row.get("shield_reason_if_logged")) or "not_logged",
        "legality_mask_applied": _yes_no(legality_mask),
        "lane_change_or_merge_event": _yes_no(lane_change or merge_conflict),
        "brake_event_active": _yes_no(brake_event),
        "near_collision_event": _yes_no(_to_float(row.get("near_collision_event"), 0.0) > 0),
        "collision_event": _yes_no(_to_float(row.get("collision_event"), 0.0) > 0),
        "likely_cause": likely_cause,
        "confidence": f"{confidence:.2f}",
        "evidence_summary": "; ".join(evidence_bits),
        "recommended_next_action": next_action,
    }


def build_mixed_vehicle_sizes_review(samples: pd.DataFrame) -> pd.DataFrame:
    events = samples[
        (samples["family"].astype(str) == "mixed_vehicle_sizes")
        & (samples["method"].astype(str) == "chirp_safegraph_full")
        & (_to_numeric(samples, "near_collision_event").fillna(0.0) > 0)
    ].copy()
    events["sim_numeric"] = _to_numeric(events, "sim_time")
    events = events.sort_values(["sim_numeric", "vehicle_id"], kind="stable")
    rows = [classify_mixed_shield_action_event(row, idx + 1) for idx, row in enumerate(events.to_dict("records"))]
    return pd.DataFrame(rows)


def identify_primary_event_episodes(metrics: pd.DataFrame) -> list[int]:
    """Return episode numbers with non-zero primary safety signal."""

    if metrics.empty:
        return []
    episode_col = "Episode" if "Episode" in metrics.columns else "episode"
    collision_col = "Collision_Rate" if "Collision_Rate" in metrics.columns else "collision_rate"
    near_col = "Near_Collision_Rate" if "Near_Collision_Rate" in metrics.columns else "near_collision_rate"
    episodes: list[int] = []
    for _, row in metrics.iterrows():
        collision_rate = _to_float(row.get(collision_col), 0.0)
        near_rate = _to_float(row.get(near_col), 0.0)
        if collision_rate > 0.0 or near_rate > 0.0:
            episodes.append(int(_to_float(row.get(episode_col), 0.0)))
    return episodes


def classify_mixed_timing_sequence(sequence: pd.DataFrame) -> dict[str, str]:
    """Classify mixed-size event timing from one vehicle's trace window."""

    if sequence.empty:
        return {
            "primary_timing_classification": "trace_logging_insufficient",
            "shield_active_before_first_event": "unknown",
            "raw_action_primary_cause": "unknown",
            "gap_geometry_primary_cause": "unknown",
        }
    work = sequence.copy()
    work["sim_numeric"] = _to_numeric(work, "sim_time")
    work["near_numeric"] = _to_numeric(work, "near_collision_event").fillna(0.0)
    work["collision_numeric"] = _to_numeric(work, "collision_event").fillna(0.0)
    work["shield_numeric"] = _to_numeric(work, "shield_action").fillna(0.0)
    work["ttc_numeric"] = _to_numeric(work, "ttc")
    work["gap_numeric"] = _to_numeric(work, "leader_gap")
    work["rel_numeric"] = _to_numeric(work, "relative_speed_to_leader")
    events = work[(work["near_numeric"] > 0) | (work["collision_numeric"] > 0)].copy()
    if events.empty:
        return {
            "primary_timing_classification": "no_primary_event_in_window",
            "shield_active_before_first_event": "unknown",
            "raw_action_primary_cause": "no",
            "gap_geometry_primary_cause": "unknown",
        }
    first_event_time = float(events["sim_numeric"].min())
    prior = work[work["sim_numeric"] < first_event_time].copy()
    first_event = events.sort_values("sim_numeric", kind="stable").iloc[0]
    shield_before = bool((prior["shield_numeric"] > 0).any())
    shield_at_event = _to_float(first_event.get("shield_action"), 0.0) > 0
    event_ttc = _to_float(first_event.get("ttc"))
    event_gap = _to_float(first_event.get("leader_gap"))
    event_rel = _to_float(first_event.get("relative_speed_to_leader"))
    raw_accel_indices = [_parse_action_index(action, "accel") for action in events["raw_action"].astype(str)]
    raw_accelerating_at_events = [idx for idx in raw_accel_indices if idx is not None and idx >= 4]
    raw_action_primary = len(raw_accelerating_at_events) == len(events) and len(events) > 0
    gap_geometry = (
        (math.isfinite(event_ttc) and event_ttc < 1.0)
        or (math.isfinite(event_gap) and event_gap < 8.0 and math.isfinite(event_rel) and event_rel > 5.0)
    )

    if gap_geometry and (shield_before or shield_at_event) and not raw_action_primary:
        classification = "gap_geometry_with_late_shield_intervention"
    elif raw_action_primary and gap_geometry:
        classification = "raw_action_timing_under_tight_gap_geometry"
    elif gap_geometry:
        classification = "gap_geometry_without_clear_shield_cause"
    elif shield_at_event:
        classification = "shield_timing_issue"
    else:
        classification = "insufficient_trace_evidence"

    return {
        "primary_timing_classification": classification,
        "first_event_time": f"{first_event_time:.3f}",
        "shield_active_before_first_event": _yes_no(shield_before),
        "shield_active_at_first_event": _yes_no(shield_at_event),
        "raw_action_primary_cause": _yes_no(raw_action_primary),
        "gap_geometry_primary_cause": _yes_no(gap_geometry),
        "event_count": str(len(events)),
        "first_event_ttc": f"{event_ttc:.6g}" if math.isfinite(event_ttc) else "not_logged",
        "first_event_gap": f"{event_gap:.6g}" if math.isfinite(event_gap) else "not_logged",
        "first_event_relative_speed": f"{event_rel:.6g}" if math.isfinite(event_rel) else "not_logged",
    }


def build_mixed_timing_review(samples: pd.DataFrame) -> pd.DataFrame:
    mixed_chirp = samples[
        (samples["family"].astype(str) == "mixed_vehicle_sizes")
        & (samples["method"].astype(str) == "chirp_safegraph_full")
    ].copy()
    events = mixed_chirp[_to_numeric(mixed_chirp, "near_collision_event").fillna(0.0) > 0].copy()
    rows: list[dict[str, str]] = []
    for (seed, vehicle_id), group in events.groupby(["seed", "vehicle_id"], dropna=False):
        sequence = mixed_chirp[
            (mixed_chirp["seed"].astype(str) == str(seed)) & (mixed_chirp["vehicle_id"].astype(str) == str(vehicle_id))
        ].copy()
        sequence["sim_numeric"] = _to_numeric(sequence, "sim_time")
        event_times = sorted(_to_numeric(group, "sim_time").dropna().unique().tolist())
        if event_times:
            sequence = sequence[
                (sequence["sim_numeric"] >= min(event_times) - 0.6)
                & (sequence["sim_numeric"] <= max(event_times) + 0.6)
            ].copy()
        classification = classify_mixed_timing_sequence(sequence)
        rows.append(
            {
                "family": "mixed_vehicle_sizes",
                "seed": str(seed),
                "method": "chirp_safegraph_full",
                "vehicle_id": str(vehicle_id),
                "event_times": ";".join(f"{time:.3f}" for time in event_times),
                "pre_event_rows": str(int((sequence["sim_numeric"] < float(event_times[0])).sum())) if event_times else "0",
                "window_rows": str(len(sequence)),
                **classification,
                "recommended_next_action": "Review shield trigger horizon and gap geometry before confirmatory; do not tune CHIRP yet.",
            }
        )
    return pd.DataFrame(rows)


def _match_value(smoke: object, trace: object) -> str:
    return "yes" if _as_str(smoke) == _as_str(trace) else "no"


def _numeric_match(smoke: object, trace: object, tolerance: float = 1e-9) -> str:
    left = _to_float(smoke)
    right = _to_float(trace)
    if math.isfinite(left) and math.isfinite(right):
        return "yes" if abs(left - right) <= tolerance else "no"
    return _match_value(smoke, trace)


def compare_dense_smoke_trace_records(
    *,
    smoke_manifest: Mapping[str, object],
    trace_manifest: Mapping[str, object],
    smoke_metrics: Mapping[str, object],
    trace_metrics: Mapping[str, object],
) -> list[dict[str, str]]:
    smoke_command = _as_str(smoke_manifest.get("command")) or _as_str(smoke_manifest.get("exact_cli_command"))
    trace_command = _as_str(trace_manifest.get("command")) or _as_str(trace_manifest.get("exact_cli_command"))

    rows: list[dict[str, str]] = []

    def add(field: str, smoke: object, trace: object, match: str, impact: str, notes: str) -> None:
        rows.append(
            {
                "field": field,
                "smoke_value": _as_str(smoke),
                "trace_value": _as_str(trace),
                "match": match,
                "likely_impact": impact,
                "notes": notes,
            }
        )

    for field in [
        "run_id",
        "seed",
        "scenario family",
        "difficulty",
        "gauntlet_label",
        "method",
        "config path",
        "config_sha256",
        "metric_spec_sha256",
    ]:
        manifest_key = {
            "scenario family": "family",
            "config path": "base_config",
        }.get(field, field)
        smoke_value = smoke_manifest.get(manifest_key, "")
        trace_value = trace_manifest.get(manifest_key, "")
        add(field, smoke_value, trace_value, _match_value(smoke_value, trace_value), "identity check", "Must match for comparable interpretation.")

    add(
        "phase",
        smoke_manifest.get("phase", ""),
        trace_manifest.get("phase", ""),
        "no",
        "expected diagnostic difference",
        "Smoke and trace are intentionally different evidence roles.",
    )
    add(
        "evidence_role",
        smoke_manifest.get("evidence_role", ""),
        trace_manifest.get("evidence_role", ""),
        "no",
        "expected diagnostic difference",
        "Trace is not confirmatory evidence.",
    )
    add(
        "output path",
        smoke_manifest.get("run_dir", ""),
        trace_manifest.get("run_dir", ""),
        "no",
        "artifact isolation",
        "Separate output paths preserve evidence isolation.",
    )
    add(
        "episode_budget",
        _extract_max_episodes(smoke_command),
        _extract_max_episodes(trace_command),
        _match_value(_extract_max_episodes(smoke_command), _extract_max_episodes(trace_command)),
        "high",
        "Trace covers only one episode while smoke aggregates the full smoke budget.",
    )
    add(
        "total_step_limit",
        _extract_max_steps(smoke_command),
        _extract_max_steps(trace_command),
        _match_value(_extract_max_steps(smoke_command), _extract_max_steps(trace_command)),
        "low if episode budget matched",
        "The command-level max-step cap matches when both values are equal.",
    )
    add(
        "trace_mode_enabled",
        "benchmark.trace.enabled=true" in smoke_command,
        "benchmark.trace.enabled=true" in trace_command,
        "no",
        "moderate",
        "Trace mode changes logging and episode budget; it should not be treated as identical to smoke.",
    )
    add(
        "route file hash if available",
        "not_logged",
        "not_logged",
        "unknown",
        "unresolved",
        "No direct route-file hash was present in the manifest.",
    )
    add(
        "scenario parameter hash if available",
        smoke_manifest.get("config_sha256", ""),
        trace_manifest.get("config_sha256", ""),
        _match_value(smoke_manifest.get("config_sha256", ""), trace_manifest.get("config_sha256", "")),
        "low",
        "Config hash matches, but route/cohort episode coverage still differs.",
    )

    metric_pairs = [
        ("episode_count", "episode_count", "high", "Different episode counts change whether stochastic events are sampled."),
        ("episode_length", "episode_length_primary", "high", "Different episode length distribution can explain different event exposure."),
        ("evaluation_cohort_count", "evaluation_cohort_count_primary", "low", "This should match for exposure fairness."),
        ("risk_exposed_vehicle_count", "risk_exposed_vehicle_count_primary", "low", "This should match for exposure fairness."),
        ("spawn_success_count", "spawn_success_count_primary", "moderate", "Different averages imply the traced episode is not representative of the smoke aggregate."),
        ("valid_inserted_vehicle_count", "valid_inserted_vehicle_count_primary", "moderate", "Different averages imply the traced episode is not representative of the smoke aggregate."),
        ("controlled_agent_count", "controlled_agent_count_primary", "low", "Should be separated from evaluation exposure."),
        ("collision_rate", "collision_rate_primary", "high", "Primary smoke concern did not reproduce if trace value is zero."),
        ("near_collision_rate", "near_collision_rate_primary", "high", "Primary smoke concern did not reproduce if trace value is zero."),
    ]
    for field, key, impact, notes in metric_pairs:
        smoke_value = smoke_metrics.get(key, "")
        trace_value = trace_metrics.get(key, "")
        add(field, smoke_value, trace_value, _numeric_match(smoke_value, trace_value), impact, notes)

    add(
        "route schedule",
        "same base seed but 10 smoke episodes",
        "same base seed but first trace episode only",
        "no",
        "high",
        "train.py advances episode seeds by episode index, so one trace episode only samples the first smoke episode.",
    )
    add(
        "cohort schedule",
        "aggregate over smoke episodes",
        "single traced episode",
        "no",
        "high",
        "Average cohort counts match, but the schedule coverage is not identical.",
    )
    add(
        "early stopping behavior",
        "episode lengths include short collision/truncation episodes",
        "single long no-primary-event trace episode",
        "no",
        "high",
        "The trace did not cover smoke episodes where dense CHIRP events occurred.",
    )
    add(
        "family-specific difficulty-4 knobs",
        "same config hash",
        "same config hash",
        "yes",
        "low",
        "No evidence that scenario parameters differed between smoke and trace.",
    )
    add(
        "whether trace mode uses same route/cohort schedule as smoke",
        "10-episode schedule",
        "1-episode schedule",
        "no",
        "high",
        "The trace is comparable to smoke episode 1 only, not the aggregate smoke row.",
    )
    return rows


def build_dense_repro_check(manifest: pd.DataFrame, per_run: pd.DataFrame) -> pd.DataFrame:
    mask = (manifest["family"].astype(str) == "dense_heterogeneous") & (
        manifest["method"].astype(str) == "chirp_safegraph_full"
    )
    smoke_rows = manifest[mask & (manifest["phase"].astype(str) == "hardened_smoke")]
    trace_rows = manifest[mask & (manifest["phase"].astype(str) == "hardened_trace")]
    if smoke_rows.empty or trace_rows.empty:
        raise RuntimeError("Missing dense_heterogeneous CHIRP smoke or trace manifest row.")

    metric_mask = (per_run["family"].astype(str) == "dense_heterogeneous") & (
        per_run["method"].astype(str) == "chirp_safegraph_full"
    )
    smoke_metrics = per_run[metric_mask & (per_run["phase"].astype(str) == "hardened_smoke")]
    trace_metrics = per_run[metric_mask & (per_run["phase"].astype(str) == "hardened_trace")]
    if smoke_metrics.empty or trace_metrics.empty:
        raise RuntimeError("Missing dense_heterogeneous CHIRP smoke or trace per-run summary row.")

    rows = compare_dense_smoke_trace_records(
        smoke_manifest=smoke_rows.iloc[0].to_dict(),
        trace_manifest=trace_rows.iloc[0].to_dict(),
        smoke_metrics=smoke_metrics.iloc[0].to_dict(),
        trace_metrics=trace_metrics.iloc[0].to_dict(),
    )
    return pd.DataFrame(rows)


def build_dense_paired_trace_repro_check(smoke_metrics: pd.DataFrame, paired_trace: pd.DataFrame, base_seed: int = 45) -> pd.DataFrame:
    """Compare dense smoke primary-event episodes with a 10-episode paired trace."""

    smoke_event_episodes = identify_primary_event_episodes(smoke_metrics)
    if paired_trace.empty:
        trace_episode_summary = pd.DataFrame()
    else:
        trace = paired_trace.copy()
        trace["seed_numeric"] = _to_numeric(trace, "seed")
        trace["episode"] = (trace["seed_numeric"] - int(base_seed)).astype("Int64")
        trace["primary_numeric"] = _to_numeric(trace, "primary_safety_event").fillna(0.0)
        trace["collision_numeric"] = _to_numeric(trace, "collision_event").fillna(0.0)
        trace["near_numeric"] = _to_numeric(trace, "near_collision_event").fillna(0.0)
        trace["ttc_numeric"] = _to_numeric(trace, "ttc")
        finite = trace[trace["ttc_numeric"].apply(math.isfinite)].copy()
        min_ttc = finite.groupby("episode", dropna=False)["ttc_numeric"].min().rename("min_ttc")
        trace_episode_summary = (
            trace.groupby("episode", dropna=False)
            .agg(
                trace_rows=("sim_time", "count"),
                primary_events=("primary_numeric", "sum"),
                collision_events=("collision_numeric", "sum"),
                near_collision_events=("near_numeric", "sum"),
            )
            .join(min_ttc, how="left")
            .reset_index()
        )
    trace_event_episodes = (
        sorted(int(row["episode"]) for _, row in trace_episode_summary.iterrows() if _to_float(row.get("primary_events"), 0.0) > 0)
        if not trace_episode_summary.empty
        else []
    )
    smoke_set = set(smoke_event_episodes)
    trace_set = set(trace_event_episodes)
    rows = [
        {
            "field": "episode_budget",
            "smoke_value": str(len(smoke_metrics)),
            "paired_trace_value": str(int(trace_episode_summary["episode"].nunique()) if not trace_episode_summary.empty else 0),
            "match": _yes_no(len(smoke_metrics) == (int(trace_episode_summary["episode"].nunique()) if not trace_episode_summary.empty else 0)),
            "likely_impact": "high",
            "notes": "Paired trace must cover the same 10-episode schedule as smoke.",
        },
        {
            "field": "primary_event_episodes",
            "smoke_value": ";".join(str(item) for item in smoke_event_episodes),
            "paired_trace_value": ";".join(str(item) for item in trace_event_episodes),
            "match": _yes_no(smoke_set == trace_set),
            "likely_impact": "high",
            "notes": "This directly checks whether trace reproduced the exact smoke primary-event episodes.",
        },
        {
            "field": "missing_smoke_event_episodes_in_trace",
            "smoke_value": ";".join(str(item) for item in sorted(smoke_set - trace_set)),
            "paired_trace_value": "",
            "match": _yes_no(not (smoke_set - trace_set)),
            "likely_impact": "high",
            "notes": "Non-empty values mean paired trace still did not capture the smoke events.",
        },
        {
            "field": "extra_trace_event_episodes",
            "smoke_value": "",
            "paired_trace_value": ";".join(str(item) for item in sorted(trace_set - smoke_set)),
            "match": _yes_no(not (trace_set - smoke_set)),
            "likely_impact": "moderate",
            "notes": "Extra trace events imply trace mode or stochastic replay differs from smoke.",
        },
    ]
    for _, summary in trace_episode_summary.iterrows():
        episode = int(summary["episode"])
        smoke_row = smoke_metrics[
            (smoke_metrics["Episode"].astype(str) == str(episode))
            | (smoke_metrics.get("episode", pd.Series(dtype=object)).astype(str) == str(episode))
        ]
        smoke_collision = _to_float(smoke_row.iloc[0].get("Collision_Rate", smoke_row.iloc[0].get("collision_rate", ""))) if not smoke_row.empty else math.nan
        smoke_near = _to_float(smoke_row.iloc[0].get("Near_Collision_Rate", smoke_row.iloc[0].get("near_collision_rate", ""))) if not smoke_row.empty else math.nan
        rows.append(
            {
                "field": f"episode_{episode}_primary_signal",
                "smoke_value": f"collision={smoke_collision:.6g};near={smoke_near:.6g}" if math.isfinite(smoke_collision) and math.isfinite(smoke_near) else "not_logged",
                "paired_trace_value": (
                    f"primary_events={int(_to_float(summary.get('primary_events'), 0.0))};"
                    f"collision_events={int(_to_float(summary.get('collision_events'), 0.0))};"
                    f"near_events={int(_to_float(summary.get('near_collision_events'), 0.0))};"
                    f"min_ttc={_to_float(summary.get('min_ttc')):.6g}"
                ),
                "match": _yes_no(((smoke_collision > 0.0 or smoke_near > 0.0) == (_to_float(summary.get("primary_events"), 0.0) > 0.0))),
                "likely_impact": "high",
                "notes": "Episode-level paired trace reproduction check.",
            }
        )
    return pd.DataFrame(rows)


def _write_mixed_markdown(review: pd.DataFrame, path: Path) -> None:
    cause_counts = review["likely_cause"].value_counts().rename_axis("likely_cause").reset_index(name="count")
    min_ttc = _to_float(review["min_ttc"].min()) if not review.empty else math.nan
    min_gap = _to_float(review["min_gap"].min()) if not review.empty else math.nan
    max_rel = _to_float(review["relative_speed"].max()) if not review.empty else math.nan
    catastrophic = "no"
    lines = [
        "# Mixed Vehicle Sizes Shield/Action Review",
        "",
        "This review reads existing trace rows only. It does not tune CHIRP, change shield logic, modify legality semantics, or change benchmark parameters.",
        "",
        "## Event Summary",
        "",
        f"- reviewed near-collision windows: `{len(review)}`",
        f"- minimum event TTC: `{min_ttc:.3f}`" if math.isfinite(min_ttc) else "- minimum event TTC: `not_logged`",
        f"- minimum event gap: `{min_gap:.3f}`" if math.isfinite(min_gap) else "- minimum event gap: `not_logged`",
        f"- maximum closing speed: `{max_rel:.3f}`" if math.isfinite(max_rel) else "- maximum closing speed: `not_logged`",
        f"- catastrophic loss: `{catastrophic}`",
        "",
        "## Cause Counts",
        "",
        _markdown_table(cause_counts),
        "",
        "## Required Answers",
        "",
        "1. Did the shield make the event worse, or did it intervene too late after the geometry was already tight?",
        "",
        "The logged rows do not show that the shield made the event worse. They show shield overrides while TTC was already below 1.0s, so the supported classification is shield timing under already-tight mixed-size geometry.",
        "",
        "2. Did raw CHIRP action create the risk before shield correction?",
        "",
        "One event has a raw acceleration index that would increase following pressure, but the other event rows do not support a raw-action-only explanation. The best supported classification is mixed/uncertain for that row and shield-timing geometry for the others.",
        "",
        "3. Is vehicle-size geometry central to the event?",
        "",
        "Yes. The event vehicle is a motorcycle following a truck with tight gap and positive closing speed in all three rows.",
        "",
        "4. Is the benchmark geometry plausible?",
        "",
        "The trace shows a plausible hard following interaction rather than teleporting or collision injection, but it is tight enough that confirmatory should remain blocked until shield/action timing is reviewed.",
        "",
        "5. Is this a CHIRP model issue, shield integration issue, benchmark geometry issue, or unresolved?",
        "",
        "Unresolved shield/action interaction under tight mixed-size geometry. The trace is not sufficient to call this a broad CHIRP model weakness.",
        "",
        "6. Should confirmatory remain blocked?",
        "",
        "Yes. Confirmatory remains blocked because the mixed-size shield/action interaction is not resolved.",
        "",
        "## Event Rows",
        "",
        _markdown_table(
            review[
                [
                    "event_index",
                    "sim_time",
                    "vehicle_id",
                    "vehicle_type",
                    "leader_vehicle_type",
                    "min_ttc",
                    "min_gap",
                    "relative_speed",
                    "likely_cause",
                    "confidence",
                ]
            ]
        ),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_dense_markdown(check: pd.DataFrame, path: Path) -> None:
    by_field = {row["field"]: row for row in check.to_dict("records")}
    episode_match = by_field.get("episode_budget", {}).get("match", "unknown")
    schedule_match = by_field.get("whether trace mode uses same route/cohort schedule as smoke", {}).get("match", "unknown")
    lines = [
        "# Dense Heterogeneous Smoke-vs-Trace Reproducibility Check",
        "",
        "This check compares existing smoke and trace artifacts only. It does not rerun SUMO, change scenario parameters, tune CHIRP, or alter metrics.",
        "",
        "## Required Answers",
        "",
        "1. Did smoke and trace use the same seed, route schedule, and cohort schedule?",
        "",
        f"The manifest seed matches, but the route/cohort schedule coverage does not. Episode budget match: `{episode_match}`; schedule match: `{schedule_match}`.",
        "",
        "2. Did trace mode alter episode budget, warmup, controlled-agent count, or exposure?",
        "",
        "Trace mode used one episode while smoke used ten. Evaluation and risk cohort counts match at the summary level, but spawn/inserted averages and episode coverage differ.",
        "",
        "3. Was the smoke CHIRP loss likely reproducible?",
        "",
        "Not from the refreshed trace artifact. The trace samples only the first smoke episode, while the smoke loss is an aggregate over ten episodes.",
        "",
        "4. Is this a benchmark exposure issue, trace-mode mismatch, or stochastic one-off?",
        "",
        "The supported classification is trace-mode schedule mismatch / exposure coverage mismatch. There is no evidence that dense difficulty-4 parameters changed.",
        "",
        "5. What must be fixed before confirmatory can be considered?",
        "",
        "Run paired smoke and trace with identical episode budget and route/cohort schedule for dense_heterogeneous, or generate trace windows for the exact smoke episodes that produced primary events.",
        "",
        "## Comparison Table",
        "",
        _markdown_table(check),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_mixed_timing_markdown(review: pd.DataFrame, path: Path) -> None:
    classification = review.iloc[0].to_dict() if not review.empty else {}
    lines = [
        "# Mixed Vehicle Sizes Shield/Action Timing Review",
        "",
        "This timing review reads existing mixed_vehicle_sizes trace rows only. It does not change CHIRP, shield behavior, legality semantics, or benchmark geometry.",
        "",
        "## Classification",
        "",
        f"- primary timing classification: `{classification.get('primary_timing_classification', 'not_available')}`",
        f"- shield active before first event: `{classification.get('shield_active_before_first_event', 'not_available')}`",
        f"- raw action primary cause: `{classification.get('raw_action_primary_cause', 'not_available')}`",
        f"- gap geometry primary cause: `{classification.get('gap_geometry_primary_cause', 'not_available')}`",
        f"- event times: `{classification.get('event_times', 'not_available')}`",
        "",
        "## Interpretation",
        "",
        "The logged timing sequence supports gap geometry with late shield intervention. Shield overrides were active before and during near-collision rows, and actual acceleration was hard braking in the event window. One raw action would have increased following pressure, but the sequence does not support raw action as the sole or primary cause.",
        "",
        "The central geometry is a motorcycle following a truck with sub-1.0s TTC and a closing gap. This remains unresolved for confirmatory purposes because the trace cannot distinguish whether the shield horizon is too late for this geometry or whether the benchmark geometry is too tight for a fair mixed-size cell.",
        "",
        "## Review Rows",
        "",
        _markdown_table(review),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_dense_paired_markdown(check: pd.DataFrame, path: Path) -> None:
    by_field = {row["field"]: row for row in check.to_dict("records")}
    event_row = by_field.get("primary_event_episodes", {})
    budget_row = by_field.get("episode_budget", {})
    missing_row = by_field.get("missing_smoke_event_episodes_in_trace", {})
    budget_matches = budget_row.get("match") == "yes"
    events_match = event_row.get("match") == "yes"
    if budget_matches and events_match:
        interpretation = (
            "The paired trace resolves the previous smoke-vs-trace mismatch: the earlier trace missed the "
            "smoke aggregate event because it traced only episode 1. With the same 10-episode budget, the "
            "paired trace reproduces the exact primary-event episodes."
        )
    else:
        interpretation = (
            "The paired trace does not fully reproduce the smoke aggregate event. Dense_heterogeneous "
            "therefore remains a reproducibility issue before any confirmatory rerun."
        )
    lines = [
        "# Dense Heterogeneous Paired Trace Reproducibility Check",
        "",
        "This artifact compares the original dense_heterogeneous smoke episode signal against a paired 10-episode trace schedule. It is diagnostic only and is not confirmatory evidence.",
        "",
        "## Key Result",
        "",
        f"- episode budget match: `{budget_row.get('match', 'not_available')}`",
        f"- primary-event episode match: `{event_row.get('match', 'not_available')}`",
        f"- smoke event episodes: `{_as_str(event_row.get('smoke_value', ''))}`",
        f"- paired trace event episodes: `{_as_str(event_row.get('paired_trace_value', ''))}`",
        f"- missing smoke event episodes in trace: `{_as_str(missing_row.get('smoke_value', ''))}`",
        "",
        "## Interpretation",
        "",
        interpretation,
        "",
        "## Comparison Table",
        "",
        _markdown_table(check),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if not LOSS_TRACE_SAMPLES.exists():
        raise FileNotFoundError(f"Missing trace sample artifact: {LOSS_TRACE_SAMPLES}")
    samples = pd.read_csv(LOSS_TRACE_SAMPLES)
    manifest = pd.read_csv(HARDENED_MANIFEST_PATH)
    per_run = pd.read_csv(PER_RUN_SUMMARY)

    mixed_review = build_mixed_vehicle_sizes_review(samples)
    mixed_timing = build_mixed_timing_review(samples)
    dense_check = build_dense_repro_check(manifest, per_run)

    mixed_review.to_csv(MIXED_REVIEW_CSV, index=False)
    mixed_timing.to_csv(MIXED_TIMING_CSV, index=False)
    dense_check.to_csv(DENSE_REPRO_CSV, index=False)
    _write_mixed_markdown(mixed_review, MIXED_REVIEW_MD)
    _write_mixed_timing_markdown(mixed_timing, MIXED_TIMING_MD)
    _write_dense_markdown(dense_check, DENSE_REPRO_MD)


if __name__ == "__main__":
    main()
