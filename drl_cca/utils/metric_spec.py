"""Canonical metric definitions and helpers for CHIRP-SafeGraph v2.1."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Dict, Iterable, Mapping


@dataclass(frozen=True)
class MetricDefinition:
    name: str
    unit: str
    event_boundary: str
    aggregation: str
    sentinel_rule: str = ""
    raw_vs_capped: str = ""


LEGACY_COLUMNS = [
    "Episode",
    "Regime",
    "Reward",
    "Length",
    "Collision",
    "Mean_q_t",
    "Mean_Loss",
    "Mean_Q",
    "Latency_ms",
    "Inference_ms",
    "Collision_Rate",
    "Avg_SNR",
    "Avg_Delay",
    "Comm_Usage_Rate",
    "False_Comm_Rate",
    "Illegal_Lane_Change_Attempt_Rate",
    "Masked_Lane_Change_Rate",
    "Shield_Intervention_Rate",
    "Shield_Override_Magnitude",
    "Target_Lane_TTC_Front_Min",
    "Target_Lane_TTC_Rear_Min",
    "Post_Shield_TTC_Min",
    "Mean_Step_Latency_ms",
    "P95_Step_Latency_ms",
]

DEFAULT_THRESHOLD_VALUES = {
    "ttc_cap_s": 10.0,
    "near_collision_ttc_s": 1.0,
    "ttc_violation_s": 2.0,
    "unsafe_merge_ttc_s": 1.5,
    "critical_comm_ttc_s": 2.0,
    "hazard_expiry_ms": 500.0,
    "stale_recovery_age_ms": 250.0,
    "shield_save_horizon_steps": 20,
}

REASON_CODE_FIELDS = {
    "legality_rule_trigger_counts": "{}",
    "shield_reason_code_counts": "{}",
    "invalid_rollout_skip_reason_counts": "{}",
}

PRIMARY_NUMERIC_COLUMNS = [
    "Collision_Rate",
    "Near_Collision_Rate",
    "TTC_Violation_Rate",
    "Unsafe_Merge_Rate",
    "Illegal_Lane_Change_Attempt_Rate",
    "Legality_Mask_Rate",
    "Masked_Lane_Change_Rate",
    "Shield_Intervention_Rate",
    "Shield_Longitudinal_Override_Magnitude_ms2",
    "Shield_Lateral_Override_Flag",
    "Shield_Override_Magnitude",
    "Shield_Save_Rate",
    "Prevented_Collision_Proxy_Count",
    "Target_Lane_TTC_Front_Min",
    "Target_Lane_TTC_Rear_Min",
    "Post_Shield_TTC_Min",
    "Predicted_Min_TTC_Raw_s",
    "Predicted_Min_TTC_Capped_s",
    "Rear_End_Risk",
    "Lane_Change_Risk",
    "Rear_End_Critical_Label",
    "Lane_Change_Critical_Label",
    "Observed_Future_Min_TTC_s",
    "Risk_Uncertainty",
    "Comm_Usage_Rate",
    "Useful_Comm_Rate",
    "False_Comm_Rate",
    "Missed_Critical_Comm_Rate",
    "Avg_Packet_Age_ms",
    "Bandwidth_Per_Episode_Bytes",
    "Emergency_Broadcast_Recall",
    "Avg_Network_Delay_ms",
    "Avg_Processing_Delay_ms",
    "Avg_Delay",
    "Latency_ms",
    "Inference_ms",
    "Mean_Step_Latency_ms",
    "P95_Step_Latency_ms",
    "Controlled_Agent_Count",
    "Evaluation_Cohort_Count",
    "Risk_Exposed_Vehicle_Count",
    "Spawn_Success_Count",
    "Valid_Inserted_Vehicle_Count",
    "Candidate_Valid_Receiver_Count",
    "Invalid_Rollout_Skip_Count",
    "Invalid_Rollout_Skip_Rate",
]

ALL_LOG_COLUMNS = [
    *LEGACY_COLUMNS,
    "Near_Collision_Rate",
    "TTC_Violation_Rate",
    "Unsafe_Merge_Rate",
    "Legality_Mask_Rate",
    "Legality_Rule_Trigger_Counts",
    "Invalid_Maneuver_Flag",
    "Shield_Longitudinal_Override_Magnitude_ms2",
    "Shield_Lateral_Override_Flag",
    "Shield_Reason_Code_Counts",
    "Shield_Save_Rate",
    "Prevented_Collision_Proxy_Count",
    "Predicted_Min_TTC_Raw_s",
    "Predicted_Min_TTC_Capped_s",
    "Predicted_Min_TTC_Raw_Sentinel",
    "Rear_End_Risk",
    "Lane_Change_Risk",
    "Rear_End_Critical_Label",
    "Lane_Change_Critical_Label",
    "Observed_Future_Min_TTC_s",
    "Risk_Uncertainty",
    "Useful_Comm_Rate",
    "Missed_Critical_Comm_Rate",
    "Avg_Packet_Age_ms",
    "Bandwidth_Per_Episode_Bytes",
    "Emergency_Broadcast_Recall",
    "Avg_Network_Delay_ms",
    "Avg_Processing_Delay_ms",
    "Controlled_Agent_Count",
    "Evaluation_Cohort_Count",
    "Risk_Exposed_Vehicle_Count",
    "Spawn_Success_Count",
    "Valid_Inserted_Vehicle_Count",
    "Candidate_Valid_Receiver_Count",
    "Invalid_Rollout_Skip_Count",
    "Invalid_Rollout_Skip_Rate",
    "Invalid_Rollout_Skip_Reason_Counts",
]

METRIC_DEFINITIONS: Dict[str, MetricDefinition] = {
    "collision_rate": MetricDefinition(
        name="collision_rate",
        unit="ratio",
        event_boundary="controlled-agent post-step ending in a physical collision",
        aggregation="count / controlled-agent steps",
    ),
    "near_collision_rate": MetricDefinition(
        name="near_collision_rate",
        unit="ratio",
        event_boundary="non-collision controlled-agent step with observed min TTC raw below near_collision_ttc_s",
        aggregation="count / controlled-agent steps",
        sentinel_rule="raw TTC +inf is not a near collision",
    ),
    "ttc_violation_rate": MetricDefinition(
        name="ttc_violation_rate",
        unit="ratio",
        event_boundary="controlled-agent step with observed min TTC raw below ttc_violation_s",
        aggregation="count / controlled-agent steps",
        sentinel_rule="raw TTC +inf does not trigger a violation",
    ),
    "unsafe_merge_rate": MetricDefinition(
        name="unsafe_merge_rate",
        unit="ratio",
        event_boundary="executed lateral maneuver whose target-lane min TTC raw is below unsafe_merge_ttc_s",
        aggregation="count / controlled-agent steps",
        sentinel_rule="raw TTC +inf is treated as safe and remains visible in raw logs",
    ),
    "predicted_min_ttc_raw_s": MetricDefinition(
        name="predicted_min_ttc_raw_s",
        unit="seconds",
        event_boundary="hazard-predictor output for current controlled-agent step",
        aggregation="episode min / run mean of per-episode minima",
        sentinel_rule="+inf means no closing conflict in horizon",
        raw_vs_capped="raw value before clipping",
    ),
    "predicted_min_ttc_capped_s": MetricDefinition(
        name="predicted_min_ttc_capped_s",
        unit="seconds",
        event_boundary="hazard-predictor output for current controlled-agent step",
        aggregation="episode min / run mean of per-episode minima",
        sentinel_rule="+inf raw maps to ttc_cap_s in the capped field",
        raw_vs_capped="min(raw, ttc_cap_s)",
    ),
    "useful_comm_rate": MetricDefinition(
        name="useful_comm_rate",
        unit="ratio",
        event_boundary="attempted sends",
        aggregation="useful sends / attempted sends",
        sentinel_rule="undefined denominator maps to 0.0",
    ),
    "shield_longitudinal_override_magnitude_ms2": MetricDefinition(
        name="shield_longitudinal_override_magnitude_ms2",
        unit="m/s^2",
        event_boundary="shield interventions after legality projection",
        aggregation="mean over intervened steps",
    ),
    "shield_lateral_override_flag": MetricDefinition(
        name="shield_lateral_override_flag",
        unit="binary",
        event_boundary="shield interventions after legality projection",
        aggregation="mean over intervened steps",
    ),
}


def ensure_metric_defaults(config: dict) -> dict:
    benchmark_cfg = config.setdefault("benchmark", {})
    benchmark_cfg.setdefault("suite", "standard")
    benchmark_cfg.setdefault("family", "standard")
    benchmark_cfg.setdefault("difficulty", 1)
    metrics_cfg = benchmark_cfg.setdefault("metrics", {})
    for key, value in DEFAULT_THRESHOLD_VALUES.items():
        metrics_cfg.setdefault(key, value)
    return config


def metric_thresholds(config: Mapping[str, object]) -> dict:
    benchmark_cfg = dict(config.get("benchmark", {})) if isinstance(config, Mapping) else {}
    metrics_cfg = dict(benchmark_cfg.get("metrics", {})) if isinstance(benchmark_cfg, Mapping) else {}
    thresholds = dict(DEFAULT_THRESHOLD_VALUES)
    thresholds.update(metrics_cfg)
    return thresholds


def cap_ttc(raw_ttc_s: float, ttc_cap_s: float) -> float:
    if not math.isfinite(float(raw_ttc_s)):
        return float(ttc_cap_s)
    return float(min(float(raw_ttc_s), float(ttc_cap_s)))


def sentinel_ttc_flag(raw_ttc_s: float) -> int:
    return int(not math.isfinite(float(raw_ttc_s)))


def safe_min_ttc(values: Iterable[float], ttc_cap_s: float) -> float:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return float(ttc_cap_s)
    return float(min(finite))


def serialize_reason_counts(reason_counts: Mapping[str, int] | None) -> str:
    if not reason_counts:
        return "{}"
    serializable = {str(key): int(value) for key, value in sorted(reason_counts.items())}
    return json.dumps(serializable, sort_keys=True)
