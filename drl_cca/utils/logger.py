"""
utils/logger.py - Research-grade per-episode metrics tracker.

Required CSV columns (SRS Table 3.1)
--------------------------------------
Episode, Regime, Reward, Length, Collision, Mean_q_t,
Mean_Loss, Mean_Q, Latency_ms

The 'Regime' column is updated per-episode via set_regime() so mixed-regime
training runs (33% each) produce per-episode regime labels in the CSV,
enabling post-hoc ablation filtering without separate experiment runs.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from utils.metric_spec import ALL_LOG_COLUMNS, REASON_CODE_FIELDS

logger = logging.getLogger(__name__)


class TrainingLogger:
    """Per-episode metric recorder, outputs to CSV for IEEE-quality logging."""

    COLUMNS = list(ALL_LOG_COLUMNS)

    def __init__(self, config: dict, experiment_name: str = "ddqn_training") -> None:
        self.config = config

        log_dir = Path(__file__).resolve().parent.parent / config["training"]["log_dir"]
        log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        initial_regime = config.get("regime", "mixed")
        self.csv_path = log_dir / f"{experiment_name}_{initial_regime}_{timestamp}.csv"

        self._current_regime = initial_regime
        self._metrics: list[dict] = []

        logger.info("TrainingLogger -> %s", self.csv_path)

    def set_regime(self, regime: str) -> None:
        """Update the active regime label. Call once per episode after reset()."""
        self._current_regime = regime

    def log_episode(
        self,
        episode: int,
        total_reward: float,
        length: int,
        collision: bool,
        avg_q_t: float,
        avg_loss: float,
        avg_q_value: float,
        latency_ms: float,
        inference_ms: float = 0.0,
        collision_rate: float = 0.0,
        avg_snr: float = 0.0,
        avg_delay: float = 0.0,
        comm_usage_rate: float = 0.0,
        false_comm_rate: float = 0.0,
        illegal_lane_change_attempt_rate: float = 0.0,
        masked_lane_change_rate: float = 0.0,
        shield_intervention_rate: float = 0.0,
        shield_override_magnitude: float = 0.0,
        target_lane_ttc_front_min: float = 0.0,
        target_lane_ttc_rear_min: float = 0.0,
        post_shield_ttc_min: float = 0.0,
        mean_step_latency_ms: float = 0.0,
        p95_step_latency_ms: float = 0.0,
        near_collision_rate: float = 0.0,
        ttc_violation_rate: float = 0.0,
        unsafe_merge_rate: float = 0.0,
        legality_mask_rate: float = 0.0,
        legality_rule_trigger_counts: str = "{}",
        invalid_maneuver_flag: float = 0.0,
        shield_longitudinal_override_magnitude_ms2: float = 0.0,
        shield_lateral_override_flag: float = 0.0,
        shield_reason_code_counts: str = "{}",
        shield_save_rate: float = 0.0,
        prevented_collision_proxy_count: float = 0.0,
        predicted_min_ttc_raw_s: float = 0.0,
        predicted_min_ttc_capped_s: float = 0.0,
        predicted_min_ttc_raw_sentinel: float = 0.0,
        rear_end_risk: float = 0.0,
        lane_change_risk: float = 0.0,
        rear_end_critical_label: float = 0.0,
        lane_change_critical_label: float = 0.0,
        observed_future_min_ttc_s: float = 0.0,
        risk_uncertainty: float = 0.0,
        useful_comm_rate: float = 0.0,
        missed_critical_comm_rate: float = 0.0,
        avg_packet_age_ms: float = 0.0,
        bandwidth_per_episode_bytes: float = 0.0,
        emergency_broadcast_recall: float = 0.0,
        avg_network_delay_ms: float = 0.0,
        avg_processing_delay_ms: float = 0.0,
        controlled_agent_count: float = 0.0,
        evaluation_cohort_count: float = 0.0,
        risk_exposed_vehicle_count: float = 0.0,
        spawn_success_count: float = 0.0,
        valid_inserted_vehicle_count: float = 0.0,
        candidate_valid_receiver_count: float = 0.0,
        invalid_rollout_skip_count: float = 0.0,
        invalid_rollout_skip_rate: float = 0.0,
        invalid_rollout_skip_reason_counts: str = "{}",
        regime: Optional[str] = None,
    ) -> None:
        """Append one episode's metrics to the internal buffer."""
        reason_defaults = dict(REASON_CODE_FIELDS)
        if not legality_rule_trigger_counts:
            legality_rule_trigger_counts = reason_defaults["legality_rule_trigger_counts"]
        if not shield_reason_code_counts:
            shield_reason_code_counts = reason_defaults["shield_reason_code_counts"]
        if not invalid_rollout_skip_reason_counts:
            invalid_rollout_skip_reason_counts = reason_defaults["invalid_rollout_skip_reason_counts"]

        row = {
            "Episode": episode,
            "Regime": regime or self._current_regime,
            "Reward": round(total_reward, 4),
            "Length": length,
            "Collision": int(collision),
            "Mean_q_t": round(avg_q_t, 4),
            "Mean_Loss": round(avg_loss, 6),
            "Mean_Q": round(avg_q_value, 4),
            "Latency_ms": round(latency_ms, 3),
            "Inference_ms": round(inference_ms, 3),
            "Collision_Rate": round(collision_rate, 6),
            "Avg_SNR": round(avg_snr, 4),
            "Avg_Delay": round(avg_delay, 4),
            "Comm_Usage_Rate": round(comm_usage_rate, 6),
            "False_Comm_Rate": round(false_comm_rate, 6),
            "Illegal_Lane_Change_Attempt_Rate": round(illegal_lane_change_attempt_rate, 6),
            "Masked_Lane_Change_Rate": round(masked_lane_change_rate, 6),
            "Shield_Intervention_Rate": round(shield_intervention_rate, 6),
            "Shield_Override_Magnitude": round(shield_override_magnitude, 6),
            "Target_Lane_TTC_Front_Min": round(target_lane_ttc_front_min, 6),
            "Target_Lane_TTC_Rear_Min": round(target_lane_ttc_rear_min, 6),
            "Post_Shield_TTC_Min": round(post_shield_ttc_min, 6),
            "Mean_Step_Latency_ms": round(mean_step_latency_ms, 6),
            "P95_Step_Latency_ms": round(p95_step_latency_ms, 6),
            "Near_Collision_Rate": round(near_collision_rate, 6),
            "TTC_Violation_Rate": round(ttc_violation_rate, 6),
            "Unsafe_Merge_Rate": round(unsafe_merge_rate, 6),
            "Legality_Mask_Rate": round(legality_mask_rate, 6),
            "Legality_Rule_Trigger_Counts": legality_rule_trigger_counts,
            "Invalid_Maneuver_Flag": round(invalid_maneuver_flag, 6),
            "Shield_Longitudinal_Override_Magnitude_ms2": round(shield_longitudinal_override_magnitude_ms2, 6),
            "Shield_Lateral_Override_Flag": round(shield_lateral_override_flag, 6),
            "Shield_Reason_Code_Counts": shield_reason_code_counts,
            "Shield_Save_Rate": round(shield_save_rate, 6),
            "Prevented_Collision_Proxy_Count": round(prevented_collision_proxy_count, 6),
            "Predicted_Min_TTC_Raw_s": round(predicted_min_ttc_raw_s, 6),
            "Predicted_Min_TTC_Capped_s": round(predicted_min_ttc_capped_s, 6),
            "Predicted_Min_TTC_Raw_Sentinel": round(predicted_min_ttc_raw_sentinel, 6),
            "Rear_End_Risk": round(rear_end_risk, 6),
            "Lane_Change_Risk": round(lane_change_risk, 6),
            "Rear_End_Critical_Label": round(rear_end_critical_label, 6),
            "Lane_Change_Critical_Label": round(lane_change_critical_label, 6),
            "Observed_Future_Min_TTC_s": round(observed_future_min_ttc_s, 6),
            "Risk_Uncertainty": round(risk_uncertainty, 6),
            "Useful_Comm_Rate": round(useful_comm_rate, 6),
            "Missed_Critical_Comm_Rate": round(missed_critical_comm_rate, 6),
            "Avg_Packet_Age_ms": round(avg_packet_age_ms, 6),
            "Bandwidth_Per_Episode_Bytes": round(bandwidth_per_episode_bytes, 6),
            "Emergency_Broadcast_Recall": round(emergency_broadcast_recall, 6),
            "Avg_Network_Delay_ms": round(avg_network_delay_ms, 6),
            "Avg_Processing_Delay_ms": round(avg_processing_delay_ms, 6),
            "Controlled_Agent_Count": round(controlled_agent_count, 6),
            "Evaluation_Cohort_Count": round(evaluation_cohort_count, 6),
            "Risk_Exposed_Vehicle_Count": round(risk_exposed_vehicle_count, 6),
            "Spawn_Success_Count": round(spawn_success_count, 6),
            "Valid_Inserted_Vehicle_Count": round(valid_inserted_vehicle_count, 6),
            "Candidate_Valid_Receiver_Count": round(candidate_valid_receiver_count, 6),
            "Invalid_Rollout_Skip_Count": round(invalid_rollout_skip_count, 6),
            "Invalid_Rollout_Skip_Rate": round(invalid_rollout_skip_rate, 6),
            "Invalid_Rollout_Skip_Reason_Counts": invalid_rollout_skip_reason_counts,
        }
        self._metrics.append(row)

    def flush(self) -> None:
        """Write all buffered metrics to the CSV file (append-safe overwrite)."""
        if not self._metrics:
            return
        df = pd.DataFrame(self._metrics, columns=self.COLUMNS)
        df.to_csv(self.csv_path, index=False)
        logger.debug("Flushed %d records -> %s", len(self._metrics), self.csv_path)

    def summary(self) -> str:
        """Return a one-line human-readable summary of the latest episode."""
        if not self._metrics:
            return "No metrics yet."
        m = self._metrics[-1]
        return (
            f"Ep {m['Episode']:04d} [{m['Regime']:>9s}] | "
            f"RWD: {m['Reward']:7.2f} | "
            f"Len: {m['Length']:03d} | "
            f"Col: {m['Collision']} | "
            f"q_t: {m['Mean_q_t']:.3f} | "
            f"SNR: {m['Avg_SNR']:.2f} | "
            f"Dly: {m['Avg_Delay']:.2f} | "
            f"Comm: {m['Comm_Usage_Rate']:.2f} | "
            f"Useful: {m['Useful_Comm_Rate']:.2f} | "
            f"FComm: {m['False_Comm_Rate']:.2f} | "
            f"Mask: {m['Masked_Lane_Change_Rate']:.2f} | "
            f"Shield: {m['Shield_Intervention_Rate']:.2f} | "
            f"Loss: {m['Mean_Loss']:.5f} | "
            f"Lat: {m['Latency_ms']:.1f}ms"
        )
