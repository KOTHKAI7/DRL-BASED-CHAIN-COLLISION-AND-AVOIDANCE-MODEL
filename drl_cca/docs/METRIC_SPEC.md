# CHIRP-SafeGraph Metric Spec

This repository now keeps one canonical metric contract in [utils/metric_spec.py](/Users/Asus/OneDrive/Desktop/minor project/implementation/drl_cca/utils/metric_spec.py).

## Event Basis

- One `controlled-agent step` is one post-step record for one controlled vehicle that existed at the start of the step.
- Training aggregation uses the last-5-episode mean.
- Evaluation aggregation uses the full-run mean.
- Count maps are summed before normalization.

## TTC Rules

- `*_raw_s` keeps `+inf` when no closing conflict exists.
- `*_capped_s` uses `min(raw, ttc_cap_s)`.
- Sentinel flags remain explicit and are never hidden by capped fields.

## Delay Rules

- `network_delay_ms` excludes local controller compute.
- `processing_delay_ms` is local encode/decode/controller delay.
- `packet_age_ms` is the consumed age of the latest received message.
- `mean_step_latency_ms`, `p95_step_latency_ms`, and `inference_ms` remain separate runtime metrics.

## Primary Shield Metrics

- `shield_longitudinal_override_magnitude_ms2 = abs(applied_accel_ms2 - proposed_accel_ms2)`
- `shield_lateral_override_flag = 1 if applied_lateral != legality_applied_lateral else 0`
- `Shield_Override_Magnitude` is kept only as a backward-compatible composite proxy.

## Strict Communication Usefulness

A send is `useful` only if all of the following are true:

- it is delivered before hazard expiry
- it is delivered before the receiver's next decision window closes
- the receiver is inside the critical horizon
- the packet semantics match the active hazard class

## Default Thresholds

- `ttc_cap_s = 10.0`
- `near_collision_ttc_s = 1.0`
- `ttc_violation_s = 2.0`
- `unsafe_merge_ttc_s = 1.5`
- `critical_comm_ttc_s = 2.0`
- `hazard_expiry_ms = 500`
- `stale_recovery_age_ms = 250`
- `shield_save_horizon_steps = 20`
