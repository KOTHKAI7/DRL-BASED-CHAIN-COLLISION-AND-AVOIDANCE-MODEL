# Hardened Benchmark Discriminativeness Report

Verdict: **research-grade benchmark-limited system with model refinement needed**

## Diagnostic Matrix Recap

Existing difficulty-2/3 evidence remains diagnostic and is not mixed into this hardened summary.

## Reason for Benchmark Hardening

The prior matrix showed CHIRP wins on discriminative cells, while five families were zero-zero ties on primary safety.

## Hardened Benchmark Design

Difficulty 4 / hard_discriminative applies only to aggressive_cut_in, blackout_burst_loss, dense_heterogeneous, mixed_vehicle_sizes, and recoverable_margin.

## Plausibility and Validity Checks

Route validity, spawn validity, controlled-agent exposure, episode length, and invalid rollout counts are reported in the hardened manifest and audits.

| phase | suite | family | difficulty | seed | method_count | evaluation_cohort_count_delta | risk_exposed_vehicle_count_delta | spawn_success_count_delta | valid_inserted_vehicle_count_delta | exposure_gate_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hardened_calibration | gauntlet | aggressive_cut_in | 4 | 45 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_calibration | gauntlet | blackout_burst_loss | 4 | 45 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_calibration | gauntlet | dense_heterogeneous | 4 | 45 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_calibration | gauntlet | mixed_vehicle_sizes | 4 | 45 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_calibration | gauntlet | recoverable_margin | 4 | 45 | 1 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |

## Held-Out Seed Protocol

Confirmatory claims use seeds 45, 46, and 47 only. Scenario parameters are frozen once confirmatory runs begin.

## Primary-Safety Discriminativeness

The hard all-cell safety threshold is not met because 0/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 0/5 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| blackout_burst_loss | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| dense_heterogeneous | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| mixed_vehicle_sizes | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| recoverable_margin | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |

## CHIRP Safety Efficacy on Newly Discriminative Cells

CHIRP wins 0/5 discriminative cells; true_chirp_loss_cells=0.

## Communication Behavior Under Hardened Conditions

| method | family | difficulty | useful_comm_rate_mean | missed_critical_comm_rate_mean | false_comm_rate_mean |
| --- | --- | --- | --- | --- | --- |
| no_agent | aggressive_cut_in | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | dense_heterogeneous | 4 | 0.000000 | 0.600000 | 0.000000 |
| no_agent | mixed_vehicle_sizes | 4 | 0.600000 | 0.691667 | 0.300000 |
| no_agent | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |

## Runtime Under Hardened Conditions

| method | family | difficulty | p95_step_latency_ms_mean | mean_step_latency_ms_mean |
| --- | --- | --- | --- | --- |
| no_agent | aggressive_cut_in | 4 | 29.872718 | 23.914917 |
| no_agent | blackout_burst_loss | 4 | 10.351193 | 8.532376 |
| no_agent | dense_heterogeneous | 4 | 21.865770 | 16.353143 |
| no_agent | mixed_vehicle_sizes | 4 | 9.737485 | 9.031373 |
| no_agent | recoverable_margin | 4 | 17.823862 | 12.527447 |

## Failure and Non-Win Analysis

See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.

## Claim Boundary Update

Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.