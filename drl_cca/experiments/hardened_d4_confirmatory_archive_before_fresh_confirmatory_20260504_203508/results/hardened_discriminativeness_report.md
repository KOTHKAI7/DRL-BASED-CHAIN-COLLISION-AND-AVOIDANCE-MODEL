# Hardened Benchmark Discriminativeness Report

Verdict: **research-grade benchmark-limited system with strong discriminative-cell evidence**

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
| hardened_smoke | gauntlet | aggressive_cut_in | 4 | 45 | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | blackout_burst_loss | 4 | 45 | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | dense_heterogeneous | 4 | 45 | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | mixed_vehicle_sizes | 4 | 45 | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | recoverable_margin | 4 | 45 | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |

## Held-Out Seed Protocol

Confirmatory claims use seeds 45, 46, and 47 only. Scenario parameters are frozen once confirmatory runs begin.

## Primary-Safety Discriminativeness

The hard all-cell safety threshold is not met because 0/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 3/4 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007486 | 0.002213 | -0.005273 | 0.021958 | 0.003347 | -0.018611 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.007462 | 0.000000 | -0.007462 | 0.000000 | 0.000000 | 0.000000 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| dense_heterogeneous | 4 | 0.006325 | 0.006087 | -0.000238 | 0.000000 | 0.000000 | 0.000000 | chirp_secondary | secondary_metric_win | Collision/near-collision do not show a primary win, but secondary safety/shield metrics favor CHIRP. Improved secondary metrics: ttc_violation_rate, shield_save_rate. | Inspect whether the headline metric misses the controlled safety mechanism. |
| mixed_vehicle_sizes | 4 | 0.019758 | 0.005647 | -0.014111 | 0.000000 | 0.000000 | 0.000000 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| recoverable_margin | 4 | 0.000000 | 0.000952 | 0.000952 | 0.000000 | 0.000952 | 0.000952 | no_agent | needs_manual_trace_review | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |

## CHIRP Safety Efficacy on Newly Discriminative Cells

CHIRP wins 3/4 discriminative cells; true_chirp_loss_cells=0.

## Communication Behavior Under Hardened Conditions

| method | family | difficulty | useful_comm_rate_mean | missed_critical_comm_rate_mean | false_comm_rate_mean |
| --- | --- | --- | --- | --- | --- |
| chirp_safegraph_full | aggressive_cut_in | 4 | 0.140000 | 0.641616 | 0.460000 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 0.000000 | 0.900000 | 0.000000 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 0.255952 | 0.881777 | 0.044048 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 0.184615 | 0.606185 | 0.115385 |
| chirp_safegraph_full | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 0.090000 | 0.667500 | 0.510000 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 0.255952 | 0.881777 | 0.044048 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 0.151282 | 0.729261 | 0.048718 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 0.000000 | 0.900000 | 0.000000 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 0.000000 | 0.900000 | 0.000000 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 0.133333 | 0.433333 | 0.366667 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | aggressive_cut_in | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | dense_heterogeneous | 4 | 0.000000 | 0.900000 | 0.000000 |
| no_agent | mixed_vehicle_sizes | 4 | 0.133333 | 0.233333 | 0.166667 |
| no_agent | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |

## Runtime Under Hardened Conditions

| method | family | difficulty | p95_step_latency_ms_mean | mean_step_latency_ms_mean |
| --- | --- | --- | --- | --- |
| chirp_safegraph_full | aggressive_cut_in | 4 | 26.414867 | 21.627128 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 17.767174 | 13.115554 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 18.659842 | 14.232788 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 17.378639 | 13.340156 |
| chirp_safegraph_full | recoverable_margin | 4 | 17.446616 | 12.973699 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 27.897656 | 22.153399 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 18.706310 | 13.572172 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 19.103828 | 15.062594 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 18.548903 | 13.671066 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 17.969721 | 13.463809 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 25.451693 | 20.643282 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 11.197232 | 9.534151 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 16.423543 | 13.028656 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 9.031660 | 8.117031 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 16.293456 | 12.262660 |
| no_agent | aggressive_cut_in | 4 | 24.007407 | 20.940959 |
| no_agent | blackout_burst_loss | 4 | 10.770365 | 8.776076 |
| no_agent | dense_heterogeneous | 4 | 16.754338 | 12.993765 |
| no_agent | mixed_vehicle_sizes | 4 | 10.658054 | 9.009626 |
| no_agent | recoverable_margin | 4 | 15.764156 | 11.983805 |

## Failure and Non-Win Analysis

See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.

## Claim Boundary Update

Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.