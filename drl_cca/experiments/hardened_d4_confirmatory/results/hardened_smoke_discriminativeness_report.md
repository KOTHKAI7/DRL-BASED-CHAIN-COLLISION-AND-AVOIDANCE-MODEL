# Hardened Benchmark Discriminativeness Report

Verdict: **SOTA-adjacent but model refinement needed**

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
| hardened_smoke | gauntlet | aggressive_cut_in | 4 | 45 | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | blackout_burst_loss | 4 | 45 | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | dense_heterogeneous | 4 | 45 | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | mixed_vehicle_sizes | 4 | 45 | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_smoke | gauntlet | recoverable_margin | 4 | 45 | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |

## Held-Out Seed Protocol

Confirmatory claims use seeds 45, 46, and 47 only. Scenario parameters are frozen once confirmatory runs begin.

## Primary-Safety Discriminativeness

The hard all-cell safety threshold is not met because 1/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 1/3 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007486 | 0.003250 | -0.004236 | 0.021958 | 0.005517 | -0.016441 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | chirp_secondary | secondary_metric_win | Primary collision metrics are zero for both methods, but CHIRP improves a secondary safety/shield metric. Improved secondary metrics: shield_save_rate. | Report as metric-mismatch evidence; do not count as a primary safety win. |
| dense_heterogeneous | 4 | 0.004482 | 0.005673 | 0.001191 | 0.000000 | 0.001967 | 0.001967 | no_agent | true_chirp_loss | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |
| mixed_vehicle_sizes | 4 | 0.002500 | 0.003333 | 0.000833 | 0.022645 | 0.025912 | 0.003267 | no_agent | true_chirp_loss | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |
| recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |

## CHIRP Safety Efficacy on Newly Discriminative Cells

CHIRP wins 1/3 discriminative cells; true_chirp_loss_cells=2.

## Communication Behavior Under Hardened Conditions

| method | family | difficulty | useful_comm_rate_mean | missed_critical_comm_rate_mean | false_comm_rate_mean |
| --- | --- | --- | --- | --- | --- |
| chirp_safegraph_full | aggressive_cut_in | 4 | 0.100000 | 0.560000 | 0.500000 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 0.165217 | 0.949333 | 0.034783 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 0.799048 | 0.577252 | 0.200952 |
| chirp_safegraph_full | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 0.000000 | 0.500000 | 0.000000 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 0.680891 | 0.628655 | 0.119109 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | aggressive_cut_in | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | dense_heterogeneous | 4 | 0.000000 | 0.600000 | 0.000000 |
| no_agent | mixed_vehicle_sizes | 4 | 0.693134 | 0.613302 | 0.106866 |
| no_agent | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |

## Runtime Under Hardened Conditions

| method | family | difficulty | p95_step_latency_ms_mean | mean_step_latency_ms_mean |
| --- | --- | --- | --- | --- |
| chirp_safegraph_full | aggressive_cut_in | 4 | 53.386382 | 41.368563 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 33.406586 | 22.829146 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 20.826802 | 15.631034 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 21.860684 | 16.652266 |
| chirp_safegraph_full | recoverable_margin | 4 | 19.874978 | 14.669779 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 27.460500 | 23.011428 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 11.446401 | 9.377520 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 21.722147 | 17.022572 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 17.350485 | 13.787511 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 17.628699 | 13.270185 |
| no_agent | aggressive_cut_in | 4 | 28.716044 | 24.170311 |
| no_agent | blackout_burst_loss | 4 | 32.280432 | 20.974921 |
| no_agent | dense_heterogeneous | 4 | 40.318407 | 29.708090 |
| no_agent | mixed_vehicle_sizes | 4 | 31.715701 | 23.824763 |
| no_agent | recoverable_margin | 4 | 28.978797 | 20.793163 |

## Failure and Non-Win Analysis

See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.

## Claim Boundary Update

Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.