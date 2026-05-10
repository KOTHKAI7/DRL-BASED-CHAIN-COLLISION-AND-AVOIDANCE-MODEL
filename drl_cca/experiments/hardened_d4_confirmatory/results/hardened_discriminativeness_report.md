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
| hardened_confirmatory | gauntlet | aggressive_cut_in | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | aggressive_cut_in | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | aggressive_cut_in | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.100000 | 0.100000 | True |
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.100000 | 0.100000 | True |
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.100000 | 0.100000 | True |
| hardened_confirmatory | gauntlet | dense_heterogeneous | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | dense_heterogeneous | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | dense_heterogeneous | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | mixed_vehicle_sizes | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | mixed_vehicle_sizes | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | mixed_vehicle_sizes | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | recoverable_margin | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | recoverable_margin | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | recoverable_margin | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |

## Held-Out Seed Protocol

Confirmatory claims use seeds 45, 46, and 47 only. Scenario parameters are frozen once confirmatory runs begin.

## Primary-Safety Discriminativeness

The hard all-cell safety threshold is not met because 1/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 4/4 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007943 | 0.005191 | -0.002751 | 0.023025 | 0.007254 | -0.015771 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.007435 | 0.000606 | -0.006828 | 0.000000 | 0.002043 | 0.002043 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| dense_heterogeneous | 4 | 0.004906 | 0.002626 | -0.002281 | 0.000000 | 0.000000 | 0.000000 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| mixed_vehicle_sizes | 4 | 0.018410 | 0.004293 | -0.014116 | 0.002057 | 0.001026 | -0.001032 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |

## CHIRP Safety Efficacy on Newly Discriminative Cells

CHIRP wins 4/4 discriminative cells; true_chirp_loss_cells=0.

## Communication Behavior Under Hardened Conditions

| method | family | difficulty | useful_comm_rate_mean | missed_critical_comm_rate_mean | false_comm_rate_mean |
| --- | --- | --- | --- | --- | --- |
| bridge_mappo | aggressive_cut_in | 4 | 0.000000 | 0.000000 | 0.371081 |
| bridge_mappo | blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.433032 |
| bridge_mappo | dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.311504 |
| bridge_mappo | mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.221640 |
| bridge_mappo | recoverable_margin | 4 | 0.000000 | 0.000000 | 0.384000 |
| chirp_safegraph_full | aggressive_cut_in | 4 | 0.060000 | 0.636364 | 0.140000 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 0.000000 | 0.866667 | 0.000000 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 0.136630 | 0.871777 | 0.063370 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 0.208597 | 0.700303 | 0.124736 |
| chirp_safegraph_full | recoverable_margin | 4 | 0.000000 | 0.933333 | 0.000000 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 0.155556 | 0.862698 | 0.244444 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 0.000000 | 0.933333 | 0.000000 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 0.051282 | 0.841026 | 0.015385 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 0.186538 | 0.830342 | 0.213462 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| ddqn | aggressive_cut_in | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 0.000000 | 0.966667 | 0.000000 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 0.000000 | 0.688889 | 0.000000 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 0.112963 | 0.432407 | 0.375926 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_mobil_idm | aggressive_cut_in | 4 | 0.408066 | 0.692249 | 0.325268 |
| heuristic_mobil_idm | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_mobil_idm | dense_heterogeneous | 4 | 0.441068 | 0.798177 | 0.103376 |
| heuristic_mobil_idm | mixed_vehicle_sizes | 4 | 0.105051 | 0.419172 | 0.383838 |
| heuristic_mobil_idm | recoverable_margin | 4 | 0.085344 | 0.968992 | 0.336878 |
| no_agent | aggressive_cut_in | 4 | 0.000000 | 0.966667 | 0.000000 |
| no_agent | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | dense_heterogeneous | 4 | 0.000000 | 0.688889 | 0.000000 |
| no_agent | mixed_vehicle_sizes | 4 | 0.096296 | 0.274074 | 0.225926 |
| no_agent | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| safe_mappo_full | aggressive_cut_in | 4 | 0.071429 | 0.696104 | 0.128571 |
| safe_mappo_full | blackout_burst_loss | 4 | 0.000000 | 0.933333 | 0.000000 |
| safe_mappo_full | dense_heterogeneous | 4 | 0.048485 | 0.842424 | 0.018182 |
| safe_mappo_full | mixed_vehicle_sizes | 4 | 0.051852 | 0.451613 | 0.081481 |
| safe_mappo_full | recoverable_margin | 4 | 0.000000 | 0.933333 | 0.066667 |

## Runtime Under Hardened Conditions

| method | family | difficulty | p95_step_latency_ms_mean | mean_step_latency_ms_mean |
| --- | --- | --- | --- | --- |
| bridge_mappo | aggressive_cut_in | 4 | 5.851667 | 4.919178 |
| bridge_mappo | blackout_burst_loss | 4 | 6.370017 | 5.018747 |
| bridge_mappo | dense_heterogeneous | 4 | 6.152110 | 4.956542 |
| bridge_mappo | mixed_vehicle_sizes | 4 | 5.963642 | 4.842709 |
| bridge_mappo | recoverable_margin | 4 | 6.206188 | 4.914156 |
| chirp_safegraph_full | aggressive_cut_in | 4 | 21.735769 | 18.523302 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 12.557130 | 9.896471 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 19.936193 | 15.974503 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 13.331483 | 10.491873 |
| chirp_safegraph_full | recoverable_margin | 4 | 12.096707 | 9.611603 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 21.606351 | 18.213772 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 12.513098 | 9.712803 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 22.022397 | 16.512430 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 18.983310 | 13.304886 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 12.779947 | 10.049597 |
| ddqn | aggressive_cut_in | 4 | 2.010940 | 1.469626 |
| ddqn | blackout_burst_loss | 4 | 1.468495 | 1.054624 |
| ddqn | dense_heterogeneous | 4 | 0.000000 | 0.000000 |
| ddqn | mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 |
| ddqn | recoverable_margin | 4 | 1.417050 | 1.021274 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 22.158752 | 18.938150 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 10.978548 | 9.170798 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 17.723232 | 13.839362 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 9.313997 | 7.992469 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 14.548863 | 11.107730 |
| heuristic_mobil_idm | aggressive_cut_in | 4 | 22.939883 | 19.587111 |
| heuristic_mobil_idm | blackout_burst_loss | 4 | 10.153094 | 8.654941 |
| heuristic_mobil_idm | dense_heterogeneous | 4 | 16.795072 | 13.695483 |
| heuristic_mobil_idm | mixed_vehicle_sizes | 4 | 10.606407 | 9.001565 |
| heuristic_mobil_idm | recoverable_margin | 4 | 13.514466 | 10.647216 |
| no_agent | aggressive_cut_in | 4 | 22.379629 | 19.179129 |
| no_agent | blackout_burst_loss | 4 | 10.435430 | 8.935477 |
| no_agent | dense_heterogeneous | 4 | 17.832796 | 14.019725 |
| no_agent | mixed_vehicle_sizes | 4 | 9.400920 | 8.144170 |
| no_agent | recoverable_margin | 4 | 14.438359 | 11.165867 |
| safe_mappo_full | aggressive_cut_in | 4 | 22.748382 | 18.291727 |
| safe_mappo_full | blackout_burst_loss | 4 | 12.165333 | 9.434950 |
| safe_mappo_full | dense_heterogeneous | 4 | 20.471830 | 14.894238 |
| safe_mappo_full | mixed_vehicle_sizes | 4 | 16.692738 | 11.994499 |
| safe_mappo_full | recoverable_margin | 4 | 12.645461 | 9.983950 |

## Failure and Non-Win Analysis

See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.

## Claim Boundary Update

Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.