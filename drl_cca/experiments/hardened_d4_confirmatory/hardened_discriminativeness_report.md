# Hardened Benchmark Discriminativeness Report

Verdict: **SOTA-adjacent but benchmark-limited**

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
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 45 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 46 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
| hardened_confirmatory | gauntlet | blackout_burst_loss | 4 | 47 | 8 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | True |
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

The hard all-cell safety threshold is not met because 3/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 1/1 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007943 | 0.005191 | -0.002751 | 0.023025 | 0.007254 | -0.015771 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.000000 | 0.000606 | 0.000606 | 0.000000 | 0.002043 | 0.002043 | tie | needs_manual_trace_review | The aggregate metrics are mixed or borderline and need seed-level trace inspection. | Review per-seed traces and classify before tuning. |
| dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |

## CHIRP Safety Efficacy on Newly Discriminative Cells

CHIRP wins 1/1 discriminative cells; true_chirp_loss_cells=0.

## Communication Behavior Under Hardened Conditions

| method | family | difficulty | useful_comm_rate_mean | missed_critical_comm_rate_mean | false_comm_rate_mean |
| --- | --- | --- | --- | --- | --- |
| bridge_mappo | aggressive_cut_in | 4 | 0.000000 | 0.000000 | 0.371081 |
| bridge_mappo | blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.234510 |
| bridge_mappo | dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.262687 |
| bridge_mappo | mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.411145 |
| bridge_mappo | recoverable_margin | 4 | 0.000000 | 0.000000 | 0.384000 |
| chirp_safegraph_full | aggressive_cut_in | 4 | 0.060000 | 0.636364 | 0.140000 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 0.000000 | 0.866667 | 0.000000 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 0.000000 | 0.333333 | 0.000000 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 0.000000 | 0.200000 | 0.000000 |
| chirp_safegraph_full | recoverable_margin | 4 | 0.000000 | 0.933333 | 0.000000 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 0.155556 | 0.862698 | 0.244444 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 0.000000 | 0.933333 | 0.000000 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 0.000000 | 0.333333 | 0.000000 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 0.000000 | 0.200000 | 0.000000 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| ddqn | aggressive_cut_in | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 0.000000 | 0.966667 | 0.000000 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 0.000000 | 0.033333 | 0.000000 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 0.000000 | 0.288889 | 0.000000 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_mobil_idm | aggressive_cut_in | 4 | 0.408066 | 0.692249 | 0.325268 |
| heuristic_mobil_idm | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| heuristic_mobil_idm | dense_heterogeneous | 4 | 0.000000 | 0.166667 | 0.000000 |
| heuristic_mobil_idm | mixed_vehicle_sizes | 4 | 0.000000 | 0.366667 | 0.000000 |
| heuristic_mobil_idm | recoverable_margin | 4 | 0.085344 | 0.968992 | 0.336878 |
| no_agent | aggressive_cut_in | 4 | 0.000000 | 0.966667 | 0.000000 |
| no_agent | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| no_agent | dense_heterogeneous | 4 | 0.000000 | 0.066667 | 0.000000 |
| no_agent | mixed_vehicle_sizes | 4 | 0.000000 | 0.033333 | 0.000000 |
| no_agent | recoverable_margin | 4 | 0.000000 | 1.000000 | 0.000000 |
| safe_mappo_full | aggressive_cut_in | 4 | 0.071429 | 0.696104 | 0.128571 |
| safe_mappo_full | blackout_burst_loss | 4 | 0.000000 | 1.000000 | 0.000000 |
| safe_mappo_full | dense_heterogeneous | 4 | 0.000000 | 0.466667 | 0.000000 |
| safe_mappo_full | mixed_vehicle_sizes | 4 | 0.000000 | 0.400000 | 0.000000 |
| safe_mappo_full | recoverable_margin | 4 | 0.000000 | 0.933333 | 0.066667 |

## Runtime Under Hardened Conditions

| method | family | difficulty | p95_step_latency_ms_mean | mean_step_latency_ms_mean |
| --- | --- | --- | --- | --- |
| bridge_mappo | aggressive_cut_in | 4 | 6.019167 | 5.163940 |
| bridge_mappo | blackout_burst_loss | 4 | 6.106858 | 5.072038 |
| bridge_mappo | dense_heterogeneous | 4 | 6.167918 | 5.293926 |
| bridge_mappo | mixed_vehicle_sizes | 4 | 6.336928 | 5.201487 |
| bridge_mappo | recoverable_margin | 4 | 5.809542 | 4.981749 |
| chirp_safegraph_full | aggressive_cut_in | 4 | 21.735769 | 18.523302 |
| chirp_safegraph_full | blackout_burst_loss | 4 | 12.557130 | 9.896471 |
| chirp_safegraph_full | dense_heterogeneous | 4 | 24.046555 | 19.187012 |
| chirp_safegraph_full | mixed_vehicle_sizes | 4 | 20.831741 | 14.872842 |
| chirp_safegraph_full | recoverable_margin | 4 | 12.096707 | 9.611603 |
| chirp_safegraph_no_shield | aggressive_cut_in | 4 | 21.606351 | 18.213772 |
| chirp_safegraph_no_shield | blackout_burst_loss | 4 | 12.513098 | 9.712803 |
| chirp_safegraph_no_shield | dense_heterogeneous | 4 | 32.787991 | 21.210644 |
| chirp_safegraph_no_shield | mixed_vehicle_sizes | 4 | 16.454507 | 13.397561 |
| chirp_safegraph_no_shield | recoverable_margin | 4 | 12.779947 | 10.049597 |
| ddqn | aggressive_cut_in | 4 | 1.656522 | 1.227510 |
| ddqn | blackout_burst_loss | 4 | 1.491618 | 1.109899 |
| ddqn | dense_heterogeneous | 4 | 1.760488 | 1.288776 |
| ddqn | mixed_vehicle_sizes | 4 | 1.198878 | 0.874173 |
| ddqn | recoverable_margin | 4 | 1.561081 | 1.119233 |
| heuristic_aeb_ttc | aggressive_cut_in | 4 | 19.828674 | 17.131598 |
| heuristic_aeb_ttc | blackout_burst_loss | 4 | 12.285588 | 9.555080 |
| heuristic_aeb_ttc | dense_heterogeneous | 4 | 23.939347 | 19.393327 |
| heuristic_aeb_ttc | mixed_vehicle_sizes | 4 | 14.794550 | 12.391773 |
| heuristic_aeb_ttc | recoverable_margin | 4 | 12.104389 | 9.523889 |
| heuristic_mobil_idm | aggressive_cut_in | 4 | 20.516454 | 17.734925 |
| heuristic_mobil_idm | blackout_burst_loss | 4 | 11.343859 | 9.144557 |
| heuristic_mobil_idm | dense_heterogeneous | 4 | 23.571984 | 19.231200 |
| heuristic_mobil_idm | mixed_vehicle_sizes | 4 | 15.342123 | 12.732021 |
| heuristic_mobil_idm | recoverable_margin | 4 | 11.529346 | 9.143831 |
| no_agent | aggressive_cut_in | 4 | 19.641257 | 16.877139 |
| no_agent | blackout_burst_loss | 4 | 12.291167 | 9.570722 |
| no_agent | dense_heterogeneous | 4 | 23.121264 | 18.976731 |
| no_agent | mixed_vehicle_sizes | 4 | 15.262132 | 12.620018 |
| no_agent | recoverable_margin | 4 | 12.425126 | 9.614461 |
| safe_mappo_full | aggressive_cut_in | 4 | 20.715653 | 17.987687 |
| safe_mappo_full | blackout_burst_loss | 4 | 15.321342 | 11.335296 |
| safe_mappo_full | dense_heterogeneous | 4 | 25.438598 | 19.741935 |
| safe_mappo_full | mixed_vehicle_sizes | 4 | 17.477732 | 13.769770 |
| safe_mappo_full | recoverable_margin | 4 | 12.645461 | 9.983950 |

## Failure and Non-Win Analysis

See `hardened_failure_analysis.md` and `hardened_invalid_rollout_audit.csv`.

## Claim Boundary Update

Secondary metrics explain behavior but do not replace collision_rate or near_collision_rate primary-safety success.