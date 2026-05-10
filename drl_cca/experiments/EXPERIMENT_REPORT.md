# DRL-CCA Experiment Report

## Exact Experiment Matrix

- Methods: ddqn, bridge_mappo, safe_mappo_full, safe_mappo_legality_only, safe_mappo_no_shield, no_agent, heuristic_aeb_ttc, heuristic_mobil_idm
- Regimes: baseline, realistic, stress
- Seeds: 42, 43, 44
- Training budget: --max-steps 3000 with training.max_episodes=30 and training.checkpoint_freq=999999
- Evaluation budget: --test-episodes 10

## Runtime Environment Assumptions

- Windows repo is authoritative.
- WSL repo at /home/asusasus/drl_cca is the runtime mirror.
- Code sync is Windows -> WSL; packaged artifacts are written into the Windows repo under experiments/.

## Command Templates

- Training: `python train.py --config {config} --max-steps 3000 --override seed={seed} --override regime={regime} --override channel.latency_ms={latency} --override channel.packet_loss_prob={loss} --override training.max_episodes=30 --override training.log_dir=experiments/tmp_csv/{run_id} --override training.checkpoint_dir=experiments/tmp_ckpt/{run_id} --override training.checkpoint_freq=999999`
- Evaluation: `python train.py --config {config} --test-episodes 10 --override seed={seed} --override regime={regime} --override channel.latency_ms={latency} --override channel.packet_loss_prob={loss} --override training.log_dir=experiments/tmp_csv/{run_id} --override training.checkpoint_dir=experiments/tmp_ckpt/{run_id}`

## Pilot Results

- Successful pilot runs: 5
- Failed pilot runs: 0

## Full Execution Progress

- Successful full runs: 72 / 72
- Failed full runs: 0

## Summary Tables

### Safety

| method | method_label | regime | seed_count | collision_rate_mean | collision_rate_std | illegal_lane_change_attempt_rate_mean | illegal_lane_change_attempt_rate_std | masked_lane_change_rate_mean | masked_lane_change_rate_std | shield_intervention_rate_mean | shield_intervention_rate_std | target_lane_ttc_front_min_mean | target_lane_ttc_front_min_std | target_lane_ttc_rear_min_mean | target_lane_ttc_rear_min_std | post_shield_ttc_min_mean | post_shield_ttc_min_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ddqn | DDQN | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | DDQN | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| ddqn | DDQN | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| bridge_mappo | Bridge MAPPO | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| bridge_mappo | Bridge MAPPO | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| bridge_mappo | Bridge MAPPO | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| safe_mappo_full | Safe MAPPO Full | baseline | 3 | 0.000000 | 0.000000 | 0.226084 | 0.073609 | 0.226084 | 0.073609 | 0.226084 | 0.073609 | 9.401876 | 3.731820 | 0.934544 | 0.849942 | 5.128993 | 0.265871 |
| safe_mappo_full | Safe MAPPO Full | realistic | 3 | 0.000000 | 0.000000 | 0.232021 | 0.088509 | 0.232021 | 0.088509 | 0.232021 | 0.088509 | 8.084145 | 3.324459 | 0.878541 | 1.051324 | 5.597285 | 0.967552 |
| safe_mappo_full | Safe MAPPO Full | stress | 3 | 0.000000 | 0.000000 | 0.229765 | 0.074270 | 0.229765 | 0.074270 | 0.229765 | 0.074270 | 14.577714 | 14.038944 | 0.774473 | 0.832330 | 5.318916 | 0.765051 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | baseline | 3 | 0.000000 | 0.000000 | 0.203244 | 0.095461 | 0.203244 | 0.095461 | 0.203244 | 0.095461 | 11.916700 | 10.132274 | 0.896028 | 1.095277 | 5.091993 | 0.168003 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | realistic | 3 | 0.000000 | 0.000000 | 0.169291 | 0.087635 | 0.169291 | 0.087635 | 0.169291 | 0.087635 | 3.394500 | 2.343220 | 1.869980 | 2.032391 | 5.920514 | 1.480798 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | stress | 3 | 0.000000 | 0.000000 | 0.152421 | 0.059865 | 0.152421 | 0.059865 | 0.152421 | 0.059865 | 8.505992 | 5.091376 | 1.324466 | 1.732577 | 5.784346 | 1.106598 |
| safe_mappo_no_shield | Safe MAPPO No Shield | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 7.193891 | 0.129478 |
| safe_mappo_no_shield | Safe MAPPO No Shield | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 6.639306 | 0.487351 |
| safe_mappo_no_shield | Safe MAPPO No Shield | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 6.649632 | 0.529993 |
| no_agent | No Agent | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| no_agent | No Agent | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| no_agent | No Agent | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | 0.000000 | 10.000000 | 0.000000 | 16.759201 | 7.669947 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | baseline | 3 | 0.000000 | 0.000000 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 4.460883 | 0.004238 | 12.347111 | 0.150070 | 3.931316 | 0.097458 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | realistic | 3 | 0.000000 | 0.000000 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 4.460883 | 0.004238 | 12.347111 | 0.150070 | 3.931316 | 0.097458 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | stress | 3 | 0.000000 | 0.000000 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 0.959528 | 0.003816 | 4.460883 | 0.004238 | 12.347111 | 0.150070 | 3.931316 | 0.097458 |

### Communication

| method | method_label | regime | seed_count | comm_usage_rate_mean | comm_usage_rate_std | false_comm_rate_mean | false_comm_rate_std | avg_delay_mean | avg_delay_std | avg_snr_mean | avg_snr_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ddqn | DDQN | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.001247 | 0.000025 | 15.605940 | 0.152044 |
| ddqn | DDQN | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 42.402920 | 5.021416 | 15.605940 | 0.152044 |
| ddqn | DDQN | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 186.005447 | 12.553556 | 15.605780 | 0.152192 |
| bridge_mappo | Bridge MAPPO | baseline | 3 | 0.441250 | 0.162661 | 0.422183 | 0.160534 | 0.000187 | 0.000068 | 24.372633 | 3.233447 |
| bridge_mappo | Bridge MAPPO | realistic | 3 | 0.463265 | 0.135618 | 0.453568 | 0.133490 | 32.448707 | 0.336164 | 24.210573 | 1.492051 |
| bridge_mappo | Bridge MAPPO | stress | 3 | 0.520109 | 0.126093 | 0.513019 | 0.125688 | 131.906240 | 13.488966 | 21.487280 | 2.704091 |
| safe_mappo_full | Safe MAPPO Full | baseline | 3 | 0.778303 | 0.034548 | 0.628222 | 0.003978 | 56.523667 | 2.835354 | 17.810907 | 1.287435 |
| safe_mappo_full | Safe MAPPO Full | realistic | 3 | 0.769913 | 0.040744 | 0.583931 | 0.048011 | 79.341053 | 4.712427 | 17.413500 | 4.745500 |
| safe_mappo_full | Safe MAPPO Full | stress | 3 | 0.786328 | 0.033715 | 0.599855 | 0.036190 | 152.691847 | 8.403822 | 16.634607 | 3.214983 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | baseline | 3 | 0.640159 | 0.093645 | 0.498392 | 0.065285 | 45.324353 | 0.255720 | 21.624493 | 0.717319 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | realistic | 3 | 0.630834 | 0.147641 | 0.470256 | 0.110243 | 71.752173 | 1.974129 | 22.399220 | 1.777841 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | stress | 3 | 0.651234 | 0.140221 | 0.491061 | 0.088125 | 168.534733 | 3.464524 | 21.720147 | 2.165459 |
| safe_mappo_no_shield | Safe MAPPO No Shield | baseline | 3 | 0.655917 | 0.061109 | 0.545250 | 0.049815 | 44.416780 | 1.376030 | 21.733340 | 0.806334 |
| safe_mappo_no_shield | Safe MAPPO No Shield | realistic | 3 | 0.605833 | 0.149151 | 0.512667 | 0.136572 | 71.214827 | 1.857128 | 22.696853 | 1.511692 |
| safe_mappo_no_shield | Safe MAPPO No Shield | stress | 3 | 0.658417 | 0.093736 | 0.563250 | 0.100598 | 169.195253 | 2.012392 | 21.465420 | 1.150486 |
| no_agent | No Agent | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 68.991723 | 1.065706 | 11.749887 | 0.348184 |
| no_agent | No Agent | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 84.704427 | 0.599660 | 11.749887 | 0.348184 |
| no_agent | No Agent | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 139.281813 | 1.396666 | 11.749887 | 0.348184 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | baseline | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 68.991723 | 1.065706 | 11.749887 | 0.348184 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | realistic | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 84.704427 | 0.599660 | 11.749887 | 0.348184 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | stress | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 139.281813 | 1.396666 | 11.749887 | 0.348184 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | baseline | 3 | 0.988333 | 0.002792 | 0.649194 | 0.010455 | 47.725103 | 0.807025 | 20.138900 | 0.264972 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | realistic | 3 | 0.988333 | 0.002792 | 0.649194 | 0.010455 | 74.169453 | 0.385422 | 20.138900 | 0.264972 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | stress | 3 | 0.988333 | 0.002792 | 0.649194 | 0.010455 | 166.110963 | 1.720743 | 20.138900 | 0.264972 |

### Latency

| method | method_label | regime | seed_count | mean_step_latency_ms_mean | mean_step_latency_ms_std | p95_step_latency_ms_mean | p95_step_latency_ms_std | episode_length_mean | episode_length_std |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ddqn | DDQN | baseline | 3 | 1.387920 | 0.034894 | 2.314307 | 0.055923 | 400.000000 | 0.000000 |
| ddqn | DDQN | realistic | 3 | 1.411128 | 0.040666 | 2.300139 | 0.127064 | 400.000000 | 0.000000 |
| ddqn | DDQN | stress | 3 | 1.412210 | 0.012280 | 2.357914 | 0.089501 | 400.000000 | 0.000000 |
| bridge_mappo | Bridge MAPPO | baseline | 3 | 10.927783 | 0.868954 | 13.139141 | 0.673221 | 237.133333 | 103.721850 |
| bridge_mappo | Bridge MAPPO | realistic | 3 | 11.266266 | 0.134795 | 13.844725 | 0.069566 | 218.266667 | 47.032566 |
| bridge_mappo | Bridge MAPPO | stress | 3 | 10.443190 | 0.498390 | 12.953843 | 0.571386 | 226.533333 | 47.103951 |
| safe_mappo_full | Safe MAPPO Full | baseline | 3 | 51.671993 | 6.771489 | 69.430163 | 8.334362 | 208.000000 | 32.008749 |
| safe_mappo_full | Safe MAPPO Full | realistic | 3 | 50.448892 | 5.276417 | 67.463073 | 6.926380 | 217.800000 | 39.977327 |
| safe_mappo_full | Safe MAPPO Full | stress | 3 | 49.638567 | 9.162505 | 65.925863 | 12.255316 | 216.533333 | 26.781254 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | baseline | 3 | 50.259637 | 1.767267 | 61.464176 | 2.528984 | 187.466667 | 17.724810 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | realistic | 3 | 51.120992 | 4.499471 | 62.838281 | 5.906675 | 187.400000 | 17.819091 |
| safe_mappo_legality_only | Safe MAPPO Legality Only | stress | 3 | 51.876789 | 2.418411 | 63.054584 | 4.831283 | 187.133333 | 18.196215 |
| safe_mappo_no_shield | Safe MAPPO No Shield | baseline | 3 | 51.238328 | 1.258244 | 61.189410 | 1.007838 | 200.000000 | 0.000000 |
| safe_mappo_no_shield | Safe MAPPO No Shield | realistic | 3 | 51.208153 | 0.872684 | 61.599723 | 0.898687 | 187.066667 | 18.290495 |
| safe_mappo_no_shield | Safe MAPPO No Shield | stress | 3 | 52.994419 | 6.311563 | 67.928863 | 11.575747 | 200.000000 | 0.000000 |
| no_agent | No Agent | baseline | 3 | 31.490464 | 1.820061 | 40.370763 | 3.354353 | 200.000000 | 0.000000 |
| no_agent | No Agent | realistic | 3 | 30.997279 | 0.459506 | 37.020294 | 1.157286 | 200.000000 | 0.000000 |
| no_agent | No Agent | stress | 3 | 31.347174 | 0.422099 | 38.241696 | 0.961278 | 200.000000 | 0.000000 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | baseline | 3 | 32.895827 | 0.424750 | 41.759843 | 1.615862 | 200.000000 | 0.000000 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | realistic | 3 | 35.191220 | 0.415788 | 45.517544 | 2.132393 | 200.000000 | 0.000000 |
| heuristic_aeb_ttc | Heuristic AEB/TTC | stress | 3 | 32.390280 | 0.848887 | 39.817985 | 1.825569 | 200.000000 | 0.000000 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | baseline | 3 | 33.396959 | 1.309645 | 42.901459 | 3.016530 | 200.000000 | 0.000000 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | realistic | 3 | 34.173392 | 3.146021 | 41.937071 | 4.258310 | 200.000000 | 0.000000 |
| heuristic_mobil_idm | Heuristic MOBIL/IDM-like | stress | 3 | 31.486618 | 0.437655 | 37.427231 | 0.660537 | 200.000000 | 0.000000 |

## Plot Inventory

- collision_rate_by_method_regime.png/.svg
- masked_lane_change_rate_by_method_regime.png/.svg
- communication_usage_vs_false_comm.png/.svg
- mean_vs_p95_latency.png/.svg
- safe_mappo_ablation_comparison.png/.svg

## Key Findings

### Lowest Collision Rates

| method_label | regime | collision_rate_mean | seed_count |
| --- | --- | --- | --- |
| DDQN | baseline | 0.000000 | 3 |
| Heuristic MOBIL/IDM-like | baseline | 0.000000 | 3 |
| Heuristic AEB/TTC | stress | 0.000000 | 3 |
| Heuristic AEB/TTC | realistic | 0.000000 | 3 |
| Heuristic AEB/TTC | baseline | 0.000000 | 3 |

### Lowest Mean Latency

| method_label | regime | mean_step_latency_ms_mean | p95_step_latency_ms_mean | seed_count |
| --- | --- | --- | --- | --- |
| DDQN | baseline | 1.387920 | 2.314307 | 3 |
| DDQN | realistic | 1.411128 | 2.300139 | 3 |
| DDQN | stress | 1.412210 | 2.357914 | 3 |
| Bridge MAPPO | stress | 10.443190 | 12.953843 | 3 |
| Bridge MAPPO | baseline | 10.927783 | 13.139141 | 3 |

### Interpretation Notes

- `masked_lane_change_rate` is the accepted post-proposal lane-change rejection metric, not pre-sampling action masking.
- Summary tables use last-5-episode means for training methods and full-run means for evaluation-only methods.

## Bugs Encountered and Minimal Fixes Applied

- Runner packaging now activates the WSL virtualenv before post-run CSV discovery so artifact collection uses the same Python environment as the training commands.
- Runner reruns now clear the per-run WSL tmp_csv/tmp_ckpt directories and stale packaged files before execution, which removes duplicate-CSV ambiguity on retries.
- The safe MAPPO collection loop now terminates cleanly if the environment returns an empty observation dict before `__all__` is raised.
- The safe MAPPO training loop now skips zero-step rollouts instead of calling `agent.update()` on empty episode tensors.
- No failed runs remained in the final manifest after reruns.

## Limitations

- Results are tied to the accepted WSL runtime mirror and its installed SUMO environment.
- Aggregate statistics exclude explicit manifest failures and report `seed_count` so missing seeds remain visible.
- Training comparisons use moderate fixed budgets rather than convergence-to-completion training.

## Report Scope

- This generated report uses the `full` phase tables for the current summary outputs.

## Recommended Headline Results

- Use collision-rate and masked-lane-change ablations to show the safety contribution of legality and shield layers.
- Use communication-usage vs false-communication to position the safe controller against heuristic baselines.
- Use mean/p95 latency to defend runtime practicality under degraded communication regimes.