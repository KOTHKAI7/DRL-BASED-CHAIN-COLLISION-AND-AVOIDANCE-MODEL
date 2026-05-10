# SOTA Reconciliation Audit

External-facing verdict: benchmark-limited evidence package.

This audit reconciles calibration, smoke, and completed confirmatory artifacts before benchmark repair. It does not tune CHIRP, change metric semantics, lower thresholds, hide zero-zero ties, or authorize confirmatory reruns.

## Family Classification

| family | classification | root_cause_summary |
| --- | --- | --- |
| blackout_burst_loss | confirmatory_schedule_mismatch | Calibration/smoke traces show blackout-brake overlap and low TTC, but completed confirmatory rows are zero for no_agent; treat as confirmatory schedule/artifact mismatch before any CHIRP tuning. |
| dense_heterogeneous | too_stochastic | Smoke and paired trace show primary-event episodes, but the signal does not survive the longer confirmatory schedule; deterministic local density coupling is needed. |
| mixed_vehicle_sizes | too_easy_after_repair | The geometry repair removed unfair initial pressure, but confirmatory became zero-zero; reintroduce delayed motorcycle-behind-truck pressure with bumper-gap guardrails. |

## Minimum Benchmark-Side Plan

- `blackout_burst_loss`: keep the repair benchmark-side by tightening blackout/brake overlap around the no_agent risk cohort and preserving method-invariant exposure.
- `dense_heterogeneous`: add deterministic same-lane local pressure around evaluated vehicles instead of only increasing global density.
- `mixed_vehicle_sizes`: preserve the non-unfair geometry repair and reintroduce delayed motorcycle-behind-truck pressure with bumper-gap guardrails.
- `recoverable_margin`: keep held pending separate shield/geometry review.

## Audit Rows

| family | phase | seed | method | episodes | collision | near | first_finite_ttc | min_ttc | primary_event_episodes | exposure_fairness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| blackout_burst_loss | hardened_calibration | 45 | no_agent | 10 | 0.007462 | 0.000000 | 1.317525 | 1.258980 | 1;2;3;4;5;6;7;8;9;10 | pass |
| blackout_burst_loss | hardened_smoke | 45 | no_agent | 10 | 0.007462 | 0.000000 | 1.317525 | 1.258980 | 1;2;3;4;5;6;7;8;9;10 | pass |
| blackout_burst_loss | hardened_confirmatory | 45 | no_agent | 30 | 0.000000 | 0.000000 | 2.097898 | 1.958706 | none | pass |
| blackout_burst_loss | hardened_confirmatory | 45 | chirp_safegraph_full | 30 | 0.000827 | 0.001909 | 5.306641 | 0.756510 | 19;21;30 | pass |
| blackout_burst_loss | hardened_confirmatory | 46 | no_agent | 30 | 0.000000 | 0.000000 | 2.108003 | 1.958706 | none | pass |
| blackout_burst_loss | hardened_confirmatory | 46 | chirp_safegraph_full | 30 | 0.000000 | 0.000213 | 3.137998 | 0.877648 | 15;18;29 | pass |
| blackout_burst_loss | hardened_confirmatory | 47 | no_agent | 30 | 0.000000 | 0.000000 | 2.153110 | 1.958706 | none | pass |
| blackout_burst_loss | hardened_confirmatory | 47 | chirp_safegraph_full | 30 | 0.001087 | 0.003703 | 1.068080 | 0.791923 | 1;5;10;21 | pass |
| dense_heterogeneous | hardened_calibration | 45 | no_agent | 10 | 0.006325 | 0.000000 | 1.728146 | 1.432445 | 2;3;4;5;6;7;8;9;10 | pass |
| dense_heterogeneous | hardened_smoke | 45 | no_agent | 10 | 0.006325 | 0.000000 | 1.728146 | 1.432445 | 2;3;4;5;6;7;8;9;10 | pass |
| dense_heterogeneous | hardened_confirmatory | 45 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| dense_heterogeneous | hardened_confirmatory | 45 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| dense_heterogeneous | hardened_confirmatory | 46 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| dense_heterogeneous | hardened_confirmatory | 46 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| dense_heterogeneous | hardened_confirmatory | 47 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| dense_heterogeneous | hardened_confirmatory | 47 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_calibration | 45 | no_agent | 10 | 0.019758 | 0.000000 | 2.310013 | 1.801925 | 1;2;3;4;5;6;7;8;9;10 | pass |
| mixed_vehicle_sizes | hardened_smoke | 45 | no_agent | 10 | 0.019758 | 0.000000 | 2.310013 | 1.801925 | 1;2;3;4;5;6;7;8;9;10 | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 45 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 45 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 46 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 46 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 47 | no_agent | 30 | 0.000000 | 0.000000 | 0.000000 | 10.000000 | none | pass |
| mixed_vehicle_sizes | hardened_confirmatory | 47 | chirp_safegraph_full | 30 | 0.000000 | 0.000000 | 8.239965 | 3.965913 | none | pass |
