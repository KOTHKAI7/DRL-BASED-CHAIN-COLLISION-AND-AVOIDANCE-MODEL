# Recoverable Margin After Shield Exception V5 Trace Review

Diagnostic-only targeted trace after adding a config-gated recovery-aware CHIRP action ranker. chirp_safegraph_no_ranker is diagnostic-only for ranker attribution and does not replace or rename existing CHIRP baselines. No benchmark, metric, threshold, shield, or legality behavior changes were made. No calibration, smoke, or confirmatory runs are performed by this script.

## Run Scope

- Family: `recoverable_margin`
- Difficulty: `4` / `hard_discriminative`
- Methods: no_agent, heuristic_aeb_ttc, chirp_safegraph_full, chirp_safegraph_no_shield, chirp_safegraph_no_ranker
- Seeds: 45, 46, 47
- Episodes per run: 1
- Run count: 15
- Route/build scan clean: True

## Before vs After Primary Events

| method | prior primary events | after primary events |
| --- | ---: | ---: |
| no_agent | 0 | 0 |
| heuristic_aeb_ttc | 0 | 0 |
| chirp_safegraph_full | 3 | 0 |
| chirp_safegraph_no_shield | 1 | 0 |
| chirp_safegraph_no_ranker | 3 | 4 |

## Recovery Target Diagnostics

| method | trace rows | target-valid rows | target rate | selected target lateral rate | right-target rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| chirp_safegraph_full | 3480 | 4 | 0.00114943 | 1 | 1 |
| chirp_safegraph_no_shield | 3480 | 4 | 0.00114943 | 1 | 1 |
| chirp_safegraph_no_ranker | 2505 | 8 | 0.00319361 | 0.25 | 1 |

## Ranker Diagnostics

| method | trace rows | activations | activation rate | max activation rate | right selections | mismatches | needs review |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| chirp_safegraph_full | 3480 | 3 | 0.000862069 | 0.02 | 1085 | 3 | False |
| chirp_safegraph_no_shield | 3480 | 3 | 0.000862069 | 0.02 | 1085 | 3 | False |
| chirp_safegraph_no_ranker | 2505 | 0 | 0 | 0.02 | 776 | 0 | False |

## Event-Level Causality

| seed | event time | vehicle | raw action | post-shield action | safe same-lane | safe lateral | best candidate | classification |
| ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| 45 | 1.9 | V1 | `accel=5;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 45 | 2 | V1 | `accel=2;lateral=0;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 45 | 2.1 | V1 | `accel=2;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |

## Gate

- Targeted trace gate: `PASS`
- Overall causal classification from after-trace event rows: `policy_recovery_failure`
- Ranker needs review: False
- Calibration: eligible with explicit next-step execution
- Smoke: eligible after calibration pass
- Confirmatory: not run

## Final Decision

conditional go: targeted trace passed; calibration is the next gated step
