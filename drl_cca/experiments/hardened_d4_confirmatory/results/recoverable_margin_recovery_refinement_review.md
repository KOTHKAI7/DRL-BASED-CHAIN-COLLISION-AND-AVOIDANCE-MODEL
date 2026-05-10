# Recoverable Margin Recovery Refinement Trace Review

Diagnostic-only targeted trace after adding a config-gated recovery-aware CHIRP auxiliary objective. No benchmark, metric, threshold, shield, or legality behavior changes were made. No calibration, smoke, or confirmatory runs are performed by this script.

## Run Scope

- Family: `recoverable_margin`
- Difficulty: `4` / `hard_discriminative`
- Methods: no_agent, heuristic_aeb_ttc, chirp_safegraph_full, chirp_safegraph_no_shield
- Seeds: 45, 46, 47
- Episodes per run: 1
- Run count: 12
- Route/build scan clean: True

## Before vs After Primary Events

| method | prior primary events | after primary events |
| --- | ---: | ---: |
| no_agent | 0 | 0 |
| heuristic_aeb_ttc | 0 | 0 |
| chirp_safegraph_full | 3 | 3 |
| chirp_safegraph_no_shield | 1 | 1 |

## Recovery Target Diagnostics

| method | trace rows | target-valid rows | target rate | selected target lateral rate | right-target rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| chirp_safegraph_full | 2515 | 8 | 0.00318091 | 0.25 | 1 |
| chirp_safegraph_no_shield | 3495 | 6 | 0.00171674 | 0.333333 | 1 |

## Event-Level Causality

| seed | event time | vehicle | raw action | post-shield action | safe same-lane | safe lateral | best candidate | classification |
| ---: | ---: | --- | --- | --- | --- | --- | --- | --- |
| 45 | 2 | V1 | `accel=2;lateral=0;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 45 | 2.1 | V1 | `accel=2;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |
| 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=3;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure |

## Gate

- Targeted trace gate: `FAIL_STOP`
- Overall causal classification from after-trace event rows: `policy_recovery_failure`
- Calibration: not run
- Smoke: not run
- Confirmatory: not run

## Final Decision

bounded 4/4 SOTA remains; model refinement needed
