# Recoverable Margin Full-State Causality Review

Diagnostic-only artifact. No CHIRP tuning, shield changes, legality changes, metric changes, threshold changes, benchmark parameter changes, calibration, smoke, or confirmatory reruns were performed.

## Method

- Scoring method: deterministic local kinematic rollout from full-state trace current-lane and target-lane neighbor geometry.
- Event rows use decision-state geometry and post-step primary safety flags from the full-state trace.

## Event-Level Causality

| seed | event time | vehicle | raw action | post-shield action | safe same-lane | safe lateral | best candidate | classification | confidence |
| ---: | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |
| 45 | 2 | V1 | `accel=2;lateral=0;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure | 0.78 |
| 45 | 2.1 | V1 | `accel=2;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure | 0.78 |
| 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure | 0.78 |
| 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=3;lateral=0;comm=0` | False | True | legal_lane_change_right | policy_recovery_failure | 0.78 |

## Required Questions

1. Safe legal action existence: safe same-lane events=0; safe lateral events=4.
2. Raw CHIRP worse than available alternatives: 4/4 event rows.
3. Shield projection worse than raw: 0/4 event rows.
4. Already unrecoverable geometry: 0/4 event rows.
5. no_agent/AEB comparable geometry: No. no_agent min TTC is 2.23878 and AEB min TTC is 2.23873, so neither enters the comparable sub-2s geometry in the full-state trace.
6. Overall classification: `policy_recovery_failure`.
7. Recommended next action: `policy objective refinement`.

## Final Gate Decision

bounded 4/4 SOTA remains: recoverable_margin needs policy objective refinement
