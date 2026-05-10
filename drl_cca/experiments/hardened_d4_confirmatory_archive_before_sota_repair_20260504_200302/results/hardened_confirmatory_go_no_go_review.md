# Hardened Confirmatory Go/No-Go Review

## Review Scope

Compact review-only gate for a future hardened_confirmatory rerun. This artifact reads completed calibration, corrected full-window smoke gate, and diagnostic evidence only. It does not run confirmatory, tune CHIRP, change shield or legality behavior, change reward terms, change metric definitions, change thresholds, or modify benchmark scenario parameters.

External-facing verdict: benchmark-limited evidence package.

## Evidence Used

- `hardened_scenario_delta.csv`
- `mixed_vehicle_sizes_repair_trace_check.csv`
- `mixed_vehicle_sizes_blocker_classification.md`
- `mixed_vehicle_sizes_shield_timing_review.md`
- `dense_heterogeneous_paired_trace_repro_check.csv`
- `dense_heterogeneous_paired_trace_repro_check.md`
- `hardened_smoke_gauntlet_summary.csv`
- `hardened_smoke_with_no_shield_diagnostic_summary.csv`
- `hardened_calibration_gauntlet_summary.csv`
- `hardened_smoke_exposure_fairness_gate.csv`
- `hardened_smoke_discriminativeness_report.md`
- `hardened_smoke_failure_analysis.md`
- `hardened_discriminativeness_report.md`
- `hardened_failure_analysis.md`
- `hardened_fairness_audit.csv`

## Checklist

| item | status | evidence_summary | blocking_issue | recommended_action |
| --- | --- | --- | --- | --- |
| mixed_vehicle_sizes_repair | PASS | Repair delta reason is benchmark_starts_too_tight; repaired traces classify all methods as repaired_not_starting_too_tight with starts_too_tight_flag=no; first logged gaps=14.723;14.713;14.693, first sub-1 TTC times=1.400;1.300;1.300; full-window smoke gate no_agent primary signal=0.150255; calibration primary signal=0.025145; full-window CHIRP smoke collision_rate=0.141176, near_collision_rate=0.002353; catastrophic flags full=False, no_shield=False; smoke exposure gate=True. | None | Accept mixed_vehicle_sizes repair for confirmatory execution in the next approved step. |
| recoverable_margin_held | PASS | Recoverable_margin delta rows are frozen with previous_d4_value==repaired_d4_value; CHIRP smoke collision_rate=0.000952, near_collision_rate=0.000952; review treats the family as held, not repaired, and does not depend on it as repaired evidence. | None | Keep recoverable_margin held; future confirmatory must not reinterpret it as repaired. |
| dense_heterogeneous_diagnostic | PASS | Paired trace episode_budget=10 and primary_event_episodes 2;4;7;8;9;10 match smoke; missing=none, extra=none; full-window CHIRP smoke collision_rate=0.003916, near_collision_rate=0.002678. | None | Accept dense_heterogeneous as reproducible repaired benchmark candidate; no dense scenario change needed before confirmatory consideration. |
| exposure_fairness | PASS | Smoke exposure fairness covers 5/5 families; all gate rows pass; maximum absolute exposure delta across evaluation_cohort, risk_exposed, spawn_success, and valid_inserted_vehicle counts is 0.000000. | None | Accept exposure fairness for this compact gate; no method-exposure warning blocks future confirmatory consideration. |

## Blocking Issues

- None.

## Final Decision

GO: run confirmatory in this very step

Confirmatory was not run by this cycle.

## Exact Next Command

```powershell
python scripts/run_experiment_matrix.py --phase hardened_confirmatory
python scripts/aggregate_and_plot_results.py --phase hardened_confirmatory
```
