# Hardened Trace Diagnosis

Evidence is frozen from `hardened_confirmatory`; no benchmark, metric, or CHIRP parameter was changed.

## Scope

Families reviewed: `blackout_burst_loss`, `dense_heterogeneous`, `mixed_vehicle_sizes`, `recoverable_margin`.

## Data Limitation

The current artifacts are episode-level metrics, not per-step traces. Exact `time_of_min_ttc`, `min_gap`, `relative_speed_at_min_gap`, and exact blackout/brake overlap are not logged. The CSV therefore marks those fields as `not_logged` or `exact_step_not_logged` where appropriate.

## Family Findings

### blackout_burst_loss

Classification: `needs_manual_trace_review`. no_agent remains zero on primary safety, while CHIRP_full has small nonzero primary-safety events below the catastrophic threshold. Exposure fairness passed, so this is not currently an exposure artifact. The next diagnostic must log per-step blackout interval, brake timing, TTC trajectory, shield/action decisions, and collision/near-collision onset.

### dense_heterogeneous

Classification: `zero_zero_mechanism_failure`. Density and heterogeneity are configured, but the frozen episode metrics show no primary-safety signal. The likely issue is that density is not creating measured closing pressure on the evaluated cohort.

### mixed_vehicle_sizes

Classification: `zero_zero_mechanism_failure`. Vehicle-size variation is present, but current traces do not show primary-safety consequences. The mix appears mechanically weak rather than causally tied to conflict.

### recoverable_margin

Classification: `zero_zero_mechanism_failure`. The recovery boundary appears too easy, too early, or not coupled to the evaluated cohort.

## Recommended Next Step

Add temporary per-step diagnostic logging for only these four families before any parameter redesign or broad matrix rerun. Do not tune CHIRP.

## Primary Event Row Counts

| family | primary_safety_event | rows |
| --- | --- | --- |
| blackout_burst_loss | False | 11 |
| blackout_burst_loss | True | 13 |
| dense_heterogeneous | False | 24 |
| mixed_vehicle_sizes | False | 24 |
| recoverable_margin | False | 10 |
| recoverable_margin | True | 14 |
