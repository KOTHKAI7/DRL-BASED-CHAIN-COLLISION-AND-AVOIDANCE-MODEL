# Zero-Zero Family Mechanism Audit

Diagnostic-only audit of the three confirmatory zero-zero ties.

## Answers

1. Which zero-zero families lost signal after smoke? `dense_heterogeneous, mixed_vehicle_sizes`.
2. Which families were never expected to be repaired in this cycle? `recoverable_margin` was explicitly held/frozen.
3. Is mixed_vehicle_sizes now too easy after geometry repair? Yes. The repair removed the unfair too-tight start, smoke had signal, and confirmatory no_agent/CHIRP both fell to zero-zero.
4. Is dense_heterogeneous stochastic or schedule-dependent? The evidence points to stochastic or schedule-dependent signal: paired trace reproduced the smoke event episodes, but the held-out confirmatory seeds were zero-zero.
5. Should recoverable_margin remain held? Yes. It was frozen after shield/geometry trace classification and has no confirmatory primary-safety signal.
6. Which family is the highest-leverage next benchmark repair target? Dense_heterogeneous is the best repair candidate among the zero-zero families, but the overall next action remains trace collection because blackout_burst_loss has unresolved seed-level event timing.

## Family Classifications

- `dense_heterogeneous`: `event_too_stochastic`; action `repair_or_reschedule_dense_heterogeneous_after_targeted_trace_design_review`.
- `mixed_vehicle_sizes`: `scenario_too_easy_after_repair`; action `do_not_repair_first; keep as secondary candidate after dense/blackout decision`.
- `recoverable_margin`: `held_family_not_repaired`; action `keep_held`.
