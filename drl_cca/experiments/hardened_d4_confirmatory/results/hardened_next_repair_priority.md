# Hardened Next Repair Priority

Diagnostic-only ranking. This does not authorize confirmatory rerun.

## Ranking

1. `blackout_burst_loss`: highest communication relevance and direct hardened borderline signal, but trace evidence quality is insufficient and CHIRP-specific artifact risk is nontrivial because the baseline is zero-zero.
2. `dense_heterogeneous`: strongest zero-zero repair candidate because calibration/smoke signal existed and paired trace reproduced smoke events, but confirmatory loss of signal suggests stochastic or schedule-dependent exposure.
3. `mixed_vehicle_sizes`: repair evidence is clean, but confirmatory zero-zero indicates the post-geometry-repair case may now be too easy; risk of recreating unfair geometry is higher.
4. `recoverable_margin`: should remain held because prior trace classified shield/geometry interaction and no repair was expected this cycle.

## Criteria Summary

| family | primary-safety signal potential | trace evidence quality | unfair geometry risk | CHIRP-artifact risk | repair without CHIRP | communication relevance |
| --- | --- | --- | --- | --- | --- | --- |
| blackout_burst_loss | medium | low | low | medium | yes | high |
| dense_heterogeneous | medium | medium | low | low | yes | medium |
| mixed_vehicle_sizes | medium | medium | high | low | yes | low |
| recoverable_margin | low | medium | medium | medium | yes | low |

## Recommendation

`collect_more_trace_before_repair`

Rationale: blackout_burst_loss is the most communication-relevant next target, but exact seed-level event timing is not available in the confirmatory artifacts. A repair recommendation before collecting event-timing trace would overclaim the evidence.

## Final Gate Decision

`benchmark-limited: collect more trace before repair`

External-facing verdict: `benchmark-limited evidence package`
