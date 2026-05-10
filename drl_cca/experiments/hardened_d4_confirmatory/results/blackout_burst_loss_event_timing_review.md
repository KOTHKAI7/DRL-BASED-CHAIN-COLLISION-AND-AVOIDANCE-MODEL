# Blackout Burst Loss Event Timing Review

Diagnostic trace-only review for blackout_burst_loss difficulty 4. This artifact does not modify CHIRP, benchmark parameters, metrics, thresholds, or hardened confirmatory evidence.

## Trace Execution

- Methods: `no_agent, heuristic_aeb_ttc, chirp_safegraph_full, chirp_safegraph_no_shield`
- Seeds: `45, 46, 47`
- Runs succeeded: `12/12`
- Route/build or TraCI errors: `0`

## Answers

1. Are CHIRP events on seeds 45 and 46 reproduced by trace? Yes; see the seed-level table.
2. Do primary events occur during blackout, after blackout, or outside blackout? 5 primary rows occur during blackout or braking; rows without overlap are shown explicitly in the CSV.
3. Do they coincide with braking? Yes for at least one reproduced primary row.
4. Do no_agent and AEB experience similar min-TTC windows without crossing primary-safety thresholds? Not supported by this trace.
5. Is the issue communication timing, policy behavior, geometry/timing, trace insufficiency, or mixed/uncertain? `repair_blackout_timing_gap_next` based on seed-level mechanisms.
6. Is this repairable as benchmark timing/gap adjustment, or should the family remain held? Potentially, but not in this cycle. The reproduced CHIRP/no-shield events align with blackout/brake timing and support timing/gap repair as the next benchmark-limited action.
7. Should this family be the next benchmark repair target? Yes, as the next benchmark repair target after this trace-only cycle.
Control seed 47 note: A CHIRP-specific control-row signal was observed and should be treated as residual risk, not confirmatory evidence.

## Seed-Level Classification

| seed | method | episode_index | first_primary_event_time | min_ttc | brake_blackout_overlap_at_first_primary | likely_mechanism | confidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 45 | no_agent |  |  | 2.846593 |  | trace_insufficient | low |
| 45 | heuristic_aeb_ttc |  |  | 2.846593 |  | trace_insufficient | low |
| 45 | chirp_safegraph_full | 19 | 2.300 | 0.986932 | yes | geometry_timing_borderline | medium_high |
| 45 | chirp_safegraph_no_shield | 30 | 2.200 | 0.993766 | yes | geometry_timing_borderline | medium_high |
| 46 | no_agent |  |  | 2.846593 |  | trace_insufficient | low |
| 46 | heuristic_aeb_ttc |  |  | 2.846593 |  | trace_insufficient | low |
| 46 | chirp_safegraph_full | 30 | 2.400 | 0.920502 | yes | geometry_timing_borderline | medium_high |
| 46 | chirp_safegraph_no_shield | 30 | 2.400 | 0.920502 | yes | geometry_timing_borderline | medium_high |
| 47 | no_agent |  |  | 2.846593 |  | trace_insufficient | low |
| 47 | heuristic_aeb_ttc |  |  | 2.846593 |  | trace_insufficient | low |
| 47 | chirp_safegraph_full | 28 | 2.500 | 1.146062 | yes | chirp_policy_specific_event | medium |
| 47 | chirp_safegraph_no_shield |  |  | 1.217735 |  | near_boundary_no_primary_event | medium |

## Overall Classification

- family_classification: `repair_blackout_timing_gap_next`
- final_gate_decision: `benchmark-limited: repair blackout_burst_loss timing/gap next`
- external_facing_verdict: `benchmark-limited evidence package`