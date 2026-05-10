# Hardened Trace Window Review

This artifact is diagnostic only. It reads the frozen hardened trace samples and does not rerun SUMO, tune CHIRP, alter benchmark parameters, or change metric semantics.

## Outputs

- `recoverable_margin_trace_windows.csv`: 1785 rows
- `blackout_burst_loss_trace_windows.csv`: 3205 rows

## Anchor Summary

| family | method | anchor_type | anchor_count | window_rows |
| --- | --- | --- | --- | --- |
| recoverable_margin | chirp_safegraph_full | brake_event_onset | 1 | 105 |
| recoverable_margin | chirp_safegraph_full | collision_event | 1 | 105 |
| recoverable_margin | chirp_safegraph_full | lane_change_or_merge_event | 1 | 105 |
| recoverable_margin | chirp_safegraph_full | min_ttc | 1 | 105 |
| recoverable_margin | chirp_safegraph_full | near_collision_event | 1 | 105 |
| recoverable_margin | chirp_safegraph_full | shield_intervention | 1 | 105 |
| recoverable_margin | heuristic_aeb_ttc | brake_event_onset | 1 | 225 |
| recoverable_margin | heuristic_aeb_ttc | min_ttc | 1 | 235 |
| recoverable_margin | no_agent | brake_event_onset | 1 | 225 |
| recoverable_margin | no_agent | min_ttc | 1 | 235 |
| recoverable_margin | no_agent | shield_intervention | 1 | 235 |
| blackout_burst_loss | chirp_safegraph_full | blackout_end | 1 | 295 |
| blackout_burst_loss | chirp_safegraph_full | blackout_start | 1 | 200 |
| blackout_burst_loss | chirp_safegraph_full | brake_event_onset | 1 | 210 |
| blackout_burst_loss | chirp_safegraph_full | lane_change_or_merge_event | 1 | 155 |
| blackout_burst_loss | chirp_safegraph_full | min_ttc | 1 | 300 |
| blackout_burst_loss | heuristic_aeb_ttc | blackout_end | 1 | 295 |
| blackout_burst_loss | heuristic_aeb_ttc | blackout_start | 1 | 200 |
| blackout_burst_loss | heuristic_aeb_ttc | brake_event_onset | 1 | 210 |
| blackout_burst_loss | heuristic_aeb_ttc | min_ttc | 1 | 210 |
| blackout_burst_loss | no_agent | blackout_end | 1 | 295 |
| blackout_burst_loss | no_agent | blackout_start | 1 | 200 |
| blackout_burst_loss | no_agent | brake_event_onset | 1 | 210 |
| blackout_burst_loss | no_agent | min_ttc | 1 | 210 |
| blackout_burst_loss | no_agent | shield_intervention | 1 | 215 |

## Recoverable Margin Classification

- Primary classification: `shield_geometry_interaction`
- Raw action choice: `contributes_but_not_alone`
- Shield override observed: `yes`
- Legality masking: `not_separately_logged`
- Spawn/evaluation geometry: `tight_closing_geometry`
- Route/lane interaction: `possible_lateral_request_suppressed`
- Episode truncation/early termination artifact: `no`
- Real model weakness: `not_classifiable_from_single_trace`
- Event times: `2.0, 2.1`
- Min event TTC: `0.837373`
- Min event gap: `13.8854`
- Max event closing speed: `16.8821`

Interpretation: the logged recoverable_margin CHIRP-only event is best treated as a shield/geometry interaction under a very tight recovery boundary. The trace shows post-shield actions differing from raw actions while TTC is below 1.0s and closing speed is high. This is not enough to justify CHIRP tuning or a broad model-weakness claim; it should be reviewed against route geometry and shield timing before any benchmark redesign.

## Blackout Burst Loss Review

- Classification: `near_boundary_no_primary_event`
- Primary events in trace sample: `0`

- `chirp_safegraph_full`: min_ttc=5.093s at sim_time=3.2s, brake_active=True, blackout_active=False, brake_blackout_overlap_at_min_ttc=False.
- `heuristic_aeb_ttc`: min_ttc=2.098s at sim_time=1.2s, brake_active=True, blackout_active=True, brake_blackout_overlap_at_min_ttc=True.
- `no_agent`: min_ttc=2.098s at sim_time=1.2s, brake_active=True, blackout_active=True, brake_blackout_overlap_at_min_ttc=True.

Interpretation: blackout_burst_loss is near the boundary but did not cross primary-safety thresholds in this tiny trace sample. The windows should be used to verify blackout/brake overlap before any timing or gap redesign.