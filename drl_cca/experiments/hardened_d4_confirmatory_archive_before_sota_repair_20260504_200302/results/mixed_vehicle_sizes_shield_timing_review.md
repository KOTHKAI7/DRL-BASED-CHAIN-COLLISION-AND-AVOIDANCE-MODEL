# Mixed Vehicle Sizes Shield/Action Timing Review

This timing review reads existing mixed_vehicle_sizes trace rows only. It does not change CHIRP, shield behavior, legality semantics, or benchmark geometry.

## Classification

- primary timing classification: `gap_geometry_with_late_shield_intervention`
- shield active before first event: `yes`
- raw action primary cause: `no`
- gap geometry primary cause: `yes`
- event times: `0.600;0.700;1.100`

## Interpretation

The logged timing sequence supports gap geometry with late shield intervention. Shield overrides were active before and during near-collision rows, and actual acceleration was hard braking in the event window. One raw action would have increased following pressure, but the sequence does not support raw action as the sole or primary cause.

The central geometry is a motorcycle following a truck with sub-1.0s TTC and a closing gap. This remains unresolved for confirmatory purposes because the trace cannot distinguish whether the shield horizon is too late for this geometry or whether the benchmark geometry is too tight for a fair mixed-size cell.

## Review Rows

| family | seed | method | vehicle_id | event_times | pre_event_rows | window_rows | primary_timing_classification | first_event_time | shield_active_before_first_event | shield_active_at_first_event | raw_action_primary_cause | gap_geometry_primary_cause | event_count | first_event_ttc | first_event_gap | first_event_relative_speed | recommended_next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mixed_vehicle_sizes | 46 | chirp_safegraph_full | V1 | 0.600;0.700;1.100 | 5 | 17 | gap_geometry_with_late_shield_intervention | 0.600 | yes | yes | no | yes | 3 | 0.954762 | 7.44953 | 7.8025 | Review shield trigger horizon and gap geometry before confirmatory; do not tune CHIRP yet. |