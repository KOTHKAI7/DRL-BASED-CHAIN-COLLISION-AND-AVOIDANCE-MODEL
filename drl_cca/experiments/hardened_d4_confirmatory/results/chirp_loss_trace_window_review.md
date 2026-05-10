# CHIRP Smoke-Loss Trace Window Review

This diagnostic reads refreshed tiny trace rows for dense_heterogeneous and mixed_vehicle_sizes only. It does not tune CHIRP, alter scenarios, change metrics, or run confirmatory evidence.

## Outputs

- `dense_heterogeneous_loss_trace_windows.csv`: 1485 rows
- `mixed_vehicle_sizes_loss_trace_windows.csv`: 8010 rows
- `hardened_loss_trace_samples.csv`: 3440 rows

## Method Summary

| family | method | trace_rows | primary_events | collision_events | near_collision_events | shield_interventions | legality_masks | min_ttc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense_heterogeneous | chirp_safegraph_full | 790 | 0.0 | 0.0 | 0.0 | 0.0 | 145.0 | 830.4372825660436 |
| dense_heterogeneous | heuristic_aeb_ttc | 165 | 2.0 | 2.0 | 0.0 | 0.0 | 0.0 | 3.745723480290479 |
| dense_heterogeneous | no_agent | 785 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | nan |
| mixed_vehicle_sizes | chirp_safegraph_full | 790 | 3.0 | 0.0 | 3.0 | 11.0 | 152.0 | 0.6841665311046543 |
| mixed_vehicle_sizes | heuristic_aeb_ttc | 110 | 17.0 | 1.0 | 16.0 | 0.0 | 0.0 | 0.0641274976995153 |
| mixed_vehicle_sizes | no_agent | 800 | 18.0 | 0.0 | 18.0 | 24.0 | 0.0 | 0.0222788860385838 |

## Dense Heterogeneous Classification

- classification: `exposure/cohort issue`
- primary_event_count: `0`
- collision_event_count: `0`
- near_collision_event_count: `0`
- shield_intervention_observed: `no`
- raw_post_action_mismatch: `no`
- legality_mask_observed: `no`
- vehicle_type_interaction_observed: `no`
- tight_geometry_observed: `no`
- min_ttc: `830.437`
- min_gap: `20.6267`
- max_closing_speed: `0.0248384`

## Mixed Vehicle Sizes Classification

- classification: `shield_action_interaction`
- primary_event_count: `3`
- collision_event_count: `0`
- near_collision_event_count: `3`
- shield_intervention_observed: `yes`
- raw_post_action_mismatch: `yes`
- legality_mask_observed: `no`
- vehicle_type_interaction_observed: `yes`
- tight_geometry_observed: `yes`
- min_ttc: `0.684167`
- min_gap: `4.08871`
- max_closing_speed: `7.8025`

## Gate Decision

Confirmatory remains blocked pending review of these non-catastrophic CHIRP loss mechanisms. The verdict remains SOTA-adjacent but benchmark-limited.