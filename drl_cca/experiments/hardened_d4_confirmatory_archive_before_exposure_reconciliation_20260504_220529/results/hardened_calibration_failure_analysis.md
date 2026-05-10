# Failure Analysis

No failed, skipped, or missing runs are recorded in the manifest.

## CHIRP Non-Win Cells

_No rows_

## Cell-Level Safety Diagnosis

This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.

The hard all-cell safety threshold is not met because 0/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 0/5 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

### Cell Type Counts

| cell_type | cell_count |
| --- | --- |
| needs_manual_trace_review | 5 |

### Cell-Level Table

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| blackout_burst_loss | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| dense_heterogeneous | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| mixed_vehicle_sizes | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |
| recoverable_margin | 4 | nan | nan | nan | nan | nan | nan | insufficient_data | needs_manual_trace_review | Missing no_agent or CHIRP summary row. | Regenerate missing evidence before tuning. |

## Required Failure Categories

- Families where CHIRP does not win: see CHIRP Non-Win Cells.
- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.
- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.
- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.
- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.
- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.