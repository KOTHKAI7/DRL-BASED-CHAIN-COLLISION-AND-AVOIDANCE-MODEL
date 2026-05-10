# Failure Analysis

No failed, skipped, or missing runs are recorded in the manifest.

## CHIRP Non-Win Cells

_No rows_

## Cell-Level Safety Diagnosis

This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.

The hard all-cell safety threshold is not met because 3/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 1/1 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

### Cell Type Counts

| cell_type | cell_count |
| --- | --- |
| zero_zero_tie | 3 |
| chirp_win | 1 |
| needs_manual_trace_review | 1 |

### Cell-Level Table

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007943 | 0.005191 | -0.002751 | 0.023025 | 0.007254 | -0.015771 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.000000 | 0.000606 | 0.000606 | 0.000000 | 0.002043 | 0.002043 | tie | needs_manual_trace_review | The aggregate metrics are mixed or borderline and need seed-level trace inspection. | Review per-seed traces and classify before tuning. |
| dense_heterogeneous | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| mixed_vehicle_sizes | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |

## Required Failure Categories

- Families where CHIRP does not win: see CHIRP Non-Win Cells.
- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.
- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.
- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.
- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.
- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.