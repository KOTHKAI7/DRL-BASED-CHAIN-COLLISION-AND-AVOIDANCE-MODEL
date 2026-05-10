# Failure Analysis

No failed, skipped, or missing runs are recorded in the manifest.

## CHIRP Non-Win Cells

_No rows_

## Cell-Level Safety Diagnosis

This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.

The hard all-cell safety threshold is not met because 10/16 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 6/6 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

### Cell Type Counts

| cell_type | cell_count |
| --- | --- |
| zero_zero_tie | 10 |
| chirp_win | 6 |

### Cell-Level Table

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| aggressive_cut_in | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| blackout_burst_loss | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| blackout_burst_loss | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| brake_wave_platoon | 2 | 0.036673 | 0.000000 | -0.036673 | 0.074195 | 0.000063 | -0.074133 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| brake_wave_platoon | 3 | 0.036395 | 0.000417 | -0.035978 | 0.066798 | 0.001395 | -0.065404 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| dense_heterogeneous | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| dense_heterogeneous | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| forced_merge_workzone | 2 | 0.023323 | 0.000000 | -0.023323 | 0.058610 | 0.000154 | -0.058456 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| forced_merge_workzone | 3 | 0.023254 | 0.000000 | -0.023254 | 0.053677 | 0.000000 | -0.053677 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| mixed_vehicle_sizes | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| mixed_vehicle_sizes | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| recoverable_margin | 2 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| recoverable_margin | 3 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |
| stale_message | 2 | 0.013488 | 0.000000 | -0.013488 | 0.029886 | 0.000000 | -0.029886 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| stale_message | 3 | 0.013488 | 0.000381 | -0.013107 | 0.029886 | 0.001143 | -0.028744 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |

## Required Failure Categories

- Families where CHIRP does not win: see CHIRP Non-Win Cells.
- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.
- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.
- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.
- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.
- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.