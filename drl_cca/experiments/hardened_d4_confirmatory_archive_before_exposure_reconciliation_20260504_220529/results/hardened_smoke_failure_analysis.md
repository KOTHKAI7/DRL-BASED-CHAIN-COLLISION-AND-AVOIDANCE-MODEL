# Failure Analysis

No failed, skipped, or missing runs are recorded in the manifest.

## CHIRP Non-Win Cells

| comparison_scope | suite | family | difficulty | metric | candidate | baseline | outcome | candidate_mean | baseline_mean | relative_improvement | effect_size | ci_direction_supported | candidate_seed_values | baseline_seed_values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_planned | gauntlet | dense_heterogeneous | 4 | collision_rate | chirp_safegraph_full | no_agent | loss | 0.005673 | 0.004482 | -0.265753 | -1191000000.000000 | False | 0.005673 | 0.004482 |
| primary_planned | gauntlet | dense_heterogeneous | 4 | near_collision_rate | chirp_safegraph_full | no_agent | loss | 0.001967 | 0.000000 | -inf | -1967200000.000000 | False | 0.001967 | 0.000000 |
| primary_planned | gauntlet | dense_heterogeneous | 4 | near_collision_rate | chirp_safegraph_full | heuristic_aeb_ttc | loss | 0.001967 | 0.000000 | -inf | -1967200000.000000 | False | 0.001967 | 0.000000 |
| primary_planned | gauntlet | mixed_vehicle_sizes | 4 | collision_rate | chirp_safegraph_full | no_agent | loss | 0.003333 | 0.002500 | -0.333360 | -833400000.000000 | False | 0.003333 | 0.002500 |
| primary_planned | gauntlet | mixed_vehicle_sizes | 4 | near_collision_rate | chirp_safegraph_full | no_agent | loss | 0.025912 | 0.022645 | -0.144263 | -3266800000.000000 | False | 0.025912 | 0.022645 |

## Cell-Level Safety Diagnosis

This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.

The hard all-cell safety threshold is not met because 1/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 1/3 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

### Cell Type Counts

| cell_type | cell_count |
| --- | --- |
| true_chirp_loss | 2 |
| chirp_win | 1 |
| secondary_metric_win | 1 |
| zero_zero_tie | 1 |

### Cell-Level Table

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007486 | 0.003250 | -0.004236 | 0.021958 | 0.005517 | -0.016441 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | chirp_secondary | secondary_metric_win | Primary collision metrics are zero for both methods, but CHIRP improves a secondary safety/shield metric. Improved secondary metrics: shield_save_rate. | Report as metric-mismatch evidence; do not count as a primary safety win. |
| dense_heterogeneous | 4 | 0.004482 | 0.005673 | 0.001191 | 0.000000 | 0.001967 | 0.001967 | no_agent | true_chirp_loss | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |
| mixed_vehicle_sizes | 4 | 0.002500 | 0.003333 | 0.000833 | 0.022645 | 0.025912 | 0.003267 | no_agent | true_chirp_loss | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |
| recoverable_margin | 4 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | 0.000000 | tie | zero_zero_tie | Both no_agent and CHIRP have zero collision and near-collision; the cell is non-discriminative for primary safety. | Do not tune CHIRP from this cell; mark benchmark discriminativeness limitation. |

## Required Failure Categories

- Families where CHIRP does not win: see CHIRP Non-Win Cells.
- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.
- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.
- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.
- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.
- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.