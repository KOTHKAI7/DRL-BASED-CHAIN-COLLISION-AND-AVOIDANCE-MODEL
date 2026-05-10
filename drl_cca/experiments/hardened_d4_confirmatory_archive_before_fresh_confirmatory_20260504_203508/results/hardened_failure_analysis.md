# Failure Analysis

No failed, skipped, or missing runs are recorded in the manifest.

## CHIRP Non-Win Cells

| comparison_scope | suite | family | difficulty | metric | candidate | baseline | outcome | candidate_mean | baseline_mean | relative_improvement | effect_size | ci_direction_supported | candidate_seed_values | baseline_seed_values |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| primary_planned | gauntlet | recoverable_margin | 4 | collision_rate | chirp_safegraph_full | no_agent | loss | 0.000952 | 0.000000 | -inf | -952400000.000000 | False | 0.000952 | 0.000000 |
| primary_planned | gauntlet | recoverable_margin | 4 | near_collision_rate | chirp_safegraph_full | no_agent | loss | 0.000952 | 0.000000 | -inf | -952400000.000000 | False | 0.000952 | 0.000000 |
| primary_planned | gauntlet | recoverable_margin | 4 | collision_rate | chirp_safegraph_full | heuristic_aeb_ttc | loss | 0.000952 | 0.000000 | -inf | -952400000.000000 | False | 0.000952 | 0.000000 |
| primary_planned | gauntlet | recoverable_margin | 4 | near_collision_rate | chirp_safegraph_full | heuristic_aeb_ttc | loss | 0.000952 | 0.000000 | -inf | -952400000.000000 | False | 0.000952 | 0.000000 |

## Cell-Level Safety Diagnosis

This table classifies no_agent-vs-CHIRP gauntlet family/difficulty cells before any tuning or threshold changes.

The hard all-cell safety threshold is not met because 0/5 cells are zero-zero ties between no_agent and CHIRP. No true CHIRP loss cells are observed. CHIRP wins 3/4 discriminative primary-safety cells, but the gauntlet currently has insufficient primary-safety coverage across five scenario families.

### Cell Type Counts

| cell_type | cell_count |
| --- | --- |
| chirp_win | 3 |
| secondary_metric_win | 1 |
| needs_manual_trace_review | 1 |

### Cell-Level Table

| family | difficulty | no_agent_collision_rate | chirp_collision_rate | delta_collision_rate | no_agent_near_collision_rate | chirp_near_collision_rate | delta_near_collision_rate | winner | cell_type | likely_mechanism | next_action |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| aggressive_cut_in | 4 | 0.007486 | 0.002213 | -0.005273 | 0.021958 | 0.003347 | -0.018611 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| blackout_burst_loss | 4 | 0.007462 | 0.000000 | -0.007462 | 0.000000 | 0.000000 | 0.000000 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| dense_heterogeneous | 4 | 0.006325 | 0.006087 | -0.000238 | 0.000000 | 0.000000 | 0.000000 | chirp_secondary | secondary_metric_win | Collision/near-collision do not show a primary win, but secondary safety/shield metrics favor CHIRP. Improved secondary metrics: ttc_violation_rate, shield_save_rate. | Inspect whether the headline metric misses the controlled safety mechanism. |
| mixed_vehicle_sizes | 4 | 0.019758 | 0.005647 | -0.014111 | 0.000000 | 0.000000 | 0.000000 | chirp | chirp_win | CHIRP improves at least one primary safety metric against no_agent. | Retain as primary planned safety evidence; no tuning indicated for this cell. |
| recoverable_margin | 4 | 0.000000 | 0.000952 | 0.000952 | 0.000000 | 0.000952 | 0.000952 | no_agent | needs_manual_trace_review | CHIRP is worse on a primary safety metric; inspect seed traces before any refinement. | Run manual trace review for this family/difficulty before changing CHIRP. |

## Required Failure Categories

- Families where CHIRP does not win: see CHIRP Non-Win Cells.
- Seeds where CHIRP regresses: inspect `statistics_summary.csv` seed values.
- Useful communication remains zero: inspect `gauntlet_summary.csv` by family.
- High shield intervention without safety gain: inspect shield plots and `gauntlet_summary.csv`.
- Legality masks dominate behavior: inspect `fairness_audit.csv` and legality/shield plot.
- Runtime spikes: inspect runtime fields in standard and gauntlet summaries.