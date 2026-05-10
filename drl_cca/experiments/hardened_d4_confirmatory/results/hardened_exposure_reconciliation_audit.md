# Hardened Exposure-Fairness Reconciliation Audit

Scope: dense_heterogeneous and mixed_vehicle_sizes only.

Root cause: the pre-reconciliation confirmatory table mixed repaired baseline rows with stale CHIRP/no-shield confirmatory artifacts from before the latest benchmark repair.

Action taken: archived the mixed table, reran only stale affected confirmatory cells, then regenerated aggregation.

Result: post-rerun evaluation, risk-exposed, spawn-success, and valid-inserted deltas are all zero for the affected family/seed cells.

Confirmatory metrics do not persist per-event vehicle IDs, so exact event identity is not available post hoc from the confirmatory CSVs. Primary-safety rates are still computed over the method's controlled/evaluation cohort, and the post-rerun cohort and realized insertion counts are method-invariant.

## Family Rollup

| family | pre_gate_failed | post_gate_passed | post_spawn_deltas | post_valid_deltas | classification |
| --- | --- | --- | --- | --- | --- |
| dense_heterogeneous | True | True | 0.0 | 0.0 | reconciled_by_targeted_rerun |
| mixed_vehicle_sizes | True | True | 0.0 | 0.0 | reconciled_by_targeted_rerun |

## Method Rows

| family | seed | method | pre_spawn_success_count | post_spawn_success_count | pre_family_seed_spawn_delta | post_family_seed_spawn_delta | post_evaluation_cohort_count | post_risk_exposed_vehicle_count | primary_safety_total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense_heterogeneous | 45 | no_agent | 7.0 | 7.0 | 2.466666666666667 | 0.0 | 5.0 | 5.0 | 0.004769033333 |
| dense_heterogeneous | 45 | chirp_safegraph_full | 9.466666666666667 | 7.0 | 2.466666666666667 | 0.0 | 5.0 | 5.0 | 0.001333400000 |
| dense_heterogeneous | 45 | chirp_safegraph_no_shield | 9.466666666666667 | 7.0 | 2.466666666666667 | 0.0 | 5.0 | 5.0 | 0.002500000000 |
| dense_heterogeneous | 45 | safe_mappo_full | 7.0 | 7.0 | 2.466666666666667 | 0.0 | 5.0 | 5.0 | 0.002539800000 |
| dense_heterogeneous | 46 | no_agent | 7.033333333333333 | 7.033333333333333 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.004998933333 |
| dense_heterogeneous | 46 | chirp_safegraph_full | 9.466666666666667 | 7.033333333333333 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.002669800000 |
| dense_heterogeneous | 46 | chirp_safegraph_no_shield | 9.466666666666667 | 7.033333333333333 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.002555800000 |
| dense_heterogeneous | 46 | safe_mappo_full | 7.033333333333333 | 7.033333333333333 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.002444600000 |
| dense_heterogeneous | 47 | no_agent | 6.966666666666667 | 6.966666666666667 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.004950866667 |
| dense_heterogeneous | 47 | chirp_safegraph_full | 9.4 | 6.966666666666667 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.003873800000 |
| dense_heterogeneous | 47 | chirp_safegraph_no_shield | 9.4 | 6.966666666666667 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.003957200000 |
| dense_heterogeneous | 47 | safe_mappo_full | 6.966666666666667 | 6.966666666666667 | 2.4333333333333336 | 0.0 | 5.0 | 5.0 | 0.002583400000 |
| mixed_vehicle_sizes | 45 | no_agent | 6.0 | 6.0 | 2.5 | 0.0 | 5.0 | 5.0 | 0.020666500000 |
| mixed_vehicle_sizes | 45 | chirp_safegraph_full | 8.5 | 6.0 | 2.5 | 0.0 | 5.0 | 5.0 | 0.007257800000 |
| mixed_vehicle_sizes | 45 | chirp_safegraph_no_shield | 8.5 | 6.0 | 2.5 | 0.0 | 5.0 | 5.0 | 0.004969800000 |
| mixed_vehicle_sizes | 45 | safe_mappo_full | 6.0 | 6.0 | 2.5 | 0.0 | 5.0 | 5.0 | 0.001142800000 |
| mixed_vehicle_sizes | 46 | no_agent | 6.0 | 6.0 | 2.5666666666666664 | 0.0 | 5.0 | 5.0 | 0.020666500000 |
| mixed_vehicle_sizes | 46 | chirp_safegraph_full | 8.566666666666666 | 6.0 | 2.5666666666666664 | 0.0 | 5.0 | 5.0 | 0.000000000000 |
| mixed_vehicle_sizes | 46 | chirp_safegraph_no_shield | 8.566666666666666 | 6.0 | 2.5666666666666664 | 0.0 | 5.0 | 5.0 | 0.015235000000 |
| mixed_vehicle_sizes | 46 | safe_mappo_full | 8.566666666666666 | 6.0 | 2.5666666666666664 | 0.0 | 5.0 | 5.0 | 0.004969800000 |
| mixed_vehicle_sizes | 47 | no_agent | 6.0 | 6.0 | 2.7666666666666675 | 0.0 | 5.0 | 5.0 | 0.020068233333 |
| mixed_vehicle_sizes | 47 | chirp_safegraph_full | 8.766666666666667 | 6.0 | 2.7666666666666675 | 0.0 | 5.0 | 5.0 | 0.008699600000 |
| mixed_vehicle_sizes | 47 | chirp_safegraph_no_shield | 8.766666666666667 | 6.0 | 2.7666666666666675 | 0.0 | 5.0 | 5.0 | 0.000000000000 |
| mixed_vehicle_sizes | 47 | safe_mappo_full | 8.766666666666667 | 6.0 | 2.7666666666666675 | 0.0 | 5.0 | 5.0 | 0.009790400000 |
