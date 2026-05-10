# Ranker Fix Freeze Review

Phase 1 freeze audit for the recovery-ranker emergency-only fix.

## Scope Finding

The accepted ranker tightening is scoped to the recovery-ranker TTC gate:

- `agents/chirp_safegraph_agent.py`: default `recovery_ranker.low_margin_ttc_trigger` is `1.8`.
- `configs/chirp_safegraph_full.yaml`: `recovery_ranker.low_margin_ttc_trigger: 1.8`.
- `configs/chirp_safegraph_no_shield.yaml`: `recovery_ranker.low_margin_ttc_trigger: 1.8`.
- `tests/test_recovery_aware_policy_objective.py`: regression coverage confirms no ranker activation at `same_ttc=1.9` and preserves emergency activation at the recoverable-margin trace pattern.

No Phase 1 edits were made to benchmark parameters, primary metric definitions, metric thresholds, shield behavior, legality behavior, or baseline comparator configs.

## Worktree Caveat

The repository is not a clean git worktree. Several core files, including `train.py` and `envs/sumo_env.py`, are already modified relative to git, and many project files are untracked. This freeze review therefore certifies the current accepted ranker fix scope and current verification results; it does not claim the whole worktree is clean relative to git.

## Verification Commands

| command | result |
| --- | --- |
| `python -m py_compile agents/chirp_safegraph_agent.py train.py envs/sumo_env.py scripts/run_recoverable_margin_recovery_refinement_trace.py` | PASS |
| `python verify_configs.py` | PASS, 18 config files validated |
| `python -m pytest tests/test_recovery_aware_policy_objective.py -q` | PASS, 20 passed |
| `python -m pytest tests/test_gauntlet.py tests/test_sota_evidence_infra.py tests/test_metric_integrity.py -q` | PASS, 77 passed |
| `python -m pytest -q` | BLOCKED by known root-level `test_dll_loading_order.py` environment probe before collection; no project tests ran |

## Ranker Activation Freeze Evidence

Latest accepted smoke artifact:

- `recoverable_margin_ranker_tight_smoke_summary.csv`

Activation gates in that artifact:

| family | method | activation rate | max activation rate | needs review |
| --- | --- | ---: | ---: | --- |
| aggressive_cut_in | chirp_safegraph_full | 0.002150537634408602 | 0.02 | False |
| aggressive_cut_in | chirp_safegraph_no_shield | 0.0033407572383073497 | 0.02 | False |
| blackout_burst_loss | chirp_safegraph_full | 0.00006946856547412296 | 0.02 | False |
| blackout_burst_loss | chirp_safegraph_no_shield | 0.00006946856547412296 | 0.02 | False |
| dense_heterogeneous | chirp_safegraph_full | 0.009312638580931265 | 0.02 | False |
| dense_heterogeneous | chirp_safegraph_no_shield | 0.009312638580931265 | 0.02 | False |
| mixed_vehicle_sizes | chirp_safegraph_full | 0.000736196319018405 | 0.02 | False |
| mixed_vehicle_sizes | chirp_safegraph_no_shield | 0.0015235457063711912 | 0.02 | False |
| recoverable_margin | chirp_safegraph_full | 0.0006057546693589097 | 0.02 | False |
| recoverable_margin | chirp_safegraph_no_shield | 0.00036815462494247585 | 0.02 | False |

No ranker activation regression above the configured max activation gate is present in the latest accepted smoke artifact.

## Gate Decision

Phase 1 gate: PASS with dirty-worktree caveat.

Proceeding to Phase 2 is allowed only under the same evidence-preservation rules: new artifacts must use new names and prior evidence must not be overwritten.
