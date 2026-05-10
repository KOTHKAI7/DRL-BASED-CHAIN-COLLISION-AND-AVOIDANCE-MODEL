# CHIRP-SafeGraph SOTA Evidence Package

This evidence package is suite-aware. Legacy standard-only artifacts are historical diagnostics and are not sufficient for SOTA claims.

## Pre-Unlock Validation

Run these before creating `experiments/m4_full_unlock.json`:

```bash
python -m compileall agents envs models safety scenarios scripts utils train.py verify_configs.py
python -m pytest tests -q
python verify_configs.py
python scripts/verify_m4_pilot_gate.py --json
```

Create the unlock file only through:

```bash
python scripts/verify_m4_pilot_gate.py --write-unlock
```

## Staged Execution

```bash
python scripts/run_experiment_matrix.py --phase full --suite gauntlet --stage stage_a
python scripts/aggregate_and_plot_results.py --phase full
python scripts/run_experiment_matrix.py --phase full --suite gauntlet --stage stage_b
python scripts/run_experiment_matrix.py --phase full --suite standard --stage stage_c
python scripts/run_experiment_matrix.py --phase full --suite gauntlet --stage stage_d
python scripts/aggregate_and_plot_results.py --phase full
```

Stage A is priority gauntlet. Stage B is full gauntlet. Stage C is standard. Stage D is priority-family CHIRP ablations. Stage E should be used only if Stage D shows interpretable differences worth expanding.

## Anti-Overclaim Rules

- Standard and gauntlet evidence must remain separate.
- Failed, skipped, or missing runs remain visible in the manifest and reports.
- If any refinement follows result inspection, affected runs become diagnostic only.
- Final post-refinement claims require fresh confirmatory evidence, preferably seeds `45,46,47`.
- The verdict must be exactly one of `SOTA-grade evidence achieved`, `SOTA-adjacent but incomplete`, or `still pilot-level only`.

## Final Bundle

The aggregation script writes the required bundle under `experiments/`:

- `manifest.csv`
- `results/run_status_summary.csv`
- `results/standard_summary.csv`
- `results/gauntlet_summary.csv`
- `results/ablation_summary.csv`
- `results/statistics_summary.csv`
- `results/fairness_audit.csv`
- `results/hazard_predictor_eval.csv`
- `failure_analysis.md`
- `SOTA_READINESS_REPORT.md`
- `plots/`
- `exact_commands.sh`
