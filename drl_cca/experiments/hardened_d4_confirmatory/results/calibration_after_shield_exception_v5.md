# Calibration After Shield Exception v5

Calibration on the existing hard_discriminative benchmark after the shield lateral-recovery exception patch. No benchmark repair was attempted in this phase.

## Scope

- Families: aggressive_cut_in, blackout_burst_loss, dense_heterogeneous, mixed_vehicle_sizes, recoverable_margin
- Methods: no_agent, chirp_safegraph_full, chirp_safegraph_no_shield, chirp_safegraph_no_ranker
- Seed: 45
- Episodes per run: 10
- Run completion: 20/20
- Route/build/TraCI scan clean: True

## No-Agent Signal

| family | no_agent collision | no_agent near | no_agent total | signal |
| --- | ---: | ---: | ---: | --- |
| aggressive_cut_in | 0.0074859 | 0.021958 | 0.0294439 | True |
| blackout_burst_loss | 0.0074615 | 0 | 0.0074615 | True |
| dense_heterogeneous | 0.006325 | 0 | 0.006325 | True |
| mixed_vehicle_sizes | 0.0197579 | 0 | 0.0197579 | True |
| recoverable_margin | 0 | 0 | 0 | False |

## CHIRP Full Safety Check

| family | CHIRP full collision | CHIRP full near | CHIRP full total | catastrophic |
| --- | ---: | ---: | ---: | --- |
| aggressive_cut_in | 0.0039711 | 0.0014583 | 0.0054294 | False |
| blackout_burst_loss | 0 | 0 | 0 | False |
| dense_heterogeneous | 0.006087 | 0 | 0.006087 | False |
| mixed_vehicle_sizes | 0.0035023 | 0 | 0.0035023 | False |
| recoverable_margin | 0 | 9.35e-05 | 9.35e-05 | False |

## Gate Evaluation

- Existing four no-agent signal families preserved: True
- recoverable_margin no_agent remains zero-zero: True
- No catastrophic CHIRP losses: True
- Fairness fields present: True
- Ranker activation gates pass: False
- Shield exception cross-family gate passes: True

## Decision

Phase 3 calibration gate: FAIL_STOP. Do not run smoke.

No benchmark repair, confirmatory, or 5/5 claim is made in this phase.
