# Recoverable Margin Trace After Shield Exception v5

Fresh targeted recoverable_margin trace after the shield lateral-recovery exception patch. Prior trace artifacts were preserved; this review aliases the raw script output into the requested v5 artifact name.

## Scope

- Family: `recoverable_margin`
- Difficulty: `4` / `hard_discriminative`
- Methods: `no_agent`, `heuristic_aeb_ttc`, `chirp_safegraph_full`, `chirp_safegraph_no_shield`, `chirp_safegraph_no_ranker`
- Seeds: `45`, `46`, `47`
- Run completion: `15/15` succeeded
- Route/build/TraCI scan clean: `True`

## Primary Event Summary

| method | rows | primary | collision | near | ranker activation rate | shield exception firings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| no_agent | 3000 | 0 | 0 | 0 | 0 | 0 |
| heuristic_aeb_ttc | 3000 | 0 | 0 | 0 | 0 | 0 |
| chirp_safegraph_full | 3480 | 0 | 0 | 0 | 0.000862068965517 | 4 |
| chirp_safegraph_no_shield | 3480 | 0 | 0 | 0 | 0.000862068965517 | 0 |
| chirp_safegraph_no_ranker | 2505 | 4 | 1 | 3 | 0 | 2 |

## Gate Evaluation

- CHIRP full residual event removed: `True` (`1 -> 0` versus fresh residual trace).
- CHIRP full improves versus no-ranker: `True` (`0` primary events versus `4`).
- No-shield remains meaningful: `True` (`0` primary events and no-shield comparator retained).
- No new catastrophic CHIRP full losses: `True`.
- Shield exception unsafe firings: `0`.
- Shield exception needs-review firings: `0`.
- no_agent and AEB remain zero-zero and non-discriminative in recoverable_margin; this is reported honestly and still blocks any 5/5 claim.

## Decision

Phase 2 targeted trace gate: PASS. Proceed to Phase 3 calibration on the existing benchmark only.

Confirmatory was not run. No 5/5 claim is made.
