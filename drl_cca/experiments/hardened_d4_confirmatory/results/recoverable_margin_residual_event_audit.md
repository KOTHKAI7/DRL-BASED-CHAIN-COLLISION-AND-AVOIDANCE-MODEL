# Recoverable Margin Residual Event Audit

Phase 2 diagnostic-only audit from the fresh `recoverable_margin_residual_event_trace.csv` full-state trace. No benchmark, metric, threshold, shield, legality, baseline, or ranker behavior was changed by this audit.

## Trace Scope

- Family: `recoverable_margin`
- Difficulty: `4` / `hard_discriminative`
- Methods: `no_agent`, `heuristic_aeb_ttc`, `chirp_safegraph_full`, `chirp_safegraph_no_shield`, `chirp_safegraph_no_ranker`
- Seeds: `45`, `46`, `47`
- Run count: `15/15` succeeded
- Route/build/TraCI log scan: clean

## Primary Event Counts

| method | primary event rows |
| --- | ---: |
| no_agent | 0 |
| heuristic_aeb_ttc | 0 |
| chirp_safegraph_full | 1 |
| chirp_safegraph_no_shield | 0 |
| chirp_safegraph_no_ranker | 3 |

## Residual Classification

| classification | count |
| --- | ---: |
| shield_projection_blocked_recovery | 4 |

## Key Residual Finding

The only CHIRP full residual event is seed `45`, sim time `2.1`, vehicle `V1`. The ranker selected `legal_lane_change_right` and the ranked action was `accel=3;lateral=2;comm=1`, but the shield intervened with reason `same_lane_emergency_ttc` and projected the action to `accel=0;lateral=2;comm=0`. In the matched no-shield run, the vehicle completed the right-lane recovery by sim time `2.0` and had no primary event in the same window.

This audit classifies the residual CHIRP full event as `shield_projection_blocked_recovery`, not as a ranker scoring miss or benchmark-unrecoverable geometry.

## Stop Condition

Phase 2 stop condition reached: the residual CHIRP full event is caused by shield projection behavior. Per mission rules, do not silently patch shield or legality behavior. Stop and report before any Phase 3 policy/ranker changes.

## Trace Field Limitation

The trace records `post_shield_action`, legality mask flags, allowed actions, and block reasons, but it does not directly record a separate post-legality/pre-shield action. The audit uses `post_legality_action=not_recorded_in_trace` rather than inferring a hidden value.

## Artifacts

- `recoverable_margin_residual_event_audit.csv`
- `recoverable_margin_residual_event_audit.md`
- `recoverable_margin_candidate_score_dump.csv`
- `recoverable_margin_full_state_windows.csv`
