# Dense Heterogeneous Ranker Overactivation Audit

Diagnostic-only audit from ranker-cycle tiny smoke full-state traces. No benchmark, metric, threshold, shield, legality, or confirmatory behavior was modified by this audit.

## Scope

- Family: `dense_heterogeneous`
- Seed: `45`
- Methods: `chirp_safegraph_full`, `chirp_safegraph_no_shield`
- Nearby primary-event window: +/- 0.5s on the same vehicle
- Output CSV: `dense_heterogeneous_ranker_overactivation_audit.csv`

## Activation Counts

| method | trace rows | activations | activation rate | primary event rows |
| --- | ---: | ---: | ---: | ---: |
| chirp_safegraph_full | 2250 | 65 | 0.0288889 | 9 |
| chirp_safegraph_no_shield | 2250 | 65 | 0.0288889 | 9 |

## Classification Counts

| classification | count |
| --- | ---: |
| true_emergency_recovery | 94 |
| ttc_trigger_too_loose | 36 |

## Geometry Summary

- same_lane_ttc: min=1.29622, mean=1.80165, max=1.99791
- same_lane_relative_speed: min=7.53659, mean=11.2506, max=16.1776
- ranker_advantage: min=157.25, mean=337.167, max=1250.05

## Interpretation

Dense smoke overactivation is dominated by low-margin dense-traffic states that are not adjacent to primary events. The ranker is using the low same-lane TTC gate without a stricter emergency condition, so it can activate broadly in dense traffic.

## Recommended Narrow Fix

Keep the ranker enabled, but make activation emergency-only by requiring positive same-lane closing speed and a stricter low-margin condition before lateral recovery candidates can override the raw policy. Do not modify benchmark parameters, primary metrics, thresholds, shield behavior, legality behavior, or legacy baselines.
