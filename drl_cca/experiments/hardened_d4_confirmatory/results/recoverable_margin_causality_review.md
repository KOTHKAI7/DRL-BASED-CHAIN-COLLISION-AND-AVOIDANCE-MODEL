# Recoverable Margin Causality Review

Diagnostic-only artifact. No CHIRP tuning, shield changes, legality changes, metric changes, threshold changes, benchmark parameter changes, calibration, smoke, or confirmatory reruns were performed.

## Method

- Scoring method: `deterministic_local_kinematic_rollout_from_logged_same_lane_state` for same-lane actions.
- Simulator state cloning was not available from the completed trace.
- Target-lane counterfactuals require position/neighbor fields not present in the completed trace, so lane-escape causality is marked insufficient rather than inferred.

## Event Findings

| method | seed | event time | vehicle | raw action | post-shield action | safe action available | best candidate | classification |
| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |
| chirp_safegraph_full | 45 | 2 | V1 | `accel=2;lateral=0;comm=1` | `accel=0;lateral=0;comm=0` | False | post_shield_action | insufficient_counterfactual_evidence |
| chirp_safegraph_full | 45 | 2.1 | V1 | `accel=2;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | post_shield_action | insufficient_counterfactual_evidence |
| chirp_safegraph_full | 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | False | post_shield_action | insufficient_counterfactual_evidence |
| chirp_safegraph_no_shield | 47 | 1.5 | V1 | `accel=3;lateral=1;comm=1` | `accel=3;lateral=0;comm=0` | False | hard_brake_lane_keep | insufficient_counterfactual_evidence |

## Required Questions

1. Did a safe legal action exist at the CHIRP event states?

   Same-lane scoring found 0 event rows with a safe legal action. Because target-lane context is absent, this cannot rule out a legal lateral recovery action.

2. Was the raw CHIRP action worse than available alternatives?

   Raw CHIRP scored below the best logged-action candidate in 4/4 event rows, but this remains same-lane evidence only.

3. Did the shield projection improve, preserve, or worsen recoverability?

   Post-shield scoring was worse than raw scoring in 0/4 event rows. The logged shield generally hard-braked, but missing pre-action and target-lane context prevents a full shield causality claim.

4. Was geometry already unrecoverable?

   The logged event rows are already at or below the primary near-collision/collision boundary. Same-lane longitudinal actions therefore do not establish recovery. Lateral geometry remains unscored.

5. Did no_agent/AEB enter comparable geometry?

   No. no_agent min TTC is 2.23878 and AEB min TTC is 2.23873, so neither enters the comparable sub-2s boundary in the completed trace.

6. Is this a policy issue, shield projection issue, benchmark issue, method-exposure issue, or insufficient-evidence issue?

   Classification: `insufficient_counterfactual_evidence`. The trace supports shield/geometry concern but lacks enough state to separate policy, shield projection, and lateral escape causality.

7. Should the next cycle be recovery-aware shield diagnostic, policy objective refinement, benchmark repair, more trace logging, or keep recoverable_margin as limitation?

   Recommended next action: `more trace evidence`. recoverable_margin remains outside the 4/4 bounded claim.

## Final Gate Decision

bounded 4/4 SOTA remains: recoverable_margin needs more trace evidence
