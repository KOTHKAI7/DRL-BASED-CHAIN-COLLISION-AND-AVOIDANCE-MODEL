# Shield Lateral Recovery Exception Diff v5

Phase 1 shield-only patch for the diagnosed `shield_lateral_recovery_not_evaluated` residual recoverable_margin event.

## Changed Files

- `safety/safety_shield.py`
- `envs/sumo_env.py`
- `tests/test_recoverable_margin_shield_projection_diagnostic.py`

## Dirty Worktree Caveat

The repository was already dirty before this patch cycle. `envs/sumo_env.py` and multiple other tracked files are modified relative to git, and several project files are untracked. This artifact reports the Phase 1 patch scope in the current accepted working tree; it does not claim a clean repository baseline.

## Shield Patch Summary

- Added a narrow `lateral_recovery_preserved_under_same_lane_emergency` branch inside `SafetyShield.apply`.
- The branch applies only under same-lane emergency TTC when a nonzero lateral action has already survived legality and the proposed lateral equals the legality-applied lateral.
- The branch requires target-lane front/rear TTC, front/rear gap, and target-rear relative speed fields to be present and valid.
- The branch requires target-lane front/rear TTC to be safe or infinite, target gaps above configured safe minima, target rear vehicle not closing dangerously, and target-lane TTC safer than same-lane emergency TTC.
- If all conditions hold, the shield preserves the proposed/ranked longitudinal acceleration and lateral recovery action.
- If any condition is missing or unsafe, the shield preserves conservative behavior.

## Reason Codes Added or Verified

- `same_lane_emergency_ttc`
- `target_lane_ttc_block`
- `lateral_recovery_preserved_under_same_lane_emergency`
- `missing_target_lane_safety_fields`
- `unsafe_target_front_gap`
- `unsafe_target_rear_gap`
- `unsafe_target_rear_closing_speed`

## Shield Input Plumbing

`envs/sumo_env.py` now passes already-computed legality target gaps and observed target-lane rear relative speed into `SafetyShield.apply`. This is shield input plumbing only. It does not change benchmark parameters, primary metric definitions, metric thresholds, baselines, ranker config/scoring/activation, legality decisions, or aggregation logic.

## Explicit Non-Changes

- Benchmark parameters: unchanged.
- Primary metric definitions: unchanged.
- Metric thresholds: unchanged.
- Aggregation logic: unchanged.
- Baselines: unchanged.
- Ranker config, scoring, and activation: unchanged.
- Legality behavior: unchanged.

