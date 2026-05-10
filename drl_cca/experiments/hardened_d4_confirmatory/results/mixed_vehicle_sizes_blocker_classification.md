# Mixed Vehicle Sizes Blocker Classification

This diagnostic reads existing trace evidence only. It does not tune CHIRP, alter shield behavior, change legality semantics, modify benchmark parameters, change thresholds, or run confirmatory evidence.

## Method Geometry Comparison

| method | vehicle_id | vehicle_type | leader_id | leader_vehicle_type | lane_id | first_finite_ttc | first_sub_1_ttc_time | first_near_collision_time | same_geometry_as_chirp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_agent | V1 | motorcycle | V0 | truck | 0 | 1.215 | 0.600 | 0.600 | yes |
| heuristic_aeb_ttc | V1 | motorcycle | V0 | truck | 0 | 1.215 | 0.600 | 0.600 | yes |
| chirp_safegraph_full | V1 | motorcycle | V0 | truck | 0 | 1.215 | 0.600 | 0.600 | yes |

## Shield Horizon Timing

| first_shield_time | first_shield_ttc | first_shield_gap | first_shield_relative_speed | first_near_collision_time | time_from_shield_to_near_collision | shield_horizon_classification |
| --- | --- | --- | --- | --- | --- | --- |
| 0.200 | 1.160 | 10.790 | 9.300 | 0.600 | 0.400 | benchmark_starts_too_tight |

## Geometry Tightness Review

| method | first_logged_time | first_logged_gap | first_logged_relative_speed | first_logged_ttc | time_from_first_logged_to_sub_1_ttc | time_from_first_logged_to_near_collision | starts_too_tight_flag | same_geometry_as_chirp |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| no_agent | 0.100 | 11.721 | 9.650 | 1.215 | 0.500 | 0.500 | yes | yes |
| heuristic_aeb_ttc | 0.100 | 11.721 | 9.650 | 1.215 | 0.500 | 0.500 | yes | yes |
| chirp_safegraph_full | 0.100 | 11.721 | 9.650 | 1.215 | 0.500 | 0.500 | yes | yes |

## Required Answers

1. Do no_agent, AEB, and CHIRP enter the same motorcycle-behind-truck geometry? `yes`.
2. Does the benchmark geometry start too tight? `yes`. First logged CHIRP TTC is `1.215`s and the first near-collision follows within `0.500`s.
3. Does the shield react too late relative to TTC/gap/relative speed? The shield first intervenes at `0.200`s with TTC `1.160`s, gap `10.790`m, and closing speed `9.300`m/s. This is short-horizon evidence, but AEB/no_agent share the same near-collision geometry, so the supported blocker is benchmark geometry rather than CHIRP-only shield timing.
4. Is there evidence of method exposure difference? `no`; all three traces expose the same V1 motorcycle behind V0 truck on lane 0.
5. Is there enough evidence to classify the blocker? `yes`; existing paired trace rows cover all three methods for seed 46.
6. Recommended next step: `benchmark geometry repair`. Do not run confirmatory in this cycle.
7. Should confirmatory remain blocked? `yes`.

## Final Classification

- final blocker classification: `benchmark_starts_too_tight`
- gate decision: `confirmatory remains blocked: benchmark geometry starts too tight`
- verdict: `SOTA-adjacent but benchmark-limited`