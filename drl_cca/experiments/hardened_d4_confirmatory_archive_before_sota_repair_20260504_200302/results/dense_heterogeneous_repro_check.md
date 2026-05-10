# Dense Heterogeneous Smoke-vs-Trace Reproducibility Check

This check compares existing smoke and trace artifacts only. It does not rerun SUMO, change scenario parameters, tune CHIRP, or alter metrics.

## Required Answers

1. Did smoke and trace use the same seed, route schedule, and cohort schedule?

The manifest seed matches, but the route/cohort schedule coverage does not. Episode budget match: `no`; schedule match: `no`.

2. Did trace mode alter episode budget, warmup, controlled-agent count, or exposure?

Trace mode used one episode while smoke used ten. Evaluation and risk cohort counts match at the summary level, but spawn/inserted averages and episode coverage differ.

3. Was the smoke CHIRP loss likely reproducible?

Not from the refreshed trace artifact. The trace samples only the first smoke episode, while the smoke loss is an aggregate over ten episodes.

4. Is this a benchmark exposure issue, trace-mode mismatch, or stochastic one-off?

The supported classification is trace-mode schedule mismatch / exposure coverage mismatch. There is no evidence that dense difficulty-4 parameters changed.

5. What must be fixed before confirmatory can be considered?

Run paired smoke and trace with identical episode budget and route/cohort schedule for dense_heterogeneous, or generate trace windows for the exact smoke episodes that produced primary events.

## Comparison Table

| field | smoke_value | trace_value | match | likely_impact | notes |
| --- | --- | --- | --- | --- | --- |
| run_id | hardened_smoke__gauntlet__dense_heterogeneous__d4__hard_discriminative__chirp_safegraph_full__realistic__seed_45 | hardened_trace__gauntlet__dense_heterogeneous__d4__hard_discriminative__chirp_safegraph_full__realistic__seed_45 | no | identity check | Must match for comparable interpretation. |
| seed | 45 | 45 | yes | identity check | Must match for comparable interpretation. |
| scenario family | dense_heterogeneous | dense_heterogeneous | yes | identity check | Must match for comparable interpretation. |
| difficulty | 4 | 4 | yes | identity check | Must match for comparable interpretation. |
| gauntlet_label | hard_discriminative | hard_discriminative | yes | identity check | Must match for comparable interpretation. |
| method | chirp_safegraph_full | chirp_safegraph_full | yes | identity check | Must match for comparable interpretation. |
| config path | configs/chirp_safegraph_full.yaml | configs/chirp_safegraph_full.yaml | yes | identity check | Must match for comparable interpretation. |
| config_sha256 | 3c4f1fbf0574d5e584a323afb9d7a87cf826e81e78d98cf2cb1fbea8c7b860c5 | 3c4f1fbf0574d5e584a323afb9d7a87cf826e81e78d98cf2cb1fbea8c7b860c5 | yes | identity check | Must match for comparable interpretation. |
| metric_spec_sha256 | 9bf139582a45bff9dad58d81095bc73202db42292a1de268715cc1cc8f4f08b8 | 9bf139582a45bff9dad58d81095bc73202db42292a1de268715cc1cc8f4f08b8 | yes | identity check | Must match for comparable interpretation. |
| phase | hardened_smoke | hardened_trace | no | expected diagnostic difference | Smoke and trace are intentionally different evidence roles. |
| evidence_role | calibration | trace | no | expected diagnostic difference | Trace is not confirmatory evidence. |
| output path | C:\Users\Asus\OneDrive\Desktop\minor project\implementation\drl_cca\experiments\hardened_d4_confirmatory\runs\hardened_smoke\gauntlet\dense_heterogeneous\difficulty_4\chirp_safegraph_full\realistic\seed_45 | C:\Users\Asus\OneDrive\Desktop\minor project\implementation\drl_cca\experiments\hardened_d4_confirmatory\runs\hardened_trace\gauntlet\dense_heterogeneous\difficulty_4\chirp_safegraph_full\realistic\seed_45 | no | artifact isolation | Separate output paths preserve evidence isolation. |
| episode_budget | 10 | 1 | no | high | Trace covers only one episode while smoke aggregates the full smoke budget. |
| total_step_limit | 3000 | 3000 | yes | low if episode budget matched | The command-level max-step cap matches when both values are equal. |
| trace_mode_enabled | False | True | no | moderate | Trace mode changes logging and episode budget; it should not be treated as identical to smoke. |
| route file hash if available | not_logged | not_logged | unknown | unresolved | No direct route-file hash was present in the manifest. |
| scenario parameter hash if available | 3c4f1fbf0574d5e584a323afb9d7a87cf826e81e78d98cf2cb1fbea8c7b860c5 | 3c4f1fbf0574d5e584a323afb9d7a87cf826e81e78d98cf2cb1fbea8c7b860c5 | yes | low | Config hash matches, but route/cohort episode coverage still differs. |
| episode_count | 10 | 1 | no | high | Different episode counts change whether stochastic events are sampled. |
| episode_length | 58.6 | 153.0 | no | high | Different episode length distribution can explain different event exposure. |
| evaluation_cohort_count | 5.0 | 5.0 | yes | low | This should match for exposure fairness. |
| risk_exposed_vehicle_count | 5.0 | 5.0 | yes | low | This should match for exposure fairness. |
| spawn_success_count | 7.9 | 9.0 | no | moderate | Different averages imply the traced episode is not representative of the smoke aggregate. |
| valid_inserted_vehicle_count | 7.9 | 9.0 | no | moderate | Different averages imply the traced episode is not representative of the smoke aggregate. |
| controlled_agent_count | 5.0 | 5.0 | yes | low | Should be separated from evaluation exposure. |
| collision_rate | 0.0056726 | 0.0 | no | high | Primary smoke concern did not reproduce if trace value is zero. |
| near_collision_rate | 0.0019671999999999 | 0.0 | no | high | Primary smoke concern did not reproduce if trace value is zero. |
| route schedule | same base seed but 10 smoke episodes | same base seed but first trace episode only | no | high | train.py advances episode seeds by episode index, so one trace episode only samples the first smoke episode. |
| cohort schedule | aggregate over smoke episodes | single traced episode | no | high | Average cohort counts match, but the schedule coverage is not identical. |
| early stopping behavior | episode lengths include short collision/truncation episodes | single long no-primary-event trace episode | no | high | The trace did not cover smoke episodes where dense CHIRP events occurred. |
| family-specific difficulty-4 knobs | same config hash | same config hash | yes | low | No evidence that scenario parameters differed between smoke and trace. |
| whether trace mode uses same route/cohort schedule as smoke | 10-episode schedule | 1-episode schedule | no | high | The trace is comparable to smoke episode 1 only, not the aggregate smoke row. |