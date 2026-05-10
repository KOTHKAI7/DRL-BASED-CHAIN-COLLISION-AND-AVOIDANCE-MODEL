# Dense Heterogeneous Paired Trace Reproducibility Check

This artifact compares the original dense_heterogeneous smoke episode signal against a paired 10-episode trace schedule. It is diagnostic only and is not confirmatory evidence.

## Key Result

- episode budget match: `yes`
- primary-event episode match: `yes`
- smoke event episodes: `2;4;7;8;9;10`
- paired trace event episodes: `2;4;7;8;9;10`
- missing smoke event episodes in trace: ``

## Interpretation

The paired trace resolves the previous smoke-vs-trace mismatch: the earlier trace missed the smoke aggregate event because it traced only episode 1. With the same 10-episode budget, the paired trace reproduces the exact primary-event episodes.

## Comparison Table

| field | smoke_value | paired_trace_value | match | likely_impact | notes |
| --- | --- | --- | --- | --- | --- |
| episode_budget | 10 | 10 | yes | high | Paired trace must cover the same 10-episode schedule as smoke. |
| primary_event_episodes | 2;4;7;8;9;10 | 2;4;7;8;9;10 | yes | high | This directly checks whether trace reproduced the exact smoke primary-event episodes. |
| missing_smoke_event_episodes_in_trace | nan | nan | yes | high | Non-empty values mean paired trace still did not capture the smoke events. |
| extra_trace_event_episodes | nan | nan | yes | moderate | Extra trace events imply trace mode or stochastic replay differs from smoke. |
| episode_1_primary_signal | collision=0;near=0 | primary_events=0;collision_events=0;near_events=0;min_ttc=830.437 | yes | high | Episode-level paired trace reproduction check. |
| episode_2_primary_signal | collision=0.00339;near=0.016949 | primary_events=6;collision_events=1;near_events=5;min_ttc=0.350492 | yes | high | Episode-level paired trace reproduction check. |
| episode_3_primary_signal | collision=0;near=0 | primary_events=0;collision_events=0;near_events=0;min_ttc=2.46143 | yes | high | Episode-level paired trace reproduction check. |
| episode_4_primary_signal | collision=0.007407;near=0 | primary_events=1;collision_events=1;near_events=0;min_ttc=1.885 | yes | high | Episode-level paired trace reproduction check. |
| episode_5_primary_signal | collision=0;near=0 | primary_events=0;collision_events=0;near_events=0;min_ttc=31.9165 | yes | high | Episode-level paired trace reproduction check. |
| episode_6_primary_signal | collision=0;near=0 | primary_events=0;collision_events=0;near_events=0;min_ttc=8.68488 | yes | high | Episode-level paired trace reproduction check. |
| episode_7_primary_signal | collision=0.007692;near=0 | primary_events=1;collision_events=1;near_events=0;min_ttc=1.60942 | yes | high | Episode-level paired trace reproduction check. |
| episode_8_primary_signal | collision=0.008696;near=0 | primary_events=1;collision_events=1;near_events=0;min_ttc=1.49344 | yes | high | Episode-level paired trace reproduction check. |
| episode_9_primary_signal | collision=0.008696;near=0 | primary_events=1;collision_events=1;near_events=0;min_ttc=1.94598 | yes | high | Episode-level paired trace reproduction check. |
| episode_10_primary_signal | collision=0.003279;near=0.009836 | primary_events=4;collision_events=1;near_events=3;min_ttc=0.519434 | yes | high | Episode-level paired trace reproduction check. |