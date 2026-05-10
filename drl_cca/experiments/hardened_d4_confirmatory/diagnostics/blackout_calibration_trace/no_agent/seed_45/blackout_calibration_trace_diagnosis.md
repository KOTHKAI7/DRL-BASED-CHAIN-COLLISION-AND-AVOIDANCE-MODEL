# Blackout Calibration Trace Diagnosis

Scope: blackout_burst_loss, difficulty 4 hard_discriminative, no_agent only, seed 45, 10 traced evaluation episodes. Diagnostic only; no CHIRP tuning, no shield/legality/metric change, no confirmatory run.

## Run Result

- status: succeeded
- route/build or TraCI errors: no/no
- min_ttc_range_s: 1.251161 to 1.368427
- initial_observed_gap_range_m: 29.598093 to 29.598093

## Mechanism Classification

Classification: repaired_blackout_dynamic_coupling_trace_improved.

Trace gate: pass

## Episode Summary

| episode_seed | blackout_start_step | blackout_end_step | brake_event_time_step | blackout_brake_overlap | min_ttc | min_ttc_time_s | min_ttc_vehicle | initial_lane | initial_leader | initial_observed_leader_gap_m | primary_or_ttc_violation_event | trace_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 46 | 15 | 40 | 22 | True | 1.270112 | 2.800 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 47 | 14 | 41 | 20 | True | 1.345146 | 2.800 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 48 | 17 | 51 | 14 | True | 1.368427 | 3.100 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 49 | 9 | 31 | 14 | True | 1.345545 | 2.200 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 50 | 17 | 38 | 20 | True | 1.291736 | 3.000 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 51 | 12 | 44 | 23 | True | 1.355754 | 2.500 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 52 | 17 | 47 | 18 | True | 1.314102 | 3.000 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 53 | 9 | 39 | 9 | True | 1.251161 | 2.100 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 54 | 13 | 37 | 12 | True | 1.358050 | 2.600 | V1 | 0 | V0 | 29.598093 | yes | yes |
| 55 | 13 | 33 | 21 | True | 1.287578 | 2.600 | V1 | 0 | V0 | 29.598093 | yes | yes |