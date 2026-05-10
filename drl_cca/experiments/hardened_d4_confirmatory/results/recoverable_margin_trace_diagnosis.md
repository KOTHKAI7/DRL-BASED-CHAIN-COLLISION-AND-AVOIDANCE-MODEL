# Recoverable Margin Trace Diagnosis

Diagnostic-only artifact. It changes no scenario parameters, CHIRP code, metric definitions, thresholds, or confirmatory manifest rows.

- Generated: 2026-05-04T23:59:30+05:30
- Family: `recoverable_margin`
- Difficulty / label: `4` / `hard_discriminative`
- Methods: no_agent, heuristic_aeb_ttc, chirp_safegraph_full, chirp_safegraph_no_shield
- Seeds: 45, 46, 47
- Classification: `shield_geometry_interaction`
- Rationale: CHIRP-only primary events reproduce while no_agent/AEB stay above 2s TTC; CHIRP event rows show raw/post-shield divergence.

## Trace Summary

| method | seed | min TTC | first sub-2s | first sub-1s | primary events | primary time | primary vehicle | leader | gap | rel speed | raw action | post-shield action | route log clean |
| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- |
| no_agent | 45 | 2.42535 |  |  | 0 |  |  | V0 | 37.15772624309011 | 15.32055274213337 | `accel=3;lateral=0;comm=0` | `accel=1;lateral=0;comm=0` | True |
| no_agent | 46 | 3.93787 |  |  | 0 |  |  | V0 | 51.212861703025965 | 13.005221582531846 | `accel=3;lateral=0;comm=0` | `accel=3;lateral=0;comm=0` | True |
| no_agent | 47 | 2.23878 |  |  | 0 |  |  | V0 | 37.692333472813516 | 16.836093298665872 | `accel=3;lateral=0;comm=0` | `accel=3;lateral=0;comm=0` | True |
| heuristic_aeb_ttc | 45 | 2.42535 |  |  | 0 |  |  | V0 | 37.15772624309011 | 15.32055274213337 | `accel=1;lateral=0;comm=1` | `accel=1;lateral=0;comm=0` | True |
| heuristic_aeb_ttc | 46 | 3.93937 |  |  | 0 |  |  | V0 | 51.52719043017237 | 13.080061755661914 | `accel=2;lateral=0;comm=0` | `accel=2;lateral=0;comm=0` | True |
| heuristic_aeb_ttc | 47 | 2.23873 |  |  | 0 |  |  | V0 | 37.69148388189842 | 16.836093298665872 | `accel=3;lateral=0;comm=0` | `accel=3;lateral=0;comm=0` | True |
| chirp_safegraph_full | 45 | 0.837373 | 1.6 | 2.0 | 2 | 2.0 | V1 | V0 | 15.54359685572149 | 16.882081362057754 | `accel=2;lateral=0;comm=1` | `accel=0;lateral=0;comm=0` | True |
| chirp_safegraph_full | 46 | 4.1624 |  |  | 0 |  |  | V0 | 56.71214587508507 | 13.62485454482871 | `accel=3;lateral=1;comm=0` | `accel=3;lateral=0;comm=0` | True |
| chirp_safegraph_full | 47 | 0.931665 | 1.3 | 1.5 | 1 | 1.5 | V1 | V0 | 17.291577929362347 | 18.5598703458083 | `accel=3;lateral=1;comm=1` | `accel=0;lateral=0;comm=0` | True |
| chirp_safegraph_no_shield | 45 | 1.05692 | 1.6 |  | 0 |  |  | V0 | 18.90001312813297 | 17.882081362057757 | `accel=3;lateral=1;comm=1` | `accel=3;lateral=0;comm=0` | True |
| chirp_safegraph_no_shield | 46 | 4.1624 |  |  | 0 |  |  | V0 | 56.71214587508507 | 13.62485454482871 | `accel=3;lateral=1;comm=0` | `accel=3;lateral=0;comm=0` | True |
| chirp_safegraph_no_shield | 47 | 0.903552 | 1.3 | 1.5 | 1 | 1.5 | V1 | V0 | 17.22157792936241 | 19.0598703458083 | `accel=3;lateral=1;comm=1` | `accel=3;lateral=0;comm=0` | True |

## Repair Decision Guidance

- A benchmark repair is justified only if the trace shows a method-invariant recoverable-margin mechanism that makes `no_agent` approach or cross the primary-safety boundary without uniquely trapping CHIRP.
- A CHIRP-only primary event with shield/raw action divergence remains a shield/geometry interaction until a repaired benchmark first proves no-agent discriminativeness.
- If `no_agent` and AEB stay above the TTC boundary across seeds, the immediate cause of zero-zero is insufficient benchmark pressure, not CHIRP weakness.
