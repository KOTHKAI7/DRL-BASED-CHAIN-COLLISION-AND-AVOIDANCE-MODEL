# Blackout Burst Loss Seed-Level Trace Review

Diagnostic-only review of frozen hardened confirmatory artifacts plus existing trace-window artifacts. No confirmatory run or broad matrix was executed.

## Answers

1. Is the CHIRP-only signal reproducible across seeds or isolated? It is not fully reproducible. `chirp_safegraph_full` has primary-safety signal on seeds 45 and 46, but seed 47 is zero. `chirp_safegraph_no_shield` also has signal on seeds 45 and 46, so the pattern is not isolated to the shielded CHIRP method.
2. Does it occur during blackout/brake overlap? Exact confirmatory event times are not logged. Existing trace windows show brake/blackout overlap for no_agent, heuristic_aeb_ttc, and chirp_safegraph_full near min-TTC windows, but those windows did not log a primary event.
3. Is it related to communication, shield timing, geometry, or insufficient trace evidence? The best supported classification is `trace-insufficient borderline cell`: communication is relevant because missed critical communication is high and useful communication is zero, but no-shield recurrence means the signal is not shield-only.
4. Is this a true CHIRP weakness, a benchmark artifact, or a trace-insufficient borderline cell? It is a trace-insufficient borderline cell. The evidence does not justify a true CHIRP-weakness claim or benchmark repair without seed-level event timing.
5. Should blackout_burst_loss be repaired, held, or traced further? Trace further before repair.

## Primary Event Seeds

- `no_agent`: none
- `heuristic_aeb_ttc`: none
- `chirp_safegraph_full`: 45,46
- `chirp_safegraph_no_shield`: 45,46

## Classification

- classification: `trace_insufficient_borderline_cell`
- recommended action: `collect_seed_level_event_timing_trace_before_repair`
- verdict: `benchmark-limited evidence package`
