# Report Patch: Final Results

This patch text is ready to paste into the project report. The DOCX itself was not modified in this evidence-lock pass.

## Updated Abstract Paragraph

The final hardened evidence package supports a bounded SOTA-grade evidence claim for CHIRP-SafeGraph on the exposure-fair hard-discriminative Safety Gauntlet subset. In fresh confirmatory evidence, all 120 planned rows succeeded, exposure fairness passed after reconciliation, no-agent produced primary-safety signal in four of five hardened families, and CHIRP won all four discriminative families with no catastrophic losses. Runtime remained practical and useful receiver-targeted communication appeared in multiple families. The claim remains bounded because recoverable_margin is still a non-discriminative zero-zero limitation, missed-critical communication remains future work, and the package does not establish production readiness or universal autonomous-driving SOTA.

## Updated Results Section

The hardened confirmatory run completed 120/120 planned rows. Exposure fairness passed for all 15 family/seed rows after reconciling stale dense_heterogeneous and mixed_vehicle_sizes artifacts. The primary-safety diagnosis found four discriminative families: aggressive_cut_in, blackout_burst_loss, dense_heterogeneous, and mixed_vehicle_sizes. CHIRP-SafeGraph reduced the combined collision_rate plus near_collision_rate in all four. recoverable_margin remained a zero-zero tie and is reported as a limitation rather than hidden. CHIRP's maximum p95 step latency was 21.74 ms, within the practical runtime envelope. useful_comm_rate was non-zero in aggressive_cut_in, dense_heterogeneous, and mixed_vehicle_sizes, while missed-critical communication remained high enough to prevent an optimal-communication claim.

## Updated Limitations Section

The final claim is limited to the exposure-fair hard-discriminative Safety Gauntlet subset. recoverable_margin remains non-discriminative because both no_agent and CHIRP have zero collision_rate and zero near_collision_rate in that family. Communication evidence is useful but not optimal: useful receiver-targeted communication appears in multiple families, but missed-critical communication remains a future-work limitation. The evidence is simulation-based and does not validate real-world deployment, statutory certification, production ECU integration, or universal autonomous-driving SOTA.

## Updated Conclusion

CHIRP-SafeGraph now has a reviewer-auditable bounded evidence package. It achieves SOTA-grade evidence on the exposure-fair hard-discriminative Safety Gauntlet subset by winning 4/4 discriminative primary-safety families, avoiding catastrophic losses, preserving runtime practicality, and showing useful receiver-targeted communication in multiple families. The project should not claim 5/5 all-family dominance or optimal V2X communication until recoverable_margin becomes discriminative and missed-critical communication improves under unchanged metric semantics.

## Updated Contribution List

- CHIRP-SafeGraph: a communicative hazard-intent risk predictor with Safe Graph MARL for connected-car chain collision avoidance.
- An exposure-fair hard-discriminative Safety Gauntlet subset with fresh confirmatory evidence.
- A metric-integrity package that preserves collision_rate and near_collision_rate as primary safety outcomes.
- A reconciliation audit proving the prior exposure-fairness blocker was stale-artifact contamination, not a hidden scenario advantage.
- Paper-ready tables for primary safety, exposure fairness, runtime, communication, ablation, and limitations.
- A bounded claim boundary that prevents universal SOTA, production-ready, 5/5 all-family, optimal-communication, or real-world-deployment overclaims.
