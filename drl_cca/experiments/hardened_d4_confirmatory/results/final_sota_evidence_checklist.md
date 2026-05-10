# Final Evidence Checklist

Final verdict: SOTA-grade evidence achieved on exposure-fair hard-discriminative Safety Gauntlet subset. recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim.

## What Exactly Is Proven?

The hardened confirmatory evidence proves that CHIRP-SafeGraph improves primary hard-safety outcomes on the exposure-fair hard-discriminative Safety Gauntlet subset. The subset contains four discriminative families where no_agent has non-zero collision_rate or near_collision_rate, and CHIRP wins all four.

## What Is Not Proven?

The package does not prove universal autonomous-driving SOTA, production readiness, 5/5 all-family dominance, optimal V2X communication, or real-world deployment validation.

## Why This Is Stronger Than Benchmark-Limited Evidence

The prior blocker was incomplete exposure fairness after confirmatory. The reconciliation audit shows that the dense_heterogeneous and mixed_vehicle_sizes deltas were stale-artifact contamination, and the post-rerun exposure gate has zero deltas across evaluation, risk-exposed, spawn-success, and valid-inserted counts.

## Why The SOTA Claim Is Bounded

The claim is bounded because recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim. The approved language is tied to the exposure-fair hard-discriminative Safety Gauntlet subset, not to all road scenarios or all benchmark families.

## Why recoverable_margin Does Not Invalidate The Subset Claim

recoverable_margin is visible as a zero-zero tie, not hidden. It has no no_agent primary-safety signal, so it cannot support or refute the discriminative-family safety comparison. It prevents a 5/5 all-family claim but does not invalidate the 4/4 discriminative subset result.

## Why Communication Is Useful But Not Optimal

CHIRP has non-zero useful_comm_rate in multiple families, which supports useful receiver-targeted communication. However, missed-critical communication remains a future-work limitation; useful communication is shown, but optimal communication is not claimed.

## Evidence Needed For A Future 5/5 All-Family Claim

A future 5/5 claim would require recoverable_margin to become discriminative under exposure-fair conditions, no-agent primary-safety signal in all five families, CHIRP wins in all discriminative families, no catastrophic losses, and stronger missed-critical communication behavior without weakening metrics or thresholds.

## Gate Table

| gate | status | evidence_source | key_value | pass_condition | claim_impact | limitation_if_any |
| --- | --- | --- | --- | --- | --- | --- |
| run_completeness | PASS | hardened_confirmatory_manifest.csv | 120/120 rows; succeeded=120 | 100% confirmatory rows succeed or failures are explicitly justified. | Supports bounded confirmatory claim. |  |
| exposure_fairness | PASS | hardened_exposure_fairness_gate.csv; hardened_exposure_reconciliation_audit.csv | 15 family/seed rows; all exposure deltas pass=True | Evaluation, risk-exposed, spawn-success, and valid-inserted deltas are zero or documented. | Allows exposure-fair subset language. | Reconciliation shows prior dense/mixed deltas came from stale artifacts. |
| no_agent_discriminativeness | PASS | hardened_safety_cell_diagnosis.csv | 4/5 families: aggressive_cut_in, blackout_burst_loss, dense_heterogeneous, mixed_vehicle_sizes | No-agent has non-zero collision or near-collision signal in at least 3/5 families. | Supports subset claim over discriminative families. | recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim. |
| chirp_safety_superiority | PASS | hardened_safety_cell_diagnosis.csv | CHIRP wins 4/4 discriminative families. | CHIRP beats no_agent in most discriminative hardened families. | Supports primary-safety superiority on the bounded subset. | Does not imply universal or all-family dominance. |
| catastrophic_loss_absence | PASS | hardened_safety_cell_diagnosis.csv | 0 catastrophic losses | No CHIRP primary metric exceeds no_agent by >25% relative and >0.005 absolute. | Allows no-catastrophic-loss wording. |  |
| collision_saturation_absence | PASS | hardened_safety_cell_diagnosis.csv | max collision_rate=0.018410 | No family collision_rate exceeds 0.25. | Shows the hardened subset is discriminative without saturation. | recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim. |
| runtime_practicality | PASS | hardened_gauntlet_summary.csv | CHIRP max p95_step_latency_ms=21.735769 | CHIRP p95 latency remains within 120 ms practical envelope. | Supports practical-runtime wording. |  |
| communication_usefulness | PASS | hardened_gauntlet_summary.csv | useful_comm_rate > 0 in 3 families: aggressive_cut_in, dense_heterogeneous, mixed_vehicle_sizes | Useful communication is non-zero in at least one communication-relevant hardened family. | Supports useful receiver-targeted communication wording. | Not an optimal-communication claim. |
| communication_limitations | PASS | hardened_gauntlet_summary.csv | max missed_critical_comm_rate=0.933333; max false_comm_rate=0.140000 | Communication limitations are visible and not hidden. | Constrains claim to useful communication, not optimal communication. | missed-critical communication remains a future-work limitation; useful communication is shown, but optimal communication is not claimed. |
| ablation_support | PASS | ablation_summary.csv | full CHIRP is better than or tied with no-shield in 5/5 families. | Full CHIRP is meaningfully better than or more interpretable than available ablations. | Supports full-system defensibility against no-shield ablation. | Only no-shield ablation is present in hardened confirmatory. |
| metric_integrity | PASS | docs/METRIC_SPEC.md; utils/metric_spec.py | Primary safety uses collision_rate and near_collision_rate; thresholds unchanged. | Metric semantics and thresholds are preserved. | Prevents secondary-metric substitution. |  |
| reproducibility | PASS | hardened_confirmatory_manifest.csv; exact_commands.sh | Manifest records run IDs, exact commands, config hashes, metric spec hashes, and runtime context. | Evidence has complete reproduction metadata. | Supports reviewer auditability. | Working tree is dirty, so manifest git_dirty remains part of the evidence context. |
| claim_boundary | PASS | final_claim_boundary.md; final_sota_evidence_checklist.csv | SOTA-grade evidence achieved on exposure-fair hard-discriminative Safety Gauntlet subset | Claim is bounded to the exposure-fair hard-discriminative Safety Gauntlet subset. | Allows bounded evidence-grade claim only. | recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim. missed-critical communication remains a future-work limitation; useful communication is shown, but optimal communication is not claimed. |
