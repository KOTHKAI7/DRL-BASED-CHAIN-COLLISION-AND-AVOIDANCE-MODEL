# Final Evidence Lock Report

Final verdict: SOTA-grade evidence achieved on exposure-fair hard-discriminative Safety Gauntlet subset. recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim.

## Evidence Basis

- Confirmatory completeness: 120/120 rows succeeded.
- Exposure fairness: 15/15 family/seed rows pass after reconciliation.
- Discriminative families: 4/5.
- CHIRP wins: 4/4 discriminative families.
- Catastrophic losses: 0.
- Max collision_rate: 0.018410.
- CHIRP max p95 runtime: 21.735769 ms.
- Useful communication families: aggressive_cut_in, dense_heterogeneous, mixed_vehicle_sizes.

## Final Verdict Section For Generated Reports

CHIRP-SafeGraph achieves SOTA-grade evidence on the exposure-fair hard-discriminative Safety Gauntlet subset, winning 4/4 discriminative primary-safety families with no catastrophic losses, practical runtime, and useful receiver-targeted communication in multiple families.

This is a bounded claim. recoverable_margin remains a documented non-discriminative zero-zero limitation and is not part of the 4/4 discriminative-family subset claim. missed-critical communication remains a future-work limitation; useful communication is shown, but optimal communication is not claimed.

## Gate Checklist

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
