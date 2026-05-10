# Failure And Limitations

| limitation | evidence_source | evidence_value | claim_effect |
| --- | --- | --- | --- |
| recoverable_margin_zero_zero | hardened_safety_cell_diagnosis.csv | recoverable_margin | Excluded from 4/4 discriminative subset claim; prevents 5/5 all-family dominance claim. |
| missed-critical communication | hardened_gauntlet_summary.csv | max missed_critical_comm_rate=0.933333 | Communication is useful in multiple families but not optimal. |
| available ablation scope | ablation_summary.csv | hardened confirmatory includes full vs no-shield ablation. | Ablation support is defensible but not exhaustive across all possible CHIRP components. |
| simulation-only evidence | project report DOCX; SRS v2.1 delta; Technical Report v2.1 delta | Scope remains simulation-first, not real-world deployment validation. | No production-ready or real-world deployment claim is allowed. |
