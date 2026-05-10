from __future__ import annotations

import unittest

from scripts.post_confirmatory_diagnostic_audit import (
    classify_blackout_seed_mechanism,
    classify_signal_stability,
    classify_zero_zero_mechanism,
)


class PostConfirmatoryDiagnosticAuditTests(unittest.TestCase):
    def test_classifies_dense_lost_smoke_signal_as_schedule_dependent(self) -> None:
        mechanism = classify_zero_zero_mechanism(
            family="dense_heterogeneous",
            calibration_signal=True,
            smoke_signal=True,
            confirmatory_signal=False,
            scenario_reasons=[
                "Trace showed density without measured closing pressure and frequent infinite no_agent/AEB TTC."
            ],
            prior_evidence="paired trace reproduces smoke primary-event episodes",
        )

        self.assertEqual(mechanism, "event_too_stochastic")

    def test_classifies_mixed_after_geometry_repair_as_too_easy(self) -> None:
        mechanism = classify_zero_zero_mechanism(
            family="mixed_vehicle_sizes",
            calibration_signal=True,
            smoke_signal=True,
            confirmatory_signal=False,
            scenario_reasons=["benchmark_starts_too_tight: paired traces showed V1 motorcycle behind V0 truck"],
            prior_evidence="repaired_not_starting_too_tight",
        )

        self.assertEqual(mechanism, "scenario_too_easy_after_repair")

    def test_classifies_recoverable_as_held_family(self) -> None:
        mechanism = classify_zero_zero_mechanism(
            family="recoverable_margin",
            calibration_signal=False,
            smoke_signal=False,
            confirmatory_signal=False,
            scenario_reasons=["Frozen this cycle because trace classified the CHIRP-only event as shield_geometry_interaction."],
            prior_evidence="family remains frozen pending manual shield/geometry review",
        )

        self.assertEqual(mechanism, "held_family_not_repaired")

    def test_signal_stability_smoke_only(self) -> None:
        self.assertEqual(
            classify_signal_stability(
                family="mixed_vehicle_sizes",
                calibration_signal=True,
                smoke_signal=True,
                confirmatory_signal=False,
                cell_type="zero_zero_tie",
            ),
            "smoke_only_signal",
        )

    def test_signal_stability_needs_trace_review(self) -> None:
        self.assertEqual(
            classify_signal_stability(
                family="blackout_burst_loss",
                calibration_signal=False,
                smoke_signal=False,
                confirmatory_signal=True,
                cell_type="needs_manual_trace_review",
            ),
            "needs_trace_review",
        )

    def test_blackout_no_shield_recurrence_marks_not_shield_only(self) -> None:
        mechanism = classify_blackout_seed_mechanism(
            method="chirp_safegraph_full",
            primary_event_present=True,
            no_shield_same_seed_primary=True,
            shield_intervention_rate=0.04,
            useful_comm_rate=0.0,
            missed_critical_comm_rate=1.0,
            exact_trace_timing_available=False,
        )

        self.assertEqual(mechanism, "communication_or_geometry_trace_insufficient")


if __name__ == "__main__":
    unittest.main()
