from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from agents.chirp_safegraph_agent import ChirpSafeGraphAgent
from agents.mappo_agent import MAPPORolloutEpisode
from envs.sumo_env import SumoHighwayEnv
from scripts.run_experiment_matrix import build_command, cleanup_stale_artifacts, filter_rows_by_run_id
from scripts.experiment_lib import (
    CHIRP_ABLATION_METHODS,
    HARDENED_CONFIRMATORY_DIR,
    HARDENED_TARGET_FAMILIES,
    MAIN_METHOD_ORDER,
    MANIFEST_FIELDS,
    METHOD_ORDER,
    METHOD_SPECS,
    PRIORITY_GAUNTLET_FAMILIES,
    iter_matrix,
)
from scripts.evidence_tools import (
    EXPECTED_UNLOCK_PAYLOAD,
    bootstrap_ci,
    compare_lower_better,
    hazard_prediction_metrics,
    summarize_controlled_agent_fairness,
    validate_unlock_payload,
)
from scripts.aggregate_and_plot_results import (
    analysis_per_run_for_phase,
    command_for_script,
    evidence_scope_note,
    readiness_verdict,
    run_completeness_label,
    safety_cell_diagnosis,
    safety_gate_interpretation,
)
from scripts.generate_hardened_go_no_go_review import write_review
from scripts.generate_sota_reconciliation_audit import (
    AUDIT_FIELDS,
    CLASSIFICATIONS,
    build_reconciliation_rows,
    render_reconciliation_markdown,
)
from scripts.generate_exposure_reconciliation_audit import (
    FIELDS as EXPOSURE_RECONCILIATION_FIELDS,
    TARGET_FAMILIES as EXPOSURE_RECONCILIATION_FAMILIES,
    render_markdown as render_exposure_reconciliation_markdown,
)
from scripts.generate_final_sota_evidence_lock import (
    APPROVED_CLAIM,
    CHECKLIST_FIELDS,
    FINAL_VERDICT,
    MISSED_CRITICAL_LIMITATION,
    PROHIBITED_CLAIMS,
    RECOVERABLE_LIMITATION,
    checklist_rows,
    derive_gates,
    markdown_table,
)
from scripts.verify_m4_pilot_gate import explain_missing_gates, infer_gate_status
from train import _is_valid_mappo_rollout, _mappo_rollout_invalid_reason
from utils.logger import TrainingLogger


class SotaEvidenceInfrastructureTests(unittest.TestCase):
    def test_manifest_contains_reproducibility_and_suite_fields(self) -> None:
        required = {
            "suite",
            "family",
            "difficulty",
            "gauntlet_label",
            "evidence_role",
            "config_sha256",
            "metric_spec_sha256",
            "git_dirty",
            "python_version",
            "sumo_version",
            "pytorch_version",
            "sionna_available",
            "cuda_available",
            "gpu_name",
            "exact_cli_command",
            "missing_reason",
            "evaluation_cohort_count",
            "risk_exposed_vehicle_count",
            "spawn_success_count",
            "valid_inserted_vehicle_count",
        }
        self.assertTrue(required.issubset(set(MANIFEST_FIELDS)))

    def test_stage_a_uses_priority_gauntlet_main_methods_only(self) -> None:
        rows = list(iter_matrix("full", suite="gauntlet", stage="stage_a"))
        expected = len(MAIN_METHOD_ORDER) * len(PRIORITY_GAUNTLET_FAMILIES) * 2 * 3
        self.assertEqual(len(rows), expected)
        self.assertEqual(set(row["family"] for row in rows), set(PRIORITY_GAUNTLET_FAMILIES))
        self.assertEqual(set(row["method"] for row in rows), set(MAIN_METHOD_ORDER))
        self.assertEqual(set(row["seed"] for row in rows), {42, 43, 44})
        self.assertEqual(set(row["difficulty"] for row in rows), {2, 3})

    def test_hardened_confirmatory_matrix_is_isolated_to_difficulty_four_targets(self) -> None:
        rows = list(iter_matrix("hardened_confirmatory", suite="gauntlet"))
        expected = len(MAIN_METHOD_ORDER) * len(HARDENED_TARGET_FAMILIES) * 3
        self.assertEqual(len(rows), expected)
        self.assertEqual(set(row["family"] for row in rows), set(HARDENED_TARGET_FAMILIES))
        self.assertEqual(set(row["method"] for row in rows), set(MAIN_METHOD_ORDER))
        self.assertEqual(set(row["seed"] for row in rows), {45, 46, 47})
        self.assertEqual(set(row["difficulty"] for row in rows), {4})
        self.assertEqual({row["gauntlet_label"] for row in rows}, {"hard_discriminative"})
        self.assertEqual({row["evidence_role"] for row in rows}, {"confirmatory"})

    def test_hardened_calibration_matrix_is_no_agent_only_seed_45(self) -> None:
        rows = list(iter_matrix("hardened_calibration", suite="gauntlet"))
        self.assertEqual(len(rows), len(HARDENED_TARGET_FAMILIES))
        self.assertEqual({row["method"] for row in rows}, {"no_agent"})
        self.assertEqual({row["seed"] for row in rows}, {45})
        self.assertEqual({row["difficulty"] for row in rows}, {4})

    def test_hardened_trace_matrix_is_tiny_diagnostic_only(self) -> None:
        rows = list(iter_matrix("hardened_trace", suite="gauntlet"))
        self.assertEqual(len(rows), 4 * 3)
        self.assertEqual({row["family"] for row in rows}, {
            "blackout_burst_loss",
            "dense_heterogeneous",
            "mixed_vehicle_sizes",
            "recoverable_margin",
        })
        self.assertEqual({row["method"] for row in rows}, {"no_agent", "chirp_safegraph_full", "heuristic_aeb_ttc"})
        self.assertEqual({row["seed"] for row in rows}, {45})
        self.assertEqual({row["evidence_role"] for row in rows}, {"trace"})

    def test_hardened_smoke_uses_method_invariant_episode_budget(self) -> None:
        smoke_rows = list(iter_matrix("hardened_smoke", suite="gauntlet"))
        self.assertEqual(
            {row["method"] for row in smoke_rows},
            {"no_agent", "chirp_safegraph_full", "chirp_safegraph_no_shield", "heuristic_aeb_ttc"},
        )

        chirp_command = build_command(
            method="chirp_safegraph_full",
            regime="realistic",
            seed=45,
            phase="hardened_smoke",
            run_id="smoke_chirp",
            suite="gauntlet",
            family="aggressive_cut_in",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="calibration",
        )
        no_agent_command = build_command(
            method="no_agent",
            regime="realistic",
            seed=45,
            phase="hardened_smoke",
            run_id="smoke_no_agent",
            suite="gauntlet",
            family="aggressive_cut_in",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="calibration",
        )

        self.assertIn("training.max_episodes=10", chirp_command)
        self.assertIn("--test-episodes 10", no_agent_command)

    def test_hardened_confirmatory_uses_method_invariant_episode_budget(self) -> None:
        chirp_command = build_command(
            method="chirp_safegraph_full",
            regime="realistic",
            seed=45,
            phase="hardened_confirmatory",
            run_id="confirm_chirp",
            suite="gauntlet",
            family="aggressive_cut_in",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="confirmatory",
        )
        no_agent_command = build_command(
            method="no_agent",
            regime="realistic",
            seed=45,
            phase="hardened_confirmatory",
            run_id="confirm_no_agent",
            suite="gauntlet",
            family="aggressive_cut_in",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="confirmatory",
        )

        self.assertIn("training.max_episodes=30", chirp_command)
        self.assertNotIn("--max-steps", chirp_command)
        self.assertIn("--test-episodes 30", no_agent_command)

    def test_sota_reconciliation_audit_has_required_gate_fields(self) -> None:
        rows = build_reconciliation_rows()
        self.assertTrue(rows)
        self.assertTrue(
            {
                "family",
                "phase",
                "seed",
                "method",
                "episode_count",
                "route_parameter_hash",
                "scenario_delta_values",
                "first_finite_ttc",
                "min_ttc",
                "primary_event_episodes",
                "evaluation_cohort_count",
                "risk_exposed_vehicle_count",
                "spawn_success_count",
                "valid_inserted_vehicle_count",
                "classification",
            }.issubset(set(AUDIT_FIELDS))
        )
        self.assertTrue(all(set(row).issuperset(set(AUDIT_FIELDS)) for row in rows))

    def test_sota_reconciliation_audit_classifies_target_families(self) -> None:
        rows = build_reconciliation_rows()
        by_family = {row["family"]: row["classification"] for row in rows if row["phase"] == "family_rollup"}

        self.assertEqual(by_family["blackout_burst_loss"], "confirmatory_schedule_mismatch")
        self.assertEqual(by_family["dense_heterogeneous"], "too_stochastic")
        self.assertEqual(by_family["mixed_vehicle_sizes"], "too_easy_after_repair")
        self.assertTrue(set(by_family.values()).issubset(CLASSIFICATIONS))

    def test_sota_reconciliation_markdown_preserves_benchmark_limited_verdict(self) -> None:
        markdown = render_reconciliation_markdown(build_reconciliation_rows())

        self.assertIn("External-facing verdict: benchmark-limited evidence package.", markdown)
        self.assertNotIn("SOTA-grade evidence achieved", markdown)
        self.assertIn("Minimum Benchmark-Side Plan", markdown)

    def test_exposure_reconciliation_audit_documents_narrow_scope(self) -> None:
        self.assertEqual(set(EXPOSURE_RECONCILIATION_FAMILIES), {"dense_heterogeneous", "mixed_vehicle_sizes"})
        self.assertTrue(
            {
                "family",
                "seed",
                "method",
                "pre_family_seed_spawn_delta",
                "post_family_seed_spawn_delta",
                "post_evaluation_cohort_count",
                "post_risk_exposed_vehicle_count",
                "event_identity_available",
                "classification",
                "root_cause",
            }.issubset(set(EXPOSURE_RECONCILIATION_FIELDS))
        )

    def test_exposure_reconciliation_markdown_names_stale_artifact_root_cause(self) -> None:
        markdown = render_exposure_reconciliation_markdown(
            [
                {
                    "family": "dense_heterogeneous",
                    "seed": "45",
                    "method": "chirp_safegraph_full",
                    "pre_exposure_gate_pass": "False",
                    "post_exposure_gate_pass": "True",
                    "post_family_seed_spawn_delta": "0.0",
                    "post_family_seed_valid_delta": "0.0",
                    "pre_spawn_success_count": "9.4",
                    "post_spawn_success_count": "7.0",
                    "pre_family_seed_spawn_delta": "2.4",
                    "post_evaluation_cohort_count": "5.0",
                    "post_risk_exposed_vehicle_count": "5.0",
                    "primary_safety_total": "0.001",
                }
            ]
        )

        self.assertIn("stale CHIRP/no-shield confirmatory artifacts", markdown)
        self.assertIn("per-event vehicle IDs", markdown)
        self.assertIn("reconciled_by_targeted_rerun", markdown)

    def test_final_sota_claim_is_bounded(self) -> None:
        self.assertIn("exposure-fair hard-discriminative Safety Gauntlet subset", APPROVED_CLAIM)
        self.assertIn("4/4 discriminative primary-safety families", APPROVED_CLAIM)
        self.assertIn("exposure-fair hard-discriminative Safety Gauntlet subset", FINAL_VERDICT)
        self.assertIn("recoverable_margin", RECOVERABLE_LIMITATION)
        self.assertIn("missed-critical communication", MISSED_CRITICAL_LIMITATION)
        self.assertIn("5/5 all-family dominance", PROHIBITED_CLAIMS)

    def test_final_sota_checklist_rows_preserve_required_gates_and_limitations(self) -> None:
        gates = {
            "manifest_rows": 120,
            "status_counts": {"succeeded": 120},
            "exposure_all_pass": True,
            "exposure_rows": 15,
            "discriminative_count": 4,
            "discriminative_families": [
                "aggressive_cut_in",
                "blackout_burst_loss",
                "dense_heterogeneous",
                "mixed_vehicle_sizes",
            ],
            "chirp_win_count": 4,
            "catastrophic": [],
            "max_collision": 0.0184,
            "p95_max": 21.74,
            "useful_comm_families": ["aggressive_cut_in", "dense_heterogeneous", "mixed_vehicle_sizes"],
            "false_comm_max": 0.14,
            "missed_critical_max": 0.93,
            "zero_zero_families": ["recoverable_margin"],
            "ablation_families": [
                "aggressive_cut_in",
                "blackout_burst_loss",
                "dense_heterogeneous",
                "mixed_vehicle_sizes",
                "recoverable_margin",
            ],
            "final_pass": True,
        }
        rows = checklist_rows(gates)
        by_gate = {row["gate"]: row for row in rows}

        self.assertEqual(set(by_gate), {
            "run_completeness",
            "exposure_fairness",
            "no_agent_discriminativeness",
            "chirp_safety_superiority",
            "catastrophic_loss_absence",
            "collision_saturation_absence",
            "runtime_practicality",
            "communication_usefulness",
            "communication_limitations",
            "ablation_support",
            "metric_integrity",
            "reproducibility",
            "claim_boundary",
        })
        self.assertTrue(all(set(row).issuperset(CHECKLIST_FIELDS) for row in rows))
        self.assertIn("recoverable_margin", by_gate["claim_boundary"]["limitation_if_any"])
        self.assertIn("missed-critical communication", by_gate["communication_limitations"]["limitation_if_any"])

    def test_final_sota_derive_gates_from_synthetic_evidence(self) -> None:
        evidence = {
            "manifest": [{"phase": "hardened_confirmatory", "status": "succeeded"} for _ in range(120)],
            "exposure": [{"exposure_gate_pass": "True"} for _ in range(15)],
            "diagnosis": [
                {
                    "family": "aggressive_cut_in",
                    "no_agent_collision_rate": "0.01",
                    "no_agent_near_collision_rate": "0.01",
                    "chirp_collision_rate": "0.005",
                    "chirp_near_collision_rate": "0.005",
                    "winner": "chirp",
                    "cell_type": "chirp_win",
                },
                {
                    "family": "blackout_burst_loss",
                    "no_agent_collision_rate": "0.01",
                    "no_agent_near_collision_rate": "0",
                    "chirp_collision_rate": "0.002",
                    "chirp_near_collision_rate": "0",
                    "winner": "chirp",
                    "cell_type": "chirp_win",
                },
                {
                    "family": "dense_heterogeneous",
                    "no_agent_collision_rate": "0.01",
                    "no_agent_near_collision_rate": "0",
                    "chirp_collision_rate": "0.002",
                    "chirp_near_collision_rate": "0",
                    "winner": "chirp",
                    "cell_type": "chirp_win",
                },
                {
                    "family": "mixed_vehicle_sizes",
                    "no_agent_collision_rate": "0.02",
                    "no_agent_near_collision_rate": "0",
                    "chirp_collision_rate": "0.004",
                    "chirp_near_collision_rate": "0",
                    "winner": "chirp",
                    "cell_type": "chirp_win",
                },
                {
                    "family": "recoverable_margin",
                    "no_agent_collision_rate": "0",
                    "no_agent_near_collision_rate": "0",
                    "chirp_collision_rate": "0",
                    "chirp_near_collision_rate": "0",
                    "winner": "tie",
                    "cell_type": "zero_zero_tie",
                },
            ],
            "summary": [
                {
                    "method": "chirp_safegraph_full",
                    "family": family,
                    "useful_comm_rate_mean": "0.1" if family != "recoverable_margin" else "0",
                    "false_comm_rate_mean": "0.05",
                    "missed_critical_comm_rate_mean": "0.8",
                    "p95_step_latency_ms_mean": "20",
                }
                for family in [
                    "aggressive_cut_in",
                    "blackout_burst_loss",
                    "dense_heterogeneous",
                    "mixed_vehicle_sizes",
                    "recoverable_margin",
                ]
            ],
            "ablation": [
                {"family": family, "method": "chirp_safegraph_full", "collision_rate_mean": "0.001", "near_collision_rate_mean": "0"}
                for family in [
                    "aggressive_cut_in",
                    "blackout_burst_loss",
                    "dense_heterogeneous",
                    "mixed_vehicle_sizes",
                    "recoverable_margin",
                ]
            ]
            + [
                {"family": family, "method": "chirp_safegraph_no_shield", "collision_rate_mean": "0.002", "near_collision_rate_mean": "0"}
                for family in [
                    "aggressive_cut_in",
                    "blackout_burst_loss",
                    "dense_heterogeneous",
                    "mixed_vehicle_sizes",
                    "recoverable_margin",
                ]
            ],
        }

        gates = derive_gates(evidence)

        self.assertTrue(gates["final_pass"])
        self.assertEqual(gates["discriminative_count"], 4)
        self.assertEqual(gates["chirp_win_count"], 4)
        self.assertEqual(gates["zero_zero_families"], ["recoverable_margin"])

    def test_final_sota_markdown_table_is_plain_markdown(self) -> None:
        table = markdown_table([{"gate": "claim_boundary", "status": "PASS"}], ["gate", "status"])

        self.assertIn("| gate | status |", table)
        self.assertIn("| claim_boundary | PASS |", table)

    def test_hardened_trace_enables_trace_mode_and_one_episode(self) -> None:
        chirp_command = build_command(
            method="chirp_safegraph_full",
            regime="realistic",
            seed=45,
            phase="hardened_trace",
            run_id="trace_chirp",
            suite="gauntlet",
            family="blackout_burst_loss",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="trace",
        )
        no_agent_command = build_command(
            method="no_agent",
            regime="realistic",
            seed=45,
            phase="hardened_trace",
            run_id="trace_no_agent",
            suite="gauntlet",
            family="blackout_burst_loss",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="trace",
        )

        self.assertIn("benchmark.trace.enabled=true", chirp_command)
        self.assertIn("benchmark.trace.method=chirp_safegraph_full", chirp_command)
        self.assertIn("training.max_episodes=1", chirp_command)
        self.assertIn("--test-episodes 1", no_agent_command)

    def test_no_ranker_comparator_is_diagnostic_only_and_config_gated(self) -> None:
        self.assertIn("chirp_safegraph_no_ranker", METHOD_SPECS)
        self.assertNotIn("chirp_safegraph_no_ranker", MAIN_METHOD_ORDER)
        self.assertNotIn("chirp_safegraph_no_ranker", METHOD_ORDER)
        confirmatory_rows = list(iter_matrix("hardened_confirmatory", suite="gauntlet"))
        self.assertNotIn("chirp_safegraph_no_ranker", {row["method"] for row in confirmatory_rows})

        command = build_command(
            method="chirp_safegraph_no_ranker",
            regime="realistic",
            seed=45,
            phase="hardened_trace",
            run_id="trace_no_ranker",
            suite="gauntlet",
            family="recoverable_margin",
            difficulty=4,
            gauntlet_label="hard_discriminative",
            evidence_role="trace",
        )

        self.assertIn("--config configs/chirp_safegraph_full.yaml", command)
        self.assertIn("benchmark.trace.method=chirp_safegraph_no_ranker", command)
        self.assertIn("agent.chirp_safegraph.recovery_ranker.enabled=false", command)

    def test_hardened_output_directory_is_separate_from_diagnostic_experiments(self) -> None:
        self.assertEqual(HARDENED_CONFIRMATORY_DIR.name, "hardened_d4_confirmatory")
        self.assertNotEqual(HARDENED_CONFIRMATORY_DIR, HARDENED_CONFIRMATORY_DIR.parent / "results")

    def test_stage_d_uses_chirp_ablation_methods_on_priority_families(self) -> None:
        rows = list(iter_matrix("full", suite="gauntlet", stage="stage_d"))
        expected = len(CHIRP_ABLATION_METHODS) * len(PRIORITY_GAUNTLET_FAMILIES) * 2 * 3
        self.assertEqual(len(rows), expected)
        self.assertEqual(set(row["method"] for row in rows), set(CHIRP_ABLATION_METHODS))
        self.assertEqual(set(row["family"] for row in rows), set(PRIORITY_GAUNTLET_FAMILIES))

    def test_unlock_payload_is_exact_and_rejects_semantic_override(self) -> None:
        self.assertTrue(validate_unlock_payload(dict(EXPECTED_UNLOCK_PAYLOAD)))
        invalid = dict(EXPECTED_UNLOCK_PAYLOAD)
        invalid["do_not_modify_metric_semantics"] = False
        self.assertFalse(validate_unlock_payload(invalid))

    def test_compare_lower_better_encodes_beat_match_loss(self) -> None:
        beat = compare_lower_better(
            candidate_values=[0.08, 0.09, 0.10],
            baseline_values=[0.10, 0.11, 0.12],
            candidate_ci=(0.07, 0.11),
            baseline_ci=(0.09, 0.13),
        )
        self.assertEqual(beat.outcome, "beat")
        self.assertGreater(beat.relative_improvement, 0.05)

        match = compare_lower_better(
            candidate_values=[0.100, 0.101, 0.099],
            baseline_values=[0.100, 0.100, 0.100],
            candidate_ci=(0.095, 0.105),
            baseline_ci=(0.096, 0.104),
        )
        self.assertEqual(match.outcome, "match")

    def test_bootstrap_ci_is_deterministic_and_ordered(self) -> None:
        low, high = bootstrap_ci([1.0, 2.0, 3.0], seed=7, n_resamples=200)
        self.assertLessEqual(low, high)
        self.assertEqual((low, high), bootstrap_ci([1.0, 2.0, 3.0], seed=7, n_resamples=200))

    def test_hazard_prediction_metrics_include_auc_brier_ttc_error_and_uncertainty(self) -> None:
        frame = pd.DataFrame(
            {
                "rear_end_risk": [0.05, 0.10, 0.80, 0.90],
                "rear_end_label": [0, 0, 1, 1],
                "lane_change_risk": [0.10, 0.70, 0.20, 0.80],
                "lane_change_label": [0, 1, 0, 1],
                "predicted_min_ttc_raw_s": [5.0, 4.0, 1.2, 1.0],
                "observed_future_min_ttc_s": [5.5, 3.0, 1.0, 1.4],
                "risk_uncertainty": [0.10, 0.20, 0.50, 0.80],
            }
        )
        metrics = hazard_prediction_metrics(frame)
        self.assertAlmostEqual(metrics["rear_end_auroc"], 1.0)
        self.assertAlmostEqual(metrics["lane_change_auroc"], 1.0)
        self.assertGreaterEqual(metrics["rear_end_brier"], 0.0)
        self.assertGreaterEqual(metrics["predicted_min_ttc_mae_s"], 0.0)
        self.assertTrue(math.isfinite(metrics["uncertainty_error_correlation"]))

    def test_fairness_summary_groups_controlled_agent_availability(self) -> None:
        frame = pd.DataFrame(
            {
                "method": ["chirp_safegraph_full", "no_agent"],
                "suite": ["gauntlet", "gauntlet"],
                "family": ["stale_message", "stale_message"],
                "difficulty": [2, 2],
                "seed": [42, 42],
                "controlled_agent_count_primary": [5.0, 5.0],
                "candidate_valid_receiver_count_primary": [2.0, 0.0],
            }
        )
        fairness = summarize_controlled_agent_fairness(frame)
        self.assertIn("controlled_agent_count_mean", fairness.columns)
        self.assertEqual(len(fairness), 2)

    def test_hardened_exposure_gate_flags_method_exposure_deltas(self) -> None:
        from scripts.aggregate_and_plot_results import hardened_exposure_fairness_gate

        frame = pd.DataFrame(
            [
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "aggressive_cut_in",
                    "difficulty": 4,
                    "seed": 45,
                    "method": "no_agent",
                    "evaluation_cohort_count_primary": 3.0,
                    "risk_exposed_vehicle_count_primary": 3.0,
                    "spawn_success_count_primary": 40.0,
                    "valid_inserted_vehicle_count_primary": 40.0,
                },
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "aggressive_cut_in",
                    "difficulty": 4,
                    "seed": 45,
                    "method": "chirp_safegraph_full",
                    "evaluation_cohort_count_primary": 5.0,
                    "risk_exposed_vehicle_count_primary": 5.0,
                    "spawn_success_count_primary": 40.0,
                    "valid_inserted_vehicle_count_primary": 40.0,
                },
            ]
        )

        gate = hardened_exposure_fairness_gate(frame)

        self.assertFalse(bool(gate.iloc[0]["exposure_gate_pass"]))
        self.assertEqual(float(gate.iloc[0]["evaluation_cohort_count_delta"]), 2.0)

    def test_hardened_smoke_training_primary_uses_full_window_and_preserves_tail5(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.csv"
            pd.DataFrame(
                [
                    {"Episode": 1, "Regime": "realistic", "Collision_Rate": 0.0, "Near_Collision_Rate": 0.1},
                    {"Episode": 2, "Regime": "realistic", "Collision_Rate": 0.0, "Near_Collision_Rate": 0.1},
                    {"Episode": 3, "Regime": "realistic", "Collision_Rate": 0.0, "Near_Collision_Rate": 0.1},
                    {"Episode": 4, "Regime": "realistic", "Collision_Rate": 0.0, "Near_Collision_Rate": 0.1},
                    {"Episode": 5, "Regime": "realistic", "Collision_Rate": 0.0, "Near_Collision_Rate": 0.1},
                    {"Episode": 6, "Regime": "realistic", "Collision_Rate": 0.2, "Near_Collision_Rate": 0.0},
                    {"Episode": 7, "Regime": "realistic", "Collision_Rate": 0.2, "Near_Collision_Rate": 0.0},
                    {"Episode": 8, "Regime": "realistic", "Collision_Rate": 0.2, "Near_Collision_Rate": 0.0},
                    {"Episode": 9, "Regime": "realistic", "Collision_Rate": 0.2, "Near_Collision_Rate": 0.0},
                    {"Episode": 10, "Regime": "realistic", "Collision_Rate": 0.2, "Near_Collision_Rate": 0.0},
                ]
            ).to_csv(metrics, index=False)
            row = pd.Series(
                {
                    "run_id": "hardened_smoke_training",
                    "phase": "hardened_smoke",
                    "stage": "",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 4,
                    "method": "chirp_safegraph_full",
                    "regime": "realistic",
                    "seed": 45,
                    "category": "training",
                    "base_config": "configs/chirp_safegraph.yaml",
                    "raw_csv_path": str(metrics),
                }
            )
            from scripts.aggregate_and_plot_results import summarize_run

            summary = summarize_run(row)

        self.assertEqual(summary["primary_aggregation_window"], "full")
        self.assertAlmostEqual(summary["collision_rate_primary"], 0.1)
        self.assertAlmostEqual(summary["collision_rate_tail5_mean"], 0.2)

    def test_full_phase_training_primary_keeps_training_tail5_window(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            metrics = Path(tmp) / "metrics.csv"
            pd.DataFrame(
                [
                    {"Episode": 1, "Regime": "realistic", "Collision_Rate": 0.0},
                    {"Episode": 2, "Regime": "realistic", "Collision_Rate": 0.0},
                    {"Episode": 3, "Regime": "realistic", "Collision_Rate": 0.0},
                    {"Episode": 4, "Regime": "realistic", "Collision_Rate": 0.0},
                    {"Episode": 5, "Regime": "realistic", "Collision_Rate": 0.0},
                    {"Episode": 6, "Regime": "realistic", "Collision_Rate": 0.2},
                    {"Episode": 7, "Regime": "realistic", "Collision_Rate": 0.2},
                    {"Episode": 8, "Regime": "realistic", "Collision_Rate": 0.2},
                    {"Episode": 9, "Regime": "realistic", "Collision_Rate": 0.2},
                    {"Episode": 10, "Regime": "realistic", "Collision_Rate": 0.2},
                ]
            ).to_csv(metrics, index=False)
            row = pd.Series(
                {
                    "run_id": "full_training",
                    "phase": "full",
                    "stage": "stage_b",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 3,
                    "method": "chirp_safegraph_full",
                    "regime": "realistic",
                    "seed": 45,
                    "category": "training",
                    "base_config": "configs/chirp_safegraph.yaml",
                    "raw_csv_path": str(metrics),
                }
            )
            from scripts.aggregate_and_plot_results import summarize_run

            summary = summarize_run(row)

        self.assertEqual(summary["primary_aggregation_window"], "training_tail5")
        self.assertAlmostEqual(summary["collision_rate_primary"], 0.2)
        self.assertAlmostEqual(summary["collision_rate_full_mean"], 0.1)

    def test_smoke_gate_summary_compares_methods_on_full_window(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 4,
                    "method": "no_agent",
                    "seed": 45,
                    "collision_rate_primary": 0.150255,
                    "near_collision_rate_primary": 0.0,
                    "collision_rate_tail5_mean": 0.2,
                    "near_collision_rate_tail5_mean": 0.0,
                    "evaluation_cohort_count_primary": 5.0,
                    "risk_exposed_vehicle_count_primary": 5.0,
                },
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 4,
                    "method": "heuristic_aeb_ttc",
                    "seed": 45,
                    "collision_rate_primary": 0.150127,
                    "near_collision_rate_primary": 0.0,
                    "collision_rate_tail5_mean": 0.2,
                    "near_collision_rate_tail5_mean": 0.0,
                    "evaluation_cohort_count_primary": 5.0,
                    "risk_exposed_vehicle_count_primary": 5.0,
                },
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 4,
                    "method": "chirp_safegraph_full",
                    "seed": 45,
                    "collision_rate_primary": 0.143529,
                    "near_collision_rate_primary": 0.0,
                    "collision_rate_tail5_mean": 0.2,
                    "near_collision_rate_tail5_mean": 0.0,
                    "evaluation_cohort_count_primary": 5.0,
                    "risk_exposed_vehicle_count_primary": 5.0,
                },
                {
                    "phase": "hardened_smoke",
                    "suite": "gauntlet",
                    "family": "mixed_vehicle_sizes",
                    "difficulty": 4,
                    "method": "chirp_safegraph_no_shield",
                    "seed": 45,
                    "collision_rate_primary": 0.143529,
                    "near_collision_rate_primary": 0.0,
                    "collision_rate_tail5_mean": 0.2,
                    "near_collision_rate_tail5_mean": 0.0,
                    "evaluation_cohort_count_primary": 5.0,
                    "risk_exposed_vehicle_count_primary": 5.0,
                },
            ]
        )
        from scripts.aggregate_and_plot_results import build_hardened_smoke_gate_summary

        summary = build_hardened_smoke_gate_summary(frame)
        row = summary.iloc[0]

        self.assertEqual(row["aggregation_window"], "full")
        self.assertAlmostEqual(float(row["chirp_safegraph_full_collision"]), 0.143529)
        self.assertAlmostEqual(float(row["chirp_safegraph_full_tail5_collision"]), 0.2)
        self.assertFalse(bool(row["full_catastrophic_loss"]))

    def test_hardened_go_no_go_review_outputs_four_pass_rows_and_safe_wording(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            pd.DataFrame(
                [
                    {
                        "family": "mixed_vehicle_sizes",
                        "parameter_name": "sumo.initial_gap_by_index_m",
                        "previous_d4_value": "{'1': 3.7}",
                        "repaired_d4_value": "{'1': 8.4}",
                        "reason_from_trace": "benchmark_starts_too_tight",
                        "expected_primary_safety_effect": "Preserve motorcycle-behind-truck pressure.",
                    },
                    {
                        "family": "recoverable_margin",
                        "parameter_name": "sumo.initial_gap_mean_m",
                        "previous_d4_value": "3.7",
                        "repaired_d4_value": "3.7",
                        "reason_from_trace": "Frozen this cycle because trace classified the event as shield_geometry_interaction.",
                        "expected_primary_safety_effect": "No change expected; family remains frozen.",
                    },
                ]
            ).to_csv(results / "hardened_scenario_delta.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "family": "mixed_vehicle_sizes",
                        "method": "no_agent",
                        "vehicle_type": "motorcycle",
                        "leader_vehicle_type": "truck",
                        "first_logged_gap": "14.693",
                        "first_sub_1_ttc_time": "1.300",
                        "starts_too_tight_flag": "no",
                        "classification": "repaired_not_starting_too_tight",
                    }
                ]
            ).to_csv(results / "mixed_vehicle_sizes_repair_trace_check.csv", index=False)
            pd.DataFrame(
                [
                    {"field": "episode_budget", "smoke_value": "10", "paired_trace_value": "10", "match": "yes"},
                    {
                        "field": "primary_event_episodes",
                        "smoke_value": "2;4",
                        "paired_trace_value": "2;4",
                        "match": "yes",
                    },
                    {
                        "field": "missing_smoke_event_episodes_in_trace",
                        "smoke_value": "",
                        "paired_trace_value": "",
                        "match": "yes",
                    },
                    {
                        "field": "extra_trace_event_episodes",
                        "smoke_value": "",
                        "paired_trace_value": "",
                        "match": "yes",
                    },
                ]
            ).to_csv(results / "dense_heterogeneous_paired_trace_repro_check.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "method": "no_agent",
                        "family": "mixed_vehicle_sizes",
                        "collision_rate_mean": 0.01,
                        "near_collision_rate_mean": 0.02,
                    },
                    {
                        "method": "chirp_safegraph_full",
                        "family": "mixed_vehicle_sizes",
                        "collision_rate_mean": 0.30,
                        "near_collision_rate_mean": 0.02,
                    },
                    {
                        "method": "chirp_safegraph_full",
                        "family": "recoverable_margin",
                        "collision_rate_mean": 0.0,
                        "near_collision_rate_mean": 0.001,
                    },
                    {
                        "method": "chirp_safegraph_full",
                        "family": "dense_heterogeneous",
                        "collision_rate_mean": 0.01,
                        "near_collision_rate_mean": 0.02,
                    },
                ]
            ).to_csv(results / "hardened_smoke_gauntlet_summary.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "family": "mixed_vehicle_sizes",
                        "aggregation_window": "full",
                        "no_agent_collision": 0.142500,
                        "no_agent_near": 0.007755,
                        "chirp_safegraph_full_collision": 0.141176,
                        "chirp_safegraph_full_near": 0.002353,
                        "chirp_safegraph_no_shield_collision": 0.141176,
                        "chirp_safegraph_no_shield_near": 0.002353,
                        "full_catastrophic_loss": "False",
                        "no_shield_catastrophic_loss": "False",
                    },
                    {
                        "family": "dense_heterogeneous",
                        "aggregation_window": "full",
                        "no_agent_collision": 0.004482,
                        "no_agent_near": 0.0,
                        "chirp_safegraph_full_collision": 0.003916,
                        "chirp_safegraph_full_near": 0.002678,
                        "chirp_safegraph_no_shield_collision": 0.003613,
                        "chirp_safegraph_no_shield_near": 0.001818,
                        "full_catastrophic_loss": "False",
                        "no_shield_catastrophic_loss": "False",
                    },
                    {
                        "family": "recoverable_margin",
                        "aggregation_window": "full",
                        "no_agent_collision": 0.0,
                        "no_agent_near": 0.0,
                        "chirp_safegraph_full_collision": 0.000952,
                        "chirp_safegraph_full_near": 0.000952,
                        "chirp_safegraph_no_shield_collision": 0.0,
                        "chirp_safegraph_no_shield_near": 0.0,
                        "full_catastrophic_loss": "False",
                        "no_shield_catastrophic_loss": "False",
                    },
                ]
            ).to_csv(results / "hardened_smoke_with_no_shield_diagnostic_summary.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "method": "no_agent",
                        "family": "mixed_vehicle_sizes",
                        "collision_rate_mean": 0.01,
                        "near_collision_rate_mean": 0.02,
                    }
                ]
            ).to_csv(results / "hardened_calibration_gauntlet_summary.csv", index=False)
            pd.DataFrame(
                [
                    {
                        "phase": "hardened_smoke",
                        "suite": "gauntlet",
                        "family": family,
                        "difficulty": 4,
                        "seed": 45,
                        "method_count": 3,
                        "evaluation_cohort_count_delta": 0.0,
                        "risk_exposed_vehicle_count_delta": 0.0,
                        "spawn_success_count_delta": 0.0,
                        "valid_inserted_vehicle_count_delta": 0.0,
                        "exposure_gate_pass": True,
                    }
                    for family in {
                        "aggressive_cut_in",
                        "blackout_burst_loss",
                        "dense_heterogeneous",
                        "mixed_vehicle_sizes",
                        "recoverable_margin",
                    }
                ]
            ).to_csv(results / "hardened_smoke_exposure_fairness_gate.csv", index=False)

            csv_path, md_path, rows, decision = write_review(results)
            self.assertTrue(csv_path.exists())
            self.assertTrue(md_path.exists())
            self.assertEqual(decision, "GO: confirmatory approved after explicit user approval")
            self.assertEqual([row.status for row in rows], ["PASS", "PASS", "PASS", "PASS"])
            markdown = md_path.read_text(encoding="utf-8")
            self.assertIn("full-window smoke gate", markdown)
            self.assertIn("benchmark-limited evidence package", markdown)
            self.assertIn("Confirmatory was not run by this cycle.", markdown)
            self.assertIn("python scripts/run_experiment_matrix.py --phase hardened_confirmatory", markdown)
            self.assertNotIn("SOTA" + "-adjacent", markdown)

    def test_logger_has_fairness_and_hazard_evaluation_columns(self) -> None:
        required = {
            "Controlled_Agent_Count",
            "Candidate_Valid_Receiver_Count",
            "Rear_End_Risk",
            "Lane_Change_Risk",
            "Rear_End_Critical_Label",
            "Lane_Change_Critical_Label",
            "Observed_Future_Min_TTC_s",
            "Invalid_Rollout_Skip_Count",
            "Invalid_Rollout_Skip_Rate",
            "Invalid_Rollout_Skip_Reason_Counts",
        }
        self.assertTrue(required.issubset(set(TrainingLogger.COLUMNS)))

    def test_chirp_agent_applies_ablation_switches_without_changing_type(self) -> None:
        config = {
            "agent": {
                "chirp_safegraph": {
                    "hidden_dim": 16,
                    "hazard_latent_dim": 8,
                    "history_len": 2,
                    "use_relational_attention": False,
                    "send_aux_coef": 0.05,
                    "disable_comm_aux": True,
                    "disable_hazard_predictor": True,
                    "fixed_heuristic_comm": True,
                }
            },
            "env": {"flagship": {"ttc_cap_s": 10.0, "packet_age_max_ms": 500.0}},
            "benchmark": {"metrics": {"critical_comm_ttc_s": 2.0, "stale_recovery_age_ms": 250.0}},
        }
        agent = ChirpSafeGraphAgent(config, device="cpu")
        self.assertEqual(agent.send_aux_coef, 0.0)
        self.assertTrue(agent.disable_hazard_predictor)
        self.assertTrue(agent.fixed_heuristic_comm)
        self.assertEqual(agent.model.longitudinal_head.out_features, 7)

    def test_receiver_targeting_ablation_bypasses_screen_but_marks_debug(self) -> None:
        env = object.__new__(SumoHighwayEnv)
        env.disable_receiver_targeting = True
        env.flagship_comm_action_dim = 2
        packet = {"send": 1, "message_class": "hazard", "hazard_type": "rear_end"}
        effective_send, selected_packet, debug = env._boost_comm_action(
            sender_id="V0",
            proposed_comm=1,
            proposed_accel_idx=0,
            semantic_packet=packet,
            pair_metrics={},
            pre_context={},
        )
        self.assertEqual(effective_send, 1)
        self.assertEqual(selected_packet["hazard_type"], "rear_end")
        self.assertEqual(debug["failure_reason"], "receiver_targeting_disabled")
        self.assertEqual(debug["valid_send_target"], 0.0)

    def test_gate_explain_missing_reports_paths_columns_threshold_and_actuals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            manifest = root / "manifest.csv"
            pd.DataFrame(
                [
                    {"method": "ddqn", "status": "succeeded"},
                    {"method": "safe_mappo_full", "status": "succeeded"},
                    {"method": "heuristic_aeb_ttc", "status": "succeeded"},
                ]
            ).to_csv(manifest, index=False)
            pd.DataFrame(
                [
                    {
                        "method": "chirp_safegraph_full",
                        "regime": "realistic",
                        "p95_step_latency_ms_mean": 135.0,
                    }
                ]
            ).to_csv(results / "standard_summary.csv", index=False)

            status = infer_gate_status(manifest_path=manifest, results_dir=results)
            explanation = explain_missing_gates(status)

        self.assertIn("CHIRP runtime gate", explanation)
        self.assertIn("expected artifact path", explanation)
        self.assertIn("discovered candidate artifact paths", explanation)
        self.assertIn("discovered metric column names", explanation)
        self.assertIn("p95_step_latency_ms", explanation)
        self.assertIn("expected threshold", explanation)
        self.assertIn("actual value", explanation)

    def test_evidence_scope_note_marks_legacy_standard_only_as_diagnostic(self) -> None:
        manifest = pd.DataFrame({"suite": ["standard"], "method": ["ddqn"], "phase": ["full"]})
        note = evidence_scope_note(manifest)
        self.assertIn("historical / diagnostic", note)
        self.assertIn("not final suite-aware SOTA evidence", note)

    def test_run_completeness_label_does_not_show_100_percent_for_locked_standard_only_evidence(self) -> None:
        manifest = pd.DataFrame(
            {
                "suite": ["standard"],
                "method": ["ddqn"],
                "phase": ["full"],
                "status": ["succeeded"],
            }
        )
        label = run_completeness_label(manifest, completion_ok=False, completion_ratio=1.0)
        self.assertIn("FAILED FOR BENCHMARK-LIMITED CLAIMS", label)
        self.assertIn("only historical standard artifacts available", label)
        self.assertNotIn("100.00%", label)

    def test_run_completeness_label_does_not_show_100_percent_for_gauntlet_only_stage_a(self) -> None:
        manifest = pd.DataFrame(
            {
                "suite": ["gauntlet"],
                "method": ["chirp_safegraph_full"],
                "phase": ["full"],
                "stage": ["stage_a"],
                "status": ["succeeded"],
            }
        )
        label = run_completeness_label(manifest, completion_ok=False, completion_ratio=1.0)
        self.assertIn("FAILED FOR BENCHMARK-LIMITED CLAIMS", label)
        self.assertIn("only gauntlet subset available", label)
        self.assertNotIn("100.00%", label)

    def test_command_for_script_treats_nan_manifest_commands_as_blank(self) -> None:
        row = pd.Series({"exact_cli_command": float("nan"), "command": float("nan")})
        self.assertEqual(command_for_script(row), "")

    def test_pilot_report_cannot_claim_sota_adjacent_verdict(self) -> None:
        self.assertEqual(readiness_verdict("pilot", [True, True, True, True, True, True]), "still pilot-level only")
        manifest = pd.DataFrame({"suite": ["standard", "gauntlet"], "phase": ["pilot", "pilot"]})
        note = evidence_scope_note(manifest)
        self.assertIn("pilot diagnostic", note)
        self.assertIn("not final suite-aware SOTA evidence", note)

    def test_bridge_mappo_empty_or_malformed_rollout_is_rejected_before_update(self) -> None:
        empty = MAPPORolloutEpisode(
            obs=pd.Series(dtype=float).to_numpy(),
            actions=pd.Series(dtype=int).to_numpy(),
            log_probs=pd.Series(dtype=float).to_numpy(),
            rewards=pd.Series(dtype=float).to_numpy(),
            dones=pd.Series(dtype=float).to_numpy(),
            hazards=pd.Series(dtype=float).to_numpy(),
        )
        self.assertFalse(_is_valid_mappo_rollout(empty))
        self.assertEqual(_mappo_rollout_invalid_reason(empty), "empty_mappo_rollout")

        malformed = MAPPORolloutEpisode(
            obs=pd.DataFrame([[0.0] * 11]).to_numpy(dtype="float32"),
            actions=pd.DataFrame([[0, 1]]).to_numpy(dtype="int64"),
            log_probs=pd.Series([0.0]).to_numpy(dtype="float32"),
            rewards=pd.Series([0.0]).to_numpy(dtype="float32"),
            dones=pd.Series([1.0]).to_numpy(dtype="float32"),
            hazards=pd.Series([0.0]).to_numpy(dtype="float32"),
        )
        self.assertFalse(_is_valid_mappo_rollout(malformed))
        self.assertIn("invalid_mappo_obs_shape", _mappo_rollout_invalid_reason(malformed))

    def test_invalid_rollout_skip_metrics_are_aggregated_and_reason_counts_visible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = root / "results"
            results.mkdir()
            metrics = root / "metrics.csv"
            pd.DataFrame(
                [
                    {
                        "Episode": 1,
                        "Regime": "realistic",
                        "Reward": 0.0,
                        "Length": 0,
                        "Collision": 0,
                        "Invalid_Rollout_Skip_Count": 1,
                        "Invalid_Rollout_Skip_Rate": 1.0,
                        "Invalid_Rollout_Skip_Reason_Counts": '{"empty_mappo_rollout": 1}',
                    },
                    {
                        "Episode": 2,
                        "Regime": "realistic",
                        "Reward": 1.0,
                        "Length": 20,
                        "Collision": 0,
                        "Invalid_Rollout_Skip_Count": 0,
                        "Invalid_Rollout_Skip_Rate": 0.0,
                        "Invalid_Rollout_Skip_Reason_Counts": "{}",
                    },
                ]
            ).to_csv(metrics, index=False)
            row = pd.Series(
                {
                    "run_id": "bridge_skip_audit",
                    "phase": "full",
                    "stage": "stage_b",
                    "suite": "gauntlet",
                    "family": "forced_merge_workzone",
                    "difficulty": 2,
                    "method": "bridge_mappo",
                    "regime": "realistic",
                    "seed": 42,
                    "category": "training",
                    "base_config": "configs/v2_mappo_experiment.yaml",
                    "raw_csv_path": str(metrics),
                }
            )
            from scripts.aggregate_and_plot_results import summarize_run

            summary = summarize_run(row)

        self.assertEqual(summary["invalid_rollout_skip_count_full_sum"], 1.0)
        self.assertGreater(summary["invalid_rollout_skip_rate_full_mean"], 0.0)
        self.assertIn("empty_mappo_rollout", summary["invalid_rollout_skip_reason_counts"])

    def test_full_phase_analysis_prefers_stage_b_over_stage_a_duplicate_cells(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "phase": "full",
                    "stage": "stage_a",
                    "suite": "gauntlet",
                    "family": "stale_message",
                    "difficulty": 2,
                    "method": "bridge_mappo",
                    "regime": "realistic",
                    "seed": 42,
                    "collision_rate_primary": 1.0,
                },
                {
                    "phase": "full",
                    "stage": "stage_b",
                    "suite": "gauntlet",
                    "family": "stale_message",
                    "difficulty": 2,
                    "method": "bridge_mappo",
                    "regime": "realistic",
                    "seed": 42,
                    "collision_rate_primary": 0.0,
                },
                {
                    "phase": "pilot",
                    "stage": "",
                    "suite": "gauntlet",
                    "family": "stale_message",
                    "difficulty": 2,
                    "method": "bridge_mappo",
                    "regime": "realistic",
                    "seed": 42,
                    "collision_rate_primary": 0.5,
                },
                {
                    "phase": "full",
                    "stage": "",
                    "suite": None,
                    "family": "standard",
                    "difficulty": 1,
                    "method": "bridge_mappo",
                    "regime": "realistic",
                    "seed": 42,
                    "collision_rate_primary": 0.25,
                },
            ]
        )

        selected = analysis_per_run_for_phase(frame, "full")

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected.iloc[0]["stage"], "stage_b")
        self.assertEqual(float(selected.iloc[0]["collision_rate_primary"]), 0.0)

    def test_safety_cell_diagnosis_separates_wins_from_zero_zero_ties(self) -> None:
        frame = pd.DataFrame(
            [
                {
                    "method": "no_agent",
                    "family": "brake_wave_platoon",
                    "difficulty": 2,
                    "collision_rate_mean": 0.03,
                    "collision_rate_seed_values": "0.030000;0.030000;0.030000",
                    "near_collision_rate_mean": 0.06,
                    "near_collision_rate_seed_values": "0.060000;0.060000;0.060000",
                    "ttc_violation_rate_mean": 0.10,
                    "unsafe_merge_rate_mean": 0.0,
                    "illegal_lane_change_attempt_rate_mean": 0.0,
                    "shield_save_rate_mean": 0.0,
                },
                {
                    "method": "chirp_safegraph_full",
                    "family": "brake_wave_platoon",
                    "difficulty": 2,
                    "collision_rate_mean": 0.0,
                    "collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "near_collision_rate_mean": 0.0,
                    "near_collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "ttc_violation_rate_mean": 0.0,
                    "unsafe_merge_rate_mean": 0.0,
                    "illegal_lane_change_attempt_rate_mean": 0.0,
                    "shield_save_rate_mean": 0.1,
                },
                {
                    "method": "no_agent",
                    "family": "dense_heterogeneous",
                    "difficulty": 2,
                    "collision_rate_mean": 0.0,
                    "collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "near_collision_rate_mean": 0.0,
                    "near_collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "ttc_violation_rate_mean": 0.0,
                    "unsafe_merge_rate_mean": 0.0,
                    "illegal_lane_change_attempt_rate_mean": 0.0,
                    "shield_save_rate_mean": 0.0,
                },
                {
                    "method": "chirp_safegraph_full",
                    "family": "dense_heterogeneous",
                    "difficulty": 2,
                    "collision_rate_mean": 0.0,
                    "collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "near_collision_rate_mean": 0.0,
                    "near_collision_rate_seed_values": "0.000000;0.000000;0.000000",
                    "ttc_violation_rate_mean": 0.0,
                    "unsafe_merge_rate_mean": 0.0,
                    "illegal_lane_change_attempt_rate_mean": 0.0,
                    "shield_save_rate_mean": 0.0,
                },
            ]
        )

        diagnosis = safety_cell_diagnosis(frame)

        brake = diagnosis[diagnosis["family"] == "brake_wave_platoon"].iloc[0]
        dense = diagnosis[diagnosis["family"] == "dense_heterogeneous"].iloc[0]
        self.assertEqual(brake["cell_type"], "chirp_win")
        self.assertEqual(brake["winner"], "chirp")
        self.assertEqual(dense["cell_type"], "zero_zero_tie")
        self.assertEqual(dense["winner"], "tie")

    def test_safety_gate_interpretation_splits_efficacy_from_coverage(self) -> None:
        diagnosis = pd.DataFrame(
            [
                {
                    "family": "brake_wave_platoon",
                    "difficulty": 2,
                    "no_agent_collision_rate": 0.03,
                    "chirp_collision_rate": 0.0,
                    "no_agent_near_collision_rate": 0.06,
                    "chirp_near_collision_rate": 0.0,
                    "cell_type": "chirp_win",
                },
                {
                    "family": "dense_heterogeneous",
                    "difficulty": 2,
                    "no_agent_collision_rate": 0.0,
                    "chirp_collision_rate": 0.0,
                    "no_agent_near_collision_rate": 0.0,
                    "chirp_near_collision_rate": 0.0,
                    "cell_type": "zero_zero_tie",
                },
            ]
        )

        summary = safety_gate_interpretation(diagnosis)

        self.assertTrue(summary["efficacy_pass"])
        self.assertFalse(summary["coverage_pass"])
        self.assertEqual(summary["chirp_wins"], 1)
        self.assertEqual(summary["discriminative_cells"], 1)
        self.assertEqual(summary["zero_zero_ties"], 1)
        self.assertIn("hard all-cell safety threshold is not met", summary["interpretation"])

    def test_experiment_runner_can_filter_only_failed_bridge_mappo_pilot_row(self) -> None:
        failed_run_id = "pilot__gauntlet__forced_merge_workzone__d2__bridge_mappo__realistic__seed_42"
        rows = [{"run_id": failed_run_id}, {"run_id": "other"}]
        self.assertEqual(filter_rows_by_run_id(rows, failed_run_id), [{"run_id": failed_run_id}])

    def test_runner_rotates_locked_stale_log_instead_of_crashing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            metrics = run_dir / "metrics.csv"
            log = run_dir / "run.log"
            metrics.write_text("stale", encoding="utf-8")
            log.write_text("locked", encoding="utf-8")
            original_unlink = Path.unlink

            def fake_unlink(path: Path, *args, **kwargs):
                if path.name == "run.log":
                    raise PermissionError("locked")
                return original_unlink(path, *args, **kwargs)

            with unittest.mock.patch.object(Path, "unlink", fake_unlink):
                retry_log = cleanup_stale_artifacts(run_dir)

            self.assertFalse(metrics.exists())
            self.assertTrue(log.exists())
            self.assertTrue(retry_log.name.startswith("run_retry_"))


if __name__ == "__main__":
    unittest.main()
