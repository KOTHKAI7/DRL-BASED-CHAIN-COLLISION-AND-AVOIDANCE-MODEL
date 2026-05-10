from __future__ import annotations

import unittest
from pathlib import Path

import yaml

from scenarios.safety_gauntlet import TRACE_GUIDED_REPAIR_FAMILIES, apply_gauntlet_family
from scripts.run_recoverable_margin_causality_upgrade import (
    ACCEL_VALUES,
    OPTIONAL_DIAGNOSTIC_TRACE_FIELDS,
    TRACE_FIELD_UPGRADE_ENABLED_BY_DEFAULT,
    Action,
    CandidateAction,
    CounterfactualScore,
    EventState,
    TargetLaneEvidence,
    classify_event,
    generate_candidate_actions,
    score_candidate_action,
)
from train import TRACE_COLUMNS
from utils.metric_spec import DEFAULT_THRESHOLD_VALUES, METRIC_DEFINITIONS


class RecoverableMarginCausalityUpgradeTests(unittest.TestCase):
    def test_candidate_generation_includes_required_actions_and_legal_lane_candidates(self) -> None:
        event = _event_state(
            lane=1,
            target_lanes={
                "left": TargetLaneEvidence(front_gap_m=80.0, rear_gap_m=80.0, front_ttc_s=float("inf"), rear_ttc_s=float("inf")),
                "right": TargetLaneEvidence(front_gap_m=80.0, rear_gap_m=80.0, front_ttc_s=float("inf"), rear_ttc_s=float("inf")),
            },
        )

        candidates = generate_candidate_actions(
            event,
            no_agent_action=Action(accel_action=3, lateral_action=0, comm_action=0),
            aeb_action=Action(accel_action=1, lateral_action=0, comm_action=0),
        )
        names = {candidate.action_name for candidate in candidates}

        self.assertTrue(
            {
                "raw_chirp_action",
                "post_shield_action",
                "no_agent_action",
                "heuristic_aeb_ttc_action",
                "maintain_lane_keep",
                "soft_brake_lane_keep",
                "hard_brake_lane_keep",
                "accelerate_lane_keep",
                "legal_lane_change_left",
                "legal_lane_change_right",
            }.issubset(names)
        )

    def test_recoverability_scoring_ranks_collision_or_near_collision_worse_than_safe_action(self) -> None:
        event = _event_state(gap_at_event=30.0, relative_speed_at_event=10.0, ego_speed=20.0)
        hard_brake = CandidateAction("hard_brake_lane_keep", Action(0, 0, 0), "legal")
        accelerate = CandidateAction("accelerate_lane_keep", Action(6, 0, 0), "legal")

        hard_brake_score = score_candidate_action(event, hard_brake, horizon_s=1.5)
        accelerate_score = score_candidate_action(event, accelerate, horizon_s=1.5)

        self.assertTrue(hard_brake_score.safe_action_available)
        self.assertTrue(accelerate_score.predicted_near_collision)
        self.assertGreater(hard_brake_score.recoverability_score, accelerate_score.recoverability_score)

    def test_classification_identifies_policy_recovery_failure(self) -> None:
        classification = classify_event(
            [
                _score("raw_chirp_action", 10.0, safe=False),
                _score("post_shield_action", 60.0, safe=True),
                _score("hard_brake_lane_keep", 80.0, safe=True),
            ],
            event_shield_intervention=False,
            has_unscored_structural_lane_escape=False,
        )

        self.assertEqual(classification, "policy_recovery_failure")

    def test_classification_identifies_shield_projection_failure(self) -> None:
        classification = classify_event(
            [
                _score("raw_chirp_action", 70.0, safe=True),
                _score("post_shield_action", 20.0, safe=False),
                _score("hard_brake_lane_keep", 90.0, safe=True),
            ],
            event_shield_intervention=True,
            has_unscored_structural_lane_escape=False,
        )

        self.assertEqual(classification, "shield_projection_failure")

    def test_classification_identifies_benchmark_too_tight(self) -> None:
        classification = classify_event(
            [
                _score("raw_chirp_action", -50.0, safe=False),
                _score("post_shield_action", -40.0, safe=False),
                _score("hard_brake_lane_keep", -30.0, safe=False),
            ],
            event_shield_intervention=True,
            has_unscored_structural_lane_escape=False,
        )

        self.assertEqual(classification, "benchmark_too_tight")

    def test_classification_identifies_insufficient_counterfactual_evidence(self) -> None:
        classification = classify_event(
            [
                _score("raw_chirp_action", -10.0, safe=False),
                _score("post_shield_action", -5.0, safe=False),
            ],
            event_shield_intervention=True,
            has_unscored_structural_lane_escape=True,
        )

        self.assertEqual(classification, "insufficient_counterfactual_evidence")

    def test_optional_diagnostic_fields_are_disabled_in_normal_evaluation(self) -> None:
        self.assertFalse(TRACE_FIELD_UPGRADE_ENABLED_BY_DEFAULT)
        for field in OPTIONAL_DIAGNOSTIC_TRACE_FIELDS:
            self.assertNotIn(field, TRACE_COLUMNS)

    def test_recoverable_margin_benchmark_parameters_remain_frozen(self) -> None:
        recoverable = apply_gauntlet_family(_base_config(), "recoverable_margin", difficulty=4)

        self.assertNotIn("recoverable_margin", TRACE_GUIDED_REPAIR_FAMILIES)
        self.assertEqual(recoverable["sumo"]["initial_gap_mean_m"], 3.7)
        self.assertEqual(recoverable["sumo"]["initial_gap_min_m"], 3.0)
        self.assertEqual(recoverable["sumo"]["brake_timestep_range"], [10, 32])
        self.assertNotIn("initial_gap_by_index_m", recoverable["sumo"])

    def test_chirp_configs_are_not_changed_by_diagnostic(self) -> None:
        full = yaml.safe_load(Path("configs/chirp_safegraph_full.yaml").read_text(encoding="utf-8"))
        no_shield = yaml.safe_load(Path("configs/chirp_safegraph_no_shield.yaml").read_text(encoding="utf-8"))

        self.assertEqual(full["agent"]["chirp_safegraph"]["learning_rate"], 0.0003)
        self.assertEqual(full["agent"]["chirp_safegraph"]["risk_coef"], 0.4)
        self.assertEqual(full["env"]["flagship"]["comm_action_dim"], 16)
        self.assertTrue(full["env"]["shield"]["enabled"])
        self.assertFalse(no_shield["env"]["shield"]["enabled"])
        self.assertFalse(no_shield["agent"]["chirp_safegraph"]["rich_semantic_comm"])

    def test_metric_definitions_and_thresholds_remain_unchanged(self) -> None:
        self.assertEqual(DEFAULT_THRESHOLD_VALUES["near_collision_ttc_s"], 1.0)
        self.assertEqual(DEFAULT_THRESHOLD_VALUES["ttc_violation_s"], 2.0)
        self.assertEqual(DEFAULT_THRESHOLD_VALUES["unsafe_merge_ttc_s"], 1.5)
        self.assertIn("collision_rate", METRIC_DEFINITIONS)
        self.assertIn("near_collision_rate", METRIC_DEFINITIONS)
        self.assertEqual(float(ACCEL_VALUES[0]), -3.0)
        self.assertEqual(float(ACCEL_VALUES[3]), 0.0)


def _event_state(
    *,
    lane: int = 1,
    gap_at_event: float = 35.0,
    relative_speed_at_event: float = 8.0,
    ego_speed: float = 20.0,
    target_lanes: dict[str, TargetLaneEvidence] | None = None,
) -> EventState:
    return EventState(
        family="recoverable_margin",
        difficulty=4,
        seed=45,
        method="chirp_safegraph_full",
        episode_index=0,
        event_time=1.0,
        event_vehicle="V1",
        leader_vehicle="V0",
        lane=lane,
        gap_at_event=gap_at_event,
        relative_speed_at_event=relative_speed_at_event,
        ego_speed=ego_speed,
        leader_speed=ego_speed - relative_speed_at_event,
        raw_action=Action(accel_action=5, lateral_action=0, comm_action=1),
        post_shield_action=Action(accel_action=0, lateral_action=0, comm_action=0),
        shield_intervention=True,
        legality_mask_applied=False,
        target_lanes=target_lanes or {},
    )


def _score(action_name: str, score: float, *, safe: bool) -> CounterfactualScore:
    return CounterfactualScore(
        candidate=CandidateAction(action_name, Action(3, 0, 0), "legal"),
        horizon_s=1.0,
        predicted_min_ttc=3.0 if safe else 0.5,
        predicted_min_gap=25.0 if safe else 2.0,
        predicted_collision=False,
        predicted_near_collision=not safe,
        predicted_ttc_violation=not safe,
        recoverability_score=score,
        safe_action_available=safe,
        evidence_complete=True,
    )


def _base_config() -> dict:
    return {
        "sumo": {
            "platoon_size_range": [20, 35],
            "brake_timestep_range": [30, 180],
            "sudden_brake_event_count": 3,
            "initial_gap_mean_m": 10.0,
            "initial_gap_std_m": 2.0,
            "initial_gap_min_m": 5.0,
            "initial_gap_max_m": 16.0,
            "vehicle_mix": {"car": 0.60, "truck": 0.25, "motorcycle": 0.15},
        },
        "env": {"flagship": {"packet_age_max_ms": 500.0}},
        "channel": {"latency_ms": [20, 80], "processing_delay_ms": [4, 12], "packet_loss_prob": [0.05, 0.15]},
        "benchmark": {},
    }
