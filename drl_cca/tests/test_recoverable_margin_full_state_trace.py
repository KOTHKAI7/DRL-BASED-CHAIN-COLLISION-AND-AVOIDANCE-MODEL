from __future__ import annotations

import unittest

from scripts.run_recoverable_margin_full_state_causality import (
    Action,
    FullStateEvent,
    LaneEvidence,
    classify_full_state_event,
    generate_full_state_candidates,
    score_full_state_candidate,
)
from scripts.run_recoverable_margin_full_state_trace_diagnostic import _full_state_command, _log_scan_flags
from train import FULL_STATE_TRACE_COLUMNS, TRACE_COLUMNS, _full_state_trace_enabled, _trace_columns_for_config


class RecoverableMarginFullStateTraceTests(unittest.TestCase):
    def test_full_state_trace_logging_is_disabled_by_default(self) -> None:
        config = {"benchmark": {"trace": {"enabled": True}}}

        self.assertFalse(_full_state_trace_enabled(config))
        self.assertEqual(_trace_columns_for_config(config), TRACE_COLUMNS)

    def test_full_state_trace_includes_current_left_and_right_neighbor_columns(self) -> None:
        required = {
            "current_leader_id",
            "current_leader_ttc",
            "current_follower_id",
            "current_follower_ttc",
            "left_lane_exists",
            "left_leader_id",
            "left_leader_ttc",
            "left_follower_id",
            "left_follower_ttc",
            "right_lane_exists",
            "right_leader_id",
            "right_leader_ttc",
            "right_follower_id",
            "right_follower_ttc",
        }

        self.assertTrue(required.issubset(set(FULL_STATE_TRACE_COLUMNS)))
        for column in required:
            self.assertNotIn(column, TRACE_COLUMNS)

    def test_full_state_trace_includes_action_and_enforcement_columns(self) -> None:
        required = {
            "raw_accel_action",
            "raw_lateral_action",
            "raw_comm_action",
            "legality_allowed_actions",
            "legality_block_reason",
            "shield_intervention",
            "shield_reason",
            "post_shield_accel_action",
            "post_shield_lateral_action",
            "post_shield_comm_action",
            "executed_accel_action",
            "executed_lateral_action",
            "executed_comm_action",
        }

        self.assertTrue(required.issubset(set(FULL_STATE_TRACE_COLUMNS)))

    def test_lateral_counterfactual_is_skipped_when_lane_does_not_exist(self) -> None:
        event = _event(left_lane_exists=False, right_lane_exists=False)

        candidates = generate_full_state_candidates(
            event,
            no_agent_action=Action(3, 0, 0),
            aeb_action=Action(1, 0, 1),
        )

        self.assertNotIn("legal_lane_change_left", {candidate.action_name for candidate in candidates})
        self.assertNotIn("illegal_lane_change_left", {candidate.action_name for candidate in candidates})
        self.assertNotIn("legal_lane_change_right", {candidate.action_name for candidate in candidates})
        self.assertNotIn("illegal_lane_change_right", {candidate.action_name for candidate in candidates})

    def test_lateral_counterfactual_is_marked_illegal_when_legality_blocks_it(self) -> None:
        event = _event(
            left_lane_exists=True,
            left_lane=LaneEvidence(front_gap=4.0, rear_gap=50.0, front_ttc=1.0, rear_ttc=float("inf")),
        )

        candidates = generate_full_state_candidates(
            event,
            no_agent_action=Action(3, 0, 0),
            aeb_action=Action(1, 0, 1),
        )
        left = _candidate_by_name(candidates, "illegal_lane_change_left")

        self.assertEqual(left.legality_status, "illegal_target_lane_gap_or_ttc")

    def test_safe_lateral_candidate_is_detected_when_target_lane_gaps_are_sufficient(self) -> None:
        event = _event(
            left_lane_exists=True,
            left_lane=LaneEvidence(front_gap=80.0, rear_gap=80.0, front_ttc=float("inf"), rear_ttc=float("inf")),
        )

        candidates = generate_full_state_candidates(
            event,
            no_agent_action=Action(3, 0, 0),
            aeb_action=Action(1, 0, 1),
        )
        left = _candidate_by_name(candidates, "legal_lane_change_left")
        score = score_full_state_candidate(event, left, horizon_s=1.5)

        self.assertTrue(score.safe_action_available)
        self.assertGreater(score.recoverability_score, 0.0)

    def test_benchmark_too_tight_is_assigned_when_no_candidate_is_safe(self) -> None:
        event = _event(gap=6.0, rel_speed=18.0, left_lane_exists=False, right_lane_exists=False)
        scores = [
            score_full_state_candidate(event, candidate, horizon_s=1.5)
            for candidate in generate_full_state_candidates(
                event,
                no_agent_action=Action(3, 0, 0),
                aeb_action=Action(1, 0, 1),
            )
        ]

        self.assertEqual(classify_full_state_event(event, scores), "benchmark_too_tight")

    def test_policy_recovery_failure_is_assigned_when_safe_candidate_exists_but_raw_is_unsafe(self) -> None:
        event = _event(
            raw_action=Action(6, 0, 1),
            left_lane_exists=True,
            left_lane=LaneEvidence(front_gap=80.0, rear_gap=80.0, front_ttc=float("inf"), rear_ttc=float("inf")),
        )
        candidates = generate_full_state_candidates(
            event,
            no_agent_action=Action(3, 0, 0),
            aeb_action=Action(1, 0, 1),
        )
        scores = [score_full_state_candidate(event, candidate, horizon_s=1.5) for candidate in candidates]

        self.assertEqual(classify_full_state_event(event, scores), "policy_recovery_failure")

    def test_shield_projection_failure_is_assigned_when_projection_worsens_recoverability(self) -> None:
        event = _event(
            raw_action=Action(3, 1, 1),
            post_shield_action=Action(0, 0, 0),
            shield_intervention=True,
            left_lane_exists=True,
            left_lane=LaneEvidence(front_gap=80.0, rear_gap=80.0, front_ttc=float("inf"), rear_ttc=float("inf")),
        )
        candidates = generate_full_state_candidates(
            event,
            no_agent_action=Action(3, 0, 0),
            aeb_action=Action(1, 0, 1),
        )
        scores = [score_full_state_candidate(event, candidate, horizon_s=1.5) for candidate in candidates]

        self.assertEqual(classify_full_state_event(event, scores), "shield_projection_failure")

    def test_normal_evaluation_metrics_are_unchanged_when_trace_flag_is_off(self) -> None:
        self.assertEqual(_trace_columns_for_config({"benchmark": {"trace": {"enabled": False}}}), TRACE_COLUMNS)
        self.assertNotIn("position_x", TRACE_COLUMNS)
        self.assertNotIn("left_leader_ttc", TRACE_COLUMNS)
        self.assertNotIn("shield_reason", TRACE_COLUMNS)

    def test_full_state_trace_runner_uses_recoverable_margin_full_state_flag_only(self) -> None:
        command = _full_state_command("chirp_safegraph_full", 45, "unit_run")

        self.assertIn("benchmark.family=recoverable_margin", command)
        self.assertIn("benchmark.difficulty=4", command)
        self.assertIn("benchmark.trace.enabled=true", command)
        self.assertIn("benchmark.trace.full_state_enabled=true", command)
        self.assertNotIn("hardened_confirmatory", command)
        self.assertNotIn("hardened_smoke", command)

    def test_log_scan_flags_route_build_traci_and_invalid_route_errors(self) -> None:
        flags = _log_scan_flags("failed to build route\nTraCIException\ninvalid route id")

        self.assertTrue(flags["route_build_error"])
        self.assertTrue(flags["traci_error"])
        self.assertTrue(flags["invalid_route"])


def _candidate_by_name(candidates, name: str):
    for candidate in candidates:
        if candidate.action_name == name:
            return candidate
    raise AssertionError(f"Missing candidate: {name}")


def _event(
    *,
    gap: float = 18.0,
    rel_speed: float = 18.0,
    raw_action: Action | None = None,
    post_shield_action: Action | None = None,
    shield_intervention: bool = False,
    left_lane_exists: bool = False,
    right_lane_exists: bool = False,
    left_lane: LaneEvidence | None = None,
    right_lane: LaneEvidence | None = None,
) -> FullStateEvent:
    ego_speed = 24.0
    return FullStateEvent(
        family="recoverable_margin",
        difficulty=4,
        seed=45,
        method="chirp_safegraph_full",
        episode_index=0,
        event_time=1.5,
        event_vehicle="V1",
        lane_index=1,
        gap=gap,
        relative_speed=rel_speed,
        ego_speed=ego_speed,
        leader_speed=ego_speed - rel_speed,
        raw_action=raw_action or Action(6, 0, 1),
        post_shield_action=post_shield_action or Action(0, 0, 0),
        shield_intervention=shield_intervention,
        left_lane_exists=left_lane_exists,
        right_lane_exists=right_lane_exists,
        left_lane=left_lane,
        right_lane=right_lane,
    )


if __name__ == "__main__":
    unittest.main()
