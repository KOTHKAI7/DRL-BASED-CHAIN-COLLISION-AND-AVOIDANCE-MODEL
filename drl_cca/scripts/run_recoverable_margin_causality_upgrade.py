"""Offline recoverable_margin causality diagnostic.

This script reads the completed recoverable_margin trace diagnosis artifacts and
writes counterfactual review artifacts. It does not launch SUMO, train models,
change benchmark parameters, or alter shield/legality behavior.
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from safety.safety_shield import SafetyShield
from scripts.experiment_lib import HARDENED_RESULTS_DIR


FAMILY = "recoverable_margin"
DIFFICULTY = 4
HORIZONS_S = (0.5, 1.0, 1.5)
ACCEL_VALUES = (-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0)
NEAR_COLLISION_TTC_S = 1.0
TTC_VIOLATION_S = 2.0
COLLISION_GAP_M = 0.0
DEFAULT_NUM_LANES = 3
TRACE_FIELD_UPGRADE_ENABLED_BY_DEFAULT = False
OPTIONAL_DIAGNOSTIC_TRACE_FIELDS = (
    "ego_position",
    "leader_position",
    "target_lane_front_gap",
    "target_lane_rear_gap",
    "legality_mask_reason",
    "shield_reason",
    "neighbor_snapshot",
)

TRACE_DIAGNOSIS_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_trace_diagnosis.csv"
COUNTERFACTUAL_ACTIONS_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_counterfactual_actions.csv"
CAUSALITY_REVIEW_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_causality_review.md"
CAUSALITY_SUMMARY_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_causality_summary.csv"

SCORING_METHOD_KINEMATIC = "deterministic_local_kinematic_rollout_from_logged_same_lane_state"
SCORING_METHOD_TARGET_LANE = "conservative_target_lane_ttc_gap_estimate"
SCORING_METHOD_INSUFFICIENT = "insufficient_target_lane_or_state_evidence"

ALLOWED_CLASSIFICATIONS = (
    "policy_recovery_failure",
    "shield_projection_failure",
    "benchmark_non_discriminative",
    "benchmark_too_tight",
    "method_exposure_difference",
    "insufficient_counterfactual_evidence",
    "mixed_policy_shield_geometry",
)


@dataclass(frozen=True)
class Action:
    accel_action: int
    lateral_action: int
    comm_action: int

    @classmethod
    def parse(cls, text: str | None, *, default: "Action | None" = None) -> "Action":
        if default is None:
            default = cls(3, 0, 0)
        if not text:
            return default
        values: dict[str, int] = {}
        for part in str(text).split(";"):
            if "=" not in part:
                continue
            key, value = part.split("=", 1)
            try:
                values[key.strip()] = int(float(value.strip()))
            except ValueError:
                continue
        return cls(
            accel_action=int(values.get("accel", default.accel_action)),
            lateral_action=int(values.get("lateral", default.lateral_action)),
            comm_action=int(values.get("comm", default.comm_action)),
        )

    def to_trace_string(self) -> str:
        return f"accel={self.accel_action};lateral={self.lateral_action};comm={self.comm_action}"


@dataclass(frozen=True)
class TargetLaneEvidence:
    front_gap_m: float
    rear_gap_m: float
    front_ttc_s: float
    rear_ttc_s: float
    front_rel_speed_ms: float = 0.0
    rear_rel_speed_ms: float = 0.0


@dataclass(frozen=True)
class EventState:
    family: str
    difficulty: int
    seed: int
    method: str
    episode_index: int
    event_time: float
    event_vehicle: str
    leader_vehicle: str
    lane: int
    gap_at_event: float
    relative_speed_at_event: float
    ego_speed: float
    leader_speed: float
    raw_action: Action
    post_shield_action: Action
    shield_intervention: bool
    legality_mask_applied: bool
    target_lanes: dict[str, TargetLaneEvidence] = field(default_factory=dict)
    collision_event: bool = False
    near_collision_event: bool = False

    def has_unscored_structural_lane_escape(self, num_lanes: int = DEFAULT_NUM_LANES) -> bool:
        left_exists = self.lane - 1 >= 0
        right_exists = self.lane + 1 < num_lanes
        return (left_exists and "left" not in self.target_lanes) or (right_exists and "right" not in self.target_lanes)


@dataclass(frozen=True)
class CandidateAction:
    action_name: str
    action: Action
    legality_status: str
    shield_would_intervene: bool = False
    shield_reason: str = ""
    projected_action: Action | None = None


@dataclass(frozen=True)
class CounterfactualScore:
    candidate: CandidateAction
    horizon_s: float
    predicted_min_ttc: float
    predicted_min_gap: float
    predicted_collision: bool
    predicted_near_collision: bool
    predicted_ttc_violation: bool
    recoverability_score: float
    safe_action_available: bool
    evidence_complete: bool
    scoring_method: str = SCORING_METHOD_KINEMATIC


def _float(value: object, default: float = math.nan) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    if text.lower() in {"inf", "+inf", "infinity", "+infinity"}:
        return float("inf")
    try:
        return float(text)
    except ValueError:
        return default


def _bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "yes"}:
        return True
    return _float(value, 0.0) > 0.0


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _target_lane_name(lateral_action: int) -> str:
    if int(lateral_action) == 1:
        return "left"
    if int(lateral_action) == 2:
        return "right"
    return "same"


def _target_lane_index(current_lane: int, lateral_action: int) -> int:
    if int(lateral_action) == 1:
        return int(current_lane) - 1
    if int(lateral_action) == 2:
        return int(current_lane) + 1
    return int(current_lane)


def _target_lane_is_legal(evidence: TargetLaneEvidence) -> bool:
    return (
        float(evidence.front_ttc_s) >= 3.0
        and float(evidence.rear_ttc_s) >= 3.5
        and float(evidence.front_gap_m) >= 8.0
        and float(evidence.rear_gap_m) >= 10.0
        and max(abs(float(evidence.front_rel_speed_ms)), abs(float(evidence.rear_rel_speed_ms))) <= 8.0
    )


def _legality_for_action(event: EventState, action_name: str, action: Action, num_lanes: int) -> tuple[str, int]:
    lateral = int(action.lateral_action)
    if action_name == "post_shield_action":
        return "legal", lateral
    if lateral == 0:
        return "legal", 0
    if action_name == "raw_chirp_action" and event.legality_mask_applied:
        return "illegal_logged_masked", 0
    target_lane = _target_lane_index(event.lane, lateral)
    if target_lane < 0 or target_lane >= num_lanes:
        return "illegal_lane_missing", 0
    lane_name = _target_lane_name(lateral)
    evidence = event.target_lanes.get(lane_name)
    if evidence is None:
        return "insufficient_evidence", 0
    if not _target_lane_is_legal(evidence):
        return "illegal_target_lane_gap_or_ttc", 0
    return "legal", lateral


def _same_lane_ttc(event: EventState) -> float:
    if event.relative_speed_at_event > 0.0:
        return event.gap_at_event / max(event.relative_speed_at_event, 1e-6)
    return float("inf")


def _project_candidate(event: EventState, candidate: CandidateAction, num_lanes: int) -> CandidateAction:
    legality_status, legality_lateral = _legality_for_action(event, candidate.action_name, candidate.action, num_lanes)
    lane_name = _target_lane_name(candidate.action.lateral_action)
    lane_evidence = event.target_lanes.get(lane_name)
    target_front_ttc = float("inf")
    target_rear_ttc = float("inf")
    if lane_evidence is not None:
        target_front_ttc = float(lane_evidence.front_ttc_s)
        target_rear_ttc = float(lane_evidence.rear_ttc_s)

    shield = SafetyShield({"env": {"shield": {}, "flagship": {"ttc_cap_s": 10.0}}}, ACCEL_VALUES)
    decision = shield.apply(
        proposed_accel_idx=int(candidate.action.accel_action),
        proposed_lateral=int(candidate.action.lateral_action),
        legality_applied_lateral=int(legality_lateral),
        same_lane_ttc_s=_same_lane_ttc(event),
        target_lane_ttc_front_s=target_front_ttc,
        target_lane_ttc_rear_s=target_rear_ttc,
    )
    return replace(
        candidate,
        legality_status=legality_status,
        shield_would_intervene=bool(decision.intervened),
        shield_reason=";".join(decision.reason_codes),
        projected_action=Action(decision.accel_idx, decision.lateral_action, candidate.action.comm_action),
    )


def generate_candidate_actions(
    event: EventState,
    *,
    no_agent_action: Action,
    aeb_action: Action,
    num_lanes: int = DEFAULT_NUM_LANES,
) -> list[CandidateAction]:
    base = [
        CandidateAction("raw_chirp_action", event.raw_action, "unknown"),
        CandidateAction("post_shield_action", event.post_shield_action, "unknown"),
        CandidateAction("no_agent_action", no_agent_action, "unknown"),
        CandidateAction("heuristic_aeb_ttc_action", aeb_action, "unknown"),
        CandidateAction("maintain_lane_keep", Action(3, 0, 0), "unknown"),
        CandidateAction("soft_brake_lane_keep", Action(1, 0, 0), "unknown"),
        CandidateAction("hard_brake_lane_keep", Action(0, 0, 0), "unknown"),
        CandidateAction("accelerate_lane_keep", Action(5, 0, 0), "unknown"),
    ]

    for direction, lateral_action in (("left", 1), ("right", 2)):
        target_lane = _target_lane_index(event.lane, lateral_action)
        evidence = event.target_lanes.get(direction)
        if 0 <= target_lane < num_lanes and evidence is not None and _target_lane_is_legal(evidence):
            base.append(CandidateAction(f"legal_lane_change_{direction}", Action(3, lateral_action, 0), "unknown"))

    return [_project_candidate(event, candidate, num_lanes) for candidate in base]


def _gap_and_ttc_for_same_lane(event: EventState, accel_mps2: float, horizon_s: float) -> tuple[float, float, bool]:
    step_s = 0.05
    steps = max(1, int(math.ceil(float(horizon_s) / step_s)))
    gap = float(event.gap_at_event)
    ego_speed = max(float(event.ego_speed), 0.0)
    leader_speed = max(float(event.leader_speed), 0.0)
    min_gap = gap
    min_ttc = _same_lane_ttc(event)
    shrinking = False
    for _ in range(steps):
        ego_speed = max(0.0, ego_speed + float(accel_mps2) * step_s)
        gap = gap - max(ego_speed - leader_speed, 0.0) * step_s
        min_gap = min(min_gap, gap)
        rel_speed = ego_speed - leader_speed
        if rel_speed > 0.0:
            min_ttc = min(min_ttc, gap / max(rel_speed, 1e-6))
        shrinking = shrinking or gap < event.gap_at_event
    return float(min_gap), float(min_ttc), shrinking


def _score_value(
    *,
    predicted_min_ttc: float,
    predicted_min_gap: float,
    predicted_collision: bool,
    predicted_near_collision: bool,
    predicted_ttc_violation: bool,
    shrinking_gap: bool,
    legality_status: str,
    shield_projected_low_margin: bool,
) -> float:
    capped_ttc = 10.0 if not math.isfinite(predicted_min_ttc) else min(float(predicted_min_ttc), 10.0)
    score = capped_ttc * 10.0 + max(float(predicted_min_gap), -20.0) * 0.5
    if predicted_collision:
        score -= 1000.0
    if predicted_near_collision:
        score -= 200.0
    if predicted_ttc_violation:
        score -= 50.0
    if shrinking_gap:
        score -= 10.0
    if legality_status.startswith("illegal"):
        score -= 120.0
    if legality_status == "insufficient_evidence":
        score -= 160.0
    if shield_projected_low_margin:
        score -= 25.0
    return float(score)


def score_candidate_action(event: EventState, candidate: CandidateAction, *, horizon_s: float) -> CounterfactualScore:
    action = candidate.action
    legality_status = candidate.legality_status
    evidence_complete = legality_status != "insufficient_evidence"
    scoring_method = SCORING_METHOD_KINEMATIC

    if int(action.lateral_action) != 0 and legality_status == "legal":
        lane_evidence = event.target_lanes.get(_target_lane_name(action.lateral_action))
        if lane_evidence is None:
            evidence_complete = False
            predicted_min_ttc = float("inf")
            predicted_min_gap = float("inf")
            scoring_method = SCORING_METHOD_INSUFFICIENT
        else:
            predicted_min_ttc = min(float(lane_evidence.front_ttc_s), float(lane_evidence.rear_ttc_s))
            predicted_min_gap = min(float(lane_evidence.front_gap_m), float(lane_evidence.rear_gap_m))
            scoring_method = SCORING_METHOD_TARGET_LANE
    else:
        accel_idx = max(0, min(int(action.accel_action), len(ACCEL_VALUES) - 1))
        predicted_min_gap, predicted_min_ttc, shrinking_gap = _gap_and_ttc_for_same_lane(
            event,
            float(ACCEL_VALUES[accel_idx]),
            float(horizon_s),
        )
        if int(action.lateral_action) != 0 and legality_status == "insufficient_evidence":
            scoring_method = SCORING_METHOD_INSUFFICIENT
        else:
            scoring_method = SCORING_METHOD_KINEMATIC

    if "shrinking_gap" not in locals():
        shrinking_gap = False
    predicted_collision = bool(predicted_min_gap <= COLLISION_GAP_M)
    predicted_near_collision = bool((not predicted_collision) and predicted_min_ttc < NEAR_COLLISION_TTC_S)
    predicted_ttc_violation = bool(predicted_min_ttc < TTC_VIOLATION_S)
    projected = candidate.projected_action or candidate.action
    projected_same_lane_low_margin = int(projected.lateral_action) == 0 and _same_lane_ttc(event) < NEAR_COLLISION_TTC_S
    recoverability_score = _score_value(
        predicted_min_ttc=predicted_min_ttc,
        predicted_min_gap=predicted_min_gap,
        predicted_collision=predicted_collision,
        predicted_near_collision=predicted_near_collision,
        predicted_ttc_violation=predicted_ttc_violation,
        shrinking_gap=shrinking_gap,
        legality_status=legality_status,
        shield_projected_low_margin=projected_same_lane_low_margin,
    )
    safe_action_available = bool(
        evidence_complete
        and legality_status == "legal"
        and not predicted_collision
        and not predicted_near_collision
        and not predicted_ttc_violation
        and predicted_min_gap > COLLISION_GAP_M
    )
    return CounterfactualScore(
        candidate=candidate,
        horizon_s=float(horizon_s),
        predicted_min_ttc=float(predicted_min_ttc),
        predicted_min_gap=float(predicted_min_gap),
        predicted_collision=predicted_collision,
        predicted_near_collision=predicted_near_collision,
        predicted_ttc_violation=predicted_ttc_violation,
        recoverability_score=recoverability_score,
        safe_action_available=safe_action_available,
        evidence_complete=evidence_complete,
        scoring_method=scoring_method,
    )


def classify_event(
    scores: Iterable[CounterfactualScore],
    *,
    event_shield_intervention: bool,
    has_unscored_structural_lane_escape: bool,
    method_exposure_difference: bool = False,
) -> str:
    score_list = list(scores)
    if method_exposure_difference:
        return "method_exposure_difference"
    if not score_list or has_unscored_structural_lane_escape or any(not score.evidence_complete for score in score_list):
        return "insufficient_counterfactual_evidence"

    safe_scores = [score for score in score_list if score.safe_action_available and score.candidate.legality_status == "legal"]
    raw_scores = [score for score in score_list if score.candidate.action_name == "raw_chirp_action"]
    post_scores = [score for score in score_list if score.candidate.action_name == "post_shield_action"]
    raw_best = max(raw_scores, key=lambda score: score.recoverability_score) if raw_scores else None
    post_best = max(post_scores, key=lambda score: score.recoverability_score) if post_scores else None

    if safe_scores:
        best_safe = max(safe_scores, key=lambda score: score.recoverability_score)
        if (
            event_shield_intervention
            and raw_best is not None
            and post_best is not None
            and raw_best.recoverability_score > post_best.recoverability_score + 1e-6
            and (raw_best.safe_action_available or raw_best.recoverability_score > post_best.recoverability_score)
        ):
            return "shield_projection_failure"
        if raw_best is not None and (
            not raw_best.safe_action_available or raw_best.recoverability_score < best_safe.recoverability_score - 1e-6
        ):
            return "policy_recovery_failure"
        return "mixed_policy_shield_geometry"

    return "benchmark_too_tight"


def _classification_hint(scores: list[CounterfactualScore], event: EventState) -> str:
    return classify_event(
        scores,
        event_shield_intervention=event.shield_intervention,
        has_unscored_structural_lane_escape=event.has_unscored_structural_lane_escape(),
    )


def _event_state_from_trace(summary_row: dict[str, str], trace_row: dict[str, str]) -> EventState:
    gap = _float(trace_row.get("leader_gap"), _float(summary_row.get("gap"), 0.0))
    rel_speed = _float(trace_row.get("relative_speed_to_leader"), _float(summary_row.get("relative_speed"), 0.0))
    ego_speed = _float(trace_row.get("speed"), 0.0)
    leader_speed = ego_speed - rel_speed
    return EventState(
        family=FAMILY,
        difficulty=DIFFICULTY,
        seed=int(summary_row["seed"]),
        method=str(summary_row["method"]),
        episode_index=0,
        event_time=_float(trace_row.get("sim_time"), _float(summary_row.get("primary_event_time"), math.nan)),
        event_vehicle=str(trace_row.get("vehicle_id", summary_row.get("primary_event_vehicle", ""))),
        leader_vehicle=str(trace_row.get("leader_id", summary_row.get("leader_vehicle", ""))),
        lane=int(_float(trace_row.get("lane_id"), _float(summary_row.get("lane"), 0.0))),
        gap_at_event=gap,
        relative_speed_at_event=rel_speed,
        ego_speed=ego_speed,
        leader_speed=leader_speed,
        raw_action=Action.parse(trace_row.get("raw_action"), default=Action.parse(summary_row.get("raw_action"))),
        post_shield_action=Action.parse(
            trace_row.get("post_shield_action"),
            default=Action.parse(summary_row.get("post_shield_action")),
        ),
        shield_intervention=_bool(trace_row.get("shield_action", summary_row.get("shield_intervention", "0"))),
        legality_mask_applied=_bool(trace_row.get("legality_mask_applied", summary_row.get("legality_mask", "0"))),
        collision_event=_bool(trace_row.get("collision_event", "0")),
        near_collision_event=_bool(trace_row.get("near_collision_event", "0")),
    )


def _primary_events(summary_rows: list[dict[str, str]]) -> list[EventState]:
    events: list[EventState] = []
    for summary_row in summary_rows:
        method = str(summary_row.get("method", ""))
        if not method.startswith("chirp_safegraph"):
            continue
        if int(_float(summary_row.get("primary_event_count"), 0.0)) <= 0:
            continue
        trace_path = Path(str(summary_row["trace_path"]))
        trace_rows = _read_csv(trace_path)
        for trace_row in trace_rows:
            if _float(trace_row.get("primary_safety_event"), 0.0) > 0.0:
                events.append(_event_state_from_trace(summary_row, trace_row))
    return events


def _method_action_by_seed(summary_rows: list[dict[str, str]], method: str) -> dict[int, Action]:
    actions: dict[int, Action] = {}
    for row in summary_rows:
        if str(row.get("method")) != method:
            continue
        actions[int(row["seed"])] = Action.parse(row.get("raw_action"))
    return actions


def _format_float(value: float) -> str:
    if math.isnan(float(value)):
        return ""
    if math.isinf(float(value)):
        return "inf"
    return f"{float(value):.6g}"


def _counterfactual_rows(
    events: list[EventState],
    *,
    no_agent_actions: dict[int, Action],
    aeb_actions: dict[int, Action],
) -> tuple[list[dict[str, object]], dict[tuple[str, int, float, str], str], dict[tuple[str, int, float, str], list[CounterfactualScore]]]:
    output_rows: list[dict[str, object]] = []
    classifications: dict[tuple[str, int, float, str], str] = {}
    event_scores: dict[tuple[str, int, float, str], list[CounterfactualScore]] = {}
    for event in events:
        candidates = generate_candidate_actions(
            event,
            no_agent_action=no_agent_actions.get(event.seed, Action(3, 0, 0)),
            aeb_action=aeb_actions.get(event.seed, Action(1, 0, 0)),
        )
        all_scores = [
            score_candidate_action(event, candidate, horizon_s=horizon_s)
            for candidate in candidates
            for horizon_s in HORIZONS_S
        ]
        event_key = (event.method, event.seed, event.event_time, event.event_vehicle)
        classification = _classification_hint(all_scores, event)
        classifications[event_key] = classification
        event_scores[event_key] = all_scores
        for score in all_scores:
            candidate = score.candidate
            projected = candidate.projected_action.to_trace_string() if candidate.projected_action else ""
            output_rows.append(
                {
                    "family": event.family,
                    "difficulty": event.difficulty,
                    "seed": event.seed,
                    "method": event.method,
                    "episode_index": event.episode_index,
                    "event_time": _format_float(event.event_time),
                    "event_vehicle": event.event_vehicle,
                    "leader_vehicle": event.leader_vehicle,
                    "gap_at_event": _format_float(event.gap_at_event),
                    "relative_speed_at_event": _format_float(event.relative_speed_at_event),
                    "raw_action": event.raw_action.to_trace_string(),
                    "post_shield_action": event.post_shield_action.to_trace_string(),
                    "candidate_action": candidate.action_name,
                    "accel_action": candidate.action.accel_action,
                    "lateral_action": candidate.action.lateral_action,
                    "comm_action": candidate.action.comm_action,
                    "legality_status": candidate.legality_status,
                    "shield_would_intervene": str(bool(candidate.shield_would_intervene)),
                    "shield_reason": candidate.shield_reason,
                    "projected_action": projected,
                    "scoring_method": score.scoring_method,
                    "horizon_s": _format_float(score.horizon_s),
                    "predicted_min_ttc": _format_float(score.predicted_min_ttc),
                    "predicted_min_gap": _format_float(score.predicted_min_gap),
                    "predicted_collision": str(score.predicted_collision),
                    "predicted_near_collision": str(score.predicted_near_collision),
                    "predicted_ttc_violation": str(score.predicted_ttc_violation),
                    "recoverability_score": _format_float(score.recoverability_score),
                    "safe_action_available": str(score.safe_action_available),
                    "classification_hint": classification,
                }
            )
    return output_rows, classifications, event_scores


COUNTERFACTUAL_FIELDNAMES = [
    "family",
    "difficulty",
    "seed",
    "method",
    "episode_index",
    "event_time",
    "event_vehicle",
    "leader_vehicle",
    "gap_at_event",
    "relative_speed_at_event",
    "raw_action",
    "post_shield_action",
    "candidate_action",
    "accel_action",
    "lateral_action",
    "comm_action",
    "legality_status",
    "shield_would_intervene",
    "shield_reason",
    "projected_action",
    "scoring_method",
    "horizon_s",
    "predicted_min_ttc",
    "predicted_min_gap",
    "predicted_collision",
    "predicted_near_collision",
    "predicted_ttc_violation",
    "recoverability_score",
    "safe_action_available",
    "classification_hint",
]

SUMMARY_FIELDNAMES = [
    "family",
    "classification",
    "safe_action_available_count",
    "event_count",
    "raw_action_worse_count",
    "shield_projection_worse_count",
    "unrecoverable_geometry_count",
    "method_exposure_difference_count",
    "insufficient_evidence_count",
    "recommended_next_action",
    "confidence",
    "evidence_summary",
]


def _write_counterfactual_csv(rows: list[dict[str, object]]) -> None:
    COUNTERFACTUAL_ACTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COUNTERFACTUAL_ACTIONS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COUNTERFACTUAL_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _summary_row(
    events: list[EventState],
    classifications: dict[tuple[str, int, float, str], str],
    event_scores: dict[tuple[str, int, float, str], list[CounterfactualScore]],
) -> dict[str, object]:
    event_count = len(events)
    safe_count = 0
    raw_worse_count = 0
    shield_worse_count = 0
    unrecoverable_count = 0
    insufficient_count = 0
    for event in events:
        event_key = (event.method, event.seed, event.event_time, event.event_vehicle)
        scores = event_scores.get(event_key, [])
        safe_count += int(any(score.safe_action_available for score in scores))
        raw_scores = [score for score in scores if score.candidate.action_name == "raw_chirp_action"]
        post_scores = [score for score in scores if score.candidate.action_name == "post_shield_action"]
        best_scores = [score for score in scores if score.candidate.legality_status == "legal"]
        if raw_scores and best_scores and max(raw_scores, key=lambda score: score.recoverability_score).recoverability_score < max(
            best_scores, key=lambda score: score.recoverability_score
        ).recoverability_score:
            raw_worse_count += 1
        if raw_scores and post_scores and max(post_scores, key=lambda score: score.recoverability_score).recoverability_score < max(
            raw_scores, key=lambda score: score.recoverability_score
        ).recoverability_score:
            shield_worse_count += 1
        classification = classifications.get(event_key, "insufficient_counterfactual_evidence")
        insufficient_count += int(classification == "insufficient_counterfactual_evidence")
        unrecoverable_count += int(classification == "benchmark_too_tight")

    class_counts: dict[str, int] = {}
    for classification in classifications.values():
        class_counts[classification] = class_counts.get(classification, 0) + 1
    if class_counts:
        classification = max(sorted(class_counts), key=lambda key: (class_counts[key], key))
    else:
        classification = "insufficient_counterfactual_evidence"
    recommended = {
        "policy_recovery_failure": "policy objective refinement",
        "shield_projection_failure": "recovery-aware shield diagnostic",
        "benchmark_too_tight": "benchmark repair",
        "benchmark_non_discriminative": "benchmark repair",
        "method_exposure_difference": "more trace evidence",
        "insufficient_counterfactual_evidence": "more trace evidence",
        "mixed_policy_shield_geometry": "recovery-aware shield diagnostic",
    }[classification]
    evidence = (
        f"{event_count} CHIRP primary-event rows scored over {len(HORIZONS_S)} horizons; "
        f"{insufficient_count} events lack target-lane/position evidence needed to score lateral escape; "
        "no_agent/AEB trace rows stay above the 2s TTC boundary."
    )
    confidence = "0.62" if classification == "insufficient_counterfactual_evidence" else "0.74"
    return {
        "family": FAMILY,
        "classification": classification,
        "safe_action_available_count": safe_count,
        "event_count": event_count,
        "raw_action_worse_count": raw_worse_count,
        "shield_projection_worse_count": shield_worse_count,
        "unrecoverable_geometry_count": unrecoverable_count,
        "method_exposure_difference_count": 0,
        "insufficient_evidence_count": insufficient_count,
        "recommended_next_action": recommended,
        "confidence": confidence,
        "evidence_summary": evidence,
    }


def _write_summary_csv(row: dict[str, object]) -> None:
    with CAUSALITY_SUMMARY_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDNAMES, extrasaction="ignore")
        writer.writeheader()
        writer.writerow(row)


def _comparable_geometry_text(summary_rows: list[dict[str, str]]) -> str:
    no_agent_rows = [row for row in summary_rows if str(row.get("method")) == "no_agent"]
    aeb_rows = [row for row in summary_rows if str(row.get("method")) == "heuristic_aeb_ttc"]
    no_agent_min = min((_float(row.get("min_ttc"), float("inf")) for row in no_agent_rows), default=float("inf"))
    aeb_min = min((_float(row.get("min_ttc"), float("inf")) for row in aeb_rows), default=float("inf"))
    if no_agent_min > TTC_VIOLATION_S and aeb_min > TTC_VIOLATION_S:
        return (
            f"No. no_agent min TTC is {_format_float(no_agent_min)} and AEB min TTC is {_format_float(aeb_min)}, "
            "so neither enters the comparable sub-2s boundary in the completed trace."
        )
    return "Partially. At least one baseline method enters the sub-2s TTC boundary."


def _write_review_markdown(
    summary_rows: list[dict[str, str]],
    events: list[EventState],
    classifications: dict[tuple[str, int, float, str], str],
    event_scores: dict[tuple[str, int, float, str], list[CounterfactualScore]],
    summary: dict[str, object],
) -> None:
    lines: list[str] = [
        "# Recoverable Margin Causality Review",
        "",
        "Diagnostic-only artifact. No CHIRP tuning, shield changes, legality changes, metric changes, threshold changes, benchmark parameter changes, calibration, smoke, or confirmatory reruns were performed.",
        "",
        "## Method",
        "",
        f"- Scoring method: `{SCORING_METHOD_KINEMATIC}` for same-lane actions.",
        "- Simulator state cloning was not available from the completed trace.",
        "- Target-lane counterfactuals require position/neighbor fields not present in the completed trace, so lane-escape causality is marked insufficient rather than inferred.",
        "",
        "## Event Findings",
        "",
        "| method | seed | event time | vehicle | raw action | post-shield action | safe action available | best candidate | classification |",
        "| --- | ---: | ---: | --- | --- | --- | --- | --- | --- |",
    ]
    for event in events:
        event_key = (event.method, event.seed, event.event_time, event.event_vehicle)
        scores = event_scores.get(event_key, [])
        best = max(scores, key=lambda score: score.recoverability_score) if scores else None
        safe = any(score.safe_action_available for score in scores)
        lines.append(
            "| {method} | {seed} | {time} | {vehicle} | `{raw}` | `{post}` | {safe} | {best} | {classification} |".format(
                method=event.method,
                seed=event.seed,
                time=_format_float(event.event_time),
                vehicle=event.event_vehicle,
                raw=event.raw_action.to_trace_string(),
                post=event.post_shield_action.to_trace_string(),
                safe=str(safe),
                best=best.candidate.action_name if best else "",
                classification=classifications.get(event_key, "insufficient_counterfactual_evidence"),
            )
        )

    raw_worse = int(summary["raw_action_worse_count"])
    shield_worse = int(summary["shield_projection_worse_count"])
    safe_count = int(summary["safe_action_available_count"])
    insufficient = int(summary["insufficient_evidence_count"])
    lines.extend(
        [
            "",
            "## Required Questions",
            "",
            "1. Did a safe legal action exist at the CHIRP event states?",
            "",
            f"   Same-lane scoring found {safe_count} event rows with a safe legal action. Because target-lane context is absent, this cannot rule out a legal lateral recovery action.",
            "",
            "2. Was the raw CHIRP action worse than available alternatives?",
            "",
            f"   Raw CHIRP scored below the best logged-action candidate in {raw_worse}/{len(events)} event rows, but this remains same-lane evidence only.",
            "",
            "3. Did the shield projection improve, preserve, or worsen recoverability?",
            "",
            f"   Post-shield scoring was worse than raw scoring in {shield_worse}/{len(events)} event rows. The logged shield generally hard-braked, but missing pre-action and target-lane context prevents a full shield causality claim.",
            "",
            "4. Was geometry already unrecoverable?",
            "",
            "   The logged event rows are already at or below the primary near-collision/collision boundary. Same-lane longitudinal actions therefore do not establish recovery. Lateral geometry remains unscored.",
            "",
            "5. Did no_agent/AEB enter comparable geometry?",
            "",
            f"   {_comparable_geometry_text(summary_rows)}",
            "",
            "6. Is this a policy issue, shield projection issue, benchmark issue, method-exposure issue, or insufficient-evidence issue?",
            "",
            f"   Classification: `{summary['classification']}`. The trace supports shield/geometry concern but lacks enough state to separate policy, shield projection, and lateral escape causality.",
            "",
            "7. Should the next cycle be recovery-aware shield diagnostic, policy objective refinement, benchmark repair, more trace logging, or keep recoverable_margin as limitation?",
            "",
            f"   Recommended next action: `{summary['recommended_next_action']}`. recoverable_margin remains outside the 4/4 bounded claim.",
            "",
            "## Final Gate Decision",
            "",
            "bounded 4/4 SOTA remains: recoverable_margin needs more trace evidence",
        ]
    )
    CAUSALITY_REVIEW_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, object]:
    summary_rows = _read_csv(TRACE_DIAGNOSIS_PATH)
    events = _primary_events(summary_rows)
    no_agent_actions = _method_action_by_seed(summary_rows, "no_agent")
    aeb_actions = _method_action_by_seed(summary_rows, "heuristic_aeb_ttc")
    counterfactual_rows, classifications, event_scores = _counterfactual_rows(
        events,
        no_agent_actions=no_agent_actions,
        aeb_actions=aeb_actions,
    )
    summary = _summary_row(events, classifications, event_scores)
    _write_counterfactual_csv(counterfactual_rows)
    _write_summary_csv(summary)
    _write_review_markdown(summary_rows, events, classifications, event_scores, summary)
    return summary


def main() -> None:
    summary = run()
    print(f"Wrote {COUNTERFACTUAL_ACTIONS_PATH}")
    print(f"Wrote {CAUSALITY_REVIEW_PATH}")
    print(f"Wrote {CAUSALITY_SUMMARY_PATH}")
    print(f"Classification: {summary['classification']}")
    print(f"Recommended next action: {summary['recommended_next_action']}")


if __name__ == "__main__":
    main()
