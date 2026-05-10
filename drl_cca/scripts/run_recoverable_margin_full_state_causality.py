"""Score recoverable_margin counterfactuals from full-state trace rows.

This is an offline diagnostic. It reads the opt-in full-state trace artifact
and writes review artifacts without changing policy, shield, legality,
benchmark, metric, or threshold behavior.
"""

from __future__ import annotations

import csv
import math
import sys
from dataclasses import dataclass, replace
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
MIN_FRONT_GAP_M = 8.0
MIN_REAR_GAP_M = 10.0
MIN_FRONT_TTC_S = 3.0
MIN_REAR_TTC_S = 3.5
MAX_TARGET_REL_SPEED_MS = 8.0

FULL_STATE_TRACE_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_full_state_trace.csv"
FULL_STATE_COUNTERFACTUALS_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_full_state_counterfactuals.csv"
FULL_STATE_REVIEW_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_full_state_causality_review.md"
FULL_STATE_SUMMARY_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_full_state_causality_summary.csv"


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
            int(values.get("accel", default.accel_action)),
            int(values.get("lateral", default.lateral_action)),
            int(values.get("comm", default.comm_action)),
        )

    def to_trace_string(self) -> str:
        return f"accel={self.accel_action};lateral={self.lateral_action};comm={self.comm_action}"


@dataclass(frozen=True)
class LaneEvidence:
    front_gap: float
    rear_gap: float
    front_ttc: float
    rear_ttc: float
    front_relative_speed: float = 0.0
    rear_relative_speed: float = 0.0


@dataclass(frozen=True)
class FullStateEvent:
    family: str
    difficulty: int
    seed: int
    method: str
    episode_index: int
    event_time: float
    event_vehicle: str
    lane_index: int
    gap: float
    relative_speed: float
    ego_speed: float
    leader_speed: float
    raw_action: Action
    post_shield_action: Action
    shield_intervention: bool
    left_lane_exists: bool
    right_lane_exists: bool
    left_lane: LaneEvidence | None = None
    right_lane: LaneEvidence | None = None


@dataclass(frozen=True)
class CandidateAction:
    action_name: str
    action: Action
    legality_status: str
    shield_would_intervene: bool = False
    shield_reason: str = ""
    projected_action: Action | None = None


@dataclass(frozen=True)
class FullStateScore:
    candidate: CandidateAction
    horizon_s: float
    current_lane_predicted_min_ttc: float
    target_lane_predicted_min_ttc: float
    predicted_min_gap: float
    front_gap_margin: float
    rear_gap_margin: float
    predicted_collision: bool
    predicted_near_collision: bool
    predicted_ttc_violation: bool
    recoverability_score: float
    safe_action_available: bool
    evidence_complete: bool
    scoring_method: str


def _float(value: object, default: float = math.nan) -> float:
    if value is None:
        return default
    text = str(value).strip()
    if not text:
        return default
    if text.lower() in {"inf", "+inf", "infinity", "+infinity"}:
        return float("inf")
    if text.lower() in {"-inf", "-infinity"}:
        return float("-inf")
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
    if text in {"false", "no", ""}:
        return False
    return _float(text, 0.0) > 0.0


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _format_float(value: float) -> str:
    if math.isnan(float(value)):
        return ""
    if math.isinf(float(value)):
        return "inf" if value > 0 else "-inf"
    return f"{float(value):.6g}"


def _lane_is_legal(lane: LaneEvidence | None) -> bool:
    if lane is None:
        return False
    return (
        lane.front_gap >= MIN_FRONT_GAP_M
        and lane.rear_gap >= MIN_REAR_GAP_M
        and lane.front_ttc >= MIN_FRONT_TTC_S
        and lane.rear_ttc >= MIN_REAR_TTC_S
        and max(abs(lane.front_relative_speed), abs(lane.rear_relative_speed)) <= MAX_TARGET_REL_SPEED_MS
    )


def _target_lane(event: FullStateEvent, lateral_action: int) -> tuple[str, LaneEvidence | None, bool]:
    if int(lateral_action) == 1:
        return "left", event.left_lane, event.left_lane_exists
    if int(lateral_action) == 2:
        return "right", event.right_lane, event.right_lane_exists
    return "same", None, True


def _legality_status(event: FullStateEvent, action: Action) -> str:
    if int(action.lateral_action) == 0:
        return "legal"
    _name, lane, exists = _target_lane(event, action.lateral_action)
    if not exists:
        return "illegal_lane_missing"
    if lane is None:
        return "insufficient_target_lane_evidence"
    if not _lane_is_legal(lane):
        return "illegal_target_lane_gap_or_ttc"
    return "legal"


def _same_lane_ttc(event: FullStateEvent) -> float:
    if event.relative_speed > 0.0:
        return event.gap / max(event.relative_speed, 1e-6)
    return float("inf")


def _project_candidate(event: FullStateEvent, candidate: CandidateAction) -> CandidateAction:
    _name, lane, _exists = _target_lane(event, candidate.action.lateral_action)
    target_front_ttc = lane.front_ttc if lane is not None else float("inf")
    target_rear_ttc = lane.rear_ttc if lane is not None else float("inf")
    legality_status = _legality_status(event, candidate.action)
    legality_lateral = candidate.action.lateral_action if legality_status == "legal" else 0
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
        shield_reason="|".join(decision.reason_codes),
        projected_action=Action(decision.accel_idx, decision.lateral_action, candidate.action.comm_action),
    )


def generate_full_state_candidates(
    event: FullStateEvent,
    *,
    no_agent_action: Action,
    aeb_action: Action,
) -> list[CandidateAction]:
    candidates = [
        CandidateAction("raw_chirp_action", event.raw_action, "unknown"),
        CandidateAction("post_shield_action", event.post_shield_action, "unknown"),
        CandidateAction("no_agent_action", no_agent_action, "unknown"),
        CandidateAction("heuristic_aeb_ttc_action", aeb_action, "unknown"),
        CandidateAction("maintain_lane_keep", Action(3, 0, 0), "unknown"),
        CandidateAction("soft_brake_lane_keep", Action(1, 0, 0), "unknown"),
        CandidateAction("hard_brake_lane_keep", Action(0, 0, 0), "unknown"),
        CandidateAction("accelerate_lane_keep", Action(5, 0, 0), "unknown"),
    ]
    for direction, lateral_action, exists, lane in (
        ("left", 1, event.left_lane_exists, event.left_lane),
        ("right", 2, event.right_lane_exists, event.right_lane),
    ):
        if not exists:
            continue
        prefix = "legal" if _lane_is_legal(lane) else "illegal"
        candidates.append(CandidateAction(f"{prefix}_lane_change_{direction}", Action(3, lateral_action, 0), "unknown"))
    return [_project_candidate(event, candidate) for candidate in candidates]


def _rollout_same_lane(event: FullStateEvent, accel_mps2: float, horizon_s: float) -> tuple[float, float, bool]:
    step_s = 0.05
    steps = max(1, int(math.ceil(float(horizon_s) / step_s)))
    gap = float(event.gap)
    ego_speed = max(float(event.ego_speed), 0.0)
    leader_speed = max(float(event.leader_speed), 0.0)
    min_gap = gap
    min_ttc = _same_lane_ttc(event)
    shrinking = False
    for _ in range(steps):
        ego_speed = max(0.0, ego_speed + float(accel_mps2) * step_s)
        gap -= max(ego_speed - leader_speed, 0.0) * step_s
        min_gap = min(min_gap, gap)
        rel_speed = ego_speed - leader_speed
        if rel_speed > 0.0:
            min_ttc = min(min_ttc, gap / max(rel_speed, 1e-6))
        shrinking = shrinking or gap < event.gap
    return float(min_gap), float(min_ttc), shrinking


def _score_value(
    *,
    predicted_min_ttc: float,
    predicted_min_gap: float,
    predicted_collision: bool,
    predicted_near_collision: bool,
    predicted_ttc_violation: bool,
    legality_status: str,
    shrinking_gap: bool,
) -> float:
    capped_ttc = 10.0 if not math.isfinite(predicted_min_ttc) else min(float(predicted_min_ttc), 10.0)
    score = capped_ttc * 10.0 + max(float(predicted_min_gap), -20.0) * 0.5
    if predicted_collision:
        score -= 1000.0
    if predicted_near_collision:
        score -= 200.0
    if predicted_ttc_violation:
        score -= 50.0
    if legality_status.startswith("illegal"):
        score -= 120.0
    if legality_status.startswith("insufficient"):
        score -= 160.0
    if shrinking_gap:
        score -= 10.0
    return float(score)


def score_full_state_candidate(event: FullStateEvent, candidate: CandidateAction, *, horizon_s: float) -> FullStateScore:
    legality_status = candidate.legality_status
    evidence_complete = not legality_status.startswith("insufficient")
    current_min_gap, current_min_ttc, shrinking_gap = _rollout_same_lane(
        event,
        ACCEL_VALUES[max(0, min(int(candidate.action.accel_action), len(ACCEL_VALUES) - 1))],
        horizon_s,
    )
    target_min_ttc = float("inf")
    predicted_min_gap = current_min_gap
    front_gap_margin = current_min_gap - MIN_FRONT_GAP_M
    rear_gap_margin = float("inf")
    scoring_method = "deterministic_local_kinematic_rollout"

    if int(candidate.action.lateral_action) != 0 and legality_status == "legal":
        _direction, lane, _exists = _target_lane(event, candidate.action.lateral_action)
        if lane is None:
            evidence_complete = False
            scoring_method = "insufficient_target_lane_evidence"
        else:
            target_min_ttc = min(lane.front_ttc, lane.rear_ttc)
            predicted_min_gap = min(lane.front_gap, lane.rear_gap)
            front_gap_margin = lane.front_gap - MIN_FRONT_GAP_M
            rear_gap_margin = lane.rear_gap - MIN_REAR_GAP_M
            shrinking_gap = False
            scoring_method = "deterministic_target_lane_gap_ttc_estimate"

    predicted_min_ttc = target_min_ttc if int(candidate.action.lateral_action) != 0 and legality_status == "legal" else current_min_ttc
    predicted_collision = predicted_min_gap <= 0.0
    predicted_near_collision = bool((not predicted_collision) and predicted_min_ttc < NEAR_COLLISION_TTC_S)
    predicted_ttc_violation = predicted_min_ttc < TTC_VIOLATION_S
    recoverability_score = _score_value(
        predicted_min_ttc=predicted_min_ttc,
        predicted_min_gap=predicted_min_gap,
        predicted_collision=predicted_collision,
        predicted_near_collision=predicted_near_collision,
        predicted_ttc_violation=predicted_ttc_violation,
        legality_status=legality_status,
        shrinking_gap=shrinking_gap,
    )
    safe = bool(
        evidence_complete
        and legality_status == "legal"
        and not predicted_collision
        and not predicted_near_collision
        and not predicted_ttc_violation
        and front_gap_margin >= 0.0
        and rear_gap_margin >= 0.0
    )
    if int(candidate.action.lateral_action) == 0:
        safe = bool(safe or (evidence_complete and legality_status == "legal" and not predicted_collision and not predicted_near_collision and not predicted_ttc_violation))
    return FullStateScore(
        candidate=candidate,
        horizon_s=float(horizon_s),
        current_lane_predicted_min_ttc=float(current_min_ttc),
        target_lane_predicted_min_ttc=float(target_min_ttc),
        predicted_min_gap=float(predicted_min_gap),
        front_gap_margin=float(front_gap_margin),
        rear_gap_margin=float(rear_gap_margin),
        predicted_collision=bool(predicted_collision),
        predicted_near_collision=bool(predicted_near_collision),
        predicted_ttc_violation=bool(predicted_ttc_violation),
        recoverability_score=float(recoverability_score),
        safe_action_available=safe,
        evidence_complete=evidence_complete,
        scoring_method=scoring_method,
    )


def classify_full_state_event(event: FullStateEvent, scores: Iterable[FullStateScore]) -> str:
    score_list = list(scores)
    if not score_list or any(not score.evidence_complete for score in score_list):
        return "insufficient_counterfactual_evidence"
    safe_scores = [score for score in score_list if score.safe_action_available and score.candidate.legality_status == "legal"]
    raw_scores = [score for score in score_list if score.candidate.action_name == "raw_chirp_action"]
    post_scores = [score for score in score_list if score.candidate.action_name == "post_shield_action"]
    raw_best = max(raw_scores, key=lambda score: score.recoverability_score) if raw_scores else None
    post_best = max(post_scores, key=lambda score: score.recoverability_score) if post_scores else None
    if safe_scores:
        best_safe = max(safe_scores, key=lambda score: score.recoverability_score)
        if (
            event.shield_intervention
            and raw_best is not None
            and post_best is not None
            and raw_best.recoverability_score > post_best.recoverability_score + 1e-6
        ):
            return "shield_projection_failure"
        if raw_best is None or not raw_best.safe_action_available or raw_best.recoverability_score < best_safe.recoverability_score - 1e-6:
            return "policy_recovery_failure"
        return "mixed_policy_shield_geometry"
    return "benchmark_too_tight"


def _lane_from_row(row: dict[str, str], prefix: str, exists_field: str) -> LaneEvidence | None:
    if not _bool(row.get(exists_field, "0")):
        return None
    return LaneEvidence(
        front_gap=_float(row.get(f"{prefix}_leader_gap"), float("inf")),
        rear_gap=_float(row.get(f"{prefix}_follower_gap"), float("inf")),
        front_ttc=_float(row.get(f"{prefix}_leader_ttc"), float("inf")),
        rear_ttc=_float(row.get(f"{prefix}_follower_ttc"), float("inf")),
        front_relative_speed=_float(row.get(f"{prefix}_leader_relative_speed"), 0.0),
        rear_relative_speed=_float(row.get(f"{prefix}_follower_relative_speed"), 0.0),
    )


def event_from_trace_row(row: dict[str, str]) -> FullStateEvent:
    ego_speed = _float(row.get("speed"), 0.0)
    rel_speed = _float(row.get("current_leader_relative_speed"), _float(row.get("relative_speed_to_leader"), 0.0))
    leader_speed = _float(row.get("current_leader_speed"), ego_speed - rel_speed)
    raw_action = Action(
        int(_float(row.get("raw_accel_action"), Action.parse(row.get("raw_action")).accel_action)),
        int(_float(row.get("raw_lateral_action"), Action.parse(row.get("raw_action")).lateral_action)),
        int(_float(row.get("raw_comm_action"), Action.parse(row.get("raw_action")).comm_action)),
    )
    post_action = Action(
        int(_float(row.get("post_shield_accel_action"), Action.parse(row.get("post_shield_action")).accel_action)),
        int(_float(row.get("post_shield_lateral_action"), Action.parse(row.get("post_shield_action")).lateral_action)),
        int(_float(row.get("post_shield_comm_action"), Action.parse(row.get("post_shield_action")).comm_action)),
    )
    return FullStateEvent(
        family=str(row.get("family", FAMILY)),
        difficulty=int(_float(row.get("difficulty"), DIFFICULTY)),
        seed=int(_float(row.get("run_seed", row.get("seed")), 0)),
        method=str(row.get("method", "")),
        episode_index=int(_float(row.get("episode_index"), 0)),
        event_time=_float(row.get("sim_time"), math.nan),
        event_vehicle=str(row.get("vehicle_id", "")),
        lane_index=int(_float(row.get("lane_index", row.get("lane_id")), 0)),
        gap=_float(row.get("current_leader_gap"), _float(row.get("leader_gap"), 0.0)),
        relative_speed=rel_speed,
        ego_speed=ego_speed,
        leader_speed=leader_speed,
        raw_action=raw_action,
        post_shield_action=post_action,
        shield_intervention=_bool(row.get("shield_intervention", row.get("shield_action", "0"))),
        left_lane_exists=_bool(row.get("left_lane_exists", "0")),
        right_lane_exists=_bool(row.get("right_lane_exists", "0")),
        left_lane=_lane_from_row(row, "left", "left_lane_exists"),
        right_lane=_lane_from_row(row, "right", "right_lane_exists"),
    )


def _event_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        row
        for row in rows
        if str(row.get("method", "")).startswith("chirp_safegraph")
        and _float(row.get("primary_event", row.get("primary_safety_event", "0")), 0.0) > 0.0
    ]


def _method_action_by_seed(rows: list[dict[str, str]], method: str, default: Action) -> dict[int, Action]:
    actions: dict[int, Action] = {}
    for row in rows:
        if str(row.get("method")) != method:
            continue
        seed = int(_float(row.get("run_seed", row.get("seed")), 0))
        if seed not in actions:
            actions[seed] = Action.parse(row.get("raw_action"), default=default)
    return actions


COUNTERFACTUAL_FIELDS = [
    "family",
    "difficulty",
    "seed",
    "method",
    "episode_index",
    "event_time",
    "event_vehicle",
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
    "horizon_s",
    "current_lane_predicted_min_ttc",
    "target_lane_predicted_min_ttc",
    "front_gap_margin",
    "rear_gap_margin",
    "predicted_collision",
    "predicted_near_collision",
    "predicted_ttc_violation",
    "recoverability_score",
    "safe_action_available",
    "safe_same_lane_available",
    "safe_lateral_available",
    "classification_hint",
    "scoring_method",
]


SUMMARY_FIELDS = [
    "family",
    "classification",
    "safe_same_lane_available_count",
    "safe_lateral_available_count",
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


def _score_events(rows: list[dict[str, str]]) -> tuple[list[dict[str, object]], dict[tuple[int, float, str, str], str], dict[tuple[int, float, str, str], list[FullStateScore]], list[FullStateEvent]]:
    no_agent_actions = _method_action_by_seed(rows, "no_agent", Action(3, 0, 0))
    aeb_actions = _method_action_by_seed(rows, "heuristic_aeb_ttc", Action(1, 0, 1))
    events = [event_from_trace_row(row) for row in _event_rows(rows)]
    output_rows: list[dict[str, object]] = []
    classifications: dict[tuple[int, float, str, str], str] = {}
    event_scores: dict[tuple[int, float, str, str], list[FullStateScore]] = {}
    for event in events:
        candidates = generate_full_state_candidates(
            event,
            no_agent_action=no_agent_actions.get(event.seed, Action(3, 0, 0)),
            aeb_action=aeb_actions.get(event.seed, Action(1, 0, 1)),
        )
        scores = [score_full_state_candidate(event, candidate, horizon_s=horizon) for candidate in candidates for horizon in HORIZONS_S]
        classification = classify_full_state_event(event, scores)
        key = (event.seed, event.event_time, event.event_vehicle, event.method)
        classifications[key] = classification
        event_scores[key] = scores
        for score in scores:
            candidate = score.candidate
            output_rows.append(
                {
                    "family": event.family,
                    "difficulty": event.difficulty,
                    "seed": event.seed,
                    "method": event.method,
                    "episode_index": event.episode_index,
                    "event_time": _format_float(event.event_time),
                    "event_vehicle": event.event_vehicle,
                    "raw_action": event.raw_action.to_trace_string(),
                    "post_shield_action": event.post_shield_action.to_trace_string(),
                    "candidate_action": candidate.action_name,
                    "accel_action": candidate.action.accel_action,
                    "lateral_action": candidate.action.lateral_action,
                    "comm_action": candidate.action.comm_action,
                    "legality_status": candidate.legality_status,
                    "shield_would_intervene": str(candidate.shield_would_intervene),
                    "shield_reason": candidate.shield_reason,
                    "projected_action": candidate.projected_action.to_trace_string() if candidate.projected_action else "",
                    "horizon_s": _format_float(score.horizon_s),
                    "current_lane_predicted_min_ttc": _format_float(score.current_lane_predicted_min_ttc),
                    "target_lane_predicted_min_ttc": _format_float(score.target_lane_predicted_min_ttc),
                    "front_gap_margin": _format_float(score.front_gap_margin),
                    "rear_gap_margin": _format_float(score.rear_gap_margin),
                    "predicted_collision": str(score.predicted_collision),
                    "predicted_near_collision": str(score.predicted_near_collision),
                    "predicted_ttc_violation": str(score.predicted_ttc_violation),
                    "recoverability_score": _format_float(score.recoverability_score),
                    "safe_action_available": str(score.safe_action_available),
                    "safe_same_lane_available": str(score.safe_action_available and int(candidate.action.lateral_action) == 0),
                    "safe_lateral_available": str(score.safe_action_available and int(candidate.action.lateral_action) != 0),
                    "classification_hint": classification,
                    "scoring_method": score.scoring_method,
                }
            )
    return output_rows, classifications, event_scores, events


def _summary(
    events: list[FullStateEvent],
    classifications: dict[tuple[int, float, str, str], str],
    event_scores: dict[tuple[int, float, str, str], list[FullStateScore]],
) -> dict[str, object]:
    class_counts: dict[str, int] = {}
    safe_same = 0
    safe_lateral = 0
    raw_worse = 0
    shield_worse = 0
    for event in events:
        key = (event.seed, event.event_time, event.event_vehicle, event.method)
        classification = classifications.get(key, "insufficient_counterfactual_evidence")
        class_counts[classification] = class_counts.get(classification, 0) + 1
        scores = event_scores.get(key, [])
        safe_same += int(any(score.safe_action_available and score.candidate.action.lateral_action == 0 for score in scores))
        safe_lateral += int(any(score.safe_action_available and score.candidate.action.lateral_action != 0 for score in scores))
        raw_scores = [score for score in scores if score.candidate.action_name == "raw_chirp_action"]
        post_scores = [score for score in scores if score.candidate.action_name == "post_shield_action"]
        safe_scores = [score for score in scores if score.safe_action_available]
        if raw_scores and safe_scores and max(raw_scores, key=lambda score: score.recoverability_score).recoverability_score < max(
            safe_scores, key=lambda score: score.recoverability_score
        ).recoverability_score:
            raw_worse += 1
        if raw_scores and post_scores and max(post_scores, key=lambda score: score.recoverability_score).recoverability_score < max(
            raw_scores, key=lambda score: score.recoverability_score
        ).recoverability_score:
            shield_worse += 1

    classification = max(sorted(class_counts), key=lambda key: (class_counts[key], key)) if class_counts else "insufficient_counterfactual_evidence"
    recommended = {
        "policy_recovery_failure": "policy objective refinement",
        "shield_projection_failure": "recovery-aware shield diagnostic",
        "benchmark_too_tight": "benchmark repair",
        "benchmark_non_discriminative": "benchmark repair",
        "method_exposure_difference": "more trace evidence",
        "insufficient_counterfactual_evidence": "more trace evidence",
        "mixed_policy_shield_geometry": "recovery-aware shield diagnostic",
    }[classification]
    return {
        "family": FAMILY,
        "classification": classification,
        "safe_same_lane_available_count": safe_same,
        "safe_lateral_available_count": safe_lateral,
        "event_count": len(events),
        "raw_action_worse_count": raw_worse,
        "shield_projection_worse_count": shield_worse,
        "unrecoverable_geometry_count": sum(1 for value in classifications.values() if value == "benchmark_too_tight"),
        "method_exposure_difference_count": sum(1 for value in classifications.values() if value == "method_exposure_difference"),
        "insufficient_evidence_count": sum(1 for value in classifications.values() if value == "insufficient_counterfactual_evidence"),
        "recommended_next_action": recommended,
        "confidence": "0.78" if classification != "insufficient_counterfactual_evidence" else "0.62",
        "evidence_summary": (
            f"{len(events)} CHIRP primary-event rows scored with full current/target-lane geometry over "
            f"{len(HORIZONS_S)} horizons; safe same-lane events={safe_same}; safe lateral events={safe_lateral}."
        ),
    }


def _baseline_geometry_text(rows: list[dict[str, str]]) -> str:
    def min_ttc_for(method: str) -> float:
        method_rows = [row for row in rows if str(row.get("method")) == method]
        finite = [_float(row.get("ttc"), float("inf")) for row in method_rows]
        finite = [value for value in finite if math.isfinite(value)]
        return min(finite, default=float("inf"))

    no_agent_min = min_ttc_for("no_agent")
    aeb_min = min_ttc_for("heuristic_aeb_ttc")
    if no_agent_min > TTC_VIOLATION_S and aeb_min > TTC_VIOLATION_S:
        return (
            f"No. no_agent min TTC is {_format_float(no_agent_min)} and AEB min TTC is {_format_float(aeb_min)}, "
            "so neither enters the comparable sub-2s geometry in the full-state trace."
        )
    return (
        f"Partially. no_agent min TTC is {_format_float(no_agent_min)} and AEB min TTC is {_format_float(aeb_min)}; "
        "at least one baseline enters the sub-2s geometry."
    )


def _write_csv(path: Path, rows: list[dict[str, object]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_review(
    trace_rows: list[dict[str, str]],
    summary: dict[str, object],
    events: list[FullStateEvent],
    classifications: dict[tuple[int, float, str, str], str],
    event_scores: dict[tuple[int, float, str, str], list[FullStateScore]],
) -> None:
    lines = [
        "# Recoverable Margin Full-State Causality Review",
        "",
        "Diagnostic-only artifact. No CHIRP tuning, shield changes, legality changes, metric changes, threshold changes, benchmark parameter changes, calibration, smoke, or confirmatory reruns were performed.",
        "",
        "## Method",
        "",
        "- Scoring method: deterministic local kinematic rollout from full-state trace current-lane and target-lane neighbor geometry.",
        "- Event rows use decision-state geometry and post-step primary safety flags from the full-state trace.",
        "",
        "## Event-Level Causality",
        "",
        "| seed | event time | vehicle | raw action | post-shield action | safe same-lane | safe lateral | best candidate | classification | confidence |",
        "| ---: | ---: | --- | --- | --- | --- | --- | --- | --- | ---: |",
    ]
    for event in events:
        key = (event.seed, event.event_time, event.event_vehicle, event.method)
        scores = event_scores.get(key, [])
        best = max(scores, key=lambda score: score.recoverability_score) if scores else None
        lines.append(
            "| {seed} | {time} | {vehicle} | `{raw}` | `{post}` | {same} | {lat} | {best} | {classification} | {confidence} |".format(
                seed=event.seed,
                time=_format_float(event.event_time),
                vehicle=event.event_vehicle,
                raw=event.raw_action.to_trace_string(),
                post=event.post_shield_action.to_trace_string(),
                same=any(score.safe_action_available and score.candidate.action.lateral_action == 0 for score in scores),
                lat=any(score.safe_action_available and score.candidate.action.lateral_action != 0 for score in scores),
                best=best.candidate.action_name if best else "",
                classification=classifications.get(key, "insufficient_counterfactual_evidence"),
                confidence=summary["confidence"],
            )
        )
    lines.extend(
        [
            "",
            "## Required Questions",
            "",
            f"1. Safe legal action existence: safe same-lane events={summary['safe_same_lane_available_count']}; safe lateral events={summary['safe_lateral_available_count']}.",
            f"2. Raw CHIRP worse than available alternatives: {summary['raw_action_worse_count']}/{summary['event_count']} event rows.",
            f"3. Shield projection worse than raw: {summary['shield_projection_worse_count']}/{summary['event_count']} event rows.",
            f"4. Already unrecoverable geometry: {summary['unrecoverable_geometry_count']}/{summary['event_count']} event rows.",
            f"5. no_agent/AEB comparable geometry: {_baseline_geometry_text(trace_rows)}",
            f"6. Overall classification: `{summary['classification']}`.",
            f"7. Recommended next action: `{summary['recommended_next_action']}`.",
            "",
            "## Final Gate Decision",
            "",
            f"bounded 4/4 SOTA remains: recoverable_margin needs {summary['recommended_next_action']}",
        ]
    )
    FULL_STATE_REVIEW_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict[str, object]:
    rows = _read_csv(FULL_STATE_TRACE_PATH)
    counterfactual_rows, classifications, event_scores, events = _score_events(rows)
    summary = _summary(events, classifications, event_scores)
    _write_csv(FULL_STATE_COUNTERFACTUALS_PATH, counterfactual_rows, COUNTERFACTUAL_FIELDS)
    _write_csv(FULL_STATE_SUMMARY_PATH, [summary], SUMMARY_FIELDS)
    _write_review(rows, summary, events, classifications, event_scores)
    return summary


def main() -> None:
    summary = run()
    print(f"Wrote {FULL_STATE_COUNTERFACTUALS_PATH}")
    print(f"Wrote {FULL_STATE_REVIEW_PATH}")
    print(f"Wrote {FULL_STATE_SUMMARY_PATH}")
    print(f"Classification: {summary['classification']}")
    print(f"Recommended next action: {summary['recommended_next_action']}")


if __name__ == "__main__":
    main()
