"""Post-confirmatory diagnostic audit for hardened difficulty-4 evidence.

This is a reporting-only post-processor. It reads existing hardened artifacts
and writes new diagnostic CSV/MD outputs. It does not run SUMO, alter CHIRP,
change benchmark parameters, or change metric semantics.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "experiments" / "hardened_d4_confirmatory" / "results"
CONFIRMATORY_DIR = ROOT / "experiments" / "hardened_d4_confirmatory"

BLACKOUT_REVIEW_CSV = RESULTS_DIR / "blackout_burst_loss_seed_trace_review.csv"
BLACKOUT_REVIEW_MD = RESULTS_DIR / "blackout_burst_loss_seed_trace_review.md"
ZERO_ZERO_AUDIT_CSV = RESULTS_DIR / "zero_zero_family_mechanism_audit.csv"
ZERO_ZERO_AUDIT_MD = RESULTS_DIR / "zero_zero_family_mechanism_audit.md"
RECONCILIATION_CSV = RESULTS_DIR / "hardened_smoke_vs_confirmatory_reconciliation.csv"
RECONCILIATION_MD = RESULTS_DIR / "hardened_smoke_vs_confirmatory_reconciliation.md"
NEXT_PRIORITY_MD = RESULTS_DIR / "hardened_next_repair_priority.md"

TARGET_OUTPUTS = (
    BLACKOUT_REVIEW_CSV,
    BLACKOUT_REVIEW_MD,
    ZERO_ZERO_AUDIT_CSV,
    ZERO_ZERO_AUDIT_MD,
    RECONCILIATION_CSV,
    RECONCILIATION_MD,
    NEXT_PRIORITY_MD,
)

HARDENED_FAMILIES = (
    "aggressive_cut_in",
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
    "recoverable_margin",
)
ZERO_ZERO_FAMILIES = ("dense_heterogeneous", "mixed_vehicle_sizes", "recoverable_margin")
BLACKOUT_METHODS = (
    "no_agent",
    "heuristic_aeb_ttc",
    "chirp_safegraph_full",
    "chirp_safegraph_no_shield",
)
CONFIRMATORY_SEEDS = ("45", "46", "47")


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def write_text(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8")


def parse_float(value: object, default: float = 0.0) -> float:
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none", "inf", "-inf"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def format_float(value: object, digits: int = 6) -> str:
    number = parse_float(value, math.nan)
    if math.isnan(number):
        return ""
    return f"{number:.{digits}f}"


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "yes", "1", "1.0"}


def rows_for(rows: Iterable[dict[str, str]], **criteria: str) -> list[dict[str, str]]:
    return [row for row in rows if all(str(row.get(key, "")) == expected for key, expected in criteria.items())]


def one_row(rows: Iterable[dict[str, str]], **criteria: str) -> dict[str, str]:
    matched = rows_for(rows, **criteria)
    return matched[0] if matched else {}


def primary_signal_from_rates(collision_rate: object, near_collision_rate: object) -> bool:
    return parse_float(collision_rate) > 0.0 or parse_float(near_collision_rate) > 0.0


def summary_signal(row: dict[str, str]) -> bool:
    return primary_signal_from_rates(row.get("collision_rate_mean"), row.get("near_collision_rate_mean"))


def primary_row_signal(row: dict[str, str]) -> bool:
    return primary_signal_from_rates(row.get("collision_rate_primary"), row.get("near_collision_rate_primary"))


def episode_primary_signal(row: dict[str, str]) -> bool:
    return primary_signal_from_rates(row.get("Collision_Rate"), row.get("Near_Collision_Rate"))


def read_metric_rows_from_manifest(manifest_rows: list[dict[str, str]], *, phase: str, family: str, method: str, seed: str) -> list[dict[str, str]]:
    manifest_row = one_row(manifest_rows, phase=phase, family=family, method=method, seed=seed)
    raw_path = manifest_row.get("raw_csv_path", "")
    if not raw_path:
        return []
    path = Path(raw_path)
    if not path.exists():
        path = ROOT / raw_path
    if not path.exists():
        return []
    return read_csv_rows(path)


def min_positive(values: Iterable[object]) -> str:
    parsed = [parse_float(value, math.nan) for value in values]
    finite = [value for value in parsed if math.isfinite(value) and value > 0.0]
    if not finite:
        return ""
    return f"{min(finite):.6f}"


def first_primary_event_descriptor(metric_rows: list[dict[str, str]]) -> str:
    for row in metric_rows:
        if episode_primary_signal(row):
            episode = row.get("Episode", "unknown")
            length = row.get("Length", "unknown")
            return f"episode_{episode}_length_{length}_steps; exact_time_not_logged"
    return ""


def blackout_trace_overlap_by_method(trace_rows: list[dict[str, str]]) -> dict[str, bool]:
    overlap: dict[str, bool] = {}
    for row in trace_rows:
        method = str(row.get("method", ""))
        if not method:
            continue
        if truthy(row.get("brake_event_active")) and truthy(row.get("blackout_active")):
            overlap[method] = True
        else:
            overlap.setdefault(method, False)
    return overlap


def blackout_trace_primary_by_method(trace_rows: list[dict[str, str]]) -> dict[str, bool]:
    primary: dict[str, bool] = {}
    for row in trace_rows:
        method = str(row.get("method", ""))
        if not method:
            continue
        if parse_float(row.get("primary_safety_event")) > 0.0:
            primary[method] = True
        else:
            primary.setdefault(method, False)
    return primary


def classify_blackout_seed_mechanism(
    *,
    method: str,
    primary_event_present: bool,
    no_shield_same_seed_primary: bool,
    shield_intervention_rate: float,
    useful_comm_rate: float,
    missed_critical_comm_rate: float,
    exact_trace_timing_available: bool,
) -> str:
    if not primary_event_present:
        return "no_primary_event_observed"
    if not exact_trace_timing_available and method.startswith("chirp_safegraph"):
        if no_shield_same_seed_primary:
            return "communication_or_geometry_trace_insufficient"
        if shield_intervention_rate > 0.0:
            return "shield_timing_trace_insufficient"
        if missed_critical_comm_rate > 0.0 and useful_comm_rate == 0.0:
            return "communication_trace_insufficient"
        return "trace_insufficient"
    if no_shield_same_seed_primary:
        return "not_shield_only"
    if shield_intervention_rate > 0.0:
        return "possible_shield_timing"
    return "trace_insufficient"


def classify_zero_zero_mechanism(
    *,
    family: str,
    calibration_signal: bool,
    smoke_signal: bool,
    confirmatory_signal: bool,
    scenario_reasons: list[str],
    prior_evidence: str,
) -> str:
    reasons = " ".join(scenario_reasons).lower()
    evidence = prior_evidence.lower()
    if "frozen this cycle" in reasons or "remains frozen" in evidence:
        return "held_family_not_repaired"
    if family == "mixed_vehicle_sizes" and "repaired_not_starting_too_tight" in evidence:
        return "scenario_too_easy_after_repair"
    if family == "dense_heterogeneous" and smoke_signal and not confirmatory_signal:
        if "paired trace reproduces" in evidence or "density without measured closing pressure" in reasons:
            return "event_too_stochastic"
    if smoke_signal and not confirmatory_signal:
        return "smoke_signal_not_confirmed"
    if not calibration_signal and not smoke_signal and not confirmatory_signal:
        return "held_family_not_repaired" if family == "recoverable_margin" else "trace_insufficient"
    return "mixed_or_uncertain"


def classify_signal_stability(
    *,
    family: str,
    calibration_signal: bool,
    smoke_signal: bool,
    confirmatory_signal: bool,
    cell_type: str,
) -> str:
    if cell_type == "needs_manual_trace_review":
        return "needs_trace_review"
    if family == "recoverable_margin":
        return "held_or_uninterpretable"
    if cell_type == "chirp_win" and confirmatory_signal:
        return "stable_discriminative"
    if smoke_signal and not confirmatory_signal:
        return "smoke_only_signal"
    if confirmatory_signal and not smoke_signal:
        return "confirmatory_only_signal"
    if not calibration_signal and not smoke_signal and not confirmatory_signal:
        return "stable_zero_zero"
    return "held_or_uninterpretable"


def assert_preflight(
    manifest_rows: list[dict[str, str]],
    fairness_rows: list[dict[str, str]],
    diagnosis_rows: list[dict[str, str]],
) -> list[str]:
    problems: list[str] = []
    confirmatory_rows = rows_for(manifest_rows, phase="hardened_confirmatory")
    if not confirmatory_rows:
        problems.append("No hardened_confirmatory manifest rows found.")
    bad_status = [row for row in confirmatory_rows if row.get("status") != "succeeded"]
    if bad_status:
        problems.append(f"{len(bad_status)} hardened_confirmatory rows are not succeeded.")
    if any(not truthy(row.get("exposure_gate_pass")) for row in fairness_rows):
        problems.append("At least one exposure fairness row failed.")
    true_loss = [row for row in diagnosis_rows if row.get("winner") == "no_agent"]
    if true_loss:
        problems.append("At least one true CHIRP loss cell is recorded.")
    aggressive = one_row(diagnosis_rows, family="aggressive_cut_in")
    if aggressive.get("cell_type") != "chirp_win":
        problems.append("aggressive_cut_in is not the sole confirmed CHIRP win.")
    blackout = one_row(diagnosis_rows, family="blackout_burst_loss")
    if blackout.get("cell_type") != "needs_manual_trace_review":
        problems.append("blackout_burst_loss is not marked needs_manual_trace_review.")
    for family in ZERO_ZERO_FAMILIES:
        row = one_row(diagnosis_rows, family=family)
        if row.get("cell_type") != "zero_zero_tie":
            problems.append(f"{family} is not marked zero_zero_tie.")
    return problems


def build_blackout_review(
    manifest_rows: list[dict[str, str]],
    per_run_rows: list[dict[str, str]],
    trace_window_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    trace_overlap = blackout_trace_overlap_by_method(trace_window_rows)
    trace_primary = blackout_trace_primary_by_method(trace_window_rows)
    rows: list[dict[str, object]] = []
    no_shield_primary_by_seed: dict[str, bool] = {}
    for seed in CONFIRMATORY_SEEDS:
        no_shield_row = one_row(
            per_run_rows,
            phase="hardened_confirmatory",
            family="blackout_burst_loss",
            method="chirp_safegraph_no_shield",
            seed=seed,
        )
        no_shield_primary_by_seed[seed] = primary_row_signal(no_shield_row)

    for seed in CONFIRMATORY_SEEDS:
        for method in BLACKOUT_METHODS:
            row = one_row(
                per_run_rows,
                phase="hardened_confirmatory",
                family="blackout_burst_loss",
                method=method,
                seed=seed,
            )
            metric_rows = read_metric_rows_from_manifest(
                manifest_rows,
                phase="hardened_confirmatory",
                family="blackout_burst_loss",
                method=method,
                seed=seed,
            )
            primary_present = primary_row_signal(row)
            first_event = first_primary_event_descriptor(metric_rows) if primary_present else ""
            ttc_values: list[str] = []
            for metric_row in metric_rows:
                ttc_values.extend(
                    [
                        metric_row.get("Observed_Future_Min_TTC_s", ""),
                        metric_row.get("Post_Shield_TTC_Min", ""),
                        metric_row.get("Target_Lane_TTC_Front_Min", ""),
                    ]
                )
                if method.startswith("chirp_safegraph"):
                    ttc_values.append(metric_row.get("Predicted_Min_TTC_Capped_s", ""))
            min_ttc = min_positive(ttc_values)
            useful = parse_float(row.get("useful_comm_rate_primary"))
            missed = parse_float(row.get("missed_critical_comm_rate_primary"))
            false = parse_float(row.get("false_comm_rate_primary"))
            shield = parse_float(row.get("shield_intervention_rate_primary"))
            exact_trace_timing_available = bool(trace_primary.get(method, False))
            mechanism = classify_blackout_seed_mechanism(
                method=method,
                primary_event_present=primary_present,
                no_shield_same_seed_primary=no_shield_primary_by_seed.get(seed, False),
                shield_intervention_rate=shield,
                useful_comm_rate=useful,
                missed_critical_comm_rate=missed,
                exact_trace_timing_available=exact_trace_timing_available,
            )
            if primary_present and not exact_trace_timing_available:
                confidence = "low"
            elif primary_present:
                confidence = "medium"
            else:
                confidence = "medium"
            event_context = "exact_event_timing_not_logged" if primary_present else "no_primary_event"
            overlap = "yes_in_existing_trace_window" if trace_overlap.get(method, False) else "not_observed_in_existing_trace_window"
            evidence = (
                f"confirmatory_seed={seed}; primary_event={primary_present}; first_event={first_event or 'none'}; "
                f"trace_overlap={overlap}; trace_primary_event={trace_primary.get(method, False)}; "
                f"useful={useful:.6f}; missed={missed:.6f}; false={false:.6f}; shield={shield:.6f}; "
                f"context={event_context}"
            )
            action = (
                "collect_seed_level_event_timing_trace_before_repair"
                if primary_present and method.startswith("chirp_safegraph")
                else "hold_as_comparator_seed"
                if not primary_present
                else "manual_review_only"
            )
            rows.append(
                {
                    "family": "blackout_burst_loss",
                    "seed": seed,
                    "method": method,
                    "collision_rate": format_float(row.get("collision_rate_primary")),
                    "near_collision_rate": format_float(row.get("near_collision_rate_primary")),
                    "min_ttc": min_ttc,
                    "primary_event_present": str(primary_present),
                    "first_primary_event_time": first_event or "not_applicable",
                    "blackout_active_at_event": "not_logged" if primary_present else "not_applicable",
                    "brake_active_at_event": "not_logged" if primary_present else "not_applicable",
                    "brake_blackout_overlap": overlap,
                    "useful_comm_rate": f"{useful:.6f}",
                    "missed_critical_comm_rate": f"{missed:.6f}",
                    "false_comm_rate": f"{false:.6f}",
                    "shield_intervention_rate": f"{shield:.6f}",
                    "likely_mechanism": mechanism,
                    "confidence": confidence,
                    "evidence_summary": evidence,
                    "recommended_action": action,
                }
            )
    return rows


def build_zero_zero_audit(
    calibration_rows: list[dict[str, str]],
    smoke_rows: list[dict[str, str]],
    confirmatory_rows: list[dict[str, str]],
    fairness_rows: list[dict[str, str]],
    scenario_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    prior_notes = {
        "dense_heterogeneous": "paired trace reproduces smoke primary-event episodes; signal did not survive confirmatory seeds",
        "mixed_vehicle_sizes": "repaired_not_starting_too_tight; geometry repair removed the unfair first-half-second pressure",
        "recoverable_margin": "family remains frozen pending manual shield/geometry review",
    }
    rows: list[dict[str, object]] = []
    for family in ZERO_ZERO_FAMILIES:
        cal_no_agent = one_row(calibration_rows, family=family, method="no_agent")
        smoke_no_agent = one_row(smoke_rows, family=family, method="no_agent")
        conf_no_agent = one_row(confirmatory_rows, family=family, method="no_agent")
        conf_chirp = one_row(confirmatory_rows, family=family, method="chirp_safegraph_full")
        family_fairness = rows_for(fairness_rows, family=family)
        scenario_reasons = [row.get("reason_from_trace", "") for row in rows_for(scenario_rows, family=family)]
        calibration_signal = summary_signal(cal_no_agent)
        smoke_signal = summary_signal(smoke_no_agent)
        confirm_signal = summary_signal(conf_no_agent) or summary_signal(conf_chirp)
        mechanism = classify_zero_zero_mechanism(
            family=family,
            calibration_signal=calibration_signal,
            smoke_signal=smoke_signal,
            confirmatory_signal=confirm_signal,
            scenario_reasons=scenario_reasons,
            prior_evidence=prior_notes[family],
        )
        confidence = "medium"
        if family == "recoverable_margin":
            confidence = "high"
        elif family == "mixed_vehicle_sizes":
            confidence = "medium_high"
        action = {
            "dense_heterogeneous": "repair_or_reschedule_dense_heterogeneous_after_targeted_trace_design_review",
            "mixed_vehicle_sizes": "do_not_repair_first; keep as secondary candidate after dense/blackout decision",
            "recoverable_margin": "keep_held",
        }[family]
        rows.append(
            {
                "family": family,
                "calibration_no_agent_collision_rate": format_float(cal_no_agent.get("collision_rate_mean")),
                "calibration_no_agent_near_collision_rate": format_float(cal_no_agent.get("near_collision_rate_mean")),
                "smoke_no_agent_collision_rate": format_float(smoke_no_agent.get("collision_rate_mean")),
                "smoke_no_agent_near_collision_rate": format_float(smoke_no_agent.get("near_collision_rate_mean")),
                "confirmatory_no_agent_collision_rate": format_float(conf_no_agent.get("collision_rate_mean")),
                "confirmatory_no_agent_near_collision_rate": format_float(conf_no_agent.get("near_collision_rate_mean")),
                "confirmatory_chirp_collision_rate": format_float(conf_chirp.get("collision_rate_mean")),
                "confirmatory_chirp_near_collision_rate": format_float(conf_chirp.get("near_collision_rate_mean")),
                "exposure_gate_pass": str(all(truthy(row.get("exposure_gate_pass")) for row in family_fairness)),
                "signal_lost_after_smoke": str(smoke_signal and not confirm_signal),
                "likely_zero_zero_mechanism": mechanism,
                "confidence": confidence,
                "recommended_action": action,
            }
        )
    return rows


def build_reconciliation(
    calibration_rows: list[dict[str, str]],
    smoke_rows: list[dict[str, str]],
    confirmatory_rows: list[dict[str, str]],
    diagnosis_rows: list[dict[str, str]],
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for family in HARDENED_FAMILIES:
        cal_no_agent = one_row(calibration_rows, family=family, method="no_agent")
        smoke_no_agent = one_row(smoke_rows, family=family, method="no_agent")
        smoke_chirp = one_row(smoke_rows, family=family, method="chirp_safegraph_full")
        conf_no_agent = one_row(confirmatory_rows, family=family, method="no_agent")
        conf_chirp = one_row(confirmatory_rows, family=family, method="chirp_safegraph_full")
        diagnosis = one_row(diagnosis_rows, family=family)
        calibration_signal = summary_signal(cal_no_agent)
        smoke_signal = summary_signal(smoke_no_agent) or summary_signal(smoke_chirp)
        confirm_signal = summary_signal(conf_no_agent) or summary_signal(conf_chirp)
        stability = classify_signal_stability(
            family=family,
            calibration_signal=calibration_signal,
            smoke_signal=smoke_signal,
            confirmatory_signal=confirm_signal,
            cell_type=diagnosis.get("cell_type", ""),
        )
        interpretations = {
            "aggressive_cut_in": "Only discriminative confirmatory CHIRP win; smoke signal survived.",
            "blackout_burst_loss": "No no_agent primary signal; CHIRP-only borderline signal needs seed event timing.",
            "dense_heterogeneous": "Calibration/smoke no_agent signal did not survive confirmatory seeds.",
            "mixed_vehicle_sizes": "Geometry repair removed initial unfair pressure but confirmatory became too easy.",
            "recoverable_margin": "Held family stayed zero-zero; do not reinterpret as repaired.",
        }
        actions = {
            "aggressive_cut_in": "retain_as_confirmed_primary_safety_cell",
            "blackout_burst_loss": "collect_seed_event_timing_trace_before_any_repair",
            "dense_heterogeneous": "consider_next_repair_candidate_after_trace_prioritization",
            "mixed_vehicle_sizes": "hold_as_secondary_repair_candidate",
            "recoverable_margin": "keep_held",
        }
        rows.append(
            {
                "family": family,
                "calibration_signal": str(calibration_signal),
                "smoke_signal": str(smoke_signal),
                "confirmatory_signal": str(confirm_signal),
                "calibration_collision_rate": format_float(cal_no_agent.get("collision_rate_mean")),
                "smoke_collision_rate": format_float(smoke_no_agent.get("collision_rate_mean")),
                "confirmatory_collision_rate": format_float(conf_no_agent.get("collision_rate_mean")),
                "calibration_near_collision_rate": format_float(cal_no_agent.get("near_collision_rate_mean")),
                "smoke_near_collision_rate": format_float(smoke_no_agent.get("near_collision_rate_mean")),
                "confirmatory_near_collision_rate": format_float(conf_no_agent.get("near_collision_rate_mean")),
                "signal_stability": stability,
                "interpretation": interpretations[family],
                "recommended_action": actions[family],
            }
        )
    return rows


def make_blackout_markdown(rows: list[dict[str, object]]) -> str:
    primary_rows = [row for row in rows if row["primary_event_present"] == "True"]
    by_method = {}
    for row in primary_rows:
        by_method.setdefault(row["method"], []).append(row["seed"])
    lines = [
        "# Blackout Burst Loss Seed-Level Trace Review",
        "",
        "Diagnostic-only review of frozen hardened confirmatory artifacts plus existing trace-window artifacts. No confirmatory run or broad matrix was executed.",
        "",
        "## Answers",
        "",
        "1. Is the CHIRP-only signal reproducible across seeds or isolated? It is not fully reproducible. `chirp_safegraph_full` has primary-safety signal on seeds 45 and 46, but seed 47 is zero. `chirp_safegraph_no_shield` also has signal on seeds 45 and 46, so the pattern is not isolated to the shielded CHIRP method.",
        "2. Does it occur during blackout/brake overlap? Exact confirmatory event times are not logged. Existing trace windows show brake/blackout overlap for no_agent, heuristic_aeb_ttc, and chirp_safegraph_full near min-TTC windows, but those windows did not log a primary event.",
        "3. Is it related to communication, shield timing, geometry, or insufficient trace evidence? The best supported classification is `trace-insufficient borderline cell`: communication is relevant because missed critical communication is high and useful communication is zero, but no-shield recurrence means the signal is not shield-only.",
        "4. Is this a true CHIRP weakness, a benchmark artifact, or a trace-insufficient borderline cell? It is a trace-insufficient borderline cell. The evidence does not justify a true CHIRP-weakness claim or benchmark repair without seed-level event timing.",
        "5. Should blackout_burst_loss be repaired, held, or traced further? Trace further before repair.",
        "",
        "## Primary Event Seeds",
        "",
    ]
    for method in BLACKOUT_METHODS:
        seeds = by_method.get(method, [])
        lines.append(f"- `{method}`: {','.join(str(seed) for seed in seeds) if seeds else 'none'}")
    lines.extend(
        [
            "",
            "## Classification",
            "",
            "- classification: `trace_insufficient_borderline_cell`",
            "- recommended action: `collect_seed_level_event_timing_trace_before_repair`",
            "- verdict: `benchmark-limited evidence package`",
            "",
        ]
    )
    return "\n".join(lines)


def make_zero_zero_markdown(rows: list[dict[str, object]]) -> str:
    by_family = {str(row["family"]): row for row in rows}
    lost = [family for family, row in by_family.items() if row["signal_lost_after_smoke"] == "True"]
    lines = [
        "# Zero-Zero Family Mechanism Audit",
        "",
        "Diagnostic-only audit of the three confirmatory zero-zero ties.",
        "",
        "## Answers",
        "",
        f"1. Which zero-zero families lost signal after smoke? `{', '.join(lost)}`.",
        "2. Which families were never expected to be repaired in this cycle? `recoverable_margin` was explicitly held/frozen.",
        "3. Is mixed_vehicle_sizes now too easy after geometry repair? Yes. The repair removed the unfair too-tight start, smoke had signal, and confirmatory no_agent/CHIRP both fell to zero-zero.",
        "4. Is dense_heterogeneous stochastic or schedule-dependent? The evidence points to stochastic or schedule-dependent signal: paired trace reproduced the smoke event episodes, but the held-out confirmatory seeds were zero-zero.",
        "5. Should recoverable_margin remain held? Yes. It was frozen after shield/geometry trace classification and has no confirmatory primary-safety signal.",
        "6. Which family is the highest-leverage next benchmark repair target? Dense_heterogeneous is the best repair candidate among the zero-zero families, but the overall next action remains trace collection because blackout_burst_loss has unresolved seed-level event timing.",
        "",
        "## Family Classifications",
        "",
    ]
    for family in ZERO_ZERO_FAMILIES:
        row = by_family[family]
        lines.append(f"- `{family}`: `{row['likely_zero_zero_mechanism']}`; action `{row['recommended_action']}`.")
    lines.append("")
    return "\n".join(lines)


def make_reconciliation_markdown(rows: list[dict[str, object]]) -> str:
    survived = [str(row["family"]) for row in rows if row["signal_stability"] == "stable_discriminative"]
    smoke_only = [str(row["family"]) for row in rows if row["signal_stability"] == "smoke_only_signal"]
    lines = [
        "# Hardened Smoke vs Confirmatory Reconciliation",
        "",
        "This reconciles calibration, smoke, and confirmatory primary-safety signal using frozen artifacts only.",
        "",
        "## Which Smoke Signals Survived Confirmatory",
        "",
        f"- Survived as discriminative confirmatory signal: `{', '.join(survived) if survived else 'none'}`.",
        f"- Smoke-only signal: `{', '.join(smoke_only) if smoke_only else 'none'}`.",
        "- `blackout_burst_loss` is not counted as survived because the confirmatory signal is CHIRP-only and needs trace review.",
        "- `recoverable_margin` remains held or uninterpretable.",
        "",
        "## Interpretation",
        "",
    ]
    for row in rows:
        lines.append(f"- `{row['family']}`: `{row['signal_stability']}`; {row['interpretation']}")
    lines.append("")
    return "\n".join(lines)


def make_next_priority_markdown() -> str:
    return "\n".join(
        [
            "# Hardened Next Repair Priority",
            "",
            "Diagnostic-only ranking. This does not authorize confirmatory rerun.",
            "",
            "## Ranking",
            "",
            "1. `blackout_burst_loss`: highest communication relevance and direct hardened borderline signal, but trace evidence quality is insufficient and CHIRP-specific artifact risk is nontrivial because the baseline is zero-zero.",
            "2. `dense_heterogeneous`: strongest zero-zero repair candidate because calibration/smoke signal existed and paired trace reproduced smoke events, but confirmatory loss of signal suggests stochastic or schedule-dependent exposure.",
            "3. `mixed_vehicle_sizes`: repair evidence is clean, but confirmatory zero-zero indicates the post-geometry-repair case may now be too easy; risk of recreating unfair geometry is higher.",
            "4. `recoverable_margin`: should remain held because prior trace classified shield/geometry interaction and no repair was expected this cycle.",
            "",
            "## Criteria Summary",
            "",
            "| family | primary-safety signal potential | trace evidence quality | unfair geometry risk | CHIRP-artifact risk | repair without CHIRP | communication relevance |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            "| blackout_burst_loss | medium | low | low | medium | yes | high |",
            "| dense_heterogeneous | medium | medium | low | low | yes | medium |",
            "| mixed_vehicle_sizes | medium | medium | high | low | yes | low |",
            "| recoverable_margin | low | medium | medium | medium | yes | low |",
            "",
            "## Recommendation",
            "",
            "`collect_more_trace_before_repair`",
            "",
            "Rationale: blackout_burst_loss is the most communication-relevant next target, but exact seed-level event timing is not available in the confirmatory artifacts. A repair recommendation before collecting event-timing trace would overclaim the evidence.",
            "",
            "## Final Gate Decision",
            "",
            "`benchmark-limited: collect more trace before repair`",
            "",
            "External-facing verdict: `benchmark-limited evidence package`",
            "",
        ]
    )


def main() -> int:
    existing = [str(path) for path in TARGET_OUTPUTS if path.exists()]
    if existing:
        raise SystemExit("Refusing to overwrite existing diagnostic output(s): " + "; ".join(existing))

    manifest_rows = read_csv_rows(CONFIRMATORY_DIR / "hardened_confirmatory_manifest.csv")
    fairness_rows = read_csv_rows(RESULTS_DIR / "hardened_exposure_fairness_gate.csv")
    diagnosis_rows = read_csv_rows(RESULTS_DIR / "hardened_safety_cell_diagnosis.csv")
    problems = assert_preflight(manifest_rows, fairness_rows, diagnosis_rows)
    if problems:
        raise SystemExit("Preflight failed: " + "; ".join(problems))

    per_run_rows = read_csv_rows(RESULTS_DIR / "hardened_per_run_summary.csv")
    calibration_rows = read_csv_rows(RESULTS_DIR / "hardened_calibration_gauntlet_summary.csv")
    smoke_rows = read_csv_rows(RESULTS_DIR / "hardened_smoke_gauntlet_summary.csv")
    confirmatory_rows = read_csv_rows(RESULTS_DIR / "hardened_gauntlet_summary.csv")
    scenario_rows = read_csv_rows(RESULTS_DIR / "hardened_scenario_delta.csv")
    blackout_trace_rows = read_csv_rows(RESULTS_DIR / "blackout_burst_loss_trace_windows.csv")

    blackout_rows = build_blackout_review(manifest_rows, per_run_rows, blackout_trace_rows)
    write_csv_rows(
        BLACKOUT_REVIEW_CSV,
        [
            "family",
            "seed",
            "method",
            "collision_rate",
            "near_collision_rate",
            "min_ttc",
            "primary_event_present",
            "first_primary_event_time",
            "blackout_active_at_event",
            "brake_active_at_event",
            "brake_blackout_overlap",
            "useful_comm_rate",
            "missed_critical_comm_rate",
            "false_comm_rate",
            "shield_intervention_rate",
            "likely_mechanism",
            "confidence",
            "evidence_summary",
            "recommended_action",
        ],
        blackout_rows,
    )
    write_text(BLACKOUT_REVIEW_MD, make_blackout_markdown(blackout_rows))

    zero_zero_rows = build_zero_zero_audit(calibration_rows, smoke_rows, confirmatory_rows, fairness_rows, scenario_rows)
    write_csv_rows(
        ZERO_ZERO_AUDIT_CSV,
        [
            "family",
            "calibration_no_agent_collision_rate",
            "calibration_no_agent_near_collision_rate",
            "smoke_no_agent_collision_rate",
            "smoke_no_agent_near_collision_rate",
            "confirmatory_no_agent_collision_rate",
            "confirmatory_no_agent_near_collision_rate",
            "confirmatory_chirp_collision_rate",
            "confirmatory_chirp_near_collision_rate",
            "exposure_gate_pass",
            "signal_lost_after_smoke",
            "likely_zero_zero_mechanism",
            "confidence",
            "recommended_action",
        ],
        zero_zero_rows,
    )
    write_text(ZERO_ZERO_AUDIT_MD, make_zero_zero_markdown(zero_zero_rows))

    reconciliation_rows = build_reconciliation(calibration_rows, smoke_rows, confirmatory_rows, diagnosis_rows)
    write_csv_rows(
        RECONCILIATION_CSV,
        [
            "family",
            "calibration_signal",
            "smoke_signal",
            "confirmatory_signal",
            "calibration_collision_rate",
            "smoke_collision_rate",
            "confirmatory_collision_rate",
            "calibration_near_collision_rate",
            "smoke_near_collision_rate",
            "confirmatory_near_collision_rate",
            "signal_stability",
            "interpretation",
            "recommended_action",
        ],
        reconciliation_rows,
    )
    write_text(RECONCILIATION_MD, make_reconciliation_markdown(reconciliation_rows))
    write_text(NEXT_PRIORITY_MD, make_next_priority_markdown())

    print("post-confirmatory diagnostic audit complete")
    for path in TARGET_OUTPUTS:
        print(path.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
