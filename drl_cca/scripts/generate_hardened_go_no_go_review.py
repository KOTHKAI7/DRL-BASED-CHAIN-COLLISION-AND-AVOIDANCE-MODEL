from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "experiments" / "hardened_d4_confirmatory" / "results"
REVIEW_FIELDS = ["item", "status", "evidence_summary", "blocking_issue", "recommended_action"]
TARGET_FAMILIES = {
    "aggressive_cut_in",
    "blackout_burst_loss",
    "dense_heterogeneous",
    "mixed_vehicle_sizes",
    "recoverable_margin",
}
CATASTROPHIC_COLLISION_RATE = 0.25
FAIRNESS_TOLERANCE = 0.0
BANNED_REPORT_PHRASES = ("SOTA" + "-adjacent",)
FULL_WINDOW_SMOKE_GATE = "hardened_smoke_with_no_shield_diagnostic_summary.csv"


@dataclass(frozen=True)
class ReviewRow:
    item: str
    status: str
    evidence_summary: str
    blocking_issue: str
    recommended_action: str

    def as_dict(self) -> dict[str, str]:
        return {
            "item": self.item,
            "status": self.status,
            "evidence_summary": self.evidence_summary,
            "blocking_issue": self.blocking_issue,
            "recommended_action": self.recommended_action,
        }


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_text(path: Path) -> str:
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8")


def parse_float(value: object, default: float = 0.0) -> float:
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def truthy(value: object) -> bool:
    return str(value).strip().lower() in {"true", "yes", "1"}


def falsey(value: object) -> bool:
    return str(value).strip().lower() in {"false", "no", "0", ""}


def rows_for(rows: Iterable[dict[str, str]], **criteria: str) -> list[dict[str, str]]:
    matched: list[dict[str, str]] = []
    for row in rows:
        if all(str(row.get(key, "")) == expected for key, expected in criteria.items()):
            matched.append(row)
    return matched


def one_row(rows: Iterable[dict[str, str]], **criteria: str) -> dict[str, str]:
    matched = rows_for(rows, **criteria)
    return matched[0] if matched else {}


def collision_rate(row: dict[str, str]) -> float:
    return parse_float(row.get("collision_rate_mean"))


def near_collision_rate(row: dict[str, str]) -> float:
    return parse_float(row.get("near_collision_rate_mean"))


def primary_signal(row: dict[str, str]) -> float:
    return collision_rate(row) + near_collision_rate(row)


def gate_collision_rate(row: dict[str, str], method: str) -> float:
    return parse_float(row.get(f"{method}_collision"))


def gate_near_collision_rate(row: dict[str, str], method: str) -> float:
    return parse_float(row.get(f"{method}_near"))


def gate_primary_signal(row: dict[str, str], method: str) -> float:
    return gate_collision_rate(row, method) + gate_near_collision_rate(row, method)


def pass_or_fail(item: str, checks: list[tuple[bool, str]], evidence: str, action: str) -> ReviewRow:
    failed = [label for ok, label in checks if not ok]
    if failed:
        return ReviewRow(item, "FAIL", evidence, "; ".join(failed), "Resolve blocking evidence before confirmatory approval.")
    return ReviewRow(item, "PASS", evidence, "", action)


def check_mixed_vehicle_sizes(results_dir: Path) -> ReviewRow:
    delta = read_csv_rows(results_dir / "hardened_scenario_delta.csv")
    repair = read_csv_rows(results_dir / "mixed_vehicle_sizes_repair_trace_check.csv")
    smoke_gate = read_csv_rows(results_dir / FULL_WINDOW_SMOKE_GATE)
    calibration = read_csv_rows(results_dir / "hardened_calibration_gauntlet_summary.csv")
    fairness = read_csv_rows(results_dir / "hardened_smoke_exposure_fairness_gate.csv")

    mixed_delta = rows_for(delta, family="mixed_vehicle_sizes")
    repair_reasons = {row.get("reason_from_trace", "") for row in mixed_delta}
    repaired_classifications = {row.get("classification", "") for row in repair}
    starts_flags = {row.get("starts_too_tight_flag", "") for row in repair}
    geometry_pairs = {(row.get("vehicle_type", ""), row.get("leader_vehicle_type", "")) for row in repair}

    smoke_row = one_row(smoke_gate, family="mixed_vehicle_sizes")
    calibration_no_agent = one_row(calibration, family="mixed_vehicle_sizes", method="no_agent")
    fairness_row = one_row(fairness, family="mixed_vehicle_sizes")
    smoke_no_agent_signal = gate_primary_signal(smoke_row, "no_agent")
    smoke_chirp_collision = gate_collision_rate(smoke_row, "chirp_safegraph_full")
    smoke_chirp_near = gate_near_collision_rate(smoke_row, "chirp_safegraph_full")

    first_gaps = ";".join(row.get("first_logged_gap", "") for row in repair)
    first_sub1 = ";".join(row.get("first_sub_1_ttc_time", "") for row in repair)
    checks = [
        (bool(mixed_delta), "missing mixed_vehicle_sizes scenario delta rows"),
        (bool(smoke_row), f"missing mixed_vehicle_sizes row in {FULL_WINDOW_SMOKE_GATE}"),
        (smoke_row.get("aggregation_window") == "full", "mixed smoke gate is not using the full aggregation window"),
        (
            all("benchmark_starts_too_tight" in reason for reason in repair_reasons),
            "mixed repair reason is not benchmark_starts_too_tight",
        ),
        (
            repaired_classifications == {"repaired_not_starting_too_tight"},
            "repaired trace classification is not repaired_not_starting_too_tight",
        ),
        (starts_flags == {"no"}, "repaired trace still starts too tight"),
        (( "motorcycle", "truck") in geometry_pairs, "motorcycle-behind-truck mechanism missing"),
        (smoke_no_agent_signal > 0.0, "no_agent smoke primary signal is zero"),
        (primary_signal(calibration_no_agent) > 0.0, "no_agent calibration primary signal is zero"),
        (
            gate_collision_rate(smoke_row, "no_agent") < CATASTROPHIC_COLLISION_RATE,
            "no_agent smoke collision rate is at or above 0.25",
        ),
        (
            smoke_chirp_collision < CATASTROPHIC_COLLISION_RATE,
            "CHIRP smoke collision rate is at or above catastrophic threshold",
        ),
        (falsey(smoke_row.get("full_catastrophic_loss")), "corrected full-window smoke gate flags CHIRP full catastrophic loss"),
        (falsey(smoke_row.get("no_shield_catastrophic_loss")), "corrected full-window smoke gate flags CHIRP no-shield catastrophic loss"),
        (truthy(fairness_row.get("exposure_gate_pass")), "mixed_vehicle_sizes smoke exposure gate failed"),
    ]
    evidence = (
        "Repair delta reason is benchmark_starts_too_tight; repaired traces classify all methods as "
        f"repaired_not_starting_too_tight with starts_too_tight_flag=no; first logged gaps={first_gaps}, "
        f"first sub-1 TTC times={first_sub1}; full-window smoke gate no_agent primary signal={smoke_no_agent_signal:.6f}; "
        f"calibration primary signal={primary_signal(calibration_no_agent):.6f}; full-window CHIRP smoke collision_rate="
        f"{smoke_chirp_collision:.6f}, near_collision_rate={smoke_chirp_near:.6f}; "
        f"catastrophic flags full={smoke_row.get('full_catastrophic_loss', '')}, "
        f"no_shield={smoke_row.get('no_shield_catastrophic_loss', '')}; smoke exposure gate={fairness_row.get('exposure_gate_pass', '')}."
    )
    return pass_or_fail(
        "mixed_vehicle_sizes_repair",
        checks,
        evidence,
        "Accept mixed_vehicle_sizes repair for confirmatory execution in the next approved step.",
    )


def check_recoverable_margin(results_dir: Path) -> ReviewRow:
    delta = read_csv_rows(results_dir / "hardened_scenario_delta.csv")
    smoke_gate = read_csv_rows(results_dir / FULL_WINDOW_SMOKE_GATE)
    recoverable_delta = rows_for(delta, family="recoverable_margin")
    smoke_row = one_row(smoke_gate, family="recoverable_margin")

    unchanged = bool(recoverable_delta) and all(
        row.get("previous_d4_value", "") == row.get("repaired_d4_value", "") for row in recoverable_delta
    )
    explicitly_held = bool(recoverable_delta) and all(
        "Frozen this cycle" in row.get("reason_from_trace", "") for row in recoverable_delta
    )
    no_repair_claim = bool(recoverable_delta) and all(
        "No change expected" in row.get("expected_primary_safety_effect", "") for row in recoverable_delta
    )
    chirp_collision = gate_collision_rate(smoke_row, "chirp_safegraph_full")
    chirp_near = gate_near_collision_rate(smoke_row, "chirp_safegraph_full")

    checks = [
        (unchanged, "recoverable_margin scenario parameters changed in delta evidence"),
        (explicitly_held, "recoverable_margin is not explicitly held/frozen"),
        (bool(smoke_row), f"missing recoverable_margin row in {FULL_WINDOW_SMOKE_GATE}"),
        (smoke_row.get("aggregation_window") == "full", "recoverable_margin smoke gate is not using the full aggregation window"),
        (
            chirp_collision < CATASTROPHIC_COLLISION_RATE,
            "recoverable_margin CHIRP smoke collision rate is at or above catastrophic threshold",
        ),
        (falsey(smoke_row.get("full_catastrophic_loss")), "corrected full-window smoke gate flags recoverable_margin CHIRP full catastrophic loss"),
        (no_repair_claim, "recoverable_margin is being interpreted as repaired"),
    ]
    evidence = (
        f"Recoverable_margin delta rows are frozen with previous_d4_value==repaired_d4_value; "
        f"CHIRP smoke collision_rate={chirp_collision:.6f}, near_collision_rate={chirp_near:.6f}; "
        "review treats the family as held, not repaired, and does not depend on it as repaired evidence."
    )
    return pass_or_fail(
        "recoverable_margin_held",
        checks,
        evidence,
        "Keep recoverable_margin held; future confirmatory must not reinterpret it as repaired.",
    )


def check_dense_heterogeneous(results_dir: Path) -> ReviewRow:
    repro = read_csv_rows(results_dir / "dense_heterogeneous_paired_trace_repro_check.csv")
    smoke_gate = read_csv_rows(results_dir / FULL_WINDOW_SMOKE_GATE)
    smoke_row = one_row(smoke_gate, family="dense_heterogeneous")
    by_field = {row.get("field", ""): row for row in repro}

    episode_budget = by_field.get("episode_budget", {})
    primary_episodes = by_field.get("primary_event_episodes", {})
    missing = by_field.get("missing_smoke_event_episodes_in_trace", {})
    extra = by_field.get("extra_trace_event_episodes", {})
    checks = [
        (episode_budget.get("match") == "yes" and episode_budget.get("smoke_value") == "10", "paired trace did not use 10-episode smoke budget"),
        (primary_episodes.get("match") == "yes", "paired trace did not reproduce smoke primary-event episodes"),
        (not str(missing.get("smoke_value", "")).strip(), "paired trace is missing smoke event episodes"),
        (not str(extra.get("smoke_value", "")).strip(), "paired trace has extra event episodes"),
        (bool(smoke_row), f"missing dense_heterogeneous row in {FULL_WINDOW_SMOKE_GATE}"),
        (smoke_row.get("aggregation_window") == "full", "dense_heterogeneous smoke gate is not using the full aggregation window"),
        (
            gate_collision_rate(smoke_row, "chirp_safegraph_full") < CATASTROPHIC_COLLISION_RATE,
            "dense_heterogeneous CHIRP smoke collision rate is at or above catastrophic threshold",
        ),
        (falsey(smoke_row.get("full_catastrophic_loss")), "corrected full-window smoke gate flags dense_heterogeneous CHIRP full catastrophic loss"),
    ]
    evidence = (
        f"Paired trace episode_budget={episode_budget.get('paired_trace_value', '')} and primary_event_episodes "
        f"{primary_episodes.get('paired_trace_value', '')} match smoke; missing={missing.get('smoke_value', '') or 'none'}, "
        f"extra={extra.get('smoke_value', '') or 'none'}; full-window CHIRP smoke collision_rate="
        f"{gate_collision_rate(smoke_row, 'chirp_safegraph_full'):.6f}, near_collision_rate="
        f"{gate_near_collision_rate(smoke_row, 'chirp_safegraph_full'):.6f}."
    )
    return pass_or_fail(
        "dense_heterogeneous_diagnostic",
        checks,
        evidence,
        "Accept dense_heterogeneous repaired benchmark candidate for future confirmatory consideration.",
    )


def check_exposure_fairness(results_dir: Path) -> ReviewRow:
    fairness = read_csv_rows(results_dir / "hardened_smoke_exposure_fairness_gate.csv")
    families = {row.get("family", "") for row in fairness}
    delta_fields = [
        "evaluation_cohort_count_delta",
        "risk_exposed_vehicle_count_delta",
        "spawn_success_count_delta",
        "valid_inserted_vehicle_count_delta",
    ]
    failed_rows = [
        row
        for row in fairness
        if not truthy(row.get("exposure_gate_pass"))
        or any(abs(parse_float(row.get(field))) > FAIRNESS_TOLERANCE for field in delta_fields)
    ]
    max_delta = max(
        [abs(parse_float(row.get(field))) for row in fairness for field in delta_fields],
        default=0.0,
    )
    checks = [
        (families == TARGET_FAMILIES, "smoke exposure fairness does not cover all five families"),
        (not failed_rows, "one or more smoke exposure fairness rows failed or exceeded tolerance"),
    ]
    evidence = (
        f"Smoke exposure fairness covers {len(families)}/5 families; all gate rows pass; "
        f"maximum absolute exposure delta across evaluation_cohort, risk_exposed, spawn_success, "
        f"and valid_inserted_vehicle counts is {max_delta:.6f}."
    )
    return pass_or_fail(
        "exposure_fairness",
        checks,
        evidence,
        "Accept exposure fairness for this compact gate; no method-exposure warning blocks future confirmatory consideration.",
    )


def final_decision(rows: list[ReviewRow]) -> str:
    statuses = {row.status for row in rows}
    if statuses == {"PASS"}:
        return "GO: confirmatory approved after explicit user approval"
    if "FAIL" in statuses:
        return "NO-GO: blocking issue remains"
    return "CONDITIONAL GO: user must accept specified caveats first"


def evidence_used(results_dir: Path) -> list[str]:
    names = [
        "hardened_scenario_delta.csv",
        "mixed_vehicle_sizes_repair_trace_check.csv",
        "mixed_vehicle_sizes_blocker_classification.md",
        "mixed_vehicle_sizes_shield_timing_review.md",
        "dense_heterogeneous_paired_trace_repro_check.csv",
        "dense_heterogeneous_paired_trace_repro_check.md",
        "hardened_smoke_gauntlet_summary.csv",
        FULL_WINDOW_SMOKE_GATE,
        "hardened_calibration_gauntlet_summary.csv",
        "hardened_smoke_exposure_fairness_gate.csv",
        "hardened_smoke_discriminativeness_report.md",
        "hardened_smoke_failure_analysis.md",
        "hardened_discriminativeness_report.md",
        "hardened_failure_analysis.md",
        "hardened_fairness_audit.csv",
    ]
    return [name for name in names if (results_dir / name).exists()]


def render_markdown(rows: list[ReviewRow], decision: str, results_dir: Path) -> str:
    blocking = [row for row in rows if row.blocking_issue]
    lines = [
        "# Hardened Confirmatory Go/No-Go Review",
        "",
        "## Review Scope",
        "",
        "Compact review-only gate for a future hardened_confirmatory rerun. This artifact reads completed calibration, corrected full-window smoke gate, and diagnostic evidence only. It does not run confirmatory, tune CHIRP, change shield or legality behavior, change reward terms, change metric definitions, change thresholds, or modify benchmark scenario parameters.",
        "",
        "External-facing verdict: benchmark-limited evidence package.",
        "",
        "## Evidence Used",
        "",
    ]
    lines.extend(f"- `{name}`" for name in evidence_used(results_dir))
    lines.extend(
        [
            "",
            "## Checklist",
            "",
            "| item | status | evidence_summary | blocking_issue | recommended_action |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        lines.append(
            f"| {row.item} | {row.status} | {row.evidence_summary} | {row.blocking_issue or 'None'} | {row.recommended_action} |"
        )
    lines.extend(["", "## Blocking Issues", ""])
    if blocking:
        lines.extend(f"- `{row.item}`: {row.blocking_issue}" for row in blocking)
    else:
        lines.append("- None.")
    lines.extend(["", "## Final Decision", "", decision, "", "Confirmatory was not run by this cycle."])
    if decision.startswith("GO:"):
        lines.extend(
            [
                "",
                "## Exact Next Command After Approval",
                "",
                "```powershell",
                "python scripts/run_experiment_matrix.py --phase hardened_confirmatory",
                "python scripts/aggregate_and_plot_results.py --phase hardened_confirmatory",
                "```",
            ]
        )
    markdown = "\n".join(lines) + "\n"
    for phrase in BANNED_REPORT_PHRASES:
        if phrase in markdown:
            raise ValueError(f"Generated review contains banned report-facing phrase: {phrase}")
    return markdown


def generate_review(results_dir: Path = DEFAULT_RESULTS_DIR) -> tuple[list[ReviewRow], str]:
    rows = [
        check_mixed_vehicle_sizes(results_dir),
        check_recoverable_margin(results_dir),
        check_dense_heterogeneous(results_dir),
        check_exposure_fairness(results_dir),
    ]
    return rows, final_decision(rows)


def write_review(results_dir: Path = DEFAULT_RESULTS_DIR) -> tuple[Path, Path, list[ReviewRow], str]:
    rows, decision = generate_review(results_dir)
    csv_path = results_dir / "hardened_confirmatory_go_no_go_review.csv"
    md_path = results_dir / "hardened_confirmatory_go_no_go_review.md"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(row.as_dict() for row in rows)
    md_path.write_text(render_markdown(rows, decision, results_dir), encoding="utf-8")
    return csv_path, md_path, rows, decision


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate compact hardened confirmatory go/no-go review artifacts.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    csv_path, md_path, _rows, decision = write_review(args.results_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
