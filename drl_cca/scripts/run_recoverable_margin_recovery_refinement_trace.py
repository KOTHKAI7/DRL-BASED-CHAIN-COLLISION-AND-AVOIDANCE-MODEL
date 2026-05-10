"""Run the targeted recoverable_margin trace after recovery-aware CHIRP refinement.

This script is diagnostic-only. It runs recoverable_margin / difficulty 4 trace
jobs with full-state trace enabled, writes isolated recovery-refinement
artifacts, and stops at the targeted trace gate. It does not run calibration,
smoke, confirmatory, or overwrite completed evidence-lock artifacts.
"""

from __future__ import annotations

import csv
import os
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

try:
    from experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_GAUNTLET_LABEL, HARDENED_RESULTS_DIR, WSL_REPO
    from run_experiment_matrix import (
        WSL_DISTRO,
        build_command,
        clear_wsl_tmp_dirs,
        collect_metrics_csv,
        copy_if_exists,
        copy_trace_csvs,
        now_iso,
        sync_code_to_wsl,
        verify_wsl_runtime,
    )
    from run_recoverable_margin_full_state_causality import (
        COUNTERFACTUAL_FIELDS,
        SUMMARY_FIELDS,
        _format_float,
        _float,
        _score_events,
        _summary,
        _write_csv,
    )
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_GAUNTLET_LABEL, HARDENED_RESULTS_DIR, WSL_REPO
    from scripts.run_experiment_matrix import (
        WSL_DISTRO,
        build_command,
        clear_wsl_tmp_dirs,
        collect_metrics_csv,
        copy_if_exists,
        copy_trace_csvs,
        now_iso,
        sync_code_to_wsl,
        verify_wsl_runtime,
    )
    from scripts.run_recoverable_margin_full_state_causality import (
        COUNTERFACTUAL_FIELDS,
        SUMMARY_FIELDS,
        _format_float,
        _float,
        _score_events,
        _summary,
        _write_csv,
    )


FAMILY = "recoverable_margin"
DIFFICULTY = 4
REGIME = "realistic"
PHASE = "hardened_trace"
METHODS = [
    "no_agent",
    "heuristic_aeb_ttc",
    "chirp_safegraph_full",
    "chirp_safegraph_no_shield",
    "chirp_safegraph_no_ranker",
]
SEEDS = [45, 46, 47]
EPISODES_PER_RUN = 1

ARTIFACT_LABEL = os.environ.get("RECOVERABLE_MARGIN_TRACE_LABEL", "recovery_refinement").strip() or "recovery_refinement"
if not ARTIFACT_LABEL.replace("_", "").isalnum():
    raise ValueError("RECOVERABLE_MARGIN_TRACE_LABEL must contain only letters, numbers, and underscores")
ARTIFACT_TITLE = ARTIFACT_LABEL.replace("_", " ").title()
TRACE_STEM = f"recoverable_margin_{ARTIFACT_LABEL}_trace"
REVIEW_STEM = f"recoverable_margin_{ARTIFACT_LABEL}"

DIAGNOSTIC_DIR = HARDENED_CONFIRMATORY_DIR / "diagnostics" / TRACE_STEM
TRACE_PATH = HARDENED_RESULTS_DIR / f"{TRACE_STEM}.csv"
RUN_STATUS_PATH = HARDENED_RESULTS_DIR / f"{TRACE_STEM}_run_status.csv"
REVIEW_PATH = HARDENED_RESULTS_DIR / f"{REVIEW_STEM}_review.md"
COUNTERFACTUALS_PATH = HARDENED_RESULTS_DIR / f"{REVIEW_STEM}_counterfactuals.csv"
SUMMARY_PATH = HARDENED_RESULTS_DIR / f"{REVIEW_STEM}_summary.csv"
PRIOR_TRACE_PATH = HARDENED_RESULTS_DIR / "recoverable_margin_full_state_trace.csv"


def _run_id(method: str, seed: int) -> str:
    return f"{TRACE_STEM}__{method}__seed_{seed}"


def _run_dir(method: str, seed: int) -> Path:
    return DIAGNOSTIC_DIR / "runs" / method / f"seed_{seed}"


def _trace_command(method: str, seed: int, run_id: str) -> str:
    command = build_command(
        method=method,
        regime=REGIME,
        seed=seed,
        phase=PHASE,
        run_id=run_id,
        suite="gauntlet",
        family=FAMILY,
        difficulty=DIFFICULTY,
        gauntlet_label=HARDENED_GAUNTLET_LABEL,
        evidence_role="trace",
    )
    return f"{command} --override benchmark.trace.full_state_enabled=true"


def _log_scan_flags(log_text: str) -> dict[str, bool]:
    lower = log_text.lower()
    return {
        "route_build_error": any(token in lower for token in ("failed to build", "route error", "route build")),
        "traci_error": "traci" in lower and ("exception" in lower or "error" in lower),
        "invalid_route": "invalid route" in lower,
    }


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _copy_metrics(run_id: str, run_dir: Path) -> Path:
    metrics_path = run_dir / "metrics.csv"
    wsl_metrics = collect_metrics_csv(run_id)
    copy_if_exists(wsl_metrics, metrics_path)
    return metrics_path


def _run_wsl_trace(method: str, seed: int) -> dict[str, object]:
    run_id = _run_id(method, seed)
    run_dir = _run_dir(method, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    clear_wsl_tmp_dirs(run_id)
    command = _trace_command(method, seed, run_id)
    log_path = run_dir / "run.log"
    full_command = f"cd {shlex.quote(WSL_REPO)} && source .venv/bin/activate && export SUMO_HOME=/usr/share/sumo && {command}"
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            ["wsl.exe", "-d", WSL_DISTRO, "bash", "-lc", full_command],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        return_code = process.wait()
    metrics_path = run_dir / "metrics.csv"
    trace_path = run_dir / "trace.csv"
    status = "succeeded" if return_code == 0 else "failed"
    if return_code == 0:
        metrics_path = _copy_metrics(run_id, run_dir)
        copy_trace_csvs(run_id, run_dir)
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    flags = _log_scan_flags(log_text)
    return {
        "method": method,
        "seed": seed,
        "run_id": run_id,
        "status": status,
        "episodes": EPISODES_PER_RUN,
        "return_code": return_code,
        "trace_rows": len(_read_csv(trace_path)),
        "metrics_rows": len(_read_csv(metrics_path)),
        "run_dir": str(run_dir),
        "trace_path": str(trace_path),
        "metrics_path": str(metrics_path),
        "log_path": str(log_path),
        "missing_trace_file": not trace_path.exists(),
        "missing_metrics_file": not metrics_path.exists(),
        **flags,
    }


def _write_run_status(rows: list[dict[str, object]]) -> None:
    RUN_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "method",
        "seed",
        "run_id",
        "status",
        "episodes",
        "return_code",
        "trace_rows",
        "metrics_rows",
        "run_dir",
        "trace_path",
        "metrics_path",
        "log_path",
        "missing_trace_file",
        "missing_metrics_file",
        "route_build_error",
        "traci_error",
        "invalid_route",
    ]
    with RUN_STATUS_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _combine_trace_rows(status_rows: list[dict[str, object]]) -> int:
    combined: list[dict[str, object]] = []
    field_order: list[str] = []
    for status_row in status_rows:
        trace_path = Path(str(status_row["trace_path"]))
        trace_rows = _read_csv(trace_path)
        for row in trace_rows:
            original_seed = row.get("seed", "")
            row["episode_seed"] = original_seed
            row["run_seed"] = str(status_row["seed"])
            row["seed"] = str(status_row["seed"])
            row["run_id"] = str(status_row["run_id"])
            row["trace_source_path"] = str(trace_path)
            combined.append(row)
            for key in row:
                if key not in field_order:
                    field_order.append(key)
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with TRACE_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=field_order, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(combined)
    return len(combined)


def _primary_event_count(rows: list[dict[str, str]], method: str) -> int:
    return sum(
        1
        for row in rows
        if str(row.get("method", "")) == method
        and _float(row.get("primary_event", row.get("primary_safety_event", "0")), 0.0) > 0.0
    )


def _recovery_target_stats(rows: list[dict[str, str]], method: str) -> dict[str, float]:
    method_rows = [row for row in rows if str(row.get("method", "")) == method]
    target_rows = [row for row in method_rows if _float(row.get("recovery_target_valid"), 0.0) > 0.0]
    target_count = len(target_rows)
    row_count = len(method_rows)
    selected_count = sum(1 for row in target_rows if _float(row.get("selected_lateral_matches_recovery_target"), 0.0) > 0.0)
    right_count = sum(1 for row in target_rows if int(_float(row.get("recovery_target_lateral_action"), 0.0)) == 2)
    return {
        "row_count": float(row_count),
        "target_count": float(target_count),
        "target_rate": float(target_count / row_count) if row_count else 0.0,
        "selected_rate": float(selected_count / target_count) if target_count else 0.0,
        "right_target_rate": float(right_count / target_count) if target_count else 0.0,
    }


def _ranker_stats(rows: list[dict[str, str]], method: str) -> dict[str, float | bool]:
    method_rows = [row for row in rows if str(row.get("method", "")) == method]
    row_count = len(method_rows)
    activation_count = sum(1 for row in method_rows if _float(row.get("ranker_activated"), 0.0) > 0.0)
    mismatch_count = sum(1 for row in method_rows if _float(row.get("ranker_raw_to_selected_mismatch"), 0.0) > 0.0)
    selected_right_count = sum(1 for row in method_rows if _float(row.get("ranker_selected_right"), 0.0) > 0.0)
    threshold_values = [
        _float(row.get("ranker_max_activation_rate"), float("nan"))
        for row in method_rows
        if _float(row.get("ranker_max_activation_rate"), float("nan")) == _float(row.get("ranker_max_activation_rate"), float("nan"))
    ]
    max_activation_rate = threshold_values[0] if threshold_values else 0.02
    activation_rate = float(activation_count / row_count) if row_count else 0.0
    return {
        "row_count": float(row_count),
        "activation_count": float(activation_count),
        "activation_rate": activation_rate,
        "mismatch_count": float(mismatch_count),
        "selected_right_count": float(selected_right_count),
        "max_activation_rate": float(max_activation_rate),
        "needs_review": bool(activation_rate > float(max_activation_rate)),
    }


def _route_build_scan_clean(status_rows: list[dict[str, object]]) -> bool:
    return all(
        row.get("status") == "succeeded"
        and not bool(row.get("missing_trace_file"))
        and not bool(row.get("route_build_error"))
        and not bool(row.get("traci_error"))
        and not bool(row.get("invalid_route"))
        for row in status_rows
    )


def _write_review(status_rows: list[dict[str, object]]) -> dict[str, object]:
    rows = _read_csv(TRACE_PATH)
    prior_rows = _read_csv(PRIOR_TRACE_PATH)
    counterfactual_rows, classifications, event_scores, events = _score_events(rows)
    summary = _summary(events, classifications, event_scores)
    _write_csv(COUNTERFACTUALS_PATH, counterfactual_rows, COUNTERFACTUAL_FIELDS)
    _write_csv(SUMMARY_PATH, [summary], SUMMARY_FIELDS)

    route_clean = _route_build_scan_clean(status_rows)
    prior_full = _primary_event_count(prior_rows, "chirp_safegraph_full")
    after_full = _primary_event_count(rows, "chirp_safegraph_full")
    prior_no_shield = _primary_event_count(prior_rows, "chirp_safegraph_no_shield")
    after_no_shield = _primary_event_count(rows, "chirp_safegraph_no_shield")
    full_stats = _recovery_target_stats(rows, "chirp_safegraph_full")
    no_shield_stats = _recovery_target_stats(rows, "chirp_safegraph_no_shield")
    no_ranker_stats = _recovery_target_stats(rows, "chirp_safegraph_no_ranker")
    full_ranker_stats = _ranker_stats(rows, "chirp_safegraph_full")
    no_shield_ranker_stats = _ranker_stats(rows, "chirp_safegraph_no_shield")
    no_ranker_ranker_stats = _ranker_stats(rows, "chirp_safegraph_no_ranker")
    ranker_needs_review = bool(full_ranker_stats["needs_review"] or no_shield_ranker_stats["needs_review"])
    trace_pass = bool(route_clean and after_full < prior_full and after_no_shield <= prior_no_shield and not ranker_needs_review)
    status_label = "PASS" if trace_pass else "FAIL_STOP"
    calibration_status = "not run" if not trace_pass else "eligible with explicit next-step execution"
    smoke_status = "not run" if not trace_pass else "eligible after calibration pass"

    lines = [
        f"# Recoverable Margin {ARTIFACT_TITLE} Trace Review",
        "",
        "Diagnostic-only targeted trace after adding a config-gated recovery-aware CHIRP action ranker. chirp_safegraph_no_ranker is diagnostic-only for ranker attribution and does not replace or rename existing CHIRP baselines. No benchmark, metric, threshold, shield, or legality behavior changes were made. No calibration, smoke, or confirmatory runs are performed by this script.",
        "",
        "## Run Scope",
        "",
        f"- Family: `{FAMILY}`",
        f"- Difficulty: `{DIFFICULTY}` / `{HARDENED_GAUNTLET_LABEL}`",
        f"- Methods: {', '.join(METHODS)}",
        f"- Seeds: {', '.join(str(seed) for seed in SEEDS)}",
        f"- Episodes per run: {EPISODES_PER_RUN}",
        f"- Run count: {len(status_rows)}",
        f"- Route/build scan clean: {route_clean}",
        "",
        "## Before vs After Primary Events",
        "",
        "| method | prior primary events | after primary events |",
        "| --- | ---: | ---: |",
    ]
    for method in METHODS:
        prior_method = "chirp_safegraph_full" if method == "chirp_safegraph_no_ranker" else method
        lines.append(f"| {method} | {_primary_event_count(prior_rows, prior_method)} | {_primary_event_count(rows, method)} |")

    lines.extend(
        [
            "",
            "## Recovery Target Diagnostics",
            "",
            "| method | trace rows | target-valid rows | target rate | selected target lateral rate | right-target rate |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            (
                f"| chirp_safegraph_full | {int(full_stats['row_count'])} | {int(full_stats['target_count'])} | "
                f"{full_stats['target_rate']:.6g} | {full_stats['selected_rate']:.6g} | {full_stats['right_target_rate']:.6g} |"
            ),
            (
                f"| chirp_safegraph_no_shield | {int(no_shield_stats['row_count'])} | {int(no_shield_stats['target_count'])} | "
                f"{no_shield_stats['target_rate']:.6g} | {no_shield_stats['selected_rate']:.6g} | {no_shield_stats['right_target_rate']:.6g} |"
            ),
            (
                f"| chirp_safegraph_no_ranker | {int(no_ranker_stats['row_count'])} | {int(no_ranker_stats['target_count'])} | "
                f"{no_ranker_stats['target_rate']:.6g} | {no_ranker_stats['selected_rate']:.6g} | {no_ranker_stats['right_target_rate']:.6g} |"
            ),
            "",
            "## Ranker Diagnostics",
            "",
            "| method | trace rows | activations | activation rate | max activation rate | right selections | mismatches | needs review |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
            (
                f"| chirp_safegraph_full | {int(full_ranker_stats['row_count'])} | {int(full_ranker_stats['activation_count'])} | "
                f"{float(full_ranker_stats['activation_rate']):.6g} | {float(full_ranker_stats['max_activation_rate']):.6g} | "
                f"{int(full_ranker_stats['selected_right_count'])} | {int(full_ranker_stats['mismatch_count'])} | {full_ranker_stats['needs_review']} |"
            ),
            (
                f"| chirp_safegraph_no_shield | {int(no_shield_ranker_stats['row_count'])} | {int(no_shield_ranker_stats['activation_count'])} | "
                f"{float(no_shield_ranker_stats['activation_rate']):.6g} | {float(no_shield_ranker_stats['max_activation_rate']):.6g} | "
                f"{int(no_shield_ranker_stats['selected_right_count'])} | {int(no_shield_ranker_stats['mismatch_count'])} | {no_shield_ranker_stats['needs_review']} |"
            ),
            (
                f"| chirp_safegraph_no_ranker | {int(no_ranker_ranker_stats['row_count'])} | {int(no_ranker_ranker_stats['activation_count'])} | "
                f"{float(no_ranker_ranker_stats['activation_rate']):.6g} | {float(no_ranker_ranker_stats['max_activation_rate']):.6g} | "
                f"{int(no_ranker_ranker_stats['selected_right_count'])} | {int(no_ranker_ranker_stats['mismatch_count'])} | {no_ranker_ranker_stats['needs_review']} |"
            ),
            "",
            "## Event-Level Causality",
            "",
            "| seed | event time | vehicle | raw action | post-shield action | safe same-lane | safe lateral | best candidate | classification |",
            "| ---: | ---: | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for event in events:
        key = (event.seed, event.event_time, event.event_vehicle, event.method)
        scores = event_scores.get(key, [])
        best = max(scores, key=lambda score: score.recoverability_score) if scores else None
        lines.append(
            "| {seed} | {time} | {vehicle} | `{raw}` | `{post}` | {same} | {lat} | {best} | {classification} |".format(
                seed=event.seed,
                time=_format_float(event.event_time),
                vehicle=event.event_vehicle,
                raw=event.raw_action.to_trace_string(),
                post=event.post_shield_action.to_trace_string(),
                same=any(score.safe_action_available and score.candidate.action.lateral_action == 0 for score in scores),
                lat=any(score.safe_action_available and score.candidate.action.lateral_action != 0 for score in scores),
                best=best.candidate.action_name if best else "",
                classification=classifications.get(key, "insufficient_counterfactual_evidence"),
            )
        )

    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Targeted trace gate: `{status_label}`",
            f"- Overall causal classification from after-trace event rows: `{summary['classification']}`",
            f"- Ranker needs review: {ranker_needs_review}",
            f"- Calibration: {calibration_status}",
            f"- Smoke: {smoke_status}",
            "- Confirmatory: not run",
            "",
            "## Final Decision",
            "",
            "bounded 4/4 SOTA remains; model refinement needed" if not trace_pass else "conditional go: targeted trace passed; calibration is the next gated step",
        ]
    )
    REVIEW_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "trace_pass": trace_pass,
        "route_clean": route_clean,
        "prior_full_primary_events": prior_full,
        "after_full_primary_events": after_full,
        "classification": summary["classification"],
        "recovery_target_rate": full_stats["target_rate"],
        "selected_target_rate": full_stats["selected_rate"],
        "ranker_needs_review": ranker_needs_review,
    }


def run() -> tuple[Path, Path, Path, list[dict[str, object]], dict[str, object]]:
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)
    sync_code_to_wsl(now_iso())
    verify_wsl_runtime()
    status_rows: list[dict[str, object]] = []
    for method in METHODS:
        for seed in SEEDS:
            print(f"Running {ARTIFACT_LABEL} trace: {method} seed {seed}", flush=True)
            status_rows.append(_run_wsl_trace(method, seed))
    _write_run_status(status_rows)
    row_count = _combine_trace_rows(status_rows)
    review = _write_review(status_rows)
    print(f"Wrote {RUN_STATUS_PATH}")
    print(f"Wrote {TRACE_PATH} ({row_count} rows)")
    print(f"Wrote {REVIEW_PATH}")
    return TRACE_PATH, RUN_STATUS_PATH, REVIEW_PATH, status_rows, review


def main() -> None:
    started = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    print(f"Recoverable-margin {ARTIFACT_LABEL} trace started: {started}")
    _trace_path, _status_path, _review_path, status_rows, review = run()
    failures = [row for row in status_rows if row["status"] != "succeeded"]
    if failures:
        raise SystemExit(f"{len(failures)} {ARTIFACT_LABEL} trace runs failed; see {RUN_STATUS_PATH}")
    if not review["trace_pass"]:
        raise SystemExit(f"Targeted trace gate failed; see {REVIEW_PATH}")


if __name__ == "__main__":
    main()
