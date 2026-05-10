"""Run and summarize a narrow recoverable_margin trace diagnosis.

This diagnostic intentionally does not modify the hardened confirmatory manifest.
It runs recoverable_margin / difficulty 4 / hard_discriminative trace rows only,
then writes compact CSV and Markdown summaries for repair/no-repair review.
"""

from __future__ import annotations

import csv
import math
import shlex
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    from experiment_lib import HARDENED_CONFIRMATORY_DIR, HARDENED_GAUNTLET_LABEL, ROOT, WSL_EXPERIMENTS, WSL_REPO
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
except ModuleNotFoundError:
    from scripts.experiment_lib import (
        HARDENED_CONFIRMATORY_DIR,
        HARDENED_GAUNTLET_LABEL,
        ROOT,
        WSL_EXPERIMENTS,
        WSL_REPO,
    )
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


FAMILY = "recoverable_margin"
DIFFICULTY = 4
REGIME = "realistic"
PHASE = "hardened_trace"
METHODS = ["no_agent", "heuristic_aeb_ttc", "chirp_safegraph_full", "chirp_safegraph_no_shield"]
SEEDS = [45, 46, 47]
DIAGNOSTIC_DIR = HARDENED_CONFIRMATORY_DIR / "diagnostics" / "recoverable_margin_trace_diagnosis"
CSV_PATH = HARDENED_CONFIRMATORY_DIR / "results" / "recoverable_margin_trace_diagnosis.csv"
MD_PATH = HARDENED_CONFIRMATORY_DIR / "results" / "recoverable_margin_trace_diagnosis.md"


def _float(value: object, default: float = math.nan) -> float:
    try:
        text = str(value).strip()
        if text.lower() in {"inf", "infinity"}:
            return math.inf
        if text.lower() in {"-inf", "-infinity"}:
            return -math.inf
        return float(text)
    except (TypeError, ValueError):
        return default


def _event_rows(rows: list[dict[str, str]], field: str) -> list[dict[str, str]]:
    return [row for row in rows if _float(row.get(field, "0"), 0.0) > 0.0]


def _first_row(rows: list[dict[str, str]], predicate) -> dict[str, str] | None:
    for row in rows:
        if predicate(row):
            return row
    return None


def _row_value(row: dict[str, str] | None, field: str, default: str = "") -> str:
    if not row:
        return default
    return str(row.get(field, default))


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _mean_metric(rows: list[dict[str, str]], column: str) -> float:
    values = [_float(row.get(column, "")) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return math.nan
    return sum(values) / len(values)


def _run_dir(method: str, seed: int) -> Path:
    return DIAGNOSTIC_DIR / "runs" / method / f"seed_{seed}"


def _run_id(method: str, seed: int) -> str:
    return f"recoverable_margin_trace_diagnosis__{method}__seed_{seed}"


def _copy_metrics(run_id: str, run_dir: Path) -> Path:
    wsl_metrics = collect_metrics_csv(run_id)
    metrics_path = run_dir / "metrics.csv"
    copy_if_exists(wsl_metrics, metrics_path)
    return metrics_path


def _run_wsl_trace(method: str, seed: int) -> None:
    run_id = _run_id(method, seed)
    run_dir = _run_dir(method, seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    clear_wsl_tmp_dirs(run_id)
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
    if return_code != 0:
        raise RuntimeError(f"Trace diagnosis run failed for {method} seed {seed}; see {log_path}")
    _copy_metrics(run_id, run_dir)
    copy_trace_csvs(run_id, run_dir)


def _summarize_run(method: str, seed: int) -> dict[str, object]:
    run_dir = _run_dir(method, seed)
    metrics = _read_csv(run_dir / "metrics.csv")
    trace = _read_csv(run_dir / "trace.csv")
    finite_ttc = [row for row in trace if math.isfinite(_float(row.get("ttc", "")))]
    min_row = min(finite_ttc, key=lambda row: _float(row.get("ttc", "")), default=None)
    first_finite = finite_ttc[0] if finite_ttc else None
    first_sub_2 = _first_row(trace, lambda row: _float(row.get("ttc", "")) < 2.0)
    first_sub_1 = _first_row(trace, lambda row: _float(row.get("ttc", "")) < 1.0)
    collision_rows = _event_rows(trace, "collision_event")
    near_rows = _event_rows(trace, "near_collision_event")
    primary_rows = _event_rows(trace, "primary_safety_event")
    primary_row = primary_rows[0] if primary_rows else None
    shield_rows = [
        row
        for row in trace
        if _float(row.get("shield_action", "0"), 0.0) > 0.0
        or str(row.get("raw_action", "")) != str(row.get("post_shield_action", ""))
    ]
    first_shield = shield_rows[0] if shield_rows else None
    primary_time = _float(_row_value(primary_row, "sim_time"), math.inf)
    event_near_spawn = math.isfinite(primary_time) and primary_time <= 0.5
    event_after_dynamics = math.isfinite(primary_time) and primary_time > 0.5
    log_text = (run_dir / "run.log").read_text(encoding="utf-8", errors="replace") if (run_dir / "run.log").exists() else ""
    route_log_clean = not any(token in log_text.lower() for token in ["traceback", "traci.exception", "route error", "failed to build"])

    return {
        "family": FAMILY,
        "method": method,
        "seed": seed,
        "run_id": _run_id(method, seed),
        "trace_path": str(run_dir / "trace.csv"),
        "metrics_path": str(run_dir / "metrics.csv"),
        "route_log_clean": route_log_clean,
        "trace_rows": len(trace),
        "episode_count": len(metrics),
        "evaluation_cohort_count": _mean_metric(metrics, "Evaluation_Cohort_Count"),
        "risk_exposed_vehicle_count": _mean_metric(metrics, "Risk_Exposed_Vehicle_Count"),
        "spawn_success_count": _mean_metric(metrics, "Spawn_Success_Count"),
        "valid_inserted_vehicle_count": _mean_metric(metrics, "Valid_Inserted_Vehicle_Count"),
        "first_finite_ttc_time": _row_value(first_finite, "sim_time"),
        "first_finite_ttc_vehicle": _row_value(first_finite, "vehicle_id"),
        "min_ttc": _float(_row_value(min_row, "ttc")),
        "min_ttc_time": _row_value(min_row, "sim_time"),
        "min_ttc_vehicle": _row_value(min_row, "vehicle_id"),
        "first_sub_2_ttc_time": _row_value(first_sub_2, "sim_time"),
        "first_sub_1_ttc_time": _row_value(first_sub_1, "sim_time"),
        "collision_event_time": _row_value(collision_rows[0], "sim_time") if collision_rows else "",
        "near_collision_event_time": _row_value(near_rows[0], "sim_time") if near_rows else "",
        "primary_event_time": _row_value(primary_row, "sim_time"),
        "primary_event_vehicle": _row_value(primary_row, "vehicle_id"),
        "leader_vehicle": _row_value(primary_row or min_row, "leader_id"),
        "lane": _row_value(primary_row or min_row, "lane_id"),
        "gap": _row_value(primary_row or min_row, "leader_gap"),
        "relative_speed": _row_value(primary_row or min_row, "relative_speed_to_leader"),
        "raw_action": _row_value(primary_row or min_row, "raw_action"),
        "post_shield_action": _row_value(primary_row or min_row, "post_shield_action"),
        "shield_intervention": _row_value(primary_row or min_row, "shield_action"),
        "legality_mask": _row_value(primary_row or min_row, "legality_mask_applied"),
        "first_shield_time": _row_value(first_shield, "sim_time"),
        "first_shield_vehicle": _row_value(first_shield, "vehicle_id"),
        "shield_override_count": len(shield_rows),
        "primary_event_count": len(primary_rows),
        "collision_event_count": len(collision_rows),
        "near_collision_event_count": len(near_rows),
        "event_near_spawn": event_near_spawn,
        "event_after_dynamics": event_after_dynamics,
    }


def _classify(rows: list[dict[str, object]]) -> tuple[str, str]:
    by_method: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        by_method[str(row["method"])].append(row)

    no_rows = by_method.get("no_agent", [])
    aeb_rows = by_method.get("heuristic_aeb_ttc", [])
    chirp_rows = by_method.get("chirp_safegraph_full", [])
    no_shield_rows = by_method.get("chirp_safegraph_no_shield", [])

    no_primary = sum(int(row["primary_event_count"]) for row in no_rows)
    aeb_primary = sum(int(row["primary_event_count"]) for row in aeb_rows)
    chirp_primary = sum(int(row["primary_event_count"]) for row in chirp_rows)
    no_shield_primary = sum(int(row["primary_event_count"]) for row in no_shield_rows)
    no_min = min((_float(row["min_ttc"]) for row in no_rows), default=math.inf)
    aeb_min = min((_float(row["min_ttc"]) for row in aeb_rows), default=math.inf)
    no_sub_2 = any(str(row["first_sub_2_ttc_time"]) for row in no_rows)
    aeb_sub_2 = any(str(row["first_sub_2_ttc_time"]) for row in aeb_rows)
    chirp_shield_events = [
        row
        for row in chirp_rows
        if int(row["primary_event_count"]) > 0
        and str(row["raw_action"]) != str(row["post_shield_action"])
    ]

    if no_primary == 0 and aeb_primary == 0 and no_min > 2.0 and aeb_min > 2.0 and chirp_primary == 0:
        return (
            "scenario_too_easy",
            "no_agent and AEB never cross the primary boundary and CHIRP-only prior events did not reproduce.",
        )
    if no_primary == 0 and aeb_primary == 0 and not no_sub_2 and not aeb_sub_2 and chirp_primary > 0 and chirp_shield_events:
        return (
            "shield_geometry_interaction",
            "CHIRP-only primary events reproduce while no_agent/AEB stay above 2s TTC; CHIRP event rows show raw/post-shield divergence.",
        )
    if no_primary == 0 and aeb_primary == 0 and (no_sub_2 or aeb_sub_2):
        return (
            "recovery_boundary_too_late",
            "no_agent or AEB reaches sub-2s TTC but not primary-safety events, so the boundary is near but not discriminative.",
        )
    if no_primary > 0 and chirp_primary == 0 and no_shield_primary == 0:
        return (
            "repairable_benchmark_mechanism",
            "no_agent reaches primary-safety events while CHIRP variants do not in trace; this supports calibration/smoke repair review.",
        )
    if no_primary > 0 and chirp_primary > 0:
        return (
            "repairable_benchmark_mechanism",
            "recoverable_margin is trace-discriminative but needs calibration/smoke to determine whether CHIRP is trapped or robust.",
        )
    return (
        "trace_insufficient",
        "Trace rows do not provide a decisive benchmark-side or model-side classification.",
    )


def _write_outputs(rows: list[dict[str, object]], classification: str, rationale: str) -> None:
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "family",
        "method",
        "seed",
        "run_id",
        "trace_path",
        "metrics_path",
        "route_log_clean",
        "trace_rows",
        "episode_count",
        "evaluation_cohort_count",
        "risk_exposed_vehicle_count",
        "spawn_success_count",
        "valid_inserted_vehicle_count",
        "first_finite_ttc_time",
        "first_finite_ttc_vehicle",
        "min_ttc",
        "min_ttc_time",
        "min_ttc_vehicle",
        "first_sub_2_ttc_time",
        "first_sub_1_ttc_time",
        "collision_event_time",
        "near_collision_event_time",
        "primary_event_time",
        "primary_event_vehicle",
        "leader_vehicle",
        "lane",
        "gap",
        "relative_speed",
        "raw_action",
        "post_shield_action",
        "shield_intervention",
        "legality_mask",
        "first_shield_time",
        "first_shield_vehicle",
        "shield_override_count",
        "primary_event_count",
        "collision_event_count",
        "near_collision_event_count",
        "event_near_spawn",
        "event_after_dynamics",
        "classification",
        "classification_rationale",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "classification": classification, "classification_rationale": rationale})

    lines = [
        "# Recoverable Margin Trace Diagnosis",
        "",
        "Diagnostic-only artifact. It changes no scenario parameters, CHIRP code, metric definitions, thresholds, or confirmatory manifest rows.",
        "",
        f"- Generated: {datetime.now(timezone.utc).astimezone().isoformat(timespec='seconds')}",
        f"- Family: `{FAMILY}`",
        f"- Difficulty / label: `{DIFFICULTY}` / `{HARDENED_GAUNTLET_LABEL}`",
        f"- Methods: {', '.join(METHODS)}",
        f"- Seeds: {', '.join(str(seed) for seed in SEEDS)}",
        f"- Classification: `{classification}`",
        f"- Rationale: {rationale}",
        "",
        "## Trace Summary",
        "",
        "| method | seed | min TTC | first sub-2s | first sub-1s | primary events | primary time | primary vehicle | leader | gap | rel speed | raw action | post-shield action | route log clean |",
        "| --- | ---: | ---: | --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            "| {method} | {seed} | {min_ttc:.6g} | {first_sub_2_ttc_time} | {first_sub_1_ttc_time} | {primary_event_count} | {primary_event_time} | {primary_event_vehicle} | {leader_vehicle} | {gap} | {relative_speed} | `{raw_action}` | `{post_shield_action}` | {route_log_clean} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## Repair Decision Guidance",
            "",
            "- A benchmark repair is justified only if the trace shows a method-invariant recoverable-margin mechanism that makes `no_agent` approach or cross the primary-safety boundary without uniquely trapping CHIRP.",
            "- A CHIRP-only primary event with shield/raw action divergence remains a shield/geometry interaction until a repaired benchmark first proves no-agent discriminativeness.",
            "- If `no_agent` and AEB stay above the TTC boundary across seeds, the immediate cause of zero-zero is insufficient benchmark pressure, not CHIRP weakness.",
        ]
    )
    MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    DIAGNOSTIC_DIR.mkdir(parents=True, exist_ok=True)
    sync_stamp = now_iso()
    sync_code_to_wsl(sync_stamp)
    verify_wsl_runtime()
    for method in METHODS:
        for seed in SEEDS:
            print(f"Running {FAMILY} trace diagnosis: {method} seed {seed}", flush=True)
            _run_wsl_trace(method, seed)
    rows = [_summarize_run(method, seed) for method in METHODS for seed in SEEDS]
    classification, rationale = _classify(rows)
    _write_outputs(rows, classification, rationale)
    print(f"Wrote {CSV_PATH}")
    print(f"Wrote {MD_PATH}")
    print(f"Classification: {classification} - {rationale}")


if __name__ == "__main__":
    main()
