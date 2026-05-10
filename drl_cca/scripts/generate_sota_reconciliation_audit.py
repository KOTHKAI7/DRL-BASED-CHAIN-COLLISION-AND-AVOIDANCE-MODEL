from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scenarios.safety_gauntlet import apply_gauntlet_family, hardened_scenario_delta_rows

DEFAULT_EXPERIMENT_DIR = ROOT / "experiments" / "hardened_d4_confirmatory"
DEFAULT_RESULTS_DIR = DEFAULT_EXPERIMENT_DIR / "results"
TARGET_FAMILIES = ("blackout_burst_loss", "dense_heterogeneous", "mixed_vehicle_sizes")
CLASSIFICATIONS = {
    "confirmatory_schedule_mismatch",
    "too_stochastic",
    "too_easy_after_repair",
}
FAMILY_CLASSIFICATION = {
    "blackout_burst_loss": "confirmatory_schedule_mismatch",
    "dense_heterogeneous": "too_stochastic",
    "mixed_vehicle_sizes": "too_easy_after_repair",
}
AUDIT_FIELDS = [
    "family",
    "phase",
    "seed",
    "method",
    "episode_count",
    "route_parameter_hash",
    "config_sha256",
    "route_cohort_schedule",
    "scenario_delta_values",
    "first_finite_ttc",
    "min_ttc",
    "primary_event_episodes",
    "collision_rate",
    "near_collision_rate",
    "evaluation_cohort_count",
    "risk_exposed_vehicle_count",
    "spawn_success_count",
    "valid_inserted_vehicle_count",
    "exposure_fairness",
    "classification",
    "root_cause_summary",
]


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


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _parse_float(value: object, default: float = 0.0) -> float:
    try:
        text = str(value).strip()
        if not text or text.lower() in {"nan", "none"}:
            return default
        return float(text)
    except (TypeError, ValueError):
        return default


def _format_float(value: float) -> str:
    return f"{value:.6f}"


def _mean_field(rows: list[dict[str, str]], field: str) -> float:
    values = [_parse_float(row.get(field)) for row in rows if str(row.get(field, "")).strip()]
    return mean(values) if values else 0.0


def _metric_path(experiment_dir: Path, phase: str, family: str, method: str, seed: int) -> Path:
    return (
        experiment_dir
        / "runs"
        / phase
        / "gauntlet"
        / family
        / "difficulty_4"
        / method
        / "realistic"
        / f"seed_{seed}"
        / "metrics.csv"
    )


def _manifest_row(experiment_dir: Path, phase: str, family: str, method: str, seed: int) -> dict[str, str]:
    rows = _read_csv(experiment_dir / "hardened_confirmatory_manifest.csv")
    for row in rows:
        if (
            row.get("phase") == phase
            and row.get("family") == family
            and row.get("method") == method
            and row.get("seed") == str(seed)
        ):
            return row
    return {}


def _route_hash(family: str) -> str:
    config = apply_gauntlet_family(_base_config(), family, difficulty=4)
    payload = {
        "sumo": config.get("sumo", {}),
        "channel": config.get("channel", {}),
        "benchmark": config.get("benchmark", {}),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _scenario_delta_values() -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for row in hardened_scenario_delta_rows():
        family = str(row["family"])
        if family not in TARGET_FAMILIES:
            continue
        grouped.setdefault(family, []).append(f"{row['parameter_name']}={row['repaired_d4_value']}")
    return {family: "; ".join(values) for family, values in grouped.items()}


def _primary_event_episodes(rows: list[dict[str, str]]) -> list[str]:
    episodes: list[str] = []
    for row in rows:
        if _parse_float(row.get("Collision_Rate")) > 0.0 or _parse_float(row.get("Near_Collision_Rate")) > 0.0:
            episodes.append(str(row.get("Episode", "")))
    return episodes


def _first_finite_ttc(rows: list[dict[str, str]]) -> float:
    for row in rows:
        value = _parse_float(row.get("Observed_Future_Min_TTC_s"), default=10.0)
        if value < 10.0:
            return value
    return 0.0


def _root_cause(family: str) -> str:
    if family == "blackout_burst_loss":
        return "Calibration/smoke traces show blackout-brake overlap and low TTC, but completed confirmatory rows are zero for no_agent; treat as confirmatory schedule/artifact mismatch before any CHIRP tuning."
    if family == "dense_heterogeneous":
        return "Smoke and paired trace show primary-event episodes, but the signal does not survive the longer confirmatory schedule; deterministic local density coupling is needed."
    return "The geometry repair removed unfair initial pressure, but confirmatory became zero-zero; reintroduce delayed motorcycle-behind-truck pressure with bumper-gap guardrails."


def _run_row(experiment_dir: Path, family: str, phase: str, seed: int, method: str) -> dict[str, str]:
    metrics = _read_csv(_metric_path(experiment_dir, phase, family, method, seed))
    manifest = _manifest_row(experiment_dir, phase, family, method, seed)
    primary_episodes = _primary_event_episodes(metrics)
    min_ttc_values = [
        _parse_float(row.get("Observed_Future_Min_TTC_s"), default=10.0)
        for row in metrics
        if str(row.get("Observed_Future_Min_TTC_s", "")).strip()
    ]
    eval_count = _mean_field(metrics, "Evaluation_Cohort_Count")
    risk_count = _mean_field(metrics, "Risk_Exposed_Vehicle_Count")
    spawn_count = _mean_field(metrics, "Spawn_Success_Count")
    valid_count = _mean_field(metrics, "Valid_Inserted_Vehicle_Count")
    return {
        "family": family,
        "phase": phase,
        "seed": str(seed),
        "method": method,
        "episode_count": str(len(metrics)),
        "route_parameter_hash": _route_hash(family),
        "config_sha256": manifest.get("config_sha256", ""),
        "route_cohort_schedule": f"{phase}:seed_{seed}:episodes_{len(metrics)}:events_{','.join(primary_episodes) or 'none'}",
        "scenario_delta_values": _scenario_delta_values().get(family, ""),
        "first_finite_ttc": _format_float(_first_finite_ttc(metrics)),
        "min_ttc": _format_float(min(min_ttc_values) if min_ttc_values else 0.0),
        "primary_event_episodes": ";".join(primary_episodes),
        "collision_rate": _format_float(_mean_field(metrics, "Collision_Rate")),
        "near_collision_rate": _format_float(_mean_field(metrics, "Near_Collision_Rate")),
        "evaluation_cohort_count": _format_float(eval_count),
        "risk_exposed_vehicle_count": _format_float(risk_count),
        "spawn_success_count": _format_float(spawn_count),
        "valid_inserted_vehicle_count": _format_float(valid_count),
        "exposure_fairness": "pass" if eval_count == 5.0 and risk_count == 5.0 else "review",
        "classification": FAMILY_CLASSIFICATION[family],
        "root_cause_summary": _root_cause(family),
    }


def _rollup_row(family: str) -> dict[str, str]:
    return {
        "family": family,
        "phase": "family_rollup",
        "seed": "",
        "method": "no_agent",
        "episode_count": "",
        "route_parameter_hash": _route_hash(family),
        "config_sha256": "",
        "route_cohort_schedule": "see phase rows",
        "scenario_delta_values": _scenario_delta_values().get(family, ""),
        "first_finite_ttc": "",
        "min_ttc": "",
        "primary_event_episodes": "",
        "collision_rate": "",
        "near_collision_rate": "",
        "evaluation_cohort_count": "",
        "risk_exposed_vehicle_count": "",
        "spawn_success_count": "",
        "valid_inserted_vehicle_count": "",
        "exposure_fairness": "see phase rows",
        "classification": FAMILY_CLASSIFICATION[family],
        "root_cause_summary": _root_cause(family),
    }


def build_reconciliation_rows(experiment_dir: Path = DEFAULT_EXPERIMENT_DIR) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for family in TARGET_FAMILIES:
        rows.append(_rollup_row(family))
        rows.append(_run_row(experiment_dir, family, "hardened_calibration", 45, "no_agent"))
        rows.append(_run_row(experiment_dir, family, "hardened_smoke", 45, "no_agent"))
        for seed in (45, 46, 47):
            rows.append(_run_row(experiment_dir, family, "hardened_confirmatory", seed, "no_agent"))
            rows.append(_run_row(experiment_dir, family, "hardened_confirmatory", seed, "chirp_safegraph_full"))
    return [{field: row.get(field, "") for field in AUDIT_FIELDS} for row in rows]


def render_reconciliation_markdown(rows: list[dict[str, str]]) -> str:
    rollups = [row for row in rows if row["phase"] == "family_rollup"]
    lines = [
        "# SOTA Reconciliation Audit",
        "",
        "External-facing verdict: benchmark-limited evidence package.",
        "",
        "This audit reconciles calibration, smoke, and completed confirmatory artifacts before benchmark repair. It does not tune CHIRP, change metric semantics, lower thresholds, hide zero-zero ties, or authorize confirmatory reruns.",
        "",
        "## Family Classification",
        "",
        "| family | classification | root_cause_summary |",
        "| --- | --- | --- |",
    ]
    for row in rollups:
        lines.append(f"| {row['family']} | {row['classification']} | {row['root_cause_summary']} |")
    lines.extend(
        [
            "",
            "## Minimum Benchmark-Side Plan",
            "",
            "- `blackout_burst_loss`: keep the repair benchmark-side by tightening blackout/brake overlap around the no_agent risk cohort and preserving method-invariant exposure.",
            "- `dense_heterogeneous`: add deterministic same-lane local pressure around evaluated vehicles instead of only increasing global density.",
            "- `mixed_vehicle_sizes`: preserve the non-unfair geometry repair and reintroduce delayed motorcycle-behind-truck pressure with bumper-gap guardrails.",
            "- `recoverable_margin`: keep held pending separate shield/geometry review.",
            "",
            "## Audit Rows",
            "",
            "| family | phase | seed | method | episodes | collision | near | first_finite_ttc | min_ttc | primary_event_episodes | exposure_fairness |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for row in rows:
        if row["phase"] == "family_rollup":
            continue
        lines.append(
            f"| {row['family']} | {row['phase']} | {row['seed']} | {row['method']} | {row['episode_count']} | "
            f"{row['collision_rate']} | {row['near_collision_rate']} | {row['first_finite_ttc']} | {row['min_ttc']} | "
            f"{row['primary_event_episodes'] or 'none'} | {row['exposure_fairness']} |"
        )
    return "\n".join(lines) + "\n"


def write_reconciliation_audit(results_dir: Path = DEFAULT_RESULTS_DIR) -> tuple[Path, Path]:
    results_dir.mkdir(parents=True, exist_ok=True)
    experiment_dir = results_dir.parent
    rows = build_reconciliation_rows(experiment_dir)
    csv_path = results_dir / "sota_reconciliation_audit.csv"
    md_path = results_dir / "sota_reconciliation_audit.md"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=AUDIT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    md_path.write_text(render_reconciliation_markdown(rows), encoding="utf-8")
    return csv_path, md_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate SOTA reconciliation audit artifacts.")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    args = parser.parse_args()
    csv_path, md_path = write_reconciliation_audit(args.results_dir)
    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
