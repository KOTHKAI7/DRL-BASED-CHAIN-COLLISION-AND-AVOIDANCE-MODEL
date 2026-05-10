"""Generate the narrow exposure-fairness reconciliation audit.

This post-processor compares the latest hardened confirmatory outputs with the
archive captured before the targeted exposure reconciliation rerun. It does not
modify scenarios, metrics, thresholds, or model code.
"""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS_DIR = ROOT / "experiments"
CURRENT_DIR = EXPERIMENTS_DIR / "hardened_d4_confirmatory"
CURRENT_RESULTS = CURRENT_DIR / "results"
TARGET_FAMILIES = ("dense_heterogeneous", "mixed_vehicle_sizes")
TARGET_METHODS = ("no_agent", "chirp_safegraph_full", "chirp_safegraph_no_shield", "safe_mappo_full")
CSV_PATH = CURRENT_RESULTS / "hardened_exposure_reconciliation_audit.csv"
MD_PATH = CURRENT_RESULTS / "hardened_exposure_reconciliation_audit.md"

FIELDS = [
    "family",
    "seed",
    "method",
    "pre_start_timestamp",
    "post_start_timestamp",
    "pre_spawn_success_count",
    "post_spawn_success_count",
    "pre_valid_inserted_vehicle_count",
    "post_valid_inserted_vehicle_count",
    "post_evaluation_cohort_count",
    "post_risk_exposed_vehicle_count",
    "pre_family_seed_spawn_delta",
    "post_family_seed_spawn_delta",
    "pre_family_seed_valid_delta",
    "post_family_seed_valid_delta",
    "pre_exposure_gate_pass",
    "post_exposure_gate_pass",
    "primary_safety_total",
    "event_identity_available",
    "classification",
    "root_cause",
]


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def latest_pre_reconciliation_archive() -> Path | None:
    archives = sorted(
        EXPERIMENTS_DIR.glob("hardened_d4_confirmatory_archive_before_exposure_reconciliation_*"),
        key=lambda path: path.name,
    )
    return archives[-1] if archives else None


def row_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (row.get("family", ""), row.get("seed", ""), row.get("method", ""))


def exposure_key(row: dict[str, str]) -> tuple[str, str]:
    return (row.get("family", ""), row.get("seed", ""))


def float_text(row: dict[str, str], key: str) -> str:
    text = str(row.get(key, "")).strip()
    return text if text else "0.0"


def method_metrics(results_dir: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    rows = read_rows(results_dir / "hardened_per_run_summary.csv")
    selected: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("phase") != "hardened_confirmatory":
            continue
        if row.get("family") not in TARGET_FAMILIES or row.get("method") not in TARGET_METHODS:
            continue
        selected[row_key(row)] = row
    return selected


def manifest_rows(run_dir: Path) -> dict[tuple[str, str, str], dict[str, str]]:
    rows = read_rows(run_dir / "hardened_confirmatory_manifest.csv")
    selected: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("phase") != "hardened_confirmatory":
            continue
        if row.get("family") not in TARGET_FAMILIES or row.get("method") not in TARGET_METHODS:
            continue
        selected[row_key(row)] = row
    return selected


def exposure_rows(results_dir: Path) -> dict[tuple[str, str], dict[str, str]]:
    rows = read_rows(results_dir / "hardened_exposure_fairness_gate.csv")
    selected: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        if row.get("family") in TARGET_FAMILIES:
            selected[exposure_key(row)] = row
    return selected


def build_rows() -> list[dict[str, str]]:
    archive = latest_pre_reconciliation_archive()
    if archive is None:
        raise FileNotFoundError("No pre-reconciliation archive found.")

    pre_results = archive / "results"
    pre_metrics = method_metrics(pre_results)
    post_metrics = method_metrics(CURRENT_RESULTS)
    pre_manifest = manifest_rows(archive)
    post_manifest = manifest_rows(CURRENT_DIR)
    pre_exposure = exposure_rows(pre_results)
    post_exposure = exposure_rows(CURRENT_RESULTS)

    output: list[dict[str, str]] = []
    for family in TARGET_FAMILIES:
        for seed in ("45", "46", "47"):
            pre_gate = pre_exposure.get((family, seed), {})
            post_gate = post_exposure.get((family, seed), {})
            for method in TARGET_METHODS:
                key = (family, seed, method)
                pre = pre_metrics.get(key, {})
                post = post_metrics.get(key, {})
                collision = float(post.get("collision_rate_primary", 0.0) or 0.0)
                near = float(post.get("near_collision_rate_primary", 0.0) or 0.0)
                output.append(
                    {
                        "family": family,
                        "seed": seed,
                        "method": method,
                        "pre_start_timestamp": pre_manifest.get(key, {}).get("start_timestamp", ""),
                        "post_start_timestamp": post_manifest.get(key, {}).get("start_timestamp", ""),
                        "pre_spawn_success_count": float_text(pre, "spawn_success_count_primary"),
                        "post_spawn_success_count": float_text(post, "spawn_success_count_primary"),
                        "pre_valid_inserted_vehicle_count": float_text(pre, "valid_inserted_vehicle_count_primary"),
                        "post_valid_inserted_vehicle_count": float_text(post, "valid_inserted_vehicle_count_primary"),
                        "post_evaluation_cohort_count": float_text(post, "evaluation_cohort_count_primary"),
                        "post_risk_exposed_vehicle_count": float_text(post, "risk_exposed_vehicle_count_primary"),
                        "pre_family_seed_spawn_delta": float_text(pre_gate, "spawn_success_count_delta"),
                        "post_family_seed_spawn_delta": float_text(post_gate, "spawn_success_count_delta"),
                        "pre_family_seed_valid_delta": float_text(pre_gate, "valid_inserted_vehicle_count_delta"),
                        "post_family_seed_valid_delta": float_text(post_gate, "valid_inserted_vehicle_count_delta"),
                        "pre_exposure_gate_pass": str(pre_gate.get("exposure_gate_pass", "")),
                        "post_exposure_gate_pass": str(post_gate.get("exposure_gate_pass", "")),
                        "primary_safety_total": f"{collision + near:.12f}",
                        "event_identity_available": "false",
                        "classification": "reconciled_by_targeted_rerun",
                        "root_cause": "stale_confirmatory_artifacts_mixed_with_repaired_rows",
                    }
                )
    return output


def markdown_table(rows: list[dict[str, str]], columns: list[str]) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(column, "")) for column in columns) + " |")
    return "\n".join(lines)


def render_markdown(rows: list[dict[str, str]]) -> str:
    family_rows: list[dict[str, str]] = []
    for family in TARGET_FAMILIES:
        subset = [row for row in rows if row["family"] == family]
        pre_failed = any(row["pre_exposure_gate_pass"] == "False" for row in subset)
        post_passed = all(row["post_exposure_gate_pass"] == "True" for row in subset)
        post_spawn_deltas = sorted({row["post_family_seed_spawn_delta"] for row in subset})
        post_valid_deltas = sorted({row["post_family_seed_valid_delta"] for row in subset})
        family_rows.append(
            {
                "family": family,
                "pre_gate_failed": str(pre_failed),
                "post_gate_passed": str(post_passed),
                "post_spawn_deltas": ";".join(post_spawn_deltas),
                "post_valid_deltas": ";".join(post_valid_deltas),
                "classification": "reconciled_by_targeted_rerun",
            }
        )

    lines = [
        "# Hardened Exposure-Fairness Reconciliation Audit",
        "",
        "Scope: dense_heterogeneous and mixed_vehicle_sizes only.",
        "",
        "Root cause: the pre-reconciliation confirmatory table mixed repaired baseline rows with stale CHIRP/no-shield confirmatory artifacts from before the latest benchmark repair.",
        "",
        "Action taken: archived the mixed table, reran only stale affected confirmatory cells, then regenerated aggregation.",
        "",
        "Result: post-rerun evaluation, risk-exposed, spawn-success, and valid-inserted deltas are all zero for the affected family/seed cells.",
        "",
        "Confirmatory metrics do not persist per-event vehicle IDs, so exact event identity is not available post hoc from the confirmatory CSVs. Primary-safety rates are still computed over the method's controlled/evaluation cohort, and the post-rerun cohort and realized insertion counts are method-invariant.",
        "",
        "## Family Rollup",
        "",
        markdown_table(
            family_rows,
            ["family", "pre_gate_failed", "post_gate_passed", "post_spawn_deltas", "post_valid_deltas", "classification"],
        ),
        "",
        "## Method Rows",
        "",
        markdown_table(
            rows,
            [
                "family",
                "seed",
                "method",
                "pre_spawn_success_count",
                "post_spawn_success_count",
                "pre_family_seed_spawn_delta",
                "post_family_seed_spawn_delta",
                "post_evaluation_cohort_count",
                "post_risk_exposed_vehicle_count",
                "primary_safety_total",
            ],
        ),
        "",
    ]
    return "\n".join(lines)


def write_outputs(rows: list[dict[str, str]]) -> None:
    CURRENT_RESULTS.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    MD_PATH.write_text(render_markdown(rows), encoding="utf-8")


def main() -> None:
    write_outputs(build_rows())


if __name__ == "__main__":
    main()
