"""Verify M4 pilot gates and optionally create the full-matrix unlock file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from evidence_tools import EXPECTED_UNLOCK_PAYLOAD, validate_unlock_payload
    from experiment_lib import FULL_GATE_PATH, MANIFEST_PATH, RESULTS_DIR
except ModuleNotFoundError:  # Allows importing as scripts.verify_m4_pilot_gate in tests.
    from scripts.evidence_tools import EXPECTED_UNLOCK_PAYLOAD, validate_unlock_payload
    from scripts.experiment_lib import FULL_GATE_PATH, MANIFEST_PATH, RESULTS_DIR


REQUIRED_GATE_LABELS = {
    "useful_communication": "communication usefulness gate",
    "chirp_runtime": "CHIRP runtime gate",
    "gauntlet_saturation_break": "gauntlet saturation break",
    "legacy_stability": "legacy stability gate",
}

RUNTIME_GATE_P95_MS = 120.0

GATE_SPECS = {
    "useful_communication": {
        "metric": "useful_comm_rate",
        "expected_artifacts": ["results/gauntlet_summary.csv", "results/per_run_summary.csv"],
        "columns": ["useful_comm_rate_mean", "useful_comm_rate_primary", "Useful_Comm_Rate"],
        "threshold": "> 0 for CHIRP in priority gauntlet communication evidence",
    },
    "chirp_runtime": {
        "metric": "p95_step_latency_ms",
        "expected_artifacts": ["results/standard_summary.csv", "results/per_run_summary.csv"],
        "columns": ["p95_step_latency_ms_mean", "p95_step_latency_ms_primary", "P95_Step_Latency_ms"],
        "threshold": f"<= {RUNTIME_GATE_P95_MS:.1f} ms on standard realistic",
    },
    "gauntlet_saturation_break": {
        "metric": "collision_rate or near_collision_rate",
        "expected_artifacts": ["results/gauntlet_summary.csv", "results/per_run_summary.csv"],
        "columns": [
            "collision_rate_mean",
            "near_collision_rate_mean",
            "collision_rate_primary",
            "near_collision_rate_primary",
        ],
        "threshold": "non-zero hard-scenario safety signal in gauntlet evidence",
    },
    "legacy_stability": {
        "metric": "successful legacy comparator rows",
        "expected_artifacts": ["manifest.csv"],
        "columns": ["method", "status"],
        "threshold": "successful ddqn, safe_mappo_full, and heuristic_aeb_ttc manifest rows",
    },
}


def _manifest_has_chirp_and_legacy_success(manifest: pd.DataFrame) -> bool:
    if manifest.empty or "status" not in manifest.columns or "method" not in manifest.columns:
        return False
    succeeded = manifest[manifest["status"] == "succeeded"]
    methods = set(succeeded["method"].astype(str))
    return {"safe_mappo_full", "ddqn", "heuristic_aeb_ttc"}.issubset(methods)


def _candidate_artifact_paths(manifest_path: Path, results_dir: Path) -> list[Path]:
    paths = [manifest_path]
    paths.extend(sorted(results_dir.glob("*.csv")) if results_dir.exists() else [])
    paths.extend(
        [
            results_dir.parent / "EXPERIMENT_REPORT.md",
            results_dir.parent / "SOTA_READINESS_REPORT.md",
        ]
    )
    seen = set()
    unique_paths = []
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            unique_paths.append(path)
    return unique_paths


def _discover_metric_columns(paths: list[Path]) -> list[str]:
    columns = set()
    for path in paths:
        if path.suffix.lower() != ".csv" or not path.exists():
            continue
        try:
            columns.update(pd.read_csv(path, nrows=1).columns.astype(str))
        except (pd.errors.EmptyDataError, OSError):
            continue
    return sorted(columns)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, OSError):
        return pd.DataFrame()


def _numeric_column(frame: pd.DataFrame, candidates: list[str]) -> tuple[str | None, pd.Series]:
    for column in candidates:
        if column in frame.columns:
            return column, pd.to_numeric(frame[column], errors="coerce")
    return None, pd.Series(dtype=float)


def _gate_actuals(manifest: pd.DataFrame, manifest_path: Path, results_dir: Path) -> dict[str, tuple[bool, object, str]]:
    standard = _read_csv(results_dir / "standard_summary.csv")
    gauntlet = _read_csv(results_dir / "gauntlet_summary.csv")
    per_run = _read_csv(results_dir / "per_run_summary.csv")
    actuals: dict[str, tuple[bool, object, str]] = {}

    useful_frames = [gauntlet, per_run]
    useful_values = []
    useful_path = ""
    for frame, path in zip(useful_frames, [results_dir / "gauntlet_summary.csv", results_dir / "per_run_summary.csv"]):
        if frame.empty or "method" not in frame.columns:
            continue
        subset = frame[frame["method"].astype(str) == "chirp_safegraph_full"]
        _column, values = _numeric_column(subset, GATE_SPECS["useful_communication"]["columns"])
        if not values.empty:
            useful_values.extend(values.dropna().astype(float).tolist())
            useful_path = str(path)
    useful_actual = max(useful_values) if useful_values else None
    actuals["useful_communication"] = (bool(useful_values and useful_actual is not None and useful_actual > 0), useful_actual, useful_path)

    runtime_subset = pd.DataFrame()
    runtime_path = ""
    if not standard.empty and {"method", "regime"}.issubset(standard.columns):
        runtime_subset = standard[
            (standard["method"].astype(str) == "chirp_safegraph_full")
            & (standard["regime"].astype(str) == "realistic")
        ]
        runtime_path = str(results_dir / "standard_summary.csv")
    if runtime_subset.empty and not per_run.empty and {"method", "regime"}.issubset(per_run.columns):
        runtime_subset = per_run[
            (per_run["method"].astype(str) == "chirp_safegraph_full")
            & (per_run["regime"].astype(str) == "realistic")
        ]
        runtime_path = str(results_dir / "per_run_summary.csv")
    _runtime_column, runtime_values = _numeric_column(runtime_subset, GATE_SPECS["chirp_runtime"]["columns"])
    runtime_actual = float(runtime_values.max()) if not runtime_values.dropna().empty else None
    actuals["chirp_runtime"] = (
        bool(runtime_actual is not None and runtime_actual <= RUNTIME_GATE_P95_MS),
        runtime_actual,
        runtime_path,
    )

    saturation_values = []
    saturation_path = ""
    for frame, path in zip([gauntlet, per_run], [results_dir / "gauntlet_summary.csv", results_dir / "per_run_summary.csv"]):
        if frame.empty:
            continue
        for column in GATE_SPECS["gauntlet_saturation_break"]["columns"]:
            if column in frame.columns:
                saturation_values.extend(pd.to_numeric(frame[column], errors="coerce").dropna().astype(float).tolist())
                saturation_path = str(path)
    saturation_actual = max(saturation_values) if saturation_values else None
    actuals["gauntlet_saturation_break"] = (bool(saturation_values and saturation_actual is not None and saturation_actual > 0), saturation_actual, saturation_path)

    legacy_actual = sorted(set(manifest[manifest.get("status", "") == "succeeded"]["method"].astype(str))) if not manifest.empty and {"method", "status"}.issubset(manifest.columns) else []
    actuals["legacy_stability"] = (_manifest_has_chirp_and_legacy_success(manifest), ",".join(legacy_actual), str(manifest_path))
    return actuals


def infer_gate_status(manifest_path: Path = MANIFEST_PATH, results_dir: Path = RESULTS_DIR) -> dict[str, object]:
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    candidate_paths = _candidate_artifact_paths(manifest_path, results_dir)
    discovered_columns = _discover_metric_columns(candidate_paths)
    actuals = _gate_actuals(manifest, manifest_path, results_dir)
    inferred = {gate: passed for gate, (passed, _actual, _path) in actuals.items()}
    details = {}
    for gate, spec in GATE_SPECS.items():
        passed, actual_value, actual_path = actuals[gate]
        details[gate] = {
            "passed": passed,
            "metric": spec["metric"],
            "expected_artifact_path": "; ".join(spec["expected_artifacts"]),
            "discovered_candidate_artifact_paths": [str(path) for path in candidate_paths if path.exists()],
            "discovered_metric_column_names": [column for column in discovered_columns if column in spec["columns"]],
            "expected_threshold": spec["threshold"],
            "actual_value": actual_value,
            "actual_artifact_path": actual_path,
        }
    return {
        "passed": bool(all(inferred.values())),
        "gates": inferred,
        "details": details,
        "labels": REQUIRED_GATE_LABELS,
        "manifest_path": str(manifest_path),
        "unlock_path": str(FULL_GATE_PATH),
    }


def explain_missing_gates(status: dict[str, object]) -> str:
    gates = status.get("gates", {})
    details = status.get("details", {})
    if gates and all(bool(value) for value in gates.values()):
        return "All M4 pilot gates passed; no missing gate evidence detected."
    lines = ["M4 pilot gate missing-evidence explanation:"]
    for gate, passed in gates.items():
        if passed:
            continue
        detail = details.get(gate, {})
        lines.extend(
            [
                "",
                f"which gate failed: {REQUIRED_GATE_LABELS.get(gate, gate)}",
                f"metric: {detail.get('metric', '')}",
                f"expected artifact path: {detail.get('expected_artifact_path', '')}",
                "discovered candidate artifact paths: "
                + (", ".join(detail.get("discovered_candidate_artifact_paths", [])) or "none"),
                "discovered metric column names: "
                + (", ".join(detail.get("discovered_metric_column_names", [])) or "none"),
                f"expected threshold: {detail.get('expected_threshold', '')}",
                f"actual value: {detail.get('actual_value', None)}",
            ]
        )
        if detail.get("actual_artifact_path"):
            lines.append(f"actual artifact path: {detail['actual_artifact_path']}")
    return "\n".join(lines)


def write_unlock_file(path: Path = FULL_GATE_PATH) -> None:
    payload = dict(EXPECTED_UNLOCK_PAYLOAD)
    if not validate_unlock_payload(payload):
        raise RuntimeError("Internal unlock payload no longer matches the expected M4 gate contract.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-unlock", action="store_true", help="Create experiments/m4_full_unlock.json if all gates pass")
    parser.add_argument("--json", action="store_true", help="Print machine-readable status")
    parser.add_argument("--explain-missing", action="store_true", help="Explain failed gates, missing metrics, candidate paths, thresholds, and actuals")
    args = parser.parse_args()
    status = infer_gate_status()
    if args.json:
        print(json.dumps(status, indent=2))
    elif args.explain_missing:
        print(explain_missing_gates(status))
    else:
        print(f"M4 pilot gates passed: {status['passed']}")
        for key, passed in status["gates"].items():
            print(f"- {REQUIRED_GATE_LABELS[key]}: {'PASSED' if passed else 'FAILED'}")
    if args.write_unlock:
        if not status["passed"]:
            raise SystemExit("Refusing to unlock full matrix because one or more M4 pilot gates failed.")
        write_unlock_file()
        print(f"Wrote unlock file: {FULL_GATE_PATH}")


if __name__ == "__main__":
    main()
