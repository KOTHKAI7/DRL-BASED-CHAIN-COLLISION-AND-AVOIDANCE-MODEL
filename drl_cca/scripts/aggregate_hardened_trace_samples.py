"""Aggregate tiny hardened trace-mode CSVs into one diagnostic artifact."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

try:
    from experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR
except ModuleNotFoundError:
    from scripts.experiment_lib import HARDENED_MANIFEST_PATH, HARDENED_RESULTS_DIR


TRACE_OUTPUT = HARDENED_RESULTS_DIR / "hardened_trace_samples.csv"
TRACE_REPORT = HARDENED_RESULTS_DIR / "hardened_trace_samples_report.md"


def _read_trace(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame


def main() -> None:
    manifest = pd.read_csv(HARDENED_MANIFEST_PATH)
    rows = manifest[(manifest["phase"] == "hardened_trace") & (manifest["status"] == "succeeded")].copy()
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for _, row in rows.iterrows():
        trace_path = Path(str(row["run_dir"])) / "trace.csv"
        if not trace_path.exists():
            missing.append(str(row["run_id"]))
            continue
        frame = _read_trace(trace_path)
        frame.insert(0, "run_id", row["run_id"])
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    HARDENED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(TRACE_OUTPUT, index=False)

    lines = [
        "# Hardened Trace Samples Report",
        "",
        "Trace mode is diagnostic only. It does not change CHIRP, metrics, thresholds, or frozen confirmatory evidence.",
        "",
        f"- Planned trace rows: {len(rows)} runs",
        f"- Trace files missing: {len(missing)}",
        f"- Per-step rows collected: {len(combined)}",
        "",
    ]
    if not combined.empty:
        summary = (
            combined.groupby(["family", "method"], dropna=False)
            .agg(
                trace_rows=("sim_time", "count"),
                min_ttc=("ttc", "min"),
                primary_events=("primary_safety_event", "sum"),
                collision_events=("collision_event", "sum"),
                near_collision_events=("near_collision_event", "sum"),
            )
            .reset_index()
        )
        lines.extend(["## Summary", "", _markdown_table(summary), ""])
    if missing:
        lines.extend(["## Missing Trace Files", "", "\n".join(f"- `{run_id}`" for run_id in missing), ""])
    TRACE_REPORT.write_text("\n".join(lines), encoding="utf-8")


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No rows._"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
