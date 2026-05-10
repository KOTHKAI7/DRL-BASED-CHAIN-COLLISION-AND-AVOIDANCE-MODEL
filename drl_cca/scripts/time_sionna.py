"""
scripts/time_sionna.py — Single-episode SIONNA compute latency benchmark.

Per the review: before committing to 500 training episodes, run one full
500-step episode and log per-timestep SIONNA compute time to confirm
you're within the 80ms budget (SRS NFR-ISS-01 / ISS-01).

Usage (from drl_cca/ project root, with venv active):
    python scripts/time_sionna.py --config configs/baseline.yaml

Output:
    Prints per-step latency stats and writes results/sionna_timing.csv
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ── Import SIONNA channel directly (no SUMO needed for timing) ────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from envs.channel import SionnaV2VChannel


def main(config_path: str) -> None:
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    regime = config.get("regime", "baseline")
    channel = SionnaV2VChannel(config, regime)

    logger.info("Warming up SIONNA (first call compiles TF graph)...")
    _ = channel.compute_quality(50.0, 27.0, 27.0)
    logger.info("Warmup complete. Running 500-step timing benchmark...")

    results: list[dict] = []
    rng = np.random.default_rng(42)

    BUDGET_MS = 80.0  # SRS NFR-ISS-01 budget

    for step in range(500):
        d_v2v  = float(rng.uniform(5.0, 150.0))
        v_ego  = float(rng.uniform(0.0, 33.3))
        v_lead = float(rng.uniform(0.0, 33.3))

        t0 = time.perf_counter()
        q_t = channel.compute_quality(d_v2v, v_ego, v_lead)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        results.append({
            "step": step,
            "d_v2v": round(d_v2v, 2),
            "v_ego": round(v_ego, 2),
            "v_lead": round(v_lead, 2),
            "q_t": round(q_t, 4),
            "latency_ms": round(elapsed_ms, 3),
            "exceeds_budget": int(elapsed_ms > BUDGET_MS),
        })

    # ── Summary ───────────────────────────────────────────────────────────────
    latencies   = [r["latency_ms"] for r in results]
    over_budget = sum(r["exceeds_budget"] for r in results)

    logger.info("=" * 60)
    logger.info("SIONNA timing results (500 steps, regime=%s):", regime)
    logger.info("  Mean:   %.2f ms", np.mean(latencies))
    logger.info("  Median: %.2f ms", np.median(latencies))
    logger.info("  P95:    %.2f ms", np.percentile(latencies, 95))
    logger.info("  Max:    %.2f ms", np.max(latencies))
    logger.info("  Budget (%d ms) violations: %d / 500", BUDGET_MS, over_budget)
    if over_budget == 0:
        logger.info("  ✓ All within budget — safe to run full 500-episode training.")
    else:
        logger.warning(
            "  ✗ %d steps exceeded %d ms budget! "
            "Consider TDL→Rician fallback or reducing batch size.",
            over_budget, BUDGET_MS
        )
    logger.info("=" * 60)

    # ── Write CSV ─────────────────────────────────────────────────────────────
    out_dir = Path(__file__).resolve().parent.parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / "sionna_timing.csv"

    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    logger.info("Detailed per-step results saved: %s", out_csv)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SIONNA per-step latency benchmark")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    args = parser.parse_args()
    main(args.config)
