"""
scripts/telemetry_daemon.py
Persistent observability & retraining supervisor keeping port 8000 open on 0.0.0.0.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))

from scripts.train import run_training
from src.observability.drift import generate_sample_omm_batches, run_drift_analysis
from src.observability.metrics import start_metrics_exporter

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("telemetry_daemon")


def run_daemon(
    metrics_port: int = 8000,
    drift_interval_sec: float = 30.0,
    retrain_interval_sec: float = 300.0,
    drift_threshold: float = 0.5,
    episodes_per_run: int = 100,
    run_initial_training: bool = True,
) -> None:
    # 1. Start :8000 metrics exporter once on 0.0.0.0
    start_metrics_exporter(port=metrics_port, addr="0.0.0.0")
    logger.info(f"Persistent metrics exporter active on 0.0.0.0:{metrics_port}")

    last_retrain_time = 0.0
    if run_initial_training:
        logger.info("Running initial MAPPO baseline training...")
        run_training(num_episodes=episodes_per_run, metrics_port=metrics_port, keep_alive=False)
        last_retrain_time = time.monotonic()

    cycle = 0
    while True:
        cycle += 1
        # Simulate slight drift variation across cycles until live OMM batch files are wired
        shift = 0.0 if cycle % 4 != 0 else 1.2
        ref_df, cur_df = generate_sample_omm_batches(drift_shift=shift, seed=42 + cycle)

        drift_result = run_drift_analysis(reference_df=ref_df, current_df=cur_df)
        drift_share = drift_result["drift_share"]
        drift_alert = drift_result["dataset_drift_detected"]

        logger.info(
            f"Drift check #{cycle} | drift_share={drift_share:.2f} | dataset_drift={drift_alert}"
        )

        now = time.monotonic()
        due_by_schedule = (now - last_retrain_time) >= retrain_interval_sec
        due_by_drift = drift_alert and (drift_share >= drift_threshold)

        if due_by_drift or due_by_schedule:
            reason = "drift alert" if due_by_drift else "scheduled interval"
            logger.info(f"Triggering MAPPO retraining ({reason}) while keeping :{metrics_port} open...")
            run_training(num_episodes=episodes_per_run, metrics_port=metrics_port, keep_alive=False)
            last_retrain_time = time.monotonic()

        time.sleep(drift_interval_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Persistent Constellation drift & retraining daemon")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--drift-interval", type=float, default=30.0)
    parser.add_argument("--retrain-interval", type=float, default=300.0)
    parser.add_argument("--drift-threshold", type=float, default=0.5)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--skip-initial-train", action="store_true")
    args = parser.parse_args()

    run_daemon(
        metrics_port=args.port,
        drift_interval_sec=args.drift_interval,
        retrain_interval_sec=args.retrain_interval,
        drift_threshold=args.drift_threshold,
        episodes_per_run=args.episodes,
        run_initial_training=not args.skip_initial_train,
    )


if __name__ == "__main__":
    main()