"""
src/observability/drift.py
Evidently AI data drift detection pipeline comparing baseline training OMM telemetry with runtime batches.
"""

import os
import numpy as np
import pandas as pd

try:
    from evidently import Report
    from evidently.presets import DataDriftPreset
    _EVIDENTLY_V07_PLUS = True
except ImportError:  # Fallback for Evidently < 0.7
    from evidently.metric_preset import DataDriftPreset  # type: ignore[no-redef]
    from evidently.report import Report  # type: ignore[no-redef]
    _EVIDENTLY_V07_PLUS = False

from src.observability.metrics import (
    EVIDENTLY_DATA_DRIFT_SCORE,
    EVIDENTLY_DRIFT_ALERT_COUNT,
    SATELLITE_ALTITUDE_MEAN_KM,
)


def generate_sample_omm_batches(
    n_samples: int = 200,
    drift_shift: float = 0.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates baseline and current orbital telemetry batches for periodic drift checks."""
    rng = np.random.default_rng(seed)
    ref_df = pd.DataFrame({
        "sat_alt_km": rng.normal(550.0, 12.0, size=n_samples),
        "inclination_deg": rng.normal(53.2, 0.4, size=n_samples),
        "mean_motion_rev_day": rng.normal(15.05, 0.08, size=n_samples),
    })
    cur_df = pd.DataFrame({
        "sat_alt_km": rng.normal(
            550.0 + drift_shift * 25.0,
            12.0 + abs(drift_shift) * 8.0,
            size=n_samples,
        ),
        "inclination_deg": rng.normal(53.2 + drift_shift * 0.6, 0.4, size=n_samples),
        "mean_motion_rev_day": rng.normal(15.05 - drift_shift * 0.15, 0.08, size=n_samples),
    })
    return ref_df, cur_df


def _extract_drift_summary(snapshot_or_report, report_dict: dict) -> tuple[float, bool]:
    """Extracts drifted-column share and dataset-drift flag across Evidently versions."""
    metrics = report_dict.get("metrics", [])
    drift_share = 0.0
    dataset_drift = False

    for entry in metrics:
        result = entry.get("result", {}) if isinstance(entry, dict) else {}
        if "share_of_drifted_columns" in result:
            drift_share = float(result["share_of_drifted_columns"])
        if "dataset_drift" in result:
            dataset_drift = bool(result["dataset_drift"])

        # Evidently 0.7+ metric entries expose metric_name / value fields
        metric_name = str(entry.get("metric_name", "")).lower() if isinstance(entry, dict) else ""
        if "driftedcolumns" in metric_name or "share" in metric_name:
            if "value" in entry and isinstance(entry["value"], (int, float)):
                drift_share = float(entry["value"])

    # If tests or metrics are present in Evidently 0.7+ snapshot dict, check drifted count
    tests = report_dict.get("tests", [])
    if not dataset_drift and tests:
        failed_tests = [t for t in tests if isinstance(t, dict) and str(t.get("status", "")).upper() == "FAIL"]
        if failed_tests and drift_share == 0.0:
            drift_share = 1.0
        dataset_drift = len(failed_tests) > 0

    return drift_share, dataset_drift


def run_drift_analysis(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    output_dir: str = "docs/assets/reports",
) -> dict:
    """
    Executes DataDriftPreset on satellite telemetry, updates Prometheus metrics,
    and generates an HTML report artifact.
    """
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "evidently_drift_report.html")

    if _EVIDENTLY_V07_PLUS:
        report = Report([DataDriftPreset()], include_tests=True)
        snapshot = report.run(current_data=current_df, reference_data=reference_df)
        report_dict = snapshot.dict() if hasattr(snapshot, "dict") else {}
        drift_share, dataset_drift = _extract_drift_summary(snapshot, report_dict)
        if hasattr(snapshot, "save_html"):
            snapshot.save_html(report_path)
    else:
        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_df, current_data=current_df)
        report_dict = report.as_dict()
        drift_share, dataset_drift = _extract_drift_summary(report, report_dict)
        report.save_html(report_path)

    EVIDENTLY_DATA_DRIFT_SCORE.set(drift_share)
    if "sat_alt_km" in current_df.columns:
        SATELLITE_ALTITUDE_MEAN_KM.set(float(current_df["sat_alt_km"].mean()))

    if dataset_drift:
        EVIDENTLY_DRIFT_ALERT_COUNT.inc()

    return {
        "dataset_drift_detected": dataset_drift,
        "drift_share": drift_share,
        "report_path": report_path,
    }