"""Phase F2.3a corrections: validation diagnostics, ablations, and predictions.

Read-only with respect to the frozen F2.3a selections, selected model
artifacts, original candidate validation metrics, F1 artifacts, and F2.2
feature artifacts. All analyses use the 2024 validation split only; 2025 test
lines are skipped before target/feature parsing by the shared safe loader.

Outputs:
  models/f2/selection/validation_predictions/*.csv.gz
  models/f2/selection/validation_predictions/manifest.json
  models/f2/selection/fixed_config_models/*.joblib (3 non-selected HGB cases)
  models/f2/selection/fixed_config_reproduction_metrics.csv
  reports/forecasting/phase_f2_validation_*.csv
  reports/forecasting/phase_f2_explicit_ablation_comparisons.csv
  reports/forecasting/phase_f2_validation_prediction_manifest.json

Run:
  .venv/bin/python src/analyze_f2_selection_corrections.py
"""
from __future__ import annotations

import calendar
import gc
import gzip
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from build_f2_features import prepare_f2_modeling_frames
from forecasting_utils import (
    FEATURE_COLUMNS,
    HIGH_DEMAND_WARD_DAY_THRESHOLD,
    ROOT,
    SCENARIOS,
    SPLIT_BOUNDS,
    metric_dict,
)
from train_f2_selection import (
    EXPECTED_ROWS,
    EXPERIMENTS,
    F1_MODELS_DIR,
    F2_MODELS_DIR,
    FEATURE_SCHEMA_PATH,
    FIXED_HGB_CANDIDATE,
    FIXED_POISSON_ALPHA,
    MODEL_FAMILIES,
    REPORTS_DIR,
    SELECTION_DIR,
    VALIDATION_LEVELS,
    _bias_columns,
    load_f2_train_validation,
    make_hgb_model,
    make_poisson_pipeline,
    predict_nonnegative,
    sha256_file,
)

F2_SUMMARY_PATH = F2_MODELS_DIR / "feature_build_summary.json"
F1_METRICS_PATH = REPORTS_DIR / "metrics_overall.csv"
FIXED_SENSITIVITY_PATH = REPORTS_DIR / "phase_f2_fixed_config_sensitivity.csv"
CANDIDATE_METRICS_PATH = REPORTS_DIR / "phase_f2_candidate_validation_metrics.csv"

VALIDATION_PREDICTIONS_DIR = SELECTION_DIR / "validation_predictions"
FIXED_CONFIG_MODELS_DIR = SELECTION_DIR / "fixed_config_models"
FIXED_REPRO_METRICS_PATH = SELECTION_DIR / "fixed_config_reproduction_metrics.csv"
MANIFEST_PATHS = (
    VALIDATION_PREDICTIONS_DIR / "manifest.json",
    REPORTS_DIR / "phase_f2_validation_prediction_manifest.json",
)

OUTAGE_EXCLUDED_DATES = (
    "2024-08-30",
    "2024-08-31",
    "2024-09-01",
    "2024-09-02",
)
EXPECTED_ZERO_CITY_DATES = set(OUTAGE_EXCLUDED_DATES)
EXPECTED_FIXED_NONSELECTED = {
    ("alias_applied", "C", "hgb_poisson"),
    ("alias_withheld", "B", "hgb_poisson"),
    ("alias_withheld", "D", "hgb_poisson"),
}
EXPECTED_SELECTED_FIXED_CASES = {
    (s, e, f)
    for s in SCENARIOS
    for e in EXPERIMENTS
    for f in MODEL_FAMILIES
} - EXPECTED_FIXED_NONSELECTED

# SHA-256 hashes recorded before any correction work. Frozen F2.3a outputs,
# F1 artifacts, and F2.2 feature/metadata artifacts must remain byte-identical.
EXPECTED_PROTECTED_HASHES = {
    "models/f2/selection/selected_configs.json": "b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3",
    "models/f2/selection/training_metadata.json": "004e3a9b57c9d9b40f2b34ec22d2ec3e474f8a35d0e2000cd3ca7210abec63c2",
    "models/f2/selection/model_selection_summary.json": "f9d187edb9e479c54bf6e4b562d759245809df9e3671a33270848fd2ab386e6f",
    "reports/forecasting/phase_f2_candidate_validation_metrics.csv": "cf3d7d0e5db5fc3ae56384f813807b9e3190b97e070341e7b65d82478485ec6f",
    "reports/forecasting/phase_f2_selected_model_metrics.csv": "c6a2ed65c4fd35524e138f8613a051efaeab41e260342891bf5af9b7d8d5efc1",
    "reports/forecasting/phase_f2_fixed_config_sensitivity.csv": "b9bb345cbe17ff60bdd352da2dcf7bf2899f5b28ff2b03585dd08b2a84769952",
    "reports/forecasting/phase_f2_experiment_comparison.csv": "057194523b6e94e170c50f84c869ecdcc8b39aabcc20b2b235d2bbc2d11f1b21",
    "models/f2/selection/selected_models/B_alias_applied_hgb_poisson.joblib": "cd808f34038906390d9eb8892f10477a39d3e10f26d15df4574383e5418ba930",
    "models/f2/selection/selected_models/B_alias_applied_poisson_glm.joblib": "da4267291121f0f06daa3a76ed9438265e5dbada8c97d7fb2d90bb45dcb6b4ce",
    "models/f2/selection/selected_models/B_alias_withheld_hgb_poisson.joblib": "a01b77f7137a606b2c95905f3da5cbad213cfde4067fcd57ad17819213aa1308",
    "models/f2/selection/selected_models/B_alias_withheld_poisson_glm.joblib": "2cc9a4e46ec4816b02ff9900395e197928d5ddb9f23b2755e0d6587087320db4",
    "models/f2/selection/selected_models/C_alias_applied_hgb_poisson.joblib": "20f07639f3c4c61e90168f7c2b9aede01675570b00e224e835caedfe6da993bd",
    "models/f2/selection/selected_models/C_alias_applied_poisson_glm.joblib": "5f0b172fa663123ff7bc4046e94f536c6a7f6e123275530be353cd3830c52d62",
    "models/f2/selection/selected_models/C_alias_withheld_hgb_poisson.joblib": "7555f1c27630f17b0874e42bc5b079ddaa4bc3a62a4de119df10b181b7242094",
    "models/f2/selection/selected_models/C_alias_withheld_poisson_glm.joblib": "8149791b93d59280e35f4af2b11229af55ac1d8db2d778a2e3cc1e1a7c1cc9ce",
    "models/f2/selection/selected_models/D_alias_applied_hgb_poisson.joblib": "151a1abc319def87ba5b09dbc6a6c0e43ba41ac0e2e42fc43e2041c5b4aa7a9e",
    "models/f2/selection/selected_models/D_alias_applied_poisson_glm.joblib": "9b744ca2663ca419fc23dab8198e863ca0e98d98c22e2f726e903870638810bc",
    "models/f2/selection/selected_models/D_alias_withheld_hgb_poisson.joblib": "399516cb9dbda26b539601a68aa27dda2d320ac61010f685a86c9a7d00b18470",
    "models/f2/selection/selected_models/D_alias_withheld_poisson_glm.joblib": "615d273aa2c360deabb29f3546ea84fbf0a6b095595db7fd6642388a36727da6",
}

DIAGNOSTIC_FILENAMES = (
    "phase_f2_validation_per_ward.csv",
    "phase_f2_validation_demand_slices.csv",
    "phase_f2_validation_alias_ward_slices.csv",
    "phase_f2_validation_city_day_slices.csv",
    "phase_f2_validation_calendar_patterns.csv",
    "phase_f2_validation_monthly_city_series.csv",
    "phase_f2_validation_city_zero_days.csv",
    "phase_f2_validation_residual_summary.csv",
    "phase_f2_validation_actual_count_bins.csv",
    "phase_f2_validation_outage_sensitivity.csv",
)
ABLATION_FILENAME = "phase_f2_explicit_ablation_comparisons.csv"

METRIC_COLUMNS = (
    "n_units",
    "actual_sum",
    "pred_sum",
    "mean_actual",
    "mean_prediction",
    "MAE",
    "RMSE",
    "WAPE",
    "poisson_deviance",
    "bias_mean",
    "bias_total",
    "bias_pct",
)
ERROR_METRICS = ("MAE", "RMSE", "WAPE", "poisson_deviance")

WARD_DEMAND_SLICES = (
    ("zero_actual", "actual == 0", None),
    ("positive_actual", "actual > 0", None),
    (
        "high_demand_ge_10",
        f"actual >= {HIGH_DEMAND_WARD_DAY_THRESHOLD}",
        float(HIGH_DEMAND_WARD_DAY_THRESHOLD),
    ),
    (
        "lower_demand_lt_10",
        f"actual < {HIGH_DEMAND_WARD_DAY_THRESHOLD}",
        float(HIGH_DEMAND_WARD_DAY_THRESHOLD),
    ),
)
CITY_DEMAND_SLICES = (
    ("zero_actual", "actual == 0", 0.0),
    ("positive_actual", "actual > 0", None),
    ("high_demand_ge_train_p95", "actual >= training-period city-day actual p95", None),
    ("below_train_p95", "actual < training-period city-day actual p95", None),
)
ACTUAL_COUNT_BINS = (
    ("0", -0.5, 0.5, "actual == 0"),
    ("1", 0.5, 1.5, "0 < actual <= 1"),
    ("2-3", 1.5, 3.5, "1 < actual <= 3"),
    ("4-7", 3.5, 7.5, "3 < actual <= 7"),
    ("8-15", 7.5, 15.5, "7 < actual <= 15"),
    ("16+", 15.5, float("inf"), "actual > 15"),
)
COMPARISONS = (
    ("A_vs_B", "A", "B", "A vs B — incremental OSM effect"),
    ("A_vs_C", "A", "C", "A vs C — incremental weather effect"),
    ("B_vs_D", "B", "D", "B vs D — incremental weather effect given OSM"),
    ("C_vs_D", "C", "D", "C vs D — incremental OSM effect given weather"),
    ("B_vs_C", "B", "C", "B vs C — relative OSM versus weather contribution"),
)
COMPARISON_CONFIG_TYPES = ("selected", "fixed_sensitivity")
COMPARISON_CONTEXT_KEYS = (
    "ward_day|all",
    "city_day|all",
    "city_month|all",
    "ward_month|all",
    "ward_day|zero_actual",
    "ward_day|positive_actual",
    "ward_day|high_demand_ge_10",
    "ward_day|lower_demand_lt_10",
    "city_day|zero_actual",
    "city_day|positive_actual",
    "city_day|high_demand_ge_train_p95",
    "city_day|below_train_p95",
)
PREDICTION_COLUMNS = [
    "date",
    "ward_no",
    "alias_scenario",
    "experiment",
    "model_family",
    "config_type",
    "configuration_id",
    "actual",
    "prediction",
]


# ---------------------------------------------------------------------------
# Integrity helpers
# ---------------------------------------------------------------------------
def verify_protected_artifacts(configs: dict[str, Any]) -> dict[str, Any]:
    """Verify all frozen/input artifacts remain byte-identical to pre-correction."""
    mismatches = []
    checked = {}
    for rel_path, expected in EXPECTED_PROTECTED_HASHES.items():
        path = ROOT / rel_path
        if not path.is_file():
            mismatches.append((rel_path, "missing", expected))
            continue
        actual = sha256_file(path)
        checked[rel_path] = actual
        if actual != expected:
            mismatches.append((rel_path, actual, expected))
    if mismatches:
        raise AssertionError(f"Protected artifact hashes changed: {mismatches}")

    # F1 and F2.2 hashes embedded in the frozen selected_configs payload.
    f1_expected = configs["input_integrity"]["f1_artifact_sha256"]
    f2_expected = {
        **configs["input_integrity"]["f2_2_feature_dataset_sha256"],
        **configs["data_hashes"]["f2_2_metadata_sha256"],
    }
    f1_checked = {}
    for rel_path, expected in sorted(f1_expected.items()):
        actual = sha256_file(ROOT / rel_path)
        f1_checked[rel_path] = actual
        if actual != expected:
            mismatches.append((rel_path, actual, expected))
    f2_checked = {}
    for rel_path, expected in sorted(f2_expected.items()):
        actual = sha256_file(ROOT / rel_path)
        f2_checked[rel_path] = actual
        if actual != expected:
            mismatches.append((rel_path, actual, expected))
    if mismatches:
        raise AssertionError(f"F1/F2.2 artifact hashes changed: {mismatches}")

    # The currently saved selected model artifact hashes must match the freeze.
    selected_artifacts = {}
    if sha256_file(SELECTION_DIR / "selected_configs.json") == EXPECTED_PROTECTED_HASHES[
        "models/f2/selection/selected_configs.json"
    ]:
        for scenario in SCENARIOS:
            for experiment in EXPERIMENTS:
                for model_family in MODEL_FAMILIES:
                    rec = configs["experiments"][experiment]["scenarios"][scenario][
                        model_family
                    ]
                    artifact_path = rec["artifact"]["path"]
                    actual = sha256_file(ROOT / artifact_path)
                    selected_artifacts[artifact_path] = actual
                    if actual != rec["artifact"]["sha256"]:
                        mismatches.append(
                            (artifact_path, actual, rec["artifact"]["sha256"])
                        )
    if mismatches:
        raise AssertionError(f"Selected artifact hashes changed: {mismatches}")
    return {
        "protected_output_hashes_verified": checked,
        "f1_artifact_hashes_verified": f1_checked,
        "f2_2_artifact_hashes_verified": f2_checked,
        "selected_artifact_hashes_verified": selected_artifacts,
        "f1_artifact_count": len(f1_checked),
        "f2_2_artifact_count": len(f2_checked),
    }


# ---------------------------------------------------------------------------
# Pure metric / diagnostic helpers
# ---------------------------------------------------------------------------
def _with_bias(metrics: dict[str, Any]) -> dict[str, Any]:
    out = dict(metrics)
    out.update(_bias_columns(metrics))
    return out


def metric_with_bias(actual: np.ndarray, prediction: np.ndarray) -> dict[str, Any]:
    """F1-identical metrics plus aggregate bias fields."""
    return _with_bias(
        metric_dict(
            np.asarray(actual, dtype=float), np.asarray(prediction, dtype=float)
        )
    )


def metrics_from_frame(
    dates: pd.Series | pd.DataFrame | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """Compute the four F1 aggregation levels from row-level validation data."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "ward_no": np.asarray(ward_no, dtype=int),
            "actual": np.asarray(actual, dtype=float),
            "prediction": np.asarray(prediction, dtype=float),
        }
    )
    df["month"] = df["date"].dt.strftime("%Y-%m")
    city = df.groupby("date", as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )
    city_month = df.groupby("month", as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )
    ward_month = df.groupby(["ward_no", "month"], as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )
    return {
        "ward_day": metric_with_bias(df["actual"].to_numpy(), df["prediction"].to_numpy()),
        "city_day": metric_with_bias(city["actual"].to_numpy(), city["prediction"].to_numpy()),
        "city_month": metric_with_bias(
            city_month["actual"].to_numpy(), city_month["prediction"].to_numpy()
        ),
        "ward_month": metric_with_bias(
            ward_month["actual"].to_numpy(), ward_month["prediction"].to_numpy()
        ),
    }


def compute_train_city_day_p95(train_only: pd.DataFrame) -> float:
    """Training-period city-day actual p95; rejects any non-train rows/dates."""
    required = {"date", "split", "target"}
    missing = required.difference(train_only.columns)
    if missing:
        raise KeyError(f"Training frame missing columns for p95: {sorted(missing)}")
    split = train_only["split"]
    if not split.eq("train").all():
        raise ValueError("City-day p95 threshold must be computed from train split only.")
    dates = pd.to_datetime(train_only["date"])
    start, end = SPLIT_BOUNDS["train"]
    if not dates.between(start, end).all():
        raise ValueError("City-day p95 threshold contains dates outside training bounds.")
    if dates.max() >= SPLIT_BOUNDS["validation"][0]:
        raise ValueError("Training-period threshold must not include validation rows.")
    city_daily = train_only.groupby("date")["target"].sum()
    return float(np.quantile(city_daily.to_numpy(dtype=float), 0.95))


def ward_day_slice_definitions(
    actual: np.ndarray, threshold: int = HIGH_DEMAND_WARD_DAY_THRESHOLD
) -> list[tuple[str, np.ndarray, float | None, str]]:
    y = np.asarray(actual, dtype=float)
    return [
        ("zero_actual", y == 0, None, "actual == 0"),
        ("positive_actual", y > 0, None, "actual > 0"),
        (
            "high_demand_ge_10",
            y >= threshold,
            float(threshold),
            f"actual >= {threshold}",
        ),
        (
            "lower_demand_lt_10",
            y < threshold,
            float(threshold),
            f"actual < {threshold}",
        ),
    ]


def city_day_slice_definitions(
    city_actual: np.ndarray, train_city_p95: float
) -> list[tuple[str, np.ndarray, float | None, str]]:
    y = np.asarray(city_actual, dtype=float)
    return [
        ("zero_actual", y == 0, 0.0, "actual == 0"),
        ("positive_actual", y > 0, None, "actual > 0"),
        (
            "high_demand_ge_train_p95",
            y >= train_city_p95,
            float(train_city_p95),
            "actual >= training-period city-day actual p95",
        ),
        (
            "below_train_p95",
            y < train_city_p95,
            float(train_city_p95),
            "actual < training-period city-day actual p95",
        ),
    ]


def city_daily_frame(
    dates: pd.Series | np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "actual": np.asarray(actual, dtype=float),
            "prediction": np.asarray(prediction, dtype=float),
        }
    )
    return (
        df.groupby("date", as_index=False, sort=True)
        .agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
        .sort_values("date")
        .reset_index(drop=True)
    )


def compute_context_metrics(
    dates: pd.Series | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
    train_city_p95: float,
) -> dict[str, dict[str, Any]]:
    """Metrics for the four levels plus ward-day and city-day demand slices."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    levels = metrics_from_frame(dates, ward_no, y, p)
    city = city_daily_frame(dates, y, p)
    city_y = city["actual"].to_numpy(dtype=float)
    city_p = city["prediction"].to_numpy(dtype=float)
    contexts: dict[str, dict[str, Any]] = {}
    for level in VALIDATION_LEVELS:
        contexts[f"{level}|all"] = {
            "level": level,
            "slice": "all",
            "metric_context": f"{level}_all",
            "threshold": None,
            "slice_rule": "all validation rows",
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": levels[level],
        }
    for name, mask, threshold, rule in ward_day_slice_definitions(y):
        contexts[f"ward_day|{name}"] = {
            "level": "ward_day",
            "slice": name,
            "metric_context": f"ward_day_{name}",
            "threshold": threshold,
            "slice_rule": rule,
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": metric_with_bias(y[mask], p[mask]),
        }
    for name, mask, threshold, rule in city_day_slice_definitions(
        city_y, train_city_p95
    ):
        contexts[f"city_day|{name}"] = {
            "level": "city_day",
            "slice": name,
            "metric_context": f"city_day_{name}",
            "threshold": threshold,
            "slice_rule": rule,
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": metric_with_bias(city_y[mask], city_p[mask]),
        }
    return contexts


def residual_analysis(
    actual: np.ndarray, prediction: np.ndarray
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Residual = prediction - actual; summary and actual-count-bin analysis."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    res = p - y
    summary = {
        "n_observations": int(res.size),
        "residual_definition": "prediction - actual",
        "mean_residual": float(np.mean(res)),
        "median_residual": float(np.median(res)),
        "std_residual": float(np.std(res, ddof=0)),
        "min_residual": float(np.min(res)),
        "max_residual": float(np.max(res)),
        "quantile_01": float(np.quantile(res, 0.01)),
        "quantile_05": float(np.quantile(res, 0.05)),
        "quantile_10": float(np.quantile(res, 0.10)),
        "quantile_25": float(np.quantile(res, 0.25)),
        "quantile_50": float(np.quantile(res, 0.50)),
        "quantile_75": float(np.quantile(res, 0.75)),
        "quantile_90": float(np.quantile(res, 0.90)),
        "quantile_95": float(np.quantile(res, 0.95)),
        "quantile_99": float(np.quantile(res, 0.99)),
        "bias_total": float(np.sum(res)),
        "bias_mean": float(np.mean(res)),
        "pct_underpredicted": float(np.mean(res < 0) * 100.0),
        "pct_overpredicted": float(np.mean(res > 0) * 100.0),
        "pct_exact": float(np.mean(res == 0) * 100.0),
    }
    bins = []
    for label, lower, upper, definition in ACTUAL_COUNT_BINS:
        mask = (y > lower) & (y <= upper)
        m = metric_with_bias(y[mask], p[mask])
        balls = {
            "actual_bin": label,
            "bin_lower_exclusive": lower,
            "bin_upper_inclusive": upper,
            "bin_definition": definition,
            "n_observations": int(mask.sum()),
            "n_units": m["n_units"],
            "actual_sum": m["actual_sum"],
            "pred_sum": m["pred_sum"],
            "mean_actual": m["mean_actual"],
            "mean_prediction": m["mean_prediction"],
            "MAE": m["MAE"],
            "RMSE": m["RMSE"],
            "WAPE": m["WAPE"],
            "poisson_deviance": m["poisson_deviance"],
            "bias_mean": m["bias_mean"],
            "bias_total": m["bias_total"],
            "bias_pct": m["bias_pct"],
            "residual_definition": "prediction - actual",
        }
        bins.append(balls)
    return summary, bins


def outage_filter_mask(dates: pd.Series | np.ndarray) -> np.ndarray:
    """True for rows to keep when excluding only the four outage dates."""
    date_str = pd.to_datetime(pd.Series(dates)).dt.strftime("%Y-%m-%d")
    return ~date_str.isin(OUTAGE_EXCLUDED_DATES).to_numpy()


def prediction_table(
    dates: pd.Series | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
    *,
    scenario: str,
    experiment: str,
    model_family: str,
    config_type: str,
    configuration_id: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates).dt.strftime("%Y-%m-%d"),
            "ward_no": np.asarray(ward_no, dtype=int),
            "alias_scenario": scenario,
            "experiment": experiment,
            "model_family": model_family,
            "config_type": config_type,
            "configuration_id": configuration_id,
            "actual": np.asarray(actual, dtype=float),
            "prediction": np.asarray(prediction, dtype=float),
        }
    )
    df = df.sort_values(["date", "ward_no"], kind="mergesort").reset_index(drop=True)
    return df[PREDICTION_COLUMNS]


def _write_prediction_file(df: pd.DataFrame, path: Path) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write gzip with mtime=0 and no embedded filename so repeated runs produce
    # byte-identical prediction artifacts (deterministic SHA-256).
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            df.to_csv(gz, index=False, lineterminator="\n")
    return {
        "file": path.relative_to(ROOT).as_posix(),
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "scenario": str(df["alias_scenario"].iloc[0]),
        "experiment": str(df["experiment"].iloc[0]),
        "model_family": str(df["model_family"].iloc[0]),
        "config_type": str(df["config_type"].iloc[0]),
        "configuration_id": str(df["configuration_id"].iloc[0]),
        "date_min": str(df["date"].min()),
        "date_max": str(df["date"].max()),
        "unique_date_ward_keys": bool(not df.duplicated(["date", "ward_no"]).any()),
        "only_2024_dates": bool(
            df["date"].between("2024-01-01", "2024-12-31").all()
        ),
        "prediction_finite": bool(np.isfinite(df["prediction"].to_numpy(float)).all()),
        "prediction_nonnegative": bool((df["prediction"].to_numpy(float) >= 0).all()),
        "actual_sum": float(df["actual"].sum()),
        "prediction_sum": float(df["prediction"].sum()),
    }


def _max_abs_metric_diff(metrics: dict[str, Any], row: pd.Series) -> float:
    return max(
        abs(float(metrics[col]) - float(row[col]))
        for col in METRIC_COLUMNS
        if col in row.index
    )


# ---------------------------------------------------------------------------
# Comparison helpers
# ---------------------------------------------------------------------------
def _direction(delta: float) -> str:
    if not np.isfinite(delta):
        return "indeterminate"
    if delta < 0:
        return "lower"
    if delta > 0:
        return "higher"
    return "unchanged"


def _error_improvement_direction(delta: float) -> str:
    if not np.isfinite(delta):
        return "indeterminate"
    if delta < 0:
        return "improved"
    if delta > 0:
        return "degraded"
    return "unchanged"


def _tradeoff_summary(deltas: dict[str, float]) -> str:
    finite = [float(v) for v in deltas.values() if np.isfinite(v)]
    if not finite:
        return "indeterminate"
    if all(v < 0 for v in finite):
        return "consistent_error_improvement"
    if all(v > 0 for v in finite):
        return "consistent_error_degradation"
    if all(v == 0 for v in finite):
        return "no_change"
    if any(v < 0 for v in finite) and any(v > 0 for v in finite):
        return "mixed_metric_tradeoff"
    return "mixed_or_unchanged"


def _consistency_label(deltas: list[float]) -> str:
    if len(deltas) != 4 or any(not np.isfinite(v) for v in deltas):
        return "indeterminate"
    vals = [float(v) for v in deltas]
    if all(v == 0 for v in vals):
        return "no_change"
    if all(v < 0 for v in vals):
        return "consistent_improvement"
    if all(v > 0 for v in vals):
        return "consistent_degradation"
    return "mixed"


# ---------------------------------------------------------------------------
# Main correction pipeline
# ---------------------------------------------------------------------------
def run_corrections() -> dict[str, Any]:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text())
    configs = json.loads((SELECTION_DIR / "selected_configs.json").read_text())
    protected_before = verify_protected_artifacts(configs)

    if sha256_file(FEATURE_SCHEMA_PATH) != configs["feature_schema_sha256"]:
        raise AssertionError("Feature schema hash changed from frozen config.")
    if set(SCENARIOS) != {"alias_applied", "alias_withheld"}:
        raise AssertionError("Unexpected scenario mapping.")

    VALIDATION_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIXED_CONFIG_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    diagnostic_rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in DIAGNOSTIC_FILENAMES
    }
    fixed_repro_rows: list[dict[str, Any]] = []
    prediction_manifest_entries: dict[str, dict[str, Any]] = {}
    fixed_config_mapping: dict[str, dict[str, Any]] = {}
    fixed_repro_cases: dict[str, Any] = {}
    thresholds_by_scenario: dict[str, Any] = {}
    validation_summary: dict[str, Any] = {}
    all_contexts_by_scenario: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    config_meta_by_scenario: dict[str, dict[tuple[str, str, str], dict[str, Any]]] = {}
    fixed_df_saved = pd.read_csv(FIXED_SENSITIVITY_PATH)
    cand_df_saved = pd.read_csv(CANDIDATE_METRICS_PATH)
    selected_df_saved = pd.read_csv(REPORTS_DIR / "phase_f2_selected_model_metrics.csv")
    repro_checks: dict[str, float] = {
        "selected_model_metrics_max_abs_diff": 0.0,
        "fixed_sensitivity_metrics_max_abs_diff": 0.0,
        "candidate_selected_ward_day_max_abs_diff": 0.0,
        "candidate_fixed_ward_day_max_abs_diff": 0.0,
    }

    for scenario in SCENARIOS:
        print(f"\n=== F2.3a corrections: scenario {scenario} ===")
        # ---- Experiment A: load saved F1 validation reference only ----
        f1_path = F1_MODELS_DIR / f"features_{scenario}.csv.gz"
        f1_loaded, _ = load_f2_train_validation(
            f1_path,
            list(FEATURE_COLUMNS),
            expected_row_counts={
                "train": EXPECTED_ROWS["train"],
                "validation": EXPECTED_ROWS["validation"],
                "test": EXPECTED_ROWS["test"],
            },
        )
        f1_train_all, f1_train, f1_val = prepare_f2_modeling_frames(
            f1_loaded, list(FEATURE_COLUMNS)
        )
        f1_val = (
            f1_val.sort_values(["date", "ward_no"], kind="mergesort")
            .reset_index(drop=True)
        )
        if len(f1_val) != EXPECTED_ROWS["validation"]:
            raise AssertionError("F1 validation row count changed.")
        base_dates = f1_val["date"].reset_index(drop=True)
        base_wards = f1_val["ward_no"].to_numpy(dtype=int)
        base_actual = f1_val["target"].to_numpy(dtype=float)
        base_month = base_dates.dt.strftime("%Y-%m")
        if base_dates.min() != SPLIT_BOUNDS["validation"][0] or base_dates.max() != SPLIT_BOUNDS["validation"][1]:
            raise AssertionError("Validation dates outside 2024 bounds.")
        f1_p95 = compute_train_city_day_p95(f1_train_all.copy())
        del f1_loaded, f1_train_all, f1_train
        gc.collect()

        config_predictions: dict[tuple[str, str, str], np.ndarray] = {}
        config_meta: dict[tuple[str, str, str], dict[str, Any]] = {}

        for model_family in MODEL_FAMILIES:
            rec_a = configs["experiments"]["A"]["scenarios"][scenario][model_family]
            artifact_a = ROOT / rec_a["f1_model_config_artifact"]
            if sha256_file(artifact_a) != rec_a["artifact_sha256"]:
                raise AssertionError("F1 artifact hash mismatch for experiment A.")
            model_a = joblib.load(artifact_a)
            pred_a, clipped_a = predict_nonnegative(
                model_a, f1_val, list(FEATURE_COLUMNS), model_family
            )
            config_predictions[("A", model_family, "selected")] = pred_a
            config_meta[("A", model_family, "selected")] = {
                "scenario": scenario,
                "experiment": "A",
                "model_family": model_family,
                "config_type": "selected",
                "configuration_id": rec_a["selected_candidate_id"],
                "artifact_path": rec_a["f1_model_config_artifact"],
                "artifact_sha256": rec_a["artifact_sha256"],
                "n_raw_predictions_clipped": int(clipped_a),
                "reference": "saved F1 validation reference (not retrained)",
            }
        del f1_val, model_a
        gc.collect()

        # ---- Experiments B/C/D: safe validation-only loading and artifacts ----
        for experiment in EXPERIMENTS:
            features = list(schema["experiments"][experiment]["feature_columns"])
            path = F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
            loaded, load_info = load_f2_train_validation(
                path,
                features,
                expected_row_counts={
                    "train": EXPECTED_ROWS["train"],
                    "validation": EXPECTED_ROWS["validation"],
                    "test": EXPECTED_ROWS["test"],
                },
            )
            if load_info["test_target_values_loaded"] or load_info["test_feature_values_loaded"]:
                raise AssertionError("Safe loader reported test values loaded.")
            train_all, train, val = prepare_f2_modeling_frames(loaded, features)
            val = (
                val.sort_values(["date", "ward_no"], kind="mergesort")
                .reset_index(drop=True)
            )
            if len(val) != EXPECTED_ROWS["validation"]:
                raise AssertionError("Validation row count changed.")
            if not np.array_equal(val["date"].to_numpy(), base_dates.to_numpy()):
                raise AssertionError("Validation date keys differ across experiments.")
            if not np.array_equal(val["ward_no"].to_numpy(dtype=int), base_wards):
                raise AssertionError("Validation ward keys differ across experiments.")
            if not np.array_equal(val["target"].to_numpy(dtype=float), base_actual):
                raise AssertionError("Validation targets differ across experiments.")
            p95 = compute_train_city_day_p95(train_all.copy())
            if not math.isclose(p95, f1_p95, rel_tol=0, abs_tol=1e-12):
                raise AssertionError(
                    f"Training city-day p95 differs from F1 reference: {p95} vs {f1_p95}"
                )
            if experiment == "B":
                thresholds_by_scenario[scenario] = {
                    "train_city_day_p95_threshold": p95,
                    "f1_reference_train_city_day_p95": f1_p95,
                    "p95_verified_identical_in": ["A_reference", "B", "C", "D"],
                    "threshold_basis": (
                        "training-period (2020-02-08..2023-12-31) city-day actual "
                        "p95 computed from train split only; validation and test excluded"
                    ),
                    "outage_excluded_dates": list(OUTAGE_EXCLUDED_DATES),
                }

            for model_family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                artifact_path = ROOT / rec["artifact"]["path"]
                if sha256_file(artifact_path) != rec["artifact"]["sha256"]:
                    raise AssertionError("Selected artifact hash mismatch.")
                model = joblib.load(artifact_path)
                pred_selected, clipped_selected = predict_nonnegative(
                    model, val, features, model_family
                )
                if clipped_selected != int(rec["n_raw_predictions_clipped_validation"]):
                    raise AssertionError("Selected clipped prediction count mismatch.")
                key_selected = (experiment, model_family, "selected")
                config_predictions[key_selected] = pred_selected
                config_meta[key_selected] = {
                    "scenario": scenario,
                    "experiment": experiment,
                    "model_family": model_family,
                    "config_type": "selected",
                    "configuration_id": rec["selected_candidate_id"],
                    "artifact_path": rec["artifact"]["path"],
                    "artifact_sha256": rec["artifact"]["sha256"],
                    "n_raw_predictions_clipped": int(clipped_selected),
                }
                # C3.1 selected configuration row-level validation predictions.
                selected_file = (
                    VALIDATION_PREDICTIONS_DIR
                    / f"selected_{experiment}_{scenario}_{model_family}.csv.gz"
                )
                selected_pred_df = prediction_table(
                    val["date"],
                    val["ward_no"],
                    val["target"],
                    pred_selected,
                    scenario=scenario,
                    experiment=experiment,
                    model_family=model_family,
                    config_type="selected",
                    configuration_id=rec["selected_candidate_id"],
                )
                entry = _write_prediction_file(selected_pred_df, selected_file)
                entry["artifact_path"] = rec["artifact"]["path"]
                entry["artifact_sha256"] = rec["artifact"]["sha256"]
                prediction_manifest_entries[selected_file.name] = entry
                selected_manifest_name = selected_file.name

                # Fixed-config sensitivity prediction.
                fixed_cfg = configs["fixed_config_sensitivity_configs"][model_family]
                fixed_config_id = fixed_cfg["config_id"]
                fixed_candidate_id = (
                    f"alpha_{FIXED_POISSON_ALPHA}"
                    if model_family == "poisson_glm"
                    else FIXED_HGB_CANDIDATE
                )
                fixed_key = (experiment, model_family, "fixed_sensitivity")
                fixed_artifact_path = rec["artifact"]["path"]
                fixed_artifact_sha = rec["artifact"]["sha256"]
                fixed_file_name = selected_manifest_name
                is_selected_fixed = rec["selected_candidate_id"] == fixed_candidate_id
                expected_case = (scenario, experiment, model_family)
                if is_selected_fixed:
                    if expected_case not in EXPECTED_SELECTED_FIXED_CASES:
                        raise AssertionError(
                            f"Unexpected fixed-selected case: {expected_case}"
                        )
                    pred_fixed = pred_selected.copy()
                    clipped_fixed = clipped_selected
                    fixed_source = "frozen selected artifact (fixed config equals selected config)"
                else:
                    if expected_case not in EXPECTED_FIXED_NONSELECTED:
                        raise AssertionError(
                            f"Unexpected non-selected fixed case: {expected_case}"
                        )
                    # Recreate exact pre-registered fixed configuration.
                    if model_family == "poisson_glm":
                        fixed_model = make_poisson_pipeline(
                            experiment,
                            features,
                            float(FIXED_POISSON_ALPHA),
                            max_iter=1000,
                            tol=1e-6,
                        )
                        fixed_model.fit(train[features], train["target"].to_numpy(float))
                    else:
                        fixed_model = make_hgb_model(dict(fixed_cfg["params"]), features)
                        fixed_model.fit(
                            train[features].to_numpy(), train["target"].to_numpy(float)
                        )
                    pred_fixed, clipped_fixed = predict_nonnegative(
                        fixed_model, val, features, model_family
                    )
                    fixed_art_path = (
                        FIXED_CONFIG_MODELS_DIR
                        / f"{experiment}_{scenario}_{model_family}_fixed_{fixed_candidate_id}.joblib"
                    )
                    joblib.dump(fixed_model, fixed_art_path)
                    fixed_artifact_path = fixed_art_path.relative_to(ROOT).as_posix()
                    fixed_artifact_sha = sha256_file(fixed_art_path)
                    fixed_source = (
                        "recreated exact pre-registered fixed configuration fit on "
                        "usable 2020-2023 training rows only"
                    )
                    fixed_file = (
                        VALIDATION_PREDICTIONS_DIR
                        / f"fixed_{experiment}_{scenario}_{model_family}.csv.gz"
                    )
                    fixed_pred_df = prediction_table(
                        val["date"],
                        val["ward_no"],
                        val["target"],
                        pred_fixed,
                        scenario=scenario,
                        experiment=experiment,
                        model_family=model_family,
                        config_type="fixed_sensitivity",
                        configuration_id=fixed_config_id,
                    )
                    fixed_entry = _write_prediction_file(fixed_pred_df, fixed_file)
                    fixed_entry["artifact_path"] = fixed_artifact_path
                    fixed_entry["artifact_sha256"] = fixed_artifact_sha
                    fixed_entry["recreated_fixed_configuration"] = True
                    prediction_manifest_entries[fixed_file.name] = fixed_entry
                    fixed_file_name = fixed_file.name

                    # Compare independent all-level metrics with saved fixed CSV
                    # and ward-day against the original candidate CSV.
                    recomp_levels = metrics_from_frame(
                        val["date"], val["ward_no"], val["target"], pred_fixed
                    )
                    saved_rows = fixed_df_saved[
                        fixed_df_saved["scenario"].eq(scenario)
                        & fixed_df_saved["experiment"].eq(experiment)
                        & fixed_df_saved["model_family"].eq(model_family)
                    ]
                    cand_row = cand_df_saved[
                        cand_df_saved["scenario"].eq(scenario)
                        & cand_df_saved["experiment"].eq(experiment)
                        & cand_df_saved["model_family"].eq(model_family)
                        & cand_df_saved["candidate_id"].eq(fixed_candidate_id)
                    ]
                    selected_cand_row = cand_df_saved[
                        cand_df_saved["scenario"].eq(scenario)
                        & cand_df_saved["experiment"].eq(experiment)
                        & cand_df_saved["model_family"].eq(model_family)
                        & cand_df_saved["candidate_id"].eq(rec["selected_candidate_id"])
                    ]
                    if (
                        len(cand_row) != 1
                        or len(selected_cand_row) != 1
                        or len(saved_rows) != 4
                    ):
                        raise AssertionError("Saved comparison rows missing for fixed repro.")
                    cand_row = cand_row.iloc[0]
                    selected_cand_row = selected_cand_row.iloc[0]
                    max_fixed_diff = 0.0
                    for level in VALIDATION_LEVELS:
                        m = recomp_levels[level]
                        saved = saved_rows[
                            saved_rows["validation_level"].eq(level)
                        ].iloc[0]
                        diff_cols = list(METRIC_COLUMNS)
                        diffs = {
                            col: abs(float(saved[col]) - float(m[col]))
                            for col in diff_cols
                            if col in saved.index
                        }
                        max_row_diff = max(diffs.values()) if diffs else float("nan")
                        max_fixed_diff = max(max_fixed_diff, max_row_diff)
                        repro_row = {
                            "scenario": scenario,
                            "experiment": experiment,
                            "model_family": model_family,
                            "fixed_config_id": fixed_config_id,
                            "fixed_candidate_id": fixed_candidate_id,
                            "validation_level": level,
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "saved_fixed_poisson_deviance": float(
                                saved["poisson_deviance"]
                            ),
                            "saved_fixed_MAE": float(saved["MAE"]),
                            "saved_fixed_RMSE": float(saved["RMSE"]),
                            "saved_fixed_WAPE": float(saved["WAPE"]),
                            "max_abs_diff_vs_saved_fixed_csv": float(max_row_diff),
                            "max_abs_diff_ward_day_vs_candidate_csv": (
                                float(
                                    max(
                                        abs(float(cand_row[col]) - float(m[col]))
                                        for col in METRIC_COLUMNS
                                        if col in cand_row.index
                                    )
                                )
                                if level == "ward_day"
                                else float("nan")
                            ),
                            "n_raw_predictions_clipped": int(clipped_fixed),
                            "selected_candidate_id": rec["selected_candidate_id"],
                            "selected_ward_day_poisson_deviance": float(
                                selected_cand_row["poisson_deviance"]
                            ),
                            "fixed_minus_selected_ward_day_poisson_deviance": (
                                float(m["poisson_deviance"])
                                - float(selected_cand_row["poisson_deviance"])
                                if level == "ward_day"
                                else float("nan")
                            ),
                            "fixed_minus_selected_ward_day_MAE": (
                                float(m["MAE"])
                                - float(selected_cand_row["MAE"])
                                if level == "ward_day"
                                else float("nan")
                            ),
                            "fixed_minus_selected_ward_day_pred_sum": (
                                float(m["pred_sum"])
                                - float(selected_cand_row["pred_sum"])
                                if level == "ward_day"
                                else float("nan")
                            ),
                            "training_rows": int(len(train)),
                            "training_start": train["date"].min().strftime("%Y-%m-%d"),
                            "training_end": train["date"].max().strftime("%Y-%m-%d"),
                            "validation_rows": int(len(val)),
                            "validation_start": "2024-01-01",
                            "validation_end": "2024-12-31",
                            "test_rows_loaded": False,
                        }
                        fixed_repro_rows.append(repro_row)
                    if max_fixed_diff > 1e-8:
                        raise AssertionError(
                            f"Fixed config reproduction mismatch for {expected_case}: {max_fixed_diff}"
                        )
                    fixed_ward_day = recomp_levels["ward_day"]
                    fixed_repro_cases[f"{scenario}/{experiment}/{model_family}"] = {
                        "fixed_config_id": fixed_config_id,
                        "fixed_candidate_id": fixed_candidate_id,
                        "artifact_path": fixed_artifact_path,
                        "artifact_sha256": fixed_artifact_sha,
                        "prediction_file": fixed_file_name,
                        "prediction_sha256": prediction_manifest_entries[
                            fixed_file_name
                        ]["sha256"],
                        "rows": int(len(fixed_pred_df)),
                        "all_four_levels_metrics_max_abs_diff_vs_saved_fixed_csv": float(
                            max_fixed_diff
                        ),
                        "ward_day_max_abs_diff_vs_saved_candidate_csv": float(
                            max(
                                abs(float(cand_row[col]) - float(recomp_levels["ward_day"][col]))
                                for col in METRIC_COLUMNS
                                if col in cand_row.index
                            )
                        ),
                        "selected_candidate_id": rec["selected_candidate_id"],
                        "fixed_ward_day_poisson_deviance": float(
                            fixed_ward_day["poisson_deviance"]
                        ),
                        "selected_ward_day_poisson_deviance": float(
                            selected_cand_row["poisson_deviance"]
                        ),
                        "fixed_minus_selected_ward_day_poisson_deviance": float(
                            fixed_ward_day["poisson_deviance"]
                            - float(selected_cand_row["poisson_deviance"])
                        ),
                        "fixed_ward_day_MAE": float(fixed_ward_day["MAE"]),
                        "selected_ward_day_MAE": float(selected_cand_row["MAE"]),
                        "fixed_minus_selected_ward_day_MAE": float(
                            fixed_ward_day["MAE"] - float(selected_cand_row["MAE"])
                        ),
                        "fixed_ward_day_WAPE": float(fixed_ward_day["WAPE"]),
                        "selected_ward_day_WAPE": float(selected_cand_row["WAPE"]),
                        "fixed_minus_selected_ward_day_WAPE": float(
                            fixed_ward_day["WAPE"] - float(selected_cand_row["WAPE"])
                        ),
                        "fixed_ward_day_bias_total": float(fixed_ward_day["bias_total"]),
                        "selected_ward_day_bias_total": float(
                            selected_cand_row["bias_total"]
                        ),
                        "fixed_minus_selected_ward_day_bias_total": float(
                            fixed_ward_day["bias_total"]
                            - float(selected_cand_row["bias_total"])
                        ),
                        "training_rows": int(len(train)),
                        "training_start": train["date"].min().strftime("%Y-%m-%d"),
                        "training_end": train["date"].max().strftime("%Y-%m-%d"),
                        "fitting_uses_validation_rows": False,
                        "test_rows_loaded": False,
                        "n_raw_predictions_clipped": int(clipped_fixed),
                    }

                config_predictions[fixed_key] = pred_fixed
                config_meta[fixed_key] = {
                    "scenario": scenario,
                    "experiment": experiment,
                    "model_family": model_family,
                    "config_type": "fixed_sensitivity",
                    "configuration_id": fixed_config_id,
                    "fixed_candidate_id": fixed_candidate_id,
                    "artifact_path": fixed_artifact_path,
                    "artifact_sha256": fixed_artifact_sha,
                    "prediction_file": fixed_file_name,
                    "prediction_sha256": prediction_manifest_entries[
                        fixed_file_name
                    ]["sha256"],
                    "source": fixed_source,
                    "is_also_selected_config": bool(is_selected_fixed),
                    "n_raw_predictions_clipped": int(clipped_fixed),
                }
                fixed_config_mapping[
                    f"{scenario}/{experiment}/{model_family}"
                ] = {
                    "fixed_config_id": fixed_config_id,
                    "fixed_candidate_id": fixed_candidate_id,
                    "is_also_selected_config": bool(is_selected_fixed),
                    "artifact_path": fixed_artifact_path,
                    "artifact_sha256": fixed_artifact_sha,
                    "prediction_file": fixed_file_name,
                    "prediction_sha256": prediction_manifest_entries[
                        fixed_file_name
                    ]["sha256"],
                    "source": fixed_source,
                }
                del model
            del loaded, train_all, train, val
            gc.collect()

        # ---- Build diagnostic outputs for this scenario ----
        scenario_contexts: dict[tuple[str, str, str], dict[str, Any]] = {}
        scenario_meta: dict[tuple[str, str, str], dict[str, Any]] = {}
        config_keys: list[tuple[str, str, str]] = []
        for experiment in ("A", "B", "C", "D"):
            for model_family in MODEL_FAMILIES:
                config_keys.append((experiment, model_family, "selected"))
                if experiment != "A":
                    config_keys.append((experiment, model_family, "fixed_sensitivity"))
        p95 = thresholds_by_scenario[scenario]["train_city_day_p95_threshold"]
        for key in config_keys:
            experiment, model_family, config_type = key
            pred = config_predictions[key]
            meta = config_meta[key]
            contexts = compute_context_metrics(
                base_dates, base_wards, base_actual, pred, p95
            )
            scenario_contexts[key] = contexts
            scenario_meta[key] = meta
            meta_fields = {
                "scenario": scenario,
                "experiment": experiment,
                "model_family": model_family,
                "config_type": config_type,
                "configuration_id": meta["configuration_id"],
            }

            # 1. Per-ward performance (ward-day rows).
            ward_df = pd.DataFrame(
                {
                    "ward_no": base_wards,
                    "actual": base_actual,
                    "prediction": pred,
                    "date": base_dates.to_numpy(),
                }
            )
            for ward_no, g in ward_df.groupby("ward_no", sort=True):
                m = metric_with_bias(
                    g["actual"].to_numpy(float), g["prediction"].to_numpy(float)
                )
                diagnostic_rows["phase_f2_validation_per_ward.csv"].append(
                    {
                        **meta_fields,
                        "ward_no": int(ward_no),
                        "n_days": int(len(g)),
                        "zero_actual_days": int((g["actual"] == 0).sum()),
                        **{k: m[k] for k in METRIC_COLUMNS},
                    }
                )

            # 2. Ward-day demand slices.
            for name, c in contexts.items():
                if c["level"] == "ward_day" and c["slice"] != "all":
                    m = c["metrics"]
                    diagnostic_rows["phase_f2_validation_demand_slices.csv"].append(
                        {
                            **meta_fields,
                            "slice": c["slice"],
                            "slice_rule": c["slice_rule"],
                            "threshold": c["threshold"],
                            "n_units": m["n_units"],
                            "n_days": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "metric_limitation": (
                                "WAPE and bias_pct are undefined when actual_sum == 0; "
                                "use MAE/RMSE/Poisson deviance for zero-demand predictions."
                                if c["slice"] == "zero_actual"
                                else ""
                            ),
                        }
                    )

            # 3. Alias ward slices (ward 3, ward 65, combined, all other wards).
            alias_groups = [
                ("ward_3", base_wards == 3, 1, "ward_no == 3"),
                ("ward_65", base_wards == 65, 1, "ward_no == 65"),
                (
                    "alias_wards_3_65",
                    np.isin(base_wards, [3, 65]),
                    2,
                    "ward_no in {3, 65}",
                ),
                (
                    "other_wards",
                    ~np.isin(base_wards, [3, 65]),
                    int(np.unique(base_wards[~np.isin(base_wards, [3, 65])]).size),
                    "ward_no not in {3, 65}",
                ),
            ]
            for group_name, mask, n_wards, rule in alias_groups:
                m = metric_with_bias(base_actual[mask], pred[mask])
                diagnostic_rows["phase_f2_validation_alias_ward_slices.csv"].append(
                    {
                        **meta_fields,
                        "ward_group": group_name,
                        "ward_group_rule": rule,
                        "n_wards": int(n_wards),
                        "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"],
                        "pred_sum": m["pred_sum"],
                        "mean_actual": m["mean_actual"],
                        "mean_prediction": m["mean_prediction"],
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"],
                        "bias_mean": m["bias_mean"],
                        "bias_total": m["bias_total"],
                        "bias_pct": m["bias_pct"],
                    }
                )

            # 4. City-day slices with training p95 threshold.
            for name, c in contexts.items():
                if c["level"] == "city_day" and c["slice"] != "all":
                    m = c["metrics"]
                    diagnostic_rows[
                        "phase_f2_validation_city_day_slices.csv"
                    ].append(
                        {
                            **meta_fields,
                            "slice": c["slice"],
                            "slice_rule": c["slice_rule"],
                            "threshold": c["threshold"],
                            "train_city_day_p95_threshold": p95,
                            "threshold_basis": (
                                "training-period (2020-02-08..2023-12-31) city-day "
                                "actual p95 from train split only"
                            ),
                            "n_units": m["n_units"],
                            "n_days": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "metric_limitation": (
                                "WAPE and bias_pct are undefined when actual_sum == 0; "
                                "use MAE/RMSE/Poisson deviance for zero-demand city-days."
                                if c["slice"] == "zero_actual"
                                else ""
                            ),
                        }
                    )

            # 5. Calendar patterns: day-of-week, monthly, yearly (2024 only).
            dow_series = base_dates.dt.day_of_week
            month_series = base_dates.dt.strftime("%Y-%m")
            year_series = base_dates.dt.year
            for dow in sorted(dow_series.unique()):
                mask = (dow_series == dow).to_numpy()
                m = metric_with_bias(base_actual[mask], pred[mask])
                diagnostic_rows["phase_f2_validation_calendar_patterns.csv"].append(
                    {
                        **meta_fields,
                        "pattern_type": "day_of_week",
                        "pattern_value": str(int(dow)),
                        "pattern_label": calendar.day_name[int(dow)],
                        "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"],
                        "pred_sum": m["pred_sum"],
                        "mean_actual": m["mean_actual"],
                        "mean_prediction": m["mean_prediction"],
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"],
                        "bias_mean": m["bias_mean"],
                        "bias_total": m["bias_total"],
                        "bias_pct": m["bias_pct"],
                        "note": "2024 validation ward-day metrics by day of week",
                    }
                )
            for month in sorted(month_series.unique()):
                mask = (month_series == month).to_numpy()
                m = metric_with_bias(base_actual[mask], pred[mask])
                diagnostic_rows["phase_f2_validation_calendar_patterns.csv"].append(
                    {
                        **meta_fields,
                        "pattern_type": "month",
                        "pattern_value": str(month),
                        "pattern_label": str(month),
                        "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"],
                        "pred_sum": m["pred_sum"],
                        "mean_actual": m["mean_actual"],
                        "mean_prediction": m["mean_prediction"],
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"],
                        "bias_mean": m["bias_mean"],
                        "bias_total": m["bias_total"],
                        "bias_pct": m["bias_pct"],
                        "note": "2024 validation ward-day metrics by calendar month",
                    }
                )
            for year in sorted(year_series.unique()):
                mask = (year_series == year).to_numpy()
                m = metric_with_bias(base_actual[mask], pred[mask])
                diagnostic_rows["phase_f2_validation_calendar_patterns.csv"].append(
                    {
                        **meta_fields,
                        "pattern_type": "year",
                        "pattern_value": str(int(year)),
                        "pattern_label": str(int(year)),
                        "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"],
                        "pred_sum": m["pred_sum"],
                        "mean_actual": m["mean_actual"],
                        "mean_prediction": m["mean_prediction"],
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"],
                        "bias_mean": m["bias_mean"],
                        "bias_total": m["bias_total"],
                        "bias_pct": m["bias_pct"],
                        "note": (
                            "Validation split covers only calendar year 2024; "
                            "no multi-year validation comparison is possible."
                        ),
                    }
                )

            # 6. Monthly city-wide series.
            city = city_daily_frame(base_dates, base_actual, pred)
            city["month"] = city["date"].dt.strftime("%Y-%m")
            for month, g in city.groupby("month", sort=True):
                m = metric_with_bias(
                    g["actual"].to_numpy(float), g["prediction"].to_numpy(float)
                )
                actual_total = float(g["actual"].sum())
                prediction_total = float(g["prediction"].sum())
                bias_total = prediction_total - actual_total
                bias_pct = (
                    100.0 * bias_total / actual_total
                    if actual_total != 0.0
                    else float("nan")
                )
                diagnostic_rows["phase_f2_validation_monthly_city_series.csv"].append(
                    {
                        **meta_fields,
                        "month": str(month),
                        "n_days": int(len(g)),
                        "actual": actual_total,
                        "prediction": prediction_total,
                        "bias": bias_total,
                        "bias_pct": bias_pct,
                        "MAE": m["MAE"],
                        "RMSE": m["RMSE"],
                        "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"],
                        "error_metric_unit": (
                            "city-day values within the month; bias/bias_pct use "
                            "monthly city-wide totals"
                        ),
                    }
                )

            # 7. City-zero-day analysis.
            city_zero = city[city["actual"] == 0].sort_values("date")
            zero_date_strs = [
                d.strftime("%Y-%m-%d") for d in city_zero["date"].tolist()
            ]
            date_str = base_dates.dt.strftime("%Y-%m-%d")
            zero_mask = date_str.isin(zero_date_strs).to_numpy()
            residual_rows = pred - base_actual
            overall_abs_sum = float(np.sum(np.abs(residual_rows)))
            overall_sq_sum = float(np.sum(residual_rows**2))
            if zero_date_strs:
                zero_actual = base_actual[zero_mask]
                zero_pred = pred[zero_mask]
                zero_city_pred = city_zero["prediction"].to_numpy(float)
                zero_m = metric_with_bias(zero_actual, zero_pred)
                zero_abs_sum = float(np.sum(np.abs(zero_pred - zero_actual)))
                zero_sq_sum = float(np.sum((zero_pred - zero_actual) ** 2))
                zero_row = {
                    "n_zero_days": len(zero_date_strs),
                    "zero_dates": ";".join(zero_date_strs),
                    "n_ward_days": int(zero_mask.sum()),
                    "actual_total": float(zero_actual.sum()),
                    "pred_sum_ward_days": float(zero_pred.sum()),
                    "predicted_city_total_sum": float(zero_city_pred.sum()),
                    "mean_pred_ward_day": float(zero_pred.mean()),
                    "mean_predicted_city_daily_total": float(zero_city_pred.mean()),
                    "max_predicted_city_daily_total": float(zero_city_pred.max()),
                    "zero_day_MAE": zero_m["MAE"],
                    "zero_day_RMSE": zero_m["RMSE"],
                    "zero_day_poisson_deviance": zero_m["poisson_deviance"],
                    "zero_day_bias_total": zero_m["bias_total"],
                    "zero_day_abs_error_sum": zero_abs_sum,
                    "overall_abs_error_sum": overall_abs_sum,
                    "share_of_overall_abs_error_pct": (
                        100.0 * zero_abs_sum / overall_abs_sum
                        if overall_abs_sum != 0.0
                        else float("nan")
                    ),
                    "zero_day_squared_error_sum": zero_sq_sum,
                    "overall_squared_error_sum": overall_sq_sum,
                    "share_of_overall_squared_error_pct": (
                        100.0 * zero_sq_sum / overall_sq_sum
                        if overall_sq_sum != 0.0
                        else float("nan")
                    ),
                }
            else:
                zero_row = {
                    "n_zero_days": 0,
                    "zero_dates": "",
                    "n_ward_days": 0,
                    "actual_total": 0.0,
                    "pred_sum_ward_days": 0.0,
                    "predicted_city_total_sum": 0.0,
                    "mean_pred_ward_day": float("nan"),
                    "mean_predicted_city_daily_total": float("nan"),
                    "max_predicted_city_daily_total": float("nan"),
                    "zero_day_MAE": float("nan"),
                    "zero_day_RMSE": float("nan"),
                    "zero_day_poisson_deviance": float("nan"),
                    "zero_day_bias_total": 0.0,
                    "zero_day_abs_error_sum": 0.0,
                    "overall_abs_error_sum": overall_abs_sum,
                    "share_of_overall_abs_error_pct": float("nan"),
                    "zero_day_squared_error_sum": 0.0,
                    "overall_squared_error_sum": overall_sq_sum,
                    "share_of_overall_squared_error_pct": float("nan"),
                }
            diagnostic_rows["phase_f2_validation_city_zero_days.csv"].append(
                {**meta_fields, **zero_row}
            )

            # 8. Residual summary and actual-count bins.
            residual_summary, residual_bins = residual_analysis(base_actual, pred)
            diagnostic_rows["phase_f2_validation_residual_summary.csv"].append(
                {**meta_fields, **residual_summary}
            )
            for bin_row in residual_bins:
                diagnostic_rows["phase_f2_validation_actual_count_bins.csv"].append(
                    {**meta_fields, **bin_row}
                )

            # 9. Outage sensitivity (primary all dates and 4-day exclusion).
            keep_mask = outage_filter_mask(base_dates)
            for analysis_name, mask in (
                ("primary_all_validation_dates", np.ones(len(base_dates), dtype=bool)),
                ("sensitivity_excluding_4_outage_dates", keep_mask),
            ):
                analysis_metrics = metrics_from_frame(
                    base_dates[mask],
                    base_wards[mask],
                    base_actual[mask],
                    pred[mask],
                )
                for level in VALIDATION_LEVELS:
                    m = analysis_metrics[level]
                    diagnostic_rows[
                        "phase_f2_validation_outage_sensitivity.csv"
                    ].append(
                        {
                            **meta_fields,
                            "analysis": analysis_name,
                            "validation_level": level,
                            "excluded_dates": (
                                ";".join(OUTAGE_EXCLUDED_DATES)
                                if analysis_name
                                == "sensitivity_excluding_4_outage_dates"
                                else ""
                            ),
                            "n_excluded_dates": (
                                len(OUTAGE_EXCLUDED_DATES)
                                if analysis_name
                                == "sensitivity_excluding_4_outage_dates"
                                else 0
                            ),
                            "n_excluded_ward_day_rows": int((~mask).sum()),
                            "excluded_dates_policy": (
                                "exclude only 2024-08-30;2024-08-31;2024-09-01;2024-09-02; "
                                "original data unchanged; primary metrics use all dates"
                            ),
                            **{k: m[k] for k in METRIC_COLUMNS},
                        }
                    )

        # ---- Reproduce saved validation metric tables from generated predictions ----
        for experiment in ("A", "B", "C", "D"):
            for model_family in MODEL_FAMILIES:
                key = (experiment, model_family, "selected")
                contexts = scenario_contexts[key]
                meta = scenario_meta[key]
                level_diffs: dict[str, float] = {}
                for level in VALIDATION_LEVELS:
                    saved = selected_df_saved[
                        selected_df_saved["scenario"].eq(scenario)
                        & selected_df_saved["experiment"].eq(experiment)
                        & selected_df_saved["model_family"].eq(model_family)
                        & selected_df_saved["validation_level"].eq(level)
                    ]
                    if len(saved) != 1:
                        raise AssertionError(
                            f"Expected one saved selected metric row for {scenario}/{experiment}/{model_family}/{level}, found {len(saved)}"
                        )
                    level_diffs[level] = _max_abs_metric_diff(
                        contexts[f"{level}|all"]["metrics"], saved.iloc[0]
                    )
                max_diff = max(level_diffs.values())
                tolerance = 1e-8
                if max_diff > tolerance:
                    raise AssertionError(
                        f"Selected metrics reproduction mismatch for {scenario}/{experiment}/{model_family}: {max_diff}"
                    )
                meta["saved_selected_metrics_max_abs_diff"] = float(max_diff)
                meta["saved_selected_metrics_max_abs_diff_by_level"] = {
                    k: float(v) for k, v in level_diffs.items()
                }
                repro_checks["selected_model_metrics_max_abs_diff"] = max(
                    repro_checks["selected_model_metrics_max_abs_diff"], max_diff
                )
                if experiment != "A":
                    cand_sel = cand_df_saved[
                        cand_df_saved["scenario"].eq(scenario)
                        & cand_df_saved["experiment"].eq(experiment)
                        & cand_df_saved["model_family"].eq(model_family)
                        & cand_df_saved["candidate_id"].eq(meta["configuration_id"])
                    ]
                    if len(cand_sel) != 1:
                        raise AssertionError(
                            f"Missing selected candidate row for {scenario}/{experiment}/{model_family}"
                        )
                    cand_diff = _max_abs_metric_diff(
                        contexts["ward_day|all"]["metrics"], cand_sel.iloc[0]
                    )
                    if cand_diff > tolerance:
                        raise AssertionError(
                            f"Candidate selected ward-day mismatch for {scenario}/{experiment}/{model_family}: {cand_diff}"
                        )
                    meta["candidate_selected_ward_day_max_abs_diff"] = float(cand_diff)
                    repro_checks["candidate_selected_ward_day_max_abs_diff"] = max(
                        repro_checks["candidate_selected_ward_day_max_abs_diff"],
                        cand_diff,
                    )
                if experiment == "A":
                    meta["f1_reference_metric_tolerance_note"] = (
                        "Re-predicted from saved F1 artifact (not retrained); saved F1 "
                        "metric precision differs by at most 1e-8, within the documented 2.91e-11 rounding."
                    )

        for experiment in EXPERIMENTS:
            for model_family in MODEL_FAMILIES:
                key = (experiment, model_family, "fixed_sensitivity")
                contexts = scenario_contexts[key]
                meta = scenario_meta[key]
                level_diffs = {}
                for level in VALIDATION_LEVELS:
                    saved = fixed_df_saved[
                        fixed_df_saved["scenario"].eq(scenario)
                        & fixed_df_saved["experiment"].eq(experiment)
                        & fixed_df_saved["model_family"].eq(model_family)
                        & fixed_df_saved["validation_level"].eq(level)
                    ]
                    if len(saved) != 1:
                        raise AssertionError(
                            f"Expected one saved fixed metric row for {scenario}/{experiment}/{model_family}/{level}, found {len(saved)}"
                        )
                    level_diffs[level] = _max_abs_metric_diff(
                        contexts[f"{level}|all"]["metrics"], saved.iloc[0]
                    )
                max_diff = max(level_diffs.values())
                if max_diff > tolerance:
                    raise AssertionError(
                        f"Fixed sensitivity metrics reproduction mismatch for {scenario}/{experiment}/{model_family}: {max_diff}"
                    )
                meta["saved_fixed_metrics_max_abs_diff"] = float(max_diff)
                meta["saved_fixed_metrics_max_abs_diff_by_level"] = {
                    k: float(v) for k, v in level_diffs.items()
                }
                repro_checks["fixed_sensitivity_metrics_max_abs_diff"] = max(
                    repro_checks["fixed_sensitivity_metrics_max_abs_diff"], max_diff
                )
                cand_fixed = cand_df_saved[
                    cand_df_saved["scenario"].eq(scenario)
                    & cand_df_saved["experiment"].eq(experiment)
                    & cand_df_saved["model_family"].eq(model_family)
                    & cand_df_saved["candidate_id"].eq(meta["fixed_candidate_id"])
                ]
                if len(cand_fixed) != 1:
                    raise AssertionError(
                        f"Missing fixed candidate row for {scenario}/{experiment}/{model_family}"
                    )
                cand_diff = _max_abs_metric_diff(
                    contexts["ward_day|all"]["metrics"], cand_fixed.iloc[0]
                )
                if cand_diff > tolerance:
                    raise AssertionError(
                        f"Candidate fixed ward-day mismatch for {scenario}/{experiment}/{model_family}: {cand_diff}"
                    )
                meta["candidate_fixed_ward_day_max_abs_diff"] = float(cand_diff)
                repro_checks["candidate_fixed_ward_day_max_abs_diff"] = max(
                    repro_checks["candidate_fixed_ward_day_max_abs_diff"], cand_diff
                )

        all_contexts_by_scenario[scenario] = scenario_contexts
        config_meta_by_scenario[scenario] = scenario_meta
        validation_summary[scenario] = {
            "validation_rows": int(len(base_actual)),
            "validation_start": base_dates.min().strftime("%Y-%m-%d"),
            "validation_end": base_dates.max().strftime("%Y-%m-%d"),
            "ward_count": int(np.unique(base_wards).size),
            "city_days": int(base_dates.nunique()),
            "actual_sum": float(base_actual.sum()),
            "zero_city_dates": sorted(
                city_daily_frame(base_dates, base_actual, np.zeros_like(base_actual))
                .loc[
                    lambda d: d["actual"] == 0,
                    "date",
                ]
                .dt.strftime("%Y-%m-%d")
                .tolist()
            ),
            "train_city_day_p95_threshold": thresholds_by_scenario[scenario][
                "train_city_day_p95_threshold"
            ],
        }
        if set(validation_summary[scenario]["zero_city_dates"]) != EXPECTED_ZERO_CITY_DATES:
            raise AssertionError(
                f"Unexpected validation zero city dates: {validation_summary[scenario]['zero_city_dates']}"
            )
        print(
            f"  scenario {scenario}: {len(config_keys)} configurations, "
            f"{len(base_actual)} validation rows"
        )
        del config_predictions, config_meta, scenario_contexts
        gc.collect()

    # ---- C2 explicit ablation comparisons ----
    comparison_rows: list[dict[str, Any]] = []
    for config_type in COMPARISON_CONFIG_TYPES:
        for comparison_id, exp1, exp2, label in COMPARISONS:
            for scenario in SCENARIOS:
                contexts = all_contexts_by_scenario[scenario]
                meta_lookup = config_meta_by_scenario[scenario]
                for model_family in MODEL_FAMILIES:
                    # Experiment A has only the saved F1 baseline (no candidate grid or
                    # separate fixed-sensitivity configuration); when comparing fixed
                    # B/C/D configurations, A is the same frozen F1 reference.
                    key1 = (exp1, model_family, config_type)
                    key2 = (exp2, model_family, config_type)
                    if config_type == "fixed_sensitivity":
                        if exp1 == "A":
                            key1 = ("A", model_family, "selected")
                        if exp2 == "A":
                            key2 = ("A", model_family, "selected")
                    if key1 not in contexts or key2 not in contexts:
                        raise KeyError(
                            f"Missing comparison context for {comparison_id}/{scenario}/{model_family}/{config_type}: {key1}, {key2}"
                        )
                    meta1 = meta_lookup[key1]
                    meta2 = meta_lookup[key2]
                    id1 = meta1["configuration_id"]
                    id2 = meta2["configuration_id"]
                    for context_key in COMPARISON_CONTEXT_KEYS:
                        c1 = contexts[key1][context_key]
                        c2 = contexts[key2][context_key]
                        m1 = c1["metrics"]
                        m2 = c2["metrics"]
                        if int(m1["n_units"]) != int(m2["n_units"]):
                            raise AssertionError("Comparison unit count mismatch.")
                        if not math.isclose(
                            float(m1["actual_sum"]),
                            float(m2["actual_sum"]),
                            rel_tol=0,
                            abs_tol=1e-9,
                        ):
                            raise AssertionError("Comparison actual total mismatch.")
                        actual_sum = float(m2["actual_sum"])
                        deltas = {
                            metric: float(m2[metric]) - float(m1[metric])
                            for metric in (
                                "MAE",
                                "RMSE",
                                "WAPE",
                                "poisson_deviance",
                                "bias_mean",
                                "bias_total",
                                "bias_pct",
                            )
                        }
                        relative = {}
                        for metric in ERROR_METRICS:
                            base = float(m1[metric])
                            delta = deltas[metric]
                            relative[metric] = (
                                100.0 * delta / base
                                if np.isfinite(base)
                                and base != 0.0
                                and np.isfinite(delta)
                                else float("nan")
                            )
                        delta_bias_total_pct_of_actual = (
                            100.0 * deltas["bias_total"] / actual_sum
                            if actual_sum != 0.0
                            else float("nan")
                        )
                        error_delta_values = {
                            metric: deltas[metric] for metric in ERROR_METRICS
                        }
                        row = {
                            "comparison": comparison_id,
                            "comparison_label": label,
                            "experiment_1": exp1,
                            "experiment_2": exp2,
                            "scenario": scenario,
                            "model_family": model_family,
                            "config_type": config_type,
                            "configuration_id_1": id1,
                            "configuration_id_2": id2,
                            "metric_context": c1["metric_context"],
                            "validation_level": c1["level"],
                            "slice": c1["slice"],
                            "slice_rule": c1["slice_rule"],
                            "threshold": c1["threshold"],
                            "train_city_day_p95_threshold": c1[
                                "train_city_day_p95_threshold"
                            ],
                            "n_units_1": int(m1["n_units"]),
                            "n_units_2": int(m2["n_units"]),
                            "actual_sum_1": float(m1["actual_sum"]),
                            "actual_sum_2": float(m2["actual_sum"]),
                            "pred_sum_1": float(m1["pred_sum"]),
                            "pred_sum_2": float(m2["pred_sum"]),
                            "mean_actual_1": float(m1["mean_actual"]),
                            "mean_actual_2": float(m2["mean_actual"]),
                            "mean_prediction_1": float(m1["mean_prediction"]),
                            "mean_prediction_2": float(m2["mean_prediction"]),
                            "MAE_1": float(m1["MAE"]),
                            "MAE_2": float(m2["MAE"]),
                            "RMSE_1": float(m1["RMSE"]),
                            "RMSE_2": float(m2["RMSE"]),
                            "WAPE_1": float(m1["WAPE"]),
                            "WAPE_2": float(m2["WAPE"]),
                            "poisson_deviance_1": float(m1["poisson_deviance"]),
                            "poisson_deviance_2": float(m2["poisson_deviance"]),
                            "bias_mean_1": float(m1["bias_mean"]),
                            "bias_mean_2": float(m2["bias_mean"]),
                            "bias_total_1": float(m1["bias_total"]),
                            "bias_total_2": float(m2["bias_total"]),
                            "bias_pct_1": float(m1["bias_pct"]),
                            "bias_pct_2": float(m2["bias_pct"]),
                            "delta_MAE": deltas["MAE"],
                            "delta_RMSE": deltas["RMSE"],
                            "delta_WAPE": deltas["WAPE"],
                            "delta_poisson_deviance": deltas["poisson_deviance"],
                            "delta_bias_mean": deltas["bias_mean"],
                            "delta_bias_total": deltas["bias_total"],
                            "delta_bias_pct": deltas["bias_pct"],
                            "relative_delta_MAE_pct": relative["MAE"],
                            "relative_delta_RMSE_pct": relative["RMSE"],
                            "relative_delta_WAPE_pct": relative["WAPE"],
                            "relative_delta_poisson_deviance_pct": relative[
                                "poisson_deviance"
                            ],
                            "delta_bias_total_pct_of_actual": delta_bias_total_pct_of_actual,
                            "direction_MAE": _error_improvement_direction(
                                deltas["MAE"]
                            ),
                            "direction_RMSE": _error_improvement_direction(
                                deltas["RMSE"]
                            ),
                            "direction_WAPE": _error_improvement_direction(
                                deltas["WAPE"]
                            ),
                            "direction_poisson_deviance": _error_improvement_direction(
                                deltas["poisson_deviance"]
                            ),
                            "direction_bias_total": _direction(
                                deltas["bias_total"]
                            ),
                            "absolute_bias_improved": bool(
                                abs(float(m2["bias_total"]))
                                < abs(float(m1["bias_total"]))
                            ),
                            "improved_MAE": bool(
                                np.isfinite(deltas["MAE"]) and deltas["MAE"] < 0
                            ),
                            "improved_RMSE": bool(
                                np.isfinite(deltas["RMSE"]) and deltas["RMSE"] < 0
                            ),
                            "improved_WAPE": bool(
                                np.isfinite(deltas["WAPE"]) and deltas["WAPE"] < 0
                            ),
                            "improved_poisson_deviance": bool(
                                np.isfinite(deltas["poisson_deviance"])
                                and deltas["poisson_deviance"] < 0
                            ),
                            "metric_tradeoff_summary": _tradeoff_summary(
                                error_delta_values
                            ),
                            "interpretation_guard": (
                                "Descriptive 2024 validation difference only; "
                                "not statistical significance and not a 2025 test result."
                            ),
                        }
                        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows)
    group_cols = [
        "comparison",
        "config_type",
        "metric_context",
        "validation_level",
        "slice",
    ]
    for metric in ERROR_METRICS:
        col = f"consistency_{metric}_across_scenarios_models"
        comparison_df[col] = "indeterminate"
        for _, idx in comparison_df.groupby(group_cols, sort=False).groups.items():
            deltas = comparison_df.loc[idx, f"delta_{metric}"].astype(float).tolist()
            comparison_df.loc[idx, col] = _consistency_label(deltas)
    comparison_df["n_scenario_model_cells"] = (
        comparison_df.groupby(group_cols, sort=False)["scenario"]
        .transform("size")
        .astype(int)
    )

    # ---- Write diagnostic CSVs ----
    output_hashes: dict[str, str] = {}
    for filename in DIAGNOSTIC_FILENAMES:
        df = pd.DataFrame(diagnostic_rows[filename])
        path = REPORTS_DIR / filename
        df.to_csv(path, index=False)
        output_hashes[path.relative_to(ROOT).as_posix()] = sha256_file(path)
    ablation_path = REPORTS_DIR / ABLATION_FILENAME
    comparison_df.to_csv(ablation_path, index=False)
    output_hashes[ablation_path.relative_to(ROOT).as_posix()] = sha256_file(ablation_path)

    # ---- Fixed-config reproduction metrics CSV ----
    fixed_repro_df = pd.DataFrame(fixed_repro_rows)
    fixed_repro_df.to_csv(FIXED_REPRO_METRICS_PATH, index=False)
    output_hashes[FIXED_REPRO_METRICS_PATH.relative_to(ROOT).as_posix()] = sha256_file(
        FIXED_REPRO_METRICS_PATH
    )

    # ---- Prediction manifest companions and completeness assertions ----
    expected_fixed_case_keys = {
        f"{scenario}/{experiment}/{model_family}"
        for scenario, experiment, model_family in EXPECTED_FIXED_NONSELECTED
    }
    if set(fixed_repro_cases) != expected_fixed_case_keys:
        raise AssertionError(
            f"Fixed reproduction cases {sorted(fixed_repro_cases)} != expected {sorted(expected_fixed_case_keys)}"
        )
    selected_prediction_files = [
        name
        for name, entry in prediction_manifest_entries.items()
        if entry["config_type"] == "selected"
    ]
    fixed_prediction_files = [
        name
        for name, entry in prediction_manifest_entries.items()
        if entry["config_type"] == "fixed_sensitivity"
    ]
    if len(selected_prediction_files) != 12 or len(fixed_prediction_files) != 3:
        raise AssertionError(
            f"Expected 12 selected and 3 fixed prediction files, got {len(selected_prediction_files)} and {len(fixed_prediction_files)}"
        )
    if len(prediction_manifest_entries) != 15:
        raise AssertionError("Expected 15 unique prediction files.")
    sha256sums_path = VALIDATION_PREDICTIONS_DIR / "SHA256SUMS"
    sha256sums_lines = [
        f"{prediction_manifest_entries[name]['sha256']}  {name}"
        for name in sorted(prediction_manifest_entries)
    ]
    sha256sums_path.write_text("\n".join(sha256sums_lines) + "\n", encoding="utf-8")

    # ---- Verify protected hashes unchanged after all work ----
    protected_after = verify_protected_artifacts(configs)
    if protected_after["protected_output_hashes_verified"] != protected_before[
        "protected_output_hashes_verified"
    ]:
        raise AssertionError("Protected output hashes changed during corrections.")

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "phase": "F2.3a corrections",
        "created_at_utc": finished_at,
        "runtime_seconds": round(time.time() - t0, 3),
        "validation_only": True,
        "test_data_isolation": {
            "test_targets_loaded": False,
            "test_features_loaded": False,
            "test_predictions_generated": False,
            "test_metrics_computed": False,
            "test_rows_excluded_before_target_parse_per_file": EXPECTED_ROWS["test"],
            "loader": (
                "shared two-pass load_f2_train_validation loader skips split=='test' "
                "lines before reading target/feature values; F1 reference also uses "
                "the same validation-only loader"
            ),
        },
        "frozen_selected_configurations_unchanged": True,
        "frozen_selected_config_sha256": EXPECTED_PROTECTED_HASHES[
            "models/f2/selection/selected_configs.json"
        ],
        "original_candidate_metrics_sha256": EXPECTED_PROTECTED_HASHES[
            "reports/forecasting/phase_f2_candidate_validation_metrics.csv"
        ],
        "protected_artifact_verification": protected_after,
        "validation_summary": validation_summary,
        "thresholds": thresholds_by_scenario,
        "diagnostic_output_files": output_hashes,
        "validation_predictions_directory": VALIDATION_PREDICTIONS_DIR.relative_to(
            ROOT
        ).as_posix(),
        "prediction_file_count": len(prediction_manifest_entries),
        "n_selected_prediction_files": len(selected_prediction_files),
        "n_fixed_sensitivity_prediction_files": len(fixed_prediction_files),
        "prediction_file_naming_and_sort": (
            "CSV gzip files sorted deterministically by date then ward_no; columns "
            f"{PREDICTION_COLUMNS}"
        ),
        "prediction_files": prediction_manifest_entries,
        "sha256sums_file": sha256sums_path.relative_to(ROOT).as_posix(),
        "sha256sums_file_sha256": sha256_file(sha256sums_path),
        "metrics_reproduction_checks": repro_checks,
        "fixed_configuration_mapping": fixed_config_mapping,
        "fixed_configuration_reproduction": {
            "expected_non_selected_hgb_cases": sorted(
                [list(x) for x in EXPECTED_FIXED_NONSELECTED]
            ),
            "cases": fixed_repro_cases,
            "all_four_level_metrics_csv": FIXED_REPRO_METRICS_PATH.relative_to(
                ROOT
            ).as_posix(),
            "max_abs_diff_vs_saved_fixed_csv_overall": float(
                fixed_repro_df["max_abs_diff_vs_saved_fixed_csv"].max()
            ),
            "ward_day_max_abs_diff_vs_candidate_csv_overall": float(
                fixed_repro_df["max_abs_diff_ward_day_vs_candidate_csv"].dropna().max()
            ),
        },
        "notes": [
            "All diagnostics and predictions are 2024 validation-only.",
            "Primary metrics use all validation dates; outage sensitivity excludes "
            "only 2024-08-30, 2024-08-31, 2024-09-01, 2024-09-02.",
            "Frozen selected configurations and original candidate metrics were "
            "not modified or reselected.",
            "Three non-selected fixed HGB configurations were recreated exactly on "
            "usable 2020-2023 training rows for reproducibility only.",
            "The nine fixed-sensitivity configurations that equal the selected "
            "configuration reuse the frozen selected model and its saved predictions.",
            "SHA-256 values cover the compressed prediction file bytes and are "
            "deterministic because gzip mtime is fixed to zero.",
        ],
    }
    for manifest_path in MANIFEST_PATHS:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Verify manifests are byte-identical.
    if MANIFEST_PATHS[0].read_bytes() != MANIFEST_PATHS[1].read_bytes():
        raise AssertionError("Manifest copies differ.")

    summary = {
        "manifest_paths": [p.relative_to(ROOT).as_posix() for p in MANIFEST_PATHS],
        "prediction_file_count": len(prediction_manifest_entries),
        "n_selected_prediction_files": len(selected_prediction_files),
        "n_fixed_sensitivity_prediction_files": len(fixed_prediction_files),
        "sha256sums_file": sha256sums_path.relative_to(ROOT).as_posix(),
        "metrics_reproduction_checks": repro_checks,
        "diagnostic_output_count": len(output_hashes),
        "validation_rows": int(EXPECTED_ROWS["validation"]),
        "validation_summary": validation_summary,
        "fixed_reproduction_cases": sorted(fixed_repro_cases),
        "fixed_reproduction_max_diff_vs_saved": manifest[
            "fixed_configuration_reproduction"
        ]["max_abs_diff_vs_saved_fixed_csv_overall"],
        "fixed_reproduction_ward_day_max_diff_vs_candidate": manifest[
            "fixed_configuration_reproduction"
        ]["ward_day_max_abs_diff_vs_candidate_csv_overall"],
        "protected_hashes_unchanged": True,
        "test_targets_loaded": False,
    }
    return summary


if __name__ == "__main__":
    result = run_corrections()
    print(json.dumps(result, indent=2, default=str))
