"""Phase F2.3a: Train F2 models and select configurations on validation only.

This phase fits the pre-registered B/C/D feature experiments for both model
families and both alias scenarios on the 2020-2023 training split, evaluates
every candidate on the 2024 validation split, and freezes the validation-
selected configurations. The 2025 test period is never loaded, predicted, or
evaluated.

Experiment A is the unchanged Phase F1 benchmark. Its saved validation metrics
are retrieved from reports/forecasting/metrics_overall.csv and its selected
configurations from models/baseline/model_config.json; F1 is never retrained or
overwritten.

Outputs:
  models/f2/selection/selected_models/*.joblib
  models/f2/selection/selected_configs.json
  models/f2/selection/training_metadata.json
  models/f2/selection/model_selection_summary.json
  reports/forecasting/phase_f2_candidate_validation_metrics.csv
  reports/forecasting/phase_f2_selected_model_metrics.csv
  reports/forecasting/phase_f2_fixed_config_sensitivity.csv
  reports/forecasting/phase_f2_experiment_comparison.csv

Run:
  .venv/bin/python src/train_f2_selection.py
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from build_f2_features import (
    F2_FORBIDDEN_FEATURE_COLUMNS,
    OSM_FEATURE_COLUMNS,
    WEATHER_FEATURE_COLUMNS,
    prepare_f2_modeling_frames,
)
from forecasting_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    ROOT,
    SCENARIOS,
    SPLIT_BOUNDS,
    metric_dict,
    write_json,
)
from train_baseline import HGB_CANDIDATES, POISSON_ALPHA_GRID, RANDOM_STATE

F1_MODELS_DIR = ROOT / "models" / "baseline"
F2_MODELS_DIR = ROOT / "models" / "f2"
SELECTION_DIR = F2_MODELS_DIR / "selection"
SELECTED_MODELS_DIR = SELECTION_DIR / "selected_models"
REPORTS_DIR = ROOT / "reports" / "forecasting"
FEATURE_SCHEMA_PATH = F2_MODELS_DIR / "feature_schema.json"
F2_SUMMARY_PATH = F2_MODELS_DIR / "feature_build_summary.json"
F1_MODEL_CONFIG_PATH = F1_MODELS_DIR / "model_config.json"
F1_METRICS_PATH = REPORTS_DIR / "metrics_overall.csv"

EXPERIMENTS = ("B", "C", "D")
MODEL_FAMILIES = ("poisson_glm", "hgb_poisson")
VALIDATION_LEVELS = ("ward_day", "city_day", "city_month", "ward_month")
FIXED_POISSON_ALPHA = 0.01
FIXED_HGB_CANDIDATE = "lr03_it500"

WEATHER_LOG1P_FEATURES = [
    "w_precipitation_sum_mm_lag1",
    "w_precipitation_hours_lag1",
    "w_precipitation_sum_mm_roll_mean_7",
]
WEATHER_STANDARD_ONLY_FEATURES = [
    c for c in WEATHER_FEATURE_COLUMNS if c not in WEATHER_LOG1P_FEATURES
]

EXPECTED_ROWS = {
    "train": 281754,
    "validation": 72468,
    "test": 33660,
    "train_usable": 276210,
    "train_startup_excluded": 5544,
}
EXPECTED_LEVEL_UNITS_VALIDATION = {
    "ward_day": 72468,
    "city_day": 366,
    "city_month": 12,
    "ward_month": 2376,
}


class F1ReferenceError(RuntimeError):
    """Raised when saved F1 validation outputs are unavailable/incompatible."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_value(args: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return result.stdout.strip()
    except Exception:
        return "unavailable"


def snapshot_regular_files(directory: Path) -> dict[str, str]:
    if not directory.exists():
        return {}
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in sorted(directory.iterdir())
        if path.is_file()
    }


# ---------------------------------------------------------------------------
# Schema, data loading, and isolation
# ---------------------------------------------------------------------------
def verify_feature_schema_and_file_headers() -> dict[str, Any]:
    """Verify schema, feature ordering, and allowed columns before loading data."""
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text())
    expected_columns = {
        "A": list(FEATURE_COLUMNS),
        "B": list(FEATURE_COLUMNS) + list(OSM_FEATURE_COLUMNS),
        "C": list(FEATURE_COLUMNS) + list(WEATHER_FEATURE_COLUMNS),
        "D": list(FEATURE_COLUMNS)
        + list(OSM_FEATURE_COLUMNS)
        + list(WEATHER_FEATURE_COLUMNS),
    }
    expected_counts = {"A": 11, "B": 44, "C": 20, "D": 53}
    if schema.get("targets") != SCENARIOS:
        raise ValueError("F2 feature schema targets do not match F1 scenario mapping.")
    for split, (start, end) in SPLIT_BOUNDS.items():
        schema_bounds = schema["split_bounds"].get(split)
        expected_bounds = [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]
        if schema_bounds != expected_bounds:
            raise ValueError(f"F2 schema split bounds mismatch for {split}.")
    for exp, expected in expected_columns.items():
        info = schema["experiments"][exp]
        if info["feature_columns"] != expected:
            raise ValueError(f"F2 schema feature columns/order mismatch for experiment {exp}.")
        if info["feature_count"] != expected_counts[exp]:
            raise ValueError(f"F2 schema feature count mismatch for experiment {exp}.")
        if len(set(expected)) != len(expected):
            raise ValueError(f"Duplicate feature columns in schema experiment {exp}.")
        forbidden = sorted(set(expected).intersection(F2_FORBIDDEN_FEATURE_COLUMNS))
        if forbidden:
            raise ValueError(f"Forbidden features in experiment {exp}: {forbidden}")
    if schema["experiments"]["A"].get("reused_existing_f1_artifacts") is not True:
        raise ValueError("Experiment A schema does not mark existing F1 artifacts as reused.")

    for scenario in SCENARIOS:
        for exp in EXPERIMENTS:
            path = F2_MODELS_DIR / f"features_{scenario}_{exp}.csv.gz"
            if not path.exists():
                raise FileNotFoundError(f"Missing F2 feature dataset: {path}")
            header = pd.read_csv(path, nrows=0).columns.tolist()
            expected_header = (
                ["date", "ward_no", "target"] + expected_columns[exp] + ["split"]
            )
            if header != expected_header:
                raise ValueError(
                    f"Header/feature-order mismatch for {scenario}/{exp}: {header}"
                )
    return schema


def load_f2_train_validation(
    path: Path,
    feature_columns: list[str],
    *,
    expected_row_counts: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load only train/validation rows; never parse 2025 test target values.

    First pass reads only ``date`` and ``split`` for every row to verify split
    labels/date bounds and locate test row line numbers. The second pass skips
    those test lines entirely while reading target/features, so test targets and
    test features are never loaded into the modeling frame.
    """
    feature_columns = list(feature_columns)
    expected_header = ["date", "ward_no", "target"] + feature_columns + ["split"]
    header = pd.read_csv(path, nrows=0).columns.tolist()
    if header != expected_header:
        raise ValueError(f"Unexpected header/order in {path}: {header}")

    meta = pd.read_csv(path, usecols=["date", "split"])
    meta["date"] = pd.to_datetime(meta["date"])
    if not set(meta["split"].unique()).issubset(set(SPLIT_BOUNDS)):
        raise ValueError("Unexpected split label in feature file.")
    counts = {split: int(meta["split"].eq(split).sum()) for split in SPLIT_BOUNDS}
    if expected_row_counts is not None:
        for split in SPLIT_BOUNDS:
            if counts[split] != expected_row_counts[split]:
                raise ValueError(
                    f"Unexpected {split} row count in {path}: "
                    f"{counts[split]} != {expected_row_counts[split]}"
                )
    for split, (start, end) in SPLIT_BOUNDS.items():
        sub_dates = meta.loc[meta["split"].eq(split), "date"]
        if len(sub_dates) == 0:
            raise ValueError(f"Missing split {split} in {path}.")
        if not sub_dates.between(start, end).all():
            raise ValueError(f"{split} rows outside permitted date range in {path}.")
        expected_days = (end - start).days + 1
        if sub_dates.nunique() != expected_days:
            raise ValueError(
                f"Unexpected {split} day count in {path}: "
                f"{sub_dates.nunique()} != {expected_days}"
            )

    test_mask = meta["split"].eq("test").to_numpy()
    test_rows_excluded = int(test_mask.sum())
    # Data row i is file line i+1 (line 0 is the header).
    skip_rows = (np.flatnonzero(test_mask) + 1).tolist()
    frame = pd.read_csv(
        path,
        usecols=expected_header,
        skiprows=skip_rows,
    )
    if list(frame.columns) != expected_header:
        raise ValueError("Column order changed after excluding test rows.")
    if frame["split"].eq("test").any():
        raise AssertionError("Test row entered the modeling frame.")
    frame["date"] = pd.to_datetime(frame["date"])
    frame["ward_no"] = frame["ward_no"].astype(int)
    # Parse/normalize targets only for the loaded train/validation rows. Any
    # non-numeric sentinel in an accidentally loaded test target fails here.
    frame["target"] = pd.to_numeric(frame["target"], errors="raise").astype(float)
    if (frame["target"] < 0).any() or not np.isfinite(frame["target"]).all():
        raise ValueError("Loaded train/validation targets must be finite and non-negative.")

    expected_train_val = counts["train"] + counts["validation"]
    if len(frame) != expected_train_val:
        raise ValueError(
            f"Loaded row count mismatch after excluding test: {len(frame)} != {expected_train_val}"
        )
    if int(frame["split"].eq("train").sum()) != counts["train"]:
        raise ValueError("Train row count changed after excluding test rows.")
    if int(frame["split"].eq("validation").sum()) != counts["validation"]:
        raise ValueError("Validation row count changed after excluding test rows.")
    if frame.duplicated(["date", "ward_no"]).any():
        raise ValueError("Duplicate (date, ward_no) keys in train/validation frame.")
    if frame["date"].max() >= SPLIT_BOUNDS["test"][0]:
        raise AssertionError("A test-period date entered the modeling frame.")

    # Confirm the skipped test count is the expected F2.2 test row count when
    # loading the production full-size panel; synthetic test fixtures may differ.
    info = {
        "rows_total_in_file_metadata": int(len(meta)),
        "rows_by_split_in_file_metadata": counts,
        "rows_loaded_train_validation": int(len(frame)),
        "test_rows_excluded_before_target_parse": test_rows_excluded,
        "test_target_values_loaded": False,
        "test_feature_values_loaded": False,
        "train_start": frame.loc[frame["split"].eq("train"), "date"].min().strftime("%Y-%m-%d"),
        "train_end": frame.loc[frame["split"].eq("train"), "date"].max().strftime("%Y-%m-%d"),
        "validation_start": frame.loc[
            frame["split"].eq("validation"), "date"
        ].min().strftime("%Y-%m-%d"),
        "validation_end": frame.loc[
            frame["split"].eq("validation"), "date"
        ].max().strftime("%Y-%m-%d"),
    }
    return frame, info


# ---------------------------------------------------------------------------
# Candidate grids and pipelines
# ---------------------------------------------------------------------------
def make_candidate_grid(model_family: str) -> list[dict[str, Any]]:
    """Return the pre-registered F1 candidate grid with stable identifiers/order."""
    if model_family == "poisson_glm":
        return [
            {
                "candidate_order": order,
                "candidate_id": f"alpha_{alpha}",
                "params": {"alpha": float(alpha), "max_iter": 1000, "tol": 1e-6},
            }
            for order, alpha in enumerate(POISSON_ALPHA_GRID, start=1)
        ]
    if model_family == "hgb_poisson":
        candidates = []
        for order, candidate in enumerate(HGB_CANDIDATES, start=1):
            params = {k: v for k, v in candidate.items() if k != "name"}
            candidates.append(
                {
                    "candidate_order": order,
                    "candidate_id": candidate["name"],
                    "params": params,
                }
            )
        return candidates
    raise ValueError(f"Unknown model family: {model_family}")


def _history_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]
    )


def _log_scale_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p)),
            ("scale", StandardScaler()),
        ]
    )


def make_poisson_pipeline(
    experiment: str,
    feature_columns: list[str],
    alpha: float,
    *,
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Pipeline:
    """F1 Poisson GLM preprocessing extended with the approved F2 blocks."""
    if experiment not in EXPERIMENTS:
        raise ValueError(f"Unsupported experiment for F2 Poisson pipeline: {experiment}")
    feature_columns = list(feature_columns)
    transformers: list[tuple[str, Any, list[str]]] = [
        ("history_log_std", _history_pipeline(), list(HISTORY_FEATURES)),
        ("is_weekend", "passthrough", ["is_weekend"]),
        (
            "calendar_onehot",
            OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
            list(CATEGORICAL_FEATURES),
        ),
    ]
    if experiment in ("B", "D"):
        transformers.append(
            ("osm_log_std", _log_scale_pipeline(), list(OSM_FEATURE_COLUMNS))
        )
    if experiment in ("C", "D"):
        transformers.append(
            ("weather_standard", StandardScaler(), list(WEATHER_STANDARD_ONLY_FEATURES))
        )
        transformers.append(
            ("weather_log_std", _log_scale_pipeline(), list(WEATHER_LOG1P_FEATURES))
        )

    used_columns: list[str] = []
    for _, _, cols in transformers:
        used_columns.extend(cols)
    if len(used_columns) != len(set(used_columns)):
        raise AssertionError("Duplicate columns across F2 Poisson transformers.")
    if set(used_columns) != set(feature_columns):
        raise AssertionError(
            "F2 Poisson transformer columns do not match the experiment feature list."
        )

    preprocess = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            (
                "model",
                PoissonRegressor(alpha=float(alpha), max_iter=int(max_iter), tol=float(tol)),
            ),
        ]
    )


def make_hgb_model(
    params: dict[str, Any], feature_columns: list[str]
) -> HistGradientBoostingRegressor:
    cat_indices = [feature_columns.index(c) for c in CATEGORICAL_FEATURES]
    return HistGradientBoostingRegressor(
        loss="poisson",
        categorical_features=cat_indices,
        early_stopping=False,
        random_state=RANDOM_STATE,
        learning_rate=float(params["learning_rate"]),
        max_iter=int(params["max_iter"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        l2_regularization=float(params["l2_regularization"]),
    )


def predict_nonnegative(
    model: Any,
    frame: pd.DataFrame,
    feature_columns: list[str],
    model_family: str,
) -> tuple[np.ndarray, int]:
    if model_family == "hgb_poisson":
        raw = model.predict(frame[feature_columns].to_numpy())
    elif model_family == "poisson_glm":
        raw = model.predict(frame[feature_columns])
    else:
        raise ValueError(f"Unknown model family: {model_family}")
    arr = np.asarray(raw, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite predictions from {model_family}")
    n_clipped = int((arr < 0.0).sum())
    return np.maximum(arr, 0.0), n_clipped


def _bias_columns(metrics: dict[str, Any]) -> dict[str, float]:
    actual_sum = float(metrics["actual_sum"])
    pred_sum = float(metrics["pred_sum"])
    bias_total = pred_sum - actual_sum
    bias_pct = 100.0 * bias_total / actual_sum if actual_sum != 0.0 else float("nan")
    return {"bias_total": bias_total, "bias_pct": bias_pct}


def metrics_at_levels(
    validation: pd.DataFrame, predictions: np.ndarray
) -> dict[str, dict[str, Any]]:
    """Compute F1-identical metrics at all four required aggregation levels."""
    df = validation[["date", "ward_no", "target"]].copy().reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"])
    df["prediction"] = np.asarray(predictions, dtype=float)
    df["month"] = df["date"].dt.strftime("%Y-%m")

    city = (
        df.groupby("date", as_index=False, sort=True)
        .agg(actual=("target", "sum"), prediction=("prediction", "sum"))
    )
    city_month = (
        df.groupby("month", as_index=False, sort=True)
        .agg(actual=("target", "sum"), prediction=("prediction", "sum"))
    )
    ward_month = (
        df.groupby(["ward_no", "month"], as_index=False, sort=True)
        .agg(actual=("target", "sum"), prediction=("prediction", "sum"))
    )
    out: dict[str, dict[str, Any]] = {}
    out["ward_day"] = metric_dict(df["target"].to_numpy(float), df["prediction"].to_numpy(float))
    out["city_day"] = metric_dict(city["actual"].to_numpy(float), city["prediction"].to_numpy(float))
    out["city_month"] = metric_dict(
        city_month["actual"].to_numpy(float), city_month["prediction"].to_numpy(float)
    )
    out["ward_month"] = metric_dict(
        ward_month["actual"].to_numpy(float), ward_month["prediction"].to_numpy(float)
    )
    return out


def _validation_metric_row(
    metrics: dict[str, Any],
    scenario: str,
    experiment: str,
    model_family: str,
    level: str,
) -> dict[str, Any]:
    row = {
        "scenario": scenario,
        "experiment": experiment,
        "model_family": model_family,
        "validation_level": level,
        "n_units": metrics["n_units"],
        "actual_sum": metrics["actual_sum"],
        "pred_sum": metrics["pred_sum"],
        "mean_actual": metrics["mean_actual"],
        "mean_prediction": metrics["mean_prediction"],
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "WAPE": metrics["WAPE"],
        "poisson_deviance": metrics["poisson_deviance"],
        "bias_mean": metrics["bias_mean"],
    }
    row.update(_bias_columns(metrics))
    return row


def select_best_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministic selection: lowest validation deviance, pre-registered order ties."""
    successful = [
        row
        for row in results
        if row.get("status", "ok") == "ok"
        and row.get("poisson_deviance") is not None
        and np.isfinite(float(row["poisson_deviance"]))
    ]
    if not successful:
        raise RuntimeError("No successful candidates are available for selection.")
    return min(
        successful,
        key=lambda row: (float(row["poisson_deviance"]), int(row["candidate_order"])),
    )


def _is_fixed_config(model_family: str, candidate: dict[str, Any]) -> bool:
    if model_family == "poisson_glm":
        return math.isclose(
            float(candidate["params"]["alpha"]), FIXED_POISSON_ALPHA, rel_tol=0, abs_tol=1e-12
        )
    return candidate["candidate_id"] == FIXED_HGB_CANDIDATE


def _fixed_config_id(model_family: str) -> str:
    return (
        f"poisson_alpha_{FIXED_POISSON_ALPHA}"
        if model_family == "poisson_glm"
        else FIXED_HGB_CANDIDATE
    )


def train_and_select_candidates(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    feature_columns: list[str],
    experiment: str,
    model_family: str,
    scenario: str,
    *,
    candidate_grid: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fit every candidate on train only and select by validation deviance."""
    feature_columns = list(feature_columns)
    if candidate_grid is None:
        candidate_grid = make_candidate_grid(model_family)
    else:
        candidate_grid = [dict(c) for c in candidate_grid]

    required = set(feature_columns) | {"target"}
    if not required.issubset(train.columns) or not required.issubset(validation.columns):
        raise KeyError("Training/validation frame missing feature or target columns.")
    if not train["date"].between(*SPLIT_BOUNDS["train"]).all():
        raise AssertionError("Training rows outside the training date bounds.")
    if not validation["date"].between(*SPLIT_BOUNDS["validation"]).all():
        raise AssertionError("Validation rows outside the validation date bounds.")
    if "test" in set(train["split"]) or "test" in set(validation["split"]):
        raise AssertionError("Test rows entered candidate training/validation.")

    y_train = train["target"].to_numpy(dtype=float)
    y_val = validation["target"].to_numpy(dtype=float)
    candidate_rows: list[dict[str, Any]] = []
    best_model: Any = None
    best_row: dict[str, Any] | None = None
    best_pred: np.ndarray | None = None
    best_clipped = 0
    fixed_metrics_all_levels: dict[str, dict[str, Any]] | None = None
    fixed_pred: np.ndarray | None = None
    fixed_clipped = 0

    for candidate in candidate_grid:
        order = int(candidate["candidate_order"])
        candidate_id = str(candidate["candidate_id"])
        params = dict(candidate["params"])
        row: dict[str, Any] = {
            "scenario": scenario,
            "experiment": experiment,
            "model_family": model_family,
            "candidate_id": candidate_id,
            "candidate_order": order,
            "status": "ok",
            "error": "",
            "alpha": params.get("alpha") if model_family == "poisson_glm" else None,
            "learning_rate": params.get("learning_rate")
            if model_family == "hgb_poisson"
            else None,
            "max_iter": params.get("max_iter"),
            "max_leaf_nodes": params.get("max_leaf_nodes"),
            "min_samples_leaf": params.get("min_samples_leaf"),
            "l2_regularization": params.get("l2_regularization"),
            "tol": params.get("tol") if model_family == "poisson_glm" else None,
            "candidate_params_json": json.dumps(params, sort_keys=True),
            "split": "validation",
            "validation_start": SPLIT_BOUNDS["validation"][0].strftime("%Y-%m-%d"),
            "validation_end": SPLIT_BOUNDS["validation"][1].strftime("%Y-%m-%d"),
            "validation_level": "ward_day",
            "selection_metric": "validation ward-day mean Poisson deviance",
            "fit_seconds": float("nan"),
            "n_iter": None,
            "n_raw_predictions_clipped": None,
            "fit_warning_count": 0,
            "fit_warnings": "",
            "selected": False,
            "selection_rank": None,
        }
        start = time.time()
        try:
            if model_family == "poisson_glm":
                model = make_poisson_pipeline(
                    experiment,
                    feature_columns,
                    float(params["alpha"]),
                    max_iter=int(params.get("max_iter", 1000)),
                    tol=float(params.get("tol", 1e-6)),
                )
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(train[feature_columns], y_train)
                n_iter = int(model.named_steps["model"].n_iter_)
            elif model_family == "hgb_poisson":
                model = make_hgb_model(params, feature_columns)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    model.fit(train[feature_columns].to_numpy(), y_train)
                n_iter = int(model.n_iter_)
            else:
                raise ValueError(f"Unknown model family: {model_family}")

            pred_val, n_clipped = predict_nonnegative(
                model, validation, feature_columns, model_family
            )
            m = metric_dict(y_val, pred_val)
            row.update(
                {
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
                    **_bias_columns(m),
                    "fit_seconds": time.time() - start,
                    "n_iter": n_iter,
                    "n_raw_predictions_clipped": n_clipped,
                    "fit_warning_count": len(caught),
                    "fit_warnings": " | ".join(
                        sorted(f"{w.category.__name__}: {w.message}" for w in caught)
                    ),
                }
            )

            if _is_fixed_config(model_family, candidate):
                fixed_metrics_all_levels = metrics_at_levels(validation, pred_val)
                fixed_pred = pred_val.copy()
                fixed_clipped = n_clipped

            if best_row is None or float(row["poisson_deviance"]) < float(
                best_row["poisson_deviance"]
            ):
                best_model = model
                best_row = row
                best_pred = pred_val.copy()
                best_clipped = n_clipped
        except Exception as exc:  # pragma: no cover - protects against unexpected fit failures
            row["status"] = "failed"
            row["error"] = f"{type(exc).__name__}: {exc}"
            row["fit_seconds"] = time.time() - start
            row["fit_warnings"] = row["error"]
        candidate_rows.append(row)

    selected = select_best_candidate(candidate_rows)
    if best_row is None or best_model is None or best_pred is None:
        raise RuntimeError(
            f"No successful candidates for {scenario}/{experiment}/{model_family}"
        )
    if (
        selected["candidate_id"] != best_row["candidate_id"]
        or selected["candidate_order"] != best_row["candidate_order"]
    ):
        raise AssertionError("Internal selection/model mismatch.")
    successful_sorted = sorted(
        [r for r in candidate_rows if r["status"] == "ok"],
        key=lambda r: (float(r["poisson_deviance"]), int(r["candidate_order"])),
    )
    for rank, r in enumerate(successful_sorted, start=1):
        r["selection_rank"] = rank
        r["selected"] = (
            r["candidate_id"] == best_row["candidate_id"]
            and r["candidate_order"] == best_row["candidate_order"]
        )
    for r in candidate_rows:
        if r["status"] != "ok":
            r["selection_rationale"] = "Not selected: candidate fit/evaluation failed."
        elif r["selected"]:
            r["selection_rationale"] = (
                "Selected: lowest validation ward-day mean Poisson deviance "
                f"({float(r['poisson_deviance']):.6f}) among pre-registered candidates."
            )
        else:
            comparator = (
                "tied but ranked later by pre-registered candidate order"
                if math.isclose(
                    float(r["poisson_deviance"]),
                    float(best_row["poisson_deviance"]),
                    rel_tol=0,
                    abs_tol=1e-12,
                )
                else "higher validation deviance"
            )
            r["selection_rationale"] = (
                f"Not selected: {comparator}; validation ward-day mean Poisson deviance "
                f"{float(r['poisson_deviance']):.6f} vs selected "
                f"{float(best_row['poisson_deviance']):.6f}."
            )

    selected_metrics_all_levels = metrics_at_levels(validation, best_pred)
    selected_ward_metrics = selected_metrics_all_levels["ward_day"]
    selected_ward_check = metric_dict(y_val, best_pred)
    if not math.isclose(
        float(selected_ward_metrics["poisson_deviance"]),
        float(best_row["poisson_deviance"]),
        rel_tol=0,
        abs_tol=1e-12,
    ):
        raise AssertionError("Selected model validation deviance mismatch.")
    if int(selected_ward_metrics["n_units"]) != int(selected_ward_check["n_units"]):
        raise AssertionError("Selected model validation row count mismatch.")

    selected_record = {
        "model_family": model_family,
        "candidate_id": best_row["candidate_id"],
        "candidate_order": best_row["candidate_order"],
        "params": next(
            dict(c["params"])
            for c in candidate_grid
            if c["candidate_id"] == best_row["candidate_id"]
            and int(c["candidate_order"]) == int(best_row["candidate_order"])
        ),
        "selection_metric": "validation ward-day mean Poisson deviance",
        "selected_validation_poisson_deviance": float(
            best_row["poisson_deviance"]
        ),
        "selection_rationale": (
            "Lowest validation ward-day mean Poisson deviance among "
            f"{len(successful_sorted)} successful pre-registered candidates; "
            "ties broken by pre-registered candidate order (first wins), matching F1."
        ),
        "validation_metrics_all_levels": selected_metrics_all_levels,
        "n_raw_predictions_clipped_validation": int(best_clipped),
        "candidate_id_fixed_config": _is_fixed_config(
            model_family,
            next(
                c
                for c in candidate_grid
                if c["candidate_id"] == best_row["candidate_id"]
                and int(c["candidate_order"]) == int(best_row["candidate_order"])
            ),
        ),
    }
    return {
        "candidate_rows": candidate_rows,
        "selected_model": best_model,
        "selected_prediction": best_pred,
        "selected_record": selected_record,
        "fixed_metrics_all_levels": fixed_metrics_all_levels,
        "fixed_config_id": _fixed_config_id(model_family),
        "fixed_prediction": fixed_pred,
        "fixed_n_raw_predictions_clipped": fixed_clipped,
        "failed_candidates": [r for r in candidate_rows if r["status"] != "ok"],
    }


# ---------------------------------------------------------------------------
# Experiment A: saved F1 validation reference
# ---------------------------------------------------------------------------
def load_f1_validation_metrics_only(path: Path) -> pd.DataFrame:
    """Read only saved F1 validation metric rows; never parse test metric rows.

    The F1 metrics_overall.csv also contains test-split rows. Those lines are
    skipped based on the split label before their metric fields are parsed or
    converted to numeric values, so F2.3a does not inspect 2025 test metrics.
    """
    with path.open("r", encoding="utf-8", newline="") as handle:
        header_line = handle.readline().rstrip("\r\n")
        if not header_line:
            raise F1ReferenceError(f"Empty F1 metrics file: {path}")
        header = header_line.split(",")
        if "split" not in header:
            raise F1ReferenceError("F1 metrics file missing split column.")
        split_idx = header.index("split")
        validation_lines: list[str] = []
        for raw_line in handle:
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            # Materialize only up to and including the split token. Non-validation
            # lines (including 2025 test rows) are discarded before parsing metrics.
            prefix = line.split(",", split_idx + 1)
            if len(prefix) <= split_idx:
                raise F1ReferenceError("Malformed line in F1 metrics file.")
            if prefix[split_idx] != "validation":
                continue
            validation_lines.append(line)
    if not validation_lines:
        raise F1ReferenceError("F1 metrics file contains no validation rows.")
    from io import StringIO

    df = pd.read_csv(StringIO(header_line + "\n" + "\n".join(validation_lines) + "\n"))
    if "test" in set(df.get("split", pd.Series(dtype=str))):
        raise F1ReferenceError("Test rows were parsed into F1 validation reference.")
    return df


def load_f1_reference_validation_metrics(
    validation_target_frames: dict[str, pd.DataFrame],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Retrieve saved F1 validation metrics for A without recomputing them."""
    if not F1_METRICS_PATH.exists():
        raise F1ReferenceError(f"Saved F1 validation metrics missing: {F1_METRICS_PATH}")
    if not F1_MODEL_CONFIG_PATH.exists():
        raise F1ReferenceError(f"Saved F1 model config missing: {F1_MODEL_CONFIG_PATH}")
    try:
        metrics_overall = load_f1_validation_metrics_only(F1_METRICS_PATH)
        f1_config = json.loads(F1_MODEL_CONFIG_PATH.read_text())
    except F1ReferenceError:
        raise
    except Exception as exc:
        raise F1ReferenceError(f"Could not read saved F1 outputs: {exc}") from exc

    required_cols = {
        "scenario", "split", "model", "level", "n_units", "actual_sum", "pred_sum",
        "mean_actual", "mean_prediction", "MAE", "RMSE", "WAPE",
        "poisson_deviance", "bias_mean",
    }
    missing = sorted(required_cols.difference(metrics_overall.columns))
    if missing:
        raise F1ReferenceError(f"F1 metrics_overall.csv missing columns: {missing}")
    if set(SCENARIOS).difference(set(metrics_overall["scenario"])):
        raise F1ReferenceError("F1 metrics_overall.csv missing expected scenarios.")
    if not set(VALIDATION_LEVELS).issubset(set(metrics_overall["level"])):
        raise F1ReferenceError("F1 metrics_overall.csv missing required aggregation levels.")

    a_rows: list[dict[str, Any]] = []
    a_configs: dict[str, Any] = {}
    for scenario in SCENARIOS:
        validation = validation_target_frames[scenario]
        v_dates = pd.to_datetime(validation["date"])
        month = v_dates.dt.strftime("%Y-%m").to_numpy()
        expected_units = {
            "ward_day": int(len(validation)),
            "city_day": int(v_dates.nunique()),
            "city_month": int(pd.Series(month).nunique()),
            "ward_month": int(
                validation[["ward_no"]].assign(month=month).drop_duplicates().shape[0]
            ),
        }
        expected_actual_sum = float(validation["target"].sum())
        for level in VALIDATION_LEVELS:
            if expected_units[level] != EXPECTED_LEVEL_UNITS_VALIDATION[level]:
                raise F1ReferenceError(
                    f"F2 validation {level} row count incompatible for {scenario}: "
                    f"{expected_units[level]} != {EXPECTED_LEVEL_UNITS_VALIDATION[level]}"
                )

        a_configs[scenario] = {}
        for model_family in MODEL_FAMILIES:
            sub = metrics_overall[
                metrics_overall["scenario"].eq(scenario)
                & metrics_overall["split"].eq("validation")
                & metrics_overall["model"].eq(model_family)
            ]
            if len(sub) != len(VALIDATION_LEVELS):
                raise F1ReferenceError(
                    f"F1 validation metrics unavailable/incomplete for "
                    f"{scenario}/{model_family}: found {len(sub)} levels."
                )
            if set(sub["level"]) != set(VALIDATION_LEVELS):
                raise F1ReferenceError(
                    f"F1 validation levels incompatible for {scenario}/{model_family}: "
                    f"{sorted(sub['level'].unique())}"
                )
            if sub["level"].duplicated().any():
                raise F1ReferenceError(
                    f"Duplicate F1 validation metrics rows for {scenario}/{model_family}."
                )
            for _, row in sub.iterrows():
                level = row["level"]
                if int(row["n_units"]) != expected_units[level]:
                    raise F1ReferenceError(
                        f"F1 validation n_units mismatch for "
                        f"{scenario}/{model_family}/{level}: "
                        f"{int(row['n_units'])} != {expected_units[level]}"
                    )
                if not math.isclose(
                    float(row["actual_sum"]), expected_actual_sum, rel_tol=0, abs_tol=1e-6
                ):
                    raise F1ReferenceError(
                        f"F1 validation actual_sum mismatch for "
                        f"{scenario}/{model_family}/{level}: "
                        f"{float(row['actual_sum'])} != {expected_actual_sum}"
                    )

            # Confirm F1 config selected model corresponds to saved metrics.
            try:
                if model_family == "poisson_glm":
                    scfg = f1_config["poisson_glm"]["scenarios"][scenario]
                    selected_id = f"alpha_{scfg['selected_alpha']}"
                    selected_params = {
                        "alpha": scfg["selected_alpha"],
                        "max_iter": 1000,
                        "tol": 1e-6,
                    }
                    f1_candidate_rows = scfg["candidate_results"]
                    f1_match = [
                        r
                        for r in f1_candidate_rows
                        if r["alpha"] == scfg["selected_alpha"]
                    ]
                    if len(f1_match) != 1:
                        raise F1ReferenceError(
                            f"F1 selected Poisson config not found in candidate results for {scenario}."
                        )
                    saved_match = f1_match[0]
                    f1_artifact = f"models/baseline/poisson_{scenario}.joblib"
                else:
                    scfg = f1_config["hgb_poisson"]["scenarios"][scenario]
                    selected_id = scfg["selected_candidate"]
                    selected_params = dict(scfg["selected_params"])
                    f1_match = [
                        r
                        for r in scfg["candidate_results"]
                        if r["name"] == selected_id
                    ]
                    if len(f1_match) != 1:
                        raise F1ReferenceError(
                            f"F1 selected HGB config not found in candidate results for {scenario}."
                        )
                    saved_match = f1_match[0]
                    f1_artifact = f"models/baseline/hgb_{scenario}.joblib"
            except KeyError as exc:
                raise F1ReferenceError(
                    f"F1 model_config.json missing selected config fields: {exc}"
                ) from exc

            # Compare configured selected-candidate ward-day metrics with
            # metrics_overall (both saved F1 outputs). F1 config rounds to 6 dp.
            ward_row = sub[sub["level"] == "ward_day"].iloc[0]
            for metric in (
                "MAE",
                "RMSE",
                "WAPE",
                "poisson_deviance",
                "bias_mean",
            ):
                cfg_key = f"validation_{metric}"
                if cfg_key not in saved_match:
                    raise F1ReferenceError(
                        f"F1 model_config selected candidate missing {cfg_key} for "
                        f"{scenario}/{model_family}."
                    )
                if not math.isclose(
                    float(ward_row[metric]),
                    float(saved_match[cfg_key]),
                    rel_tol=0,
                    abs_tol=2e-6,
                ):
                    raise F1ReferenceError(
                        f"F1 saved config/metrics inconsistent for "
                        f"{scenario}/{model_family}/{metric}: "
                        f"{saved_match[cfg_key]} vs {ward_row[metric]}"
                    )

            a_configs[scenario][model_family] = {
                "selected_candidate_id": selected_id,
                "selected_params": selected_params,
                "selection_metric": "validation ward-day mean Poisson deviance",
                "selection_rationale": (
                    "Saved F1 validation-selected configuration, reused unchanged; "
                    "F1 was not retrained or re-selected in F2.3a."
                ),
                "f1_model_config_artifact": f1_artifact,
                "f1_model_config_path": "models/baseline/model_config.json",
                "f1_validation_metrics_source": "reports/forecasting/metrics_overall.csv",
                "f1_feature_columns": list(FEATURE_COLUMNS),
            }

            for _, row in sub.iterrows():
                metric_row = _validation_metric_row(
                    {
                        "n_units": row["n_units"],
                        "actual_sum": row["actual_sum"],
                        "pred_sum": row["pred_sum"],
                        "mean_actual": row["mean_actual"],
                        "mean_prediction": row["mean_prediction"],
                        "MAE": row["MAE"],
                        "RMSE": row["RMSE"],
                        "WAPE": row["WAPE"],
                        "poisson_deviance": row["poisson_deviance"],
                        "bias_mean": row["bias_mean"],
                    },
                    scenario,
                    "A",
                    model_family,
                    row["level"],
                )
                metric_row["selection_source"] = "saved_f1_validation_metrics"
                metric_row["selected_candidate_id"] = selected_id
                a_rows.append(metric_row)

    return pd.DataFrame(a_rows), a_configs


# ---------------------------------------------------------------------------
# Output assembly
# ---------------------------------------------------------------------------
def _attach_comparison_deltas(
    rows: list[dict[str, Any]],
    a_lookup: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    out = []
    metric_cols = (
        "MAE",
        "RMSE",
        "WAPE",
        "poisson_deviance",
        "bias_mean",
        "pred_sum",
    )
    for row in rows:
        r = dict(row)
        key = (str(r["scenario"]), str(r["model_family"]), str(r["validation_level"]))
        a = a_lookup[key]
        for metric in metric_cols:
            r[f"delta_{metric}_vs_A"] = float(r[metric]) - float(a[metric])
        for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance"):
            a_val = float(a[metric])
            r[f"relative_delta_{metric}_pct_vs_A"] = (
                100.0 * (float(r[metric]) - a_val) / a_val if a_val != 0.0 else float("nan")
            )
        r["improved_MAE_vs_A"] = bool(float(r["MAE"]) < float(a["MAE"]))
        r["improved_poisson_deviance_vs_A"] = bool(
            float(r["poisson_deviance"]) < float(a["poisson_deviance"])
        )
        out.append(r)
    return out


def _fixed_csv_rows(
    fixed_metric_rows: list[dict[str, Any]],
    a_lookup: dict[tuple[str, str, str], dict[str, Any]],
    selected_configs_by_combo: dict[tuple[str, str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows = []
    for row in fixed_metric_rows:
        r = dict(row)
        key = (str(r["scenario"]), str(r["model_family"]), str(r["validation_level"]))
        a = a_lookup[key]
        for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean", "pred_sum"):
            r[f"delta_{metric}_vs_A"] = float(r[metric]) - float(a[metric])
        combo_key = (str(r["scenario"]), str(r["experiment"]), str(r["model_family"]))
        selected_id = selected_configs_by_combo[combo_key]["candidate_id"]
        if r["model_family"] == "poisson_glm":
            r["is_also_selected_config"] = bool(
                selected_id == f"alpha_{FIXED_POISSON_ALPHA}"
            )
        else:
            r["is_also_selected_config"] = bool(selected_id == FIXED_HGB_CANDIDATE)
        rows.append(r)
    return rows


def _selected_configs_payload(
    *,
    freeze_timestamp: str,
    schema: dict[str, Any],
    a_configs: dict[str, Any],
    selected_configs: dict[tuple[str, str, str], dict[str, Any]],
    artifact_info: dict[tuple[str, str, str], dict[str, Any]],
    f1_hashes: dict[str, str],
    f2_hashes: dict[str, str],
) -> dict[str, Any]:
    def preprocessing_description(model_family: str, experiment: str) -> dict[str, Any]:
        if model_family == "poisson_glm":
            return {
                "implementation": "sklearn.pipeline.Pipeline(ColumnTransformer + PoissonRegressor)",
                "input_format": "pandas DataFrame with feature_columns in exact order",
                "history_features": list(HISTORY_FEATURES),
                "history_transform": "log1p then StandardScaler (train only)",
                "is_weekend": "passthrough",
                "calendar": "OneHotEncoder(drop='first', handle_unknown='ignore') on day_of_week, month",
                "osm_features": list(OSM_FEATURE_COLUMNS)
                if experiment in ("B", "D")
                else [],
                "osm_transform": "log1p then StandardScaler (train only)"
                if experiment in ("B", "D")
                else "not included",
                "weather_standard_scaled_features": list(WEATHER_STANDARD_ONLY_FEATURES)
                if experiment in ("C", "D")
                else [],
                "weather_log1p_standard_scaled_features": list(WEATHER_LOG1P_FEATURES)
                if experiment in ("C", "D")
                else [],
                "weather_transform": (
                    "StandardScaler on temperature/humidity/wind; log1p then "
                    "StandardScaler on precipitation/precipitation-hours (train only)"
                )
                if experiment in ("C", "D")
                else "not included",
                "fit_on": "training rows only",
                "remainder": "drop",
            }
        feature_columns = (
            list(FEATURE_COLUMNS)
            if experiment == "A"
            else schema["experiments"][experiment]["feature_columns"]
        )
        return {
            "implementation": "sklearn.ensemble.HistGradientBoostingRegressor(loss='poisson')",
            "input_format": "numpy array of feature_columns in exact order",
            "preprocessing": "none (raw numeric features)",
            "categorical_features": list(CATEGORICAL_FEATURES),
            "categorical_feature_indices": [
                list(feature_columns).index(c) for c in CATEGORICAL_FEATURES
            ],
            "early_stopping": False,
            "random_state": RANDOM_STATE,
            "fit_on": "training rows only",
        }

    experiments_payload: dict[str, Any] = {
        "A": {
            "name": "historical_only_f1_benchmark",
            "reused_f1_artifact": True,
            "feature_count": len(FEATURE_COLUMNS),
            "feature_columns": list(FEATURE_COLUMNS),
            "scenarios": {
                scenario: {
                    model_family: {
                        "model_family": model_family,
                        **a_configs[scenario][model_family],
                        "feature_columns": list(FEATURE_COLUMNS),
                        "preprocessing": preprocessing_description(model_family, "A"),
                        "artifact_sha256": f1_hashes.get(
                            a_configs[scenario][model_family]["f1_model_config_artifact"]
                        ),
                        "f1_model_artifact": a_configs[scenario][model_family][
                            "f1_model_config_artifact"
                        ],
                        "selection_source": "saved_f1_validation_metrics",
                        "freeze_action": "reuse_saved_f1_model_and_validation_metrics_without_retraining",
                    }
                    for model_family in MODEL_FAMILIES
                }
                for scenario in SCENARIOS
            },
        }
    }
    for experiment in EXPERIMENTS:
        feature_columns = schema["experiments"][experiment]["feature_columns"]
        exp_payload: dict[str, Any] = {
            "name": schema["experiments"][experiment]["name"],
            "blocks": schema["experiments"][experiment].get("blocks", []),
            "feature_count": len(feature_columns),
            "feature_columns": list(feature_columns),
            "feature_file_template": f"models/f2/features_<scenario>_{experiment}.csv.gz",
            "scenarios": {},
        }
        for scenario in SCENARIOS:
            exp_payload["scenarios"][scenario] = {}
            for model_family in MODEL_FAMILIES:
                rec = selected_configs[(scenario, experiment, model_family)]
                art = artifact_info[(scenario, experiment, model_family)]
                preprocessing = preprocessing_description(model_family, experiment)
                exp_payload["scenarios"][scenario][model_family] = {
                    "target_column": SCENARIOS[scenario],
                    "model_family": model_family,
                    "experiment": experiment,
                    "selected_candidate_id": rec["candidate_id"],
                    "selected_params": rec["params"],
                    "selection_metric": rec["selection_metric"],
                    "selected_validation_poisson_deviance": rec[
                        "selected_validation_poisson_deviance"
                    ],
                    "validation_metrics_all_levels": rec[
                        "validation_metrics_all_levels"
                    ],
                    "selection_rationale": rec["selection_rationale"],
                    "selection_source": "f2_validation_selected",
                    "preprocessing": preprocessing,
                    "feature_columns": list(feature_columns),
                    "artifact": {
                        "path": art["path"],
                        "sha256": art["sha256"],
                        "format": "joblib",
                        "load_instruction": (
                            "joblib.load(path); predict DataFrame[feature_columns] for "
                            "poisson_glm (then clip at 0) or model.predict("
                            "numpy_array[feature_columns]) for hgb_poisson (then clip at 0)."
                        ),
                    },
                    "n_raw_predictions_clipped_validation": rec[
                        "n_raw_predictions_clipped_validation"
                    ],
                }
        experiments_payload[experiment] = exp_payload

    return {
        "phase": "F2.3a",
        "phase_name": "Training and validation-based model selection",
        "freeze_timestamp_utc": freeze_timestamp,
        "freeze_status": "FROZEN_BEFORE_TEST_EVALUATION",
        "freeze_methodology": (
            "All B/C/D candidates were fitted on the 2020-02-08..2023-12-31 "
            "training split (usable rows from 2020-03-07) and selected solely by "
            "lowest mean Poisson deviance on the 2024-01-01..2024-12-31 validation "
            "ward-day predictions. No 2025 test target values were loaded, parsed, "
            "predicted, or used. Exact deviance ties preserve pre-registered "
            "candidate order (first wins), matching F1. Experiment A is the saved "
            "F1 validation benchmark and was not retrained. These configurations "
            "are frozen for F2.3b test evaluation without modification."
        ),
        "selection_metric": "validation ward-day mean Poisson deviance",
        "tie_breaking": "pre-registered candidate order; replace current best only on strictly lower deviance",
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__,
        "random_seeds": {
            "shuffle": False,
            "hgb_random_state": RANDOM_STATE,
            "poisson_glm": "deterministic closed-form/IRLS objective; no random seed",
            "candidate_tie_breaking": "pre-registered candidate order (first wins)",
        },
        "random_state_hgb": RANDOM_STATE,
        "split_bounds": schema["split_bounds"],
        "split_row_ranges": {
            "train_all": {
                "start": "2020-02-08",
                "end": "2023-12-31",
                "rows_per_scenario_experiment": EXPECTED_ROWS["train"],
            },
            "train_usable": {
                "start": "2020-03-07",
                "end": "2023-12-31",
                "rows_per_scenario_experiment": EXPECTED_ROWS["train_usable"],
                "startup_rows_excluded": EXPECTED_ROWS["train_startup_excluded"],
            },
            "validation": {
                "start": "2024-01-01",
                "end": "2024-12-31",
                "rows_per_scenario_experiment": EXPECTED_ROWS["validation"],
            },
            "test_not_used_in_f2_3a": {
                "start": "2025-01-01",
                "end": "2025-06-19",
                "rows_excluded_before_target_parse_per_file": EXPECTED_ROWS["test"],
            },
        },
        "feature_schema_file": "models/f2/feature_schema.json",
        "feature_schema_sha256": f2_hashes["models/f2/feature_schema.json"],
        "experiments": experiments_payload,
        "fixed_config_sensitivity_configs": {
            "description": (
                "Secondary pre-registered fixed-configuration sensitivity using the "
                "configurations selected in F1; not used to alter selections."
            ),
            "poisson_glm": {
                "config_id": f"poisson_alpha_{FIXED_POISSON_ALPHA}",
                "alpha": FIXED_POISSON_ALPHA,
                "max_iter": 1000,
                "tol": 1e-6,
                "preprocessing": "same as corresponding B/C/D Poisson selected pipeline model structure",
            },
            "hgb_poisson": {
                "config_id": FIXED_HGB_CANDIDATE,
                "params": next(
                    {k: v for k, v in c.items() if k != "name"}
                    for c in HGB_CANDIDATES
                    if c["name"] == FIXED_HGB_CANDIDATE
                ),
                "preprocessing": "raw numeric features; F1 HGB settings",
            },
        },
        "data_hashes": {
            "f2_2_feature_dataset_sha256": {
                k: v for k, v in f2_hashes.items() if k.startswith("models/f2/features_")
            },
            "f2_2_metadata_sha256": {
                k: v
                for k, v in f2_hashes.items()
                if k
                in (
                    "models/f2/feature_schema.json",
                    "models/f2/feature_build_summary.json",
                )
            },
        },
        "input_integrity": {
            "feature_schema_sha256": f2_hashes["models/f2/feature_schema.json"],
            "f2_2_feature_dataset_sha256": {
                k: v for k, v in f2_hashes.items() if k.startswith("models/f2/features_")
            },
            "f1_artifact_sha256": f1_hashes,
            "f1_validation_metrics_source_sha256": sha256_file(F1_METRICS_PATH),
            "f1_model_config_source_sha256": sha256_file(F1_MODEL_CONFIG_PATH),
        },
    }


def run_training() -> dict[str, Any]:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    schema = verify_feature_schema_and_file_headers()

    f1_hashes_before = snapshot_regular_files(F1_MODELS_DIR)
    f2_hashes_before = snapshot_regular_files(F2_MODELS_DIR)
    if len(f1_hashes_before) != 13:
        raise AssertionError(f"Expected 13 F1 artifacts; found {len(f1_hashes_before)}")
    expected_f2_files = {
        "feature_build_summary.json",
        "feature_schema.json",
        *{
            f"features_{scenario}_{exp}.csv.gz"
            for scenario in SCENARIOS
            for exp in EXPERIMENTS
        },
    }
    if set(Path(k).name for k in f2_hashes_before) != expected_f2_files:
        raise AssertionError("Unexpected files directly under models/f2 before training.")
    f2_summary = json.loads(F2_SUMMARY_PATH.read_text())
    expected_f2_hashes = dict(f2_summary["generated_output_hashes"])
    expected_f2_hashes["models/f2/feature_build_summary.json"] = f2_hashes_before[
        "models/f2/feature_build_summary.json"
    ]
    if f2_hashes_before != expected_f2_hashes:
        raise AssertionError("F2.2 feature artifacts do not match recorded hashes before training.")
    if f1_hashes_before != f2_summary["f1_artifact_hashes"]:
        raise AssertionError("F1 artifacts do not match F2.2-recorded hashes before training.")

    SELECTION_DIR.mkdir(parents=True, exist_ok=True)
    SELECTED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    candidate_rows: list[dict[str, Any]] = []
    selected_metric_rows: list[dict[str, Any]] = []
    fixed_metric_rows: list[dict[str, Any]] = []
    selected_configs: dict[tuple[str, str, str], dict[str, Any]] = {}
    artifact_info: dict[tuple[str, str, str], dict[str, Any]] = {}
    fixed_configs_payload: dict[tuple[str, str, str], dict[str, Any]] = {}
    validation_target_frames: dict[str, pd.DataFrame] = {}
    row_counts_by_scenario: dict[str, Any] = {}
    load_info_by_scenario_experiment: dict[str, Any] = {}
    failed_candidates: list[dict[str, Any]] = []
    warnings_log: list[str] = []
    n_training_runs = 2 * len(EXPERIMENTS) * (
        len(POISSON_ALPHA_GRID) + len(HGB_CANDIDATES)
    )
    fit_seconds_total = 0.0

    for scenario in SCENARIOS:
        print(f"\n=== Phase F2.3a scenario: {scenario} ({SCENARIOS[scenario]}) ===")
        for experiment in EXPERIMENTS:
            feature_columns = list(schema["experiments"][experiment]["feature_columns"])
            path = F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
            loaded, load_info = load_f2_train_validation(
                path,
                feature_columns,
                expected_row_counts={
                    "train": EXPECTED_ROWS["train"],
                    "validation": EXPECTED_ROWS["validation"],
                    "test": EXPECTED_ROWS["test"],
                },
            )
            load_info_by_scenario_experiment[f"{scenario}/{experiment}"] = load_info
            train_all, train, validation = prepare_f2_modeling_frames(
                loaded, feature_columns
            )
            if len(train_all) != EXPECTED_ROWS["train"]:
                raise AssertionError("Train-all row count mismatch.")
            if len(train) != EXPECTED_ROWS["train_usable"]:
                raise AssertionError("Usable train row count mismatch.")
            if len(validation) != EXPECTED_ROWS["validation"]:
                raise AssertionError("Validation row count mismatch.")
            if len(train_all) - len(train) != EXPECTED_ROWS["train_startup_excluded"]:
                raise AssertionError("Train startup exclusion count mismatch.")
            if train["date"].min() != pd.Timestamp("2020-03-07"):
                raise AssertionError("Usable training start date changed from F1.")
            if train["date"].max() != SPLIT_BOUNDS["train"][1]:
                raise AssertionError("Training end date changed from F1.")
            if validation["date"].min() != SPLIT_BOUNDS["validation"][0]:
                raise AssertionError("Validation start date changed from F1.")
            if validation["date"].max() != SPLIT_BOUNDS["validation"][1]:
                raise AssertionError("Validation end date changed from F1.")
            for col in WEATHER_LOG1P_FEATURES:
                if col in feature_columns and (train[col] < 0).any():
                    raise ValueError(f"Negative values passed to log1p weather block: {col}")

            if scenario not in validation_target_frames:
                validation_target_frames[scenario] = validation[
                    ["date", "ward_no", "target"]
                ].copy()
            row_counts_by_scenario.setdefault(scenario, {})
            row_counts_by_scenario[scenario][experiment] = {
                "train_all_rows": int(len(train_all)),
                "train_usable_rows": int(len(train)),
                "train_startup_rows_excluded": int(len(train_all) - len(train)),
                "validation_rows": int(len(validation)),
                "test_rows_excluded_before_target_parse": int(
                    load_info["test_rows_excluded_before_target_parse"]
                ),
                "train_all_date_min": train_all["date"].min().strftime("%Y-%m-%d"),
                "train_all_date_max": train_all["date"].max().strftime("%Y-%m-%d"),
                "train_usable_date_min": train["date"].min().strftime("%Y-%m-%d"),
                "train_usable_date_max": train["date"].max().strftime("%Y-%m-%d"),
                "validation_date_min": validation["date"].min().strftime("%Y-%m-%d"),
                "validation_date_max": validation["date"].max().strftime("%Y-%m-%d"),
                "features_missing_in_train_usable": int(
                    train[feature_columns].isna().sum().sum()
                ),
                "features_missing_in_validation": int(
                    validation[feature_columns].isna().sum().sum()
                ),
                "test_target_values_loaded": False,
            }

            for model_family in MODEL_FAMILIES:
                print(f"  training {scenario}/{experiment}/{model_family} ...")
                result = train_and_select_candidates(
                    train,
                    validation,
                    feature_columns,
                    experiment,
                    model_family,
                    scenario,
                )
                candidate_rows.extend(result["candidate_rows"])
                fit_seconds_total += sum(
                    float(r["fit_seconds"])
                    for r in result["candidate_rows"]
                    if np.isfinite(float(r["fit_seconds"]))
                )
                for r in result["candidate_rows"]:
                    if int(r["fit_warning_count"]) > 0:
                        warnings_log.append(
                            f"{scenario}/{experiment}/{model_family}/{r['candidate_id']}: "
                            f"{r['fit_warnings']}"
                        )
                if result["failed_candidates"]:
                    failed_candidates.extend(
                        {
                            "scenario": r["scenario"],
                            "experiment": r["experiment"],
                            "model_family": r["model_family"],
                            "candidate_id": r["candidate_id"],
                            "error": r["error"],
                        }
                        for r in result["failed_candidates"]
                    )
                selected_record = result["selected_record"]
                selected_configs[(scenario, experiment, model_family)] = selected_record
                selected_model = result["selected_model"]
                artifact_path = (
                    SELECTED_MODELS_DIR
                    / f"{experiment}_{scenario}_{model_family}.joblib"
                )
                joblib.dump(selected_model, artifact_path)
                artifact_info[(scenario, experiment, model_family)] = {
                    "path": artifact_path.relative_to(ROOT).as_posix(),
                    "sha256": sha256_file(artifact_path),
                }
                for level in VALIDATION_LEVELS:
                    m = selected_record["validation_metrics_all_levels"][level]
                    metric_row = _validation_metric_row(
                        m, scenario, experiment, model_family, level
                    )
                    metric_row.update(
                        {
                            "selection_source": "f2_validation_selected",
                            "selected_candidate_id": selected_record["candidate_id"],
                        }
                    )
                    selected_metric_rows.append(metric_row)

                if result["fixed_metrics_all_levels"] is None:
                    raise AssertionError(
                        f"Fixed-config candidate missing for {scenario}/{experiment}/{model_family}"
                    )
                for level in VALIDATION_LEVELS:
                    m = result["fixed_metrics_all_levels"][level]
                    fixed_row = _validation_metric_row(
                        m, scenario, experiment, model_family, level
                    )
                    fixed_row.update(
                        {
                            "fixed_config_id": result["fixed_config_id"],
                            "fixed_config_params_json": json.dumps(
                                next(
                                    c["params"]
                                    for c in make_candidate_grid(model_family)
                                    if _is_fixed_config(model_family, c)
                                ),
                                sort_keys=True,
                            ),
                            "n_raw_predictions_clipped_validation": result[
                                "fixed_n_raw_predictions_clipped"
                            ],
                        }
                    )
                    fixed_metric_rows.append(fixed_row)
                fixed_configs_payload[(scenario, experiment, model_family)] = {
                    "fixed_config_id": result["fixed_config_id"],
                    "validation_metrics_all_levels": result["fixed_metrics_all_levels"],
                }
                print(
                    "    selected "
                    f"{selected_record['candidate_id']} "
                    f"val_dev={selected_record['selected_validation_poisson_deviance']:.6f}"
                )
            del loaded, train_all, train, validation

    print("\nRetrieving saved F1 validation reference for experiment A ...")
    a_metrics_df, a_configs = load_f1_reference_validation_metrics(
        validation_target_frames
    )
    a_metric_rows = a_metrics_df.to_dict(orient="records")
    for scenario in SCENARIOS:
        for model_family in MODEL_FAMILIES:
            a_configs[scenario][model_family][
                "saved_f1_validation_metrics_all_levels"
            ] = {
                r["validation_level"]: {
                    k: r[k]
                    for k in (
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
                    )
                }
                for r in a_metric_rows
                if r["scenario"] == scenario
                and r["model_family"] == model_family
            }
    all_selected_metric_rows = a_metric_rows + selected_metric_rows
    selected_metrics_df = pd.DataFrame(all_selected_metric_rows)

    # Lookup for deltas: saved F1 A metrics for validation levels.
    a_lookup: dict[tuple[str, str, str], dict[str, Any]] = {}
    for row in a_metric_rows:
        key = (row["scenario"], row["model_family"], row["validation_level"])
        a_lookup[key] = row

    comparison_rows = _attach_comparison_deltas(
        all_selected_metric_rows, a_lookup
    )
    comparison_df = pd.DataFrame(comparison_rows)
    fixed_rows = _fixed_csv_rows(
        fixed_metric_rows,
        a_lookup,
        {
            (s, e, m): selected_configs[(s, e, m)]
            for s in SCENARIOS
            for e in EXPERIMENTS
            for m in MODEL_FAMILIES
        },
    )
    fixed_df = pd.DataFrame(fixed_rows)
    candidate_df = pd.DataFrame(candidate_rows)

    candidate_path = REPORTS_DIR / "phase_f2_candidate_validation_metrics.csv"
    selected_metrics_path = REPORTS_DIR / "phase_f2_selected_model_metrics.csv"
    fixed_path = REPORTS_DIR / "phase_f2_fixed_config_sensitivity.csv"
    comparison_path = REPORTS_DIR / "phase_f2_experiment_comparison.csv"
    candidate_df.to_csv(candidate_path, index=False)
    selected_metrics_df.to_csv(selected_metrics_path, index=False)
    fixed_df.to_csv(fixed_path, index=False)
    comparison_df.to_csv(comparison_path, index=False)

    # Integrity checks after training and before final freeze metadata.
    f1_hashes_after = snapshot_regular_files(F1_MODELS_DIR)
    f2_hashes_after = snapshot_regular_files(F2_MODELS_DIR)
    if f1_hashes_after != f1_hashes_before:
        raise AssertionError("F1 artifacts changed during F2.3a training.")
    if f2_hashes_after != f2_hashes_before:
        raise AssertionError("F2.2 feature artifacts changed during F2.3a training.")

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    freeze_timestamp = finished_at
    git_branch = _git_value(["branch", "--show-current"])
    git_commit = _git_value(["rev-parse", "HEAD"])
    git_status_before = _git_value(["status", "--porcelain=v1"])

    f1_validation_source_hash = sha256_file(F1_METRICS_PATH)

    selected_payload = _selected_configs_payload(
        freeze_timestamp=freeze_timestamp,
        schema=schema,
        a_configs=a_configs,
        selected_configs=selected_configs,
        artifact_info=artifact_info,
        f1_hashes=f1_hashes_after,
        f2_hashes=f2_hashes_after,
    )

    metadata = {
        "phase": "F2.3a",
        "phase_name": "Training and validation-based model selection",
        "started_at_utc": started_at,
        "completed_at_utc": finished_at,
        "freeze_timestamp_utc": freeze_timestamp,
        "runtime_seconds": round(time.time() - t0, 3),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__,
        "git_branch": git_branch,
        "git_commit": git_commit,
        "git_status_porcelain_before_training": git_status_before,
        "random_state_hgb": RANDOM_STATE,
        "determinism": {
            "shuffle": False,
            "random_state_hgb": RANDOM_STATE,
            "tie_breaking": "pre-registered candidate order; strictly lower deviance replaces current best",
            "poisson_solver": "sklearn PoissonRegressor (newton-cholesky/lbfgs default as installed) with max_iter=1000, tol=1e-6",
        },
        "split": {
            "train": ["2020-02-08", "2023-12-31"],
            "train_usable_start": "2020-03-07",
            "validation": ["2024-01-01", "2024-12-31"],
            "test_not_used": ["2025-01-01", "2025-06-19"],
            "train_feature_warmup_excluded_rows": 5544,
            "shuffle": False,
            "test_used_for_training_or_selection": False,
        },
        "row_counts": row_counts_by_scenario,
        "rows_per_experiment_equal_per_scenario": True,
        "feature_schema_file": FEATURE_SCHEMA_PATH.relative_to(ROOT).as_posix(),
        "feature_schema_sha256": f2_hashes_after["models/f2/feature_schema.json"],
        "feature_schema_experiment_feature_columns": {
            exp: schema["experiments"][exp]["feature_columns"]
            for exp in ("A", "B", "C", "D")
        },
        "input_hashes": {
            "f1_artifacts": f1_hashes_after,
            "f2_2_feature_datasets_and_metadata": f2_hashes_after,
            "f1_validation_metrics_source": {
                "path": F1_METRICS_PATH.relative_to(ROOT).as_posix(),
                "sha256": f1_validation_source_hash,
            },
        },
        "integrity_checks": {
            "f1_artifacts_unchanged_during_f2_3a": f1_hashes_after == f1_hashes_before,
            "f2_2_feature_datasets_unchanged_during_f2_3a": f2_hashes_after
            == f2_hashes_before,
            "f1_hash_count": len(f1_hashes_after),
        },
        "test_data_isolation": {
            "test_targets_loaded": False,
            "test_features_loaded": False,
            "test_predictions_generated": False,
            "test_metrics_computed": False,
            "test_used_for_training_or_selection": False,
            "loader_method": (
                "Two-pass loader reads date/split metadata to locate split=='test' lines, "
                "then uses skiprows so test rows (including target values) are not parsed "
                "into the train/validation frame. prepare_f2_modeling_frames enforces date bounds."
            ),
            "test_rows_excluded_per_experiment_per_scenario": EXPECTED_ROWS["test"],
            "test_end_date_not_used": "2025-06-19",
            "test_start_date": "2025-01-01",
        },
        "candidate_grids": {
            "poisson_glm": {
                "implementation": "sklearn.linear_model.PoissonRegressor",
                "alpha_candidates": list(POISSON_ALPHA_GRID),
                "max_iter": 1000,
                "tol": 1e-6,
                "selection_metric": "validation ward-day mean Poisson deviance",
            },
            "hgb_poisson": {
                "implementation": "sklearn.ensemble.HistGradientBoostingRegressor",
                "loss": "poisson",
                "candidates": [{k: v for k, v in c.items()} for c in HGB_CANDIDATES],
                "early_stopping": False,
                "random_state": RANDOM_STATE,
                "selection_metric": "validation ward-day mean Poisson deviance",
            },
        },
        "fixed_configuration_sensitivity": {
            "poisson_alpha": FIXED_POISSON_ALPHA,
            "hgb_candidate": FIXED_HGB_CANDIDATE,
            "used_only_as_secondary_validation_comparison": True,
        },
        "n_candidates_per_scenario_experiment": {
            "poisson_glm": len(POISSON_ALPHA_GRID),
            "hgb_poisson": len(HGB_CANDIDATES),
        },
        "n_candidate_training_runs": n_training_runs,
        "n_candidate_training_runs_completed": int(
            candidate_df["status"].eq("ok").sum()
        ),
        "total_candidate_fit_seconds": round(fit_seconds_total, 3),
        "failed_candidates": failed_candidates,
        "fit_warnings": warnings_log,
    }

    summary = {
        "phase": "F2.3a",
        "phase_name": "Training and validation-based model selection",
        "freeze_timestamp_utc": freeze_timestamp,
        "selection_metric": "validation ward-day mean Poisson deviance",
        "test_evaluation_performed": False,
        "test_targets_loaded": False,
        "n_candidate_rows": int(len(candidate_df)),
        "n_successful_candidate_rows": int(candidate_df["status"].eq("ok").sum()),
        "n_failed_candidate_rows": int(candidate_df["status"].ne("ok").sum()),
        "n_selected_model_metric_rows": int(len(selected_metrics_df)),
        "n_selected_configurations_frozen": int(len(selected_configs)),
        "n_selected_model_artifacts": int(len(artifact_info)),
        "selected_artifacts": {
            f"{scenario}/{experiment}/{model}": artifact_info[
                (scenario, experiment, model)
            ]
            for scenario in SCENARIOS
            for experiment in EXPERIMENTS
            for model in MODEL_FAMILIES
        },
        "selected_configurations": {
            scenario: {
                experiment: {
                    model_family: {
                        "candidate_id": selected_configs[
                            (scenario, experiment, model_family)
                        ]["candidate_id"],
                        "params": selected_configs[
                            (scenario, experiment, model_family)
                        ]["params"],
                        "validation_ward_day": selected_configs[
                            (scenario, experiment, model_family)
                        ]["validation_metrics_all_levels"]["ward_day"],
                        "artifact": artifact_info[(scenario, experiment, model_family)],
                    }
                    for model_family in MODEL_FAMILIES
                }
                for experiment in EXPERIMENTS
            }
            for scenario in SCENARIOS
        },
        "experiment_A_reference": {
            "source": "saved F1 validation metrics and model config",
            "metrics_file": F1_METRICS_PATH.relative_to(ROOT).as_posix(),
            "model_config_file": F1_MODEL_CONFIG_PATH.relative_to(ROOT).as_posix(),
            "compatible_with_F2_validation_rows": True,
            "retrained": False,
            "selected_configs": a_configs,
        },
        "fixed_config_sensitivity": {
            "rows": int(len(fixed_df)),
            "poisson_glm": {"config_id": f"poisson_alpha_{FIXED_POISSON_ALPHA}", "alpha": FIXED_POISSON_ALPHA},
            "hgb_poisson": {"config_id": FIXED_HGB_CANDIDATE, "params": next(
                {k: v for k, v in c.items() if k != "name"}
                for c in HGB_CANDIDATES
                if c["name"] == FIXED_HGB_CANDIDATE
            )},
        },
        "outputs": {
            "selected_configs": "models/f2/selection/selected_configs.json",
            "training_metadata": "models/f2/selection/training_metadata.json",
            "model_selection_summary": "models/f2/selection/model_selection_summary.json",
            "selected_models_dir": "models/f2/selection/selected_models/",
            "candidate_validation_metrics": candidate_path.relative_to(ROOT).as_posix(),
            "selected_model_metrics": selected_metrics_path.relative_to(ROOT).as_posix(),
            "fixed_config_sensitivity": fixed_path.relative_to(ROOT).as_posix(),
            "experiment_comparison": comparison_path.relative_to(ROOT).as_posix(),
        },
        "failed_candidates": failed_candidates,
        "warnings": warnings_log,
    }

    write_json(SELECTION_DIR / "selected_configs.json", selected_payload)
    write_json(SELECTION_DIR / "training_metadata.json", metadata)
    write_json(SELECTION_DIR / "model_selection_summary.json", summary)
    print(f"\nWrote {SELECTION_DIR / 'selected_configs.json'}")
    print(f"Wrote {SELECTION_DIR / 'training_metadata.json'}")
    print(f"Wrote {SELECTION_DIR / 'model_selection_summary.json'}")
    print(f"Wrote {candidate_path}")
    print(f"Wrote {selected_metrics_path}")
    print(f"Wrote {fixed_path}")
    print(f"Wrote {comparison_path}")
    print(f"\nF1 artifacts unchanged: {metadata['integrity_checks']['f1_artifacts_unchanged_during_f2_3a']}")
    print(
        "F2.2 feature artifacts unchanged: "
        f"{metadata['integrity_checks']['f2_2_feature_datasets_unchanged_during_f2_3a']}"
    )
    print("2025 test targets loaded/evaluated: False")
    return summary


if __name__ == "__main__":
    run_training()
