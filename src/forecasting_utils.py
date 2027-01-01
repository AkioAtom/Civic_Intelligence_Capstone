"""Shared constants, feature engineering, and metrics for Phase F1 baselines.

This module deliberately uses only the complaint-count panel. OSM and weather
columns are never read here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "data" / "processed" / "panel_ward_day.csv.gz"
MODELS_DIR = ROOT / "models" / "baseline"
REPORTS_DIR = ROOT / "reports" / "forecasting"
FIGURES_DIR = REPORTS_DIR / "figures"

# Target scenarios
TARGET_PRIMARY = "complaint_count_alias_applied"
TARGET_SENSITIVITY = "complaint_count_alias_withheld"
SCENARIOS: dict[str, str] = {
    "alias_applied": TARGET_PRIMARY,
    "alias_withheld": TARGET_SENSITIVITY,
}

# Chronological split boundaries (inclusive)
TRAIN_START = "2020-02-08"
TRAIN_END = "2023-12-31"
VALIDATION_START = "2024-01-01"
VALIDATION_END = "2024-12-31"
TEST_START = "2025-01-01"
TEST_END = "2025-06-19"

SPLIT_BOUNDS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (pd.Timestamp(TRAIN_START), pd.Timestamp(TRAIN_END)),
    "validation": (pd.Timestamp(VALIDATION_START), pd.Timestamp(VALIDATION_END)),
    "test": (pd.Timestamp(TEST_START), pd.Timestamp(TEST_END)),
}

# Feature columns (exactly the F1 historical/calendar features requested).
FEATURE_COLUMNS: list[str] = [
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "roll_mean_7",
    "roll_mean_14",
    "roll_mean_28",
    "roll_max_7",
    "day_of_week",
    "month",
    "is_weekend",
]
HISTORY_FEATURES: list[str] = FEATURE_COLUMNS[:8]
CALENDAR_FEATURES: list[str] = FEATURE_COLUMNS[8:]
NUMERIC_MODEL_FEATURES: list[str] = HISTORY_FEATURES + ["is_weekend"]
CATEGORICAL_FEATURES: list[str] = ["day_of_week", "month"]

BASELINE_MODELS: list[str] = [
    "naive_lag1",
    "naive_lag7",
    "naive_mean28",
    "weekday_mean_train",
]
ML_MODELS: list[str] = ["poisson_glm", "hgb_poisson"]
ALL_MODELS: list[str] = BASELINE_MODELS + ML_MODELS
MODEL_DESCRIPTIONS: dict[str, str] = {
    "naive_lag1": "Previous-day naive baseline (lag 1)",
    "naive_lag7": "Previous-week same-day baseline (lag 7)",
    "naive_mean28": "Previous-28-day average baseline",
    "weekday_mean_train": "Historical weekday average from training data only",
    "poisson_glm": "Poisson GLM (scikit-learn PoissonRegressor, one-hot day-of-week/month)",
    "hgb_poisson": "HistGradientBoostingRegressor with Poisson loss",
}

# Columns that must never be used as features (from readiness review).
FORBIDDEN_FEATURE_COLUMNS: list[str] = [
    "complaint_count_alias_applied",
    "complaint_count_alias_withheld",
    "alias_applied",
    "provisional_alias",
    # weather columns (not used in Phase F1)
    "temperature_2m_mean_c",
    "temperature_2m_max_c",
    "temperature_2m_min_c",
    "relative_humidity_2m_mean_pct",
    "precipitation_sum_mm",
    "rain_sum_mm",
    "precipitation_hours",
    "wind_speed_10m_max_kmh",
    # static OSM columns (not used in Phase F1)
    "area_sqkm_gis",
    "pop_total",
    "pop_density_per_sqkm",
    "osm_road_density_km_per_sqkm",
    "osm_road_major_density_km_per_sqkm",
    "osm_amenity_density_per_sqkm",
    "osm_shop_density_per_sqkm",
    "osm_landuse_fraction",
    "osm_water_fraction",
]

# High-demand ward-day threshold chosen before modeling (counts >= 10).
HIGH_DEMAND_WARD_DAY_THRESHOLD: int = 10
# Poisson deviance protection for zero predictions on positive actuals.
DEVIANCE_EPS: float = 1e-6


def ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_panel(columns: list[str] | None = None) -> pd.DataFrame:
    """Load the processed panel (read-only) with date parsed."""
    usecols = None
    if columns is not None:
        needed = list(dict.fromkeys(["date", "ward_no"] + columns))
        usecols = needed
    panel = pd.read_csv(PANEL_PATH, usecols=usecols)
    panel["date"] = pd.to_datetime(panel["date"])
    panel["ward_no"] = panel["ward_no"].astype(int)
    return panel


def assign_split(dates: pd.Series | list | np.ndarray | pd.Timestamp | str) -> pd.Series:
    """Assign each date to train/validation/test; error on any date outside."""
    is_scalar = isinstance(dates, (str, pd.Timestamp))
    series = pd.Series([dates]) if is_scalar else pd.Series(dates)
    parsed = pd.to_datetime(series)
    out = np.full(len(parsed), "outside", dtype=object)
    for name, (start, end) in SPLIT_BOUNDS.items():
        mask = (parsed >= start) & (parsed <= end)
        out[mask.to_numpy()] = name
    if (out == "outside").any():
        bad = parsed[out == "outside"]
        raise ValueError(f"Dates outside defined splits: {bad.min()} .. {bad.max()}")
    result = pd.Series(out, index=series.index, dtype="object")
    return result


def validate_daily_panel(panel: pd.DataFrame, target: str | None = None) -> None:
    """Require one row per ward per calendar day over the panel's full range.

    Lags use row shifts, so a gap would silently mis-state a 'previous day'.
    """
    needed = ["date", "ward_no"] + ([target] if target else [])
    missing = [c for c in needed if c not in panel.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
    if panel.duplicated(["date", "ward_no"]).any():
        raise ValueError("Duplicate (date, ward_no) rows found.")
    dates = pd.to_datetime(panel["date"])
    if len(panel) == 0:
        raise ValueError("Empty panel.")
    global_start, global_end = dates.min(), dates.max()
    expected_days = (global_end - global_start).days + 1
    for ward_no, group in panel.groupby("ward_no"):
        wd = pd.to_datetime(group["date"]).sort_values()
        if len(wd) != expected_days:
            raise ValueError(
                f"Ward {ward_no} has {len(wd)} rows but panel spans {expected_days} days; "
                "lag features require a complete daily panel."
            )
        diffs = wd.diff().dropna()
        if not (diffs == pd.Timedelta(days=1)).all():
            raise ValueError(f"Ward {ward_no} has missing/irregular dates.")
    if panel.groupby("ward_no").size().nunique() != 1:
        raise ValueError("Wards do not all cover the same dates.")


def build_features(panel: pd.DataFrame, target_column: str) -> pd.DataFrame:
    """Build lag/rolling/calendar features within each ward using only the past.

    For prediction date t, every historical feature uses target values at
    dates strictly earlier than t:
      lag_k      = y[t-k]
      roll_mean_k= mean(y[t-k .. t-1])   (k values, including t-1)
      roll_max_7 = max(y[t-7 .. t-1])
    The first 28 observations per ward have NaN in at least one feature and are
    excluded from model fitting (never filled with zeros or future values).

    Parameters
    ----------
    panel : DataFrame with date, ward_no, and target_column.
    target_column : one target only. The other scenario's target is never read.

    Returns
    -------
    DataFrame with date, ward_no, target, and FEATURE_COLUMNS (sorted ward,date).
    """
    if target_column not in (TARGET_PRIMARY, TARGET_SENSITIVITY):
        raise ValueError(f"Unsupported target column: {target_column}")
    if target_column not in panel.columns:
        raise KeyError(f"Target column not present: {target_column}")
    validate_daily_panel(panel, target=target_column)
    work = panel[["date", "ward_no", target_column]].copy()
    work["date"] = pd.to_datetime(work["date"])

    parts: list[pd.DataFrame] = []
    for ward_no, group in work.groupby("ward_no", sort=True):
        group = group.sort_values("date").reset_index(drop=True)
        y = group[target_column].astype(float)
        shifted = y.shift(1)
        features = pd.DataFrame(
            {
                "date": group["date"],
                "ward_no": int(ward_no),
                "target": y,
                "lag_1": y.shift(1),
                "lag_7": y.shift(7),
                "lag_14": y.shift(14),
                "lag_28": y.shift(28),
                "roll_mean_7": shifted.rolling(7, min_periods=7).mean(),
                "roll_mean_14": shifted.rolling(14, min_periods=14).mean(),
                "roll_mean_28": shifted.rolling(28, min_periods=28).mean(),
                "roll_max_7": shifted.rolling(7, min_periods=7).max(),
            }
        )
        features["day_of_week"] = group["date"].dt.day_of_week.astype(int)
        features["month"] = group["date"].dt.month.astype(int)
        features["is_weekend"] = (features["day_of_week"] >= 5).astype(int)
        parts.append(features)
    out = pd.concat(parts, ignore_index=True)
    out = out[["date", "ward_no", "target"] + FEATURE_COLUMNS]
    out = out.sort_values(["ward_no", "date"]).reset_index(drop=True)
    # Defensive: no forbidden source column may leak into the feature frame.
    leaked = [c for c in out.columns if c in FORBIDDEN_FEATURE_COLUMNS and c not in ("target",)]
    if leaked:
        raise AssertionError(f"Forbidden columns in feature frame: {leaked}")
    return out


def add_split(features: pd.DataFrame) -> pd.DataFrame:
    out = features.copy()
    out["split"] = assign_split(out["date"]).to_numpy()
    return out


def save_features(features: pd.DataFrame, scenario: str) -> Path:
    ensure_dirs()
    path = MODELS_DIR / f"features_{scenario}.csv.gz"
    out = features.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, compression="gzip")
    return path


def load_features(scenario: str) -> pd.DataFrame:
    path = MODELS_DIR / f"features_{scenario}.csv.gz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run src/build_baseline_features.py first.")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(y))
    if denom == 0.0:
        return float("nan")  # undefined when there are no actual complaints
    return float(np.sum(np.abs(y - p)) / denom)


def poisson_deviance(y_true: np.ndarray, y_pred: np.ndarray, eps: float = DEVIANCE_EPS) -> float:
    """Mean Poisson deviance with prediction floor eps to keep zeros finite.

    For y=0 the contribution is 2*mu; for y>0 it is
    2*(y*log(y/mu) - (y - mu)). A zero prediction when y>0 therefore receives
    a very large (but finite) penalty instead of infinity.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.size == 0:
        return float("nan")
    mu = np.maximum(p, eps)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu) - (y - mu), mu)
    return float(2.0 * np.mean(term))


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_pred, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y.size == 0:
        return {
            "n_units": 0, "actual_sum": 0.0, "pred_sum": 0.0,
            "mean_actual": float("nan"), "mean_prediction": float("nan"),
            "MAE": float("nan"), "RMSE": float("nan"), "WAPE": float("nan"),
            "poisson_deviance": float("nan"), "bias_mean": float("nan"),
        }
    err = p - y
    return {
        "n_units": int(y.size),
        "actual_sum": float(np.sum(y)),
        "pred_sum": float(np.sum(p)),
        "mean_actual": float(np.mean(y)),
        "mean_prediction": float(np.mean(p)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "WAPE": wape(y, p),
        "poisson_deviance": poisson_deviance(y, p),
        "bias_mean": float(np.mean(err)),
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
