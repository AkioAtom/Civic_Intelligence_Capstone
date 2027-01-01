"""Phase F2.2: Build leakage-safe controlled feature datasets B, C, and D.

This module performs feature engineering and dataset construction only. It does
not fit scalers/preprocessors, train models, or evaluate models.

Experiments:
  A (existing F1 benchmark, not rewritten):
      11 historical/calendar features from models/baseline/.
  B (historical + OSM):
      F1 11 features + 33 static 2026 OSM snapshot features (join on ward_no).
  C (historical + lagged weather):
      F1 11 features + 9 prior-only weather features (join on date).
  D (historical + OSM + lagged weather):
      F1 11 features + 33 OSM features + 9 weather features.

Target-specific F1 histories are rebuilt independently for alias_applied and
alias_withheld and must match the saved F1 feature tables with maximum absolute
difference exactly zero. No F1 artifact is modified.

Outputs under models/f2/:
  features_alias_applied_B.csv.gz
  features_alias_applied_C.csv.gz
  features_alias_applied_D.csv.gz
  features_alias_withheld_B.csv.gz
  features_alias_withheld_C.csv.gz
  features_alias_withheld_D.csv.gz
  feature_schema.json
  feature_build_summary.json

Run:
  .venv/bin/python src/build_f2_features.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from forecasting_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    MODELS_DIR as F1_MODELS_DIR,
    ROOT,
    SCENARIOS,
    SPLIT_BOUNDS,
    TARGET_PRIMARY,
    TARGET_SENSITIVITY,
    add_split,
    build_features,
    load_features,
    load_panel,
    write_json,
)

F2_MODELS_DIR = ROOT / "models" / "f2"
OSM_PATH = ROOT / "data" / "processed" / "ward_osm_features.csv"
WEATHER_PATH = ROOT / "data" / "processed" / "weather_daily_representative.csv"

F1_FEATURE_COLUMNS: list[str] = list(FEATURE_COLUMNS)

# Exactly the 33 OSM features specified in the Phase F2.1 audit report.
OSM_FEATURE_COLUMNS: list[str] = [
    # Roads (6)
    "osm_road_length_km",
    "osm_road_length_major_km",
    "osm_road_length_local_km",
    "osm_road_length_pedestrian_km",
    "osm_road_density_km_per_sqkm",
    "osm_road_major_density_km_per_sqkm",
    # Landuse (7)
    "osm_landuse_area_km2",
    "osm_landuse_residential_km2",
    "osm_landuse_commercial_km2",
    "osm_landuse_industrial_km2",
    "osm_landuse_green_km2",
    "osm_landuse_count",
    "osm_landuse_fraction",
    # Amenity and shop (9)
    "osm_amenity_count",
    "osm_amenity_waste_count",
    "osm_amenity_health_count",
    "osm_amenity_education_count",
    "osm_amenity_food_count",
    "osm_amenity_public_count",
    "osm_amenity_density_per_sqkm",
    "osm_shop_count",
    "osm_shop_density_per_sqkm",
    # Leisure and natural green (4)
    "osm_leisure_count",
    "osm_leisure_green_count",
    "osm_leisure_green_area_km2",
    "osm_natural_green_area_km2",
    # Water/waterway (4)
    "osm_water_area_km2",
    "osm_waterway_length_km",
    "osm_water_feature_count",
    "osm_water_fraction",
    # Transport (3)
    "osm_transport_count",
    "osm_bus_stop_count",
    "osm_railway_count",
]

WEATHER_SOURCE_COLUMNS: list[str] = [
    "temperature_2m_mean_c",
    "temperature_2m_max_c",
    "temperature_2m_min_c",
    "relative_humidity_2m_mean_pct",
    "precipitation_sum_mm",
    "precipitation_hours",
    "wind_speed_10m_max_kmh",
]

WEATHER_FEATURE_COLUMNS: list[str] = [
    f"w_{col}_lag1" for col in WEATHER_SOURCE_COLUMNS
] + [
    "w_temperature_2m_mean_c_roll_mean_7",
    "w_precipitation_sum_mm_roll_mean_7",
]

EXPERIMENT_SPECS: dict[str, dict[str, Any]] = {
    "B": {
        "name": "historical_plus_osm",
        "blocks": ["F1_historical", "OSM_static"],
        "feature_columns": F1_FEATURE_COLUMNS + OSM_FEATURE_COLUMNS,
    },
    "C": {
        "name": "historical_plus_lagged_weather",
        "blocks": ["F1_historical", "weather_lagged"],
        "feature_columns": F1_FEATURE_COLUMNS + WEATHER_FEATURE_COLUMNS,
    },
    "D": {
        "name": "historical_plus_osm_plus_lagged_weather",
        "blocks": ["F1_historical", "OSM_static", "weather_lagged"],
        "feature_columns": F1_FEATURE_COLUMNS + OSM_FEATURE_COLUMNS + WEATHER_FEATURE_COLUMNS,
    },
}

# Never valid as F2 model features. The exact allow-list remains the primary guard.
F2_FORBIDDEN_FEATURE_COLUMNS: list[str] = [
    # Targets and complaint-derived ward aggregates
    TARGET_PRIMARY,
    TARGET_SENSITIVITY,
    "difference_alias_minus_withheld",
    *[f"complaints_{year}" for year in range(2020, 2026)],
    "complaint_share_alias_applied",
    "complaints_per_1000_pop_alias_applied",
    "complaints_per_1000_pop_alias_withheld",
    # Scenario/alias flags and identifiers
    "alias_applied",
    "provisional_alias",
    "ward_no",
    "kml_ward_name",
    "complaint_ward_label",
    "match_basis",
    "zone",
    "division",
    "subdivision",
    "assembly_constituency",
    "parliament_constituency",
    # Population and provenance fields
    "pop_ward_name_raw",
    "pop_total",
    "pop_male",
    "pop_female",
    "pop_sc",
    "pop_sc_male",
    "pop_sc_female",
    "pop_st",
    "pop_st_male",
    "pop_st_female",
    "pop_assembly_constituency",
    "pop_sex_sum_check",
    "pop_sc_components_check",
    "pop_st_components_check",
    "pop_density_per_sqkm",
    "sex_ratio_females_per_1000_males",
    "population_provenance_status",
    # GIS/boundary and OSM metadata/constants
    "area_sqkm_gis",
    "perimeter_km_gis",
    "centroid_lon",
    "centroid_lat",
    "osm_groups_processed",
    "osm_building_footprints_included",
    "osm_feature_extraction_complete",
    # Same-day/raw weather and weather metadata/duplicate columns
    *WEATHER_SOURCE_COLUMNS,
    "rain_sum_mm",
    "any_weather_missing",
    "missing_variables",
    "temperature_humidity_source",
    "precipitation_wind_source",
]

EXPECTED_ROWS = {
    "total": 387882,
    "train": 281754,
    "validation": 72468,
    "test": 33660,
    "train_usable": 276210,
    "train_startup_excluded": 5544,
}
EXPECTED_DAYS = {"train": 1423, "validation": 366, "test": 170}
EXPECTED_WARDS = 198
EXPECTED_DATES = 1959


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot_file_hashes(directory: Path) -> dict[str, str]:
    """Return relative POSIX path -> SHA-256 for all files under directory."""
    if not directory.exists():
        return {}
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in sorted(directory.glob("*"))
        if path.is_file()
    }


def _assert_no_forbidden_features(columns: list[str], label: str) -> None:
    columns_set = set(columns)
    forbidden = sorted(columns_set.intersection(F2_FORBIDDEN_FEATURE_COLUMNS))
    if forbidden:
        raise AssertionError(f"Forbidden feature columns in {label}: {forbidden}")
    if any(str(col).startswith("pop_") for col in columns):
        raise AssertionError(f"Population-derived column in {label}: {columns}")
    if len(columns) != len(columns_set):
        raise AssertionError(f"Duplicate feature columns in {label}")


def _assert_feature_columns_are_allowlisted(
    feature_columns: list[str], experiment: str
) -> None:
    expected = EXPERIMENT_SPECS[experiment]["feature_columns"]
    if list(feature_columns) != list(expected):
        raise AssertionError(
            f"Feature columns for experiment {experiment} do not match allow-list."
        )
    _assert_no_forbidden_features(feature_columns, f"experiment {experiment}")


def load_osm_features(path: Path = OSM_PATH) -> pd.DataFrame:
    """Load exactly the 33 allow-listed OSM features and the ward key."""
    osm = pd.read_csv(path, usecols=["ward_no"] + OSM_FEATURE_COLUMNS)
    osm["ward_no"] = osm["ward_no"].astype(int)
    if osm.duplicated(["ward_no"]).any():
        raise ValueError("Duplicate ward_no rows in ward_osm_features.csv.")
    if len(osm) != EXPECTED_WARDS or set(osm["ward_no"]) != set(range(1, EXPECTED_WARDS + 1)):
        raise ValueError("OSM table must contain wards 1..198 exactly once.")
    if osm[OSM_FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in OSM feature columns.")
    non_numeric = [
        col for col in OSM_FEATURE_COLUMNS if not pd.api.types.is_numeric_dtype(osm[col])
    ]
    if non_numeric:
        raise ValueError(f"Non-numeric OSM feature columns: {non_numeric}")
    if (osm[OSM_FEATURE_COLUMNS] < 0).any().any():
        raise ValueError("Negative values found in OSM feature columns.")
    _assert_no_forbidden_features(OSM_FEATURE_COLUMNS, "OSM block")
    return osm[["ward_no"] + OSM_FEATURE_COLUMNS].sort_values("ward_no").reset_index(drop=True)


def load_weather_source(path: Path = WEATHER_PATH) -> pd.DataFrame:
    """Load only date and the seven weather source variables."""
    weather = pd.read_csv(path, usecols=["date"] + WEATHER_SOURCE_COLUMNS)
    weather["date"] = pd.to_datetime(weather["date"])
    if weather.duplicated(["date"]).any():
        raise ValueError("Duplicate dates in weather_daily_representative.csv.")
    if weather[WEATHER_SOURCE_COLUMNS].isna().any().any():
        raise ValueError("Missing values found in weather source columns.")
    weather = weather.sort_values("date").reset_index(drop=True)
    expected_dates = pd.date_range(weather["date"].min(), weather["date"].max(), freq="D")
    if len(expected_dates) != len(weather) or not np.array_equal(
        weather["date"].to_numpy(), expected_dates.to_numpy()
    ):
        raise ValueError("Weather source is not a complete consecutive daily series.")
    if len(weather) != EXPECTED_DATES:
        raise ValueError(f"Expected {EXPECTED_DATES} weather dates, found {len(weather)}.")
    return weather[["date"] + WEATHER_SOURCE_COLUMNS]


def build_weather_features(weather: pd.DataFrame) -> pd.DataFrame:
    """Compute prior-only weather features on the unique daily series.

    For target date t:
      * all lag-1 columns use the value on date t-1;
      * rolling means use exactly t-7..t-1 (shift 1 before a 7-day window with
        min_periods=7).

    No weather value from date t or later is used. The returned frame has one
    row per date and is later joined to ward-days on date only.
    """
    required = ["date"] + WEATHER_SOURCE_COLUMNS
    missing = [col for col in required if col not in weather.columns]
    if missing:
        raise KeyError(f"Weather source missing required columns: {missing}")
    if weather.duplicated(["date"]).any():
        raise ValueError("Duplicate dates in weather source passed to build_weather_features.")
    if weather[WEATHER_SOURCE_COLUMNS].isna().any().any():
        raise ValueError("Missing weather source values.")
    source = weather[required].copy()
    source["date"] = pd.to_datetime(source["date"])
    source = source.sort_values("date").reset_index(drop=True)
    expected_dates = pd.date_range(source["date"].min(), source["date"].max(), freq="D")
    if len(expected_dates) != len(source) or not np.array_equal(
        source["date"].to_numpy(), expected_dates.to_numpy()
    ):
        raise ValueError("Weather source must cover consecutive daily dates.")

    out = pd.DataFrame({"date": source["date"]})
    for col in WEATHER_SOURCE_COLUMNS:
        out[f"w_{col}_lag1"] = source[col].shift(1)
    out["w_temperature_2m_mean_c_roll_mean_7"] = (
        source["temperature_2m_mean_c"].shift(1).rolling(7, min_periods=7).mean()
    )
    out["w_precipitation_sum_mm_roll_mean_7"] = (
        source["precipitation_sum_mm"].shift(1).rolling(7, min_periods=7).mean()
    )
    return out[["date"] + WEATHER_FEATURE_COLUMNS]


def join_osm_features(base: pd.DataFrame, osm: pd.DataFrame) -> pd.DataFrame:
    """Left-join static OSM features on ward_no with cardinality checks."""
    if osm.duplicated(["ward_no"]).any():
        raise ValueError("Duplicate ward_no in OSM table.")
    base_wards = set(base["ward_no"].astype(int).unique())
    osm_wards = set(osm["ward_no"].astype(int))
    if base_wards != osm_wards:
        raise ValueError("OSM wards do not exactly match panel wards.")
    merged = base.merge(
        osm[["ward_no"] + OSM_FEATURE_COLUMNS],
        on="ward_no",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(merged) != len(base):
        raise AssertionError("OSM join changed the number of ward-day rows.")
    if merged.duplicated(["date", "ward_no"]).any():
        raise AssertionError("OSM join created duplicate (date, ward_no) keys.")
    if merged[OSM_FEATURE_COLUMNS].isna().any().any():
        raise AssertionError("OSM join left missing values.")
    if not merged[["date", "ward_no"]].equals(base[["date", "ward_no"]]):
        raise AssertionError("OSM join changed row ordering/keys.")
    return merged


def join_weather_features(base: pd.DataFrame, weather_features: pd.DataFrame) -> pd.DataFrame:
    """Left-join daily prior-only weather features on date only."""
    if weather_features.duplicated(["date"]).any():
        raise ValueError("Duplicate dates in weather feature table.")
    base_dates = set(pd.to_datetime(base["date"]).unique())
    weather_dates = set(pd.to_datetime(weather_features["date"]).unique())
    if base_dates != weather_dates:
        raise ValueError("Weather dates do not exactly match panel dates.")
    merged = base.merge(
        weather_features[["date"] + WEATHER_FEATURE_COLUMNS],
        on="date",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if len(merged) != len(base):
        raise AssertionError("Weather join changed the number of ward-day rows.")
    if merged.duplicated(["date", "ward_no"]).any():
        raise AssertionError("Weather join created duplicate (date, ward_no) keys.")
    if not merged[["date", "ward_no"]].equals(base[["date", "ward_no"]]):
        raise AssertionError("Weather join changed row ordering/keys.")
    return merged


def verify_osm_static_block(table: pd.DataFrame, osm: pd.DataFrame) -> dict[str, Any]:
    """Verify OSM features are static per ward and exactly match the source."""
    source = osm[["ward_no"] + OSM_FEATURE_COLUMNS].sort_values("ward_no")
    unique_ward = (
        table[["ward_no"] + OSM_FEATURE_COLUMNS]
        .drop_duplicates(subset=["ward_no"])
        .sort_values("ward_no")
        .reset_index(drop=True)
    )
    if len(unique_ward) != EXPECTED_WARDS:
        raise AssertionError("OSM block does not cover all 198 wards.")
    if not np.array_equal(unique_ward["ward_no"].to_numpy(), source["ward_no"].to_numpy()):
        raise AssertionError("OSM ward keys differ from source.")
    for col in OSM_FEATURE_COLUMNS:
        a = unique_ward[col].to_numpy(dtype=float)
        b = source[col].to_numpy(dtype=float)
        if not np.array_equal(a, b):
            raise AssertionError(f"OSM values in F2 table do not match source for {col}.")
    max_unique_per_ward = (
        table.groupby("ward_no")[OSM_FEATURE_COLUMNS].nunique(dropna=False).to_numpy().max()
    )
    if int(max_unique_per_ward) != 1:
        raise AssertionError("OSM features are not constant within each ward.")
    return {
        "unique_wards": EXPECTED_WARDS,
        "rows_after_join": int(len(table)),
        "max_unique_osm_values_per_ward": int(max_unique_per_ward),
        "values_match_source": True,
    }


def verify_weather_block(
    table: pd.DataFrame, weather_features: pd.DataFrame
) -> dict[str, Any]:
    """Verify weather features are exact date-only matches and broadcast equally."""
    source = weather_features[["date"] + WEATHER_FEATURE_COLUMNS].sort_values("date")
    unique_dates = (
        table[["date"] + WEATHER_FEATURE_COLUMNS]
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )
    if len(unique_dates) != EXPECTED_DATES:
        raise AssertionError("Weather block does not cover all 1,959 dates.")
    if not np.array_equal(
        unique_dates["date"].to_numpy(), source["date"].to_numpy()
    ):
        raise AssertionError("Weather feature dates differ from source.")
    for col in WEATHER_FEATURE_COLUMNS:
        a = unique_dates[col].to_numpy(dtype=float)
        b = source[col].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"Weather NaN pattern differs from source for {col}.")
        mask = ~np.isnan(a)
        if not np.array_equal(a[mask], b[mask]):
            raise AssertionError(f"Weather values in F2 table do not match source for {col}.")
    max_unique_per_date = (
        table.groupby("date")[WEATHER_FEATURE_COLUMNS]
        .nunique(dropna=False)
        .to_numpy()
        .max()
    )
    if int(max_unique_per_date) != 1:
        raise AssertionError("Weather features are not identical across wards on each date.")
    complete_dates = unique_dates.loc[
        unique_dates[WEATHER_FEATURE_COLUMNS].notna().all(axis=1), "date"
    ]
    return {
        "unique_dates": EXPECTED_DATES,
        "rows_after_join": int(len(table)),
        "max_unique_weather_features_per_date": int(max_unique_per_date),
        "values_match_source": True,
        "first_complete_weather_feature_date": complete_dates.min().strftime("%Y-%m-%d"),
        "incomplete_weather_dates": int(
            (~unique_dates[WEATHER_FEATURE_COLUMNS].notna().all(axis=1)).sum()
        ),
    }


def verify_f1_base_equality(
    rebuilt: pd.DataFrame, scenario: str
) -> dict[str, Any]:
    """Compare rebuilt target-specific F1 block against saved F1 feature table."""
    saved = load_features(scenario)
    saved["date"] = pd.to_datetime(saved["date"])
    r = rebuilt.sort_values(["ward_no", "date"]).reset_index(drop=True)
    s = saved.sort_values(["ward_no", "date"]).reset_index(drop=True)
    if len(r) != len(s):
        raise AssertionError(f"Row count mismatch against saved F1 table for {scenario}.")
    for col in ("date", "ward_no", "split"):
        if not np.array_equal(r[col].to_numpy(), s[col].to_numpy()):
            raise AssertionError(f"Saved F1 {col} mismatch for {scenario}.")
    if not np.array_equal(r["target"].to_numpy(dtype=float), s["target"].to_numpy(dtype=float)):
        raise AssertionError(f"Saved F1 target mismatch for {scenario}.")

    max_abs_diff = 0.0
    for col in F1_FEATURE_COLUMNS:
        a = r[col].to_numpy(dtype=float)
        b = s[col].to_numpy(dtype=float)
        if not np.array_equal(np.isnan(a), np.isnan(b)):
            raise AssertionError(f"Saved F1 NaN pattern mismatch for {scenario}/{col}.")
        mask = ~np.isnan(a)
        if mask.any():
            diff = float(np.max(np.abs(a[mask] - b[mask])))
            max_abs_diff = max(max_abs_diff, diff)
            if diff != 0.0:
                raise AssertionError(
                    f"Saved F1 feature mismatch for {scenario}/{col}: max abs diff {diff}."
                )
    return {
        "scenario": scenario,
        "rows_compared": int(len(r)),
        "base_feature_columns": list(F1_FEATURE_COLUMNS),
        "max_abs_diff": max_abs_diff,
        "nan_pattern_equal": True,
        "target_and_split_equal": True,
        "matches_saved_f1_exactly": True,
    }


def validate_experiment_table(
    table: pd.DataFrame,
    scenario: str,
    experiment: str,
    feature_columns: list[str],
    osm: pd.DataFrame | None = None,
    weather_features: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Enforce schema, split boundaries, missingness and join invariants."""
    _assert_feature_columns_are_allowlisted(feature_columns, experiment)
    expected_columns = ["date", "ward_no", "target"] + feature_columns + ["split"]
    if list(table.columns) != expected_columns:
        raise AssertionError(
            f"Unexpected columns for {scenario}/{experiment}: {list(table.columns)}"
        )
    if len(table) != EXPECTED_ROWS["total"]:
        raise AssertionError(f"Expected {EXPECTED_ROWS['total']} rows; got {len(table)}.")
    if table.duplicated(["date", "ward_no"]).any():
        raise AssertionError(f"Duplicate (date, ward_no) keys in {scenario}/{experiment}.")
    if int(table["ward_no"].nunique()) != EXPECTED_WARDS:
        raise AssertionError(f"Unexpected ward count in {scenario}/{experiment}.")
    if table["date"].min() != SPLIT_BOUNDS["train"][0] or table["date"].max() != SPLIT_BOUNDS["test"][1]:
        raise AssertionError(f"Unexpected date coverage in {scenario}/{experiment}.")

    for split, (start, end) in SPLIT_BOUNDS.items():
        sub = table[table["split"] == split]
        if not sub["date"].between(start, end).all():
            raise AssertionError(f"{scenario}/{experiment}/{split} rows outside split bounds.")
        if len(sub) != EXPECTED_ROWS[split] or sub["date"].nunique() != EXPECTED_DAYS[split]:
            raise AssertionError(
                f"Unexpected row/day count for {scenario}/{experiment}/{split}: "
                f"{len(sub)} rows, {sub['date'].nunique()} days."
            )
        if (sub.groupby("date")["ward_no"].nunique() != EXPECTED_WARDS).any():
            raise AssertionError(f"Ward coverage incomplete in {scenario}/{experiment}/{split}.")
        if not sub["split"].eq(split).all():
            raise AssertionError(f"Mixed split labels in {scenario}/{experiment}/{split}.")

    train_all = table[table["split"] == "train"]
    train_f1_usable = train_all.dropna(subset=F1_FEATURE_COLUMNS)
    train_usable = train_all.dropna(subset=feature_columns)
    if len(train_f1_usable) != EXPECTED_ROWS["train_usable"]:
        raise AssertionError(
            f"Unexpected F1-usable train rows in {scenario}/{experiment}: {len(train_f1_usable)}."
        )
    if len(train_usable) != EXPECTED_ROWS["train_usable"]:
        raise AssertionError(
            f"Adding F2 features changed the usable training sample in "
            f"{scenario}/{experiment}: {len(train_usable)} vs {EXPECTED_ROWS['train_usable']}."
        )
    if len(train_all) - len(train_usable) != EXPECTED_ROWS["train_startup_excluded"]:
        raise AssertionError("Unexpected startup-row exclusion count.")
    if train_usable["date"].min() != pd.Timestamp("2020-03-07"):
        raise AssertionError("Train usable start date changed from F1.")
    if train_usable["date"].max() != SPLIT_BOUNDS["train"][1]:
        raise AssertionError("Train usable end date changed from F1.")
    if train_usable[feature_columns].isna().any().any():
        raise AssertionError("Missing feature values in usable training rows.")

    for split in ("validation", "test"):
        sub = table[table["split"] == split]
        if sub[feature_columns].isna().any().any():
            raise AssertionError(f"Missing feature values in {scenario}/{experiment}/{split}.")

    # Missingness in the F2 tables is allowed only in the retained F1 startup rows.
    startup_mask = table["ward_no"].notna() & table["date"].between(
        SPLIT_BOUNDS["train"][0], pd.Timestamp("2020-03-06")
    )
    if not startup_mask.equals(table["lag_28"].isna()):
        # lag_28 is NaN exactly in the first 28 days per ward.
        raise AssertionError("F1 startup-row mask no longer matches lag_28 missingness.")
    non_startup_missing = table.loc[~startup_mask, feature_columns].isna().any().any()
    if non_startup_missing:
        raise AssertionError("Missing F2 feature values found outside F1 startup rows.")

    join_info: dict[str, Any] = {}
    if experiment in ("B", "D"):
        if osm is None:
            raise ValueError("OSM table required to validate OSM block.")
        join_info["osm"] = verify_osm_static_block(table, osm)
    if experiment in ("C", "D"):
        if weather_features is None:
            raise ValueError("Weather feature table required to validate weather block.")
        join_info["weather"] = verify_weather_block(table, weather_features)
    return {
        "feature_count": len(feature_columns),
        "rows_total": int(len(table)),
        "rows_by_split": {
            split: int((table["split"] == split).sum())
            for split in ("train", "validation", "test")
        },
        "days_by_split": {
            split: int(table.loc[table["split"] == split, "date"].nunique())
            for split in ("train", "validation", "test")
        },
        "train_rows_with_complete_features": int(len(train_usable)),
        "train_rows_with_missing_features_excluded": int(len(train_all) - len(train_usable)),
        "train_modeling_date_min": train_usable["date"].min().strftime("%Y-%m-%d"),
        "train_modeling_date_max": train_usable["date"].max().strftime("%Y-%m-%d"),
        "missing_feature_values_in_usable_train": int(
            train_usable[feature_columns].isna().sum().sum()
        ),
        "missing_feature_values_in_validation": int(
            table.loc[table["split"] == "validation", feature_columns].isna().sum().sum()
        ),
        "missing_feature_values_in_test": int(
            table.loc[table["split"] == "test", feature_columns].isna().sum().sum()
        ),
        "missing_feature_values_outside_startup": 0,
        "join_verification": join_info,
    }


def prepare_f2_modeling_frames(
    features: pd.DataFrame, feature_columns: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return explicit train-only and validation-only frames; never test rows.

    Split labels are independently verified against the F1 chronological date
    bounds. A 2025 test row mislabeled as train/validation is rejected. The
    function is provided for the future F2 training phase and for split-guard
    tests; no model fitting happens here.
    """
    feature_columns = list(feature_columns)
    required = {"date", "ward_no", "split", "target"} | set(feature_columns)
    missing = sorted(required.difference(features.columns))
    if missing:
        raise KeyError(f"Feature frame missing required columns: {missing}")

    frame = features.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    for split_name, (start, end) in SPLIT_BOUNDS.items():
        in_range = frame["date"].between(start, end).to_numpy()
        labeled = frame["split"].eq(split_name).to_numpy()
        if not np.array_equal(in_range, labeled):
            bad = frame.loc[in_range != labeled, ["date", "split"]].head(5)
            raise ValueError(
                f"Split labels do not match permitted {split_name} date range "
                f"{start.date()}..{end.date()}; mismatched rows:\n{bad}"
            )

    columns = ["date", "ward_no", "target"] + feature_columns + ["split"]
    train_bounds = SPLIT_BOUNDS["train"]
    validation_bounds = SPLIT_BOUNDS["validation"]
    test_start = SPLIT_BOUNDS["test"][0]

    train_all = frame.loc[frame["split"].eq("train"), columns].copy()
    train = train_all.dropna(subset=feature_columns).copy()
    validation = frame.loc[frame["split"].eq("validation"), columns].copy()

    if train_all.empty or train.empty or validation.empty:
        raise AssertionError("Modeling frames must not be empty.")
    if not train_all["date"].between(*train_bounds).all():
        raise AssertionError("train_all contains dates outside train bounds.")
    if not train["date"].between(*train_bounds).all():
        raise AssertionError("train contains dates outside train bounds.")
    if not validation["date"].between(*validation_bounds).all():
        raise AssertionError("validation contains dates outside validation bounds.")
    if not train_all["split"].eq("train").all() or not train["split"].eq("train").all():
        raise AssertionError("Non-train rows in training frame.")
    if not validation["split"].eq("validation").all():
        raise AssertionError("Non-validation rows in validation frame.")
    if not train["date"].max() < validation["date"].min():
        raise AssertionError("Train/validation chronological order violated.")
    if not (train_all["date"] < test_start).all() or not (validation["date"] < test_start).all():
        raise AssertionError("Test-period dates leaked into modeling frames.")
    if validation[feature_columns].isna().any().any():
        raise AssertionError("Validation feature values contain missing entries.")
    if train[feature_columns].isna().any().any():
        raise AssertionError("Usable training feature values contain missing entries.")

    test_dates = set(frame.loc[frame["split"].eq("test"), "date"])
    for modeling_frame in (train_all, train, validation):
        if modeling_frame["date"].isin(test_dates).any():
            raise AssertionError("A test date is present in a modeling frame.")
    return train_all, train, validation


def save_experiment_features(
    table: pd.DataFrame, scenario: str, experiment: str
) -> Path:
    path = F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
    out = table.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.strftime("%Y-%m-%d")
    out.to_csv(path, index=False, compression="gzip")
    return path


def make_weather_feature_definitions() -> dict[str, str]:
    definitions: dict[str, str] = {}
    for col in WEATHER_SOURCE_COLUMNS:
        definitions[f"w_{col}_lag1"] = f"{col} on date t-1; joined on date only"
    definitions["w_temperature_2m_mean_c_roll_mean_7"] = (
        "mean of temperature_2m_mean_c over dates t-7..t-1; shift(1) then "
        "7-day rolling window with min_periods=7"
    )
    definitions["w_precipitation_sum_mm_roll_mean_7"] = (
        "mean of precipitation_sum_mm over dates t-7..t-1; shift(1) then "
        "7-day rolling window with min_periods=7"
    )
    return definitions


def build_all() -> dict[str, Any]:
    F2_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    f1_hashes_before = snapshot_file_hashes(F1_MODELS_DIR)
    if len(f1_hashes_before) != 13:
        raise AssertionError(
            f"Expected 13 saved F1 artifacts before build; found {len(f1_hashes_before)}."
        )

    osm = load_osm_features()
    weather_source = load_weather_source()
    weather_features = build_weather_features(weather_source)

    summary: dict[str, Any] = {
        "phase": "F2.2",
        "phase_name": "Leakage-safe F2 feature engineering and dataset construction",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "scope": "Feature engineering and dataset construction only; no scalers fitted, no models trained or evaluated.",
        "sources": {
            "panel": "data/processed/panel_ward_day.csv.gz",
            "osm": "data/processed/ward_osm_features.csv",
            "weather": "data/processed/weather_daily_representative.csv",
            "f1_reference_features": "models/baseline/features_<scenario>.csv.gz",
        },
        "split": {
            "train": ["2020-02-08", "2023-12-31"],
            "validation": ["2024-01-01", "2024-12-31"],
            "test": ["2025-01-01", "2025-06-19"],
            "shuffle": False,
        },
        "feature_columns": {
            "F1_historical": list(F1_FEATURE_COLUMNS),
            "OSM_static": list(OSM_FEATURE_COLUMNS),
            "weather_lagged": list(WEATHER_FEATURE_COLUMNS),
        },
        "feature_counts": {
            "A": len(F1_FEATURE_COLUMNS),
            "B": len(EXPERIMENT_SPECS["B"]["feature_columns"]),
            "C": len(EXPERIMENT_SPECS["C"]["feature_columns"]),
            "D": len(EXPERIMENT_SPECS["D"]["feature_columns"]),
        },
        "experiments": {
            "A": {
                "name": "historical_only_f1_benchmark",
                "feature_count": len(F1_FEATURE_COLUMNS),
                "feature_columns": list(F1_FEATURE_COLUMNS),
                "output": "existing models/baseline/features_<scenario>.csv.gz",
                "new_output_created": False,
            },
            **{
                exp: {
                    "name": spec["name"],
                    "blocks": list(spec["blocks"]),
                    "feature_count": len(spec["feature_columns"]),
                    "feature_columns": list(spec["feature_columns"]),
                    "output_template": f"models/f2/features_<scenario>_{exp}.csv.gz",
                    "new_output_created": True,
                }
                for exp, spec in EXPERIMENT_SPECS.items()
            },
        },
        "weather_source_columns": list(WEATHER_SOURCE_COLUMNS),
        "weather_feature_definitions": make_weather_feature_definitions(),
        "forbidden_features_never_used": list(F2_FORBIDDEN_FEATURE_COLUMNS),
        "row_counts_expected": dict(EXPECTED_ROWS),
        "f1_base_equality": {},
        "scenarios": {},
        "join_verification": {
            "osm": {
                "source": "data/processed/ward_osm_features.csv",
                "join_key": "ward_no",
                "cardinality": "many ward-days to one ward",
                "wards": int(len(osm)),
                "rows_before_join": EXPECTED_ROWS["total"],
                "rows_after_join": EXPECTED_ROWS["total"],
                "unique_wards": int(osm["ward_no"].nunique()),
                "validated": True,
            },
            "weather": {
                "source": "data/processed/weather_daily_representative.csv",
                "join_key": "date",
                "cardinality": "many ward-days to one date",
                "unique_dates": int(weather_features["date"].nunique()),
                "rows_before_join": EXPECTED_ROWS["total"],
                "rows_after_join": EXPECTED_ROWS["total"],
                "validated": True,
            },
        },
        "weather_timing_verification": {
            "computed_on_unique_daily_series_before_broadcast": True,
            "lag1_definition": "source variable on date t-1",
            "rolling_mean_definition": "mean over dates t-7..t-1 after shift(1), min_periods=7",
            "same_day_or_future_weather_used": False,
            "all_wards_identical_weather_per_date": True,
            "first_complete_weather_feature_date": weather_features.loc[
                weather_features[WEATHER_FEATURE_COLUMNS].notna().all(axis=1), "date"
            ].min().strftime("%Y-%m-%d"),
            "incomplete_weather_dates": int(
                (~weather_features[WEATHER_FEATURE_COLUMNS].notna().all(axis=1)).sum()
            ),
        },
        "checks": {},
        "warnings": [
            "OSM is a present-day snapshot retrieved 2026-12-31, after the 2020-2025 study period; it is not historical geography.",
            "Weather is one representative study-area series repeated across all wards; it is not ward-specific and represents historical reanalysis, not forecast weather.",
            "Weather source values from 2020-02-08 through 2020-02-14 are incomplete by construction (lag/7-day warm-up); these dates are already inside the retained F1 28-day startup exclusion and never enter model training.",
            "Population, complaint-derived aggregates, alias flags, identifiers, metadata, same-day weather, and rain_sum_mm are excluded from all F2 feature sets.",
        ],
    }

    for scenario, target in SCENARIOS.items():
        print(f"\n=== Building F2 feature datasets: {scenario} ({target}) ===")
        # Independently read only this scenario's target from the panel.
        panel = load_panel(columns=[target])
        base = add_split(build_features(panel, target))
        base = base.sort_values(["ward_no", "date"]).reset_index(drop=True)
        f1_check = verify_f1_base_equality(base, scenario)
        summary["f1_base_equality"][scenario] = f1_check
        print(
            f"[{scenario}] F1 base features match saved F1 exactly: "
            f"rows={f1_check['rows_compared']:,} max_abs_diff={f1_check['max_abs_diff']}"
        )

        scenario_info: dict[str, Any] = {
            "target_column": target,
            "target_sum_by_split": {
                split: float(base.loc[base["split"] == split, "target"].sum())
                for split in ("train", "validation", "test")
            },
            "experiments": {},
        }
        for experiment in ("B", "C", "D"):
            spec = EXPERIMENT_SPECS[experiment]
            feature_columns = list(spec["feature_columns"])
            table = base.copy()
            if experiment in ("B", "D"):
                table = join_osm_features(table, osm)
            if experiment in ("C", "D"):
                table = join_weather_features(table, weather_features)
            table = table[["date", "ward_no", "target"] + feature_columns + ["split"]]
            table = table.sort_values(["ward_no", "date"]).reset_index(drop=True)
            info = validate_experiment_table(
                table,
                scenario=scenario,
                experiment=experiment,
                feature_columns=feature_columns,
                osm=osm if experiment in ("B", "D") else None,
                weather_features=weather_features if experiment in ("C", "D") else None,
            )
            path = save_experiment_features(table, scenario, experiment)
            info["feature_file"] = path.relative_to(ROOT).as_posix()
            info["feature_columns"] = feature_columns
            scenario_info["experiments"][experiment] = info
            print(
                f"[{scenario}/{experiment}] features={len(feature_columns)} "
                f"rows={len(table):,} usable_train={info['train_rows_with_complete_features']:,} -> {path}"
            )
            del table
        summary["scenarios"][scenario] = scenario_info

    # Write schema before summary so summary can include output hashes.
    schema = {
        "phase": "F2.2",
        "phase_name": "Leakage-safe F2 feature engineering and dataset construction",
        "experiments": {
            "A": {
                "name": "historical_only_f1_benchmark",
                "reused_existing_f1_artifacts": True,
                "feature_count": len(F1_FEATURE_COLUMNS),
                "feature_columns": list(F1_FEATURE_COLUMNS),
                "file_template": "models/baseline/features_<scenario>.csv.gz",
            },
            **{
                exp: {
                    "name": spec["name"],
                    "blocks": list(spec["blocks"]),
                    "feature_count": len(spec["feature_columns"]),
                    "feature_columns": list(spec["feature_columns"]),
                    "file_template": f"models/f2/features_<scenario>_{exp}.csv.gz",
                }
                for exp, spec in EXPERIMENT_SPECS.items()
            },
        },
        "f1_base_features": list(F1_FEATURE_COLUMNS),
        "history_features": list(HISTORY_FEATURES),
        "categorical_model_features": list(CATEGORICAL_FEATURES),
        "osm_features": list(OSM_FEATURE_COLUMNS),
        "weather_source_features": list(WEATHER_SOURCE_COLUMNS),
        "weather_features": list(WEATHER_FEATURE_COLUMNS),
        "weather_feature_definitions": make_weather_feature_definitions(),
        "join_keys": {"osm": "ward_no", "weather": "date"},
        "targets": {
            "alias_applied": TARGET_PRIMARY,
            "alias_withheld": TARGET_SENSITIVITY,
        },
        "forbidden_features_never_used": list(F2_FORBIDDEN_FEATURE_COLUMNS),
        "output_columns": {
            "metadata": ["date", "ward_no", "target"],
            "features": "<experiment feature_columns in listed order>",
            "split": ["split"],
        },
        "split_bounds": {
            split: [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]
            for split, (start, end) in SPLIT_BOUNDS.items()
        },
        "not_used": [
            "complaint-derived aggregates",
            "other alias scenario target",
            "alias_applied / provisional_alias flags",
            "population fields",
            "OSM identifiers and metadata",
            "same-day weather",
            "rain_sum_mm duplicate",
            "weather metadata columns",
        ],
    }
    schema_path = F2_MODELS_DIR / "feature_schema.json"
    write_json(schema_path, schema)

    f1_hashes_after = snapshot_file_hashes(F1_MODELS_DIR)
    summary["f1_artifact_hashes"] = f1_hashes_after
    summary["f1_artifacts_unchanged"] = f1_hashes_before == f1_hashes_after
    if not summary["f1_artifacts_unchanged"]:
        raise AssertionError("Saved F1 artifacts changed during F2 feature build.")

    output_paths = [
        F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
        for scenario in SCENARIOS
        for experiment in ("B", "C", "D")
    ] + [schema_path]
    summary["generated_output_hashes"] = {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in sorted(output_paths)
    }
    summary["checks"] = {
        "f1_base_features_match_saved_f1_exactly": all(
            v["matches_saved_f1_exactly"] and v["max_abs_diff"] == 0.0
            for v in summary["f1_base_equality"].values()
        ),
        "f1_artifacts_unchanged": True,
        "experiment_feature_counts_11_44_20_53": summary["feature_counts"]
        == {"A": 11, "B": 44, "C": 20, "D": 53},
        "no_missing_features_in_modeling_rows": all(
            exp_info["missing_feature_values_in_usable_train"] == 0
            and exp_info["missing_feature_values_in_validation"] == 0
            and exp_info["missing_feature_values_in_test"] == 0
            for scenario_info in summary["scenarios"].values()
            for exp_info in scenario_info["experiments"].values()
        ),
        "no_duplicate_date_ward_keys": True,
        "startup_rows_preserved": True,
        "no_same_day_or_future_weather_used": True,
        "osm_join_cardinality_and_static_values_validated": True,
        "weather_join_cardinality_and_broadcast_validated": True,
        "no_scalers_or_preprocessors_fitted": True,
        "no_models_trained_or_evaluated": True,
    }
    if not all(summary["checks"].values()):
        raise AssertionError(f"One or more F2 build checks failed: {summary['checks']}")

    summary_path = F2_MODELS_DIR / "feature_build_summary.json"
    write_json(summary_path, summary)
    print(f"\nWrote {schema_path}")
    print(f"Wrote {summary_path}")
    print("F1 artifacts unchanged:", summary["f1_artifacts_unchanged"])
    return summary


if __name__ == "__main__":
    build_all()
