"""Phase F2.2 tests: leakage-safe controlled feature datasets B, C, D."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from build_f2_features import (
    build_weather_features,
    prepare_f2_modeling_frames,
)
from forecasting_utils import (
    FEATURE_COLUMNS,
    SCENARIOS,
    SPLIT_BOUNDS,
    TARGET_PRIMARY,
    TARGET_SENSITIVITY,
    load_features,
)

ROOT = Path(__file__).resolve().parents[1]
F1_MODELS = ROOT / "models" / "baseline"
F2_MODELS = ROOT / "models" / "f2"
OSM_SOURCE = ROOT / "data" / "processed" / "ward_osm_features.csv"
WEATHER_SOURCE = ROOT / "data" / "processed" / "weather_daily_representative.csv"
PANEL_PATH = ROOT / "data" / "processed" / "panel_ward_day.csv.gz"

EXPECTED_F1_FEATURES = list(FEATURE_COLUMNS)

# Independent allow-list copied from the F2.1 audit report.
EXPECTED_OSM_FEATURES = [
    "osm_road_length_km",
    "osm_road_length_major_km",
    "osm_road_length_local_km",
    "osm_road_length_pedestrian_km",
    "osm_road_density_km_per_sqkm",
    "osm_road_major_density_km_per_sqkm",
    "osm_landuse_area_km2",
    "osm_landuse_residential_km2",
    "osm_landuse_commercial_km2",
    "osm_landuse_industrial_km2",
    "osm_landuse_green_km2",
    "osm_landuse_count",
    "osm_landuse_fraction",
    "osm_amenity_count",
    "osm_amenity_waste_count",
    "osm_amenity_health_count",
    "osm_amenity_education_count",
    "osm_amenity_food_count",
    "osm_amenity_public_count",
    "osm_amenity_density_per_sqkm",
    "osm_shop_count",
    "osm_shop_density_per_sqkm",
    "osm_leisure_count",
    "osm_leisure_green_count",
    "osm_leisure_green_area_km2",
    "osm_natural_green_area_km2",
    "osm_water_area_km2",
    "osm_waterway_length_km",
    "osm_water_feature_count",
    "osm_water_fraction",
    "osm_transport_count",
    "osm_bus_stop_count",
    "osm_railway_count",
]

WEATHER_SOURCE_COLUMNS = [
    "temperature_2m_mean_c",
    "temperature_2m_max_c",
    "temperature_2m_min_c",
    "relative_humidity_2m_mean_pct",
    "precipitation_sum_mm",
    "precipitation_hours",
    "wind_speed_10m_max_kmh",
]

EXPECTED_WEATHER_FEATURES = [
    f"w_{col}_lag1" for col in WEATHER_SOURCE_COLUMNS
] + [
    "w_temperature_2m_mean_c_roll_mean_7",
    "w_precipitation_sum_mm_roll_mean_7",
]

EXPECTED_EXPERIMENT_FEATURES = {
    "B": EXPECTED_F1_FEATURES + EXPECTED_OSM_FEATURES,
    "C": EXPECTED_F1_FEATURES + EXPECTED_WEATHER_FEATURES,
    "D": EXPECTED_F1_FEATURES + EXPECTED_OSM_FEATURES + EXPECTED_WEATHER_FEATURES,
}
EXPECTED_FEATURE_COUNTS = {"A": 11, "B": 44, "C": 20, "D": 53}

EXPECTED_F2_FILES = {
    "features_alias_applied_B.csv.gz",
    "features_alias_applied_C.csv.gz",
    "features_alias_applied_D.csv.gz",
    "features_alias_withheld_B.csv.gz",
    "features_alias_withheld_C.csv.gz",
    "features_alias_withheld_D.csv.gz",
    "feature_schema.json",
    "feature_build_summary.json",
}

EXPECTED_F1_HASHES = {
    "features_alias_applied.csv.gz": "7474d36f11db79ccb5c26674eb271dc846b0ce2c6d3050e3d978d2d7d4702c40",
    "features_alias_withheld.csv.gz": "cf65e70d65a4e86ad71ccbce22e726023a1f1f05f986ba7b103cdd9c65ae58e6",
    "feature_schema.json": "0e29cb808f39f7820675a5d765c629a3343b7abcd267828e3024d7c276e84b34",
    "feature_summary.json": "bc0d776a629492c20db21c6eeee4c0b9c593541d9b876b929a65841d00c4707a",
    "hgb_alias_applied.joblib": "10b0fab24d3ed47aacd3e985d0856ed88e789efb75a4fc8ee7154263e84a7e05",
    "hgb_alias_withheld.joblib": "6b0b3fab60a7577e1994e61bf3735d92f3d46b9c89e3ff34b325a0de9a61f332",
    "model_config.json": "641731ae19e76db82bf1e918f3d7db693b6818d12dae19fa74e6aae326e158f2",
    "poisson_alias_applied.joblib": "6909ddd9b7949e37e17d0aa43cf18f8d1a01e962c8d8be755373afd248d7d74c",
    "poisson_alias_withheld.joblib": "5dc97f4194ee921c9dced8bb090909c735e74dc27327d045cb45c90ee3c2e9e3",
    "predictions_alias_applied.csv.gz": "0f796e5d335b0d45ac4b766fb4787da2d56abc5a05d66694e10a52313e3ef461",
    "predictions_alias_withheld.csv.gz": "a221e0274e565582ca6abe22c625419eb952f41fd565d389fdfb3356fae34c8b",
    "weekday_averages_alias_applied.csv": "d379f77e75d73e8347e345a6922d6c9431db1ddb0bf28cb131959dcaa1abbf77",
    "weekday_averages_alias_withheld.csv": "13b8e11ee57ef7e261c12f18adf346fd7e571631ee01975b2ee44eb9fb55f4cb",
}

EXPECTED_ROWS_BY_SPLIT = {"train": 281754, "validation": 72468, "test": 33660}
EXPECTED_DAYS_BY_SPLIT = {"train": 1423, "validation": 366, "test": 170}


def _f2_path(scenario: str, experiment: str) -> Path:
    return F2_MODELS / f"features_{scenario}_{experiment}.csv.gz"


def _read_f2(scenario: str, experiment: str, usecols: list[str] | None = None) -> pd.DataFrame:
    return pd.read_csv(_f2_path(scenario, experiment), usecols=usecols)


def _header(scenario: str, experiment: str) -> list[str]:
    return pd.read_csv(_f2_path(scenario, experiment), nrows=0).columns.tolist()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _assert_series_equal_with_nans(a, b, atol: float = 0.0, label: str = "") -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert np.array_equal(np.isnan(a), np.isnan(b)), f"NaN pattern differs: {label}"
    mask = ~np.isnan(a)
    if not mask.any():
        return 0.0
    max_diff = float(np.max(np.abs(a[mask] - b[mask])))
    if atol == 0.0:
        assert np.array_equal(a[mask], b[mask]), f"Values differ exactly: {label}"
    else:
        assert np.allclose(a[mask], b[mask], rtol=0, atol=atol), f"Values differ: {label}"
    return max_diff


# ---------------------------------------------------------------------------
# Schema, allow-lists, counts
# ---------------------------------------------------------------------------
def test_experiment_schema_allowlists_and_feature_counts():
    schema = json.loads((F2_MODELS / "feature_schema.json").read_text())
    summary = json.loads((F2_MODELS / "feature_build_summary.json").read_text())

    assert set(p.name for p in F2_MODELS.iterdir() if p.is_file()) == EXPECTED_F2_FILES
    assert EXPECTED_FEATURE_COUNTS == {"A": 11, "B": 44, "C": 20, "D": 53}
    assert len(EXPECTED_OSM_FEATURES) == 33
    assert len(EXPECTED_WEATHER_FEATURES) == 9

    assert schema["f1_base_features"] == EXPECTED_F1_FEATURES
    assert schema["osm_features"] == EXPECTED_OSM_FEATURES
    assert schema["weather_features"] == EXPECTED_WEATHER_FEATURES
    assert schema["experiments"]["A"]["feature_columns"] == EXPECTED_F1_FEATURES
    assert schema["experiments"]["A"]["feature_count"] == 11
    assert schema["experiments"]["A"]["reused_existing_f1_artifacts"] is True
    assert schema["join_keys"] == {"osm": "ward_no", "weather": "date"}
    assert schema["targets"] == {
        "alias_applied": TARGET_PRIMARY,
        "alias_withheld": TARGET_SENSITIVITY,
    }
    assert summary["feature_counts"] == EXPECTED_FEATURE_COUNTS
    assert summary["experiments"]["A"]["new_output_created"] is False
    assert not (F2_MODELS / "features_alias_applied_A.csv.gz").exists()
    assert not (F2_MODELS / "features_alias_withheld_A.csv.gz").exists()

    forbidden = set(summary["forbidden_features_never_used"]) | {
        TARGET_PRIMARY,
        TARGET_SENSITIVITY,
        "alias_applied",
        "provisional_alias",
        "rain_sum_mm",
        "pop_total",
        "pop_density_per_sqkm",
        "osm_groups_processed",
        "osm_building_footprints_included",
        "osm_feature_extraction_complete",
        *WEATHER_SOURCE_COLUMNS,
    }

    for scenario in SCENARIOS:
        for experiment in ("B", "C", "D"):
            expected_features = EXPECTED_EXPERIMENT_FEATURES[experiment]
            assert len(expected_features) == EXPECTED_FEATURE_COUNTS[experiment]
            assert schema["experiments"][experiment]["feature_columns"] == expected_features
            assert schema["experiments"][experiment]["feature_count"] == len(expected_features)
            assert summary["experiments"][experiment]["feature_columns"] == expected_features

            expected_header = (
                ["date", "ward_no", "target"] + expected_features + ["split"]
            )
            assert _header(scenario, experiment) == expected_header
            assert not forbidden.intersection(expected_features)
            assert expected_header.count("date") == 1
            assert expected_header.count("ward_no") == 1

            exp_summary = summary["scenarios"][scenario]["experiments"][experiment]
            assert exp_summary["feature_count"] == len(expected_features)
            assert exp_summary["feature_columns"] == expected_features

            if experiment in ("B", "D"):
                assert all(col.startswith("osm_") for col in EXPECTED_OSM_FEATURES)
            if experiment in ("C", "D"):
                assert all(col.startswith("w_") for col in EXPECTED_WEATHER_FEATURES)
                assert not any(col in WEATHER_SOURCE_COLUMNS for col in expected_header)


# ---------------------------------------------------------------------------
# F1 base feature equality
# ---------------------------------------------------------------------------
def test_f1_base_features_match_saved_f1_exactly():
    summary = json.loads((F2_MODELS / "feature_build_summary.json").read_text())
    for scenario in SCENARIOS:
        saved = load_features(scenario).sort_values(["ward_no", "date"]).reset_index(drop=True)
        assert summary["f1_base_equality"][scenario]["rows_compared"] == 387882
        assert summary["f1_base_equality"][scenario]["max_abs_diff"] == 0.0
        assert summary["f1_base_equality"][scenario]["matches_saved_f1_exactly"] is True

        for experiment in ("B", "C", "D"):
            cols = ["date", "ward_no", "target", "split"] + EXPECTED_F1_FEATURES
            f2 = _read_f2(scenario, experiment, usecols=cols)
            f2["date"] = pd.to_datetime(f2["date"])
            f2 = f2.sort_values(["ward_no", "date"]).reset_index(drop=True)
            assert len(f2) == len(saved) == 387882
            assert np.array_equal(f2["date"].to_numpy(), saved["date"].to_numpy())
            assert np.array_equal(f2["ward_no"].to_numpy(), saved["ward_no"].to_numpy())
            assert np.array_equal(f2["split"].to_numpy(), saved["split"].to_numpy())
            assert np.array_equal(f2["target"].to_numpy(float), saved["target"].to_numpy(float))

            max_diff = 0.0
            for col in EXPECTED_F1_FEATURES:
                diff = _assert_series_equal_with_nans(
                    f2[col], saved[col], atol=0.0, label=f"{scenario}/{experiment}/{col}"
                )
                max_diff = max(max_diff, diff)
            assert max_diff == 0.0, (scenario, experiment, max_diff)


# ---------------------------------------------------------------------------
# OSM join / static consistency
# ---------------------------------------------------------------------------
def test_osm_join_cardinality_and_static_consistency():
    source = pd.read_csv(OSM_SOURCE, usecols=["ward_no"] + EXPECTED_OSM_FEATURES)
    source["ward_no"] = source["ward_no"].astype(int)
    source = source.sort_values("ward_no").reset_index(drop=True)
    assert len(source) == 198
    assert source["ward_no"].nunique() == 198
    assert set(source["ward_no"]) == set(range(1, 199))
    assert not source[EXPECTED_OSM_FEATURES].isna().any().any()

    for scenario in SCENARIOS:
        for experiment in ("B", "D"):
            cols = ["date", "ward_no"] + EXPECTED_OSM_FEATURES
            table = _read_f2(scenario, experiment, usecols=cols)
            assert len(table) == 387882
            assert not table.duplicated(["date", "ward_no"]).any()
            assert table["ward_no"].nunique() == 198
            assert not table[EXPECTED_OSM_FEATURES].isna().any().any()

            max_unique = (
                table.groupby("ward_no")[EXPECTED_OSM_FEATURES]
                .nunique(dropna=False)
                .to_numpy()
                .max()
            )
            assert int(max_unique) == 1, (scenario, experiment)

            unique_ward = (
                table[["ward_no"] + EXPECTED_OSM_FEATURES]
                .drop_duplicates(["ward_no"])
                .sort_values("ward_no")
                .reset_index(drop=True)
            )
            assert len(unique_ward) == 198
            assert np.array_equal(
                unique_ward["ward_no"].to_numpy(), source["ward_no"].to_numpy()
            )
            for col in EXPECTED_OSM_FEATURES:
                assert np.allclose(
                    unique_ward[col].to_numpy(float),
                    source[col].to_numpy(float),
                    rtol=0,
                    atol=1e-12,
                ), (scenario, experiment, col)
            del table


# ---------------------------------------------------------------------------
# Weather timing / correctness
# ---------------------------------------------------------------------------
def _expected_weather_features() -> pd.DataFrame:
    weather = pd.read_csv(WEATHER_SOURCE, usecols=["date"] + WEATHER_SOURCE_COLUMNS)
    weather["date"] = pd.to_datetime(weather["date"])
    weather = weather.sort_values("date").reset_index(drop=True)
    assert len(weather) == 1959
    assert not weather.duplicated(["date"]).any()
    expected_dates = pd.date_range(weather["date"].min(), weather["date"].max(), freq="D")
    assert np.array_equal(weather["date"].to_numpy(), expected_dates.to_numpy())

    arr = weather[WEATHER_SOURCE_COLUMNS].to_numpy(float)
    n = len(weather)
    expected = pd.DataFrame({"date": weather["date"]})
    for j, col in enumerate(WEATHER_SOURCE_COLUMNS):
        vals = np.full(n, np.nan)
        vals[1:] = arr[:-1, j]  # t-1 only
        expected[f"w_{col}_lag1"] = vals

    for source_col, feature_col in [
        ("temperature_2m_mean_c", "w_temperature_2m_mean_c_roll_mean_7"),
        ("precipitation_sum_mm", "w_precipitation_sum_mm_roll_mean_7"),
    ]:
        j = WEATHER_SOURCE_COLUMNS.index(source_col)
        vals = np.full(n, np.nan)
        for i in range(7, n):
            vals[i] = arr[i - 7:i, j].mean()  # t-7..t-1
        expected[feature_col] = vals
    return expected[["date"] + EXPECTED_WEATHER_FEATURES]


def test_weather_lag_and_rolling_definitions_are_exact():
    expected = _expected_weather_features().set_index("date")
    summary = json.loads((F2_MODELS / "feature_build_summary.json").read_text())
    assert summary["weather_timing_verification"]["first_complete_weather_feature_date"] == "2020-02-15"
    assert summary["weather_timing_verification"]["incomplete_weather_dates"] == 7

    for scenario in SCENARIOS:
        for experiment in ("C", "D"):
            cols = ["date", "ward_no"] + EXPECTED_WEATHER_FEATURES
            table = _read_f2(scenario, experiment, usecols=cols)
            table["date"] = pd.to_datetime(table["date"])
            assert len(table) == 387882
            assert not table.duplicated(["date", "ward_no"]).any()
            assert table["date"].nunique() == 1959
            assert set(table["date"]) == set(expected.index)

            for col in EXPECTED_WEATHER_FEATURES:
                exp_values = expected[col].reindex(table["date"]).to_numpy(float)
                diff = _assert_series_equal_with_nans(
                    table[col].to_numpy(float),
                    exp_values,
                    atol=1e-12,
                    label=f"{scenario}/{experiment}/{col}",
                )
                assert diff < 1e-12

            # Boundary checks: same-day source is never used; first complete row is 2020-02-15.
            first_day = table[table["date"] == "2020-02-08"]
            second_day = table[table["date"] == "2020-02-09"]
            complete_day = table[table["date"] == "2020-02-15"]
            assert first_day[EXPECTED_WEATHER_FEATURES].isna().all().all()
            assert first_day["w_temperature_2m_mean_c_lag1"].isna().all()

            source = pd.read_csv(WEATHER_SOURCE, usecols=["date"] + WEATHER_SOURCE_COLUMNS)
            source["date"] = pd.to_datetime(source["date"])
            source = source.sort_values("date").reset_index(drop=True)
            assert source.loc[0, "date"] == pd.Timestamp("2020-02-08")
            assert np.allclose(
                second_day["w_temperature_2m_mean_c_lag1"].to_numpy(float),
                float(source.loc[0, "temperature_2m_mean_c"]),
                rtol=0,
                atol=0,
            )
            temp_window = source.loc[0:6, "temperature_2m_mean_c"].to_numpy(float)
            precip_window = source.loc[0:6, "precipitation_sum_mm"].to_numpy(float)
            assert np.allclose(
                complete_day["w_temperature_2m_mean_c_roll_mean_7"].to_numpy(float),
                float(temp_window.mean()),
                rtol=0,
                atol=1e-12,
            )
            assert np.allclose(
                complete_day["w_precipitation_sum_mm_roll_mean_7"].to_numpy(float),
                float(precip_window.mean()),
                rtol=0,
                atol=1e-12,
            )
            assert not complete_day[EXPECTED_WEATHER_FEATURES].isna().any().any()
            del table


def test_weather_future_mutation_does_not_change_same_day_or_past_features():
    days = 45
    dates = pd.date_range("2020-01-01", periods=days, freq="D")
    rng = np.random.default_rng(1234)
    synthetic = pd.DataFrame({"date": dates})
    for j, col in enumerate(WEATHER_SOURCE_COLUMNS):
        synthetic[col] = np.arange(days, dtype=float) + 100.0 * j + rng.normal(0, 0.1, days)

    original = build_weather_features(synthetic)
    t_idx = 25
    mutated = synthetic.copy()
    for col in WEATHER_SOURCE_COLUMNS:
        mutated.loc[t_idx:, col] = mutated.loc[t_idx:, col] + 9999.0
    changed = build_weather_features(mutated)

    # Features at date t (and earlier) must not use weather at t or later.
    upto = original["date"] <= dates[t_idx]
    for col in EXPECTED_WEATHER_FEATURES:
        _assert_series_equal_with_nans(
            original.loc[upto, col],
            changed.loc[upto, col],
            atol=0.0,
            label=f"future-mutation/{col}",
        )

    # The next day's lag-1 feature does see the mutated t value, proving the mutation took effect.
    next_date = dates[t_idx + 1]
    assert changed.loc[changed["date"] == next_date, "w_temperature_2m_mean_c_lag1"].iloc[0] == (
        mutated.loc[mutated["date"] == dates[t_idx], "temperature_2m_mean_c"].iloc[0]
    )
    assert changed.loc[changed["date"] == next_date, "w_precipitation_sum_mm_lag1"].iloc[0] == (
        mutated.loc[mutated["date"] == dates[t_idx], "precipitation_sum_mm"].iloc[0]
    )


def test_all_wards_have_identical_weather_features_on_each_date():
    for scenario in SCENARIOS:
        for experiment in ("C", "D"):
            cols = ["date", "ward_no"] + EXPECTED_WEATHER_FEATURES
            table = _read_f2(scenario, experiment, usecols=cols)
            counts_per_date = table.groupby("date")["ward_no"].nunique()
            assert len(counts_per_date) == 1959
            assert (counts_per_date == 198).all()
            max_unique = (
                table.groupby("date")[EXPECTED_WEATHER_FEATURES]
                .nunique(dropna=False)
                .to_numpy()
                .max()
            )
            assert int(max_unique) == 1, (scenario, experiment, max_unique)
            del table


# ---------------------------------------------------------------------------
# Row counts, keys, missingness
# ---------------------------------------------------------------------------
def test_row_counts_and_no_missing_features_in_modeling_rows():
    for scenario in SCENARIOS:
        for experiment in ("B", "C", "D"):
            features = EXPECTED_EXPERIMENT_FEATURES[experiment]
            table = _read_f2(scenario, experiment)
            table["date"] = pd.to_datetime(table["date"])
            assert list(table.columns) == ["date", "ward_no", "target"] + features + ["split"]
            assert len(table) == 387882
            assert table["ward_no"].nunique() == 198
            assert table["date"].min() == SPLIT_BOUNDS["train"][0]
            assert table["date"].max() == SPLIT_BOUNDS["test"][1]

            for split, (start, end) in SPLIT_BOUNDS.items():
                sub = table[table["split"] == split]
                assert len(sub) == EXPECTED_ROWS_BY_SPLIT[split]
                assert sub["date"].nunique() == EXPECTED_DAYS_BY_SPLIT[split]
                assert sub["date"].between(start, end).all()
                assert (sub.groupby("date")["ward_no"].nunique() == 198).all()

            train_all = table[table["split"] == "train"]
            train_usable = train_all.dropna(subset=features)
            train_f1_usable = train_all.dropna(subset=EXPECTED_F1_FEATURES)
            assert len(train_all) == 281754
            assert len(train_usable) == len(train_f1_usable) == 276210
            assert len(train_all) - len(train_usable) == 5544
            assert train_usable["date"].min() == pd.Timestamp("2020-03-07")
            assert train_usable["date"].max() == pd.Timestamp("2023-12-31")
            assert not train_usable[features].isna().any().any()
            assert not table.loc[table["split"] == "validation", features].isna().any().any()
            assert not table.loc[table["split"] == "test", features].isna().any().any()
            assert table.loc[table["split"] == "validation"].shape[0] == 72468
            assert table.loc[table["split"] == "test"].shape[0] == 33660

            # Retained startup rows: exactly first 28 days per ward; no rows dropped.
            startup = table["lag_28"].isna()
            assert int(startup.sum()) == 5544
            assert table.loc[startup, ["date", "ward_no"]].groupby("ward_no").size().eq(28).all()
            assert (table.loc[startup, "date"] <= pd.Timestamp("2020-03-06")).all()
            assert not table.loc[~startup, features].isna().any().any()

            if experiment in ("C", "D"):
                early = table["date"] <= pd.Timestamp("2020-02-14")
                assert int(early.sum()) == 7 * 198
                # Lag-1 is missing only on the first date; rolling means are missing
                # for the first seven dates (2020-02-08 through 2020-02-14).
                lag1_cols = EXPECTED_WEATHER_FEATURES[:7]
                roll_cols = EXPECTED_WEATHER_FEATURES[7:]
                first_day = table["date"] == pd.Timestamp("2020-02-08")
                assert table.loc[first_day, lag1_cols].isna().all().all()
                assert not table.loc[(~first_day) & early, lag1_cols].isna().any().any()
                assert table.loc[early, roll_cols].isna().all().all()
                assert not table.loc[~early, EXPECTED_WEATHER_FEATURES].isna().any().any()
            del table


def test_no_duplicate_date_ward_keys():
    for scenario in SCENARIOS:
        for experiment in ("B", "C", "D"):
            keys = _read_f2(scenario, experiment, usecols=["date", "ward_no"])
            assert len(keys) == 387882
            assert not keys.duplicated(["date", "ward_no"]).any()
            assert keys["ward_no"].nunique() == 198
            assert keys["date"].nunique() == 1959
            del keys


# ---------------------------------------------------------------------------
# Scenario separation and paired keys/targets across experiments
# ---------------------------------------------------------------------------
def test_alias_scenarios_remain_separate():
    panel = pd.read_csv(
        PANEL_PATH,
        usecols=["date", "ward_no", TARGET_PRIMARY, TARGET_SENSITIVITY],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["ward_no", "date"]).reset_index(drop=True)

    for experiment in ("B", "C", "D"):
        feature_cols = EXPECTED_EXPERIMENT_FEATURES[experiment]
        cols = ["date", "ward_no", "target", "split"] + feature_cols
        applied = _read_f2("alias_applied", experiment, usecols=cols)
        withheld = _read_f2("alias_withheld", experiment, usecols=cols)
        applied["date"] = pd.to_datetime(applied["date"])
        withheld["date"] = pd.to_datetime(withheld["date"])
        applied = applied.sort_values(["ward_no", "date"]).reset_index(drop=True)
        withheld = withheld.sort_values(["ward_no", "date"]).reset_index(drop=True)
        assert len(applied) == len(withheld) == len(panel) == 387882

        for col in ("date", "ward_no", "split"):
            assert np.array_equal(applied[col].to_numpy(), withheld[col].to_numpy())

        target_diff = applied["target"].to_numpy(float) != withheld["target"].to_numpy(float)
        assert int(target_diff.sum()) == 3008
        assert set(applied.loc[target_diff, "ward_no"].unique()) == {3, 65}
        assert np.array_equal(
            applied["target"].to_numpy(float), panel[TARGET_PRIMARY].to_numpy(float)
        )
        assert np.array_equal(
            withheld["target"].to_numpy(float), panel[TARGET_SENSITIVITY].to_numpy(float)
        )

        shared_cols = [
            "day_of_week",
            "month",
            "is_weekend",
        ]
        if experiment in ("B", "D"):
            shared_cols += EXPECTED_OSM_FEATURES
        if experiment in ("C", "D"):
            shared_cols += EXPECTED_WEATHER_FEATURES
        for col in shared_cols:
            _assert_series_equal_with_nans(
                applied[col], withheld[col], atol=0.0, label=f"{experiment}/shared/{col}"
            )

        non_alias = ~applied["ward_no"].isin([3, 65]).to_numpy()
        for col in EXPECTED_F1_FEATURES[:8]:
            _assert_series_equal_with_nans(
                applied.loc[non_alias, col],
                withheld.loc[non_alias, col],
                atol=0.0,
                label=f"{experiment}/non-alias-history/{col}",
            )
        alias_mask = ~non_alias
        assert not np.allclose(
            applied.loc[alias_mask, "lag_1"].fillna(-1).to_numpy(float),
            withheld.loc[alias_mask, "lag_1"].fillna(-1).to_numpy(float),
        )
        del applied, withheld


def test_b_c_d_have_identical_row_keys_and_target_values():
    for scenario in SCENARIOS:
        baseline = None
        for experiment in ("B", "C", "D"):
            frame = _read_f2(
                scenario, experiment, usecols=["date", "ward_no", "target", "split"]
            )
            if baseline is None:
                baseline = frame.copy()
            else:
                pd.testing.assert_frame_equal(frame, baseline, check_dtype=False)
        assert baseline is not None and len(baseline) == 387882
        assert list(baseline.columns) == ["date", "ward_no", "target", "split"]


# ---------------------------------------------------------------------------
# Test-date split guards
# ---------------------------------------------------------------------------
def test_f2_modeling_frame_split_guards_reject_test_relabeling_and_mutations():
    features = EXPECTED_EXPERIMENT_FEATURES["C"]
    frame = _read_f2("alias_applied", "C")
    frame["date"] = pd.to_datetime(frame["date"])

    train_all, train, validation = prepare_f2_modeling_frames(frame, features)
    assert len(train_all) == 281754
    assert len(train) == 276210
    assert len(validation) == 72468
    assert set(train_all["split"]) == {"train"}
    assert set(train["split"]) == {"train"}
    assert set(validation["split"]) == {"validation"}
    assert train_all["date"].between(*SPLIT_BOUNDS["train"]).all()
    assert train["date"].min() == pd.Timestamp("2020-03-07")
    assert train["date"].max() == SPLIT_BOUNDS["train"][1]
    assert validation["date"].between(*SPLIT_BOUNDS["validation"]).all()
    assert train["date"].max() < validation["date"].min() < SPLIT_BOUNDS["test"][0]
    test_start = SPLIT_BOUNDS["test"][0]
    for modeling in (train_all, train, validation):
        assert not modeling["date"].isin(frame.loc[frame["split"] == "test", "date"]).any()
        assert (modeling["date"] < test_start).all()

    # A 2025 test row relabeled as train or validation is rejected.
    test_idx = frame.index[frame["split"] == "test"][0]
    for bad_split in ("train", "validation"):
        tampered = frame.copy()
        tampered.loc[test_idx, "split"] = bad_split
        with pytest.raises(ValueError, match="Split labels do not match"):
            prepare_f2_modeling_frames(tampered, features)

    # A train row whose date is moved into the 2025 test range is rejected.
    train_idx = frame.index[frame["split"] == "train"][0]
    tampered = frame.copy()
    tampered.loc[train_idx, "date"] = pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError, match="Split labels do not match"):
        prepare_f2_modeling_frames(tampered, features)

    # Mutating test targets/features must not change any modeling frame.
    baseline = prepare_f2_modeling_frames(frame, features)
    mutated = frame.copy()
    test_mask = mutated["split"] == "test"
    assert int(test_mask.sum()) == 33660
    mutated.loc[test_mask, "target"] = 999999.0
    mutated.loc[test_mask, features] = -12345.0
    changed = prepare_f2_modeling_frames(mutated, features)
    for before, after in zip(baseline, changed):
        pd.testing.assert_frame_equal(before, after)


# ---------------------------------------------------------------------------
# Existing F1 artifacts unchanged
# ---------------------------------------------------------------------------
def test_existing_f1_artifacts_are_unchanged():
    actual_files = {p.name for p in F1_MODELS.iterdir() if p.is_file()}
    assert actual_files == set(EXPECTED_F1_HASHES)
    for name, expected_hash in EXPECTED_F1_HASHES.items():
        path = F1_MODELS / name
        assert _sha256(path) == expected_hash, f"F1 artifact modified: {name}"

    summary = json.loads((F2_MODELS / "feature_build_summary.json").read_text())
    assert summary["f1_artifacts_unchanged"] is True
    assert summary["checks"]["f1_artifacts_unchanged"] is True
    assert set(summary["f1_artifact_hashes"].values()) == set(EXPECTED_F1_HASHES.values())
