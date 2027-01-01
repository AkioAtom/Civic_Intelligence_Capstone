"""Validation of Open-Meteo weather retrieval and daily aggregation."""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from process_weather import _complete_day_agg


def test_weather_download_metadata(root):
    weather_dir = root / "data" / "raw" / "weather"
    metadata = json.loads((weather_dir / "retrieval_metadata.json").read_text())
    assert metadata["requested_start_date"] == "2020-02-08"
    assert metadata["requested_end_date"] == "2025-06-19"
    assert metadata["timezone"] == "Asia/Kolkata"
    assert metadata["representative_point_lonlat"] == [77.62261029, 12.98829098]
    assert "not ward-specific" in metadata["spatial_resolution_note"].lower()
    assert set(metadata["chunks"]) == {"era5_land_hourly", "era5_daily"}
    assert len(metadata["chunks"]["era5_land_hourly"]) == 6
    assert len(metadata["chunks"]["era5_daily"]) == 6
    for dataset, chunks in metadata["chunks"].items():
        for chunk_id, entry in chunks.items():
            raw_path = weather_dir / f"{chunk_id}.json.gz"
            assert raw_path.exists(), chunk_id
            raw = gzip.decompress(raw_path.read_bytes())
            assert hashlib.sha256(raw).hexdigest() == entry["sha256_raw_json"]
            assert entry["timezone"] == "Asia/Kolkata"
            assert entry["utc_offset_seconds"] == 19800
            assert entry["request_params"]["timezone"] == "Asia/Kolkata"
            assert entry["n_time_steps"] > 0
            # All raw values are non-null for the variables we use.
            assert all(count == 0 for count in entry["null_counts"].values()), (chunk_id, entry["null_counts"])
    # Observed Open-Meteo response grid cells and models are recorded.
    assert all(e["model"] == "era5_land" for e in metadata["chunks"]["era5_land_hourly"].values())
    assert all(e["model"] == "era5" for e in metadata["chunks"]["era5_daily"].values())


def test_complete_day_aggregate_leaves_partial_day_blank():
    dates = pd.Series(["2024-01-01"] * 23 + ["2024-01-02"] * 24)
    values = pd.Series([1.0] * 23 + [2.0] * 24)
    aggregated = _complete_day_agg(dates, values, "mean")
    assert len(aggregated) == 2
    assert np.isnan(aggregated.iloc[0])  # 23 hours only -> blank, never partial/zero
    assert aggregated.iloc[1] == pytest.approx(2.0)


def test_weather_daily_table_complete_and_plausible(processed):
    weather = pd.read_csv(processed / "weather_daily_representative.csv")
    assert len(weather) == 1959
    assert weather["date"].iloc[0] == "2020-02-08"
    assert weather["date"].iloc[-1] == "2025-06-19"
    assert weather["date"].is_unique
    expected_dates = pd.date_range("2020-02-08", "2025-06-19", freq="D").strftime("%Y-%m-%d").tolist()
    assert weather["date"].tolist() == expected_dates
    value_columns = [
        "temperature_2m_mean_c", "temperature_2m_max_c", "temperature_2m_min_c",
        "relative_humidity_2m_mean_pct", "precipitation_sum_mm", "rain_sum_mm",
        "precipitation_hours", "wind_speed_10m_max_kmh",
    ]
    assert weather[value_columns].notna().all().all()
    assert not weather["any_weather_missing"].astype(bool).any()
    assert weather["missing_variables"].isna().all()  # blank column read as NaN; no missing-variable flags
    assert (weather["temperature_2m_min_c"] <= weather["temperature_2m_mean_c"] + 1e-9).all()
    assert (weather["temperature_2m_mean_c"] <= weather["temperature_2m_max_c"] + 1e-9).all()
    assert weather["relative_humidity_2m_mean_pct"].between(0, 100).all()
    assert (weather["precipitation_sum_mm"] >= 0).all()
    assert (weather["rain_sum_mm"] >= 0).all()
    assert (weather["wind_speed_10m_max_kmh"] >= 0).all()
    assert weather["precipitation_hours"].between(0, 24).all()
    # Rain cannot exceed total precipitation (tiny float tolerance).
    assert (weather["rain_sum_mm"] <= weather["precipitation_sum_mm"] + 1e-6).all()
    assert (weather["precipitation_hours"] % 1 == 0).all()  # Open-Meteo returns full hours
    # Values are not constant/zero-filled placeholders.
    for column in value_columns:
        assert weather[column].nunique() > 20, column
    assert weather["temperature_2m_mean_c"].between(5, 45).all()
    assert weather["wind_speed_10m_max_kmh"].between(0, 150).all()


def test_weather_summary(processed):
    summary = json.loads((processed / "weather_processing_summary.json").read_text())
    assert summary["expected_days"] == summary["actual_days"] == 1959
    assert summary["duplicate_dates"] == 0
    assert summary["missing_dates"] == []
    assert summary["rows_with_any_missing_weather"] == 0
    for column, stats in summary["variable_summary"].items():
        assert stats["non_null"] == 1959 and stats["missing"] == 0, column
    assert "not ward-specific" in summary["spatial_resolution_note"]
    assert summary["no_zero_fill_policy"].startswith("Missing weather values remain blank")
    assert summary["weather_models"]["precipitation_wind"].startswith("ERA5 daily fallback")
