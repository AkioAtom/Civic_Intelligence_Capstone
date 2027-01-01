"""Aggregate raw Open-Meteo responses into one clean daily weather table.

Inputs:
  data/raw/weather/retrieval_metadata.json + *.json.gz
Outputs:
  data/processed/weather_daily_representative.csv
  data/processed/weather_processing_summary.json

Rules:
* Daily temperature mean/max/min and relative-humidity mean are aggregated
  from the 24 ERA5-Land hourly values for each Asia/Kolkata calendar day. If a
  day does not have all 24 valid hourly values, that daily aggregate is left
  blank (NaN), never computed from a partial day and never zero-filled.
* Daily precipitation_sum, rain_sum, precipitation_hours and
  wind_speed_10m_max come from ERA5 daily fallback (see download_weather.py).
* The output index is the complete requested date range; any completely absent
  date is added with blank values and listed in missing_dates. No weather value
  is ever filled with zero.

Run:
  .venv/bin/python src/process_weather.py
"""
from __future__ import annotations

import gzip
import json
from typing import Any

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, STUDY_END, STUDY_START, WEATHER_RAW_DIR, write_json


def _load_chunk(entry: dict[str, Any]) -> dict[str, Any]:
    path = WEATHER_RAW_DIR.parents[2] / entry["raw_cache_file"]
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _complete_day_agg(dates: pd.Series, values: pd.Series, how: str) -> pd.Series:
    """Aggregate hourly values to daily only when all 24 hours are present."""
    frame = pd.DataFrame({"date": dates.values, "value": pd.to_numeric(values, errors="coerce").values})

    def aggregate(series: pd.Series) -> float:
        if series.notna().sum() < 24:
            return np.nan
        if how == "mean":
            return float(series.mean())
        if how == "max":
            return float(series.max())
        if how == "min":
            return float(series.min())
        raise ValueError(how)

    # Return a position-indexed Series so it aligns row-by-row with the daily
    # frame; grouping preserves the chronological date order of the input.
    return frame.groupby("date", sort=True)["value"].agg(aggregate).reset_index(drop=True)


def main() -> None:
    metadata_path = WEATHER_RAW_DIR / "retrieval_metadata.json"
    if not metadata_path.exists():
        raise SystemExit("Weather metadata not found. Run src/download_weather.py first.")
    with metadata_path.open(encoding="utf-8") as handle:
        metadata = json.load(handle)

    # --- ERA5-Land hourly -> daily temperature and relative humidity ---------
    hourly_parts: list[pd.DataFrame] = []
    hourly_audit: list[dict[str, Any]] = []
    for chunk_id, entry in sorted(metadata["chunks"].get("era5_land_hourly", {}).items()):
        payload = _load_chunk(entry)
        values = payload.get("hourly", {})
        times = pd.to_datetime(pd.Series(values["time"]))
        dates = times.dt.strftime("%Y-%m-%d")
        # Build one row per calendar day, then attach the 24-hour aggregates.
        frame = pd.DataFrame({"date": sorted(dates.unique())})
        frame["temperature_2m_mean_c"] = _complete_day_agg(
            dates, pd.Series(values["temperature_2m"]), "mean"
        ).to_numpy()
        frame["temperature_2m_max_c"] = _complete_day_agg(
            dates, pd.Series(values["temperature_2m"]), "max"
        ).to_numpy()
        frame["temperature_2m_min_c"] = _complete_day_agg(
            dates, pd.Series(values["temperature_2m"]), "min"
        ).to_numpy()
        frame["relative_humidity_2m_mean_pct"] = _complete_day_agg(
            dates, pd.Series(values["relative_humidity_2m"]), "mean"
        ).to_numpy()
        hourly_parts.append(frame)
        hourly_audit.append({
            "chunk_id": chunk_id,
            "n_hourly_steps": int(len(times)),
            "expected_hourly_steps": int((pd.Timestamp(entry["end_date"]) - pd.Timestamp(entry["start_date"])).days * 24 + 24),
            "null_counts_raw_hourly": entry.get("null_counts", {}),
            "response_latitude": entry.get("response_latitude"),
            "response_longitude": entry.get("response_longitude"),
            "response_elevation_m": entry.get("response_elevation_m"),
            "retrieved_at_utc": entry.get("retrieved_at_utc"),
        })
    if not hourly_parts:
        raise SystemExit("No ERA5-Land hourly chunks found.")
    hourly_daily = pd.concat(hourly_parts, ignore_index=True)

    # --- ERA5 daily fallback -> precipitation and wind ------------------------
    daily_parts: list[pd.DataFrame] = []
    daily_audit: list[dict[str, Any]] = []
    for chunk_id, entry in sorted(metadata["chunks"].get("era5_daily", {}).items()):
        payload = _load_chunk(entry)
        values = payload.get("daily", {})
        frame = pd.DataFrame({"date": pd.Series(values["time"]).astype(str)})
        columns = {
            "precipitation_sum": "precipitation_sum_mm",
            "rain_sum": "rain_sum_mm",
            "precipitation_hours": "precipitation_hours",
            "wind_speed_10m_max": "wind_speed_10m_max_kmh",
        }
        for source_column, target_column in columns.items():
            frame[target_column] = pd.to_numeric(pd.Series(values[source_column]), errors="coerce").values
        daily_parts.append(frame)
        daily_audit.append({
            "chunk_id": chunk_id,
            "n_daily_steps": int(len(frame)),
            "null_counts_raw_daily": entry.get("null_counts", {}),
            "response_latitude": entry.get("response_latitude"),
            "response_longitude": entry.get("response_longitude"),
            "response_elevation_m": entry.get("response_elevation_m"),
            "retrieved_at_utc": entry.get("retrieved_at_utc"),
        })
    if not daily_parts:
        raise SystemExit("No ERA5 daily chunks found.")
    era5_daily = pd.concat(daily_parts, ignore_index=True)

    # --- Merge onto the complete requested calendar ---------------------------
    full_dates = pd.date_range(STUDY_START, STUDY_END, freq="D").strftime("%Y-%m-%d")
    weather = pd.DataFrame({"date": full_dates})
    weather = weather.merge(hourly_daily, on="date", how="left", validate="one_to_one")
    weather = weather.merge(era5_daily, on="date", how="left", validate="one_to_one")
    weather["date_parsed"] = pd.to_datetime(weather["date"])
    weather["year"] = weather["date_parsed"].dt.year
    weather["month"] = weather["date_parsed"].dt.month
    weather["day"] = weather["date_parsed"].dt.day
    weather["day_of_week"] = weather["date_parsed"].dt.day_of_week  # Monday=0
    weather["day_of_year"] = weather["date_parsed"].dt.day_of_year

    value_columns = [
        "temperature_2m_mean_c", "temperature_2m_max_c", "temperature_2m_min_c",
        "relative_humidity_2m_mean_pct",
        "precipitation_sum_mm", "rain_sum_mm", "precipitation_hours", "wind_speed_10m_max_kmh",
    ]
    weather["missing_variables"] = ""
    for column in value_columns:
        mask = weather[column].isna()
        weather.loc[mask, "missing_variables"] = (
            weather.loc[mask, "missing_variables"] + column + ";"
        )
    weather["missing_variables"] = weather["missing_variables"].str.rstrip(";")
    weather["any_weather_missing"] = weather[value_columns].isna().any(axis=1)
    weather["temperature_humidity_source"] = np.where(
        weather[["temperature_2m_mean_c", "relative_humidity_2m_mean_pct"]].isna().any(axis=1),
        "missing",
        "ERA5-Land hourly via Open-Meteo (aggregated locally)",
    )
    weather["precipitation_wind_source"] = np.where(
        weather[["precipitation_sum_mm", "wind_speed_10m_max_kmh"]].isna().any(axis=1),
        "missing",
        "ERA5 daily via Open-Meteo (fallback)",
    )

    ordered = [
        "date", "year", "month", "day", "day_of_week", "day_of_year",
        *value_columns, "any_weather_missing", "missing_variables",
        "temperature_humidity_source", "precipitation_wind_source",
    ]
    weather[ordered].to_csv(PROCESSED_DIR / "weather_daily_representative.csv", index=False)

    # --- Audit summary ---------------------------------------------------------
    numeric = weather[value_columns]
    missing_dates = weather.loc[weather[value_columns].isna().all(axis=1), "date"].tolist()
    summary = {
        "date_min": weather["date"].min(),
        "date_max": weather["date"].max(),
        "expected_days": int(len(full_dates)),
        "actual_days": int(weather["date"].nunique()),
        "duplicate_dates": int(weather["date"].duplicated().sum()),
        "missing_dates": missing_dates,
        "rows_with_any_missing_weather": int(weather["any_weather_missing"].sum()),
        "variable_summary": {
            column: {
                "non_null": int(numeric[column].notna().sum()),
                "missing": int(numeric[column].isna().sum()),
                "min": None if numeric[column].notna().sum() == 0 else round(float(numeric[column].min()), 3),
                "mean": None if numeric[column].notna().sum() == 0 else round(float(numeric[column].mean()), 3),
                "max": None if numeric[column].notna().sum() == 0 else round(float(numeric[column].max()), 3),
            }
            for column in value_columns
        },
        "representative_point_lonlat": metadata.get("representative_point_lonlat"),
        "spatial_resolution_note": metadata.get("spatial_resolution_note"),
        "source": metadata.get("source"),
        "attribution": metadata.get("attribution"),
        "timezone": metadata.get("timezone"),
        "requested_start_date": STUDY_START,
        "requested_end_date": STUDY_END,
        "weather_models": {
            "temperature_relative_humidity": "ERA5-Land hourly, locally aggregated to daily",
            "precipitation_wind": "ERA5 daily fallback (ERA5-Land variables returned null in Open-Meteo at audit time)",
        },
        "no_zero_fill_policy": "Missing weather values remain blank/NaN; zeros are never substituted.",
        "hourly_chunk_audit": hourly_audit,
        "daily_chunk_audit": daily_audit,
    }
    write_json(PROCESSED_DIR / "weather_processing_summary.json", summary)
    print(json.dumps({k: summary[k] for k in summary if k not in ("hourly_chunk_audit", "daily_chunk_audit")}, indent=2))
    print("Wrote data/processed/weather_daily_representative.csv")


if __name__ == "__main__":
    main()
