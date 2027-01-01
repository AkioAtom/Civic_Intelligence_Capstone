"""Download historical weather for the study-area representative point.

Source: Open-Meteo Historical Weather API (https://open-meteo.com/en/docs/historical-weather-api)
  * ERA5-Land hourly: temperature_2m, relative_humidity_2m (used for daily
    mean/max/min temperature and daily mean relative humidity).
  * ERA5 daily fallback: precipitation_sum, rain_sum, precipitation_hours,
    wind_speed_10m_max. During our audit, Open-Meteo's ERA5-Land endpoint
    returned null precipitation and wind values for every date tested, while
    ERA5 returned complete values. We therefore use ERA5 only for those
    variables and record the fallback explicitly.

Period: 2020-02-08 to 2025-06-19 inclusive (the complaint-data span).
Timezone: Asia/Kolkata. Units: degrees C, mm, km/h.
Location: representative point derived from the union of the 198 selected
wards. One point series represents the whole study area; it is NOT ward-specific
weather. ERA5-Land's native grid is ~0.1 degrees (~9-11 km).

Run:
  .venv/bin/python src/download_weather.py
  .venv/bin/python src/download_weather.py --force
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any

import geopandas as gpd
import pandas as pd
import requests

from common import (
    PROCESSED_DIR,
    PROJECTED_CRS,
    STUDY_END,
    STUDY_START,
    WEATHER_RAW_DIR,
    WEATHER_TIMEZONE,
    WGS84_CRS,
    ensure_directories,
    write_json,
)

API_URL = "https://archive-api.open-meteo.com/v1/archive"
USER_AGENT = "CivicIntelligenceCapstone/1.0 (academic project; weather download)"
HTTP_TIMEOUT_SECONDS = 120
MAX_RETRIES = 3
PAUSE_SECONDS = 2
ERA5_LAND_HOURLY_VARIABLES = ["temperature_2m", "relative_humidity_2m"]
ERA5_DAILY_VARIABLES = ["precipitation_sum", "rain_sum", "precipitation_hours", "wind_speed_10m_max"]


def build_chunks(start: str = STUDY_START, end: str = STUDY_END) -> list[tuple[str, str]]:
    """Split the study period into calendar-year chunks for reliable requests."""
    chunks: list[tuple[str, str]] = []
    start_ts = pd.Timestamp(start)
    end_ts = pd.Timestamp(end)
    for year in range(start_ts.year, end_ts.year + 1):
        chunk_start = max(start_ts, pd.Timestamp(year=year, month=1, day=1))
        chunk_end = min(end_ts, pd.Timestamp(year=year, month=12, day=31))
        chunks.append((chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")))
    return chunks


def request_json(params: dict[str, Any]) -> tuple[bytes, dict[str, Any]]:
    """GET Open-Meteo with retries and return raw bytes plus parsed JSON."""
    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(
                API_URL,
                params=params,
                headers={"User-Agent": USER_AGENT},
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            if response.status_code != 200:
                raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
            payload = response.json()
            if "hourly" not in payload and "daily" not in payload:
                raise ValueError(f"Unexpected Open-Meteo response keys: {list(payload)}")
            if payload.get("error"):
                raise ValueError(f"Open-Meteo error: {payload.get('reason')}")
            return response.content, payload
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            wait = min(30, 3 * (2 ** (attempt - 1)))
            print(f"    attempt {attempt}/{MAX_RETRIES} failed: {type(exc).__name__}: {str(exc)[:200]}", flush=True)
            if attempt < MAX_RETRIES:
                time.sleep(wait)
    raise RuntimeError(f"Open-Meteo request failed after {MAX_RETRIES} attempts: {last_error}")


def count_nulls(payload: dict[str, Any], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for variable, values in payload.get(key, {}).items():
        if variable == "time":
            continue
        counts[variable] = int(sum(value is None for value in values))
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if cache exists.")
    args = parser.parse_args()
    ensure_directories()

    # Derive the representative point from the selected study-area geometry.
    union = gpd.read_file(PROCESSED_DIR / "wards_boundaries.gpkg", layer="study_area_union_utm43n").geometry.iloc[0]
    rep_utm = union.representative_point()
    rep_wgs = gpd.GeoSeries([rep_utm], crs=PROJECTED_CRS).to_crs(WGS84_CRS).iloc[0]
    latitude, longitude = float(rep_wgs.y), float(rep_wgs.x)

    metadata_path = WEATHER_RAW_DIR / "retrieval_metadata.json"
    if metadata_path.exists():
        with metadata_path.open(encoding="utf-8") as handle:
            metadata = json.load(handle)
    else:
        metadata = {}
    metadata.update(
        {
            "source": "Open-Meteo Historical Weather API",
            "endpoint": API_URL,
            "user_agent": USER_AGENT,
            "attribution": "Weather data from Open-Meteo (https://open-meteo.com/); underlying reanalysis: ERA5-Land and ERA5 (Copernicus Climate Change Service / ECMWF).",
            "requested_start_date": STUDY_START,
            "requested_end_date": STUDY_END,
            "timezone": WEATHER_TIMEZONE,
            "units": {"temperature": "degC", "precipitation": "mm", "precipitation_hours": "h", "wind_speed": "km/h", "relative_humidity": "%"},
            "representative_point_lonlat": [round(longitude, 8), round(latitude, 8)],
            "representative_point_method": "representative_point() of the union of the 198 selected ward polygons in EPSG:32643, converted to EPSG:4326",
            "era5_land_hourly_variables": ERA5_LAND_HOURLY_VARIABLES,
            "era5_daily_fallback_variables": ERA5_DAILY_VARIABLES,
            "era5_land_daily_fallback_note": (
                "Open-Meteo's ERA5-Land archive endpoint returned null precipitation_sum, rain_sum, "
                "wind_speed_10m_max, and hourly precipitation/rain/wind_speed_10m for all test dates "
                "(2020-02-08, 2024-06, 2025-05). ERA5-Land was used for temperature and relative humidity; "
                "ERA5 was used only for precipitation and wind variables. No missing values were replaced with zero."
            ),
            "spatial_resolution_note": (
                "ERA5-Land native grid is about 0.1 degree (~9-11 km); ERA5 is about 0.25 degree (~28 km). "
                "Open-Meteo snaps the requested point to the nearest grid cell; response_latitude/longitude are recorded. "
                "This is ONE representative weather series for the whole study area, not ward-specific weather."
            ),
            "chunks": metadata.get("chunks", {}),
        }
    )

    chunks = build_chunks()
    for chunk_index, (chunk_start, chunk_end) in enumerate(chunks):
        for dataset, params_extra, key, variables in [
            (
                "era5_land_hourly",
                {"hourly": ",".join(ERA5_LAND_HOURLY_VARIABLES), "models": "era5_land"},
                "hourly",
                ERA5_LAND_HOURLY_VARIABLES,
            ),
            (
                "era5_daily",
                {"daily": ",".join(ERA5_DAILY_VARIABLES), "models": "era5"},
                "daily",
                ERA5_DAILY_VARIABLES,
            ),
        ]:
            chunk_id = f"{dataset}__{chunk_start}_{chunk_end}"
            raw_path = WEATHER_RAW_DIR / f"{chunk_id}.json.gz"
            metadata["chunks"].setdefault(dataset, {})
            existing = metadata["chunks"][dataset].get(chunk_id)
            cache_ok = False
            if raw_path.exists() and existing and not args.force:
                raw_sha = hashlib.sha256(gzip.decompress(raw_path.read_bytes())).hexdigest()
                cache_ok = raw_sha == existing.get("sha256_raw_json")
            if cache_ok:
                print(f"[{chunk_id}] cache hit", flush=True)
                continue

            params: dict[str, Any] = {
                "latitude": round(latitude, 6),
                "longitude": round(longitude, 6),
                "start_date": chunk_start,
                "end_date": chunk_end,
                "timezone": WEATHER_TIMEZONE,
                "temperature_unit": "celsius",
                "precipitation_unit": "mm",
                "wind_speed_unit": "kmh",
                **params_extra,
            }
            print(f"[{chunk_id}] requesting {chunk_start}..{chunk_end} ...", flush=True)
            started = time.time()
            content, payload = request_json(params)
            elapsed = time.time() - started
            retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            raw_path.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
            values = payload.get(key, {})
            time_values = values.get("time", [])
            null_counts = count_nulls(payload, key)
            entry = {
                "chunk_id": chunk_id,
                "dataset": dataset,
                "model": params["models"],
                "variables": variables,
                "start_date": chunk_start,
                "end_date": chunk_end,
                "request_url": API_URL,
                "request_params": params,
                "retrieved_at_utc": retrieved_at,
                "elapsed_seconds": round(elapsed, 2),
                "raw_cache_file": str(raw_path.relative_to(WEATHER_RAW_DIR.parents[2])),
                "raw_json_bytes": len(content),
                "raw_gzip_bytes": raw_path.stat().st_size,
                "sha256_raw_json": hashlib.sha256(content).hexdigest(),
                "response_latitude": payload.get("latitude"),
                "response_longitude": payload.get("longitude"),
                "response_elevation_m": payload.get("elevation"),
                "timezone": payload.get("timezone"),
                "utc_offset_seconds": payload.get("utc_offset_seconds"),
                "n_time_steps": len(time_values),
                "first_time": time_values[0] if time_values else None,
                "last_time": time_values[-1] if time_values else None,
                "null_counts": null_counts,
                "unit_fields": payload.get(f"{key}_units", {}),
            }
            metadata["chunks"][dataset][chunk_id] = entry
            metadata["latest_retrieved_at_utc"] = retrieved_at
            write_json(metadata_path, metadata)
            print(f"[{chunk_id}] saved {len(time_values)} steps in {elapsed:.1f}s, nulls={null_counts}", flush=True)
            time.sleep(PAUSE_SECONDS)

    print("Weather download phase complete.", flush=True)


if __name__ == "__main__":
    main()
