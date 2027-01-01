"""Build the reproducibility/source manifest.

Records, without inventing missing information:
* original raw file names, sizes, SHA-256 checksums, filesystem dates, and
  source-URL status (URLs were not embedded in the files and were not supplied);
* OSM retrieval endpoints, queries, bbox, retrieval timestamps, Overpass
  snapshot timestamps, raw-cache checksums and ODbL attribution;
* Open-Meteo API settings, representative point, models, variables, raw-cache
  checksums, and retrieval timestamps;
* processing parameters (boundary, provisional aliases, population decisions,
  OSM feature groups, weather fallback, panel notes);
* exact Python package versions;
* checksums of generated processed outputs and reports.

Outputs:
  reports/source_manifest.json
  reports/source_manifest.md

Run:
  .venv/bin/python src/build_manifest.py
"""
from __future__ import annotations

import gzip
import hashlib
import importlib.metadata
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common import (
    COMPLAINT_FILES,
    OSM_RAW_DIR,
    PROCESSED_DIR,
    REPORTS_DIR,
    ROOT,
    WEATHER_RAW_DIR,
    load_config,
    sha256_file,
    write_json,
)

RAW_GROUPS = {
    "complaints": COMPLAINT_FILES,
    "boundaries": [
        "data/raw/boundaries/1c5bbd4e-006c-4130-b278-fd6680fef91b.kml",
        "data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml",
        "data/raw/boundaries/gba-369-wards-december-2025.kml",
    ],
    "population": [
        "data/raw/population/3bfa8af5-49dc-479f-8ec2-c7dbde791eef.csv",
        "data/raw/population/83390055-d933-420f-82b7-608e139336c2.csv",
        "data/raw/population/92ec504c-877e-44bf-a580-5ef8111d799f.csv",
    ],
}
RAW_SOURCE_NOTES = {
    "complaints": "BBMP complaint export as provided in the project workspace; no URL embedded in file. Do not treat as an official portal link.",
    "boundaries": "Boundary KML as provided in the project workspace (project owner stated OpenCity downloads); no URL embedded in file.",
    "population": "Population/area CSV as provided in the project workspace; no URL or census-year metadata embedded in file.",
}


def _file_record(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "bytes": int(stat.st_size),
        "sha256": sha256_file(path),
        "modified_utc": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(timespec="seconds"),
    }


def _installed_packages() -> dict[str, str]:
    packages: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = dist.metadata.get("Name")
        if name:
            packages[name] = dist.version
    return dict(sorted(packages.items(), key=lambda item: item[0].lower()))


def main() -> None:
    config = load_config()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    raw_sources = []
    for category, paths in RAW_GROUPS.items():
        for relative_path in paths:
            path = ROOT / relative_path
            record = _file_record(path)
            record.update({
                "category": category,
                "source_url": None,
                "source_url_status": "unknown_not_embedded_and_not_supplied",
                "source_note": RAW_SOURCE_NOTES[category],
                "retrieval_date": "2026-12-31",
                "retrieval_date_basis": "filesystem modification date (mtime); original download date unknown",
            })
            raw_sources.append(record)

    osm_meta = json.loads((OSM_RAW_DIR / "retrieval_metadata.json").read_text(encoding="utf-8"))
    weather_meta = json.loads((WEATHER_RAW_DIR / "retrieval_metadata.json").read_text(encoding="utf-8"))

    osm_raw_files = []
    for group, entry in osm_meta["groups"].items():
        path = ROOT / entry["raw_cache_file"]
        record = _file_record(path)
        record.update({
            "group": group,
            "endpoint": osm_meta["endpoint"],
            "query": entry["query"],
            "retrieved_at_utc": entry["retrieved_at_utc"],
            "overpass_timestamp_osm_base": entry["overpass_timestamp_osm_base"],
            "overpass_copyright": entry["overpass_copyright"],
            "element_count": entry["element_count"],
            "raw_json_bytes": entry["raw_json_bytes"],
            "sha256_raw_json": entry["sha256_raw_json"],
        })
        osm_raw_files.append(record)

    weather_raw_files = []
    for dataset, chunks in weather_meta["chunks"].items():
        for chunk_id, entry in chunks.items():
            path = ROOT / entry["raw_cache_file"]
            record = _file_record(path)
            record.update({
                "chunk_id": chunk_id,
                "dataset": dataset,
                "model": entry["model"],
                "variables": entry["variables"],
                "endpoint": weather_meta["endpoint"],
                "request_params": entry["request_params"],
                "retrieved_at_utc": entry["retrieved_at_utc"],
                "response_latitude": entry["response_latitude"],
                "response_longitude": entry["response_longitude"],
                "response_elevation_m": entry["response_elevation_m"],
                "n_time_steps": entry["n_time_steps"],
                "null_counts": entry["null_counts"],
                "raw_json_bytes": entry["raw_json_bytes"],
                "sha256_raw_json": entry["sha256_raw_json"],
            })
            weather_raw_files.append(record)

    generated_outputs = []
    output_paths = sorted(
        [p for p in PROCESSED_DIR.rglob("*") if p.is_file()]
        + [p for p in REPORTS_DIR.rglob("*") if p.is_file()
           and p.name not in {"source_manifest.json", "source_manifest.md"}]
    )
    for path in output_paths:
        rec = _file_record(path)
        rec["category"] = "processed_data" if PROCESSED_DIR in path.parents else "report"
        generated_outputs.append(rec)

    # Load processed summaries for parameters where available.
    def load_processed(name: str) -> dict[str, Any] | None:
        path = PROCESSED_DIR / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return None

    boundary_summary = load_processed("boundary_preparation_summary.json")
    osm_summary = load_processed("osm_processing_summary.json")
    weather_summary = load_processed("weather_processing_summary.json")
    pop_summary = load_processed("population_alignment_summary.json")
    alias_summary = load_processed("alias_sensitivity_summary.json")
    panel_summary = load_processed("panel_build_summary.json")

    manifest: dict[str, Any] = {
        "manifest_generated_at_utc": now,
        "project": "Civic Intelligence Capstone — AI-Based Spatio-Temporal Civic Complaint Demand Forecasting and Capacity-Constrained Resource Allocation",
        "phases_executed": ["A — audit", "B — OSM extraction/processing", "C — weather", "D — validation tests", "E — documentation"],
        "model_trained": False,
        "raw_files_modified": False,
        "environment": {
            "python_version": sys.version.split()[0],
            "python_implementation": platform.python_implementation(),
            "platform": platform.platform(),
            "virtual_environment": ".venv (isolated; global Python not modified)",
            "compatibility_note": "Python 3.14.10 was the only local Python available. Binary wheels for pandas 3.1.2, geopandas 1.2.1, shapely 2.2.0, pyogrio 0.13.0, pyproj 3.8.0, osmnx 2.2.0 installed and ran successfully; no Python 3.12/3.13 was installed.",
            "installed_packages": _installed_packages(),
        },
        "raw_sources": raw_sources,
        "processing_parameters": {
            "study_period": {
                "start_date": "2020-02-08", "end_date": "2025-06-19",
                "inclusive_calendar_days": 1959,
                "source": "actual min/max Grievance Date in the six raw complaint CSVs",
            },
            "selected_boundary": config["selected_boundary"],
            "projected_crs_for_measurement": "EPSG:32643 (WGS 84 / UTM zone 43N)",
            "boundary_preparation_summary": boundary_summary,
            "provisional_aliases": config["provisional_aliases"],
            "excluded_complaint_labels": config["excluded_complaint_labels"],
            "matching_rules": config["matching_rules"],
            "population_policy": {
                "primary_path": config["population"]["primary_path"],
                "provenance_status": config["population"]["provenance_status"],
                "excluded_path": config["population"]["excluded_path"],
                "supplementary_path": config["population"]["supplementary_area_road_path"],
                "alignment_summary": pop_summary,
            },
            "osm": {
                "source": osm_meta["source"],
                "endpoint": osm_meta["endpoint"],
                "attribution": osm_meta["attribution"],
                "license": osm_meta["license"],
                "user_agent": osm_meta["user_agent"],
                "query_bbox_south_west_north_east": osm_meta["query_bbox_south_west_north_east"],
                "query_timeout_seconds": osm_meta["query_timeout_seconds"],
                "groups": {
                    group: {
                        "query": entry["query"],
                        "retrieved_at_utc": entry["retrieved_at_utc"],
                        "overpass_timestamp_osm_base": entry["overpass_timestamp_osm_base"],
                        "element_count": entry["element_count"],
                    }
                    for group, entry in osm_meta["groups"].items()
                },
                "retrieval_dates_utc": {g: e["retrieved_at_utc"] for g, e in osm_meta["groups"].items()},
                "retrieval_date_utc_range": [
                    min(e["retrieved_at_utc"] for e in osm_meta["groups"].values()),
                    max(e["retrieved_at_utc"] for e in osm_meta["groups"].values()),
                ],
                "building_footprints_included": False,
                "building_footprints_exclusion_reason": osm_meta.get("building_footprints_excluded_reason"),
                "processing_summary_highlights": {
                    k: v for k, v in (osm_summary or {}).items() if k not in {"notes_by_group"}
                },
                "raw_cache_files": osm_raw_files,
            },
            "weather": {
                "source": weather_meta["source"],
                "endpoint": weather_meta["endpoint"],
                "attribution": weather_meta["attribution"],
                "user_agent": weather_meta["user_agent"],
                "requested_start_date": weather_meta["requested_start_date"],
                "requested_end_date": weather_meta["requested_end_date"],
                "timezone": weather_meta["timezone"],
                "units": weather_meta["units"],
                "representative_point_lonlat": weather_meta["representative_point_lonlat"],
                "representative_point_method": weather_meta["representative_point_method"],
                "era5_land_hourly_variables": weather_meta["era5_land_hourly_variables"],
                "era5_daily_fallback_variables": weather_meta["era5_daily_fallback_variables"],
                "era5_land_daily_fallback_note": weather_meta["era5_land_daily_fallback_note"],
                "spatial_resolution_note": weather_meta["spatial_resolution_note"],
                "chunking": "Six calendar-year chunks (2020-02-08..2020-12-31, 2021..2024, 2025-01-01..2025-06-19) for each dataset.",
                "processing_summary": {
                    k: v for k, v in (weather_summary or {}).items() if k not in {"hourly_chunk_audit", "daily_chunk_audit"}
                },
                "raw_cache_files": weather_raw_files,
            },
            "alias_sensitivity": alias_summary,
            "panel": panel_summary,
        },
        "osm_attribution": osm_meta["attribution"],
        "open_meteo_settings": {
            "endpoint": weather_meta["endpoint"],
            "requested_start_date": weather_meta["requested_start_date"],
            "requested_end_date": weather_meta["requested_end_date"],
            "timezone": weather_meta["timezone"],
            "units": weather_meta["units"],
            "representative_point_lonlat": weather_meta["representative_point_lonlat"],
            "models": {
                "temperature_and_humidity_hourly": "era5_land",
                "precipitation_and_wind_daily_fallback": "era5",
            },
            "chunk_count": sum(len(v) for v in weather_meta["chunks"].values()),
        },
        "generated_outputs": generated_outputs,
    }
    write_json(REPORTS_DIR / "source_manifest.json", manifest)

    # Concise human-readable companion.
    lines = [
        "# Source Manifest — Civic Intelligence Capstone",
        "",
        f"Generated: {now}",
        "",
        "This manifest records what is known and explicitly marks what is unknown. Missing source URLs and original download dates were **not** invented.",
        "",
        "## Environment",
        "",
        f"- Python: `{manifest['environment']['python_version']}` ({manifest['environment']['python_implementation']})",
        f"- Platform: `{manifest['environment']['platform']}`",
        f"- Isolated environment: `{manifest['environment']['virtual_environment']}`",
        f"- Installed packages ({len(manifest['environment']['installed_packages'])}): "
        + ", ".join(f"`{k}=={v}`" for k, v in manifest["environment"]["installed_packages"].items()),
        "",
        "## Original raw files (read-only)",
        "",
        "| Category | File | Bytes | SHA-256 | Source URL | Retrieval date |",
        "|---|---|---:|---|---|---|",
    ]
    for rec in raw_sources:
        lines.append(
            f"| {rec['category']} | `{rec['path']}` | {rec['bytes']:,} | `{rec['sha256']}` | "
            f"unknown / not supplied | {rec['retrieval_date']} (filesystem mtime; original date unknown) |"
        )
    lines += [
        "",
        "## OSM retrieval and attribution",
        "",
        f"- Endpoint: `{osm_meta['endpoint']}`",
        f"- Attribution: {osm_meta['attribution']}",
        f"- License: {osm_meta['license']}",
        f"- Query bbox (south, west, north, east): `{osm_meta['query_bbox_south_west_north_east']}`",
        f"- Retrieval timestamps (UTC): `{min(e['retrieved_at_utc'] for e in osm_meta['groups'].values())}` to `{max(e['retrieved_at_utc'] for e in osm_meta['groups'].values())}`",
        "",
        "| Group | Elements | Raw JSON MB | Retrieved (UTC) | Overpass snapshot (UTC) | Cache file |",
        "|---|---:|---:|---|---|---|",
    ]
    for rec in osm_raw_files:
        lines.append(
            f"| {rec['group']} | {rec['element_count']:,} | {rec['raw_json_bytes']/1e6:.1f} | "
            f"{rec['retrieved_at_utc']} | {rec['overpass_timestamp_osm_base']} | `{rec['path']}` |"
        )
    lines += [
        "",
        "## Open-Meteo settings and retrieval",
        "",
        f"- Endpoint: `{weather_meta['endpoint']}`",
        f"- Period: `{weather_meta['requested_start_date']}` to `{weather_meta['requested_end_date']}`; timezone `{weather_meta['timezone']}`",
        f"- Representative point (lon, lat): `{weather_meta['representative_point_lonlat']}` — one study-area series, **not ward-specific weather**",
        f"- Units: `{weather_meta['units']}`",
        f"- Models: ERA5-Land hourly for temperature and relative humidity; ERA5 daily fallback for precipitation and wind (ERA5-Land precipitation/wind returned null from Open-Meteo during testing).",
        f"- Raw chunks cached: {len(weather_raw_files)} files under `data/raw/weather/`",
        "",
        "| Chunk | Model | Time steps | Raw nulls | Retrieved (UTC) | Response grid (lat, lon, elevation m) |",
        "|---|---|---:|---|---|---|",
    ]
    for rec in weather_raw_files:
        nulls = sum(rec["null_counts"].values())
        lines.append(
            f"| `{rec['chunk_id']}` | {rec['model']} | {rec['n_time_steps']:,} | {nulls} | "
            f"{rec['retrieved_at_utc']} | {rec['response_latitude']}, {rec['response_longitude']}, {rec['response_elevation_m']} |"
        )
    lines += [
        "",
        "## Generated output checksums",
        "",
        "| File | Bytes | SHA-256 |",
        "|---|---:|---|",
    ]
    for rec in generated_outputs:
        lines.append(f"| `{rec['path']}` | {rec['bytes']:,} | `{rec['sha256']}` |")
    lines.append("")
    (REPORTS_DIR / "source_manifest.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote reports/source_manifest.json and reports/source_manifest.md "
          f"({len(raw_sources)} raw files, {len(osm_raw_files)} OSM caches, "
          f"{len(weather_raw_files)} weather chunks, {len(generated_outputs)} generated outputs).")


if __name__ == "__main__":
    main()
