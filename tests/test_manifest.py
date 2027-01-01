"""Validation of the reproducibility manifest and its checksums."""
from __future__ import annotations

import gzip
import hashlib
import json


def test_manifest_raw_sources_and_unknown_provenance(root):
    manifest = json.loads((root / "reports" / "source_manifest.json").read_text())
    raw = {rec["path"]: rec for rec in manifest["raw_sources"]}
    assert len(raw) == 12
    for relative_path, rec in raw.items():
        data = (root / relative_path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == rec["sha256"], relative_path
        assert rec["bytes"] == len(data)
        # URLs and original download dates were not supplied; they must not be invented.
        assert rec["source_url"] is None
        assert "unknown" in rec["source_url_status"]
        assert "filesystem modification date" in rec["retrieval_date_basis"]
    assert manifest["raw_files_modified"] is False
    assert manifest["model_trained"] is False
    env = manifest["environment"]
    assert env["python_version"].startswith("3.14")
    for package in ["pandas", "geopandas", "shapely", "osmnx", "pyproj", "pytest", "requests"]:
        assert package in env["installed_packages"]


def test_manifest_osm_settings_and_cache_checksums(root):
    manifest = json.loads((root / "reports" / "source_manifest.json").read_text())
    osm = manifest["processing_parameters"]["osm"]
    assert "overpass-api.de" in osm["endpoint"]
    assert "OpenStreetMap" in manifest["osm_attribution"]
    assert "ODbL" in manifest["osm_attribution"]
    assert set(osm["groups"]) == {"roads", "landuse", "amenity", "shop", "leisure", "natural_water", "transport"}
    assert osm["query_bbox_south_west_north_east"] == [12.834012, 77.460103, 13.143666, 77.784051]
    assert osm["building_footprints_included"] is False
    assert len(osm["raw_cache_files"]) == 7
    for rec in osm["raw_cache_files"]:
        path = root / rec["path"]
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
        raw = gzip.decompress(path.read_bytes())
        assert hashlib.sha256(raw).hexdigest() == rec["sha256_raw_json"]
        assert rec["retrieved_at_utc"] and rec["overpass_timestamp_osm_base"]
        assert "openstreetmap" in rec["overpass_copyright"].lower()


def test_manifest_open_meteo_settings_and_cache_checksums(root):
    manifest = json.loads((root / "reports" / "source_manifest.json").read_text())
    settings = manifest["open_meteo_settings"]
    assert "archive-api.open-meteo.com" in settings["endpoint"]
    assert settings["requested_start_date"] == "2020-02-08"
    assert settings["requested_end_date"] == "2025-06-19"
    assert settings["timezone"] == "Asia/Kolkata"
    assert settings["units"]["temperature"] == "degC"
    assert settings["units"]["precipitation"] == "mm"
    assert settings["units"]["wind_speed"] == "km/h"
    assert settings["representative_point_lonlat"] == [77.62261029, 12.98829098]
    assert settings["models"] == {
        "temperature_and_humidity_hourly": "era5_land",
        "precipitation_and_wind_daily_fallback": "era5",
    }
    assert settings["chunk_count"] == 12
    weather = manifest["processing_parameters"]["weather"]
    assert "not ward-specific" in weather["spatial_resolution_note"].lower()
    assert "ERA5-Land" in weather["era5_land_daily_fallback_note"]
    assert len(weather["raw_cache_files"]) == 12
    for rec in weather["raw_cache_files"]:
        path = root / rec["path"]
        assert path.exists()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"]
        raw = gzip.decompress(path.read_bytes())
        assert hashlib.sha256(raw).hexdigest() == rec["sha256_raw_json"]
        assert rec["retrieved_at_utc"]
        assert rec["request_params"]["timezone"] == "Asia/Kolkata"
        assert rec["request_params"]["models"] in {"era5", "era5_land"}


def test_manifest_processing_parameters_and_output_checksums(root):
    manifest = json.loads((root / "reports" / "source_manifest.json").read_text())
    params = manifest["processing_parameters"]
    aliases = params["provisional_aliases"]
    assert {a["complaint_label"]: a["kml_ward_no"] for a in aliases} == {"Someshwara": 3, "Subedarapalya": 65}
    assert all(a["status"] == "provisional" and a["not_officially_verified"] for a in aliases)
    assert params["population_policy"]["provenance_status"] == "unverified_census_year"
    assert params["population_policy"]["alignment_summary"]["excluded_population_used_for_joins"] is False
    assert params["study_period"]["start_date"] == "2020-02-08"
    assert params["study_period"]["end_date"] == "2025-06-19"

    outputs = manifest["generated_outputs"]
    assert len(outputs) > 20
    paths = {rec["path"] for rec in outputs}
    expected_core = {
        "data/processed/wards_boundaries.gpkg",
        "data/processed/wards_crosswalk.csv",
        "data/processed/ward_complaint_counts.csv",
        "data/processed/ward_osm_features.csv",
        "data/processed/weather_daily_representative.csv",
        "data/processed/ward_features.csv",
        "data/processed/panel_ward_day.csv.gz",
        "data/processed/alias_sensitivity_summary.json",
        "data/processed/population_alignment_summary.json",
    }
    assert expected_core.issubset(paths)
    for rec in outputs:
        path = root / rec["path"]
        assert path.exists(), rec["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rec["sha256"], rec["path"]
