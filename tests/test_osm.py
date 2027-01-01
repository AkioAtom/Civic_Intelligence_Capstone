"""Validation of OSM extraction metadata and ward-level feature calculations."""
from __future__ import annotations

import gzip
import hashlib
import json

import numpy as np
import pandas as pd
import pytest


def test_osm_download_metadata_and_cache(root):
    osm_dir = root / "data" / "raw" / "osm"
    metadata = json.loads((osm_dir / "retrieval_metadata.json").read_text())
    assert set(metadata["groups"]) == {
        "roads", "landuse", "amenity", "shop", "leisure", "natural_water", "transport"
    }
    assert "OpenStreetMap" in metadata["attribution"] and "ODbL" in metadata["license"]
    assert metadata["query_bbox_south_west_north_east"] == [12.834012, 77.460103, 13.143666, 77.784051]
    for group, entry in metadata["groups"].items():
        raw_path = osm_dir / f"osm_{group}.json.gz"
        assert raw_path.exists(), group
        raw = gzip.decompress(raw_path.read_bytes())
        assert hashlib.sha256(raw).hexdigest() == entry["sha256_raw_json"]
        payload = json.loads(raw)
        assert payload["elements"]
        assert entry["element_count"] == len(payload["elements"])
        assert entry["overpass_timestamp_osm_base"]
        assert entry["retrieved_at_utc"]
        assert "openstreetmap" in (entry.get("overpass_copyright") or "").lower()
        assert str(entry["raw_cache_file"]).startswith("data/raw/osm/")


def test_osm_processing_summary_and_coverage(processed):
    summary = json.loads((processed / "osm_processing_summary.json").read_text())
    assert summary["ward_count"] == 198
    assert summary["all_groups_present"] is True
    assert len(summary["groups_processed"]) == 7
    assert summary["building_footprints_included"] is False
    assert "ODbL" in summary["attribution"]
    # Sum consistency with ward table.
    ward = pd.read_csv(processed / "ward_osm_features.csv")
    assert len(ward) == 198 and ward["ward_no"].is_unique
    assert summary["total_osm_road_length_km"] == pytest.approx(ward["osm_road_length_km"].sum(), abs=0.01)
    assert summary["total_osm_landuse_area_km2"] == pytest.approx(ward["osm_landuse_area_km2"].sum(), abs=0.01)
    assert summary["total_osm_water_area_km2"] == pytest.approx(ward["osm_water_area_km2"].sum(), abs=0.01)
    assert summary["total_osm_amenity_count"] == int(ward["osm_amenity_count"].sum())
    assert summary["total_osm_amenity_count"] == 26012
    assert summary["total_osm_shop_count"] == 11499
    assert summary["total_osm_bus_stop_count"] == 4726
    coverage = pd.read_csv(processed / "osm_group_coverage.csv")
    assert len(coverage) == 7
    assert (coverage["raw_elements"] > 0).all()
    assert (coverage["features_clipped_to_union"] > 0).all()
    assert (coverage["features_clipped_to_union"] <= coverage["raw_elements"]).all()
    assert (ward["osm_groups_processed"] == 7).all()
    assert (ward["osm_feature_extraction_complete"].astype(str).str.lower() == "true").all()
    assert (ward["osm_building_footprints_included"].astype(str).str.lower() == "false").all()


def test_osm_no_double_counting_and_metric_integrity(processed):
    ward = pd.read_csv(processed / "ward_osm_features.csv")
    summary = json.loads((processed / "osm_processing_summary.json").read_text())
    notes = summary["notes_by_group"]
    count_cols = {
        "landuse": "osm_landuse_count",
        "amenity": "osm_amenity_count",
        "shop": "osm_shop_count",
        "leisure": "osm_leisure_count",
        "natural_water": "osm_water_feature_count",
        "transport": "osm_transport_count",
    }
    for group, column in count_cols.items():
        assert (ward[column] >= 0).all()
        assert int(ward[column].sum()) == int(notes[group]["assigned_counts"]), group
    # Every count-metric column is integer-like.
    int_like = [c for c in ward.columns if c.endswith("_count")]
    for column in int_like:
        assert (ward[column] >= 0).all()
        assert (ward[column] == ward[column].round()).all(), column
    # Road/area metrics are non-negative and sum to the clipped overlay totals.
    for column in ["osm_road_length_km", "osm_road_length_major_km", "osm_landuse_area_km2",
                   "osm_water_area_km2", "osm_waterway_length_km", "osm_leisure_green_area_km2"]:
        assert (ward[column] >= 0).all()
        assert ward[column].notna().all()
    assert ward["osm_road_length_km"].sum() == pytest.approx(
        notes["roads"]["clipped_total_length_km"], abs=0.01
    )
    assert ward["osm_landuse_area_km2"].sum() == pytest.approx(
        notes["landuse"]["clipped_landuse_area_km2"], abs=0.01
    )
    assert ward["osm_water_area_km2"].sum() == pytest.approx(
        notes["natural_water"]["clipped_water_area_km2"], abs=0.01
    )
    assert ward["osm_waterway_length_km"].sum() == pytest.approx(
        notes["natural_water"]["clipped_waterway_length_km"], abs=0.01
    )
    assert ward["osm_leisure_green_area_km2"].sum() == pytest.approx(
        notes["leisure"]["clipped_green_area_km2"], abs=0.01
    )
    # Density identities.
    assert np.allclose(
        ward["osm_road_density_km_per_sqkm"], ward["osm_road_length_km"] / ward["area_sqkm_gis"],
        rtol=1e-9, atol=1e-9,
    )
    assert np.allclose(
        ward["osm_water_fraction"], ward["osm_water_area_km2"] / ward["area_sqkm_gis"],
        rtol=1e-9, atol=1e-9,
    )
    # All wards have road coverage; every group has genuine non-zero features.
    assert (ward["osm_road_length_km"] > 0).all()
    for column in ["osm_landuse_area_km2", "osm_amenity_count", "osm_shop_count",
                   "osm_water_feature_count", "osm_transport_count"]:
        assert ward[column].sum() > 0, column


def test_osm_relations_that_could_not_build_polygons_are_documented(processed):
    coverage = pd.read_csv(processed / "osm_group_coverage.csv").set_index("group")
    # Skipped transport route relations are non-polygon relations (not stops),
    # and are documented as skipped instead of silently counted.
    skipped_transport = coverage.loc["transport"].get("skipped_relation_no_buildable_polygon", 0)
    assert int(skipped_transport) > 0
    assert int(coverage.loc["transport", "raw_elements"]) > int(coverage.loc["transport", "parsed_features"])
