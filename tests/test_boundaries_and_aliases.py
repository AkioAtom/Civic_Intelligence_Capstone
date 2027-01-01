"""Validation of the selected boundary, geometry calculations, and ward crosswalk."""
from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
import pytest

from common import load_config


def test_boundary_geopackage_has_198_valid_wards(processed):
    wards_wgs = gpd.read_file(processed / "wards_boundaries.gpkg", layer="wards_wgs84")
    wards_utm = gpd.read_file(processed / "wards_boundaries.gpkg", layer="wards_utm43n")
    union = gpd.read_file(processed / "wards_boundaries.gpkg", layer="study_area_union_utm43n")
    assert len(wards_wgs) == len(wards_utm) == 198
    assert wards_wgs.crs.to_epsg() == 4326
    assert wards_utm.crs.to_epsg() == 32643
    assert sorted(wards_utm["ward_no"].tolist()) == list(range(1, 199))
    assert wards_utm["ward_no"].is_unique
    assert wards_utm["kml_ward_name"].nunique() == 198
    assert wards_utm.geometry.is_valid.all()
    assert wards_utm.geometry.notna().all()
    assert wards_utm.geometry.is_empty.sum() == 0
    assert len(union) == 1 and union.geometry.iloc[0].is_valid
    assert union.geometry.iloc[0].geom_type == "Polygon"
    # Sum of ward GIS areas must equal the union area (within tiny floating tolerance).
    assert wards_utm["area_sqkm_gis"].sum() == pytest.approx(union.geometry.iloc[0].area / 1e6, rel=1e-9)
    assert union.geometry.iloc[0].area / 1e6 == pytest.approx(711.594319, abs=1e-4)
    # 204 polygon parts across 198 wards, all three known multi-polygon wards present.
    parts = sum(len(g.geoms) if g.geom_type == "MultiPolygon" else 1 for g in wards_utm.geometry)
    assert parts == 204
    # GPKG stores geometries as MultiPolygon on read-back; multi-part means >1 part.
    multi_part = wards_utm.geometry.apply(lambda geom: len(getattr(geom, "geoms", [geom])) > 1)
    assert sorted(wards_utm.loc[multi_part, "kml_ward_name"]) == ["Hemmigepura", "Hudi", "Vasanthpura"]


def test_summary_matches_boundary(processed):
    summary = json.loads((processed / "boundary_preparation_summary.json").read_text())
    assert summary["ward_count"] == 198
    assert summary["polygon_part_count"] == 204
    assert summary["union_valid"] is True
    assert summary["invalid_geometries_repaired"] == 0
    assert summary["crosswalk_counts"] == {
        "exact_normalized": 115, "spelling_variant": 81, "provisional_alias": 2
    }
    assert summary["boundary_file"].endswith("806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml")


def test_crosswalk_is_complete_bijection_and_preserves_labels(processed):
    crosswalk = pd.read_csv(processed / "wards_crosswalk.csv", keep_default_na=False)
    assert len(crosswalk) == 198
    assert crosswalk["ward_no"].is_unique and crosswalk["complaint_ward_label"].is_unique
    assert set(crosswalk["ward_no"]) == set(range(1, 199))
    assert crosswalk["match_basis"].value_counts().to_dict() == {
        "exact_normalized": 115, "spelling_variant": 81, "provisional_alias": 2
    }
    # Provisional aliases are exactly the two approved labels and are flagged.
    aliases = crosswalk[crosswalk["provisional_alias"].astype(str).str.lower() == "true"]
    got = dict(zip(aliases["complaint_ward_label"], zip(aliases["ward_no"], aliases["kml_ward_name"])))
    assert got == {"Someshwara": (3, "Atturu"), "Subedarapalya": (65, "Kadu Malleshwar Ward")}
    # Strict scenario leaves alias wards without a label; non-alias wards keep one.
    alias_rows = crosswalk[crosswalk["alias_applied"].astype(str).str.lower() == "true"]
    assert (alias_rows["strict_complaint_ward_label"] == "").all()
    other_rows = crosswalk[crosswalk["alias_applied"].astype(str).str.lower() != "true"]
    assert (other_rows["strict_complaint_ward_label"] == other_rows["complaint_ward_label"]).all()
    assert len(other_rows) == 196
    # Original complaint labels remain untouched in the label table.
    labels = pd.read_csv(processed / "complaint_ward_label_counts.csv", keep_default_na=False)
    assert len(labels) == 199
    assert "Someshwara" in set(labels["complaint_ward_label"])
    assert "Subedarapalya" in set(labels["complaint_ward_label"])
    assert "NON Ward" in set(labels["complaint_ward_label"])
    assert labels.loc[labels["complaint_ward_label"] == "NON Ward", "mapping_status"].iloc[0] == "excluded_non_ward"


def test_alias_config_is_separate_and_marks_provisional():
    config = load_config()
    assert config["selected_boundary"]["ward_count"] == 198
    assert config["selected_boundary"]["path"].endswith("806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml")
    aliases = config["provisional_aliases"]
    assert len(aliases) == 2
    for alias in aliases:
        assert alias["status"] == "provisional"
        assert alias["not_officially_verified"] is True
        assert alias["evidence"], "Alias evidence must be recorded."
    assert config["population"]["provenance_status"] == "unverified_census_year"
    assert config["population"]["primary_path"].endswith("83390055-d933-420f-82b7-608e139336c2.csv")
