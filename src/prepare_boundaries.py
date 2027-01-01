"""Prepare the selected 198-ward boundary and ward-name crosswalk.

Inputs (read-only):
  data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml
  data/raw/bbmp/*.csv (only the Ward Name column is read here)
  config/ward_aliases.json

Outputs:
  data/processed/wards_boundaries.gpkg
      layers: wards_wgs84, wards_utm43n, study_area_union_utm43n
  data/processed/wards_crosswalk.csv
  data/processed/boundary_preparation_summary.json

Run:
  .venv/bin/python src/prepare_boundaries.py
"""
from __future__ import annotations

import json

import geopandas as gpd
import pandas as pd
from shapely import make_valid

from common import (
    PROCESSED_DIR,
    PROJECTED_CRS,
    ROOT,
    WGS84_CRS,
    build_crosswalk,
    ensure_directories,
    load_config,
    parse_kml_ward_number,
    read_complaint_ward_labels,
    write_json,
)


def main() -> None:
    ensure_directories()
    config = load_config()
    boundary_path = ROOT / config["selected_boundary"]["path"]

    # Read the KML with GeoPandas. The KML Placemark <name> is 'Ward N'; the
    # ward's human-readable name is in the ExtendedData field 'Ward_Name'.
    wards = gpd.read_file(boundary_path, driver="KML")
    if wards.crs is None:
        raise ValueError("Boundary file has no CRS.")
    wards = wards.to_crs(WGS84_CRS)

    wards["ward_no"] = wards["Name"].map(parse_kml_ward_number)
    wards["kml_ward_name"] = wards["Ward_Name"].astype(str).str.replace("\u00a0", " ", regex=False).str.strip()

    expected = set(range(1, 199))
    actual = set(wards["ward_no"])
    if actual != expected:
        raise ValueError(f"Expected ward numbers 1..198, got {len(actual)} numbers; "
                         f"missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    if wards["kml_ward_name"].duplicated().any():
        raise ValueError("KML ward names are not unique.")
    if wards["ward_no"].duplicated().any():
        raise ValueError("KML ward numbers are not unique.")

    # Fix invalid geometries explicitly if any, and record the count.
    invalid_before = int((~wards.geometry.is_valid).sum())
    if invalid_before:
        wards["geometry"] = wards.geometry.map(make_valid)

    # Project to UTM 43N (metres) for area, perimeter and later spatial joins.
    wards_projected = wards.to_crs(PROJECTED_CRS)
    wards_projected["area_sqkm_gis"] = wards_projected.geometry.area / 1_000_000.0
    wards_projected["perimeter_km_gis"] = wards_projected.geometry.length / 1_000.0
    centroids_wgs84 = wards_projected.geometry.centroid.to_crs(WGS84_CRS)
    wards_projected["centroid_lon"] = centroids_wgs84.x
    wards_projected["centroid_lat"] = centroids_wgs84.y

    # Keep tidy, non-null, human-readable columns.
    keep = [
        "ward_no", "kml_ward_name", "Zone", "Division", "Subdivision",
        "Assembly__MLA__Constituency_", "Parliament__MP__Constituency",
        "area_sqkm_gis", "perimeter_km_gis", "centroid_lon", "centroid_lat",
        "geometry",
    ]
    for column in keep:
        if column not in wards_projected.columns:
            raise ValueError(f"Expected KML column missing after reading: {column}")
    wards_utm = wards_projected[keep].rename(
        columns={
            "Zone": "zone",
            "Division": "division",
            "Subdivision": "subdivision",
            "Assembly__MLA__Constituency_": "assembly_constituency",
            "Parliament__MP__Constituency": "parliament_constituency",
        }
    ).sort_values("ward_no").reset_index(drop=True)

    wards_wgs = wards_utm.to_crs(WGS84_CRS)

    # Crosswalk against complaint labels.
    complaint_label_counts = read_complaint_ward_labels()
    crosswalk = build_crosswalk(wards_wgs, complaint_label_counts, config)

    # Check that the selected boundary really contains 198 wards and 204 polygon parts.
    polygon_parts = int(sum(len(geom.geoms) if geom.geom_type == "MultiPolygon" else 1
                            for geom in wards_wgs.geometry))
    union_utm = wards_utm.geometry.union_all()
    union_valid = bool(union_utm.is_valid)
    # The overall bbox from the WGS84 union is used for the single Overpass query.
    union_wgs = gpd.GeoSeries([union_utm], crs=PROJECTED_CRS).to_crs(WGS84_CRS).iloc[0]
    bbox = [float(x) for x in union_wgs.bounds]  # minx, miny, maxx, maxy
    representative_point_utm = union_utm.representative_point()
    rep_wgs = gpd.GeoSeries([representative_point_utm], crs=PROJECTED_CRS).to_crs(WGS84_CRS).iloc[0]

    # Write outputs.
    gpkg_path = PROCESSED_DIR / "wards_boundaries.gpkg"
    if gpkg_path.exists():
        gpkg_path.unlink()
    wards_wgs.to_file(gpkg_path, layer="wards_wgs84", driver="GPKG")
    wards_utm.to_file(gpkg_path, layer="wards_utm43n", driver="GPKG")
    union_gdf = gpd.GeoDataFrame(
        {"name": ["study_area_union"], "area_sqkm_gis": [union_utm.area / 1_000_000.0]},
        geometry=[union_utm],
        crs=PROJECTED_CRS,
    )
    union_gdf.to_file(gpkg_path, layer="study_area_union_utm43n", driver="GPKG")

    crosswalk.to_csv(PROCESSED_DIR / "wards_crosswalk.csv", index=False)

    summary = {
        "boundary_file": config["selected_boundary"]["path"],
        "crs_source": str(wards.crs),
        "crs_projected": PROJECTED_CRS,
        "ward_count": int(len(wards_utm)),
        "polygon_part_count": polygon_parts,
        "invalid_geometries_repaired": invalid_before,
        "union_valid": union_valid,
        "union_area_sqkm_gis": round(float(union_utm.area / 1_000_000.0), 6),
        "bbox_lonlat_minx_miny_maxx_maxy": [round(v, 8) for v in bbox],
        "representative_point_lonlat": [round(float(rep_wgs.x), 8), round(float(rep_wgs.y), 8)],
        "crosswalk_counts": crosswalk["match_basis"].value_counts().to_dict(),
        "provisional_alias_wards": crosswalk.loc[
            crosswalk["provisional_alias"], ["ward_no", "kml_ward_name", "complaint_ward_label"]
        ].to_dict(orient="records"),
        "total_ward_area_sqkm_gis": round(float(wards_utm["area_sqkm_gis"].sum()), 6),
        "total_perimeter_km_gis": round(float(wards_utm["perimeter_km_gis"].sum()), 3),
        "complaint_labels_excluded": [x["complaint_label"] for x in config["excluded_complaint_labels"]],
    }
    write_json(PROCESSED_DIR / "boundary_preparation_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
