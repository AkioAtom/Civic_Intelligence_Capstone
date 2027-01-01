"""Process cached OSM extracts into ward-level geographic features.

This script is local-only: it reads the cached Overpass JSON downloaded by
``download_osm.py`` and the selected 198-ward boundary, clips features to the
study-area union, and computes one row per KML ward.

Counting rules (no double counting across wards)
------------------------------------------------
* Lines and polygons (road length, landuse/leisure/water area): exact geometric
  intersection with each ward polygon, summed in EPSG:32643 metres.
* Counts (POIs, landuse polygons, water bodies, transport stops): each feature
  is assigned to exactly one ward using a point representative (node itself,
  or polygon/line representative point). Features are spatially joined with
  ``within``; any feature whose representative point falls exactly on a ward
  boundary is assigned to the single nearest ward. Features outside the
  study-area union are dropped before counting.
* An element carrying multiple tags (e.g. a node with amenity=pharmacy and
  shop=chemist) can contribute to both an amenity count and a shop count;
  category counts are tag-based, not mutually exclusive.

Inputs:
  data/raw/osm/osm_<group>.json.gz + retrieval_metadata.json
  data/processed/wards_boundaries.gpkg (layer wards_utm43n)

Outputs:
  data/processed/ward_osm_features.csv
  data/processed/osm_group_coverage.csv
  data/processed/osm_processing_summary.json

Run:
  .venv/bin/python src/process_osm.py
"""
from __future__ import annotations

import gzip
import json
import time
from collections import defaultdict
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely import make_valid
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from common import (
    OSM_RAW_DIR,
    PROCESSED_DIR,
    PROJECTED_CRS,
    WGS84_CRS,
    ensure_directories,
    write_json,
)

GROUPS = ["roads", "landuse", "amenity", "shop", "leisure", "natural_water", "transport"]

# Tag keys retained for classification. Keeping only these avoids carrying
# hundreds of rarely used OSM tags in memory.
TAG_KEYS = [
    "highway", "railway", "amenity", "shop", "leisure", "landuse", "natural",
    "waterway", "water", "public_transport", "tourism", "historic", "office",
    "healthcare", "education", "emergency", "craft", "man_made", "place",
    "aeroway", "barrier", "bus", "name",
]

AREA_KEYS = {
    "building", "landuse", "leisure", "amenity", "shop", "tourism", "historic",
    "office", "craft", "healthcare", "education", "emergency", "military",
    "place", "natural", "water", "waterway", "public_transport", "railway",
    "aeroway", "man_made",
}
NON_AREA_NATURAL = {"coastline", "cliff", "ridge", "arete", "tree_row", "earth_bank"}
NON_AREA_WATERWAY = {"stream", "river", "canal", "drain", "ditch", "fairway"}

MAJOR_ROAD_VALUES = {
    "motorway", "trunk", "primary", "secondary", "tertiary",
    "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link",
}
LOCAL_ROAD_VALUES = {"residential", "living_street", "service", "unclassified", "track", "road"}
PEDESTRIAN_ROAD_VALUES = {"footway", "path", "cycleway", "pedestrian", "steps", "bridleway", "corridor"}

WASTE_AMENITY_VALUES = {
    "waste_basket", "waste_disposal", "waste_transfer_station", "recycling",
    "sanitary_dump", "waste_dump_site",
}
HEALTH_AMENITY_VALUES = {
    "hospital", "clinic", "doctors", "dentist", "pharmacy", "health_post",
    "veterinary", "social_facility", "nursing_home", "medical_lab",
}
EDUCATION_AMENITY_VALUES = {
    "school", "college", "university", "kindergarten", "library", "childcare",
    "language_school", "music_school", "driving_school", "training",
}
FOOD_AMENITY_VALUES = {
    "restaurant", "cafe", "fast_food", "food_court", "bar", "pub", "biergarten",
    "ice_cream", "canteen",
}
PUBLIC_AMENITY_VALUES = {
    "police", "fire_station", "townhall", "post_office", "community_centre",
    "toilets", "place_of_worship", "bank", "atm", "courthouse", "prison",
    "public_building", "embassy", "fuel", "car_wash", "parking", "bicycle_parking",
    "bus_station", "taxi", "ferry_terminal", "bench", "shelter", "drinking_water",
}
LEISURE_GREEN_VALUES = {
    "park", "garden", "playground", "nature_reserve", "recreation_ground",
    "dog_park", "common", "pitch",
}
LANDUSE_GREEN_VALUES = {
    "forest", "grass", "meadow", "recreation_ground", "cemetery", "village_green",
    "allotments", "orchard", "vineyard", "greenfield", "farmland", "agricultural",
}
WATER_POLYGON_NATURAL = {"water", "wetland", "bay", "spring"}
WATER_POLYGON_WATERWAY = {"riverbank", "dock", "boatyard", "dam"}
WATER_POLYGON_LANDUSE = {"reservoir", "basin"}
NATURAL_GREEN_VALUES = {"wood", "forest", "scrub", "grassland", "heath", "scrubland"}


def _make_polygon_if_valid(coords: list[tuple[float, float]]) -> Polygon | None:
    if len(coords) < 4:
        return None
    if coords[0] != coords[-1]:
        coords = coords + [coords[0]]
    try:
        poly = Polygon(coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        return poly if not poly.is_empty and poly.geom_type in ("Polygon", "MultiPolygon") else None
    except Exception:  # noqa: BLE001
        return None


def _relation_polygon(members: list[dict[str, Any]]):
    """Build a (multi)polygon from Overpass relation members that carry geometry."""
    outer_lines: list[LineString] = []
    inner_lines: list[LineString] = []
    for member in members:
        if member.get("type") != "way" or "geometry" not in member:
            continue
        coords = [
            (float(pt["lon"]), float(pt["lat"]))
            for pt in member["geometry"]
            if pt is not None and "lon" in pt and "lat" in pt
        ]
        if len(coords) < 2:
            continue
        line = LineString(coords)
        if member.get("role") == "inner":
            inner_lines.append(line)
        else:
            outer_lines.append(line)
    if not outer_lines:
        return None
    outer_polys = list(polygonize(unary_union(outer_lines)))
    if not outer_polys:
        return None
    geom = unary_union(outer_polys)
    if inner_lines:
        inner_polys = list(polygonize(unary_union(inner_lines)))
        if inner_polys:
            geom = geom.difference(unary_union(inner_polys))
    if geom.is_empty:
        return None
    if not geom.is_valid:
        geom = make_valid(geom)
    if geom.geom_type == "GeometryCollection":
        polys = [g for g in geom.geoms if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty]
        if not polys:
            return None
        geom = unary_union(polys)
    if geom.geom_type not in ("Polygon", "MultiPolygon") or geom.is_empty:
        return None
    return geom


def parse_elements(elements: list[dict[str, Any]], group: str) -> tuple[list[Any], list[dict[str, Any]], dict[str, int]]:
    """Convert raw Overpass elements to WGS84 geometries plus selected tags."""
    geoms: list[Any] = []
    attrs: list[dict[str, Any]] = []
    skipped: dict[str, int] = defaultdict(int)
    for element in elements:
        element_type = element.get("type")
        tags = element.get("tags") or {}
        selected = {key: tags.get(key) for key in TAG_KEYS if key in tags}
        if element_type == "node":
            if "lon" in element and "lat" in element:
                geom = Point(float(element["lon"]), float(element["lat"]))
            else:
                skipped["node_without_coordinates"] += 1
                continue
        elif element_type == "way":
            raw_geom = element.get("geometry")
            if not raw_geom or len(raw_geom) < 2:
                skipped["way_without_geometry"] += 1
                continue
            coords = [
                (float(pt["lon"]), float(pt["lat"]))
                for pt in raw_geom
                if pt is not None and "lon" in pt and "lat" in pt
            ]
            if len(coords) < 2:
                skipped["way_without_geometry"] += 1
                continue
            closed = len(coords) >= 4 and coords[0] == coords[-1]
            area_like = any(key in tags for key in AREA_KEYS)
            if tags.get("natural") in NON_AREA_NATURAL or tags.get("waterway") in NON_AREA_WATERWAY:
                area_like = False
            if group == "roads":
                area_like = False
            if closed and area_like:
                geom = _make_polygon_if_valid(coords)
                if geom is None:
                    skipped["way_invalid_polygon"] += 1
                    continue
            else:
                geom = LineString(coords)
        elif element_type == "relation":
            if not tags:
                skipped["relation_without_tags"] += 1
                continue
            geom = _relation_polygon(element.get("members") or [])
            if geom is None:
                skipped["relation_no_buildable_polygon"] += 1
                continue
        else:
            skipped["unknown_element_type"] += 1
            continue
        record = {"osm_type": element_type, "osm_id": element.get("id")}
        record.update(selected)
        geoms.append(geom)
        attrs.append(record)
    stats = {"raw_elements": len(elements), "parsed_features": len(geoms)}
    stats.update({f"skipped_{key}": int(value) for key, value in skipped.items()})
    return geoms, attrs, stats


def _to_utm_and_clip(geoms: list[Any], attrs: list[dict[str, Any]], union_utm) -> gpd.GeoDataFrame:
    """Project features to UTM 43N and clip them to the study-area union."""
    if not geoms:
        return gpd.GeoDataFrame(columns=["osm_type", "osm_id", "geometry"], crs=PROJECTED_CRS)
    gdf = gpd.GeoDataFrame(attrs, geometry=geoms, crs=WGS84_CRS).to_crs(PROJECTED_CRS)
    clipped = gdf.geometry.intersection(union_utm)
    keep = ~clipped.is_empty
    gdf = gdf.loc[keep].copy()
    gdf["geometry"] = clipped.loc[keep].values
    gdf = gdf[~gdf.geometry.is_empty].reset_index(drop=True)
    return gdf


def _assign_unique_ward(representatives: gpd.GeoDataFrame, wards: gpd.GeoDataFrame) -> pd.DataFrame:
    """Assign each representative point to exactly one ward (within, then nearest)."""
    pts = representatives[["geometry"]].copy()
    pts["_feature_idx"] = np.arange(len(pts))
    ward_shapes = wards[["ward_no", "geometry"]]
    joined = gpd.sjoin(pts, ward_shapes, how="inner", predicate="within")
    assigned = joined.drop_duplicates("_feature_idx").set_index("_feature_idx")["ward_no"]
    all_idx = pd.Index(range(len(pts)))
    unmatched = all_idx.difference(assigned.index)
    if len(unmatched):
        # Features whose representative point lies exactly on a ward boundary
        # are assigned to the single nearest ward, never duplicated.
        nearest = gpd.sjoin_nearest(pts.loc[unmatched], ward_shapes, how="left", distance_col="_distance")
        nearest = nearest.drop_duplicates("_feature_idx").set_index("_feature_idx")["ward_no"]
        assigned = pd.concat([assigned, nearest])
    result = pd.DataFrame({"_feature_idx": all_idx})
    result["ward_no"] = result["_feature_idx"].map(assigned)
    result["was_nearest_fallback"] = result["_feature_idx"].isin(unmatched)
    if result["ward_no"].isna().any():
        raise ValueError("Some features could not be assigned to a ward even by nearest join.")
    result["ward_no"] = result["ward_no"].astype(int)
    return result


def _counts_by_ward(
    features: gpd.GeoDataFrame,
    wards: gpd.GeoDataFrame,
    flag_columns: list[str],
) -> tuple[pd.DataFrame, int]:
    """Count flagged features per ward using one representative point per feature."""
    if len(features) == 0:
        return pd.DataFrame(columns=flag_columns), 0
    flags = features[flag_columns].fillna(0).astype("int64").reset_index(drop=True)
    reps = gpd.GeoDataFrame(flags, geometry=features.geometry.representative_point().values, crs=PROJECTED_CRS)
    assign = _assign_unique_ward(reps, wards)
    counts = reps[flag_columns].copy()
    counts["ward_no"] = assign["ward_no"].values
    grouped = counts.groupby("ward_no")[flag_columns].sum()
    fallback = int(assign["was_nearest_fallback"].sum())
    return grouped, fallback


def _overlay_measure(
    features: gpd.GeoDataFrame,
    wards: gpd.GeoDataFrame,
    geometry_types: tuple[str, ...],
    measure: str,
    value_columns: list[str],
) -> tuple[pd.DataFrame, int, float, dict[str, float]]:
    """Intersect lines/polygons with wards and sum length (km) or area (sq km).

    Returns (per-ward sums, number of input features used, total unweighted
    length/area of the subset, weighted totals per value column).
    """
    subset = features[features.geometry.geom_type.isin(geometry_types)].copy()
    if len(subset) == 0:
        return pd.DataFrame(columns=value_columns), 0, 0.0, {c: 0.0 for c in value_columns}
    overlay = gpd.overlay(
        subset[["geometry"] + value_columns],
        wards[["ward_no", "geometry"]],
        how="intersection",
        keep_geom_type=True,
    )
    overlay = overlay[~overlay.geometry.is_empty].copy()
    if measure == "length":
        unit_value = overlay.geometry.length / 1000.0  # km
    elif measure == "area":
        unit_value = overlay.geometry.area / 1_000_000.0  # sq km
    else:
        raise ValueError(measure)
    overlay["_value"] = unit_value
    for column in value_columns:
        overlay[column] = overlay[column].fillna(0).astype(float) * overlay["_value"]
    grouped = overlay.groupby("ward_no")[value_columns].sum()
    clipped_total = float(overlay["_value"].sum())
    weighted_totals = {column: float(overlay[column].sum()) for column in value_columns}
    return grouped, len(subset), clipped_total, weighted_totals


def _with_flags(features: gpd.GeoDataFrame, masks: dict[str, pd.Series]) -> gpd.GeoDataFrame:
    out = features[["geometry", "osm_type", "osm_id"] + [c for c in TAG_KEYS if c in features.columns]].copy()
    for column, mask in masks.items():
        out[column] = mask.fillna(False).astype("int64").values
    return out


def _column_or_zero(grouped: pd.DataFrame, column: str) -> pd.Series:
    if grouped.empty or column not in grouped.columns:
        return pd.Series(dtype=float)
    return grouped[column]


def _add_metric(
    ward_metrics: dict[int, dict[str, float]],
    grouped: pd.DataFrame,
    column_map: dict[str, str],
) -> None:
    """Copy summed source columns from ``grouped`` into output names."""
    for ward_no, row in grouped.iterrows():
        target = ward_metrics.setdefault(int(ward_no), {})
        for source_column, output_column in column_map.items():
            target[output_column] = float(row.get(source_column, 0.0))


def main() -> None:
    start = time.time()
    ensure_directories()
    wards = gpd.read_file(PROCESSED_DIR / "wards_boundaries.gpkg", layer="wards_utm43n")
    wards = wards[["ward_no", "kml_ward_name", "area_sqkm_gis", "geometry"]].sort_values("ward_no").reset_index(drop=True)
    union_utm = gpd.read_file(PROCESSED_DIR / "wards_boundaries.gpkg", layer="study_area_union_utm43n").geometry.iloc[0]

    metadata_path = OSM_RAW_DIR / "retrieval_metadata.json"
    if not metadata_path.exists():
        raise SystemExit("OSM metadata not found. Run src/download_osm.py first.")
    with metadata_path.open(encoding="utf-8") as handle:
        osm_metadata = json.load(handle)

    ward_metrics: dict[int, dict[str, float]] = defaultdict(dict)
    coverage_rows: list[dict[str, Any]] = []
    processing_notes: dict[str, Any] = {}

    for group in GROUPS:
        raw_path = OSM_RAW_DIR / f"osm_{group}.json.gz"
        if not raw_path.exists():
            raise SystemExit(f"Missing cached OSM file: {raw_path}. Run src/download_osm.py first.")
        print(f"[{group}] parsing {raw_path.stat().st_size/1e6:.1f} MB gzip ...", flush=True)
        with gzip.open(raw_path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        elements = payload.get("elements", [])
        geoms, attrs, stats = parse_elements(elements, group)
        features = _to_utm_and_clip(geoms, attrs, union_utm)
        del geoms, attrs, payload
        geom_counts = features.geometry.geom_type.value_counts().to_dict()
        notes: dict[str, Any] = {"skipped": {k: v for k, v in stats.items() if k.startswith("skipped_")}}

        if group == "roads":
            highway = features.get("highway", pd.Series(index=features.index, dtype=object)).fillna("")
            flags = {
                "road_all": pd.Series(True, index=features.index),
                "road_major": highway.isin(MAJOR_ROAD_VALUES),
                "road_local": highway.isin(LOCAL_ROAD_VALUES),
                "road_ped": highway.isin(PEDESTRIAN_ROAD_VALUES),
            }
            flagged = _with_flags(features, flags)
            grouped, n_used, clipped_total, weighted = _overlay_measure(
                flagged, wards, ("LineString", "MultiLineString"), "length",
                ["road_all", "road_major", "road_local", "road_ped"],
            )
            _add_metric(ward_metrics, grouped, {
                "road_all": "osm_road_length_km",
                "road_major": "osm_road_length_major_km",
                "road_local": "osm_road_length_local_km",
                "road_ped": "osm_road_length_pedestrian_km",
            })
            notes.update({"measure": "intersection length (km)", "used_features": n_used,
                          "clipped_total_length_km": round(weighted["road_all"], 4),
                          "highway_value_counts_top": highway.value_counts().head(15).to_dict()})

        elif group == "landuse":
            landuse = features.get("landuse", pd.Series(index=features.index, dtype=object)).fillna("")
            flags = {
                "landuse_all": pd.Series(True, index=features.index),
                "landuse_residential": landuse.eq("residential"),
                "landuse_commercial": landuse.isin(["commercial", "retail"]),
                "landuse_industrial": landuse.isin(["industrial", "construction", "quarry"]),
                "landuse_green": landuse.isin(LANDUSE_GREEN_VALUES) | landuse.isin(["farmland", "agricultural"]),
            }
            # Area metrics: polygons only.
            poly_flags = _with_flags(features, flags)
            grouped_area, n_poly, clipped_area, weighted_area = _overlay_measure(
                poly_flags, wards, ("Polygon", "MultiPolygon"), "area",
                ["landuse_all", "landuse_residential", "landuse_commercial", "landuse_industrial", "landuse_green"],
            )
            _add_metric(ward_metrics, grouped_area, {
                "landuse_all": "osm_landuse_area_km2",
                "landuse_residential": "osm_landuse_residential_km2",
                "landuse_commercial": "osm_landuse_commercial_km2",
                "landuse_industrial": "osm_landuse_industrial_km2",
                "landuse_green": "osm_landuse_green_km2",
            })
            grouped_counts, fallback = _counts_by_ward(_with_flags(features, {"landuse_count": flags["landuse_all"]}),
                                                        wards, ["landuse_count"])
            _add_metric(ward_metrics, grouped_counts, {"landuse_count": "osm_landuse_count"})
            notes.update({"measure": "intersection area (sq km) + unique-ward representative counts",
                          "used_polygon_features": n_poly, "clipped_landuse_area_km2": round(weighted_area["landuse_all"], 4),
                          "assigned_counts": int(grouped_counts["landuse_count"].sum()),
                          "nearest_ward_fallbacks": fallback,
                          "landuse_value_counts_top": landuse.value_counts().head(12).to_dict()})

        elif group == "amenity":
            amenity = features.get("amenity", pd.Series(index=features.index, dtype=object)).fillna("")
            flags = {
                "amenity_count": pd.Series(True, index=features.index),
                "amenity_waste": amenity.isin(WASTE_AMENITY_VALUES),
                "amenity_health": amenity.isin(HEALTH_AMENITY_VALUES),
                "amenity_education": amenity.isin(EDUCATION_AMENITY_VALUES),
                "amenity_food": amenity.isin(FOOD_AMENITY_VALUES),
                "amenity_public": amenity.isin(PUBLIC_AMENITY_VALUES),
            }
            grouped, fallback = _counts_by_ward(_with_flags(features, flags), wards, list(flags))
            _add_metric(ward_metrics, grouped, {
                "amenity_count": "osm_amenity_count",
                "amenity_waste": "osm_amenity_waste_count",
                "amenity_health": "osm_amenity_health_count",
                "amenity_education": "osm_amenity_education_count",
                "amenity_food": "osm_amenity_food_count",
                "amenity_public": "osm_amenity_public_count",
            })
            notes.update({"measure": "unique-ward representative counts",
                          "assigned_counts": int(grouped["amenity_count"].sum()),
                          "nearest_ward_fallbacks": fallback,
                          "amenity_value_counts_top": amenity.value_counts().head(15).to_dict()})

        elif group == "shop":
            grouped, fallback = _counts_by_ward(
                _with_flags(features, {"shop_count": pd.Series(True, index=features.index)}), wards, ["shop_count"]
            )
            _add_metric(ward_metrics, grouped, {"shop_count": "osm_shop_count"})
            notes.update({"measure": "unique-ward representative counts",
                          "assigned_counts": int(grouped["shop_count"].sum()),
                          "nearest_ward_fallbacks": fallback})

        elif group == "leisure":
            leisure = features.get("leisure", pd.Series(index=features.index, dtype=object)).fillna("")
            green_mask = leisure.isin(LEISURE_GREEN_VALUES)
            flags = {"leisure_count": pd.Series(True, index=features.index), "park_count": green_mask}
            grouped_counts, fallback = _counts_by_ward(_with_flags(features, flags), wards, list(flags))
            _add_metric(ward_metrics, grouped_counts, {"leisure_count": "osm_leisure_count",
                                                       "park_count": "osm_leisure_green_count"})
            grouped_area, n_poly, clipped_area, weighted_area = _overlay_measure(
                _with_flags(features, {"leisure_green_area": green_mask}), wards,
                ("Polygon", "MultiPolygon"), "area", ["leisure_green_area"],
            )
            _add_metric(ward_metrics, grouped_area, {"leisure_green_area": "osm_leisure_green_area_km2"})
            notes.update({"measure": "unique-ward counts + green polygon intersection area (sq km)",
                          "used_polygon_features": n_poly, "clipped_green_area_km2": round(weighted_area["leisure_green_area"], 4),
                          "assigned_counts": int(grouped_counts["leisure_count"].sum()),
                          "nearest_ward_fallbacks": fallback,
                          "leisure_value_counts_top": leisure.value_counts().head(12).to_dict()})

        elif group == "natural_water":
            natural = features.get("natural", pd.Series(index=features.index, dtype=object)).fillna("")
            waterway = features.get("waterway", pd.Series(index=features.index, dtype=object)).fillna("")
            landuse_col = features.get("landuse", pd.Series(index=features.index, dtype=object)).fillna("")
            has_water = features.get("water", pd.Series(index=features.index, dtype=object)).notna()
            water_mask = (
                natural.isin(WATER_POLYGON_NATURAL)
                | waterway.isin(WATER_POLYGON_WATERWAY)
                | landuse_col.isin(WATER_POLYGON_LANDUSE)
                | has_water
            )
            natural_green_mask = natural.isin(NATURAL_GREEN_VALUES)
            waterway_line_mask = waterway.ne("")
            grouped_area, n_poly, clipped_water_area, weighted_area = _overlay_measure(
                _with_flags(features, {"water_area": water_mask, "natural_green_area": natural_green_mask}),
                wards, ("Polygon", "MultiPolygon"), "area", ["water_area", "natural_green_area"],
            )
            _add_metric(ward_metrics, grouped_area, {"water_area": "osm_water_area_km2",
                                                     "natural_green_area": "osm_natural_green_area_km2"})
            grouped_len, n_line, clipped_waterway_km, weighted_len = _overlay_measure(
                _with_flags(features, {"waterway_length": waterway_line_mask}),
                wards, ("LineString", "MultiLineString"), "length", ["waterway_length"],
            )
            _add_metric(ward_metrics, grouped_len, {"waterway_length": "osm_waterway_length_km"})
            features["_is_water_feature"] = (water_mask | waterway_line_mask).astype("int64")
            grouped_counts, fallback = _counts_by_ward(
                features.assign(water_feature_count=features["_is_water_feature"]), wards, ["water_feature_count"]
            )
            _add_metric(ward_metrics, grouped_counts, {"water_feature_count": "osm_water_feature_count"})
            notes.update({"measure": "water polygon area, waterway line length, unique-ward feature counts",
                          "used_water_polygon_features": n_poly, "used_waterway_features": n_line,
                          "clipped_water_area_km2": round(weighted_area["water_area"], 4),
                          "clipped_natural_green_area_km2": round(weighted_area["natural_green_area"], 4),
                          "clipped_waterway_length_km": round(weighted_len["waterway_length"], 3),
                          "assigned_water_features": int(grouped_counts["water_feature_count"].sum()),
                          "assigned_counts": int(grouped_counts["water_feature_count"].sum()),
                          "nearest_ward_fallbacks": fallback,
                          "waterway_value_counts_top": waterway.value_counts().head(10).to_dict()})

        elif group == "transport":
            public_transport = features.get("public_transport", pd.Series(index=features.index, dtype=object)).fillna("")
            railway = features.get("railway", pd.Series(index=features.index, dtype=object)).fillna("")
            highway = features.get("highway", pd.Series(index=features.index, dtype=object)).fillna("")
            bus = features.get("bus", pd.Series(index=features.index, dtype=object)).fillna("")
            bus_stop_mask = (
                highway.eq("bus_stop")
                | (public_transport.isin(["platform", "stop_position"]) & (bus.eq("yes") | public_transport.eq("platform")))
            )
            railway_mask = railway.isin(["station", "halt", "tram_stop", "subway_entrance",
                                         "train_station_entrance", "platform"])
            flags = {"transport_count": pd.Series(True, index=features.index),
                     "bus_stop_count": bus_stop_mask, "railway_count": railway_mask}
            grouped, fallback = _counts_by_ward(_with_flags(features, flags), wards, list(flags))
            _add_metric(ward_metrics, grouped, {"transport_count": "osm_transport_count",
                                                 "bus_stop_count": "osm_bus_stop_count",
                                                 "railway_count": "osm_railway_count"})
            notes.update({"measure": "unique-ward representative counts",
                          "assigned_counts": int(grouped["transport_count"].sum()),
                          "assigned_bus_stops": int(grouped["bus_stop_count"].sum()),
                          "assigned_railway_features": int(grouped["railway_count"].sum()),
                          "nearest_ward_fallbacks": fallback,
                          "railway_value_counts_top": railway.value_counts().head(10).to_dict()})

        coverage_rows.append(
            {
                "group": group,
                "raw_elements": len(elements),
                "parsed_features": stats["parsed_features"],
                "features_clipped_to_union": len(features),
                "point_features": int(geom_counts.get("Point", 0)),
                "line_features": int(geom_counts.get("LineString", 0) + geom_counts.get("MultiLineString", 0)),
                "polygon_features": int(geom_counts.get("Polygon", 0) + geom_counts.get("MultiPolygon", 0)),
                **{k: v for k, v in stats.items() if k.startswith("skipped_")},
                "retrieved_at_utc": osm_metadata["groups"].get(group, {}).get("retrieved_at_utc"),
                "overpass_timestamp_osm_base": osm_metadata["groups"].get(group, {}).get("overpass_timestamp_osm_base"),
            }
        )
        processing_notes[group] = notes
        print(f"  raw={len(elements):,} parsed={stats['parsed_features']:,} clipped={len(features):,} "
              f"types={geom_counts}", flush=True)
        del features

    # Assemble one row per KML ward. Zero means "no matching OSM feature after
    # extraction", not missing data; all seven groups cover the entire study area.
    feature_cols = [
        "osm_road_length_km", "osm_road_length_major_km", "osm_road_length_local_km",
        "osm_road_length_pedestrian_km",
        "osm_landuse_area_km2", "osm_landuse_residential_km2", "osm_landuse_commercial_km2",
        "osm_landuse_industrial_km2", "osm_landuse_green_km2", "osm_landuse_count",
        "osm_amenity_count", "osm_amenity_waste_count", "osm_amenity_health_count",
        "osm_amenity_education_count", "osm_amenity_food_count", "osm_amenity_public_count",
        "osm_shop_count",
        "osm_leisure_count", "osm_leisure_green_count", "osm_leisure_green_area_km2",
        "osm_water_area_km2", "osm_waterway_length_km", "osm_water_feature_count",
        "osm_natural_green_area_km2",
        "osm_transport_count", "osm_bus_stop_count", "osm_railway_count",
    ]
    ward_table = wards[["ward_no", "kml_ward_name", "area_sqkm_gis"]].copy()
    for column in feature_cols:
        ward_table[column] = [float(ward_metrics.get(int(w), {}).get(column, 0.0)) for w in ward_table["ward_no"]]

    # Densities per sq km of GIS-calculated ward area.
    area = ward_table["area_sqkm_gis"].replace(0, np.nan)
    ward_table["osm_road_density_km_per_sqkm"] = ward_table["osm_road_length_km"] / area
    ward_table["osm_road_major_density_km_per_sqkm"] = ward_table["osm_road_length_major_km"] / area
    ward_table["osm_amenity_density_per_sqkm"] = ward_table["osm_amenity_count"] / area
    ward_table["osm_shop_density_per_sqkm"] = ward_table["osm_shop_count"] / area
    ward_table["osm_landuse_fraction"] = ward_table["osm_landuse_area_km2"] / area
    ward_table["osm_water_fraction"] = ward_table["osm_water_area_km2"] / area
    ward_table["osm_groups_processed"] = len(GROUPS)
    ward_table["osm_building_footprints_included"] = False
    ward_table["osm_feature_extraction_complete"] = True

    # Order columns: identifiers, roads, landuse, leisure, water, amenities, shops, transport, densities, flags.
    ordered = ["ward_no", "kml_ward_name", "area_sqkm_gis"] + feature_cols + [
        "osm_road_density_km_per_sqkm", "osm_road_major_density_km_per_sqkm",
        "osm_amenity_density_per_sqkm", "osm_shop_density_per_sqkm",
        "osm_landuse_fraction", "osm_water_fraction", "osm_groups_processed",
        "osm_building_footprints_included", "osm_feature_extraction_complete",
    ]
    ward_table = ward_table[ordered].sort_values("ward_no").reset_index(drop=True)
    # Replace infinities (should not occur for valid wards) with NaN and keep
    # them visible rather than silently zero-filling.
    ward_table = ward_table.replace([np.inf, -np.inf], np.nan)
    ward_table.to_csv(PROCESSED_DIR / "ward_osm_features.csv", index=False)

    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(PROCESSED_DIR / "osm_group_coverage.csv", index=False)

    summary = {
        "groups_processed": GROUPS,
        "ward_count": int(len(ward_table)),
        "all_groups_present": len(coverage_rows) == len(GROUPS),
        "total_osm_road_length_km": round(float(ward_table["osm_road_length_km"].sum()), 3),
        "total_osm_landuse_area_km2": round(float(ward_table["osm_landuse_area_km2"].sum()), 3),
        "total_osm_water_area_km2": round(float(ward_table["osm_water_area_km2"].sum()), 3),
        "total_osm_waterway_length_km": round(float(ward_table["osm_waterway_length_km"].sum()), 3),
        "total_osm_amenity_count": int(ward_table["osm_amenity_count"].sum()),
        "total_osm_shop_count": int(ward_table["osm_shop_count"].sum()),
        "total_osm_transport_count": int(ward_table["osm_transport_count"].sum()),
        "total_osm_bus_stop_count": int(ward_table["osm_bus_stop_count"].sum()),
        "building_footprints_included": False,
        "building_footprints_exclusion_note": osm_metadata.get("building_footprints_excluded_reason"),
        "attribution": osm_metadata.get("attribution"),
        "osm_retrieval_dates_utc": {g: osm_metadata["groups"].get(g, {}).get("retrieved_at_utc") for g in GROUPS},
        "overpass_timestamps_osm_base": {g: osm_metadata["groups"].get(g, {}).get("overpass_timestamp_osm_base") for g in GROUPS},
        "notes_by_group": processing_notes,
        "processing_elapsed_seconds": round(time.time() - start, 1),
    }
    write_json(PROCESSED_DIR / "osm_processing_summary.json", summary)
    print(json.dumps({k: summary[k] for k in summary if not k.endswith("_note") and k != "notes_by_group"}, indent=2))
    print("Wrote data/processed/ward_osm_features.csv")


if __name__ == "__main__":
    main()
