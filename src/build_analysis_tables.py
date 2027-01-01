"""Build integrated analysis tables, alignment checks, and sensitivity analysis.

Inputs are the processed tables and the raw population CSVs (read-only).
No model is trained here.

Outputs:
  data/processed/ward_features.csv
  data/processed/ward_population_alignment.csv
  data/processed/supplementary_area_road_comparison.csv
  data/processed/population_alignment_summary.json
  data/processed/alias_sensitivity_summary.json
  data/processed/alias_sensitivity_wards.csv
  data/processed/alias_sensitivity_by_year.csv
  data/processed/alias_sensitivity_correlations.csv
  data/processed/panel_ward_day.csv.gz

Run:
  .venv/bin/python src/build_analysis_tables.py
"""
from __future__ import annotations

import difflib
import json

import geopandas as gpd
import numpy as np
import pandas as pd

from common import (
    PROCESSED_DIR,
    ROOT,
    STUDY_END,
    STUDY_START,
    ensure_directories,
    load_config,
    normalise_ward_name,
    write_json,
)

WEATHER_COLUMNS = [
    "temperature_2m_mean_c", "temperature_2m_max_c", "temperature_2m_min_c",
    "relative_humidity_2m_mean_pct", "precipitation_sum_mm", "rain_sum_mm",
    "precipitation_hours", "wind_speed_10m_max_kmh",
]


def _similarity(a: str, b: str) -> float:
    return float(difflib.SequenceMatcher(None, normalise_ward_name(a), normalise_ward_name(b)).ratio())


def spearman(a, b) -> float:
    """Spearman correlation as Pearson correlation of average ranks.

    Implemented without SciPy so the project needs fewer dependencies.
    """
    left = pd.Series(a).reset_index(drop=True).rank(method="average")
    right = pd.Series(b).reset_index(drop=True).rank(method="average")
    return float(left.corr(right))


def main() -> None:
    ensure_directories()
    config = load_config()
    wards = gpd.read_file(PROCESSED_DIR / "wards_boundaries.gpkg", layer="wards_utm43n")
    wards = wards[[
        "ward_no", "kml_ward_name", "zone", "division", "subdivision",
        "assembly_constituency", "parliament_constituency",
        "area_sqkm_gis", "perimeter_km_gis", "centroid_lon", "centroid_lat",
    ]].sort_values("ward_no").reset_index(drop=True)
    assert len(wards) == 198 and wards["ward_no"].is_unique

    crosswalk = pd.read_csv(PROCESSED_DIR / "wards_crosswalk.csv", keep_default_na=False)
    counts = pd.read_csv(PROCESSED_DIR / "ward_complaint_counts.csv")
    osm = pd.read_csv(PROCESSED_DIR / "ward_osm_features.csv")
    weather = pd.read_csv(PROCESSED_DIR / "weather_daily_representative.csv")
    complaint_summary = json.loads((PROCESSED_DIR / "complaint_processing_summary.json").read_text(encoding="utf-8"))
    total_complaints = int(complaint_summary["total_rows"])

    # ------------------------------------------------------------------
    # 1. Population table 83390055 (primary, provisional use pending source)
    # ------------------------------------------------------------------
    pop_raw = pd.read_csv(ROOT / config["population"]["primary_path"], encoding="utf-8-sig")
    pop_raw["Ward Num"] = pop_raw["Ward Num"].astype(int)
    assert len(pop_raw) == 198 and set(pop_raw["Ward Num"]) == set(range(1, 199))
    pop = pop_raw.rename(columns={
        "Ward Num": "ward_no",
        "Ward Name": "pop_ward_name_raw",
        "Population": "pop_total",
        "Male": "pop_male",
        "Female": "pop_female",
        "SC Population": "pop_sc",
        "SC male": "pop_sc_male",
        "SC Female": "pop_sc_female",
        "ST Population": "pop_st",
        "ST Male": "pop_st_male",
        "ST Female": "pop_st_female",
        "Assembly constituency": "pop_assembly_constituency",
    })
    pop["pop_sex_sum_check"] = pop["pop_male"] + pop["pop_female"] - pop["pop_total"]
    pop["pop_sc_components_check"] = pop["pop_sc_male"] + pop["pop_sc_female"] - pop["pop_sc"]
    pop["pop_st_components_check"] = pop["pop_st_male"] + pop["pop_st_female"] - pop["pop_st"]
    pop_core = pop[[
        "ward_no", "pop_ward_name_raw", "pop_total", "pop_male", "pop_female",
        "pop_sc", "pop_sc_male", "pop_sc_female", "pop_st", "pop_st_male",
        "pop_st_female", "pop_assembly_constituency", "pop_sex_sum_check",
        "pop_sc_components_check", "pop_st_components_check",
    ]].copy()

    # ------------------------------------------------------------------
    # 2. Supplementary area/road CSV 3bfa8af5 (keep supplementary)
    # ------------------------------------------------------------------
    supp_raw = pd.read_csv(
        ROOT / config["population"]["supplementary_area_road_path"],
        dtype=str, keep_default_na=False, encoding="utf-8-sig",
    )
    supp_total_row = supp_raw.loc[supp_raw["Ward_No"].str.strip().str.lower() == "total"].iloc[0]
    supp = supp_raw.loc[supp_raw["Ward_No"].str.strip().str.lower() != "total"].copy()
    supp["ward_no"] = supp["Ward_No"].astype(int)
    supp["supp_area_sqkm_csv"] = pd.to_numeric(supp["Area (sq km)"].str.replace(",", ""), errors="raise")
    supp["supp_road_length_km_csv"] = pd.to_numeric(supp["Road length (kms)"].str.replace(",", ""), errors="raise")
    supp = supp.rename(columns={"Ward Name": "supp_ward_name_raw"})[
        ["ward_no", "supp_ward_name_raw", "supp_area_sqkm_csv", "supp_road_length_km_csv"]
    ]
    assert len(supp) == 198 and set(supp["ward_no"]) == set(range(1, 199))

    # ------------------------------------------------------------------
    # 3. Excluded population table 92ec504c: alignment audit only, never joined
    # ------------------------------------------------------------------
    excluded_pop = pd.read_csv(ROOT / config["population"]["excluded_path"], encoding="utf-8-sig")
    excluded_pop["Ward No."] = excluded_pop["Ward No."].astype(int)
    excluded_check = wards[["ward_no", "kml_ward_name"]].merge(
        excluded_pop.rename(columns={"Ward No.": "ward_no", "Ward Name": "excluded_ward_name_raw"}),
        on="ward_no", how="left", validate="one_to_one",
    )
    excluded_check["norm_match"] = [
        normalise_ward_name(a) == normalise_ward_name(b)
        for a, b in zip(excluded_check["kml_ward_name"], excluded_check["excluded_ward_name_raw"])
    ]
    excluded_check["similarity"] = [
        _similarity(a, b) for a, b in zip(excluded_check["kml_ward_name"], excluded_check["excluded_ward_name_raw"])
    ]

    # ------------------------------------------------------------------
    # 4. Name alignment columns for primary and supplementary tables
    # ------------------------------------------------------------------
    alignment = wards[["ward_no", "kml_ward_name"]].merge(pop_core, on="ward_no", validate="one_to_one")
    alignment = alignment.merge(supp, on="ward_no", validate="one_to_one")
    alignment["pop_name_exact"] = alignment["pop_ward_name_raw"].str.strip() == alignment["kml_ward_name"].str.strip()
    alignment["pop_name_norm_match"] = [
        normalise_ward_name(a) == normalise_ward_name(b)
        for a, b in zip(alignment["pop_ward_name_raw"], alignment["kml_ward_name"])
    ]
    alignment["pop_name_similarity"] = [
        _similarity(a, b) for a, b in zip(alignment["pop_ward_name_raw"], alignment["kml_ward_name"])
    ]
    alignment["supp_name_exact"] = alignment["supp_ward_name_raw"].str.strip() == alignment["kml_ward_name"].str.strip()
    alignment["supp_name_norm_match"] = [
        normalise_ward_name(a) == normalise_ward_name(b)
        for a, b in zip(alignment["supp_ward_name_raw"], alignment["kml_ward_name"])
    ]
    alignment["supp_name_similarity"] = [
        _similarity(a, b) for a, b in zip(alignment["supp_ward_name_raw"], alignment["kml_ward_name"])
    ]
    alignment.to_csv(PROCESSED_DIR / "ward_population_alignment.csv", index=False)

    # Supplementary comparison against independently calculated GIS values.
    wards_compare = wards[["ward_no", "kml_ward_name", "area_sqkm_gis"]].merge(osm[["ward_no", "osm_road_length_km"]], on="ward_no")
    comparison = supp.merge(wards_compare, on="ward_no", validate="one_to_one")
    comparison["area_diff_csv_minus_gis_sqkm"] = comparison["supp_area_sqkm_csv"] - comparison["area_sqkm_gis"]
    comparison["area_abs_rel_diff_pct"] = (
        comparison["area_diff_csv_minus_gis_sqkm"].abs() / comparison["area_sqkm_gis"] * 100.0
    )
    comparison["area_ratio_csv_to_gis"] = comparison["supp_area_sqkm_csv"] / comparison["area_sqkm_gis"]
    comparison["road_diff_csv_minus_osm_km"] = comparison["supp_road_length_km_csv"] - comparison["osm_road_length_km"]
    comparison["road_abs_rel_diff_pct"] = (
        comparison["road_diff_csv_minus_osm_km"].abs() / comparison["osm_road_length_km"] * 100.0
    )
    comparison["road_ratio_csv_to_osm"] = comparison["supp_road_length_km_csv"] / comparison["osm_road_length_km"]
    comparison.to_csv(PROCESSED_DIR / "supplementary_area_road_comparison.csv", index=False)

    pop_totals = {
        "population_total": int(pop["pop_total"].sum()),
        "male_total": int(pop["pop_male"].sum()),
        "female_total": int(pop["pop_female"].sum()),
        "sc_total": int(pop["pop_sc"].sum()),
        "st_total": int(pop["pop_st"].sum()),
        "max_abs_sex_sum_check": int(pop["pop_sex_sum_check"].abs().max()),
        "max_abs_sc_components_check": int(pop["pop_sc_components_check"].abs().max()),
        "max_abs_st_components_check": int(pop["pop_st_components_check"].abs().max()),
    }
    pop_summary = {
        "primary_population_file": config["population"]["primary_path"],
        "primary_provenance_status": config["population"]["provenance_status"],
        "primary_columns": list(pop_raw.columns),
        "primary_ward_rows": int(len(pop_raw)),
        "primary_name_exact_matches_at_same_ward_no": int(alignment["pop_name_exact"].sum()),
        "primary_name_normalized_matches_at_same_ward_no": int(alignment["pop_name_norm_match"].sum()),
        "primary_name_similarity_min": round(float(alignment["pop_name_similarity"].min()), 4),
        "primary_name_not_exact_rows": alignment.loc[
            ~alignment["pop_name_exact"], ["ward_no", "kml_ward_name", "pop_ward_name_raw", "pop_name_similarity"]
        ].to_dict(orient="records"),
        "primary_totals": pop_totals,
        "primary_sex_and_sc_st_checks_all_zero": bool(
            pop_totals["max_abs_sex_sum_check"] == 0
            and pop_totals["max_abs_sc_components_check"] == 0
            and pop_totals["max_abs_st_components_check"] == 0
        ),
        "primary_usable_as_ward_population": True,
        "primary_census_2011_provenance_verified": False,
        "excluded_population_file": config["population"]["excluded_path"],
        "excluded_population_rows": int(len(excluded_pop)),
        "excluded_population_name_exact_matches_at_same_ward_no": int(excluded_check["norm_match"].sum()),
        "excluded_population_similarity_median": round(float(excluded_check["similarity"].median()), 4),
        "excluded_population_used_for_joins": False,
        "excluded_population_total_population": int(excluded_pop["Total Population"].sum()),
        "supplementary_file": config["population"]["supplementary_area_road_path"],
        "supplementary_columns": list(supp_raw.columns),
        "supplementary_total_row_raw": supp_total_row.to_dict(),
        "supplementary_ward_rows": int(len(supp)),
        "supplementary_area_sum_wards_sqkm": round(float(supp["supp_area_sqkm_csv"].sum()), 4),
        "supplementary_road_length_sum_wards_km": round(float(supp["supp_road_length_km_csv"].sum()), 3),
        "supplementary_area_total_row_sqkm": float(str(supp_total_row["Area (sq km)"]).replace(",", "")),
        "supplementary_road_length_total_row_km": float(str(supp_total_row["Road length (kms)"]).replace(",", "")),
        "gis_union_area_sqkm": round(float(wards["area_sqkm_gis"].sum()), 4),
        "gis_road_length_osm_km": round(float(osm["osm_road_length_km"].sum()), 3),
        "supplementary_name_exact_matches": int(alignment["supp_name_exact"].sum()),
        "supplementary_name_similarity_min": round(float(alignment["supp_name_similarity"].min()), 4),
        "area_comparison_with_gis": {
            "csv_ward_sum_sqkm": round(float(comparison["supp_area_sqkm_csv"].sum()), 4),
            "gis_sum_sqkm": round(float(comparison["area_sqkm_gis"].sum()), 4),
            "abs_total_diff_sqkm": round(float(comparison["area_diff_csv_minus_gis_sqkm"].sum()), 4),
            "median_abs_rel_diff_pct": round(float(comparison["area_abs_rel_diff_pct"].median()), 3),
            "mean_abs_rel_diff_pct": round(float(comparison["area_abs_rel_diff_pct"].mean()), 3),
            "max_abs_rel_diff_pct": round(float(comparison["area_abs_rel_diff_pct"].max()), 3),
            "pearson_correlation": round(float(comparison["supp_area_sqkm_csv"].corr(comparison["area_sqkm_gis"])), 5),
            "spearman_correlation": round(spearman(comparison["supp_area_sqkm_csv"], comparison["area_sqkm_gis"]), 5),
        },
        "road_comparison_with_osm": {
            "csv_ward_sum_km": round(float(comparison["supp_road_length_km_csv"].sum()), 3),
            "osm_sum_km": round(float(comparison["osm_road_length_km"].sum()), 3),
            "csv_to_osm_ratio": round(float(comparison["supp_road_length_km_csv"].sum() / comparison["osm_road_length_km"].sum()), 4),
            "median_abs_rel_diff_pct": round(float(comparison["road_abs_rel_diff_pct"].median()), 3),
            "mean_abs_rel_diff_pct": round(float(comparison["road_abs_rel_diff_pct"].mean()), 3),
            "max_abs_rel_diff_pct": round(float(comparison["road_abs_rel_diff_pct"].max()), 3),
            "pearson_correlation": round(float(comparison["supp_road_length_km_csv"].corr(comparison["osm_road_length_km"])), 5),
            "spearman_correlation": round(spearman(comparison["supp_road_length_km_csv"], comparison["osm_road_length_km"]), 5),
            "note": "OSM road length includes all highway ways (residential, service, footways, paths etc.) within the study-area union; the supplementary CSV source/method/year is unknown.",
        },
        "decision": (
            "83390055 primary table is joined by ward number and used provisionally with provenance unverified. "
            "92ec504c is not used for joins. 3bfa8af5 is retained as supplementary reference only: "
            "GIS area from the selected boundary and OSM road length are the primary spatial measures; "
            "the supplementary CSV is kept in ward_features.csv with a supp_ prefix and in the comparison file for transparency."
        ),
    }
    write_json(PROCESSED_DIR / "population_alignment_summary.json", pop_summary)

    # ------------------------------------------------------------------
    # 5. Integrated ward feature table
    # ------------------------------------------------------------------
    ward_features = wards.merge(
        crosswalk[["ward_no", "complaint_ward_label", "match_basis", "alias_applied", "provisional_alias"]],
        on="ward_no", validate="one_to_one",
    ).merge(
        counts[["ward_no", "complaint_count_alias_applied", "complaint_count_alias_withheld",
                "difference_alias_minus_withheld"] + [c for c in counts.columns if c.startswith("complaints_")]],
        on="ward_no", validate="one_to_one",
    ).merge(pop_core, on="ward_no", validate="one_to_one").merge(
        supp, on="ward_no", validate="one_to_one"
    ).merge(osm.drop(columns=["kml_ward_name", "area_sqkm_gis"]), on="ward_no", validate="one_to_one")

    ward_features["pop_density_per_sqkm"] = ward_features["pop_total"] / ward_features["area_sqkm_gis"]
    ward_features["sex_ratio_females_per_1000_males"] = (
        ward_features["pop_female"] / ward_features["pop_male"] * 1000.0
    )
    ward_features["complaint_share_alias_applied"] = (
        ward_features["complaint_count_alias_applied"] / total_complaints
    )
    ward_features["complaints_per_1000_pop_alias_applied"] = (
        ward_features["complaint_count_alias_applied"] / ward_features["pop_total"] * 1000.0
    )
    ward_features["complaints_per_1000_pop_alias_withheld"] = (
        ward_features["complaint_count_alias_withheld"] / ward_features["pop_total"] * 1000.0
    )
    ward_features["population_provenance_status"] = config["population"]["provenance_status"]
    ward_features["supplementary_data_use_status"] = "supplementary_reference_only"
    # Explicit name-alignment fields for users joining later.
    pop_name_map = alignment.set_index("ward_no")[["pop_ward_name_raw", "pop_name_exact", "pop_name_similarity"]]
    supp_name_map = alignment.set_index("ward_no")[["supp_ward_name_raw", "supp_name_exact", "supp_name_similarity"]]
    for column in pop_name_map.columns:
        ward_features[column] = ward_features["ward_no"].map(pop_name_map[column])
    for column in supp_name_map.columns:
        ward_features[column] = ward_features["ward_no"].map(supp_name_map[column])
    ward_features.to_csv(PROCESSED_DIR / "ward_features.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Alias sensitivity analysis
    # ------------------------------------------------------------------
    feature_cols_for_corr = [
        "pop_total", "pop_density_per_sqkm", "area_sqkm_gis",
        "osm_road_density_km_per_sqkm", "osm_road_major_density_km_per_sqkm",
        "osm_amenity_density_per_sqkm", "osm_shop_density_per_sqkm",
        "osm_landuse_fraction", "osm_water_fraction",
    ]
    alias_counts = ward_features["complaint_count_alias_applied"].astype(float)
    strict_counts = ward_features["complaint_count_alias_withheld"].astype(float)

    def describe(series: pd.Series) -> dict[str, float]:
        return {
            "total_assigned": int(series.sum()),
            "unassigned_including_non_ward": int(total_complaints - series.sum()),
            "wards_with_zero_complaints": int((series == 0).sum()),
            "wards_with_positive_complaints": int((series > 0).sum()),
            "mean": round(float(series.mean()), 3),
            "median": round(float(series.median()), 3),
            "std": round(float(series.std(ddof=1)), 3),
            "min": float(series.min()),
            "max": float(series.max()),
            "coefficient_of_variation": round(float(series.std(ddof=1) / series.mean()), 5),
            "top_10_ward_share": round(float(series.nlargest(10).sum() / series.sum()), 5),
        }

    alias_rank = alias_counts.rank(ascending=False, method="min")
    strict_rank = strict_counts.rank(ascending=False, method="min")
    summary = {
        "scenario_definition": {
            "alias_applied": "Provisional aliases Someshwara->Atturu (ward 3) and Subedarapalya->Kadu Malleshwar Ward (ward 65) applied; NON Ward excluded.",
            "alias_withheld": "Only exact-normalized and spelling-variant mappings used; the two provisional alias labels remain unassigned; NON Ward excluded in both scenarios.",
        },
        "total_complaints_in_raw_files": total_complaints,
        "alias_applied": describe(alias_counts),
        "alias_withheld": describe(strict_counts),
        "effect_difference_alias_minus_withheld": {
            "assigned_rows": int(alias_counts.sum() - strict_counts.sum()),
            "mean": round(float(alias_counts.mean() - strict_counts.mean()), 3),
            "median": round(float(alias_counts.median() - strict_counts.median()), 3),
            "std": round(float(alias_counts.std(ddof=1) - strict_counts.std(ddof=1)), 3),
            "wards_with_zero_complaints": int((strict_counts == 0).sum() - (alias_counts == 0).sum()),
            "top_10_ward_share": round(float(alias_counts.nlargest(10).sum() / alias_counts.sum()
                                              - strict_counts.nlargest(10).sum() / strict_counts.sum()), 5),
        },
        "rank_spearman_correlation_between_scenarios": round(spearman(alias_rank, strict_rank), 6),
        "wards_changing_rank": int((alias_rank != strict_rank).sum()),
        "geographic_features_effect": "Geographic feature values are computed from the fixed 198-ward boundary and are identical in both scenarios; only the complaint linkage for wards 3 and 65 changes. See alias_sensitivity_wards.csv for their feature values.",
    }
    # Correlations between complaint counts and static features in each scenario.
    corr_rows = []
    for feature in feature_cols_for_corr:
        c_alias = spearman(alias_counts, ward_features[feature].astype(float))
        c_strict = spearman(strict_counts, ward_features[feature].astype(float))
        corr_rows.append({
            "feature": feature,
            "spearman_corr_alias_applied": round(float(c_alias), 6),
            "spearman_corr_alias_withheld": round(float(c_strict), 6),
            "difference_alias_minus_withheld": round(float(c_alias - c_strict), 6),
        })
    corr_table = pd.DataFrame(corr_rows)
    corr_table.to_csv(PROCESSED_DIR / "alias_sensitivity_correlations.csv", index=False)
    # Rate-per-1000 population correlation as well.
    rate_alias = alias_counts / ward_features["pop_total"].astype(float)
    rate_strict = strict_counts / ward_features["pop_total"].astype(float)
    summary["complaint_rate_per_1000_pop_spearman_with_pop_density"] = {
        "alias_applied": round(float(spearman(rate_alias, ward_features["pop_density_per_sqkm"].astype(float))), 6),
        "alias_withheld": round(float(spearman(rate_strict, ward_features["pop_density_per_sqkm"].astype(float))), 6),
    }

    # Detail for alias-affected wards, including their unchanged geographic features.
    alias_ward_rows = []
    for alias in config["provisional_aliases"]:
        ward_no = int(alias["kml_ward_no"])
        row = ward_features.loc[ward_features["ward_no"] == ward_no].iloc[0]
        alias_ward_rows.append({
            "complaint_ward_label": alias["complaint_label"],
            "ward_no": ward_no,
            "kml_ward_name": row["kml_ward_name"],
            "provisional_alias": True,
            "complaint_rows_alias_applied": int(row["complaint_count_alias_applied"]),
            "complaint_rows_alias_withheld": int(row["complaint_count_alias_withheld"]),
            "difference": int(row["difference_alias_minus_withheld"]),
            "share_of_all_complaints_alias_applied_pct": round(float(row["complaint_count_alias_applied"] / total_complaints * 100), 4),
            "rank_alias_applied": int(alias_rank.loc[row.name]),
            "rank_alias_withheld": "",
            "geographic_feature_values_unchanged_between_scenarios": True,
            "area_sqkm_gis": round(float(row["area_sqkm_gis"]), 4),
            "pop_total": int(row["pop_total"]),
            "pop_density_per_sqkm": round(float(row["pop_density_per_sqkm"]), 2),
            "osm_road_length_km": round(float(row["osm_road_length_km"]), 3),
            "osm_road_density_km_per_sqkm": round(float(row["osm_road_density_km_per_sqkm"]), 3),
            "osm_amenity_count": int(row["osm_amenity_count"]),
            "osm_amenity_density_per_sqkm": round(float(row["osm_amenity_density_per_sqkm"]), 3),
            "osm_shop_count": int(row["osm_shop_count"]),
            "osm_road_major_density_km_per_sqkm": round(float(row["osm_road_major_density_km_per_sqkm"]), 3),
            "osm_landuse_fraction": round(float(row["osm_landuse_fraction"]), 4),
            "osm_water_fraction": round(float(row["osm_water_fraction"]), 4),
            "complaints_per_1000_pop_alias_applied": round(float(row["complaints_per_1000_pop_alias_applied"]), 3),
        })
    alias_wards_df = pd.DataFrame(alias_ward_rows)
    alias_wards_df.to_csv(PROCESSED_DIR / "alias_sensitivity_wards.csv", index=False)

    # Yearly breakdown for alias-affected wards.
    year_rows = []
    for year in sorted(int(c.split("_")[1]) for c in counts.columns if c.startswith("complaints_")):
        year_total_alias = int(counts[f"complaints_{year}"].sum())
        for alias in config["provisional_aliases"]:
            ward_no = int(alias["kml_ward_no"])
            row = counts.loc[counts["ward_no"] == ward_no].iloc[0]
            cnt = int(row[f"complaints_{year}"])
            year_rows.append({
                "complaint_ward_label": alias["complaint_label"],
                "ward_no": ward_no,
                "kml_ward_name": alias["kml_ward_name"],
                "year": year,
                "rows_alias_applied": cnt,
                "rows_alias_withheld": 0,
                "difference": cnt,
                "share_of_that_year_total_alias_applied_pct": round(cnt / year_total_alias * 100.0, 4) if year_total_alias else np.nan,
                "year_total_alias_applied": year_total_alias,
            })
    pd.DataFrame(year_rows).to_csv(PROCESSED_DIR / "alias_sensitivity_by_year.csv", index=False)
    summary["top_10_ward_share_by_scenario"] = {
        "alias_applied": summary["alias_applied"]["top_10_ward_share"],
        "alias_withheld": summary["alias_withheld"]["top_10_ward_share"],
    }
    summary["correlations"] = corr_rows
    write_json(PROCESSED_DIR / "alias_sensitivity_summary.json", summary)

    # ------------------------------------------------------------------
    # 7. Modeling-ready ward-day panel (no model training)
    # ------------------------------------------------------------------
    dates = pd.date_range(STUDY_START, STUDY_END, freq="D").strftime("%Y-%m-%d")
    ward_list = sorted(ward_features["ward_no"].astype(int).unique())
    panel = pd.MultiIndex.from_product([dates, ward_list], names=["date", "ward_no"]).to_frame(index=False)
    daily = pd.read_csv(PROCESSED_DIR / "complaint_daily_ward_counts.csv.gz")
    panel = panel.merge(daily, on=["date", "ward_no"], how="left")
    panel["complaint_count_alias_applied"] = panel["complaint_count_alias_applied"].fillna(0).astype(int)
    panel["complaint_count_alias_withheld"] = panel["complaint_count_alias_withheld"].fillna(0).astype(int)
    panel = panel.merge(weather[["date"] + WEATHER_COLUMNS], on="date", how="left", validate="many_to_one")
    static_cols = [
        "ward_no", "area_sqkm_gis", "pop_total", "pop_density_per_sqkm",
        "osm_road_density_km_per_sqkm", "osm_road_major_density_km_per_sqkm",
        "osm_amenity_density_per_sqkm", "osm_shop_density_per_sqkm",
        "osm_landuse_fraction", "osm_water_fraction", "alias_applied", "provisional_alias",
    ]
    panel = panel.merge(ward_features[static_cols], on="ward_no", how="left", validate="many_to_one")
    panel = panel.sort_values(["ward_no", "date"]).reset_index(drop=True)
    panel.to_csv(PROCESSED_DIR / "panel_ward_day.csv.gz", index=False, compression="gzip")

    # Panel consistency checks.
    assert len(panel) == len(dates) * len(ward_list)
    assert int(panel["complaint_count_alias_applied"].sum()) == int(alias_counts.sum())
    assert int(panel["complaint_count_alias_withheld"].sum()) == int(strict_counts.sum())
    assert panel[WEATHER_COLUMNS].notna().all().all()
    write_json(PROCESSED_DIR / "panel_build_summary.json", {
        "rows": int(len(panel)),
        "wards": int(len(ward_list)),
        "dates": int(len(dates)),
        "date_min": dates.min(),
        "date_max": dates.max(),
        "complaint_count_alias_applied_sum": int(panel["complaint_count_alias_applied"].sum()),
        "complaint_count_alias_withheld_sum": int(panel["complaint_count_alias_withheld"].sum()),
        "weather_note": "All ward-day rows carry the same daily representative weather series for that date. It is NOT ward-specific weather.",
        "weather_columns": WEATHER_COLUMNS,
        "columns": list(panel.columns),
        "zero_complaint_ward_days": int((panel["complaint_count_alias_applied"] == 0).sum()),
    })

    print(json.dumps(pop_summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))
    print(f"panel rows: {len(panel):,}; columns: {len(panel.columns)}")


if __name__ == "__main__":
    main()
