"""Validation of integrated ward features, population alignment, and panel."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest


def test_population_alignment_and_totals(processed):
    summary = json.loads((processed / "population_alignment_summary.json").read_text())
    assert summary["primary_ward_rows"] == 198
    assert summary["primary_name_exact_matches_at_same_ward_no"] == 196
    assert summary["primary_name_similarity_min"] >= 0.9
    mismatch_wards = sorted(row["ward_no"] for row in summary["primary_name_not_exact_rows"])
    assert mismatch_wards == [46, 119]
    assert summary["primary_totals"]["population_total"] == 8443675
    assert summary["primary_totals"]["male_total"] == 4391723
    assert summary["primary_totals"]["female_total"] == 4051952
    assert summary["primary_totals"]["sc_total"] == 960327
    assert summary["primary_totals"]["st_total"] == 154938
    assert summary["primary_sex_and_sc_st_checks_all_zero"] is True
    assert summary["primary_census_2011_provenance_verified"] is False
    assert summary["primary_provenance_status"] == "unverified_census_year"
    assert summary["excluded_population_used_for_joins"] is False
    assert summary["excluded_population_name_exact_matches_at_same_ward_no"] == 9
    assert summary["excluded_population_total_population"] == 8443675

    alignment = pd.read_csv(processed / "ward_population_alignment.csv")
    assert len(alignment) == 198
    assert alignment["ward_no"].is_unique
    assert alignment["pop_total"].sum() == 8443675
    assert alignment["pop_name_similarity"].min() >= 0.9


def test_supplementary_area_road_comparison(processed):
    summary = json.loads((processed / "population_alignment_summary.json").read_text())
    area = summary["area_comparison_with_gis"]
    road = summary["road_comparison_with_osm"]
    assert summary["supplementary_ward_rows"] == 198
    assert summary["supplementary_area_sum_wards_sqkm"] == 709.1
    assert summary["supplementary_road_length_sum_wards_km"] == 13478.0
    assert summary["supplementary_area_total_row_sqkm"] == 709.49
    assert summary["supplementary_road_length_total_row_km"] == 13483.0
    assert summary["gis_union_area_sqkm"] == pytest.approx(711.5943, abs=1e-4)
    assert area["csv_ward_sum_sqkm"] == 709.1
    assert area["gis_sum_sqkm"] == pytest.approx(711.5943, abs=1e-4)
    assert area["pearson_correlation"] > 0.99
    assert area["median_abs_rel_diff_pct"] < 5
    assert road["csv_ward_sum_km"] == 13478.0
    assert road["osm_sum_km"] == pytest.approx(18528.28, abs=0.01)
    assert road["csv_to_osm_ratio"] == pytest.approx(0.7274, abs=1e-3)
    assert road["pearson_correlation"] > 0.9
    assert "supplementary reference only" in summary["decision"]
    comparison = pd.read_csv(processed / "supplementary_area_road_comparison.csv")
    assert len(comparison) == 198
    assert comparison["ward_no"].is_unique
    assert comparison["area_abs_rel_diff_pct"].max() > 10  # flagged for transparency
    # Supplementary area/road columns are retained in the ward feature table.
    ward = pd.read_csv(processed / "ward_features.csv")
    assert {"supp_area_sqkm_csv", "supp_road_length_km_csv"}.issubset(ward.columns)
    assert (ward["supplementary_data_use_status"] == "supplementary_reference_only").all()


def test_ward_features_integration(processed):
    ward = pd.read_csv(processed / "ward_features.csv")
    assert len(ward) == 198 and ward["ward_no"].is_unique
    assert set(ward["ward_no"]) == set(range(1, 199))
    assert ward["pop_total"].sum() == 8443675
    assert np.allclose(ward["pop_density_per_sqkm"], ward["pop_total"] / ward["area_sqkm_gis"], rtol=1e-12, atol=1e-9)
    assert ward["complaint_count_alias_applied"].sum() == 766646
    assert ward["complaint_count_alias_withheld"].sum() == 753232
    assert ward["complaint_share_alias_applied"].sum() == pytest.approx(766646 / 766648)
    assert (ward["population_provenance_status"] == "unverified_census_year").all()
    # Key OSM columns carried over unchanged.
    osm = pd.read_csv(processed / "ward_osm_features.csv")
    merged = ward.merge(osm[["ward_no", "osm_road_length_km", "osm_amenity_count"]], on="ward_no", suffixes=("", "_osm"))
    assert np.allclose(merged["osm_road_length_km"], merged["osm_road_length_km_osm"])
    # Alias wards carry provisional flags and their geographic feature values.
    alias_rows = ward[ward["provisional_alias"].astype(str).str.lower() == "true"].set_index("ward_no")
    assert set(alias_rows.index) == {3, 65}
    assert alias_rows.loc[3, "kml_ward_name"] == "Atturu"
    assert alias_rows.loc[65, "kml_ward_name"] == "Kadu Malleshwar Ward"
    assert alias_rows["osm_road_length_km"].gt(0).all()


def test_ward_day_panel(processed):
    panel = pd.read_csv(processed / "panel_ward_day.csv.gz")
    assert len(panel) == 198 * 1959 == 387882
    assert panel["ward_no"].nunique() == 198
    assert panel["date"].nunique() == 1959
    assert panel.duplicated(["date", "ward_no"]).sum() == 0
    assert panel["complaint_count_alias_applied"].sum() == 766646
    assert panel["complaint_count_alias_withheld"].sum() == 753232
    assert (panel["complaint_count_alias_applied"] >= 0).all()
    weather_cols = [
        "temperature_2m_mean_c", "temperature_2m_max_c", "temperature_2m_min_c",
        "relative_humidity_2m_mean_pct", "precipitation_sum_mm", "rain_sum_mm",
        "precipitation_hours", "wind_speed_10m_max_kmh",
    ]
    assert panel[weather_cols].notna().all().all()
    # Weather is one study-area representative series repeated for every ward
    # on a date, NOT ward-specific weather.
    per_date_unique = panel.groupby("date")["temperature_2m_mean_c"].nunique()
    assert (per_date_unique == 1).all()
    # Daily weather matches the weather table exactly.
    weather = pd.read_csv(processed / "weather_daily_representative.csv")
    merged = panel[["date"] + weather_cols].drop_duplicates("date").merge(weather[["date"] + weather_cols], on="date", suffixes=("", "_w"))
    for column in weather_cols:
        assert np.allclose(merged[column], merged[column + "_w"])
    # Static features are constant within a ward.
    assert (panel.groupby("ward_no")["pop_total"].nunique() == 1).all()
    summary = json.loads((processed / "panel_build_summary.json").read_text())
    assert summary["rows"] == 387882
    assert "NOT ward-specific weather" in summary["weather_note"]
    assert summary["zero_complaint_ward_days"] == int((panel["complaint_count_alias_applied"] == 0).sum())
    assert summary["zero_complaint_ward_days"] > 0
