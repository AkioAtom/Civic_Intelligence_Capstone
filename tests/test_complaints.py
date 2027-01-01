"""Validation of complaint aggregation, alias sensitivity, and NON Ward handling."""
from __future__ import annotations

import json

import pandas as pd


def test_complaint_summary_totals(processed):
    summary = json.loads((processed / "complaint_processing_summary.json").read_text())
    assert summary["total_rows"] == 766648
    assert summary["unique_complaint_ids"] == 766648
    assert summary["duplicate_complaint_ids"] == 0
    assert summary["overall_min_datetime"] == "2020-02-08 01:01:00"
    assert summary["overall_max_datetime"] == "2025-06-19 12:59:00"
    assert summary["unique_ward_labels"] == 199
    assert summary["regular_ward_labels"] == 198
    assert summary["excluded_non_ward_rows"] == 2
    assert summary["excluded_non_ward_dates"] == ["2025-05-15", "2025-05-22"]
    assert summary["alias_applied_rows_assigned_to_wards"] == 766646
    assert summary["alias_applied_rows_unassigned"] == 2
    assert summary["alias_withheld_rows_assigned_to_wards"] == 753232
    assert summary["alias_withheld_rows_unassigned"] == 13416
    assert summary["provisional_alias_rows_withheld"] == 13414
    assert summary["counts_identical_for_all_non_alias_wards"] is True
    assert [row["rows"] for row in summary["file_audit"]] == [91620, 103504, 118394, 119140, 207016, 126974]


def test_non_ward_records_are_preserved_and_separate(processed):
    non_ward = pd.read_csv(processed / "non_ward_records.csv")
    assert len(non_ward) == 2
    assert (non_ward["Ward Name"] == "NON Ward").all()
    assert set(non_ward["Complaint ID"].astype(str)) == {"20741953", "20735198"}
    assert set(non_ward["source_file"]) == {"b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv"}
    assert non_ward["exclusion_reason"].str.contains("excluded from ward aggregation").all()
    counts = pd.read_csv(processed / "ward_complaint_counts.csv")
    assert "NON Ward" not in set(counts["complaint_ward_label"])
    assert counts["complaint_count_alias_applied"].sum() == 766646
    assert counts["complaint_count_alias_withheld"].sum() == 753232
    # The two NON Ward rows are not assigned to any ward in the alias-applied total.
    assert counts["complaint_count_alias_applied"].sum() == 766648 - 2


def test_alias_sensitivity_counts(processed):
    counts = pd.read_csv(processed / "ward_complaint_counts.csv").set_index("ward_no")
    assert counts.loc[3, "complaint_ward_label"] == "Someshwara"
    assert counts.loc[3, "kml_ward_name"] == "Atturu"
    assert counts.loc[3, "complaint_count_alias_applied"] == 11376
    assert counts.loc[3, "complaint_count_alias_withheld"] == 0
    assert counts.loc[65, "complaint_ward_label"] == "Subedarapalya"
    assert counts.loc[65, "kml_ward_name"] == "Kadu Malleshwar Ward"
    assert counts.loc[65, "complaint_count_alias_applied"] == 2038
    assert counts.loc[65, "complaint_count_alias_withheld"] == 0
    assert (counts.loc[[3, 65], "difference_alias_minus_withheld"] == [11376, 2038]).all()
    # All other 196 wards are unaffected.
    other = counts.drop(index=[3, 65])
    assert (other["difference_alias_minus_withheld"] == 0).all()
    # Per-year columns sum to total.
    year_cols = [c for c in counts.columns if c.startswith("complaints_")]
    assert len(year_cols) == 6
    assert (counts[year_cols].sum(axis=1) == counts["complaint_count_alias_applied"]).all()


def test_sensitivity_summary_and_yearly_table(processed):
    summary = json.loads((processed / "alias_sensitivity_summary.json").read_text())
    assert summary["alias_applied"]["total_assigned"] == 766646
    assert summary["alias_withheld"]["total_assigned"] == 753232
    assert summary["effect_difference_alias_minus_withheld"]["assigned_rows"] == 13414
    assert summary["alias_applied"]["wards_with_zero_complaints"] == 0
    assert summary["alias_withheld"]["wards_with_zero_complaints"] == 2
    assert "geographic feature" in summary["geographic_features_effect"].lower()
    corr = pd.read_csv(processed / "alias_sensitivity_correlations.csv")
    assert len(corr) == 9
    assert not corr.isna().any().any()
    by_year = pd.read_csv(processed / "alias_sensitivity_by_year.csv")
    assert len(by_year) == 12  # 2 alias wards x 6 years
    assert by_year.groupby("complaint_ward_label")["rows_alias_applied"].sum().to_dict() == {
        "Someshwara": 11376, "Subedarapalya": 2038
    }
    assert (by_year["rows_alias_withheld"] == 0).all()
    wards = pd.read_csv(processed / "alias_sensitivity_wards.csv")
    assert len(wards) == 2
    assert (wards["geographic_feature_values_unchanged_between_scenarios"] == True).all()  # noqa: E712
    assert wards["rank_alias_withheld"].isna().all()  # blank in CSV when withheld
