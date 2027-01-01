"""Aggregate the six raw complaint CSVs without modifying them.

Key rules
---------
* Original raw files are read-only and original Ward Name labels are preserved
  in ``complaint_ward_label_counts.csv``.
* For the provisional aliases (Someshwara -> Atturu / ward 3 and Subedarapalya
  -> Kadu Malleshwar Ward / ward 65), both counts are produced:
    - ``alias_applied``: the provisional alias is used;
    - ``alias_withheld``: only exact/spelling-variant matches are used, so
      those two complaint labels remain unassigned.
* ``NON Ward`` is never assigned to any ward. Its 2 records are reported
  separately in ``non_ward_records.csv``.

Outputs:
  data/processed/ward_complaint_counts.csv
  data/processed/complaint_ward_label_counts.csv
  data/processed/unassigned_complaint_labels.csv
  data/processed/non_ward_records.csv
  data/processed/alias_sensitivity_by_year.csv
  data/processed/complaint_daily_ward_counts.csv.gz
  data/processed/complaint_processing_summary.json

Run:
  .venv/bin/python src/process_complaints.py
"""
from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from common import (
    COMPLAINT_FILES,
    PROCESSED_DIR,
    ROOT,
    ensure_directories,
    load_config,
    write_json,
)

USECOLS = [
    "Complaint ID", "Category", "Sub Category", "Grievance Date",
    "Ward Name", "Grievance Status", "Staff Name",
]


def main() -> None:
    ensure_directories()
    config = load_config()
    crosswalk = pd.read_csv(PROCESSED_DIR / "wards_crosswalk.csv", keep_default_na=False)
    crosswalk["alias_applied"] = crosswalk["alias_applied"].astype(str).str.lower().eq("true")
    crosswalk["provisional_alias"] = crosswalk["provisional_alias"].astype(str).str.lower().eq("true")

    excluded_labels = [item["complaint_label"] for item in config["excluded_complaint_labels"]]
    alias_map = dict(zip(crosswalk["complaint_ward_label"], crosswalk["ward_no"].astype(int)))
    strict_map = dict(zip(
        crosswalk.loc[~crosswalk["provisional_alias"], "complaint_ward_label"],
        crosswalk.loc[~crosswalk["provisional_alias"], "ward_no"].astype(int),
    ))
    alias_labels = crosswalk.loc[crosswalk["provisional_alias"], "complaint_ward_label"].tolist()

    frames: list[pd.DataFrame] = []
    file_audit: list[dict[str, Any]] = []
    for relative_path in COMPLAINT_FILES:
        path = ROOT / relative_path
        frame = pd.read_csv(path, dtype=str, usecols=USECOLS, keep_default_na=False)
        frame["source_file"] = path.name
        # Grievance Date has 9 fractional digits; take the first 19 characters.
        parsed = pd.to_datetime(frame["Grievance Date"].str.slice(0, 19), format="%Y-%m-%d %H:%M:%S", errors="raise")
        frame["grievance_dt"] = parsed
        frame["date"] = parsed.dt.strftime("%Y-%m-%d")
        frame["year"] = parsed.dt.year.astype(int)
        frame["ward_label"] = frame["Ward Name"].str.strip()
        frames.append(frame)
        file_audit.append({
            "source_file": relative_path,
            "rows": int(len(frame)),
            "min_datetime": str(parsed.min()),
            "max_datetime": str(parsed.max()),
            "unique_ward_labels": int(frame["ward_label"].nunique()),
            "n_null_grievance_status": int((frame["Grievance Status"] == "null").sum()),
        })
        del frame

    complaints = pd.concat(frames, ignore_index=True)
    del frames
    total_rows = len(complaints)
    unique_ids = int(complaints["Complaint ID"].nunique())
    duplicate_ids = int(total_rows - unique_ids)
    if duplicate_ids:
        raise ValueError(f"Found {duplicate_ids} duplicate Complaint IDs across raw files.")

    # Map labels to wards with and without the two provisional aliases.
    complaints["ward_no"] = complaints["ward_label"].map(alias_map)
    complaints["strict_ward_no"] = complaints["ward_label"].map(strict_map)
    complaints["is_non_ward"] = complaints["ward_label"].isin(excluded_labels)
    complaints["is_alias_label"] = complaints["ward_label"].isin(alias_labels)

    # Preserve every original ward label with counts and mapping status.
    label_rows = []
    for label, group in complaints.groupby("ward_label", sort=True):
        if label in excluded_labels:
            mapping_status = "excluded_non_ward"
            ward_no = ""
            kml_name = ""
        else:
            row = crosswalk.loc[crosswalk["complaint_ward_label"] == label].iloc[0]
            ward_no = int(row["ward_no"])
            kml_name = row["kml_ward_name"]
            mapping_status = "provisional_alias" if bool(row["provisional_alias"]) else (
                "exact_normalized" if row["match_basis"] == "exact_normalized" else "spelling_variant"
            )
        label_rows.append({
            "complaint_ward_label": label,
            "total_rows": int(len(group)),
            "min_date": group["date"].min(),
            "max_date": group["date"].max(),
            "mapping_status": mapping_status,
            "alias_applied": mapping_status == "provisional_alias",
            "mapped_ward_no_alias_applied": ward_no,
            "mapped_kml_ward_name": kml_name,
            "assigned_ward_no_alias_withheld": int(strict_map[label]) if label in strict_map else "",
        })
    label_counts = pd.DataFrame(label_rows).sort_values(
        ["mapping_status", "total_rows"], ascending=[True, False]
    )
    label_counts.to_csv(PROCESSED_DIR / "complaint_ward_label_counts.csv", index=False)

    # Report excluded NON Ward records separately (without free-text remarks).
    non_ward = complaints[complaints["is_non_ward"]].copy()
    non_ward_report_cols = [
        "Complaint ID", "Category", "Sub Category", "Grievance Date", "Ward Name",
        "Grievance Status", "Staff Name", "source_file",
    ]
    non_ward_report = non_ward[non_ward_report_cols].rename(columns={"Grievance Date": "Grievance Date (original string)"})
    non_ward_report.insert(0, "exclusion_reason", "No ward assignable; label is NON Ward; excluded from ward aggregation per Phase A decision")
    non_ward_report.to_csv(PROCESSED_DIR / "non_ward_records.csv", index=False)

    # Unassigned labels table: NON Ward + the two labels when aliases are withheld.
    unassigned_rows = []
    for label in excluded_labels + alias_labels:
        subset = complaints[complaints["ward_label"] == label]
        if label in excluded_labels:
            reason = "excluded from all ward aggregation (no ward assignable)"
            assigned_alias = ""
            assigned_strict = ""
        else:
            row = crosswalk.loc[crosswalk["complaint_ward_label"] == label].iloc[0]
            reason = "unassigned when provisional alias is withheld; assigned only in alias-applied scenario"
            assigned_alias = int(row["ward_no"])
            assigned_strict = ""
        unassigned_rows.append({
            "complaint_ward_label": label,
            "rows": int(len(subset)),
            "min_date": subset["date"].min(),
            "max_date": subset["date"].max(),
            "assigned_ward_no_if_alias_applied": assigned_alias,
            "assigned_ward_no_if_alias_withheld": assigned_strict,
            "reason": reason,
        })
    pd.DataFrame(unassigned_rows).to_csv(PROCESSED_DIR / "unassigned_complaint_labels.csv", index=False)

    # Per-ward counts in both scenarios (all 198 KML wards).
    alias_counts = complaints.dropna(subset=["ward_no"]).groupby("ward_no").size()
    strict_counts = complaints.dropna(subset=["strict_ward_no"]).groupby("strict_ward_no").size()
    yearly_alias = (
        complaints.dropna(subset=["ward_no"])
        .groupby(["ward_no", "year"]).size().unstack(fill_value=0)
        .reindex(columns=sorted(complaints["year"].unique()), fill_value=0)
    )
    ward_counts = crosswalk[[
        "ward_no", "kml_ward_name", "complaint_ward_label", "match_basis",
        "alias_applied", "provisional_alias",
    ]].copy()
    ward_counts["complaint_count_alias_applied"] = (
        ward_counts["ward_no"].map(alias_counts).fillna(0).astype(int)
    )
    ward_counts["complaint_count_alias_withheld"] = (
        ward_counts["ward_no"].map(strict_counts).fillna(0).astype(int)
    )
    ward_counts["difference_alias_minus_withheld"] = (
        ward_counts["complaint_count_alias_applied"] - ward_counts["complaint_count_alias_withheld"]
    )
    for year in sorted(complaints["year"].unique()):
        ward_counts[f"complaints_{year}"] = ward_counts["ward_no"].map(
            yearly_alias[year] if year in yearly_alias.columns else pd.Series(dtype=int)
        ).fillna(0).astype(int)
    ward_counts.to_csv(PROCESSED_DIR / "ward_complaint_counts.csv", index=False)

    # Daily ward counts (only non-zero date/ward pairs). Both scenarios.
    daily_alias = (
        complaints.dropna(subset=["ward_no"])
        .groupby(["date", "ward_no"]).size().rename("complaint_count_alias_applied").reset_index()
    )
    daily_strict = (
        complaints.dropna(subset=["strict_ward_no"])
        .groupby(["date", "strict_ward_no"]).size().rename("complaint_count_alias_withheld").reset_index()
        .rename(columns={"strict_ward_no": "ward_no"})
    )
    daily = daily_alias.merge(daily_strict, on=["date", "ward_no"], how="outer")
    for column in ["complaint_count_alias_applied", "complaint_count_alias_withheld"]:
        daily[column] = daily[column].fillna(0).astype(int)
    daily["ward_no"] = daily["ward_no"].astype(int)
    daily.sort_values(["date", "ward_no"]).to_csv(
        PROCESSED_DIR / "complaint_daily_ward_counts.csv.gz", index=False, compression="gzip"
    )

    # Add unassigned totals (excluded NON Ward + withheld aliases) for audit.
    summary = {
        "total_rows": int(total_rows),
        "unique_complaint_ids": unique_ids,
        "duplicate_complaint_ids": duplicate_ids,
        "overall_min_datetime": str(complaints["grievance_dt"].min()),
        "overall_max_datetime": str(complaints["grievance_dt"].max()),
        "unique_ward_labels": int(complaints["ward_label"].nunique()),
        "regular_ward_labels": int(len(alias_map)),
        "excluded_non_ward_rows": int(len(non_ward)),
        "excluded_non_ward_dates": sorted(non_ward["date"].unique().tolist()),
        "excluded_non_ward_complaint_ids": non_ward["Complaint ID"].tolist(),
        "alias_applied_rows_assigned_to_wards": int(alias_counts.sum()),
        "alias_applied_rows_unassigned": int(total_rows - alias_counts.sum()),
        "alias_withheld_rows_assigned_to_wards": int(strict_counts.sum()),
        "alias_withheld_rows_unassigned": int(total_rows - strict_counts.sum()),
        "provisional_alias_labels": alias_labels,
        "provisional_alias_rows_withheld": int(complaints["is_alias_label"].sum()),
        "counts_identical_for_all_non_alias_wards": bool(
            (ward_counts.loc[~ward_counts["provisional_alias"], "difference_alias_minus_withheld"] == 0).all()
        ),
        "daily_nonzero_date_ward_rows": int(len(daily)),
        "file_audit": file_audit,
    }
    write_json(PROCESSED_DIR / "complaint_processing_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
