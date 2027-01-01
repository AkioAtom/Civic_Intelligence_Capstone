"""Shared paths, configuration helpers, and ward-name matching for the project.

The original files under ``data/raw`` are treated as read-only. Every derived
file is written under ``data/processed`` or ``reports``.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

# Project root is the directory that contains this ``src`` folder.
ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config" / "ward_aliases.json"
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"
OSM_RAW_DIR = RAW_DIR / "osm"
WEATHER_RAW_DIR = RAW_DIR / "weather"

# Bengaluru is in UTM zone 43N. Projecting to this CRS lets us compute
# distances/lengths in metres and areas in square metres.
PROJECTED_CRS = "EPSG:32643"
WGS84_CRS = "EPSG:4326"

# The exact study period, taken from the audited complaint files.
STUDY_START = "2020-02-08"
STUDY_END = "2025-06-19"
WEATHER_TIMEZONE = "Asia/Kolkata"

COMPLAINT_FILES = [
    "data/raw/bbmp/413fa9ec-8d06-4ecb-884e-1436c5a0f5dd.csv",
    "data/raw/bbmp/9e7e6892-06b6-4fdc-967a-e4787562f155.csv",
    "data/raw/bbmp/b4dd8dd1-1628-4f35-9247-ef5afaad214d.csv",
    "data/raw/bbmp/d4419a76-e2af-44b3-aa25-369c85126f0f.csv",
    "data/raw/bbmp/82f88d50-71c5-4203-92ac-5ccb5cabc7a2.csv",
    "data/raw/bbmp/b0d6e9ff-5eef-48bf-ba86-985dbe8112d1.csv",
]


def ensure_directories() -> None:
    """Create output folders if they do not exist (never touches raw files)."""
    for folder in (PROCESSED_DIR, REPORTS_DIR, OSM_RAW_DIR, WEATHER_RAW_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def load_config() -> dict[str, Any]:
    """Load the ward/boundary configuration file."""
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def sha256_file(path: Path) -> str:
    """Return the SHA-256 checksum of a file without loading it all at once."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalise_ward_name(value: Any) -> str:
    """Normalise a ward name for exact/tolerant comparison only.

    The original labels are always preserved separately in output tables.
    """
    text = unicodedata.normalize("NFKC", str(value)).replace("\u00a0", " ")
    text = text.strip().lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def parse_kml_ward_number(placemark_name: str) -> int:
    """Extract the integer ward number from a KML placemark name like 'Ward 3'."""
    match = re.search(r"(\d+)", str(placemark_name))
    if not match:
        raise ValueError(f"Could not find a ward number in placemark name: {placemark_name!r}")
    return int(match.group(1))


def read_complaint_ward_labels() -> Counter[str]:
    """Read only the Ward Name column from all six complaint CSVs.

    This is a fast read used for building the crosswalk. Full complaint
    processing happens in ``process_complaints.py``.
    """
    counts: Counter[str] = Counter()
    for relative_path in COMPLAINT_FILES:
        path = ROOT / relative_path
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                counts[row["Ward Name"].strip()] += 1
    return counts


def build_crosswalk(
    kml_wards: gpd.GeoDataFrame,
    complaint_label_counts: Counter[str],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Match complaint Ward Name labels to the 198 KML wards.

    Matching order (documented in config/ward_aliases.json):
      1. exact match after normalisation;
      2. provisional aliases declared in the configuration;
      3. greedy one-to-one similarity matching for the remaining names.

    Returns one row per KML ward, including provenance columns so that original
    labels are never overwritten.
    """
    excluded = {item["complaint_label"] for item in config["excluded_complaint_labels"]}
    regular_labels = sorted(set(complaint_label_counts) - excluded)

    wards = kml_wards[["ward_no", "kml_ward_name"]].copy()
    wards["norm"] = wards["kml_ward_name"].map(normalise_ward_name)
    label_by_norm = {normalise_ward_name(label): label for label in regular_labels}
    if len(label_by_norm) != len(regular_labels):
        raise ValueError("Two complaint labels normalise to the same string; resolve manually.")

    # 1) Exact normalised matches.
    exact_matches: dict[int, tuple[str, float]] = {}
    norm_to_ward_no = dict(zip(wards["norm"], wards["ward_no"]))
    for norm_name, label in label_by_norm.items():
        if norm_name in norm_to_ward_no:
            exact_matches[norm_to_ward_no[norm_name]] = (label, 1.0)

    used_labels = {label for label, _ in exact_matches.values()}
    used_ward_nos = set(exact_matches)

    # 2) Provisional aliases (explicitly configured, never inferred silently).
    alias_matches: dict[int, tuple[str, float | None]] = {}
    for alias in config["provisional_aliases"]:
        ward_no = int(alias["kml_ward_no"])
        label = alias["complaint_label"]
        kml_name = wards.loc[wards["ward_no"] == ward_no, "kml_ward_name"]
        if kml_name.empty:
            raise ValueError(f"Alias ward {ward_no} is not in the KML boundary.")
        if str(kml_name.iloc[0]).strip() != alias["kml_ward_name"]:
            raise ValueError(
                f"Alias ward {ward_no} name mismatch: config={alias['kml_ward_name']!r}, "
                f"KML={kml_name.iloc[0]!r}"
            )
        if label not in complaint_label_counts:
            raise ValueError(f"Alias complaint label {label!r} does not occur in complaint data.")
        if label in used_labels or ward_no in used_ward_nos:
            raise ValueError(f"Alias {label!r} -> ward {ward_no} conflicts with an earlier match.")
        alias_matches[ward_no] = (label, None)
        used_labels.add(label)
        used_ward_nos.add(ward_no)

    # 3) Greedy similarity matching on the remaining names.
    remaining_labels = [label for label in regular_labels if label not in used_labels]
    remaining_wards = wards[~wards["ward_no"].isin(used_ward_nos)]
    candidates: list[tuple[float, str, int, str]] = []
    for label in remaining_labels:
        norm_label = normalise_ward_name(label)
        for _, row in remaining_wards.iterrows():
            similarity = difflib.SequenceMatcher(None, norm_label, row["norm"]).ratio()
            candidates.append((similarity, label, int(row["ward_no"]), row["kml_ward_name"]))
    candidates.sort(reverse=True)

    variant_matches: dict[int, tuple[str, float]] = {}
    used_variant_labels: set[str] = set()
    used_variant_wards: set[int] = set()
    for similarity, label, ward_no, _ in candidates:
        if label in used_variant_labels or ward_no in used_variant_wards:
            continue
        used_variant_labels.add(label)
        used_variant_wards.add(ward_no)
        variant_matches[ward_no] = (label, similarity)

    unmapped_labels = sorted(set(regular_labels) - used_labels - used_variant_labels)
    unmapped_wards = sorted(set(wards["ward_no"]) - used_ward_nos - set(variant_matches))
    if unmapped_labels or unmapped_wards:
        raise ValueError(
            "Crosswalk is incomplete. Unmapped complaint labels: "
            f"{unmapped_labels}; unmapped KML wards: {unmapped_wards}"
        )

    rows: list[dict[str, Any]] = []
    for _, ward in wards.sort_values("ward_no").iterrows():
        ward_no = int(ward["ward_no"])
        if ward_no in alias_matches:
            label, similarity = alias_matches[ward_no]
            basis = "provisional_alias"
            provisional = True
        elif ward_no in exact_matches:
            label, similarity = exact_matches[ward_no]
            basis = "exact_normalized"
            provisional = False
        else:
            label, similarity = variant_matches[ward_no]
            basis = "spelling_variant"
            provisional = False
        rows.append(
            {
                "ward_no": ward_no,
                "kml_ward_name": ward["kml_ward_name"],
                "complaint_ward_label": label,
                "match_basis": basis,
                "similarity": similarity,
                "alias_applied": bool(provisional),
                "provisional_alias": bool(provisional),
                "strict_complaint_ward_label": "" if provisional else label,
                "complaint_rows_total": int(complaint_label_counts.get(label, 0)),
            }
        )
    crosswalk = pd.DataFrame(rows).sort_values("ward_no").reset_index(drop=True)
    return crosswalk


def write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write indented, UTF-8 JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.write("\n")
