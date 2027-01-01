# Civic Intelligence Capstone — Spatio-Temporal Civic Complaint Demand Forecasting and Capacity-Constrained Resource Allocation (BBMP/GBA, Bengaluru)

This repository contains the **data audit, boundary preparation, complaint aggregation, OpenStreetMap (OSM) feature extraction, weather acquisition, validation, and completed Phase F1 historical-only forecasting baseline** stages of the capstone project, for the 198 BBMP wards represented in the selected boundary file.

> **Scope note:** Phases A–E (data preparation, OSM, weather, validation tests, documentation/reproducibility) are complete. **Phase F1 (historical-only forecasting baseline) is complete** — six models were trained and evaluated using only complaint history and calendar features, with **no OSM or weather features**; see `reports/forecasting/baseline_model_report.md` and `reports/forecasting/phase_f1_hardening_report.md`. **Phase F2 (geography/weather features) has not started**, and no capacity-constrained allocation model has been built.

## 1. What is in this repository

```
config/ward_aliases.json          Provisional alias + boundary/population configuration
models/baseline/                  Phase F1 feature tables, fitted joblib models, predictions
src/                              Reproducible processing scripts
tests/                            Pytest validation suite (25 Phase A–E + 20 Phase F1/F1.1 = 45 tests)
data/raw/                         Original inputs — DO NOT MODIFY (see checksums)
data/raw/osm/                     Cached Overpass responses + retrieval metadata
data/raw/weather/                 Cached Open-Meteo responses + retrieval metadata
data/processed/                   Analysis-ready tables and summaries
reports/                          Phase A audit, source manifest, execution report
reports/forecasting/              Phase F1 baseline/hardening reports, metrics, diagnostics, figures
README.md                         This file
requirements.txt                  Pinned Python environment
```

### Original raw inputs (read-only)

| Group | Files | Notes |
|---|---|---|
| BBMP complaints (6 CSVs) | `data/raw/bbmp/` | 766,648 rows, 2020-02-08 to 2025-06-19 |
| Boundaries (3 KMLs) | `data/raw/boundaries/` | Only `806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` (198 wards) is used |
| Population/area (3 CSVs) | `data/raw/population/` | `83390055…` used provisionally; `92ec504c…` excluded from joins; `3bfa8af5…` kept as supplementary reference |

The 12 original files were **checksum-verified unchanged**; URLs and original download dates were not embedded in the files and are **not invented** — see `reports/source_manifest.md`. File modification dates are 2026-12-31.

## 2. Key data decisions and caveats

1. **Selected boundary:** `806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` — 198 BBMP wards, 204 polygon parts, 0 invalid geometries, union area **711.594 km²** (EPSG:32643 / UTM 43N measurement). Neither 369-ward GBA KML is used for aggregation.
2. **Complaint ward labels are preserved verbatim.** Matching to KML ward names uses exact-normalized matching (115 wards) and spelling/transliteration variants (81 wards), with **two explicitly provisional aliases**, stored separately in `config/ward_aliases.json`:
   - `Someshwara` → ward 3 `Atturu` (11,376 complaints)
   - `Subedarapalya` → ward 65 `Kadu Malleshwar Ward` (2,038 complaints)
   These are **provisional and not officially verified**.
3. **Alias sensitivity:** all complaint aggregates are produced under two scenarios — *alias applied* (766,646 assigned; 2 unassigned) and *alias withheld* (753,232 assigned; 13,416 unassigned, of which 13,414 are the two provisional alias labels and 2 are `NON Ward`). Geographic features are unambiguously attached to KML wards only, so they are identical in both scenarios; only the complaint linkage for wards 3 and 65 changes.
4. **`NON Ward`** (2 rows, both in 2025) is excluded from ward aggregation in both scenarios and preserved separately in `data/processed/non_ward_records.csv`. It is never assigned to a ward.
5. **Population:** `83390055-d933-420f-82b7-608e139336c2.csv` is joined by ward number (196/198 exact name matches; wards 46 and 119 have whitespace/suffix variants; all 198 have similarity ≥ 0.90). Total population 8,443,675; sex and SC/ST component sums reconcile exactly. **Its Census-2011 provenance is not verified** and is marked `unverified_census_year`.
6. **Excluded population file:** `92ec504c…` has the same aggregate totals but a different ward layout (only 9/198 ward-name matches at the same ward number) and is **not used for joins**.
7. **Supplementary area/road file (`3bfa8af5…`):** retained as supplementary reference only, not used as the primary spatial measure. Independent GIS area and OSM road length are primary. Comparison (per ward, `data/processed/supplementary_area_road_comparison.csv`):
   - Area: CSV ward sum 709.1 km² vs GIS 711.59 km² (correlation 0.9984; median abs. relative difference 1.99%, max 18.2%).
   - Road length: CSV sum 13,478 km vs OSM 18,528 km (correlation 0.9366; CSV/OSM ratio 0.73). OSM includes all highway classes (residential, service, footway, path, etc.), so the two are not directly interchangeable. Supplementary columns are prefixed `supp_` in `ward_features.csv` and flagged `supplementary_reference_only`.
8. **OSM:** one overall bbox extraction of the 198-ward union (no per-ward duplicate downloads), raw responses cached, local clipping and spatial overlay in EPSG:32643. Building footprints were **not** extracted (Overpass count indicated 811,072 building ways in the bbox; excluded as infeasible for this pipeline). Some non-polygon relations were skipped and documented (see Limitations).
9. **Weather:** Open-Meteo Historical Weather API for 2020-02-08 to 2025-06-19 inclusive (1,959 days), timezone `Asia/Kolkata`, representative point `(77.62261029, 12.98829098)` derived from the study-area geometry. One representative series for the whole study area — **not ward-specific weather**. ERA5-Land hourly is used for temperature/humidity (aggregated locally); Open-Meteo returned all-null ERA5-Land precipitation/wind during testing, so ERA5 daily fallback is used for precipitation/wind. Missing weather is never zero-filled. All 1,959 days have complete values.

## 3. Main processed outputs (`data/processed/`)

| File | Description |
|---|---|
| `wards_boundaries.gpkg` | Layers `wards_wgs84`, `wards_utm43n`, `study_area_union_utm43n` |
| `wards_crosswalk.csv` | 198-ward KML ↔ complaint label ↔ match basis ↔ provisional flag |
| `complaint_ward_label_counts.csv` | All 199 original labels with counts and mapping status |
| `unassigned_complaint_labels.csv` | Labels not mapped to a ward (includes `NON Ward` and withheld aliases) |
| `non_ward_records.csv` | The 2 `NON Ward` complaint rows, preserved separately |
| `ward_complaint_counts.csv` | Per-ward totals by year and both alias scenarios |
| `complaint_daily_ward_counts.csv.gz` | Daily ward counts (both scenarios) |
| `complaint_processing_summary.json` | Audit totals and invariants |
| `ward_osm_features.csv` | Per-ward OSM metrics (lengths, areas, counts, densities, completeness flags) |
| `osm_group_coverage.csv`, `osm_processing_summary.json` | OSM group-by-group coverage, skipped items, attribution |
| `weather_daily_representative.csv` | 1,959-row daily study-area weather series with missing-value flags and sources |
| `weather_processing_summary.json` | Completeness, ranges, no-zero-fill policy |
| `ward_population_alignment.csv`, `population_alignment_summary.json` | Population checks, name alignment, supplementary comparison decision |
| `supplementary_area_road_comparison.csv` | Per-ward CSV vs GIS area and CSV vs OSM road length |
| `ward_features.csv` | Integrated 198-row ward feature table (88 columns) |
| `alias_sensitivity_summary.json`, `alias_sensitivity_wards.csv`, `alias_sensitivity_by_year.csv`, `alias_sensitivity_correlations.csv` | Full alias sensitivity analysis |
| `panel_ward_day.csv.gz` | Modeling-ready ward-day panel: 198 wards × 1,959 days = 387,882 rows, 23 columns (input to Phase F1 historical baselines; no OSM/weather features used) |

## 4. Phase F1 historical-only forecasting baseline (complete)

**Status:** Phase F1 is complete and independently audited (PASS WITH WARNINGS, zero FAIL findings); Phase F1.1 hardening (explicit test-data isolation, regression tests, report correction, outage sensitivity, documentation) is complete. **Phase F2 has not started**; no OSM or weather features were used, no new/replacement model training was performed in F1.1, and saved predictions/model artifacts are unchanged.

**What was built:**
- Leakage-safe per-scenario historical feature tables for both alias scenarios (`alias_applied` primary and `alias_withheld` sensitivity), using only target lags/rolling windows within each ward plus calendar terms.
- Two separately fitted ML models per scenario: Poisson GLM (`PoissonRegressor`, log1p history + StandardScaler + one-hot calendar) and `HistGradientBoostingRegressor` with Poisson loss, with candidate selection by validation Poisson deviance only.
- Saved artifacts under `models/baseline/`: feature tables, training-only weekday averages, fitted joblib models, `model_config.json`, and validation/test predictions.
- Evaluation tables, diagnostics, alias sensitivity tables and figures under `reports/forecasting/`, plus `baseline_model_report.md`, the independent audit, and `phase_f1_hardening_report.md`.

**Models evaluated (six, both alias scenarios):**
1. `naive_lag1` — previous-day persistence
2. `naive_lag7` — previous-week same-day persistence
3. `naive_mean28` — previous-28-day average
4. `weekday_mean_train` — historical weekday average from training data only
5. `poisson_glm` — Poisson GLM with calendar terms
6. `hgb_poisson` — HistGradientBoostingRegressor with Poisson loss

**Evaluation periods (chronological, no shuffle):**
- **Train:** `2020-02-08`–`2023-12-31` (281,754 ward-days; 276,210 with complete 28-day history) — model fitting and weekday-average baseline only.
- **Validation:** `2024-01-01`–`2024-12-31` (72,468 ward-days) — hyperparameter selection only.
- **Final test:** `2025-01-01`–`2025-06-19` (33,660 ward-days) — final evaluation only; never used for fitting, preprocessing fitting, or hyperparameter selection.

**Main limitations (see reports for detail):**
- Historical-only, single-step (next-day) ward-day forecasts; no OSM/weather/static covariates and no multi-step or Ward × Category × Week 1–4 week capability.
- 2024–2025 complaint-volume level shift (`2024` +73.8% vs `2023`) and high-demand underforecasting; HGB underforecasts 2025 H1 total by ~9.6%, while Poisson GLM is better calibrated in aggregate (~+0.9%).
- No clear material ML win over `naive_mean28` at ward-day level on 2025 test; differences remain for city-day calibration and the high-demand tail.
- Five all-ward zero dates are treated as suspected (not confirmed) reporting outages; original observations are preserved, no outage indicator was added, and original all-date metrics remain primary (validation sensitivity excluding only the four 2024 dates is documented in the report).
- Provisional aliases (`Someshwara → ward 3 Atturu`, `Subedarapalya → ward 65 Kadu Malleshwar Ward`) and population provenance (`unverified_census_year`) remain unverified.

## 5. Reproduction

An isolated virtual environment is required; global Python was not modified.

```bash
# 1. Create and activate an isolated environment (Python 3.12+; this run used 3.14.10)
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Run the pipeline in order from the repository root
python src/prepare_boundaries.py          # Phase A/B boundary prep + crosswalk
python src/process_complaints.py          # Phase A complaint aggregation
python src/download_osm.py                # Phase B OSM download (uses cache if present)
python src/process_osm.py                 # Phase B OSM ward-level features
python src/download_weather.py            # Phase C weather download (uses cache if present)
python src/process_weather.py             # Phase C daily weather aggregation
python src/build_analysis_tables.py       # Integrated features, alignment, sensitivity, panel
python src/build_manifest.py              # Source manifest + output checksums

# Phase F1 historical-only baseline (already completed; rerun only if intentionally
# regenerating model artifacts/predictions)
python src/build_baseline_features.py
PYTHONPATH=src python src/train_baseline.py
PYTHONPATH=src python src/evaluate_baseline.py

# 3. Validate
python -m pytest -q
```

Notes:
- `download_osm.py` and `download_weather.py` reuse valid cached files in `data/raw/osm/` and `data/raw/weather/` and only hit the network when the cache is missing/invalid. There is no need to force a re-download.
- The manifest records checksums of generated outputs; if you change/regenerate any processed table or report, re-run `src/build_manifest.py` before `pytest`.
- Phase F1 artifacts are already saved and verified; Phase F1.1 did not retrain models or alter predictions.

## 6. Validation

```bash
.venv/bin/python -m pytest -q
```

45 tests cover:
- raw-file SHA-256 integrity for all 12 original inputs;
- boundary geometry/CRS/union consistency and crosswalk bijection, provisional alias flags, `NON Ward` separation;
- complaint totals, alias sensitivity counts (13,414 affected rows), yearly breakdown, correlation outputs;
- OSM metadata/cache integrity, non-zero coverage, no-double-count invariants, sum consistency between ward table and clipped overlay totals, documented skipped relations;
- weather metadata, complete-day aggregation policy (partial days stay blank), 1,959 complete days, no zero-filled/constant columns, single representative series (not ward-specific);
- population alignment/supplementary comparisons, 387,882-row panel consistency;
- manifest consistency and checksums;
- Phase F1/F1.1 (20 tests): chronological split boundaries, shifted historical feature correctness, no leakage/future-mutation isolation, alias scenario separation, artifact reload reproducibility against saved predictions, saved Poisson/HGB pipeline and parameter configuration, all-level metrics and diagnostic-table regression coverage, alias sensitivity tables, training-only weekday baseline, no-test-tuning metadata, and explicit train/validation date-range guards excluding all 2025 test rows from modeling frames/selection.

Latest run: **45 passed** (full suite; see `reports/forecasting/phase_f1_hardening_report.md`).

## 7. Limitations and open items

- **Provisional aliases** (`Someshwara→Atturu`, `Subedarapalya→Kadu Malleshwar Ward`) are not officially confirmed; use the alias-withheld scenario to test sensitivity.
- **Population provenance** (Census year) for `83390055…` is unverified; it should not be cited as verified Census 2011 data.
- **Original raw source URLs/dates** are unknown and recorded as such in the manifest.
- **Weather is study-area-representative, not ward-specific.** ERA5-Land ~0.1° and ERA5 ~0.25° grids; Open-Meteo snaps the point to a grid cell (response grid recorded). Precipitation and max wind come from ERA5 daily fallback because ERA5-Land values were null from the API. This coarse single series is a structural limitation for ward-level forecasting.
- **OSM completeness/bias:** OSM coverage varies by area and reflects mapper activity; results are a snapshot of the recorded retrieval timestamps. Building footprints are excluded. Unbuildable/non-polygon relations skipped: `natural_water` 6, `transport` 1,564; counts and reasons are in `osm_group_coverage.csv` / `osm_processing_summary.json`.
- **OSM counting rules:** lengths/areas use exact geometric intersection with each ward; point/feature counts are assigned to exactly one ward by representative point (`within`, with a small documented nearest-ward fallback: 5 natural_water, 1 transport). Multi-tag features can contribute to more than one themed count column.
- **Supplementary area/road data** source/method/year is unknown and differs systematically from GIS/OSM; it is retained as reference only.
- **Noise floor / empty ward-days:** 136,844 of 387,882 ward-days (35.3%) have zero complaints; the panel is kept complete (zeros here are generally real absence of complaints, unlike missing weather which is never zero-filled). Five all-ward zero dates are treated as suspected (not confirmed) reporting outages with original observations preserved.
- **Phase F1 historical baseline complete; Phase F2 not started.** The Phase F1 baseline's main limitations include the 2024–2025 level shift, high-demand underforecasting, suspected outage days, provisional aliases/unverified population, and single-step daily scope. **Phase F2 (OSM/weather features) and capacity-constrained allocation have not been started.**

## 8. Attribution

- Contains OpenStreetMap data © OpenStreetMap contributors, available under the Open Database License (ODbL 1.0) — https://www.openstreetmap.org/copyright. OSM retrieval timestamps and queries are in `data/raw/osm/retrieval_metadata.json` and `reports/source_manifest.md`.
- Weather data from Open-Meteo (https://open-meteo.com/); underlying reanalysis: ERA5-Land and ERA5 (Copernicus Climate Change Service / ECMWF).
- Complaint, boundary, and population files are project-provided workspace inputs; see `reports/source_manifest.md` for known/unknown provenance.
