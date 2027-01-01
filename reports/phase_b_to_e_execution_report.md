# Phase B–E Execution Report

**Project:** AI-Based Spatio-Temporal Civic Complaint Demand Forecasting and Capacity-Constrained Resource Allocation (BBMP/GBA Bengaluru)
**Report date:** 2026-12-31
**Status:** Phases B (OSM), C (weather), D (validation tests), and E (documentation/reproducibility) executed and verified. **No model trained.** Original raw files unchanged (checksum-verified).

---

## 1. What was produced (actual coverage)

### 1.1 Boundaries and ward crosswalk

| Item | Result |
|---|---|
| Selected boundary | `data/raw/boundaries/806d6b9c-e8d9-4eb0-a3a3-b2ba68ec3cda.kml` (198 BBMP wards) |
| Wards / polygon parts | 198 wards / 204 parts (3 multi-part wards: Hudi, Vasanthpura, Hemmigepura) |
| Invalid geometries repaired | 0 |
| Union geometry | Valid, single Polygon |
| GIS area of union | 711.594319 km² (EPSG:32643) |
| Bounding box (lon/lat) | 77.460103, 12.834012 → 77.784051, 13.143666 |
| Representative point (lon/lat) | 77.62261029, 12.98829098 |
| Crosswalk basis | 115 exact-normalized + 81 spelling/transliteration variants + 2 provisional aliases = 198 |
| Provisional aliases | `Someshwara` → ward 3 Atturu; `Subedarapalya` → ward 65 Kadu Malleshwar Ward |

Outputs: `data/processed/wards_boundaries.gpkg` (layers `wards_wgs84`, `wards_utm43n`, `study_area_union_utm43n`), `wards_crosswalk.csv`, `boundary_preparation_summary.json`; config in `config/ward_aliases.json`.

### 1.2 Complaints (`src/process_complaints.py`)

| Metric | Value |
|---|---|
| Total rows / unique Complaint IDs | 766,648 / 766,648 (0 duplicates) |
| Date range | 2020-02-08 01:01:00 → 2025-06-19 12:59:00 |
| Inclusive calendar days | 1,959 (2020-02-08..2025-06-19) |
| Distinct dates with ≥1 complaint | 1,954 (5 dates with none: 2023-02-20; 2024-08-30..2024-09-02) |
| Unique complaint ward labels | 199 (198 regular + `NON Ward`) |
| `NON Ward` rows | 2 (2025-05-15 and 2025-05-22; Complaint IDs 20741953, 20735198) — excluded from wards, preserved in `non_ward_records.csv` |
| Assigned, alias applied | **766,646** (unassigned = 2 `NON Ward`) |
| Assigned, alias withheld | **753,232** (unassigned = 13,416 = 13,414 provisional-alias rows + 2 `NON Ward`) |
| Alias effect | 13,414 rows: ward 3 `Atturu` 11,376; ward 65 `Kadu Malleshwar Ward` 2,038 |
| Non-alias wards identical across scenarios | Yes (196 wards) |

Alias sensitivity (from `alias_sensitivity_summary.json`):
- Alias applied: mean 3,871.9/ward, median 2,648.5, min 464, max 18,323, CV 0.901, top-10 share 19.29%, 0 zero wards.
- Alias withheld: mean 3,804.2/ward, median 2,594.0, min 0, max 18,323, CV 0.911, top-10 share 19.57%, 2 zero wards.
- Rank Spearman between scenarios: 0.9684; 189 wards change rank (mechanical effect of inserting two wards). Geographic feature values are identical in both scenarios for all 198 wards because they are tied to the KML boundary; only complaint linkage for wards 3 and 65 changes. Detail per ward and per year: `alias_sensitivity_wards.csv`, `alias_sensitivity_by_year.csv`.
- Spearman correlations with geographic features shift modestly: population density −0.666 → −0.640; area 0.730 → 0.702; road density −0.356 → −0.339; water fraction 0.399 → 0.380 (see `alias_sensitivity_correlations.csv`). These are descriptive associations only, not causal findings.

Top complaint wards (alias applied): 129 Jnana Bharathi ward 18,323; 25 Horamavu 17,437; 160 Rajarajeshwari Nagar 17,047; 192 Begur 16,353; 6 Thanisandra 14,846; 198 Hemmigepura 14,396; 150 Bellanduru 13,255; 5 Jakkuru 12,700; 184 Uttarahalli 12,114; 3 Atturu 11,376 (alias-dependent).

### 1.3 OSM extraction and processing (Phase B)

- One bbox download per group covering the whole study area (bbox from the union, `[12.834012, 77.460103, 13.143666, 77.784051]`), 7 groups, cached gzip JSON in `data/raw/osm/` with metadata in `retrieval_metadata.json`.
- Endpoint: Overpass `https://overpass-api.de/api/interpreter`; User-Agent `CivicIntelligenceCapstone/1.0 (academic project...)`; retries/timeouts implemented. Overpass snapshot timestamps 2026-12-31T13:47:53Z (roads) and 13:48:58Z (others); retrieval 13:50:15Z–13:51:21Z.
- Attribution: © OpenStreetMap contributors, ODbL 1.0.

| Group | Raw elements | Parsed features | Clipped to union | Ward metric totals |
|---|---:|---:|---:|---|
| roads | 193,333 | 193,333 | 154,276 | 18,528.28 km road length in union |
| landuse | 20,585 | 20,585 | 16,213 | 288.51 km² clipped landuse area; counts assigned 16,213 |
| amenity | 27,652 | 27,652 | 26,012 | 26,012 assigned; includes waste & health subsets |
| shop | 11,791 | 11,791 | 11,499 | 11,499 assigned |
| leisure | 7,733 | 7,733 | 6,714 | 6,714 assigned; 19.77 km² green polygon area |
| natural_water | 18,400 | 18,394 (6 relations skipped) | 15,690 | 27.75 km² water area; 675.38 km waterway length; 3,613 assigned water features; 62.87 km² natural green polygon area |
| transport | 10,600 | 9,036 (1,564 relations skipped) | 8,299 | 8,299 assigned; 4,726 bus stops; 467 railway features |

- **No double counting across wards:** lengths/areas are measured by exact geometric intersection with ward polygons in EPSG:32643; counts are assigned to exactly one ward by representative point (within, else nearest-ward fallback: 5 natural_water, 1 transport). Sum of ward metrics equals the union-clipped overlay totals (tested).
- **Exclusion:** building footprints not extracted (Overpass count showed 811,072 building ways in the bbox); recorded in `osm_processing_summary.json`.
- All 198 wards have `osm_groups_processed=7`, `osm_feature_extraction_complete=True`, `osm_building_footprints_included=False`; every ward has non-zero road length.

### 1.4 Weather (Phase C)

- Open-Meteo Historical Weather API, `https://archive-api.open-meteo.com/v1/archive`, timezone `Asia/Kolkata`, units °C / mm / km/h, requested 2020-02-08..2025-06-19.
- Representative point: `(lon=77.62261029, lat=12.98829098)` from the study-area union; Open-Meteo snapped to response grid cells (recorded: lat 13.0, lon 77.600006, elevation 910 m).
- 12 cached chunks (6 annual chunks × 2 datasets): ERA5-Land hourly (temperature_2m, relative_humidity_2m; locally aggregated to daily mean/min/max; only complete 24-hour days aggregated, otherwise left blank) and ERA5 daily fallback (precipitation_sum, rain_sum, precipitation_hours, wind_speed_10m_max). ERA5-Land precipitation/wind returned null in Open-Meteo and were not used.
- **Coverage:** 1,959/1,959 days, 0 duplicate dates, 0 missing dates, 0 missing values, 0 zero-filled values. Ranges: mean temp 16.6–31.0 °C, RH mean 70.6%, daily precipitation 0–57.5 mm (mean 2.98 mm), max wind 5.0–36.9 km/h.
- **Spatial caveat:** one representative series for the whole study area — **not ward-specific weather**. Native grid ~0.1° (ERA5-Land) and ~0.25° (ERA5). In `panel_ward_day.csv.gz`, each ward-day for a given date carries the same series.

### 1.5 Integrated tables and population alignment

- **Primary population** `83390055…`: 198 rows joined by ward number; 196 exact name matches; ward 46 (`Jayachamarajendra  Nagar`, double space) and ward 119 (`Dharmaraya Swamy Temple wa`) are whitespace/suffix variants (similarity 1.0 and 0.939); all ≥ 0.90. Total 8,443,675 (male 4,391,723; female 4,051,952; SC 960,327; ST 154,938); component sums reconcile exactly. Provenance marked `unverified_census_year` — **not verified Census 2011**.
- **Excluded population** `92ec504c…`: same totals but only 9/198 name matches at the same ward number (median similarity 0.296); **not used for joins**.
- **Supplementary `3bfa8af5…`**: 198 rows; raw ward sums 709.1 km² and 13,478 km road; its own `Total` row says 709.49 km² and 13,483 km (inconsistent with the sum of its ward rows by 0.39 km² / 5 km). Versus independent GIS/OSM:
  - Area: Pearson 0.9984, Spearman 0.9988, median abs relative difference 1.99%, max 18.19% (ward 148 Ejipura). Total difference −2.49 km².
  - Road: Pearson 0.9366, Spearman 0.9409, median abs relative difference 16.9%, max 78.5% (ward 114 Agaram); CSV/OSM ratio 0.727.
  - **Decision:** supplementary reference only; GIS area and OSM road length are the primary spatial measures. Supplementary columns retained with `supp_` prefix and flagged.
- **`ward_features.csv`:** 198 rows × 88 columns (boundary, crosswalk, complaint counts both scenarios, population, OSM, supplementary, densities/shares, provenance flags).
- **`panel_ward_day.csv.gz`:** 198 wards × 1,959 days = **387,882 rows × 23 columns**; complaint totals match (766,646 alias-applied / 753,232 alias-withheld); 136,844 zero-complaint ward-days (35.3%); static ward features repeated per ward and daily weather merged by date. No model trained.

### 1.6 Reproducibility artifacts

- `reports/source_manifest.json` and `reports/source_manifest.md`: 12 raw files (names, bytes, SHA-256, mtime-based dates, explicit unknown URLs), 7 OSM caches + queries/timestamps/attribution, 12 weather chunks + request parameters/null audits, processing parameters, exact package versions, 25 generated outputs with SHA-256.
- `requirements.txt`: pinned from `pip freeze` (22 lines; includes pandas 3.1.2, geopandas 1.2.1, shapely 2.2.0, osmnx 2.2.0, pyproj 3.8.0, pytest 9.2.0, requests 2.34.2, pyogrio 0.13.0).
- Isolated `.venv` (Python 3.14.10); global Python not modified. Python 3.12/3.13 were not installed locally; binary wheels for the geospatial stack were available and worked under 3.14.10.
- Empty `README.md` directory removed and replaced by the real `README.md`.

---

## 2. Files created/changed

**Scripts**
- `src/common.py` — paths, config, normalization, SHA-256 helpers, deterministic crosswalk builder.
- `src/prepare_boundaries.py` — KML → GPKG layers, union, representative point, crosswalk.
- `src/process_complaints.py` — complaint ingestion, alias-applied/withheld counts, `NON Ward` separation, daily counts.
- `src/download_osm.py` — cached Overpass downloader (7 groups, retries/timeouts/User-Agent/attribution).
- `src/process_osm.py` — OSM parsing, union clipping, intersection lengths/areas, unique-ward representative counts, coverage metadata.
- `src/download_weather.py` — cached Open-Meteo hybrid downloader (ERA5-Land hourly + ERA5 daily).
- `src/process_weather.py` — daily aggregation with complete-day policy and source/missing flags.
- `src/build_analysis_tables.py` — integrated ward features, population/supplementary alignment, alias sensitivity, ward-day panel.
- `src/build_manifest.py` — source manifest + output checksums.

**Config / reports / docs**
- `config/ward_aliases.json`
- `reports/data_acquisition_inventory.md` (Phase A; date-span wording corrected to 1,959 inclusive days / 1,954 dates with complaints / 5 gap dates)
- `reports/source_manifest.json`, `reports/source_manifest.md`
- `reports/phase_b_to_e_execution_report.md` (this file)
- `README.md` (replaced empty directory), `requirements.txt`

**Processed data:** 22 files in `data/processed/` (listed in `README.md` §3 and the manifest).
**New raw caches (not original inputs):** 7 OSM gzip JSON + metadata in `data/raw/osm/`; 12 weather gzip JSON + metadata in `data/raw/weather/`.

---

## 3. Errors encountered and resolved

| Where | Error | Resolution |
|---|---|---|
| `process_osm.py` | `UnboundLocalError` on duplicate `del geoms` after roads group | Removed duplicate deletion and rebuilt parse loop. |
| `process_osm.py` | All OSM ward metrics were 0: `_add_metric` looked up source flag names rather than output column names | Mapped metric columns through `column_map`; rerun produced populated metrics. |
| `process_osm.py` | Summary note totals used unweighted overlay total instead of per-column weighted totals | `_overlay_measure` now returns weighted totals; notes renamed/recomputed (`clipped_landuse_area_km2`, `clipped_green_area_km2`, `clipped_water_area_km2`, etc.). |
| `process_osm.py` | `natural_water` summary lacked key `assigned_counts` used by tests/other groups | Added `assigned_counts` alongside `assigned_water_features`. |
| `process_weather.py` | `MergeError: Merge keys are not unique in right dataset` — daily aggregates were assigned onto the hourly frame (one duplicate date per hour) | Build daily frame from `sorted(dates.unique())` with `.to_numpy()` aggregates. |
| `process_weather.py` | pandas 3.14 deprecation warnings for `dt.dayofweek`/`dt.dayofyear` | Switched to `dt.day_of_week`/`dt.day_of_year`. |
| `build_analysis_tables.py` | `KeyError: 'pop_st_male'` — CSV column is `ST Male`, not `ST male` | Fixed rename mapping. |
| `build_analysis_tables.py` | `corr(method="spearman")` attempted to import SciPy (not installed) | Implemented `spearman` as Pearson correlation of average ranks, avoiding SciPy. |
| `build_analysis_tables.py` | `ValueError: invalid literal for int(): 'complaints_2020'` when parsing year columns | Parse year via `int(c.split("_")[1])`. |
| Tests | Several assertion mismatches after first run: GeoPackage returns all geometries as `MultiPolygon`; `approx` scalar vs Series comparison; blank CSV columns read as NaN; wording of sensitivity text | Tests corrected to assert actual conventions (multi-part count, `np.allclose`, `isna`, wording). No data was weakened to pass tests. |

Operational note: Open-Meteo ERA5-Land hourly/daily precipitation and wind variables returned null for all tested dates; hybrid fallback to ERA5 daily was implemented and is recorded in metadata and summaries.

---

## 4. Validation

Command: `.venv/bin/python -m pytest -q`
Latest result: **25 passed**.

Test modules:
- `tests/test_raw_integrity.py` (1) — all 12 original raw files exist with original SHA-256.
- `tests/test_boundaries_and_aliases.py` (4) — 198 valid wards, CRS, 204 parts, union area, crosswalk bijection/basis, provisional alias flags, `NON Ward` label status, config provenance flags.
- `tests/test_complaints.py` (4) — totals, `NON Ward` separation, alias scenario counts, yearly table and correlations.
- `tests/test_osm.py` (4) — cached file checksums vs metadata, processing totals/non-zero coverage, no-double-count invariants and overlay-sum identities, documented skipped relations.
- `tests/test_weather.py` (4) — metadata/cache checksums, complete-day aggregation leaves partial days blank, 1,959 complete plausible days, summary policy.
- `tests/test_analysis_tables.py` (4) — population totals/alignment/exclusion, supplementary comparisons and decision, integrated feature table, panel size/consistency/not-ward-specific weather.
- `tests/test_manifest.py` (4) — manifest raw/OSM/weather/output checksums, unknown provenance preserved, processing parameters.

Raw files were re-verified after all processing: all 12 checksums match the original Phase A values.

---

## 5. Limitations and unresolved items

1. **Provisional aliases are not officially verified.** Two complaint labels carry 13,414 rows; use the alias-withheld scenario for sensitivity. `NON Ward` (2 rows) remains unassigned and separate.
2. **Population provenance unverified.** `83390055…` is used provisionally; do not claim verified Census 2011. `92ec504c…` excluded from joins.
3. **Supplementary area/road CSV provenance unknown; systematic differences from GIS/OSM.** Retained as reference only.
4. **Original raw URLs/download dates unknown**; recorded as unknown, not invented. File mtimes (2026-12-31) are used only as filesystem metadata.
5. **Weather is not ward-specific** and comes from coarse reanalysis grids; precipitation/wind are ERA5 daily fallback because ERA5-Land values were unavailable through Open-Meteo. This limits fine-grained ward-level weather attribution.
6. **OSM limitations:** snapshot of a single retrieval (2026-12-31); completeness/bias varies; building footprints excluded (811,072 building ways); 6 natural_water relations and 1,564 transport relations skipped (no buildable polygon); small nearest-ward fallbacks (5 water, 1 transport); road total includes all highway classes, which is why it exceeds the supplementary CSV's narrower road length.
7. **Complaint data quality:** only hours 01–12 appear; 5 calendar dates have no complaints; 74 rows have literal `null` in `Grievance Status`; no latitude/longitude or ward code in complaints.
8. **Open-Meteo response snapping:** requested representative point snapped to grid cell (13.0, 77.6, 910 m); actual grid cell coordinates are recorded.
9. **Python 3.14.10** was the only local Python; tested with binary wheels; other Python versions not tested.
10. **No forecasting/allocation model has been trained or evaluated.** The ward-day panel is a modeling input only; 35.3% of ward-days are zero-complaint, which future models must handle.

---

## 6. Reproduction commands

```bash
cd /home/akio/capstone/Civic_Intelligence_Capstone
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/prepare_boundaries.py
python src/process_complaints.py
python src/download_osm.py          # uses valid cache if present
python src/process_osm.py
python src/download_weather.py      # uses valid cache if present
python src/process_weather.py
python src/build_analysis_tables.py
python src/build_manifest.py
python -m pytest -q
```

---

## 7. Beginner-friendly explanation

Think of this project as preparing ingredients before cooking. We want to predict, ward by ward and day by day, how many civic complaints (garbage, roads, street lights, etc.) Bengaluru will receive, so resources can be planned.

- **The complaint table** is the "demand history": 766,648 complaints from 8 Feb 2020 to 19 Jun 2025, each tagged with a ward name written by the complaint system. Some names are spelled differently from the official map (e.g. `Someshwara` vs `Atturu`), so we built a careful name-matching list. Two matches are uncertain guesses, so we kept two versions of the numbers — one using the guesses and one refusing to use them — to show how much those guesses matter.
- **The ward map** gives each of the 198 wards a real shape. That lets us measure true area, place complaint counts next to population, and compute densities. It also tells us the population table labelled `Someshwara` differently; we avoided a population file whose ward order clearly didn't match the map.
- **OpenStreetMap** is a free world map. Instead of asking for each ward separately and counting shared roads twice, we downloaded one big rectangle covering all wards, then used geometry to cut roads and parks to each ward. That gives fair, non-overlapping measures like road length per ward and park area.
- **Weather** comes from a global reanalysis (a consistent reconstruction of past weather). Because weather models are coarse, we take one representative point for the whole city; every ward gets the same daily weather. It is a real recorded series, not invented or zero-filled — and it is honest to say it is city-level, not neighbourhood-level.
- **The assembled table (`panel_ward_day.csv.gz`)** has one row per ward per day: how many complaints arrived, what the city-wide weather was, and fixed facts about the ward (population, area, roads, amenities). It is the spreadsheet a forecasting model would learn from.
- **Tests** are automatic checks that protect the rules: raw files never changed, totals add up, `NON Ward` rows were never forced into a ward, and weather was never faked with zeros.

In short: the data foundation is built and checked. The next phase is to train and evaluate the actual forecasting and allocation models on top of this panel.
