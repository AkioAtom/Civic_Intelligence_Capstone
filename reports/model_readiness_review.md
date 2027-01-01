# Model Readiness Review — Pre-Modeling Audit (Read-Only)

**Date:** 2026-12-31
**Scope:** Final read-only review of processed data and tests before forecasting model development.
**Restrictions observed:** No data files were modified. No model was trained. The only file written was this report (`reports/model_readiness_review.md`).

**Overall verdict: READY for forecasting, with conditions.** The panel and ward feature table are structurally sound, leakage is identifiable and contained, and all checks pass. Conditions before model development: choose one target scenario, exclude the target-derived columns and alias flags from features, build lagged/rolling features inside a temporal split, and account for zero-inflation, city-wide zero days, and coarse study-area weather.

---

## 1. Required processed files exist

**Result: PASS — 24/24 processed files present.** All 26 outputs recorded in `reports/source_manifest.json` (24 processed + 2 existing reports) exist and match their recorded SHA-256 checksums.

| Processed file (`data/processed/`) | Exists |
|---|---|
| `alias_sensitivity_by_year.csv` | yes |
| `alias_sensitivity_correlations.csv` | yes |
| `alias_sensitivity_summary.json` | yes |
| `alias_sensitivity_wards.csv` | yes |
| `boundary_preparation_summary.json` | yes |
| `complaint_daily_ward_counts.csv.gz` | yes |
| `complaint_processing_summary.json` | yes |
| `complaint_ward_label_counts.csv` | yes |
| `non_ward_records.csv` | yes |
| `osm_group_coverage.csv` | yes |
| `osm_processing_summary.json` | yes |
| `panel_build_summary.json` | yes |
| `panel_ward_day.csv.gz` | yes |
| `population_alignment_summary.json` | yes |
| `supplementary_area_road_comparison.csv` | yes |
| `unassigned_complaint_labels.csv` | yes |
| `ward_complaint_counts.csv` | yes |
| `ward_features.csv` | yes |
| `ward_osm_features.csv` | yes |
| `ward_population_alignment.csv` | yes |
| `wards_boundaries.gpkg` | yes |
| `wards_crosswalk.csv` | yes |
| `weather_daily_representative.csv` | yes |
| `weather_processing_summary.json` | yes |

Raw OSM cache: 7 gzip files + `retrieval_metadata.json` present. Raw weather cache: 12 gzip files + `retrieval_metadata.json` present.

---

## 2. Test suite

```bash
.venv/bin/python -m pytest -q
```

**Result: 25 passed in 3.24s.** All test modules pass: raw integrity, boundaries/aliases, complaints/alias sensitivity, OSM, weather, analysis tables/panel, and manifest consistency.

---

## 3. Raw source checksums

**Result: PASS — all 12 original raw files unchanged.** Verified two independent ways:
- SHA-256 of every file compared with `reports/source_manifest.json` → 0 missing, 0 changed.
- SHA-256 compared with the original Phase A constants in `tests/test_raw_integrity.py` → 0 mismatches.

Complaint, boundary, and population source files were not modified by this review.

---

## 4. Inspection of `ward_features.csv`

**Shape:** 198 rows × 88 columns. One row per ward (`ward_no` 1–198, unique), no missing values in any column.

| Check | Result |
|---|---|
| Unique wards / unique KML names | 198 / 198 |
| Missing values | 0 across all 88 columns |
| Complaint totals (alias applied / withheld) | 766,646 / 753,232 |
| Population total | 8,443,675 (all component checks = 0) |
| Constant columns | 8 (QA/meta only — see table) |
| Exact duplicate columns | `alias_applied`≡`provisional_alias`; three population check columns all constant 0 |

Note: `ward_features.csv` is a **cross-sectional ward table** whose complaint columns are **full-period aggregates**. It is safe for static covariates and for understanding targets, but must not be merged wholesale as features into a forecasting model.

### 4.1 Column dictionary (all 88 columns)

Role key: **KEY** identifier/key; **FEAT** static numeric feature candidate; **CAT** categorical feature candidate; **REF** supplementary reference (not primary); **TGT** target or target-derived (**must not be a feature**); **META** metadata/QA/constant (exclude from features).

| # | Column | Meaning | Role |
|---:|---|---|---|
| 1 | `ward_no` | Ward number 1–198 from selected KML; join key | KEY |
| 2 | `kml_ward_name` | Official ward name in selected KML boundary | KEY |
| 3 | `zone` | BBMP zone from KML (9 values) | CAT |
| 4 | `division` | BBMP division from KML (30 values) | CAT |
| 5 | `subdivision` | BBMP subdivision from KML (60 values) | CAT |
| 6 | `assembly_constituency` | Assembly constituency from KML (30 values) | CAT |
| 7 | `parliament_constituency` | Parliamentary constituency from KML (4 values) | CAT |
| 8 | `area_sqkm_gis` | Ward area from GIS polygon (EPSG:32643), km² | FEAT |
| 9 | `perimeter_km_gis` | Ward perimeter from GIS polygon, km | FEAT |
| 10 | `centroid_lon` | Ward centroid longitude (WGS 84) | FEAT |
| 11 | `centroid_lat` | Ward centroid latitude (WGS 84) | FEAT |
| 12 | `complaint_ward_label` | Original complaint-system ward label matched to this ward | KEY |
| 13 | `match_basis` | How label was matched: `exact_normalized` (115), `spelling_variant` (81), `provisional_alias` (2) | META |
| 14 | `alias_applied` | Boolean; true only for wards 3 and 65 (provisional alias used). Identical to `provisional_alias` | META |
| 15 | `provisional_alias` | Boolean; true only for wards 3 and 65; alias is not officially verified | META |
| 16 | `complaint_count_alias_applied` | Total complaints 2020-02-08..2025-06-19 assigned with aliases applied (full-period total) | **TGT** |
| 17 | `complaint_count_alias_withheld` | Total complaints assigned with both aliases withheld (wards 3, 65 = 0); alternative target definition | **TGT** |
| 18 | `difference_alias_minus_withheld` | Rows added by applying aliases (0 except ward 3 = 11,376; ward 65 = 2,038) | **TGT** |
| 19 | `complaints_2020` | Alias-applied complaint count in 2020 (from 8 Feb) | **TGT** |
| 20 | `complaints_2021` | Alias-applied complaint count in 2021 | **TGT** |
| 21 | `complaints_2022` | Alias-applied complaint count in 2022 | **TGT** |
| 22 | `complaints_2023` | Alias-applied complaint count in 2023 | **TGT** |
| 23 | `complaints_2024` | Alias-applied complaint count in 2024 | **TGT** |
| 24 | `complaints_2025` | Alias-applied complaint count in 2025 (partial year, through 19 Jun) | **TGT** |
| 25 | `pop_ward_name_raw` | Ward name as written in primary population CSV | KEY |
| 26 | `pop_total` | Total population, primary CSV `83390055…` (provisional, provenance unverified) | FEAT |
| 27 | `pop_male` | Male population | FEAT |
| 28 | `pop_female` | Female population | FEAT |
| 29 | `pop_sc` | Scheduled Caste population | FEAT |
| 30 | `pop_sc_male` | SC male population | FEAT |
| 31 | `pop_sc_female` | SC female population | FEAT |
| 32 | `pop_st` | Scheduled Tribe population | FEAT |
| 33 | `pop_st_male` | ST male population | FEAT |
| 34 | `pop_st_female` | ST female population | FEAT |
| 35 | `pop_assembly_constituency` | Assembly constituency as recorded in population CSV (numbered uppercase format, e.g. `150-YELAHANKA`); redundant with #6 in different format (28 vs 30 distinct strings) | CAT (redundant) |
| 36 | `pop_sex_sum_check` | `pop_male + pop_female − pop_total`; constant 0 | META |
| 37 | `pop_sc_components_check` | `pop_sc_male + pop_sc_female − pop_sc`; constant 0 | META |
| 38 | `pop_st_components_check` | `pop_st_male + pop_st_female − pop_st`; constant 0 | META |
| 39 | `supp_ward_name_raw` | Ward name as written in supplementary CSV `3bfa8af5…` | KEY |
| 40 | `supp_area_sqkm_csv` | Ward area reported in supplementary CSV; differs from GIS (median 2.0%, max 18.2%) | REF |
| 41 | `supp_road_length_km_csv` | Road length reported in supplementary CSV (13,478 km total; 73% of OSM total; method/year unknown) | REF |
| 42 | `osm_road_length_km` | OSM highway length clipped to ward, all highway classes, km | FEAT |
| 43 | `osm_road_length_major_km` | Major-road length: motorway/trunk/primary/secondary/tertiary and their links, km | FEAT |
| 44 | `osm_road_length_local_km` | Local-road length: residential, living_street, service, unclassified, track, road, km | FEAT |
| 45 | `osm_road_length_pedestrian_km` | Footway/path/cycleway/pedestrian/steps/bridleway/corridor length, km | FEAT |
| 46 | `osm_landuse_area_km2` | All OSM landuse polygon area clipped to ward, km² | FEAT |
| 47 | `osm_landuse_residential_km2` | Residential landuse polygon area, km² | FEAT |
| 48 | `osm_landuse_commercial_km2` | Commercial/retail landuse polygon area, km² | FEAT |
| 49 | `osm_landuse_industrial_km2` | Industrial/construction/quarry landuse area, km² | FEAT |
| 50 | `osm_landuse_green_km2` | Green/farm landuse area (forest, grass, meadow, farmland, etc.), km² | FEAT |
| 51 | `osm_landuse_count` | Number of OSM landuse features assigned to ward (assigned to one ward only) | FEAT |
| 52 | `osm_amenity_count` | Number of OSM amenity features assigned to ward | FEAT |
| 53 | `osm_amenity_waste_count` | Waste-related amenities (waste_basket, recycling, waste_disposal, transfer_station, dump sites) | FEAT |
| 54 | `osm_amenity_health_count` | Health amenities (hospital, clinic, doctors, pharmacy, etc.) | FEAT |
| 55 | `osm_amenity_education_count` | Education amenities (school, college, university, library, etc.) | FEAT |
| 56 | `osm_amenity_food_count` | Food/drink amenities (restaurant, cafe, fast_food, bar, etc.) | FEAT |
| 57 | `osm_amenity_public_count` | Public amenities (police, fire, townhall, post office, toilets, place_of_worship, bank, parking, etc.) | FEAT |
| 58 | `osm_shop_count` | Number of OSM shop features assigned to ward | FEAT |
| 59 | `osm_leisure_count` | Number of OSM leisure features assigned to ward | FEAT |
| 60 | `osm_leisure_green_count` | Green leisure features (park, garden, playground, nature_reserve, pitch, etc.) | FEAT |
| 61 | `osm_leisure_green_area_km2` | Clipped polygon area of green leisure features, km² | FEAT |
| 62 | `osm_water_area_km2` | Natural/water polygon area clipped to ward, km² | FEAT |
| 63 | `osm_waterway_length_km` | Waterway line length clipped to ward, km | FEAT |
| 64 | `osm_water_feature_count` | Count of water/waterway features assigned to ward (3,613 total) | FEAT |
| 65 | `osm_natural_green_area_km2` | Clipped area of natural green polygons (wood, forest, scrub, grassland, heath), km² | FEAT |
| 66 | `osm_transport_count` | Number of OSM transport features assigned to ward | FEAT |
| 67 | `osm_bus_stop_count` | Bus stop/platform features assigned to ward | FEAT |
| 68 | `osm_railway_count` | Railway station/halt/tram/subway/platform features assigned to ward | FEAT |
| 69 | `osm_road_density_km_per_sqkm` | `osm_road_length_km / area_sqkm_gis` | FEAT |
| 70 | `osm_road_major_density_km_per_sqkm` | `osm_road_length_major_km / area_sqkm_gis` | FEAT |
| 71 | `osm_amenity_density_per_sqkm` | `osm_amenity_count / area_sqkm_gis` | FEAT |
| 72 | `osm_shop_density_per_sqkm` | `osm_shop_count / area_sqkm_gis` | FEAT |
| 73 | `osm_landuse_fraction` | `osm_landuse_area_km2 / area_sqkm_gis`; can exceed 1 (ward 87 HAL Airport = 1.072) because OSM polygons overlap/sum separately; 2 wards are 0 | FEAT (caveat) |
| 74 | `osm_water_fraction` | `osm_water_area_km2 / area_sqkm_gis` | FEAT |
| 75 | `osm_groups_processed` | Number of OSM groups processed; constant 7 | META |
| 76 | `osm_building_footprints_included` | Constant False (building footprints excluded) | META |
| 77 | `osm_feature_extraction_complete` | Constant True | META |
| 78 | `pop_density_per_sqkm` | `pop_total / area_sqkm_gis` | FEAT |
| 79 | `sex_ratio_females_per_1000_males` | `pop_female / pop_male × 1000` | FEAT |
| 80 | `complaint_share_alias_applied` | Ward share of all 766,648 raw complaint rows (denominator includes 2 `NON Ward` rows) | **TGT** |
| 81 | `complaints_per_1000_pop_alias_applied` | Full-period alias-applied complaints per 1,000 population | **TGT** |
| 82 | `complaints_per_1000_pop_alias_withheld` | Full-period alias-withheld complaints per 1,000 population | **TGT** |
| 83 | `population_provenance_status` | Constant `unverified_census_year` | META |
| 84 | `supplementary_data_use_status` | Constant `supplementary_reference_only` | META |
| 85 | `pop_name_exact` | True if KML/population names match exactly (196/198 true; wards 46, 119 false) | META |
| 86 | `pop_name_similarity` | Name similarity score (0.939–1.0) | META |
| 87 | `supp_name_exact` | True if KML/supplementary names match exactly | META |
| 88 | `supp_name_similarity` | Supplementary name similarity score (0.788–1.0) | META |

**Leakage summary for `ward_features.csv` (never use as forecasting features):** columns **16–24, 80–82** — `complaint_count_alias_applied`, `complaint_count_alias_withheld`, `difference_alias_minus_withheld`, `complaints_2020`…`complaints_2025`, `complaint_share_alias_applied`, `complaints_per_1000_pop_alias_applied`, `complaints_per_1000_pop_alias_withheld`. They are computed from the outcome being predicted (several over the full study period, i.e. they include future outcomes). The alias flags (14, 15) are scenario metadata and should also be excluded from features.

**Usable static feature candidates in `ward_features.csv` (53 numeric/categorical, 54 if `pop_assembly_constituency` is normalized):** area/perimeter/centroid (4), five KML administrative categoricals, nine population counts, 33 OSM raw metrics + densities/fractions, `pop_density_per_sqkm`, `sex_ratio_females_per_1000_males`. `supp_area_sqkm_csv` and `supp_road_length_km_csv` are reference only.

---

## 5. Inspection of `panel_ward_day.csv.gz`

**Shape:** 387,882 rows × 23 columns = 198 wards × 1,959 days. No missing values in any column; `(date, ward_no)` is unique.

### 5.1 Column dictionary (all 23 columns)

| # | Column | Meaning | Role |
|---:|---|---|---|
| 1 | `date` | Calendar date, ISO `YYYY-MM-DD`, 2020-02-08 to 2025-06-19 (Asia/Kolkata complaint dates) | KEY / time index |
| 2 | `ward_no` | Ward number 1–198 (KML) | KEY / group |
| 3 | `complaint_count_alias_applied` | Complaints for that ward and date, provisional aliases applied | **TARGET A** — never feature |
| 4 | `complaint_count_alias_withheld` | Complaints for that ward and date, provisional aliases withheld | **TARGET B / leakage** — never feature when Target A is used; if Target B is used, column 3 is leakage |
| 5 | `temperature_2m_mean_c` | Study-area daily mean 2 m temperature, °C (ERA5-Land hourly mean) | FEATURE (timing caveat) |
| 6 | `temperature_2m_max_c` | Study-area daily max 2 m temperature, °C | FEATURE (timing caveat) |
| 7 | `temperature_2m_min_c` | Study-area daily min 2 m temperature, °C | FEATURE (timing caveat) |
| 8 | `relative_humidity_2m_mean_pct` | Study-area daily mean relative humidity, % | FEATURE (timing caveat) |
| 9 | `precipitation_sum_mm` | Study-area daily precipitation total, mm (ERA5 daily fallback) | FEATURE (timing caveat) |
| 10 | `rain_sum_mm` | Study-area daily rain total, mm; **identical to column 9 in all 387,882 rows** | FEATURE (duplicate — drop one) |
| 11 | `precipitation_hours` | Hours with precipitation (0–24) | FEATURE (timing caveat) |
| 12 | `wind_speed_10m_max_kmh` | Study-area daily maximum 10 m wind speed, km/h | FEATURE (timing caveat) |
| 13 | `area_sqkm_gis` | Ward area, km² | FEATURE (static) |
| 14 | `pop_total` | Ward total population (provisional source) | FEATURE (static) |
| 15 | `pop_density_per_sqkm` | `pop_total / area_sqkm_gis` | FEATURE (static) |
| 16 | `osm_road_density_km_per_sqkm` | OSM road length / ward area | FEATURE (static) |
| 17 | `osm_road_major_density_km_per_sqkm` | OSM major-road length / ward area | FEATURE (static) |
| 18 | `osm_amenity_density_per_sqkm` | OSM amenity count / ward area | FEATURE (static) |
| 19 | `osm_shop_density_per_sqkm` | OSM shop count / ward area | FEATURE (static) |
| 20 | `osm_landuse_fraction` | OSM landuse area / ward area (can exceed 1; 2 wards 0) | FEATURE (static, caveat) |
| 21 | `osm_water_fraction` | OSM water area / ward area | FEATURE (static) |
| 22 | `alias_applied` | Scenario flag; true only for wards 3 and 65 | META / exclude |
| 23 | `provisional_alias` | Identical to column 22 | META / exclude |

**Feature count:** 17 columns are candidate features (8 weather + 9 static); after dropping the duplicate `rain_sum_mm`, **16 distinct candidate features** in the panel. Static geography is currently limited to 9 ward-level variables; more static features (population structure, detailed OSM counts, administrative categories) exist in `ward_features.csv` and can be safely joined by `ward_no` after excluding leakage columns.

---

## 6. Forecasting features vs. leakage

### 6.1 Safe to use (subject to caveats)

- **Ward-day weather (cols 5–12):** legitimate covariates, but see temporal availability caveat below. Drop `rain_sum_mm` or `precipitation_sum_mm` (perfectly duplicate).
- **Static ward geography / infrastructure (panel cols 13–21):** area, population, density, OSM road density, major-road density, amenity density, shop density, landuse fraction, water fraction. Safe because they are not derived from complaint outcomes and are constant over time. Caveats: population provenance is unverified; OSM is a single snapshot with coverage bias; landuse fraction >1 in ward 87 should be capped or documented; two wards have 0 OSM landuse (Shivaji Nagar, Katriguppe) — keep zeros and missing-data flags in mind, do not treat them as missing by accident.
- **Additional static features from `ward_features.csv` after safe join on `ward_no`:** population counts (total, male, female, SC/ST and components), `pop_density_per_sqkm`, `sex_ratio_females_per_1000_males`, `area_sqkm_gis`, `perimeter_km_gis`, `centroid_lon`, `centroid_lat`, `zone`, `division`, `subdivision`, `assembly_constituency`, `parliament_constituency`, and OSM raw length/area/count metrics and densities (cols 42–74). Note high collinearity: population components sum to `pop_total`; densities are deterministic functions of raw counts and `area_sqkm_gis`; road major/local/pedestrian sum to total road length. Choose either raw or derived per family or use regularized models.

### 6.2 Must NOT be used as features (leakage)

| Dataset | Columns | Why |
|---|---|---|
| `panel_ward_day.csv.gz` | `complaint_count_alias_withheld` when target is `complaint_count_alias_applied` (and vice versa) | It is the same outcome under an alternative alias assumption; for 196 wards it equals the target exactly. Using both is direct target leakage. |
| `panel_ward_day.csv.gz` | `alias_applied`, `provisional_alias` | Not outcome-derived, but they flag exactly the two wards whose counts are zero by construction in the withheld scenario; using them lets a model memorize the alias artifact. Keep as metadata for scenario masking/sensitivity only. |
| `ward_features.csv` | `complaint_count_alias_applied`, `complaint_count_alias_withheld`, `difference_alias_minus_withheld` | Full-period outcome totals / scenario differences. |
| `ward_features.csv` | `complaints_2020` … `complaints_2025` | Annual outcome totals; include future outcomes relative to any forecast origin. |
| `ward_features.csv` | `complaint_share_alias_applied` | Target share of total complaints. |
| `ward_features.csv` | `complaints_per_1000_pop_alias_applied`, `complaints_per_1000_pop_alias_withheld` | Full-period complaint rates (target normalized by population). |

**Also exclude from feature matrices (not leakage, but non-informative or harmful):**
- Identifiers/strings: `ward_no` as a raw ordinal number (use as key/group or category), `kml_ward_name`, `complaint_ward_label`, `pop_ward_name_raw`, `supp_ward_name_raw` (unless deliberately target-encoding, which must be fold-safe; simplest to omit).
- Provenance/QA/metadata/constants: `match_basis`, `pop_sex_sum_check`, `pop_sc_components_check`, `pop_st_components_check`, `osm_groups_processed`, `osm_building_footprints_included`, `osm_feature_extraction_complete`, `population_provenance_status`, `supplementary_data_use_status`, `pop_name_exact`, `pop_name_similarity`, `supp_name_exact`, `supp_name_similarity`.
- Supplementary reference columns `supp_area_sqkm_csv`, `supp_road_length_km_csv` (not leakage, but source/method unknown and systematically different; optional sensitivity check only).
- `pop_assembly_constituency` (redundant with `assembly_constituency` in a different format).

### 6.3 Temporal leakage warnings beyond target columns

1. **Same-day weather:** `temperature_2m_*`, `relative_humidity_2m_mean_pct`, `precipitation_*`, `rain_sum_mm`, `wind_speed_10m_max_kmh` are observed values for the forecast day. If the forecast is issued before that day (the realistic operational setting), these are **not known at the forecast origin** and using them leaks future information. Use lagged weather (e.g. `shift(1)` per ward, or lag ≥ 1 day), rolling weather up to day `t−1`, or forecast weather. Same-day weather is legitimate only for retrospective/nowcast analysis.
2. **Lag/rolling target features:** none exist yet. If created, always shift by at least one day within each ward (`groupby("ward_no")` then `shift(1)`) and compute rolling windows with a closed right boundary before day `t`. Never use `expanding()`/`rolling()` on the full series before splitting.
3. **Split strategy:** do **not** use random row splits. Split by date in chronological order (train earliest, validate next, test latest). If spatial generalization is claimed, add group-wise evaluation by ward. All target encodings, scaling, imputation and feature selection must be fit on training dates only.
4. **Full-period aggregates:** any feature computed over the full study period (including all columns listed in §6.2) is leakage for a forecasting model regardless of whether it looks like a rate or share.

---

## 7. Panel chronological structure check

| Check | Result |
|---|---|
| Row count | 387,882 = 198 × 1,959 |
| Distinct dates | 1,959; min 2020-02-08; max 2025-06-19; every consecutive calendar day present |
| Distinct wards | 198 |
| Rows per date | 198 for every date |
| Rows per ward | 1,959 for every ward |
| Date gaps / duplicates | 0 missing calendar dates; 0 duplicate `(date, ward_no)` pairs |
| Per-ward chronological continuity | Every ward has every date once, strictly consecutive daily steps in ascending order |
| Weather alignment | Each date carries one weather series, identical across all 198 wards — **not ward-specific** |
| Static feature invariance | All 9 static features constant within each ward and exactly match `ward_features.csv` |
| Complaint sums | Panel totals = ward totals = 766,646 (applied) and 753,232 (withheld); per-year totals match raw complaint counts |
| **Global file ordering** | **Sorted by `ward_no`, then `date` (ward-major), NOT globally by date.** `date` is a string and is not monotonically increasing in file order. Per-ward series are chronological, so structure is correct, but sort by `["date","ward_no"]` or pivot before using sequence-oriented libraries. |

### Target observations relevant to modeling

- Target A (`complaint_count_alias_applied`): mean 1.977, median 1, max 160, zero 35.28% (136,844 ward-days), non-negative integers.
- Target B (`complaint_count_alias_withheld`): mean 1.942, median 1, max 160, zero 36.06%; differs from Target A on 3,008 ward-days (wards 3 and 65 only).
- **Zero-inflation:** roughly one third of ward-days have zero complaints — plan for count models (Poisson/Negative Binomial, hurdle/zero-inflated) or log1p regression, and avoid plain accuracy.
- **Outliers:** 49 ward-days have ≥ 50 complaints; maximum 160 (ward 59, 2024-11-23). Right-skewed heavy tail.
- **Five city-wide zero days** (all wards zero): 2023-02-20, 2024-08-30, 2024-08-31, 2024-09-01, 2024-09-02. These are days with no complaint rows at all and may reflect reporting system downtime rather than zero demand. They are genuine zeros in the data (not missing values) and must not be silently imputed; consider a sensitivity check or an outage indicator if modeling.
- **2024 volume jump** (207,016 complaints vs ~91k–119k in prior years) and partial 2025 (through 19 Jun) mean level shifts over time; temporal validation and trend features are important.
- **Alias sensitivity:** if using Target A, report results under Target B as sensitivity for wards 3/65; if using Target B, those two wards have structural zeros and the model cannot learn their demand without the alias assumption.

---

## 8. Readiness verdict and recommendations

**Is the project ready for forecasting? Yes — data-ready, conditional on proper feature handling.**

Strengths:
- Complete, balanced, gap-free daily panel with verified integrity (25 tests, raw checksums unchanged, manifest checksums match).
- Clear separation of targets, static features, weather, and metadata; leakage-prone columns are concentrated in known columns.
- Alias sensitivity, `NON Ward` separation, population alignment, and OSM/weather provenance are all documented.

Conditions before modeling:
1. **Choose one target** (`complaint_count_alias_applied` recommended as primary; `complaint_count_alias_withheld` as sensitivity). Drop the other target and both alias flags from features.
2. **Never use target-derived ward_features columns** (list in §6.2). Join only safe static columns by `ward_no`.
3. **Build time-aware features inside each ward:** lags (≥1 day), rolling means/counts ending at `t−1`, day-of-week, month, holiday/calendar indicators, and lagged or forecast weather rather than same-day realized weather for true ahead-of-day forecasting.
4. **Use temporal train/validation/test splits by date**, with no shuffling; fit all preprocessing on training dates only.
5. **Drop duplicate `rain_sum_mm`** (keep `precipitation_sum_mm`); avoid including all collinear population/OSM raw + derived families without regularization or selection.
6. **Model zero-inflation and heavy tail**, and test sensitivity to the five city-wide zero days and the 2024 level shift.
7. **Carry provenance caveats:** provisional aliases (not officially verified), unverified population year, single-snapshot OSM coverage, and city-level weather. Report them alongside any model results.

Recommended baseline sequence: Poisson/negative-binomial GLM with ward and date fixed effects or lag features → gradient-boosted count regression (e.g. LightGBM/XGBoost Poisson objective) with lag/rolling and static features → compare against naive baselines (ward historical mean, previous-week same-day count, global daily mean). Evaluate with MAE/RMSE on counts plus Poisson deviance and calibration by ward, and always report both alias scenarios.
