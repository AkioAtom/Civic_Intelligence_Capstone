# Phase F2.2 — Leakage-Safe Feature Engineering and Dataset Construction Report

**Date:** 2027-01-01  
**Branch:** `feature/daily-forecasting`  
**Scope:** Phase F2.2 feature engineering and dataset construction only. No scalers/preprocessors were fitted, no models were trained or evaluated, and no performance claim is made.  
**Status:** Complete; all required F2 feature datasets and verification tests were generated and the full test suite passes.

---

## 1. Files created / modified

### Created
- `src/build_f2_features.py` — leakage-safe F1 base rebuild/check, OSM and lagged-weather joins, experiment B/C/D dataset generation, validation helpers, and F2 split-guard helper.
- `tests/test_f2_features.py` — 12 automated F2.2 tests covering features, joins, timing, leakage guards, split guards, and F1 artifact integrity.
- `models/f2/features_alias_applied_B.csv.gz`
- `models/f2/features_alias_applied_C.csv.gz`
- `models/f2/features_alias_applied_D.csv.gz`
- `models/f2/features_alias_withheld_B.csv.gz`
- `models/f2/features_alias_withheld_C.csv.gz`
- `models/f2/features_alias_withheld_D.csv.gz`
- `models/f2/feature_schema.json`
- `models/f2/feature_build_summary.json`
- `reports/forecasting/phase_f2_feature_engineering_report.md` — this report.

### Modified
- None. No existing source, test, dependency, Phase A–E processed/raw data, F1 model artifact, existing report, or F1 feature table was modified.
- The existing Phase F2.1 audit report `reports/forecasting/phase_f2_feature_integration_audit.md` was left untouched.
- Experiment **A** continues to use the existing saved F1 feature tables; no duplicate A dataset was created under `models/f2/`.

---

## 2. Experiment definitions, feature lists, and counts

All F2 experiment tables contain metadata columns `date`, `ward_no`, `target`, the ordered feature columns below, and `split`. Feature columns are ordered as F1 base, then OSM (where included), then weather (where included).

| Experiment | Blocks | Feature count | Feature columns |
|---|---|---:|---|
| A | F1 historical/calendar only | 11 | Existing F1 benchmark; not rewritten |
| B | F1 + static OSM | 44 | A features + 33 OSM features |
| C | F1 + lagged weather | 20 | A features + 9 weather features |
| D | F1 + static OSM + lagged weather | 53 | A features + 33 OSM + 9 weather features |

### F1 base block (11, unchanged F1 logic)
`lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_14`, `roll_mean_28`, `roll_max_7`, `day_of_week`, `month`, `is_weekend`

### OSM block (33, static, joined on `ward_no`)
`osm_road_length_km`, `osm_road_length_major_km`, `osm_road_length_local_km`, `osm_road_length_pedestrian_km`, `osm_road_density_km_per_sqkm`, `osm_road_major_density_km_per_sqkm`, `osm_landuse_area_km2`, `osm_landuse_residential_km2`, `osm_landuse_commercial_km2`, `osm_landuse_industrial_km2`, `osm_landuse_green_km2`, `osm_landuse_count`, `osm_landuse_fraction`, `osm_amenity_count`, `osm_amenity_waste_count`, `osm_amenity_health_count`, `osm_amenity_education_count`, `osm_amenity_food_count`, `osm_amenity_public_count`, `osm_amenity_density_per_sqkm`, `osm_shop_count`, `osm_shop_density_per_sqkm`, `osm_leisure_count`, `osm_leisure_green_count`, `osm_leisure_green_area_km2`, `osm_natural_green_area_km2`, `osm_water_area_km2`, `osm_waterway_length_km`, `osm_water_feature_count`, `osm_water_fraction`, `osm_transport_count`, `osm_bus_stop_count`, `osm_railway_count`

### Weather block (9, prior-only, joined on `date`)
Seven lag-1 features:
- `w_temperature_2m_mean_c_lag1`
- `w_temperature_2m_max_c_lag1`
- `w_temperature_2m_min_c_lag1`
- `w_relative_humidity_2m_mean_pct_lag1`
- `w_precipitation_sum_mm_lag1`
- `w_precipitation_hours_lag1`
- `w_wind_speed_10m_max_kmh_lag1`

Two prior-only 7-day rolling means:
- `w_temperature_2m_mean_c_roll_mean_7` = mean over dates `t-7..t-1`
- `w_precipitation_sum_mm_roll_mean_7` = mean over dates `t-7..t-1`

### Exclusions
Not present in any F2 feature table: complaint-derived aggregates, the other alias scenario's target as a feature, `alias_applied` / `provisional_alias` flags, population fields, ward/OSM identifiers and metadata, same-day weather, raw weather source columns, `rain_sum_mm` duplicate, weather metadata columns, and `area_sqkm_gis`.

---

## 3. F1 base feature equality

For each scenario, the historical/calendar block was rebuilt independently from the panel using only that scenario's target column and the unchanged `forecasting_utils.build_features` logic, then compared against the saved F1 feature table.

| Scenario | Rows compared | F1 features | Max absolute difference | NaN pattern equal | Target/split equal | Exact match |
|---|---:|---:|---:|---|---|---|
| `alias_applied` | 387,882 | 11 | **0.0** | Yes | Yes | Yes |
| `alias_withheld` | 387,882 | 11 | **0.0** | Yes | Yes | Yes |

The test suite independently re-checks all 11 F1 feature columns for B, C, and D against `models/baseline/features_<scenario>.csv.gz` and confirms maximum difference exactly zero with identical NaN patterns, keys, split labels, and targets.

---

## 4. Join verification

### OSM → ward-day (`ward_no`)
| Check | Result |
|---|---|
| Source | `data/processed/ward_osm_features.csv` |
| Source wards | 198 unique wards `1..198`, no duplicates |
| Join key / cardinality | `ward_no`; many ward-days to one ward |
| Rows before → after | 387,882 → 387,882 (no row loss/duplication) |
| Missing feature values | 0 |
| Static per ward | Maximum unique value per ward per OSM column = 1 |
| Source consistency | All 33 values match the OSM source exactly (atol `1e-12` in tests) |
| Validated for | B and D, both alias scenarios |

### Weather → ward-day (`date` only)
| Check | Result |
|---|---|
| Source | `data/processed/weather_daily_representative.csv` |
| Unique daily dates | 1,959 (`2020-02-08`–`2025-06-19`) |
| Join key / cardinality | `date`; many ward-days to one date |
| Rows before → after | 387,882 → 387,882 (no row loss/duplication) |
| Broadcast equality | Maximum unique value per date per weather feature = 1; all 198 wards share the same weather features on each date |
| Source consistency | All 9 feature values match independently recomputed prior-only source definitions |
| Validated for | C and D, both alias scenarios |

No OSM ward identifier, metadata, GIS boundary, population, or complaint-derived column was loaded as a feature. OSM features remain the present-day 2026 snapshot; they were not treated as historical geography.

---

## 5. Weather timing verification

Weather features were computed on the **unique sorted daily weather series before broadcasting to wards**:

- **Lag-1 definition:** source variable on date `t-1`.
- **Rolling definition:** `shift(1)` followed by a 7-day rolling window with `min_periods=7`, giving dates `t-7..t-1`.
- **Boundary checks:**
  - `2020-02-08`: lag-1 values are missing by construction.
  - `2020-02-09`: lag-1 equals source weather on `2020-02-08`.
  - `2020-02-08`–`2020-02-14`: rolling means are missing by construction.
  - `2020-02-15`: first date with all 9 weather features complete; rolling means equal source values over `2020-02-08`–`2020-02-14`.
- **Same-day/future protection:** all same-day weather, future weather, raw source columns, and `rain_sum_mm` were excluded. The future-mutation test mutates weather from a date `t` onward and confirms features at `t` and earlier are unchanged, while the next day's lag sees the mutated `t` value.
- **Startup alignment:** the 7 incomplete weather dates fall entirely inside the retained F1 28-day startup exclusion (rows starting `2020-02-08`, first complete modeling date `2020-03-07`), so no usable training, validation, or test row has missing F2 weather features.

---

## 6. Train / validation / test row counts and missingness

Saved tables retain all 387,882 rows (198 wards × 1,959 days), retaining the F1 28-day startup rows rather than dropping them. For model fitting, the same 5,544 startup rows per scenario remain excluded by the unchanged F1 missing-history rule.

| Split | Dates (inclusive) | Days | Wards | Rows (per scenario, each experiment) |
|---|---|---:|---:|---:|
| Train (all) | `2020-02-08`–`2023-12-31` | 1,423 | 198 | 281,754 |
| Train usable | `2020-03-07`–`2023-12-31` | 1,395 | 198 | 276,210 |
| Train startup excluded | `2020-02-08`–`2020-03-06` | 28 | 198 | 5,544 |
| Validation | `2024-01-01`–`2024-12-31` | 366 | 198 | 72,468 |
| Test | `2025-01-01`–`2025-06-19` | 170 | 198 | 33,660 |
| **Total** | `2020-02-08`–`2025-06-19` | **1,959** | **198** | **387,882** |

The same counts hold for **B, C, and D under both alias scenarios**.

| Check | B | C | D |
|---|---:|---:|---:|
| Feature count | 44 | 20 | 53 |
| Total rows | 387,882 | 387,882 | 387,882 |
| Unique `(date, ward_no)` keys | Yes | Yes | Yes |
| Usable training rows | 276,210 | 276,210 | 276,210 |
| Startup rows excluded from fitting | 5,544 | 5,544 | 5,544 |
| Missing feature values in usable training | 0 | 0 | 0 |
| Missing feature values in validation | 0 | 0 | 0 |
| Missing feature values in test | 0 | 0 | 0 |
| Missing values outside startup rows | 0 | 0 | 0 |

Suspected reporting-outage observations were preserved unchanged; no outage indicator was added, and no rows were removed from validation or test.

---

## 7. Alias scenario verification

- Each scenario's historical features were built independently from only its own source target:
  - `alias_applied` → `complaint_count_alias_applied`
  - `alias_withheld` → `complaint_count_alias_withheld`
- Tests confirm each scenario's `target` matches its own panel source column, not the other scenario.
- Target values differ only for alias wards **3 and 65** (3,008 rows differ), consistent with F1.
- Non-alias ward historical features are identical between scenarios; alias-ward histories differ.
- Calendar, OSM, and lagged-weather features are identical across scenarios on the same `(date, ward_no)`.
- Saved targets are unchanged from the F1 benchmark and preserve original observations.

Target sums by split (all experiments per scenario):

| Scenario | Split | Target sum |
|---|---|---:|
| `alias_applied` | Train | 432,658 |
| `alias_applied` | Validation | 207,016 |
| `alias_applied` | Test | 126,972 |
| `alias_withheld` | Train | 425,097 |
| `alias_withheld` | Validation | 203,632 |
| `alias_withheld` | Test | 124,503 |

---

## 8. Test results

### New F2.2 tests
Command:
```bash
.venv/bin/python -m pytest tests/test_f2_features.py -q
```
Output:
```text
............                                                             [100%]
12 passed in 24.23s
```

Coverage includes F1 base equality, exact feature counts/allow-lists, OSM cardinality and static-per-ward checks, weather lag/rolling correctness, future-mutation invariance, same weather across wards per date, modeling-row missingness, duplicate key checks, scenario separation, identical B/C/D keys and targets, test-date split guards, and F1 artifact hashes.

### Complete test suite
Command:
```bash
.venv/bin/python -m pytest -q
```
Output:
```text
.........................................................                [100%]
57 passed in 46.98s
```

No test failures.

---

## 9. Hash verification of unchanged F1 artifacts

SHA-256 hashes of all 13 files under `models/baseline/` were captured before feature construction and re-computed afterward. All hashes matched exactly, and the test suite verifies the same expected hashes against the current files. No F1 artifact was added, removed, or modified.

| F1 artifact (`models/baseline/`) | SHA-256 |
|---|---|
| `feature_schema.json` | `0e29cb808f39f7820675a5d765c629a3343b7abcd267828e3024d7c276e84b34` |
| `feature_summary.json` | `bc0d776a629492c20db21c6eeee4c0b9c593541d9b876b929a65841d00c4707a` |
| `features_alias_applied.csv.gz` | `7474d36f11db79ccb5c26674eb271dc846b0ce2c6d3050e3d978d2d7d4702c40` |
| `features_alias_withheld.csv.gz` | `cf65e70d65a4e86ad71ccbce22e726023a1f1f05f986ba7b103cdd9c65ae58e6` |
| `hgb_alias_applied.joblib` | `10b0fab24d3ed47aacd3e985d0856ed88e789efb75a4fc8ee7154263e84a7e05` |
| `hgb_alias_withheld.joblib` | `6b0b3fab60a7577e1994e61bf3735d92f3d46b9c89e3ff34b325a0de9a61f332` |
| `model_config.json` | `641731ae19e76db82bf1e918f3d7db693b6818d12dae19fa74e6aae326e158f2` |
| `poisson_alias_applied.joblib` | `6909ddd9b7949e37e17d0aa43cf18f8d1a01e962c8d8be755373afd248d7d74c` |
| `poisson_alias_withheld.joblib` | `5dc97f4194ee921c9dced8bb090909c735e74dc27327d045cb45c90ee3c2e9e3` |
| `predictions_alias_applied.csv.gz` | `0f796e5d335b0d45ac4b766fb4787da2d56abc5a05d66694e10a52313e3ef461` |
| `predictions_alias_withheld.csv.gz` | `a221e0274e565582ca6abe22c625419eb952f41fd565d389fdfb3356fae34c8b` |
| `weekday_averages_alias_applied.csv` | `d379f77e75d73e8347e345a6922d6c9431db1ddb0bf28cb131959dcaa1abbf77` |
| `weekday_averages_alias_withheld.csv` | `13b8e11ee57ef7e261c12f18adf346fd7e571631ee01975b2ee44eb9fb55f4cb` |

### Generated F2 output hashes
The six feature tables and `feature_schema.json` match the hashes recorded in `models/f2/feature_build_summary.json`:

| Output | SHA-256 |
|---|---|
| `models/f2/feature_schema.json` | `e274379ed466ed950d99e340a49bd2658cb00cd26657f6d14ea32daa2da9ed54` |
| `models/f2/features_alias_applied_B.csv.gz` | `5334a4dbebaff9fd85140804b04cad56ce8f6789dcaf4c4ea2d8894ada23808d` |
| `models/f2/features_alias_applied_C.csv.gz` | `cbe86e64ce2971b933f70deaacadfb88653a59cae5e0c2898b3bfaa29d273aab` |
| `models/f2/features_alias_applied_D.csv.gz` | `d323baa1d56f578209dbb45a86bee40a84c8c1531da5ae52adbdac8b6d879c15` |
| `models/f2/features_alias_withheld_B.csv.gz` | `e6893431802200322540540fe7bdab75d13a8bfab1c35fa16d2947a8d6dd9441` |
| `models/f2/features_alias_withheld_C.csv.gz` | `219b54b6a4b7bab5777164bf0d1b1e3bdf38bd359a733d6b81ffb19e1d3988a5` |
| `models/f2/features_alias_withheld_D.csv.gz` | `add2d7fe458ac1cdd92f5c2734b1526fe24f30f479857671359dfcaa67ff6c75` |

---

## 10. Warnings, caveats, and failures

- **Failures:** none in the feature build or test suite.
- **OSM temporal caveat:** OSM is a present-day snapshot retrieved 2026-12-31, after the `2020-02-08`–`2025-06-19` study period. It is not historical geography; no historical/causal claim should be made.
- **OSM data caveats preserved:** mapper-activity completeness, excluded building footprints, skipped relations/nearest-ward fallbacks in source processing, high collinearity/skew, ward 87 `osm_landuse_fraction > 1`, and zero landuse for wards 92/163. Values were preserved, not capped or imputed.
- **Weather representativeness:** one representative study-area daily series repeated across all 198 wards; not ward-specific. It is historical reanalysis/archival weather, not forecast weather available at an operational issuance time.
- **Weather warm-up:** first 7 dates have incomplete prior-only weather features by construction, all inside the retained F1 28-day startup exclusion; first complete weather feature date is `2020-02-15`, and first usable modeling date is `2020-03-07`.
- **No preprocessing or modeling:** no scaler/preprocessor was fitted, no model was trained/evaluated, and no candidate selection or test-target tuning occurred. No performance improvement is claimed.
- **Existing project caveats:** provisional aliases and unverified population provenance remain unchanged; population was not used in F2 features. Weekly forecasting remains out of scope on `feature/weekly-forecasting`.

---

## 11. Git status after F2.2 work

No commits or pushes were performed. The working tree contains the new untracked F2.2 source, test, generated artifacts, report, and the pre-existing untracked F2.1 audit report; no tracked files were modified.
