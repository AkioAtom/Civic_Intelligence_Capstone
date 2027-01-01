# Phase F2.1 — Read-Only Pipeline and Feature Integration Audit

**Date:** 2027-01-01  
**Branch:** `feature/daily-forecasting`  
**Scope:** Phase F2.1 read-only audit only — inspect the completed Phase F1 pipeline, Phase A–E processed data, and design a leakage-safe F2 OSM/weather integration.  
**Status:** Audit complete; no implementation or training performed. **Phase F2 has not started.** The only file written by this audit is this report.

**Information sources inspected:** `src/forecasting_utils.py`, `src/build_baseline_features.py`, `src/train_baseline.py`, `src/evaluate_baseline.py`, `models/baseline/*`, `tests/test_forecasting_baseline.py`, reports under `reports/` and `reports/forecasting/`, `data/processed/panel_ward_day.csv.gz`, `ward_features.csv`, `ward_osm_features.csv`, `weather_daily_representative.csv`, Phase A–E JSON summaries, retrieval metadata, and `reports/source_manifest.json`.

---

## 1. Executive summary

- **Repository/F1 state:** the working tree was clean on `feature/daily-forecasting` at commit `77672bf` before this report was created. Phase F1 and F1.1 are complete; the saved F1 benchmark has 6 models, 2 alias scenarios, chronological train/validation/test splits, and 45 passing tests from the last full-suite run.
- **Data state:** the panel is complete and structurally sound: 198 wards × 1,959 consecutive days (`2020-02-08`–`2025-06-19`) = 387,882 rows, zero duplicate `(date, ward_no)` keys, zero missing values in panel/OSM/weather source tables, and identical ward/date coverage. Weather has 1,959 rows with one row per date; OSM has 198 rows with one row per ward.
- **OSM:** 33 non-constant numeric OSM metric columns are available in `ward_osm_features.csv` and are suitable as a fixed ward-level static block with caveats. OSM is a **present-day snapshot retrieved 2026-12-31**, after the study period; it is not historical geography. It is not complaint-derived and therefore not target leakage, but the temporal mismatch must be documented and no historical/causal claim may be made.
- **Weather:** 7 distinct daily variables are available after dropping exact duplicate `rain_sum_mm` (identical to `precipitation_sum_mm`). Weather is a single study-area representative historical reanalysis series repeated for all 198 wards, not ward-specific and not forecast weather. Only **lagged/prior-day** weather may be used for a genuine next-day forecast; same-day weather is disallowed. It joins by `date` only.
- **Leakage controls:** preserve the F1 split boundaries and target-specific history; never use complaint-derived aggregates from `ward_features.csv`, alias flags, the other scenario target, or same-day weather; fit preprocessing/fitting/selection on train/validation only with explicit date guards; keep 2025 test completely untouched until final evaluation; keep suspected outage observations unchanged with no outage indicator.
- **Controlled experiment:** A = saved F1 historical-only benchmark; B = historical + OSM; C = historical + weather; D = historical + OSM + weather. Both ML model families (`poisson_glm`, `hgb_poisson`) and both alias scenarios are evaluated; simple baselines remain the unchanged F1 reference.
- **Blockers:** none prevent implementation. Required conditions are documenting the 2026 OSM snapshot and representative-series/same-day weather constraints, retaining the F1 benchmark unchanged, and using explicit test-isolation guards in the new F2 pipeline.

---

## 2. Existing F1 pipeline and benchmark inspected

### 2.1 F1 implementation

| File | Observed role and relevant behavior |
|---|---|
| `src/forecasting_utils.py` | Defines targets (`complaint_count_alias_applied` primary, `complaint_count_alias_withheld` sensitivity), chronological split bounds, 11 F1 feature columns, forbidden feature columns, metrics (`MAE`, `RMSE`, `WAPE`, `poisson_deviance`, `bias_mean`, etc.), and read-only panel loading. Builds per-ward target lags/rolling features with past-only shifts. |
| `src/build_baseline_features.py` | Builds separate F1 feature tables per scenario from only that scenario's target. No OSM, weather, alias flags, or full-period complaint aggregates are used. Saves `features_alias_applied.csv.gz`, `features_alias_withheld.csv.gz`, feature summary/schema. |
| `src/train_baseline.py` | Fits Poisson GLM and HGB Poisson on train only, selects candidates on validation Poisson deviance, saves separate joblib artifacts and config. `prepare_modeling_frames` enforces split-label/date-range guards and returns only train/validation frames; all 2025 test rows are excluded before preprocessing/fit/selection. |
| `src/evaluate_baseline.py` | Generates validation/test predictions for all 6 models, saves prediction tables and metrics/diagnostics/alias sensitivity/plots. No fitting or tuning. |
| `tests/test_forecasting_baseline.py` | 20 Phase F1/F1.1 tests covering splits, shifted features, forbidden columns, future mutation, alias separation, non-negativity, metrics, artifact reload, configuration, diagnostic tables, and test-row isolation. Full suite last verified at 45 passed including 25 Pre-F1 Phase A–E tests. |
| `models/baseline/` | Saved F1 artifacts: feature tables, feature summary/schema, weekday averages, `poisson_*.joblib`, `hgb_*.joblib`, `model_config.json`, predictions for both scenarios. **These must remain unchanged by F2.** |
| `reports/forecasting/baseline_model_report.md` and `phase_f1_hardening_report.md` | F1 benchmark results, limitations, outage policy/sensitivity, and hardening record. |

### 2.2 F1 chronological split and sample sizes

| Split | Dates (inclusive) | Days | Ward-day rows | Use |
|---|---|---:|---:|---|
| Train | `2020-02-08`–`2023-12-31` | 1,423 | 281,754 | Fitting and weekday-average baseline |
| Train usable | `2020-03-07`–`2023-12-31` | 1,395 | 276,210 | Model fitting (5,544 startup rows excluded due to missing 28-day history) |
| Validation | `2024-01-01`–`2024-12-31` | 366 | 72,468 | Candidate selection only |
| Final test | `2025-01-01`–`2025-06-19` | 170 | 33,660 | Final evaluation only; untouched during fitting/selection |

### 2.3 F1 benchmark features, models, and selected configurations

**F1 feature columns (11, unchanged as the F2 base block):**

`lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_14`, `roll_mean_28`, `roll_max_7`, `day_of_week`, `month`, `is_weekend`

- All target lag/rolling features use only dates `< t` within each ward and each scenario's own target.
- `poisson_glm`: `PoissonRegressor`; history features `log1p` + `StandardScaler`, `is_weekend` passthrough, one-hot `day_of_week` and `month` (`drop="first"`, `handle_unknown="ignore"`); validation-selected `alpha=0.01` in both scenarios; `max_iter=1000`, `tol=1e-6`.
- `hgb_poisson`: `HistGradientBoostingRegressor(loss="poisson")`; validation-selected candidate `lr03_it500` in both scenarios (`learning_rate=0.03`, `max_iter=500`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`, categorical `day_of_week`/`month` indices `[8, 9]`).
- Simple baselines (no fitting): `naive_lag1`, `naive_lag7`, `naive_mean28`, `weekday_mean_train`.

**F1 benchmark headline metrics (primary `alias_applied`, ward-day level, from `reports/forecasting/baseline_model_report.md`):**

| Split | Model | MAE | RMSE | WAPE | Poisson deviance | bias_mean |
|---|---|---:|---:|---:|---:|---:|
| Validation 2024 | `naive_mean28` | 1.6404 | 2.7630 | 0.5743 | 1.8493 | -0.0544 |
| Validation 2024 | `poisson_glm` | 1.6249 | 2.7742 | 0.5688 | 1.7802 | +0.0080 |
| Validation 2024 | `hgb_poisson` | 1.5817 | 2.6950 | 0.5537 | 1.7591 | -0.1625 |
| Test 2025 H1 | `naive_mean28` | 1.8115 | 2.9121 | 0.4802 | 1.7447 | -0.2213 |
| Test 2025 H1 | `poisson_glm` | 1.8528 | 3.0181 | 0.4912 | 1.7276 | +0.0321 |
| Test 2025 H1 | `hgb_poisson` | 1.8130 | 2.9838 | 0.4806 | 1.7422 | -0.3635 |

F1 findings that constrain F2 interpretation: the 2024–2025 volume level shift, high-demand underforecasting, zero-inflation, weak/ambiguous ML advantage over `naive_mean28` at ward-day test level, strong Poisson GLM city-day tracking, and five suspected reporting-outage zero dates (`2023-02-20` in training and `2024-08-30`–`2024-09-02` in validation). F2 must not assume that adding OSM or weather features improves performance.

---

## 3. Phase A–E processed data inspection

### 3.1 File and key checks

| File | Shape | Key / duplicates | Missing values | Temporal coverage / notes |
|---|---:|---|---:|---|
| `data/processed/panel_ward_day.csv.gz` | 387,882 rows × 23 cols | `(date, ward_no)` unique; 198 wards × 1,959 dates; no duplicate keys | 0 | `2020-02-08`–`2025-06-19`, every ward has every calendar date; balanced daily panel; ward-major order (sort before merges/aggregations) |
| `data/processed/ward_features.csv` | 198 rows × 88 cols | `ward_no` unique (1–198) | 0 | Cross-sectional ward table; includes **target/complaint-derived columns that must not be features** |
| `data/processed/ward_osm_features.csv` | 198 rows × 39 cols | `ward_no` unique (1–198) | 0 | Static ward-level OSM metrics; same ward set as panel and `ward_features.csv` |
| `data/processed/weather_daily_representative.csv` | 1,959 rows × 18 cols | `date` unique; no duplicate dates | 0 in weather variables; metadata `missing_variables` blank | `2020-02-08`–`2025-06-19`, all 1,959 consecutive days; same dates as panel |
| `data/processed/ward_population_alignment.csv` | 198 rows × 25 cols | `ward_no` unique | 0 | Population source provenance unverified; not part of F2 A–D primary design |
| `data/processed/osm_processing_summary.json` | — | — | — | 7 OSM groups, 198 wards, retrieval `2026-12-31` UTC, building footprints excluded |
| `data/processed/weather_processing_summary.json` | — | — | — | 1,959 expected = actual days, 0 missing weather, representative point and source metadata |
| `reports/source_manifest.json` | — | — | — | Phase A–E manifest; records OSM/weather settings and generated-output hashes; not rewritten by this audit |

### 3.2 Panel and weather join structure

- Panel static/weather columns are already populated from the processed tables. Verified consistency:
  - Panel weather columns exactly match `weather_daily_representative.csv` on all dates (`max unique values per date = 1` for every weather column; all 198 wards on a date carry one identical value).
  - Panel static columns are constant within each ward and exactly match `ward_features.csv` / `ward_osm_features.csv`.
  - `rain_sum_mm == precipitation_sum_mm` in all 1,959 weather rows and all 387,882 panel rows (exact duplicate; drop one).
- **Weather-to-ward-day join:** weather has one row per `date`, so a left join on `date` only reproduces all ward-day rows without `ward_no` matching; this is the canonical join. Do not claim ward-specific weather.
- **OSM-to-ward-day join:** OSM has one row per `ward_no`, so a left join on `ward_no` only reproduces all panel dates per ward; no date key exists in OSM.
- **Safe join validation required in implementation:** assert unique right-hand keys, expected output row count `387,882`, no duplicate `(date, ward_no)`, and no nulls in joined feature columns. `panel_ward_day` is ward-major, not globally date-sorted; sort explicitly by `["date", "ward_no"]` or `["ward_no", "date"]` as appropriate before lag/rolling/aggregation work.

### 3.3 Weather source facts and caveats

- **Source:** Open-Meteo Historical Weather API; temperature and relative humidity from ERA5-Land hourly aggregated locally; precipitation and wind from ERA5 daily fallback. These are **historical reanalysis/observed archival values**, not forecast weather and not available with an issuance time for a real-time next-day forecast.
- **Spatial representativeness:** one representative point `(77.62261029, 12.98829098)` for the whole study area. ERA5-Land native grid ~0.1° (~9–11 km), ERA5 ~0.25° (~28 km); response grid cells recorded as approximately `(13.0, 77.6)` for ERA5-Land and `(13.0, 77.5)` for ERA5 daily. It is **one series repeated across all wards**, not ward-specific weather.
- **Coverage:** 1,959/1,959 complete days; no missing values; no zero filling (`precipitation_sum_mm` and `precipitation_hours` have genuine zero days: 885 each; zeros are valid values, not missing).
- **Range summary from `weather_c...` / `weather_processing_summary.json`:** temperature mean `16.575`–`30.954 °C` (mean 23.102), max `17.6`–`37.9 °C`, min `9.8`–`25.0 °C`, relative humidity `26.79`–`97.67 %`, precipitation sum `0`–`57.5 mm` (mean 2.975), precipitation hours `0`–`24`, max wind speed `5.0`–`36.9 km/h` (mean 15.412).
- **Timing:** same-day realized weather is measured for the target date `t` and would not be known when forecasting day `t` from data through `t−1`. For strict next-day forecasting, use only weather dates `≤ t−1` (lag 1 and prior-day rolling windows). No forecast-weather columns exist in the repository.

### 3.4 OSM source facts and caveats

- **Snapshot date:** all seven OSM groups were retrieved via Overpass on **2026-12-31** UTC (e.g., roads `2026-12-31T13:50:15+00:00`; Overpass OSM base timestamps around `2026-12-31T13:48:58Z`). This is a **present-day 2026 spatial snapshot**, after the study period ends `2025-06-19`, and is **not historical geography**.
- **Coverage:** all 198 wards present in both `ward_features.csv` and `ward_osm_features.csv`; OSM layers processed: roads, landuse, amenity, shop, leisure, natural_water, transport. Building footprints were explicitly excluded (project summary notes 811,072 building ways in the bbox judged infeasible). Some non-polygon relations were skipped (documented in `osm_processing_summary.json`: `natural_water` 6, `transport` 1,564); small nearest-ward fallbacks used (natural_water 5, transport 1).
- **Static behavior:** OSM values do not vary by date; joining by `ward_no` repeats the same 2026 snapshot for every date/split. This is outcome-independent, so it is not direct target leakage, but it is a temporal validity limitation: post-2025 development/mapping changes may differ from the historical complaint period. No historical OSM snapshot is available in the repository.
- **Known data caveats:** OSM mapping completeness reflects mapper activity rather than complete ground truth; `osm_landuse_fraction` exceeds 1 for ward 87 HAL Airport (`1.0723`) because overlapping landuse polygons are summed; two wards have zero landuse area/fraction (`92 Shivaji Nagar`, `163 Katriguppe`); many counts have genuine zeros (e.g., railway count zero in 121 wards); raw lengths/counts and derived densities/fractions are highly collinear; distributions are skewed.

---

## 4. Available OSM features and suitability

### 4.1 Available OSM numeric columns (33 suitable static candidates)

`data/processed/ward_osm_features.csv` has 39 columns. Excluded from features: `ward_no` (key), `kml_ward_name` (identifier), `area_sqkm_gis` (GIS/boundary area, not OSM; used as denominator for precomputed densities), and the three constant metadata fields `osm_groups_processed`, `osm_building_footprints_included`, `osm_feature_extraction_complete`.

The 33 non-constant numeric OSM candidates are:

| Domain (count) | Exact columns |
|---|---|
| Roads (6) | `osm_road_length_km`, `osm_road_length_major_km`, `osm_road_length_local_km`, `osm_road_length_pedestrian_km`, `osm_road_density_km_per_sqkm`, `osm_road_major_density_km_per_sqkm` |
| Landuse (7) | `osm_landuse_area_km2`, `osm_landuse_residential_km2`, `osm_landuse_commercial_km2`, `osm_landuse_industrial_km2`, `osm_landuse_green_km2`, `osm_landuse_count`, `osm_landuse_fraction` |
| Amenity and shop (9) | `osm_amenity_count`, `osm_amenity_waste_count`, `osm_amenity_health_count`, `osm_amenity_education_count`, `osm_amenity_food_count`, `osm_amenity_public_count`, `osm_amenity_density_per_sqkm`, `osm_shop_count`, `osm_shop_density_per_sqkm` |
| Leisure and natural green (4) | `osm_leisure_count`, `osm_leisure_green_count`, `osm_leisure_green_area_km2`, `osm_natural_green_area_km2` |
| Water/waterway (4) | `osm_water_area_km2`, `osm_waterway_length_km`, `osm_water_feature_count`, `osm_water_fraction` |
| Transport (3) | `osm_transport_count`, `osm_bus_stop_count`, `osm_railway_count` |

### 4.2 Suitability and pre-specified handling

All 33 are available, non-negative, complete (no missing values), static per ward, not derived from complaints, and can be joined safely by `ward_no`. They are suitable for the primary OSM block **with the following controls**:

- Use `ward_osm_features.csv` as the canonical OSM source (it exactly matches the overlapping columns of `ward_features.csv` and the OSM columns in the panel; no complaint-derived columns are in this file).
- Keep all 33 as a fixed, pre-specified block rather than selecting OSM variables on validation/test performance. Do not run target-based feature selection.
- Retain genuine zeros; never convert zeros to missing/NaN. Preserve the raw `osm_landuse_fraction` values and document the ward 87 >1 overlap caveat; it is not a missing value.
- Because distributions are heavily skewed and several raw metrics and densities are deterministic functions of one another, apply `log1p` + `StandardScaler` for OSM inputs in the Poisson GLM pipeline (fit on training rows only); HGB can consume raw values and handle monotone splits, with L2 regularization as in F1. Do not use OSM metadata constants as features.
- Do not merge `ward_features.csv` wholesale: it contains target-derived columns listed in §5.3 and unverified population fields; use only `ward_osm_features.csv` for the OSM block.

---

## 5. Missing values, duplicates, temporal coverage, and leakage

### 5.1 Missing values and duplicates

- **Panel:** 0 missing values in 387,882 rows; 0 duplicate `(date, ward_no)`; 198 rows per date and 1,959 rows per ward; all calendar days present.
- **Weather:** 0 missing weather values; 1,959 unique dates; duplicate `rain_sum_mm` = `precipitation_sum_mm` (drop `rain_sum_mm`); `missing_variables` is an all-blank metadata column and must not be used as a feature; `any_weather_missing` is constant false and not a feature.
- **OSM:** 0 missing values; 0 duplicate `ward_no`; 198 wards; zeros are true observed zero counts/areas and remain zeros.
- **F1 startup rows:** first 28 days per ward (5,544 train rows) have NaN target-history features and are already excluded from F1 training frames; validation and test F1 feature rows have 0 NaNs. F2 must preserve this exact modeling sample unless a deliberate, documented change is made (recommended: preserve it so A–D are paired).

### 5.2 Temporal coverage and static vs time-varying features

| Feature class | Time behavior | Coverage | Join key | F2 implication |
|---|---|---|---|---|
| Complaint target/history (F1) | Time-varying per ward | Panel `2020-02-08`–`2025-06-19` | `(date, ward_no)` / ward/date ordering | Use F1 exact features; target-specific per scenario; past only |
| Calendar | Time-varying | All panel dates | derived from `date` | Keep F1 `day_of_week`, `month`, `is_weekend`; no new calendar leakage |
| OSM | **Static** per ward, fixed 2026 snapshot | All dates get same 2026 values | `ward_no` | Not historical; repeat across splits; document temporal mismatch; no time variation to leak within period |
| Weather | Time-varying but **city-wide single series** | 1,959 dates `2020-02-08`–`2025-06-19` | `date` only | Use lag ≥1 days; repeated for all wards; no ward-specific interpretation |

### 5.3 Leakage risks and forbidden predictors

**Must never be used as F2 predictors:**

1. **Target and target-derived columns:** `complaint_count_alias_applied`, `complaint_count_alias_withheld` (except as the scenario's prediction target, not a feature), `difference_alias_minus_withheld`, `complaints_2020`…`complaints_2025`, `complaint_share_alias_applied`, `complaints_per_1000_pop_alias_applied`, `complaints_per_1000_pop_alias_withheld`, and any full-period complaint aggregate/rate/share from `ward_features.csv`.
2. **Other-scenario target:** when fitting `alias_applied`, never read/use `complaint_count_alias_withheld` as a feature, and vice versa; scenarios must be built/fitted separately as in F1.
3. **Scenario flags and identifiers:** `alias_applied`, `provisional_alias` (not outcome leakage but scenario/alias artifacts; exclude from features), `ward_no` as a raw numeric model feature, `kml_ward_name`, `complaint_ward_label`, `match_basis`, raw `pop_*` names and other identifier/provenance/metadata columns. Population columns are unverified and outside the F2 A–D feature blocks.
4. **Same-day weather:** realized weather on target date `t` is not known at the F1-style forecast origin (end of `t−1`). Do not use same-day weather unless the project explicitly redefines the forecasting setting as retrospective nowcasting. No weather forecast fields exist.
5. **Full-period/global preprocessing:** never fit scalers, encoders, imputers, or feature statistics on validation/test or full data; fit on train only. Never use random splits or test rows for candidate selection.
6. **Outage indicator:** F1.1 policy explicitly did not invent/add an outage indicator; preserve original observations and evaluate original all-date metrics as primary, with the validation exclusion sensitivity for the four 2024 dates documented as secondary. Do not derive an outage flag from the target and feed it as a feature.

**Non-leakage but important caveats:** OSM is a future-dated (2026) present-day snapshot relative to the 2020–2025 study period; this is a structural/temporal-validity limitation, not a complaint-target leak. Weather is a single study-area series, so it cannot identify ward-specific weather effects and may be collinear with seasonality; only lagged observed values are allowed. Reanalysis values downloaded in 2026 are historical archival data, not operational forecast fields available at forecast issue time; lagging them is necessary but does not turn them into real-time operational forecasts.

---

## 6. Recommended F2 controlled experiment

### 6.1 Common experimental protocol

1. **Preserve F1 benchmark exactly:** do not retrain, overwrite, or modify `models/baseline/*` or F1 reports. Experiment A reuses the saved F1 predictions and metrics. New F2 artifacts go under a separate directory (recommended `models/f2/` or `models/f2_osm_weather/`) and separate report/table paths.
2. **Scenarios:** run both scenarios separately: `alias_applied` primary (`complaint_count_alias_applied`) and `alias_withheld` sensitivity (`complaint_count_alias_withheld`). Each scenario builds its own historical target features from its own target only; OSM/weather blocks are target-independent and shared, but models and preprocessing are fit per scenario.
3. **Chronological splits unchanged:** train `2020-02-08`–`2023-12-31` (usable modeling rows from `2020-03-07`, 276,210 rows), validation `2024-01-01`–`2024-12-31` (72,468 rows), test `2025-01-01`–`2025-06-19` (33,660 rows). No shuffling. Candidate selection and all exploratory comparisons use validation only; test is evaluated once after model/feature definitions are frozen.
4. **Paired sample:** all A–D models use identical train/validation/test row keys (`date, ward_no, split`) and identical target values per scenario. Verify no row loss from adding OSM/weather features.
5. **Build features from canonical files:**
   - Start with F1 scenario feature table (or rebuild exact F1 features from panel using `build_features`; verify equality to saved F1 features before adding blocks).
   - Left-join `ward_osm_features.csv` on `ward_no` (one row per ward) for the OSM block.
   - Left-join lagged weather feature table on `date` (one row per date) for the weather block; compute lags on the unique weather series first, then broadcast to all wards.
   - Validate row count/unique keys, no nulls on modeling rows, and assert added columns are not in the forbidden list.
6. **Outage/sensitivity reporting:** primary metrics use all original dates; include validation sensitivity excluding only `2024-08-30`–`2024-09-02` as a secondary table, preserving F1.1 policy. Do not remove rows from training, replace zeros, or add an outage indicator.

### 6.2 Experiment definitions A–D

| Experiment | Feature blocks | Exact feature count | Models evaluated |
|---|---|---:|---|
| **A — F1 historical-only benchmark** | F1 11 features only | 11 | Saved F1 6 models (4 simple baselines + `poisson_glm` + `hgb_poisson`); no refit |
| **B — Historical + OSM** | F1 11 + 33 OSM static columns | 44 | New `poisson_glm` and `hgb_poisson` fits; unchanged F1 simple baselines serve as reference |
| **C — Historical + weather** | F1 11 + 9 lagged weather columns | 20 | New `poisson_glm` and `hgb_poisson` fits; unchanged F1 simple baselines serve as reference |
| **D — Historical + OSM + weather** | F1 11 + 33 OSM + 9 weather columns | 53 | New `poisson_glm` and `hgb_poisson` fits; unchanged F1 simple baselines serve as reference |

### 6.3 Exact feature columns

**F1 base block (11):**

`lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_14`, `roll_mean_28`, `roll_max_7`, `day_of_week`, `month`, `is_weekend`

**OSM block (33, static from `ward_osm_features.csv`, join on `ward_no`):**

`osm_road_length_km`, `osm_road_length_major_km`, `osm_road_length_local_km`, `osm_road_length_pedestrian_km`, `osm_road_density_km_per_sqkm`, `osm_road_major_density_km_per_sqkm`, `osm_landuse_area_km2`, `osm_landuse_residential_km2`, `osm_landuse_commercial_km2`, `osm_landuse_industrial_km2`, `osm_landuse_green_km2`, `osm_landuse_count`, `osm_landuse_fraction`, `osm_amenity_count`, `osm_amenity_waste_count`, `osm_amenity_health_count`, `osm_amenity_education_count`, `osm_amenity_food_count`, `osm_amenity_public_count`, `osm_amenity_density_per_sqkm`, `osm_shop_count`, `osm_shop_density_per_sqkm`, `osm_leisure_count`, `osm_leisure_green_count`, `osm_leisure_green_area_km2`, `osm_natural_green_area_km2`, `osm_water_area_km2`, `osm_waterway_length_km`, `osm_water_feature_count`, `osm_water_fraction`, `osm_transport_count`, `osm_bus_stop_count`, `osm_railway_count`

**Weather block (9, derived from `weather_daily_representative.csv`, join on `date`):**

| Exact F2 column | Definition for prediction date `t` |
|---|---|
| `w_temperature_2m_mean_c_lag1` | `temperature_2m_mean_c` on date `t−1` |
| `w_temperature_2m_max_c_lag1` | `temperature_2m_max_c` on date `t−1` |
| `w_temperature_2m_min_c_lag1` | `temperature_2m_min_c` on date `t−1` |
| `w_relative_humidity_2m_mean_pct_lag1` | `relative_humidity_2m_mean_pct` on date `t−1` |
| `w_precipitation_sum_mm_lag1` | `precipitation_sum_mm` on date `t−1` |
| `w_precipitation_hours_lag1` | `precipitation_hours` on date `t−1` |
| `w_wind_speed_10m_max_kmh_lag1` | `wind_speed_10m_max_kmh` on date `t−1` |
| `w_temperature_2m_mean_c_roll_mean_7` | mean of `temperature_2m_mean_c` over dates `t−7`…`t−1` (shift first, 7-day window with all 7 prior values required) |
| `w_precipitation_sum_mm_roll_mean_7` | mean of `precipitation_sum_mm` over dates `t−7`…`t−1` (shift first, 7-day window with all 7 prior values required) |

Do **not** include `rain_sum_mm` (exact duplicate of `precipitation_sum_mm`), same-day weather, weather metadata columns (`any_weather_missing`, `missing_variables`, source labels), or weather at dates `≥ t`.

### 6.4 Join keys and validation rules

| Source | Join key | Cardinality | Required assertions |
|---|---|---|---|
| F1 feature/target rows | `(date, ward_no)` | One row per ward-day | Expected 387,882 total; no duplicates; same keys as panel; target values equal canonical target |
| `ward_osm_features.csv` | `ward_no` | 1 row per ward → many ward-days | Unique 198 wards `1..198`; all panel wards matched; OSM feature set constant within ward; row count unchanged after join |
| `weather_daily_representative.csv` / derived weather table | `date` | 1 row per date → 198 ward-days | 1,959 unique dates matching panel dates; all panel dates matched; same weather feature values for every ward on a date; row count unchanged after join |

Parse dates consistently (ISO `YYYY-MM-DD` to pandas datetime), cast `ward_no` to integer, left-join from the base modeling table, and fail on unexpected duplicate keys or unmatched dates/wards.

### 6.5 Missing-value strategy

- Source tables have **no missing values** in panel, OSM, or weather variables; no imputation is needed or allowed.
- Drop exact duplicate `rain_sum_mm`; keep `precipitation_sum_mm`.
- Preserve genuine zeros (no complaints, zero precipitation, zero OSM counts/areas); never treat them as missing.
- Keep F1's existing exclusion of the 5,544 startup rows (first 28 days per ward) from model training because F1 history features are NaN there. The first few weather lag/rolling rows also fall entirely inside that excluded startup window; verify all 276,210 train-usable and all validation/test rows have 0 NaNs in all F2 features.
- Fail loudly if any modeling row has a missing F2 feature; do not zero-fill, forward-fill, or impute with train statistics. Do not add missingness indicators that could encode data-quality/outage artifacts.
- Preserve `osm_landuse_fraction` values as recorded (including ward 87's `1.0723`) and document the cause; do not silently cap or treat as missing.

### 6.6 Preprocessing fitted on training only

- **Poisson GLM:** keep F1 history preprocessing unchanged (`log1p` + `StandardScaler` fitted on train rows; `is_weekend` passthrough; one-hot `day_of_week`/`month`). Add OSM features with `log1p` + `StandardScaler` (all OSM candidates are non-negative) and weather features with `StandardScaler` for temperature/humidity/wind and `log1p` + `StandardScaler` for precipitation/precipitation-hours features (or a unified `log1p`/scale pipeline for non-negative inputs). Fit every scaler/encoder only on the training split. Use `ColumnTransformer` with explicit block names and `remainder="drop"`.
- **HGB Poisson:** use raw numeric feature values (F1 raw history + raw OSM + raw weather), `loss="poisson"`, categorical features `day_of_week` and `month` with indices computed from the ordered feature list (never hard-coded blindly), `early_stopping=False`, `random_state=42`; no scaling/one-hot requirement. Keep non-negative prediction clipping at 0.
- Do not fit feature selection, target encoding, imputation, or scaling on validation/test. Do not use callable preprocessing that reads target values.

### 6.7 Model candidates and selection

- **Candidates:** same two model families as F1; no new dependencies or model families are required in the primary F2 design.
  - `poisson_glm`: `PoissonRegressor` with F1 grid `alpha ∈ [0.01, 0.1, 1.0, 10.0]`, `max_iter=1000`, `tol=1e-6`; preprocessing as §6.6.
  - `hgb_poisson`: same six pre-registered F1 candidates: `base` (lr 0.05, iter 300, leaves 31, leaf min 50, l2 1.0), `lr03_it500` (0.03, 500, 31, 50, 1.0), `lr08_it250` (0.08, 250, 31, 50, 1.0), `leaves63` (0.05, 400, 63, 50, 1.0), `leaf100_l2_5` (0.05, 400, 31, 100, 5.0), `leaf20` (0.05, 400, 31, 20, 1.0).
- **Selection:** fit each candidate on train only and select minimum **validation mean Poisson deviance**, exactly as F1. Never use test metrics for selection. Save per-candidate results, selected config, feature block, scenario, and provenance in a new F2 config JSON.
- **Controlled feature-effect check:** in addition to validation-selected results, report a pre-registered fixed-configuration sensitivity using the F1-selected configurations (`alpha=0.01`; HGB `lr03_it500`) for B–D. This separates feature-block effect from hyperparameter changes; it is secondary and must not be used to reselect using test data.

### 6.8 Evaluation, ablation comparisons, and metrics

Use the same metric definitions and aggregation code as F1 (`src/forecasting_utils.py` / evaluation conventions):

- **Primary selection metric:** validation mean Poisson deviance.
- **Reported metrics:** `MAE`, `RMSE`, `WAPE`, mean `poisson_deviance`, `bias_mean` (`prediction − actual`), plus `actual_sum`, `pred_sum`, `mean_actual`, `mean_prediction`, `n_units`.
- **Aggregation levels:** ward-day, city-day (sum 198 wards per date), city-month, ward-month; report validation and final test separately.
- **Diagnostics:** per-ward performance; slices for zero actual, positive actual, high-demand ward-day `>= 10`, below 10, alias wards 3/65 vs other wards, city-day zero/positive and high-demand `>= train p95`; residual summary; errors by actual-count bin; day-of-week and yearly metrics; monthly city-wide series; city-zero-day analysis; alias sensitivity tables; and validation sensitivity excluding only `2024-08-30`–`2024-09-02`.
- **Pre-specified ablations (validation primary; final test only after freeze):**
  1. **A vs B:** incremental effect of OSM features.
  2. **A vs C:** incremental effect of lagged weather features.
  3. **B vs D:** incremental effect of weather given OSM.
  4. **C vs D:** incremental effect of OSM given weather.
  5. **B vs C:** relative contribution of OSM vs weather blocks.
  6. Report both `alias_applied` (primary) and `alias_withheld` sensitivity, and both `poisson_glm` and `hgb_poisson`; include simple-baseline reference from A unchanged.
- Report absolute metrics and deltas versus A (e.g., `Δ = feature-block metric − A metric`; negative for error metrics is improvement). Do not claim improvement from a single aggregate metric or tiny difference; check direction across validation, both scenarios, both model families, city-day/ward-day levels, and high-demand/zero slices. Report degradation as well as improvement.

### 6.9 Leakage protections to encode as tests

1. **Explicit date/split guards:** build train/validation/test frames with a function analogous to F1's `prepare_modeling_frames`; assert every row's split label matches permitted date bounds; reject test-period rows relabeled as train/validation. Test mutations must not change modeling frames.
2. **Test lock:** do not load/merge/score test targets during preprocessing fit, candidate selection, or exploratory model comparisons. Only produce final test predictions after models/config are frozen and recorded.
3. **F1 feature preservation:** verify F2 base features equal saved F1 feature columns/values for both scenarios (max diff 0) and that only the declared blocks are added.
4. **Forbidden-column check:** assert no target, other-scenario target, alias flag, target-derived `ward_features` column, identifier, metadata constant, or duplicate `rain_sum_mm` enters feature lists; maintain an explicit allow-list of F2 feature columns.
5. **Weather lag test:** for a prediction date `t`, mutate weather on dates `≥ t` (including `t`) and verify weather features at `t` are unchanged; verify features depend only on dates `≤ t−1`; verify all wards share identical weather feature values per date.
6. **OSM join test:** verify all 198 wards present, OSM features constant within ward and equal to `ward_osm_features.csv`, no row/date duplication after joining, and no 2026 snapshot metadata accidentally treated as a model feature.
7. **Alias separation:** separate target-specific fit/artifacts per scenario; OSM/weather features identical across scenarios, target-history features differ only at alias wards 3 and 65 as in F1; no cross-scenario target reading.
8. **Reproducibility/artifact tests:** reload each F2 joblib and reproduce saved validation/test predictions within tolerance; re-compute all reported metric tables; confirm F1 baseline files remain byte/hash unchanged.

---

## 7. Recommended implementation layout for the next phase (not started)

- Add separate F2 modules rather than editing F1 behavior: e.g., `src/build_f2_features.py`, `src/train_f2.py`, `src/evaluate_f2.py`, and an F2 test module or additions to forecasting tests. No new package dependencies required.
- Save F2 artifacts under a new directory (recommended `models/f2/`), with per-scenario feature tables, fitted models, config, and predictions. Save F2 evaluation tables/report under `reports/forecasting/phase_f2_*` without overwriting F1 files.
- Keep `models/baseline/*`, `reports/forecasting/baseline_model_report.md`, and F1 evaluation CSVs/JSON/figures unchanged; preserve `requirements.txt` unless separately approved.
- The first implementation step should be a read-only build/join verification and leakage test suite before any F2 model fitting. Only after that should B–D training and validation comparison run; only after selection freeze should the 2025 test evaluation run.

---

## 8. Remaining warnings and blockers

| Item | Severity / status | Required handling |
|---|---|---|
| OSM snapshot is 2026-12-31, after the 2020–2025 study period | **Caveat / non-blocking** | Document as present-day spatial snapshot, not historical geography; use consistently as static block; do not make historical causal claims; no historical OSM currently exists |
| OSM completeness/bias: mapper activity variation, building footprints excluded, skipped relations, nearest-ward fallbacks | **Caveat / non-blocking** | Report with any F2 results; do not overinterpret OSM coefficients; no imputation of missing OSM |
| Weather is one representative study-area series repeated across wards; observed reanalysis, not forecast weather | **Caveat / condition** | Use only lagged/prior-day weather for next-day forecasts; no same-day weather; never claim ward-specific weather or real-time forecast availability; keep timing tests |
| Weather variables from two products: ERA5-Land for temperature/humidity, ERA5 daily fallback for precipitation/wind | **Caveat / non-blocking** | Document source mix; do not treat as homogeneous ward observations |
| `rain_sum_mm` exact duplicate of `precipitation_sum_mm` | **Controlled** | Drop `rain_sum_mm`; test confirms exact duplicate |
| OSM columns highly collinear (raw vs density/fraction; related counts); skewed distributions | **Caveat / condition** | Use pre-specified full block with regularization/train-only preprocessing; no validation/test-based feature selection; report any instability |
| OSM `osm_landuse_fraction > 1` (ward 87) and zero landuse (wards 92, 163) | **Documented data caveat** | Preserve values; do not treat >1 or 0 as missing; document cause |
| Suspected outage dates (`2023-02-20` training; four 2024 validation dates) | **Policy condition** | Preserve original data, no outage indicator, primary metrics all dates, validation sensitivity excluding only four 2024 validation dates; `2023-02-20` remains in training and is considered separately |
| F1 level shift (2024 +73.8% vs 2023), high-demand underforecast, weak ward-day ML gain | **Known model risk** | Treat F2 results against F1 benchmark cautiously; report slices and do not assume weather/OSM will fix trend; keep test untouched |
| Provisional aliases and unverified population provenance | **Existing caveat** | Keep both alias scenarios; do not use population in primary F2 blocks; do not claim operational alias resolution |
| Weekly Ward × Category × Week 1–4 forecasting | **Out of scope / separate branch** | Remains on `feature/weekly-forecasting`; do not mix into daily F2 artifacts or split design |
| F2.1 implementation not reviewed yet | **Gate** | Next implementation phase should begin only after review of this audit design |

**Blockers to starting F2 implementation:** none technical; the conditions above must be encoded in the implementation and report. **Blockers to claiming F2 success:** not applicable yet — no F2 model has been trained, and no improvement claim may be made until a controlled validation/test evaluation is completed.

---

## 9. Audit status

- Inspections were read-only; only this report was created.
- No Python source, tests, requirements, models, predictions, raw data, processed data, existing reports, or F1 artifacts were modified.
- No model was trained or retrained; no data were downloaded; no dependencies were changed; no branch was created/switched; no GitHub remote/push action was performed.
