# Phase F2.2 — Independent Implementation Audit

**Date:** 2027-01-01  
**Branch:** `feature/daily-forecasting`  
**Repository HEAD:** `77672bf chore: add gitignore and repository audit report`  
**Audit type:** Independent, read-only verification of the actual F2.2 implementation and generated artifacts. No source code, tests, models, datasets, or existing reports were modified. No models were trained, no Git history was changed, and nothing was committed or pushed. The only file written by this audit is this report.

**Artifacts reviewed:**
- `reports/forecasting/phase_f2_feature_integration_audit.md`
- `reports/forecasting/phase_f2_feature_engineering_report.md`
- `src/build_f2_features.py`
- `tests/test_f2_features.py`
- `src/forecasting_utils.py`
- `src/build_baseline_features.py`
- `models/f2/*` and `models/baseline/*`
- `data/processed/ward_osm_features.csv`, `weather_daily_representative.csv`, `panel_ward_day.csv.gz`

---

## 1. Executive summary

| Audit area | Result | Summary |
|---|---|---|
| 1. F1 feature equality | **PASS** | All 11 F1 features match saved F1 tables for B/C/D and both scenarios with max abs diff `0.0`, identical keys, targets, splits, and NaN patterns. |
| 2. OSM integration | **PASS** | Exactly the approved 33 columns; `ward_no` join; many-to-one cardinality; static per ward; exact source match; no forbidden columns. |
| 3. Weather integration | **PASS** | Seven lag-1 features and two `t-7..t-1` rolling means independently reproduced; no same-day/future use; identical across wards per date. |
| 4. Experiment consistency | **PASS** | A unchanged F1 benchmark; B 44, C 20, D 53 features; scenarios independent; B/C/D keys, targets, splits identical; all row counts match. |
| 5. Test isolation | **PASS** | No fitting/scaler/selection/RNG split in feature builder; test dates excluded from modeling frames; explicit split guards verified. |
| 6. Artifact integrity | **PASS** | All 13 F1 artifact SHA-256 hashes match reported values; no tracked files modified; F2 hashes match report and summary. |
| 7. Complete test suite | **PASS** | `57 passed in 48.66s` (45 existing + 12 new F2 tests). |
| 8. Git status | **PASS (with untracked-work warning)** | No tracked modifications; all F2.2 work and prior F2.1 report are untracked. |
| **Phase F2.3 readiness** | **SAFE TO BEGIN** | No blocking leakage, schema, integrity, or test defects found. Standard non-blocking caveats documented in §10. |

---

## 2. Audit area 1 — F1 feature equality: PASS

**Independent method:** Read each generated B/C/D file directly with pandas, sorted by `(ward_no, date)`, and compared the 11 F1 feature columns against `models/baseline/features_<scenario>.csv.gz` loaded through the unchanged F1 loader. Independently rebuilt F1 features from `panel_ward_day.csv.gz` via `forecasting_utils.build_features` + `add_split` and compared against saved F1 tables as an additional provenance check.

| Scenario | Experiment | Rows | Keys equal | Target equal | Split equal | NaN pattern equal | Max abs diff | Result |
|---|---:|---:|---|---|---|---|---:|---|
| `alias_applied` | B | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |
| `alias_applied` | C | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |
| `alias_applied` | D | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |
| `alias_withheld` | B | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |
| `alias_withheld` | C | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |
| `alias_withheld` | D | 387,882 | Yes | Yes | Yes | Yes | **0.0** | PASS |

**Panel rebuild vs saved F1:** exact match for all 11 features and targets under both scenarios.

**F1 features checked:** `lag_1`, `lag_7`, `lag_14`, `lag_28`, `roll_mean_7`, `roll_mean_14`, `roll_mean_28`, `roll_max_7`, `day_of_week`, `month`, `is_weekend`.

---

## 3. Audit area 2 — OSM integration: PASS

### Allow-list and source match
- `data/processed/ward_osm_features.csv` has 39 columns: 6 excluded (`ward_no`, `kml_ward_name`, `area_sqkm_gis`, `osm_groups_processed`, `osm_building_footprints_included`, `osm_feature_extraction_complete`) and **33 non-metadata columns**.
- The 33 source columns exactly equal, as a set, the 33 approved columns in the F2.1 audit and the F2 builder allow-list. (Source column order differs; the F2 output header uses the approved F2 block order, verified separately.)
- Columns checked: all 33 OSM road/landuse/amenity/shop/leisure/natural-green/water/transport metrics listed in the F2.1 audit and the F2.2 report.

### Source structure and values
| Check | Result |
|---|---|
| Source rows / unique wards | 198 / 198, wards `1..198` exactly once |
| Missing values in 33 OSM columns | 0 |
| Non-numeric columns | 0 |
| Negative values | 0 |
| Non-constant columns | All 33 have >1 unique value across wards (`min_nunique=18`, `max_nunique=198`) |

### Join verification (B and D, both scenarios)
| Check | Result |
|---|---|
| Join key | `ward_no` (builder asserts `validate="many_to_one"`, ward sets equal) |
| Row count before/after | 387,882 → 387,882 |
| Rows per ward | 1,959 for all 198 wards (min 1,959 / max 1,959) |
| Duplicate `(date, ward_no)` keys | 0 |
| Static within ward | Max unique values per ward per OSM column = **1** |
| Match to source | Max absolute difference = **0.0** across all 33 columns, all 198 wards |
| Missing in joined block | 0 |

### Forbidden columns
Checked all six headers against 33 forbidden names (targets, other-scenario target, complaint aggregates/shares/rates, alias/provisional flags, population fields, identifiers, GIS area, OSM metadata constants, raw/same-day weather, `rain_sum_mm`, weather metadata). **Intersection = empty for every file.** No OSM identifier, metadata, population, GIS boundary, or complaint-derived field was used as a feature.

**Temporal caveat (WARNING, non-blocking):** OSM is a present-day 2026 snapshot retrieved after the 2020–2025 study period, not historical geography. This is a documented temporal-validity caveat, not target leakage.

---

## 4. Audit area 3 — Weather integration: PASS

### Source structure
- `weather_daily_representative.csv`: 1,959 rows, 1,959 unique consecutive dates `2020-02-08`..`2025-06-19`, 0 missing values in the 7 source variables, `rain_sum_mm == precipitation_sum_mm` for all rows (duplicate confirmed).
- Source variables: `temperature_2m_mean_c`, `temperature_2m_max_c`, `temperature_2m_min_c`, `relative_humidity_2m_mean_pct`, `precipitation_sum_mm`, `precipitation_hours`, `wind_speed_10m_max_kmh`.

### Independent recomputation
Independent numpy implementation of the definitions:
- lag-1 feature at date index `i` = source at `i-1` for all 7 variables;
- 7-day rolling mean at date index `i` = arithmetic mean over source indices `i-7 .. i-1` for `temperature_2m_mean_c` and `precipitation_sum_mm`.

Compared against saved C and D tables for both scenarios (`date`-joined, all 387,882 ward-day rows):

| Check | Result |
|---|---|
| NaN pattern match vs independent series | Exact for all files/columns |
| Max absolute difference vs independent series | **1.066e-14** (floating-point summation-order difference vs pandas rolling; far below test tolerance `1e-12`) |
| First complete weather-feature date | **2020-02-15** |
| Incomplete warm-up dates | **7** (`2020-02-08`..`2020-02-14`; lag-1 missing only on `2020-02-08`, rolling means missing all 7 days) |
| Wards per date | 198 for every one of the 1,959 dates |
| Identical weather features across wards per date | Max unique value per date per feature = **1** |
| Same-day/future leakage | None found; source changes day-to-day so lag-1 is demonstrably not same-day |

### Future-mutation tests (performed independently)
1. **Synthetic series, 30 days, rng seed 7:** mutated all 7 source variables from `T=2021-01-18` onward to `123456`. Features through `t=T` (all 9 columns) were unchanged; all 9 features at `T+1` changed. Repeated through `build_weather_features`: features through `T` unchanged.
2. **Actual weather series:** mutated all 7 source variables from `2024-06-01` onward to `-9999`. Recomputed independent features through `2024-06-01` were unchanged; features at `2024-06-02` changed; saved F2 features at `2024-06-01` equal the original complete values.

**Conclusion:** weather features use only dates `≤ t-1`; no same-day or future weather enters any feature.

---

## 5. Audit area 4 — Experiment consistency: PASS

### Feature counts and exact headers
Each output table contains metadata columns `date, ward_no, target` + ordered features + `split` (4 metadata columns).

| Experiment | Features | Output columns | Feature blocks | Result |
|---|---:|---:|---|---|
| A | 11 | Existing F1 tables | F1 only | PASS — no duplicate A files under `models/f2/`; A reuses saved F1 benchmark |
| B | 44 | 48 | 11 F1 + 33 OSM | PASS — exact header from independent allow-list |
| C | 20 | 24 | 11 F1 + 9 weather | PASS — exact header from independent allow-list |
| D | 53 | 57 | 11 F1 + 33 OSM + 9 weather | PASS — exact header from independent allow-list |

`models/f2/` contains exactly the expected 8 files (6 feature tables + `feature_schema.json` + `feature_build_summary.json`). No `features_*_A.csv.gz` exists.

### Row counts (every file: 2 scenarios × B/C/D)
| Split | Days | Rows | Result |
|---|---:|---:|---|
| Train (all) | 1,423 | 281,754 | PASS |
| Train usable | 1,395 (`2020-03-07`..`2023-12-31`) | 276,210 | PASS |
| Train startup excluded | 28 | 5,544 | PASS |
| Validation | 366 (`2024-01-01`..`2024-12-31`) | 72,468 | PASS |
| Test | 170 (`2025-01-01`..`2025-06-19`) | 33,660 | PASS |
| Total | 1,959 | 387,882 | PASS |

- Missing values: 0 in usable train, 0 in validation, 0 in test, 0 outside the F1 startup window in all six files.
- Duplicate `(date, ward_no)` keys: none.

### Cross-experiment and cross-scenario consistency
- **B = C = D row keys/targets/splits:** `date, ward_no, target, split` are byte-value identical within each scenario (pandas `DataFrame.equals` = True for both scenarios).
- **Scenario targets match own source column:** all six tables match `complaint_count_alias_applied` or `complaint_count_alias_withheld` from the panel exactly.
- **Scenario independence:** target values differ on **3,008 rows**, all in alias wards **{3, 65}**. Non-alias wards have identical historical F1 features across scenarios; alias-ward histories differ. Shared calendar, OSM, and weather features are identical across scenarios.
- **Summary target sums** in the engineering report match the actual target sums by scenario/split.

---

## 6. Audit area 5 — Test isolation: PASS

### Code inspection (`src/build_f2_features.py`)
- No training, fitting, scaling, encoding, shuffling, or random splitting occurs in the feature builder. Searched for `.fit(`, `fit_transform`, `StandardScaler`, `MinMaxScaler`, `train_test_split`, `KFold`, `shuffle=True`: **zero matches**.
- `build_all()` loads each scenario independently with `load_panel(columns=[target])`; the other scenario target is never loaded for that scenario's feature construction.
- OSM and weather source files contain no complaint target, split, or alias-flag columns.
- `prepare_f2_modeling_frames` returns only train and validation frames, never test rows, and enforces:
  - exact chronological split labels against `SPLIT_BOUNDS`;
  - train/validation date bounds;
  - strict chronological ordering `train max < validation min < test start`;
  - no validation/test-period dates in modeling frames;
  - rejection of test labels relabeled as train/validation and train rows moved into 2025.

### Independent leakage tests
- **Test-target mutation:** Rebuilt F1 features after mutating all panel target values from `2025-01-01` onward to `999999`; features for all dates through `2025-01-01` were unchanged. 2025 test targets are only ever used as past observations for subsequent dates' lag/rolling features, exactly as in F1—not for same-day features, selection, thresholds, imputation, or preprocessing.
- **Modeling-frame mutation test (existing F2 test suite, independently run):** Mutating all 33,660 test rows' targets to `999999` and features to `-12345` left the returned train/validation frames unchanged.
- **Date/split boundaries:** Every row of every B/C/D file lies inside the exact chronological split window matching its label. No shuffling.

---

## 7. Audit area 6 — Artifact integrity: PASS

All 13 files under `models/baseline/` were SHA-256 hashed independently and matched both the engineering report and `feature_build_summary.json`:

| F1 artifact (`models/baseline/`) | Verified SHA-256 |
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

- F1 predictions, both model families, model config, feature tables, schema/summary, and weekday averages are all covered by the verified hashes.
- All existing tracked reports under `reports/forecasting/` are unchanged relative to Git HEAD (`git diff` empty).
- Six generated F2 feature tables and `feature_schema.json` match the reported hashes and the hashes recorded in `models/f2/feature_build_summary.json`.
- `feature_build_summary.json`'s internal F1 hash map contains all 13 matching hashes and sets `f1_artifacts_unchanged: true`.

---

## 8. Audit area 7 — Independent test suite run: PASS

Command:
```bash
.venv/bin/python -m pytest -q
```

Actual output:
```text
.........................................................                [100%]
57 passed in 48.66s
```

Test composition: the 12 new F2.2 tests in `tests/test_f2_features.py` (schema/allow-lists, F1 equality, OSM join/static consistency, weather definitions, future mutation, cross-ward weather identity, row counts/missingness, duplicate keys, scenario separation, B/C/D key-target identity, split guards, F1 artifact hashes) plus the 45 pre-existing tests.

---

## 9. Audit area 8 — Git status: PASS (untracked work noted)

No commits, pushes, or history changes were made.

Before writing this audit report, `git status --porcelain=v1 -uall` showed:

```text
## feature/daily-forecasting...origin/feature/daily-forecasting
?? models/f2/feature_build_summary.json
?? models/f2/feature_schema.json
?? models/f2/features_alias_applied_B.csv.gz
?? models/f2/features_alias_applied_C.csv.gz
?? models/f2/features_alias_applied_D.csv.gz
?? models/f2/features_alias_withheld_B.csv.gz
?? models/f2/features_alias_withheld_C.csv.gz
?? models/f2/features_alias_withheld_D.csv.gz
?? reports/forecasting/phase_f2_feature_engineering_report.md
?? reports/forecasting/phase_f2_feature_integration_audit.md
?? src/build_f2_features.py
?? tests/test_f2_features.py
```

- **Modified tracked files:** none (`git diff` and `git diff --cached` empty).
- **Untracked files:** the 8 `models/f2/` artifacts, `src/build_f2_features.py`, `tests/test_f2_features.py`, the F2.2 engineering report, and the pre-existing F2.1 audit report.
- **This audit report** (`reports/forecasting/phase_f2_independent_audit.md`) is an additional untracked file created after these checks, as the sole output of this audit.

**WARNING (non-blocking):** all F2 work remains uncommitted/untracked. The pre-existing F2.1 audit report is also untracked, so Git cannot independently prove its provenance, although no audit action modified it. Commit tracking is recommended before or alongside F2.3 work, per project workflow—this audit did not commit.

---

## 10. Discrepancies, warnings, and non-blocking observations

### Discrepancies between the implementation report and actual code/artifacts
- **None material.** Feature lists, counts, hashes, row counts, join definitions, weather timing, split boundaries, and test statements in `reports/forecasting/phase_f2_feature_engineering_report.md` match the code and generated files.
- **Precision note (not a discrepancy):** independent weather recomputation matched all saved weather features to within **1.066e-14** rather than bit-exact zero, due to pandas rolling summation order versus naive numpy summation. The F2 test suite asserts `< 1e-12` for weather and exact zero for F1 base features, consistent with the report wording. OSM matched with exactly `0.0`.

### Warnings / caveats (none blocking F2.3)
1. **OSM temporal validity:** static 2026 snapshot after the 2020–2025 study period; cannot support historical/causal claims. Documented in code/schema/report.
2. **Weather representativeness:** one study-area daily reanalysis series repeated across 198 wards; not ward-specific and not operational forecast weather. Lagging is correctly implemented but does not create real-time forecast availability.
3. **Weather warm-up:** lag-1 is missing on `2020-02-08` and rolling means on `2020-02-08`..`2020-02-14`; entirely inside the retained 28-day F1 startup window, so all 276,210 usable train, 72,468 validation, and 33,660 test rows are complete.
4. **Minor test-scope observation:** the split-guard unit test exercises `alias_applied`/C only; independent audit verified identical split/date labels for all six files and both scenarios. Adding parameterized split-guard tests for all six files would strengthen future regression coverage.
5. **Minor maintainability observation:** several `summary["checks"]` booleans in `build_f2_features.py` are literal `True` after fail-fast assertions rather than recomputed expressions. Underlying conditions were independently verified and the build raises on failure before writing the summary; non-blocking.

---

## 11. F2.3 readiness decision

**SAFE TO BEGIN PHASE F2.3 MODEL TRAINING.**

All required F2.2 gates pass:
- leakage-safe feature construction verified independently for F1 history, OSM, and lagged weather;
- all 6 datasets B/C/D × 2 scenarios have exact schemas, row counts, keys, targets, split labels, and zero missing modeling features;
- alias scenarios remain independent and paired across experiments;
- test-period isolation is enforced in code and confirmed by mutation and split-guard tests;
- all 13 F1 artifacts are byte-unchanged and match reported SHA-256 hashes;
- full test suite passes with 57 tests.

F2.3 should retain the required safeguards: fit all preprocessing and models per scenario on train only, use validation only for candidate selection, keep the 2025 test set untouched until final evaluation, preserve the F1 benchmark and outage policy, and document the OSM/weather caveats in F2.3 reporting.
