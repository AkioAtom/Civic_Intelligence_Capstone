# Phase F1 Independent Technical Audit

**Audit date:** 2026-12-31  
**Auditor role:** Independent read-only reviewer  
**Subject:** Phase F1 historical-only forecasting baseline (`reports/forecasting/baseline_model_report.md`)  
**Outputs created by this audit:** this report and `reports/forecasting/phase_f1_audit_findings.csv` only

---

## 1. Scope, independence and audit constraints

This audit independently checks the historical forecasting baseline (Phase F1) against the source panel, saved feature tables, saved prediction tables, fitted model artifacts, evaluation tables, raw complaint CSVs, and test suite. The audit was **read-only**:

- No existing script, model, dataset, configuration, or report was modified.
- No model was trained or refit.
- No Phase F2 work was started.
- Independent checks were run with inline Python/pandas/numpy/joblib code and with `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider` so pytest did not write cache or bytecode files.
- Only the two allowed audit files were added: `reports/forecasting/phase_f1_independent_audit.md` and `reports/forecasting/phase_f1_audit_findings.csv`.

Inputs inspected directly include:

- `reports/forecasting/baseline_model_report.md`
- `reports/model_readiness_review.md`
- `reports/phase_b_to_e_execution_report.md`
- `src/forecasting_utils.py`, `src/build_baseline_features.py`, `src/train_baseline.py`, `src/evaluate_baseline.py`, `src/process_complaints.py`
- `tests/test_forecasting_baseline.py`
- `models/baseline/` features, predictions, joblib artifacts, weekday tables, `model_config.json`, feature summaries/schema
- `reports/forecasting/` metric, slice, residual, zero-day, alias and monthly tables
- `data/processed/panel_ward_day.csv.gz`, `data/processed/wards_crosswalk.csv`, `data/processed/complaint_processing_summary.json`, `data/processed/panel_build_summary.json`
- `data/raw/bbmp/*.csv` (all six yearly CSV files)
- `config/ward_aliases.json`, `README.md`, `requirements.txt`

The audit preserves the project's provisional-data caveats: the mappings `Someshwara -> ward 3 (Atturu)` and `Subedarapalya -> ward 65 (Kadu Malleshwar Ward)` are **provisional, unverified aliases**, and population provenance remains `unverified_census_year`. Nothing in this audit validates those mappings or population figures.

---

## 2. Overall verdict

**Overall verdict: PASS WITH WARNINGS — no FAIL findings.**

- The Phase F1 baseline is internally consistent and independently reproducible for its stated scope: historical-only, **single-step (next-day)**, **ward-day** forecasts under two separately modelled alias scenarios.
- No leakage or metric fabrication was found. Saved feature values, saved predictions, model artifact outputs, and all metric/diagnostic tables independently recompute to saved values.
- The report honestly discloses the main model weaknesses: the 2024–2025 volume level shift, high-demand underforecasting, zero-inflation/exact-zero behaviour, outage days, and weak/ambiguous ML improvement over simple baselines on 2025 test.
- Two audit areas are **WARNING**:
  1. **Test verification and missing tests:** the 37-test claim is true (37 passed), but training isolation is not enforced by a meaningful guard and key artifact/parameter/regression tests are missing.
  2. **Ward × Category × Week 1–4 week extension:** **not supported by current F1 artifacts** and not a minor extension; it needs a new weekly category-level build and multi-horizon validation design. Raw data do contain categories, so it is feasible only as a separately designed and audited workstream, with substantial sparsity constraints.
- One minor report-narrative error was found (largest city-day miss list at `baseline_model_report.md:279` omits a larger miss date); it does not change any metric table or conclusion but should be corrected.

### Summary of the 10 requested audit areas

| # | Audit area | Rating | Key result |
|---:|---|---|---|
| 1 | Lag/rolling leakage | **PASS** | Exact per-ward recomputation matched all saved features; no forbidden columns; validation/test complete. |
| 2 | Chronological splits and no 2025 test fitting/tuning | **PASS** | Split boundaries exact; fits and candidate selection use train/validation only; config minima match. Hardening guard is weak (see correction). |
| 3 | Alias-applied vs alias-withheld separation | **PASS** | Each scenario uses only its own target/history; differences confined to target/history at wards 3/65; separate artifacts; alias tables verified. |
| 4 | Poisson GLM/HGB implementation vs report | **PASS** | Artifact pipelines, hyperparameters, loss, categorical indices and predictions match report; saved predictions equal artifact predictions exactly. |
| 5 | Independent metric recalculation | **PASS** | All 96 overall rows and all diagnostic tables independently reproduced (max numeric diff ~`2.9e-11`); narrative date-list correction noted separately. |
| 6 | 2024 volume increase and high-demand underprediction | **PASS** | `+73.8%` jump and all high-demand slice figures verified; the severe high-demand underforecasting is real and accurately disclosed. |
| 7 | Five city-wide zero dates | **PASS** | Exactly five panel zero-city dates, four in 2024 validation and none in test; all reported outage-day predictions and counts match. |
| 8 | Ward-day to city-day/monthly aggregation | **PASS** | Aggregation identities close exactly; city-day/monthly/ward-month metrics recompute; aggregation caveats are correctly stated. |
| 9 | 37-test verification and missing tests | **WARNING** | `37 passed in 8.51s` verified; artifact/parameter/hard-isolation and some diagnostic coverage tests are missing. |
| 10 | Feasibility of Ward × Category × Week at 1–4 week horizons | **WARNING** | Not deliverable from current F1 artifacts; raw data support a new design, but weekly cells are 88.18% zero and only 23 complete test weeks exist. |

---

## 3. Detailed independent checks

### 3.1 Lag/rolling leakage — **PASS**

**Checks executed:**

- Read both saved feature tables: each is **387,882 rows × 15 columns** with only:
  `date, ward_no, target, lag_1, lag_7, lag_14, lag_28, roll_mean_7, roll_mean_14, roll_mean_28, roll_max_7, day_of_week, month, is_weekend, split`.
- Independent per-ward recomputation from `data/processed/panel_ward_day.csv.gz` using grouped shifts and shifted rolling windows (`shift(1)` before each window, `min_periods=k`) for both scenario targets matched every saved feature and target value: **max absolute difference `0.0`** and **identical NaN masks** for all columns.
- Split row counts: train `281,754` (of which `276,210` complete and `5,544 = 198 × 28` startup rows have missing 28-day history); validation `72,468`; test `33,660`. Validation and test have **zero NaNs** in feature columns.
- Feature table has no OSM/weather columns, no alias flags, no other-scenario target, no ward-identity feature, and no future-derived aggregate. Implementation is in `src/forecasting_utils.py:176-235` and `src/build_baseline_features.py:75-128`.
- Existing tests also cover known-sequence feature values, future/past mutation isolation, and split-boundary lag use (`tests/test_forecasting_baseline.py:94-240`).

**Conclusion:** No lag, rolling-window, target, or cross-scenario leakage found. PASS.

---

### 3.2 Chronological splits and no 2025 test fitting/tuning — **PASS**

**Checks executed:**

- Verified exact split boundaries and counts in features, `model_config.json`, and tests:
  - train `2020-02-08`–`2023-12-31` (`1,423` days; `281,754` rows)
  - validation `2024-01-01`–`2024-12-31` (`366` days; `72,468` rows)
  - test `2025-01-01`–`2025-06-19` (`170` days; `33,660` rows)
- Confirmed chronological ordering with no overlap, fixed dates, `shuffle=False`.
- In `src/train_baseline.py`:
  - `train_all`, `train`, and `validation` are sliced from the feature table at lines `182-185`;
  - weekday averages are computed from `train_all` only at lines `195-204`;
  - Poisson GLM candidates are fit on `train` only (`line 224`) and selected by validation Poisson deviance (`lines 239-240`);
  - HGB candidates are fit on `train` only (`line 262`) and selected by validation Poisson deviance (`lines 278-279`);
  - selected candidate values in `model_config.json` equal the minimum validation-deviance candidates in `candidate_results` for both scenarios.
- Saved model artifacts reproduce saved validation/test predictions exactly (see 3.4).

**Caveat and required hardening:**

- `src/train_baseline.py:189` asserts that test dates are not in `train["date"]`. Because split dates are disjoint by construction, this assertion is **vacuous** and does not prove test rows were not accessed during fitting/selection. The full feature table (including test rows) is loaded at line 182; the code then avoids using test rows, and no evidence of test usage was found, but a hard isolation guard is absent.
- The test suite checks the config boolean `test_used_for_training_or_selection == False` and candidate minima, not actual fit-time row exclusion (`tests/test_forecasting_baseline.py:459-485`).

**Conclusion:** No evidence of test fitting/tuning; PASS for the audit question. **Mandatory hardening before Phase F2:** remove test rows from the modeling frames before any fit/selection and add an enforced regression test (see section 4).

---

### 3.3 Alias-applied vs alias-withheld scenario separation — **PASS**

**Checks executed:**

- Both feature tables have identical schema and row keys. Targets differ on **3,008 ward-days** (train `2,092`, validation `603`, test `313`), exclusively at **wards 3 and 65**.
- For all non-alias wards, both lag/rolling history feature columns are identical between scenarios (max diff `0.0`); alias-ward history features differ because their target histories differ.
- Each scenario target matches its own source panel column exactly (`complaint_count_alias_applied` or `complaint_count_alias_withheld`), never the other scenario.
- Alias-withheld wards 3 and 65 have actual sum `0` across all splits. Applied test totals are ward 3 = `2,114`, ward 65 = `355`, combined `2,469`; 2024 validation applied−withheld difference = `3,384`.
- Models are saved separately per scenario (`poisson_alias_applied.joblib` vs `poisson_alias_withheld.joblib`; `hgb_alias_applied.joblib` vs `hgb_alias_withheld.joblib`). Poisson coefficients differ between scenarios (max abs coefficient difference `0.01790`, intercept difference `0.02318`); HGB artifacts are distinct objects.
- Simple baselines' non-alias predictions are identical across scenarios; globally refit ML models' non-alias predictions differ slightly (Poisson max diff `1.34`, HGB max diff `5.44`), which is expected from separate global model fits on different training targets, not leakage.
- Alias tables have the reported shapes: `alias_sensitivity_overall.csv` 48 rows, `alias_sensitivity_wards_3_65.csv` 24 rows, `alias_city_sensitivity.csv` 12 rows. Independent checks reproduced the alias-overall table from `metrics_overall.csv` and verified key ward/city values in the report, including withheld test combined ward 3+65 Poisson deviance `0.6994`/bias `+0.3497` and HGB deviance `0.0214`/bias `+0.0107`.

**Conclusion:** Scenario separation is sound and clearly documented as provisional. PASS. Resolve alias uncertainty with the data owner before operational ward-level use; keep both scenarios for sensitivity until then.

---

### 3.4 Poisson GLM/HGB implementation vs report — **PASS**

**Artifact inspection executed with `joblib.load`:**

- **Poisson GLM** (`models/baseline/poisson_*.joblib`):
  - pipeline preprocess: `history_log_std` = `FunctionTransformer(np.log1p)` + `StandardScaler` on the 8 history features; `is_weekend` passthrough; `calendar_onehot` = `OneHotEncoder(drop='first', handle_unknown='ignore', sparse_output=False)` on `day_of_week` and `month`;
  - `PoissonRegressor(alpha=0.01)`, `max_iter=1000`, `tol=1e-6`, `n_iter_=63`, intercept `0.222952`;
  - selected alpha `0.01` in both scenarios, matching validation deviance minimum `1.780206`;
  - coefficients match the report characterisation (applied scenario examples: `lag_1=0.0748`, `roll_mean_7=0.1180`, `roll_mean_28=0.3789`, `is_weekend=-0.1507`, Sunday dummy `-0.1745`).
- **HGB Poisson** (`models/baseline/hgb_*.joblib`):
  - `loss='poisson'`, `learning_rate=0.03`, `max_iter=500`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`, `categorical_features=[8, 9]` (`day_of_week`, `month`), `n_iter_=500`;
  - selected candidate `lr03_it500` in both scenarios, matching validation deviance minimum `1.759054`.
- **Saved prediction equivalence:** loaded both artifacts and predicted on the saved validation+test feature rows (`106,128` rows per model per scenario). After non-negative clipping, saved prediction vs fresh artifact prediction max absolute difference was **`0.0`** for all four model/scenario combinations.

**Conclusion:** Implementation matches the report exactly. PASS.

---

### 3.5 Independent metric recalculation — **PASS**

**Checks executed independently using numpy formulas (not importing report helpers):**

- Recomputed all **96 rows** of `reports/forecasting/metrics_overall.csv` across 2 scenarios × 2 splits × 6 models × 4 levels (`ward_day`, `city_day`, `city_month`, `ward_month`). All matched:
  - maximum absolute differences: `MAE 2.50e-12`, `RMSE 2.27e-12`, `WAPE 1.11e-16`, `poisson_deviance 1.82e-12`, `bias_mean 2.50e-12`, `pred_sum 2.91e-11`; counts and actual sums exact.
- Independently recomputed and matched:
  - `ward_performance.csv` (`4,752` rows) — all metrics exact (`0.0` max diff);
  - `monthly_citywide_series.csv` (`216` rows) — prediction/error max diff `7.28e-12`;
  - `slice_metrics.csv` (`228` rows) — all metrics exact (`0.0` max diff);
  - `residual_summary.csv` (`24` rows), `residual_by_actual_bin.csv` (`144` rows), `errors_by_day_of_week.csv` (`168` rows), `metrics_by_year.csv` (`24` rows) — all exact (`0.0` max diff);
  - `city_zero_days_analysis.csv` (`24` rows) — all reported counts/metrics matched;
  - four level-specific metric tables (`metrics_ward_day.csv`, `metrics_city_day.csv`, `metrics_monthly_citywide.csv`, `metrics_monthly_ward.csv`, 24 rows each) match the corresponding filtered `metrics_overall.csv` rows exactly.
- Verified saved predictions: `636,768` rows per scenario (`1,273,536` total), unique keys on `(date, ward_no, split, model)`, and **all saved `actual` values equal source panel targets** with max absolute difference `0.0`.
- Verified `alias_sensitivity_overall.csv` (48 rows) reproduces applied/withheld metrics and deltas from `metrics_overall.csv`.

**Minor narrative issue (does not affect metric tables):** `baseline_model_report.md:279` lists the four largest city-day test misses for HGB. It omits **2025-06-09** (actual `1,286`, prediction `924.79`, error `-361.21`), which is the 4th-largest absolute/signed miss; the listed `2025-05-21` (`1,321` vs `983.27`, error `-337.73`) is 5th. The first three entries, the Poisson/mean28 May 19 comparisons, and all metric tables are correct. Correct line 279 when revising the report.

**Conclusion:** Metric tables and predictions are accurate and independently reproducible. PASS (with minor report-narrative correction).

---

### 3.6 2024 volume increase and high-demand underprediction — **PASS**

**Checks executed from source panel/features and saved tables:**

- Annual applied totals: 2020 `91,620`; 2021 `103,504`; 2022 `118,394`; 2023 `119,140`; 2024 `207,016`; 2025 H1 `126,972`. 2024 vs 2023 = `+87,876` = **`+73.8%`** (ratio `1.7376`). Mean per ward-day: 2023 `1.65`, 2024 `2.86`, 2025 H1 `3.77`. Zero-complaint share: 2023 `38.1%`, 2024 `25.1%`, 2025 H1 `17.8%`.
- City daily mean: train `304.0`, validation `565.6`, test `746.9`; test 95th percentile `1,240.2` vs train `455.8`.
- High-demand definition `actual >= 10`:
  - validation: `4,083` rows, actual sum `58,166` (`28.1%` of validation volume);
  - test: `3,210` rows, actual sum `47,284` (`37.2%` of test volume).
- Report high-demand tables match `slice_metrics.csv` exactly. Test high-demand examples verified: HGB predicted sum `30,696.4` vs actual `47,284` (bias `-5.1675`, MAE `5.6344`, deviance `4.9826`); Poisson predicted `43,442.5` (bias `-1.1967`, deviance `3.8657`); `naive_mean28` predicted `33,650.9` (bias `-4.2471`). Validation high-demand figures also match.
- Report's aggregate test bias claims match: HGB test total prediction `114,736.39` vs `126,972` actual (`-9.6%`); Poisson `128,053.92` (`+0.9%`).
- Residual by actual bin `16+` test (`968` rows, actual sum `20,445`, mean actual `21.12`): HGB mean prediction `11.45`, bias `-9.67`, MAE `9.83`; Poisson `17.98`, bias `-3.14`, MAE `6.85`; mean28 `12.84`, bias `-8.28`, MAE `8.40`.

**Conclusion:** The volume shift and high-demand underprediction are real, correctly quantified, and explicitly disclosed. The baseline is not operationally reliable for high-demand capacity planning without improvement; this is a known model limitation, not a reporting defect. PASS.

---

### 3.7 Five city-wide zero dates — **PASS**

**Checks executed:**

- Source panel city-wide daily sums have exactly **five zero dates**:
  1. `2023-02-20` (train)
  2. `2024-08-30` (validation)
  3. `2024-08-31` (validation)
  4. `2024-09-01` (validation)
  5. `2024-09-02` (validation)
- No zero city-wide dates in 2025 test. All `792 = 198 × 4` ward-days on the four 2024 validation dates have actual `0`. Around the four dates: `2024-08-29 = 835`, then four zeros, then `2024-09-03 = 1,063`; this is consistent with a reporting outage/anomaly rather than a demand pattern.
- `city_zero_days_analysis.csv` matches independent recomputation. Summed predictions across the four validation dates for the applied scenario: `naive_lag1 835.0`, `naive_lag7 2,951.0`, `naive_mean28 2,724.25`, `weekday_mean_train 1,168.70`, `poisson_glm 2,272.56`, `hgb_poisson 2,171.27`. The distinct day-1 lag-1 behaviour reported for `naive_lag1` is consistent with its 835 total concentrated on the first zero day.
- Excluding the four zero dates from validation changes metrics materially in places: HGB city-day deviance `36.45 → 24.86`, Poisson `36.89 → 24.74`, mean28 `54.67 → 40.22`; HGB city-day MAE `89.28 → 84.27`, Poisson `92.98 → 87.73`. The zero days contribute about `1.9–2.3%` of total validation absolute error and `3.4–3.5%` of city-day Poisson deviance for the two ML models (ward-day total error share similar order; city-day view is not dominated solely by them, but the consecutive outage is a real data-quality event).

**Conclusion:** All five dates and report figures are accurate. PASS. Before Phase F2 uses validation metrics, formalize an outage/data-quality flag and an include/exclude sensitivity rule (report already recommends this at lines 338 and 350); do not model outage days as forecastable demand without an explicit flag.

---

### 3.8 Ward-day to city-day/monthly aggregation — **PASS**

**Checks executed:**

- City-day aggregation is a simple sum of 198 ward-days per date; `n_units` is `366` validation dates and `170` test dates for every model/scenario at city-day level.
- Monthly city-wide actual sums close exactly to overall split totals:
  - applied: validation `207,016`, test `126,972`
  - withheld: validation `203,632`, test `124,503`
- `monthly_citywide_series.csv` (`216 = 2 × 2 × 6 × 9` rows; 12 validation months + 6 test months) matches independently recomputed sums and errors.
- All four aggregation levels in `metrics_overall.csv` (`ward_day`, `city_day`, `city_month`, `ward_month`) matched independent recomputation; level-specific CSV tables match `metrics_overall.csv` exactly.
- The report correctly flags that city-day WAPE is much lower than ward-day due to cancellation, and that `naive_lag1`'s very low monthly city WAPE (`0.0142` validation, `0.0066` test) is an aggregation artifact (`baseline_model_report.md:189`). I verified the test values: `naive_lag1` monthly city test WAPE `0.0066` vs ward-day WAPE `0.6204` and deviance `9.0869`.

**Conclusion:** Aggregation code, closure identities, and reported metrics are correct. PASS.

---

### 3.9 37-test verification and missing tests — **WARNING**

**What was verified:**

- Command run exactly:
  `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider`
  Result: **`37 passed in 8.51s`** (25 pre-existing tests + 12 Phase F1 tests in `tests/test_forecasting_baseline.py`).
- The 12 Phase F1 tests cover: chronological split boundaries, direct feature recomputation from panel, forbidden/other-target columns, synthetic lag/rolling exactness, future/past mutation isolation, alias scenario separation, prediction schema/non-negativity, manual metric edge cases, saved overall metrics vs predictions, output/alias table existence and key values, training-only weekday baseline, and config/no-test-tuning metadata.

**Why WARNING (gaps to close before Phase F2):**

1. **No hard test-isolation guard/test:** `src/train_baseline.py:189` is vacuous; `test_model_config_and_no_test_tuning` mostly checks a config boolean and candidate minima. There is no test that monkeypatches/guards fit-time data access or verifies the modeling matrix excludes test rows before fitting. Remove test rows before any fit/selection and test that behavior.
2. **No artifact regression tests:** no existing test reloads `poisson_*.joblib`/`hgb_*.joblib` to compare `predict` output against saved predictions, nor inspects Poisson pipeline steps/coefficients or HGB hyperparameters/loss/categorical indices. My independent reload found zero discrepancy, but the suite would not catch future artifact drift.
3. **Partial metric/diagnostic coverage:** `test_saved_metrics_match_predictions` checks all six models for ward-day metrics and selected city/month metrics, but does not cover every metric at every level; it does not test `ward_performance.csv`, `slice_metrics.csv`, `monthly_citywide_series.csv`, residual/by-year/day-of-week tables, or `city_zero_days_analysis.csv` values beyond coarse assertions/sign checks.
4. **No scenario-artifact refit/separation test:** tests verify alias target/feature differences and prediction response, but not that saved model artifacts are distinct and scenario-specific in coefficients/parameters.
5. **No tests for missing source-panel/future-extension behaviors** (unsorted/duplicate/missing ward-date validation, weekly/category/multi-horizon leakage, which are not in F1 scope yet).

**Conclusion:** The 37-test claim is true, but the suite is not yet sufficient to lock down artifact reproducibility and hard training/test isolation. WARNING. These are required pre-F2 hardening items.

---

### 3.10 Feasibility of Ward × Category × Week forecasts at 1–4 week horizons — **WARNING (not supported by current F1 artifacts; feasible only via new design)**

**Current F1 limitation:**

- `data/processed/panel_ward_day.csv.gz` and the F1 feature/prediction artifacts contain **total complaints per ward-day only** — no `Category` or `Sub Category` dimension.
- F1 models produce **single-step next-day** forecasts (`t` using history through `t-1`). No multi-step (1–4 week) horizon target, origin handling, or recursive/direct validation exists. The report acknowledges this at `baseline_model_report.md:334` and does not claim multi-step capability.
- Therefore Ward × Category × Week 1–4 week forecasts **cannot be produced by aggregating or lightly extending existing F1 artifacts**; a new data build, target definition, model design, and validation protocol are required.

**Raw-data feasibility evidence (inspected all six `data/raw/bbmp/*.csv` files):**

- **Available category fields:** six yearly CSVs contain `Complaint ID, Category, Sub Category, Grievance Date, Ward Name, Grievance Status, Staff Remarks, Staff Name`; raw rows = **766,648**, all `Complaint ID` unique, date range `2020-02-08` to `2025-06-19`; **32 categories** and **181 subcategories**; no blank/NA-like `Category` or `Sub Category` values after strip; 2 `NON Ward` rows must stay excluded (dated `2025-05-15` and `2025-05-22`). Case/whitespace variants exist in category labels (e.g., `'veterinary'`, `'Storm  Water Drain(SWD)'` with double space), so canonicalisation is needed.
- **Weekly grid (Monday-start complete weeks, `2020-02-10`–`2025-06-09`):** `279` weeks = `203` train + `52` validation + `23` test. Full grid `198 × 32 × 279 = 1,767,744` ward-category-week cells. Only `208,873` cells are nonzero; **`1,558,871` cells (88.18%) are zero**, mean `0.43` complaints per cell.
- **Sparsity by category (complete-week cells, 55,242 ward-weeks per category):**
  - Electrical: 10.93% zeros; Solid Waste: 28.02%; Road Maintenance: 37.37%; Forest: 69.29%; Health Dept: 74.07%; veterinary: 74.35%;
  - many smaller categories exceed 94–100% zeros. Only 17 categories have at least 1,000 complete-week complaints, 30 have at least 100, and 2 have under 100 (`Education`, `Major Roads`).
- **Volume concentration:** top 3 categories account for **80.5%** of complete-week volume (`Electrical 40.6%`, cumulative `Solid Waste 65.9%`, cumulative `Road Maintenance 80.5%`); top 6 account for **92.2%** (adding Forest, Health Dept, veterinary). Aggregating top 3–6 categories yields only 2.9–3.7% zero ward-weeks, but category-specific models still face high zero rates for Forest/Health/veterinary.
- **Structural category shifts in 2024:** 2023→2024 growth is highly uneven: Solid Waste `+28,690 (+100.2%, 32.6% of total growth)`, Electrical `+23,263 (+44.8%, 26.5%)`, Health Dept `+12,191 (+389.1%, 13.9%)`, Road Maintenance `+7,072 (+39.5%, 8.0%)`, Forest `+5,963 (+103.5%, 6.8%)`; some categories declined (e.g., OFC `-58`, Welfare Schemes `-6`). A single global category model cannot assume stable category shares.
- **Horizon constraints:** only 52 complete validation weeks and 23 complete test weeks; direct 4-week-ahead targets consume 4 weeks of origins, leaving limited independent test origins and no full-year test seasonality. Existing 2025 test must remain untouched for final evaluation per project rules; rolling-origin validation over 2023–2024 (or earlier) is needed for selection and horizon diagnostics.

**Design requirements if this extension is pursued:**

1. Build a new **weekly Ward × Category panel** from raw complaint CSVs with canonical category labels, explicit provisional-alias handling (keep both alias scenarios; wards 3/65 provisional), and the 5 city-wide zero dates flagged/excluded or sensitisized.
2. Choose a **category-pooling/hierarchy strategy** (e.g., top 3–6 categories separately + `Other` pooled, or hierarchical/pooled count model with category effects/borrowing); do not fit 32 independent sparse models naively.
3. Define **direct multi-horizon targets** for `h=1,2,3,4` weeks (or recursive with horizon-specific validation) using only information available at forecast origin; include naive baselines per horizon (last week, 4-week mean, seasonal naive) and evaluate per horizon, ward, category, and city aggregates. Handle zero inflation explicitly (hurdle/two-part, zero-inflated/negative-binomial or hierarchical Poisson) and account for exposure/level shifts.
4. Pre-specify **rolling-origin validation** and metric weighting for low-volume cells (WAPE and Poisson deviance plus absolute error; zero-actual slices separately), and keep 2025 test untouched until final evaluation.
5. Treat this as a **new workstream/design gate**, not a small Phase F2 add-on; scope it explicitly before implementation.

**Conclusion:** Feasible in principle from raw data, but **not ready and not supported by F1 artifacts**; WARNING with a mandatory scope/design gate if Ward × Category × Week 1–4 week forecasting is required.

---

## 4. Required corrections before Phase F2

### Mandatory (fix before Phase F2 modeling or acceptance)

1. **Hard test-isolation guard (`src/train_baseline.py`):** replace the vacuous line 189 date-disjointness assertion with an enforced modeling-frame guard that selects/subsets train and validation rows before any fit/selection, asserts the test split is absent from training/validation frames, and proves test rows cannot enter fitting or candidate choice. Add a regression test for this guard. (Owner: forecasting code; small change.)
2. **Add missing regression tests:** cover (a) reloaded Poisson/HGB artifacts reproduce saved predictions; (b) Poisson pipeline components/hyperparameters and HGB loss/hyperparameters/categorical indices; (c) distinct scenario artifacts and no cross-scenario feature/target use; (d) all overall level metrics and key diagnostic tables (`ward_performance`, `slice_metrics`, monthly series, residual tables, city zero days, alias tables) against saved outputs; (e) explicit fit-time test-row exclusion. Keep the full suite passing under read-only pytest flags. Expected suite size increases above 37.
3. **Correct `baseline_model_report.md:279`:** update the largest HGB city-day miss list to include `2025-06-09` (actual `1,286`, pred `924.79`, error `-361.21`) as 4th, and move `2025-05-21` (`1,321` vs `983.27`, `-337.73`) to 5th (or state "top five including ..."). No metric table changes required.
4. **Formalize city-wide zero-day/outage policy before F2 validation use:** flag `2023-02-20` and `2024-08-30`–`2024-09-02` as suspected reporting outages, document whether they are excluded/weighted/flagged in validation, and report both include/exclude sensitivity for any future model comparison. Do not present outage days as demand the model should predict from history alone.
5. **Ward × Category × Week scope gate:** if F2 or a later deliverable requires Ward × Category × Week forecasts at 1–4 week horizons, do **not** start implementation as an extension of current F1 outputs. Require the weekly category-panel build, category-pooling decision, direct multi-horizon/rolling-origin design, and a separate design review/audit first. If not in scope, explicitly defer it and state F2 remains daily ward-level.

### Recommended (non-blocking / before operational use)

- Update stale documentation status (`README.md:5` still says no forecasting model has been trained yet; `requirements.txt` does have the reported 35 pinned lines). Keep documentation aligned after audit sign-off.
- Carry forward the report's own recommendations: rolling-origin validation, hierarchical/ward-aware models, trend/level-shift features, zero/hurdle handling, uncertainty intervals, and outage flags.
- Before any operational use, verify the provisional aliases (`Someshwara -> 3`, `Subedarapalya -> 65`) and population provenance (`unverified_census_year`) with data owners; do not draw population-normalised conclusions from F1 artifacts.

---

## 5. Next-phase recommendation

**Conditional GO for Phase F2 (daily ward-level geography/weather work) only after mandatory items 1–4 above are completed and re-checked. NO-GO for Ward × Category × Week 1–4 week forecasting from the current F1 baseline; treat that capability as a separate, design-gated workstream.**

Rationale:

- F1's daily historical baseline passes the core independent audit: no leakage, exact feature recomputation, exact metric/artifact reproduction, honest reporting of level-shift/high-demand/outage weaknesses, and accurate alias sensitivity. There is no basis to fail F1 or block all subsequent work.
- The WARNING items are fixable without retraining or changing F1 predictions: harden test isolation, add artifact/regression tests, correct one narrative date list, and formalize outage handling. These should be closed before F2 relies on F1 outputs as its baseline.
- Do not ask the current F1 models to answer weekly category-level 1–4 week questions: the target dimension does not exist in F1, the category grid is 88% zero at ward-week-category resolution, and multi-horizon validation is absent. If that product is required, authorize a separate weekly-category design/build phase with the guardrails in section 3.10, then audit it before modeling is treated as validated.
- Throughout F2 and any extension, preserve the project's data caveats: provisional aliases remain unverified, population provenance remains unverified, and the 2025 test period must not be used for fitting/tuning.

---

## 6. Audit evidence and reproduction notes

Key files and references used in this audit:

- Report: `reports/forecasting/baseline_model_report.md` (claims checked throughout, especially lines 35–93, 115–163, 169–223, 229–280, 286–315, 331–354, 360–407)
- Required context reports: `reports/model_readiness_review.md`, `reports/phase_b_to_e_execution_report.md`
- Code: `src/forecasting_utils.py` (`SCENARIOS`, `SPLIT_BOUNDS`, `build_features`, metrics), `src/build_baseline_features.py`, `src/train_baseline.py`, `src/evaluate_baseline.py`, `src/process_complaints.py`
- Tests: `tests/test_forecasting_baseline.py` (12 tests; full suite run yielded `37 passed in 8.51s`)
- Source data: `data/processed/panel_ward_day.csv.gz`, `data/processed/wards_crosswalk.csv`, `data/raw/bbmp/*.csv` (six yearly files)
- Baseline artifacts: `models/baseline/features_*.csv.gz`, `predictions_*.csv.gz`, `*.joblib`, `weekday_averages_*.csv`, `model_config.json`, `feature_summary.json`, `feature_schema.json`
- Evaluation outputs: `reports/forecasting/*.csv`, `evaluation_summary.json`, `figures/` (all required files exist; figures checked by existing test)
- Config: `config/ward_aliases.json`

Read-only verification commands executed (inline Python scripts are reproducible with `.venv/bin/python`, no writes):

```text
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
-> 37 passed in 8.51s
```

Inline checks executed:

- per-ward feature recomputation from source panel for both scenarios (all 387,882 rows, all columns);
- saved prediction `actual` vs panel target comparison (1,273,536 rows);
- independent numpy recalculation of all 96 `metrics_overall.csv` rows and all diagnostic tables;
- `joblib.load` inspection of all four fitted artifacts and artifact-vs-saved prediction comparison (`106,128` rows/model/scenario, max diff `0.0`);
- independent city-zero day, high-demand slice, 2024 volume shift, alias separation, and monthly/city aggregation calculations;
- raw complaint CSV category/week coverage and sparsity analysis (766,648 raw rows, 32 categories, 181 subcategories, `279` complete weeks, `1,767,744` weekly cells, `88.18%` zero cells).

No external URLs or invented dates were used. All dates in this audit are taken from the repository data/reports; the audit date is `2026-12-31`.

---

## 7. Limitations of this audit

- This is a read-only audit of the saved F1 artifacts and code; it does not re-run training or regenerate models (intentionally, per scope), so it verifies artifact-output consistency rather than refit determinism. The artifact reload check showed saved predictions equal loaded-model predictions on saved features exactly.
- The 37-test suite run used the repository `.venv` with cache/bytecode writes disabled; no test files were modified.
- Raw complaint category feasibility checks used the six raw CSVs as provided and a complete-week grid with the existing crosswalk (including provisional aliases); they do not validate alias correctness or category label business semantics.
- No population-normalised or operational allocation conclusions were audited or endorsed; population provenance remains unverified.
