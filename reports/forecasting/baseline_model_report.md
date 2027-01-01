# Phase F1 — Historical-Only Forecasting Baseline Report

**Project:** AI-Based Spatio-Temporal Civic Complaint Demand Forecasting and Capacity-Constrained Resource Allocation (BBMP/GBA Bengaluru)
**Phase:** F1 — historical complaint patterns only (no OSM, no weather)
**Report date:** 2026-12-31  
**Phase F1.1 revision:** 2027-01-01 (narrative correction, outage sensitivity documentation; no model, prediction, or metric-table changes)  
**Status:** Phase F1 complete; Phase F1.1 hardening completed (explicit test-data isolation, regression tests, report correction, outage sensitivity, README update). **No OSM or weather features were used.** Final test period was never used for fitting or tuning. **Phase F2 has not started.**

---

## 1. Executive summary

- Six models were implemented and evaluated under two separate alias scenarios:
  1. previous-day naive (`naive_lag1`),
  2. previous-week same-day naive (`naive_lag7`),
  3. previous-28-day average (`naive_mean28`),
  4. historical weekday average from training data only (`weekday_mean_train`),
  5. Poisson GLM (`PoissonRegressor`, log1p history features + calendar one-hot),
  6. `HistGradientBoostingRegressor` with Poisson loss (`hgb_poisson`).
- Both ML models trained successfully in `.venv` (`scikit-learn 1.10.0`); no model was skipped.
- **Best simple baseline at ward-day level:** `naive_mean28` (previous 28-day average). It is substantially better than `naive_lag1`/`naive_lag7` on ward-day deviance because it avoids exact-zero forecasts on positive days, and far better than the static training weekday mean, which cannot follow the 2024–2025 volume increase.
- **Did ML improve over simple historical methods? Mixed, honestly:**
  - On **validation (2024)**, HGB Poisson was best across ward-day metrics (deviance `1.7591`, MAE `1.5817`, WAPE `0.5537` vs `naive_mean28` deviance `1.8493`, MAE `1.6404`, WAPE `0.5743`), and Poisson GLM also improved over `naive_mean28`.
  - On **final test (2025 H1)**, HGB Poisson was essentially **tied** with `naive_mean28` at ward-day level (MAE `1.8130` vs `1.8115`; WAPE `0.4806` vs `0.4802`; deviance `1.7422` vs `1.7447` — no material practical gain). Poisson GLM had slightly worse MAE/WAPE (`1.8528` / `0.4912`) but the **best ward-day deviance** (`1.7276`) and clearly **best city-day tracking** (MAE `83.25`, WAPE `0.1115` vs HGB `101.70` / `0.1362` and `naive_mean28` `120.10` / `0.1608`).
  - Therefore, do **not** claim that ML clearly outperformed simple history-only baselines at ward-day level on unseen 2025 data. Gains are clearer for aggregate calibration (especially Poisson GLM) and for validation deviance; high-demand ward-days and the 2024–2025 level shift remain the main failure modes.
- **Main structural problem:** complaint volume jumped from `119,140` in 2023 to `207,016` in 2024 (`+73.8%`) and city-wide daily mean rose from `304.0` (train 2020-02-08–2023-12-31) to `565.6` (2024) and `746.9` (2025 test). All models trained on 2020–2023 extrapolate imperfectly; HGB Poisson underpredicted total 2025 test volume by `9.6%`, while Poisson GLM came within `+0.9%` in aggregate.
- **Aliases are provisional:** complaint labels `Someshwara` → ward 3 `Atturu` and `Subedarapalya` → ward 65 `Kadu Malleshwar Ward` are provisional config mappings, not officially verified. Primary results use alias-applied target; alias-withheld is a sensitivity scenario and is never used as a feature for the primary target (and vice versa).
- **Verification:** Phase F1 original suite `37 passed` (25 existing + 12 Phase F1 tests); after Phase F1.1 hardening the full suite is `45 passed` (25 existing + 20 Phase F1/F1.1 tests; see `reports/forecasting/phase_f1_hardening_report.md`). Original raw files, completed Phase A–E outputs, saved model artifacts, and saved predictions were not modified.

---

## 2. Scope, data and leakage controls

### 2.1 Input and targets

- Input panel: `data/processed/panel_ward_day.csv.gz` — 198 wards × 1,959 consecutive dates (`2020-02-08`–`2025-06-19`) = 387,882 rows.
- Primary target: `complaint_count_alias_applied`.
- Sensitivity target: `complaint_count_alias_withheld`.
- Each scenario builds its own history features from **only that scenario's target**. The other scenario target is never read as a feature.

### 2.2 Explicitly excluded from all Phase F1 features

- OSM features (all `osm_*` columns).
- Weather features (all 8 weather columns, including same-day weather).
- `alias_applied` and `provisional_alias` flags.
- Any full-period complaint aggregate or target-derived column from `ward_features.csv` (e.g. `complaints_2020`…`complaints_2025`, complaint shares, complaints per 1000 population, difference between alias scenarios).
- Raw `ward_no` as a numeric model feature (wards are kept only as panel identifiers for grouping and splitting).
- No future observations; no random splits; no shuffling.

### 2.3 Chronological split

| Split | Dates | Days | Rows | Use |
|---|---|---:|---:|---|
| Train | `2020-02-08`–`2023-12-31` | 1,423 | 281,754 | Model fitting and weekday-average baseline |
| Validation | `2024-01-01`–`2024-12-31` | 366 | 72,468 | Hyperparameter selection only |
| Final test | `2025-01-01`–`2025-06-19` | 170 | 33,660 | Final evaluation only; never used for fitting/tuning |

- Train rows with complete features: **276,210** (starting `2020-03-07`, once 28 prior days exist for every ward); **5,544** startup rows (198 wards × 28 days) have missing `lag_28`/`roll_mean_28` and are excluded, never zero-filled or imputed.
- Validation and test rows all have complete features (0 missing).
- Features at the first validation date (`2024-01-01`) use actual `2023-12-31` history; features at the first test date (`2025-01-01`) use actual `2024-12-31` history. No rolling window crosses forward in time.

### 2.4 Feature definitions (11 features, per scenario)

| Feature | Definition for prediction date `t` |
|---|---|
| `lag_1` | `y[t-1]` |
| `lag_7` | `y[t-7]` |
| `lag_14` | `y[t-14]` |
| `lag_28` | `y[t-28]` |
| `roll_mean_7` | mean of `y[t-7 … t-1]` (7 prior values, computed after shift) |
| `roll_mean_14` | mean of `y[t-14 … t-1]` |
| `roll_mean_28` | mean of `y[t-28 … t-1]` |
| `roll_max_7` | max of `y[t-7 … t-1]` |
| `day_of_week` | 0 = Monday … 6 = Sunday |
| `month` | 1 … 12 |
| `is_weekend` | 1 if day-of-week in {5, 6}, else 0 |

All lags/rolling features are computed within each `ward_no` after sorting by `ward_no, date`, with `shift(1)` before every rolling window.

---

## 3. Models and what each learned

| Model | Implementation / configuration | What it learned or assumes |
|---|---|---|
| `naive_lag1` | Prediction = `lag_1` | Persistence: tomorrow equals today. No parameters. Sensitive to day-to-day noise; predicts exact 0 whenever yesterday was 0. |
| `naive_lag7` | Prediction = `lag_7` | Weekly persistence / same weekday last week. Captures weekly rhythm but lags 2024–2025 level shifts by a week and can predict 0 on positive days. |
| `naive_mean28` | Prediction = `roll_mean_28` | Ward-local 4-week average level, smoothing daily noise. Best simple history baseline; smooths spikes and has no trend extrapolation beyond the recent mean. |
| `weekday_mean_train` | Mean target by `(ward_no, day_of_week)` over training dates only | Persistent ward level and weekday effect, computed only on train (`198 × 7 = 1,386` cells; no missing cells). Ignores recent dynamics and the 2024–25 level jump, so it severely underforecasts. |
| `poisson_glm` | sklearn `PoissonRegressor`, L2 regularization, `alpha=0.01` (selected on validation deviance for both scenarios); history features `log1p` + StandardScaler; one-hot `day_of_week` and `month` (drop first); `is_weekend` passthrough; log link, `max_iter=1000`, `tol=1e-6` | A multiplicative count model: higher recent history (especially `roll_mean_28`, β≈0.38; `roll_mean_7` β≈0.12; `lag_1` β≈0.07) implies higher expected count; weekend/Sunday lower (β≈-0.15 / Sunday dummy ≈-0.17); month seasonality (e.g., May higher, April lower in training). It extrapolates the recent level through the log link, giving good aggregate calibration. |
| `hgb_poisson` | sklearn `HistGradientBoostingRegressor(loss="poisson")`, selected candidate `lr03_it500`: `learning_rate=0.03`, `max_iter=500`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`, categorical `day_of_week` and `month` indices | Non-linear tree interactions and thresholds among lags/rolling features and calendar terms. More flexible and best on validation, but tree leaf levels saturate near the 2020–2023 training range and struggle to extrapolate the 2024–2025 higher volume, producing negative bias and high-demand underforecasting. |

- **Hyperparameter selection:** all candidates were fit on train only and ranked by validation mean Poisson deviance; the final test rows were not loaded, predicted, or compared during training or selection. Candidate grids and results are stored in `models/baseline/model_config.json`.
- **Non-negative predictions:** all models are intrinsically non-negative / count-based; predictions were additionally clipped at `0.0` before saving. Verified in tests.

---

## 4. Metric definitions

For actual `y` and prediction `p` (all on non-negative complaint counts):

- **MAE** = `mean(|p - y|)`
- **RMSE** = `sqrt(mean((p - y)^2))`
- **WAPE** = `sum(|p - y|) / sum(y)` (undefined/NaN when `sum(y) = 0`; slice rows or zero-actual subsets show NaN where appropriate)
- **Poisson deviance (mean)** = `2 * mean( y*log(y/mu) - (y-mu) )` for `y>0`, and `2*mu` for `y=0`, with `mu = max(p, 1e-6)`. The tiny floor keeps deviance finite when a model predicts exact zero on a positive actual; exact-zero predictions therefore incur a large penalty, which is why lag-1/lag-7 naive baselines have very high deviance despite moderate MAE.
- **bias_mean** = `mean(p - y)` (negative = underprediction; positive = overprediction).

Metrics are computed at four aggregation levels: ward-day, city-day (sum of 198 wards per date), city-month, and ward-month. Ordinary accuracy (MAE/RMSE/WAPE) is reported alongside Poisson deviance; deviance is emphasized for count regression, and all levels/slices are reported because city totals can hide ward-level errors through cancellation.

---

## 5. Overall comparison — ward-day level

### 5.1 Primary scenario (alias applied)

**Validation 2024 (72,468 ward-days; actual sum 207,016)**

| model | pred_sum | MAE | RMSE | WAPE | Poisson deviance | bias_mean |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 206,692.0 | 2.0085 | 3.4432 | 0.7031 | 9.7886 | -0.0045 |
| naive_lag7 | 205,231.0 | 2.1108 | 3.6269 | 0.7389 | 10.9608 | -0.0246 |
| naive_mean28 | 203,074.25 | 1.6404 | 2.7630 | 0.5743 | 1.8493 | -0.0544 |
| weekday_mean_train | 111,351.53 | 1.8729 | 3.3827 | 0.6556 | 2.9748 | -1.3201 |
| poisson_glm | 207,594.63 | 1.6249 | 2.7742 | 0.5688 | 1.7802 | 0.0080 |
| hgb_poisson | 195,239.39 | **1.5817** | **2.6950** | **0.5537** | **1.7591** | -0.1625 |

**Final test 2025-01-01–2025-06-19 (33,660 ward-days; actual sum 126,972)**

| model | pred_sum | MAE | RMSE | WAPE | Poisson deviance | bias_mean |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 126,288.0 | 2.3402 | 3.7104 | 0.6204 | 9.0869 | -0.0203 |
| naive_lag7 | 122,538.0 | 2.3706 | 3.8307 | 0.6285 | 9.3853 | -0.1317 |
| naive_mean28 | 119,523.96 | **1.8115** | **2.9121** | **0.4802** | 1.7447 | -0.2213 |
| weekday_mean_train | 51,720.18 | 2.5397 | 4.2953 | 0.6733 | 4.2507 | -2.2356 |
| poisson_glm | 128,053.92 | 1.8528 | 3.0181 | 0.4912 | **1.7276** | 0.0321 |
| hgb_poisson | 114,736.39 | 1.8130 | 2.9838 | 0.4806 | 1.7422 | -0.3635 |

Key reading: on test, `naive_mean28` has the lowest MAE/WAPE by a hair over HGB, while Poisson GLM has the lowest deviance and best total-sum calibration. There is no clear, material ML win at ward-day level on the 2025 test period.

### 5.2 Sensitivity scenario (alias withheld) — ward-day

**Validation 2024 (actual sum 203,632)**

| model | pred_sum | MAE | RMSE | WAPE | Poisson deviance | bias_mean |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 203,321.0 | 1.9798 | 3.4136 | 0.7046 | 9.7029 | -0.0043 |
| naive_lag7 | 201,894.0 | 2.0804 | 3.5962 | 0.7404 | 10.8475 | -0.0240 |
| naive_mean28 | 199,767.39 | 1.6176 | 2.7393 | 0.5757 | 1.8273 | -0.0533 |
| weekday_mean_train | 109,405.83 | 1.8466 | 3.3545 | 0.6572 | 2.9410 | -1.3002 |
| poisson_glm | 204,538.85 | 1.6085 | 2.7609 | 0.5724 | 1.7699 | 0.0125 |
| hgb_poisson | 191,812.52 | **1.5596** | **2.6698** | **0.5550** | **1.7380** | -0.1631 |

**Final test 2025 H1 (actual sum 124,503)**

| model | pred_sum | MAE | RMSE | WAPE | Poisson deviance | bias_mean |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 123,825.0 | 2.3059 | 3.6765 | 0.6234 | 9.0244 | -0.0201 |
| naive_lag7 | 120,148.0 | 2.3354 | 3.7955 | 0.6314 | 9.3187 | -0.1294 |
| naive_mean28 | 117,192.43 | 1.7850 | 2.8853 | **0.4826** | 1.7260 | -0.2172 |
| weekday_mean_train | 50,816.85 | 2.4913 | 4.2386 | 0.6735 | 4.1776 | -2.1891 |
| poisson_glm | 125,602.60 | 1.8325 | 3.0029 | 0.4954 | **1.7199** | 0.0327 |
| hgb_poisson | 112,519.55 | **1.7847** | **2.9500** | 0.4825 | 1.7203 | -0.3560 |

Ranking and conclusions are essentially unchanged under alias withholding; HGB is marginally best on test MAE/RMSE (by ~0.0003 MAE over mean28), Poisson best on deviance, and the same high-demand/level-shift limitations remain.

---

## 6. Aggregated performance

### 6.1 City-day level — primary scenario

Complete city-day tables for both scenarios are in `reports/forecasting/metrics_city_day.csv`; key primary test numbers:

| model | city-day MAE (val) | city-day WAPE (val) | city-day dev (val) | city-day MAE (test) | city-day WAPE (test) | city-day dev (test) | test pred/actual total |
|---|---:|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 113.14 | 0.2000 | 157.56 | 126.13 | 0.1689 | 41.77 | 0.9946 |
| naive_lag7 | 129.75 | 0.2294 | 274.55 | 115.78 | 0.1550 | 31.18 | 0.9651 |
| naive_mean28 | 118.69 | 0.2098 | 54.67 | 120.10 | 0.1608 | 33.15 | 0.9413 |
| weekday_mean_train | 269.31 | 0.4761 | 252.58 | 442.66 | 0.5927 | 501.36 | 0.4073 |
| poisson_glm | 92.98 | 0.1644 | 36.89 | **83.25** | **0.1115** | **15.82** | **1.0085** |
| hgb_poisson | **89.28** | **0.1578** | **36.45** | 101.70 | 0.1362 | 23.42 | 0.9036 |

- City-day metrics are much better than ward-day WAPE because positive and negative ward errors cancel when summed to city totals.
- Both ML models improve city-day validation over simple baselines; on test **Poisson GLM is clearly best** on every city-day metric and nearly unbiased in total (`+0.9%`), while HGB underforecasts (`-9.6%`).
- Note the scale of Poisson deviance on city totals is not directly comparable to mean ward-day deviance; deviance on counts grows with count magnitude.

### 6.2 Monthly city-wide level

- Full monthly metrics: `reports/forecasting/metrics_monthly_citywide.csv`; monthly actual/predicted series for every model/scenario: `reports/forecasting/monthly_citywide_series.csv`; ward-month metrics: `reports/forecasting/metrics_monthly_ward.csv`.
- On monthly city totals, `naive_lag1` has the lowest WAPE (validation `0.0142`, test `0.0066`) because month-long aggregation cancels daily noise and a one-day lag tracks the monthly sum closely. This is an **aggregation artifact**, not evidence of good ward-day forecasting: the same model has ward-day WAPE `0.6204` and deviance `9.0869` on test.
- Monthly city WAPE for test (primary): `poisson_glm 0.0368`, `hgb_poisson 0.0964`, `naive_mean28 0.0587`, `naive_lag1 0.0066`.
- Monthly city-wide actual vs HGB/Poisson (primary; city-wide actual sums):

| Month | Actual | HGB pred | Poisson pred | mean28 pred | HGB error % |
|---|---:|---:|---:|---:|---:|
| 2024-01 | 11,069 | 10,209 | 10,714 | 10,465 | -8% |
| 2024-02 | 12,133 | 11,094 | 11,535 | 11,115 | -9% |
| 2024-03 | 12,092 | 11,969 | 11,878 | 12,625 | -1% |
| 2024-04 | 10,953 | 10,214 | 10,142 | 11,573 | -7% |
| 2024-05 | 17,660 | 16,995 | 16,832 | 14,134 | -4% |
| 2024-06 | 20,345 | 19,123 | 20,393 | 19,687 | -6% |
| 2024-07 | 22,189 | 19,839 | 21,680 | 20,369 | -11% |
| 2024-08 | 20,935 | 21,024 | 23,434 | 22,875 | 0% |
| 2024-09 | 18,223 | 17,332 | 18,332 | 18,147 | -5% |
| 2024-10 | 24,094 | 21,267 | 22,386 | 20,155 | -12% |
| 2024-11 | 18,711 | 19,250 | 21,854 | 22,995 | +3% |
| 2024-12 | 18,612 | 16,924 | 18,416 | 18,935 | -9% |
| 2025-01 | 18,702 | 17,481 | 18,799 | 18,545 | -7% |
| 2025-02 | 17,957 | 16,597 | 18,070 | 17,177 | -8% |
| 2025-03 | 21,366 | 19,312 | 20,748 | 20,482 | -10% |
| 2025-04 | 21,656 | 18,095 | 20,477 | 21,584 | -16% |
| 2025-05 | 26,803 | 25,690 | 29,059 | 23,573 | -4% |
| 2025-06 | 20,488 | 17,561 | 20,901 | 18,163 | -14% |

HGB systematically underforecasts most months in 2024–2025; Poisson tracks the monthly level closely except May–June 2025 where it is slightly over.

### 6.3 The 2024 complaint-volume increase

- Annual totals (primary): 2020 `91,620`; 2021 `103,504`; 2022 `118,394`; 2023 `119,140`; **2024 `207,016`**; 2025 H1 (170 days) `126,972`.
- 2024 vs 2023: **+87,876 complaints (+73.8%)**; mean per ward-day rises from `1.65` (2023) to `2.86` (2024) and `3.77` (2025 H1).
- City-wide daily mean: train `304.0`, validation `565.6`, test `746.9`; test 95th percentile `1,240.2` vs train 95th percentile `455.8`.
- Zero-complaint share falls from `38.1%` (2023) to `25.1%` (2024) and `17.8%` (2025 H1) — the target became less zero-inflated and much larger, which is a structural change from the training period.
- `weekday_mean_train` fails most severely here (predicts only `51,720` vs `126,972` test actual; bias `-2.24` per ward-day) because it is anchored to the 2020–2023 average (`1.54` per ward-day global train mean).
- Lags adapt to the new level quickly, but tree-based HGB remains biased low on aggregate 2025 (total `-9.6%`); Poisson GLM is the best-calibrated aggregate model (`+0.9%`).

---

## 7. Targeted diagnostics

### 7.1 Zero-complaint ward-days and zero city days

- **Ward-day zeros:** 18,171 of 72,468 validation rows (`25.1%`) and 5,997 of 33,660 test rows (`17.8%`) have actual `0`.
- Test slice `zero_actual` (n = 5,997; actual total 0):
  - `poisson_glm`: MAE `1.2706`, predicted sum `7,619.8`, deviance `2.5412` (overpredicts)
  - `hgb_poisson`: MAE `1.3268`, predicted sum `7,956.8`, deviance `2.6536`
  - `naive_mean28`: MAE `1.3710`, predicted sum `8,221.6`, deviance `2.7419`
  - `naive_lag1`: MAE `1.3490`; `naive_lag7`: `1.3262`; `weekday_mean_train`: `0.6568` (only because its overall level is far too low, not because it is a good zero detector)
- **Five city-wide zero-complaint dates in the panel:** `2023-02-20` (training) and the four consecutive 2024 dates `2024-08-30`, `2024-08-31`, `2024-09-01`, `2024-09-02` (validation). No zero city-wide days occurred in 2025 test. These five dates are treated as **suspected (not confirmed) reporting outages/anomalies**; original observations are preserved (no zero replacement, no row deletion, and no outage indicator was invented or added). Original all-date metrics remain the primary benchmark.
- On those four consecutive 2024 zero dates (792 ward-day rows; predicted city totals summed over the 4 days):
  - `naive_lag1`: predicted 835 total (`208.75`/day; after day 1 its lag becomes 0, so it partially adapts)
  - `naive_lag7`: 2,951 (`737.75`/day)
  - `naive_mean28`: 2,724 (`681.06`/day)
  - `weekday_mean_train`: 1,169 (`292.18`/day)
  - `poisson_glm`: 2,273 (`568.14`/day)
  - `hgb_poisson`: 2,171 (`542.82`/day)
- Every model predicts substantial complaints on these dates; they look like suspected reporting/outage anomalies, not demand that can be anticipated from history alone. The models were not given an outage indicator. Complete table: `reports/forecasting/city_zero_days_analysis.csv`.

#### 7.1.1 Suspected outage handling and validation sensitivity (Phase F1.1)

- **Policy:** The five all-ward zero dates are treated as **suspected (not confirmed) reporting outages**, not as forecastable demand. Original panel observations and all existing model/feature/evaluation artifacts are preserved unchanged: no values were zero-replaced, imputed, or deleted, and **no outage indicator was added** as a feature or model input. All metrics in §§5–8 and all saved metric tables evaluate the original all-date data and remain the **primary benchmark**.
- **Sensitivity evaluation:** As a clearly labelled secondary diagnostic only, validation metrics were recomputed excluding **only** the four consecutive 2024 validation dates `2024-08-30`–`2024-09-02` (792 ward-days; 4 city-days). The remaining sensitivity sample is 71,676 ward-days and 362 city-days. Test-period metrics are unchanged because there are no test zero dates; training data are unchanged.
- **`2023-02-20` training date:** `2023-02-20` is in the training period, not validation/test, and is considered separately. It remains in the original training observations and rolling/lag histories (no deletion or zero replacement; no retraining was performed in F1.1), so its effect on fitted parameters is not isolated by this validation-date sensitivity. Any future retraining should treat it under the same suspected-outage policy.
- **Primary scenario (alias applied), validation sensitivity — city-day metrics:**

| model | MAE all dates | MAE excl. 4 dates | WAPE all | WAPE excl. | deviance all | deviance excl. | bias all | bias excl. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 113.14 | 112.09 | 0.2000 | 0.1960 | 157.56 | 154.69 | -0.89 | -3.20 |
| naive_lag7 | 129.75 | 123.03 | 0.2294 | 0.2151 | 274.55 | 261.28 | -4.88 | -13.08 |
| naive_mean28 | 118.69 | 112.47 | 0.2098 | 0.1967 | 54.67 | 40.22 | -10.77 | -18.41 |
| weekday_mean_train | 269.31 | 269.06 | 0.4761 | 0.4705 | 252.58 | 248.91 | -261.38 | -267.50 |
| poisson_glm | 92.98 | 87.73 | 0.1644 | 0.1534 | 36.89 | 24.74 | +1.58 | -4.68 |
| hgb_poisson | 89.28 | 84.27 | 0.1578 | 0.1474 | 36.45 | 24.86 | -32.18 | -38.53 |

- **Primary scenario (alias applied), validation sensitivity — ward-day metrics:**

| model | MAE all dates | MAE excl. 4 dates | WAPE all | WAPE excl. | deviance all | deviance excl. | bias all | bias excl. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 2.0085 | 2.0190 | 0.7031 | 0.6991 | 9.7886 | 9.8734 | -0.0045 | -0.0162 |
| naive_lag7 | 2.1108 | 2.0930 | 0.7389 | 0.7247 | 10.9608 | 10.9996 | -0.0246 | -0.0661 |
| naive_mean28 | 1.6404 | 1.6206 | 0.5743 | 0.5611 | 1.8493 | 1.7937 | -0.0544 | -0.0930 |
| weekday_mean_train | 1.8729 | 1.8773 | 0.6556 | 0.6500 | 2.9748 | 2.9751 | -1.3201 | -1.3510 |
| poisson_glm | 1.6249 | 1.6111 | 0.5688 | 0.5578 | 1.7802 | 1.7365 | +0.0080 | -0.0236 |
| hgb_poisson | 1.5817 | 1.5689 | 0.5537 | 0.5432 | 1.7591 | 1.7179 | -0.1625 | -0.1946 |

- **Effect on model comparisons:** Excluding the four suspected outage dates materially lowers validation absolute error and Poisson deviance for models that forecast positive city totals on zero days, especially the ML models (`hgb_poisson` city-day deviance `36.45 → 24.86`, `poisson_glm` `36.89 → 24.74`, `naive_mean28` `54.67 → 40.22`). At city-day level, `hgb_poisson` keeps the lowest MAE/WAPE after exclusion (`84.27` / `0.1474` vs `poisson_glm` `87.73` / `0.1534`), but the **deviance ranking flips**: `poisson_glm` becomes marginally best (`24.74` vs `24.86`), whereas on all dates `hgb_poisson` was best (`36.45` vs `36.89`). At ward-day level the ranking is unchanged: `hgb_poisson` remains best on MAE, WAPE, and deviance after exclusion. The city-day bias shifts more negative for all models (e.g. `poisson_glm` `+1.58 → -4.68`) because removing zero-actual days removes overprediction contributions. The same direction appears in the alias-withheld validation sensitivity (`hgb_poisson` city-day deviance `36.27 → 24.90`, `poisson_glm` `36.62 → 24.56`, `naive_mean28` `54.07 → 39.82`; again Poisson marginally best after exclusion). The four dates account for roughly 1.9–2.3% of validation absolute error and 3.4–3.5% of city-day Poisson deviance for the ML models. This sensitivity is secondary and does **not** replace the original all-date primary benchmark.

### 7.2 High-demand ward-days

- High-demand defined prior to modeling as actual ward-day count `>= 10` (3,210 test rows, actual sum `47,284`, `37.2%` of test complaint volume; 4,083 validation rows, actual sum `58,166`).
- Test high-demand slice:

| model | MAE | RMSE | WAPE | deviance | bias_mean (pred−actual) | pred sum |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 5.9710 | 8.1534 | 0.4054 | 7.7605 | -3.0308 | 37,555 |
| naive_lag7 | 6.1530 | 8.5251 | 0.4177 | 8.9412 | -3.6502 | 35,567 |
| naive_mean28 | 5.0804 | 7.2035 | 0.3449 | 4.3664 | -4.2471 | 33,651 |
| weekday_mean_train | 10.3916 | 11.8383 | 0.7055 | 18.9714 | -10.3916 | 13,927 |
| poisson_glm | 5.1321 | 7.1468 | 0.3484 | **3.8657** | -1.1967 | 43,442 |
| hgb_poisson | 5.6344 | 7.7285 | 0.3825 | 4.9826 | -5.1675 | 30,696 |

- All models underforecast high-demand days; HGB's mean bias is `-5.17` complaints per high-demand ward-day and its predicted total on these 3,210 rows is `30,696` vs `47,284` actual. Poisson GLM is least biased (`-1.20`) and has the best high-demand deviance, though its MAE is similar to `naive_mean28`.
- Validation high-demand results are the same direction: actual 58,166; Poisson predicted 45,541 (bias -3.09, deviance 5.7371), HGB 34,841 (bias -5.71, deviance 6.7889), `naive_mean28` 36,856 (bias -5.22, deviance 6.5032).

### 7.3 Residual and error analysis (primary, test)

- Complete summaries: `reports/forecasting/residual_summary.csv`, `residual_by_actual_bin.csv`, `errors_by_day_of_week.csv`, `slice_metrics.csv`.
- Test ward-day residual (`actual − prediction`) summary:

| model | mean residual | median | std | 5th pct | 95th pct | underpredicted % | overpredicted % | exact % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 0.020 | 0.000 | 3.710 | -5.0 | +5.0 | 40.0 | 40.3 | 19.7 |
| naive_mean28 | 0.221 | -0.214 | 2.904 | -3.250 | +4.750 | 45.5 | 53.8 | 0.7 |
| poisson_glm | -0.032 | -0.179 | 3.018 | -4.095 | +4.246 | 45.9 | 54.1 | 0.0 |
| hgb_poisson | 0.364 | -0.125 | 2.962 | -2.940 | +5.076 | 47.5 | 52.5 | 0.0 |

- **Residual by actual-count bin (test, primary):** for actual `16+` rows (n=968, actual sum 20,445), mean prediction is `17.98` (Poisson), `12.84` (mean28), `11.45` (HGB) vs actual mean `21.12`; HGB MAE in this bin is `9.83` and bias `-9.67`, Poisson MAE `6.85`, mean28 `8.40`. Conversely on actual `0` rows, all models overpredict by ~`1.27–1.33` on average. The models systematically underforecast the upper tail and overforecast zeros.
- **Day-of-week:** errors are relatively flat; weekend/Sunday actual volume is lower (`test` mean per ward-day: Monday–Friday ~`3.9–4.2`, Saturday `3.46`, Sunday `2.65`), and models reflect a weekend reduction but still overpredict Sunday relative to weekday residuals (HGB Sunday MAE `1.496` vs weekday `~1.9`; WAPE slightly higher on Sunday).
- **Worst ward test errors:** HGB test worst wards by MAE: ward 25 (actual 3,128; HGB pred 2,106; MAE 8.01; bias -6.01), ward 129 (2,842 vs 2,106; MAE 5.52), ward 194 (1,866 vs 1,585; MAE 5.26), ward 192, ward 5, ward 6, ward 150, ward 198, ward 160, ward 197. Poisson overpredicts some high-volume wards (ward 25 pred 4,161 vs actual 3,128; ward 129 3,793 vs 2,842) while HGB underpredicts them. The top-volume decile of wards (20 wards, mean actual 2,075 over test) has HGB mean bias `-2.23` per ward-day and mean MAE `4.39`; the bottom decile (mean actual 126) has mean WAPE `1.05` and MAE `0.76`, illustrating that relative error is dominated by sparse wards even when absolute error is small.
- **Largest city-day test misses (HGB), top five:** `2025-05-19` actual `1,529` vs pred `884` (error -645); `2025-06-13` 1,431 vs 988 (-443); `2025-06-11` 1,377 vs 1,004 (-373); `2025-06-09` actual `1,286` vs pred `924.79` (error -361.21); `2025-05-21` actual `1,321` vs pred `983.27` (error -337.73). Poisson was closer on the May 19 spike (968) and mean28 was furthest below (742). Late-May/June 2025 demand spikes are underpredicted.
- **Ward-level tables:** full per-ward metrics for every model/split/scenario are in `reports/forecasting/ward_performance.csv` (4,752 rows). WAPE is undefined/NaN for wards with zero actual sum (alias-withheld wards 3 and 65).

---

## 8. Two provisional alias-dependent wards and alias sensitivity

### 8.1 Scenario setup

- `alias_applied` (primary): `Someshwara` maps to ward 3 `Atturu`; `Subedarapalya` maps to ward 65 `Kadu Malleshwar Ward`. Both mappings are **provisional**, configured explicitly in `config/ward_aliases.json`, and not officially verified.
- `alias_withheld` (sensitivity): those two complaint labels are withheld (not assigned to wards 3/65); all other wards are unchanged.
- The two scenario feature tables differ only in target/history at wards 3 and 65; 3,008 ward-days differ across the full panel. Each model is trained separately on its own scenario target; no cross-scenario target feature is used.

### 8.2 Actual volume impact

| Split | Applied total | Withheld total | Difference (applied − withheld) | Share of withheld |
|---|---:|---:|---:|---:|
| Validation 2024 | 207,016 | 203,632 | 3,384 | 1.66% |
| Test 2025 H1 | 126,972 | 124,503 | 2,469 | 1.98% |

- Test applied totals for the two wards: ward 3 = `2,114` complaints; ward 65 = `355`; combined `2,469`.
- In alias-withheld both wards have actual sum `0` across all splits (and in training), so their error metrics are computed against zeros; simple baselines predict 0 for them, while global ML models still produce small nonzero forecasts from the global intercept/calendar terms (e.g. test ward 3+65 Poisson deviance `0.6994`, bias `+0.35`/ward-day; HGB deviance `0.0214`, bias `+0.011`/ward-day).

### 8.3 Overall metric sensitivity (ward-day, test)

| model | MAE applied | MAE withheld | ΔMAE (withheld−applied) | WAPE applied | WAPE withheld | dev applied | dev withheld | bias applied | bias withheld |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 2.3402 | 2.3059 | -0.0343 | 0.6204 | 0.6234 | 9.0869 | 9.0244 | -0.0203 | -0.0201 |
| naive_lag7 | 2.3706 | 2.3354 | -0.0353 | 0.6285 | 0.6314 | 9.3853 | 9.3187 | -0.1317 | -0.1294 |
| naive_mean28 | 1.8115 | 1.7850 | -0.0265 | 0.4802 | 0.4826 | 1.7447 | 1.7260 | -0.2213 | -0.2172 |
| weekday_mean_train | 2.5397 | 2.4913 | -0.0484 | 0.6733 | 0.6735 | 4.2507 | 4.1776 | -2.2356 | -2.1891 |
| poisson_glm | 1.8528 | 1.8325 | -0.0203 | 0.4912 | 0.4954 | 1.7276 | 1.7199 | 0.0321 | 0.0327 |
| hgb_poisson | 1.8130 | 1.7847 | -0.0283 | 0.4806 | 0.4825 | 1.7422 | 1.7203 | -0.3635 | -0.3560 |

- Validation deltas are similarly small (MAE differences about `-0.016` to `-0.030`; WAPE differences ~`+0.001` to `+0.004`). Withholding aliases makes the source data slightly smaller and removes wards with zero lower bound, so absolute errors edge down slightly; WAPE slightly worsens for most models because the denominator is smaller. Relative ranking of models does not change materially.
- **Wards 3 and 65 (test):** with aliases applied, ward 3 has 2,114 complaints (HGB MAE `4.018`, Poisson `4.468`, `naive_mean28` `3.920`) and ward 65 has 355 (HGB `1.314`, Poisson `1.313`, `naive_mean28` `1.333`). With aliases withheld, actual sums are zero and errors drop to near zero (`~0.345`/day Poisson, `~0.011`/day HGB, `0` for simple baselines). Full tables: `reports/forecasting/alias_sensitivity_wards_3_65.csv`.
- **City-level prediction impact (test):** actual applied vs withheld totals differ by `-2,469` (`1.98%`); model predicted-total differences are `hgb -2,216.8`, `poisson -2,451.3`, `naive_mean28 -2,331.5`, `naive_lag1 -2,463.0`, `naive_lag7 -2,390.0`, `weekday_mean -903.3`. Mean absolute daily city prediction difference is about `13–14` complaints/day for the dynamic models (`HGB 13.09`, `Poisson 14.42`, `mean28 13.71`, `lag1 14.49`); max daily difference is `18.7` for `mean28`, `23.7` for Poisson, and `32.0–32.4` for lag1/lag7/HGB on spike days. City-day metrics change very little (e.g. HGB test MAE `101.70` applied vs `99.60` withheld; WAPE `0.1362` vs `0.1360`; Poisson `83.25` vs `81.64`, WAPE `0.1115` both). Full table: `reports/forecasting/alias_city_sensitivity.csv` and `alias_city_daily_comparison.csv`.
- **Interpretation:** the two wards are a small share of city volume, and excluding aliases changes the learning problem only modestly; however, any ward-level allocation or reporting that depends on wards 3 and 65 is sensitive to whether the provisional aliases are accepted. The aliases remain provisional and should be validated with the data owner before operational use.

---

## 9. Where the models perform poorly

1. **High-demand ward-days (≥10 complaints):** all models underpredict; HGB is worst among the flexible models (test bias `-5.17`, deviance `4.98` vs Poisson `3.87`). The extreme tail (`16+`) is strongly underforecast by all history-only models.
2. **2024–2025 level shift:** training volume is much lower than 2024–2025; static weekday averages and HGB saturated tree leaves fail to scale. Poisson GLM's log-link calibration is better but still misses some 2025 months and spikes.
3. **Zero-inflation and exact zeros:** zero-complaint ward-days are overpredicted (`~1.27–1.37` MAE on zero actuals), while naive lag models predict exact zero on many positive days and thus accrue very large Poisson deviance.
4. **City-wide suspected reporting outages:** the four consecutive 2024 zero days are predicted at hundreds of complaints/day by every model; they are treated as suspected (not confirmed) reporting outages, not demand. Original observations are preserved and no outage indicator was added; original all-date metrics remain primary and validation sensitivity excluding only those four dates is reported in §7.1.1.
5. **Sparse wards:** WAPE can exceed `1` for low-volume wards (e.g., wards 47, 116, 98, 102, 42, 105) because small absolute misses are large relative to tiny totals; aggregate WAPE is dominated by high-volume wards and should not be used alone for equity/allocation decisions.
6. **Large single-day spikes:** May–June 2025 spikes (e.g., 2025-05-19 actual 1,529) are underpredicted because no same-day drivers (weather, events, outages) are included in Phase F1.

---

## 10. Limitations

- **Historical-only information:** no weather, OSM, population, land use, or event data; the models cannot anticipate weather-driven or event-driven spikes.
- **Single-step daily target:** forecasts predict next calendar day from history available up to the previous day; no multi-step recursive forecasting was validated yet.
- **No ward identity / static covariates in ML features:** ML models share global coefficients/trees, so they cannot learn persistent ward-level scale differences beyond what lag features encode; this likely hurts sparse/small wards and wards 3/65 under alias withholding.
- **Level shift / non-stationarity:** the 2024 jump (`+73.8%` vs 2023) and 2025 H1 mean (`+32%` vs 2024) are far outside training dynamics; only one validation year and one 170-day test period are available, so model selection has high variance.
- **Poisson deviance floor:** exact-zero predictions on positive days are penalized via `max(p, 1e-6)`, making naive lag deviance huge; this is intentional to expose the zero-forecast failure but should be kept in mind when comparing deviance across models.
- **City-wide zero days:** the five all-ward zero dates (one in training, four in validation) are treated as suspected (not confirmed) reporting outages, not confirmed demand. Original observations are preserved, no outage indicator was invented/added, and original all-date metrics remain primary; validation sensitivity excluding only the four 2024 dates is in §7.1.1, while `2023-02-20` in training is considered separately.
- **Provisional aliases and population provenance:** alias assignments and the population column (`unverified_census_year`) remain unverified; no conclusions about population-normalized rates should be drawn from Phase F1 output.
- **Test period only 170 days:** seasonal coverage is partial (Jan–Jun 2025), and results may not generalize to full-year seasonality.
- **No geographic/weather experiments yet:** per project instruction, Phase F2 geographical/weather feature work was not started and must wait for review of this report.

---

## 11. Recommendations for the next phase (pending review)

1. **Review Phase F1 first**; do not proceed to geography/weather features until reviewed.
2. **Address the level shift and high-demand tail:** hierarchical/Poisson mixed models with ward random intercepts, explicit recent-level/trend features (e.g., 7-day vs 28-day ratio, week-over-week slope, exponentially weighted moving average), or a log-link model with a smooth time/level component evaluated with rolling-origin backtests.
3. **Better zero handling:** hurdle/two-part model (complaint occurrence + conditional count) or zero-inflated negative binomial/Poisson, evaluated separately for zero vs positive slices; do not rely on ordinary accuracy metrics alone.
4. **Outage/data-quality handling:** the five all-ward zero dates are documented as suspected (not confirmed) reporting outages rather than forecastable demand; original observations are preserved, no outage indicator was added, all-date metrics remain primary, and validation sensitivity excluding only the four 2024 dates is in §7.1.1. Investigate these dates with the data owner and consider robust data-quality handling before operational use.
5. **Uncertainty and capacity relevance:** add prediction intervals / quantile or expectile forecasts and evaluate underprediction cost for high-demand days; integrate with the later capacity-constrained allocation phase.
6. **Longer validation / rolling-origin evaluation:** use rolling-origin cross-validation across 2023–2024 (or as data allows) for more stable model selection; continue to keep 2025 test untouched until final evaluation.
7. **Then Phase F2:** cautiously add weather (respecting same-day timing and representative-series limitation) and static/ward features (without target-derived leakage), with ablation comparisons against this F1 baseline and alias sensitivity repeated.
8. **Validate provisional aliases and population provenance** with BBMP/GBA data owners before operational deployment.

---

## 12. Reproduction and artifacts

### Commands (run from project root using isolated `.venv`)

```bash
.venv/bin/python src/build_baseline_features.py
PYTHONPATH=src .venv/bin/python src/train_baseline.py
PYTHONPATH=src .venv/bin/python src/evaluate_baseline.py
.venv/bin/python -m pytest -q
```

`requirements.txt` was refreshed with the Phase F1 dependencies installed into `.venv` (added `scikit-learn==1.10.0`, `scipy==1.18.1`, `matplotlib==3.11.2`, `joblib==1.6.0` and their pinned transitive dependencies; 35 pinned lines total). Global Python was not modified.

### Scripts

- `src/forecasting_utils.py` — constants, leakage-safe feature builder, metric helpers.
- `src/build_baseline_features.py` — builds per-scenario feature tables, summaries, schema.
- `src/train_baseline.py` — fits and selects Poisson GLM and HGB Poisson on train/validation; saves artifacts. Phase F1.1 adds explicit `prepare_modeling_frames` date-range guards that exclude all 2025 test rows before preprocessing/fitting/selection.
- `src/evaluate_baseline.py` — generates predictions, all metric/analysis tables, alias sensitivity tables, plots and summary JSON.
- `tests/test_forecasting_baseline.py` — 20 Phase F1/F1.1 tests (12 original Phase F1 tests plus 8 Phase F1.1 hardening tests: artifact reproducibility, model configuration, alias separation, evaluation diagnostic coverage, alias sensitivity, and train/validation test-row isolation).

### Model artifacts (`models/baseline/`)

- `features_alias_applied.csv.gz`, `features_alias_withheld.csv.gz`
- `feature_summary.json`, `feature_schema.json`
- `poisson_alias_applied.joblib`, `poisson_alias_withheld.joblib`
- `hgb_alias_applied.joblib`, `hgb_alias_withheld.joblib`
- `weekday_averages_alias_applied.csv`, `weekday_averages_alias_withheld.csv`
- `model_config.json`
- `predictions_alias_applied.csv.gz`, `predictions_alias_withheld.csv.gz` (636,768 rows each: 2 splits × 6 models × ward-days)

### Evaluation outputs (`reports/forecasting/`)

- `metrics_overall.csv`, `metrics_ward_day.csv`, `metrics_city_day.csv`, `metrics_monthly_citywide.csv`, `metrics_monthly_ward.csv`
- `ward_performance.csv`, `monthly_citywide_series.csv`, `metrics_by_year.csv`
- `slice_metrics.csv`, `city_zero_days_analysis.csv`, `residual_summary.csv`, `residual_by_actual_bin.csv`, `errors_by_day_of_week.csv`
- `alias_sensitivity_overall.csv`, `alias_sensitivity_wards_3_65.csv`, `alias_city_sensitivity.csv`, `alias_city_daily_comparison.csv`
- `evaluation_summary.json`
- Plots in `reports/forecasting/figures/`:
  - `fig_city_daily_actual_vs_pred_alias_applied.png`, `fig_city_daily_actual_vs_pred_alias_withheld.png`
  - `fig_monthly_citywide_actual_vs_pred_alias_applied.png`, `fig_monthly_citywide_actual_vs_pred_alias_withheld.png`
  - `fig_ward_totals_actual_vs_pred_alias_applied.png`
  - `fig_residual_diagnostics_alias_applied.png`, `fig_error_by_actual_bin_alias_applied.png`
  - `fig_alias_impact_wards_3_65.png`

### Verification

- Full test suite: **45 passed** (25 pre-existing Phase A–E tests plus 20 Phase F1/F1.1 tests; exact run timing is recorded in `reports/forecasting/phase_f1_hardening_report.md`). Phase F1 original suite was 37 passed (25 + 12).
- Original 12 raw files verified unchanged via existing raw-integrity checksum test.
- Completed Phase A–E processed outputs remain unchanged; Phase F1 writes only to `models/baseline/`, `reports/forecasting/`, new scripts, new tests, and refreshed `requirements.txt`.
- No registry/manifest rewrite of the Phase A–E snapshot was performed; `reports/source_manifest.json` remains the Phase A–E record and was not altered.
