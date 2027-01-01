# Phase F1.1 Hardening Report

**Date:** 2027-01-01  
**Scope:** Phase F1 historical-only forecasting baseline hardening only (no Phase F2 work)  
**Status:** Complete — test-data isolation enforced, regression tests added, baseline report corrected, suspected-outage sensitivity documented, README updated. **No model retraining, no prediction/artifact changes, no OSM/weather features, no Phase F2.**

---

## 1. Summary

This phase addressed the hardening items identified by the independent Phase F1 audit (`reports/forecasting/phase_f1_independent_audit.md`, verdict **PASS WITH WARNINGS, zero FAIL findings**):

1. Replaced the vacuous test-date assertion in `src/train_baseline.py` with explicit, date-range-enforced train/validation modeling frames that physically exclude all 2025 test rows before preprocessing fitting, model fitting, or hyperparameter selection.
2. Added eight regression tests covering artifact reproducibility, model pipeline/parameter configuration, alias scenario separation, full evaluation-table coverage (four aggregation levels and diagnostics), alias sensitivity, and training/selection isolation from 2025 test rows.
3. Corrected the largest HGB city-day test miss narrative to include `2025-06-09` as 4th and `2025-05-21` as 5th, without changing any verified metric values or metric tables.
4. Formalized suspected outage handling: the five all-ward zero dates are treated as suspected (not confirmed) reporting outages, original observations are preserved, original all-date metrics remain primary, and a clearly labelled validation sensitivity excludes only the four consecutive 2024 dates (`2024-08-30`–`2024-09-02`). The training date `2023-02-20` is considered separately. No outage indicator was invented.
5. Updated `README.md` to reflect completion of Phase F1, what was built, models evaluated, evaluation periods, main limitations, and that Phase F2 has not started.

No model was retrained, no prediction was regenerated, no raw data or Phase A–E output was modified, and no alias mapping was changed.

---

## 2. Files modified or created

| Path | Change |
|---|---|
| `src/train_baseline.py` | Added `prepare_modeling_frames` with split-label/date-range guards; `main` now builds explicit train/validation modeling frames before any fit or selection; replaced vacuous test-date check. |
| `tests/test_forecasting_baseline.py` | Added 8 Phase F1.1 hardening regression tests (20 Phase F1/F1.1 tests total in this file). |
| `reports/forecasting/baseline_model_report.md` | Corrected largest-miss ranking; added suspected-outage policy/sensitivity section and consistent wording; updated status/verification references. No verified metric value changed. |
| `README.md` | Updated scope/status, repository layout, Phase F1 section, reproduction/validation counts, and limitations; states Phase F2 has not started. |
| `reports/forecasting/phase_f1_hardening_report.md` | New report (this file). |

Not modified: `requirements.txt` (35 pinned lines remain), `src/forecasting_utils.py`, `src/evaluate_baseline.py`, `src/build_baseline_features.py`, all raw datasets, all Phase A–E processed outputs, all files under `models/baseline/`, all saved Phase F1 prediction/metrics/diagnostic CSV/JSON/figure files, and the two Phase F1 audit files.

---

## 3. Test-data isolation implementation

### 3.1 Code changes in `src/train_baseline.py`

Added `prepare_modeling_frames(features)` and used it in `main` for each scenario before computing the weekday-average table, fitting candidate models, or scoring validation candidates.

The function:

- Requires `date`, `ward_no`, `split`, `target`, and all `FEATURE_COLUMNS`.
- Checks **every row's split label against the permitted split date range** from `forecasting_utils.SPLIT_BOUNDS` (`train` `2020-02-08`–`2023-12-31`, `validation` `2024-01-01`–`2024-12-31`, `test` `2025-01-01`–`2025-06-19`). Any mismatch raises `ValueError` — for example, a 2025 test row relabeled as `train` or `validation`.
- Returns only three explicit frames:
  - `train_all`: training-split rows only (for the training-only weekday average table),
  - `train`: training rows with complete features only (`276,210` rows; startup rows with missing 28-day history excluded),
  - `validation`: validation-split rows only (`72,468` rows).
- Asserts meaningful permitted-date constraints:
  - train/validation dates lie within their permitted ranges and have expected split labels;
  - `train` dates precede `validation` dates;
  - all returned train/validation dates are strictly before the test start `2025-01-01`;
  - no test-period calendar date appears in any returned frame;
  - validation features have no missing values.
- Returns copies physically excluding all `33,660` 2025 test rows.

`main` now obtains `train_all, train, validation = prepare_modeling_frames(features)` before any fitting. Only these train/validation frames enter the weekday baseline, Poisson pipeline `fit` (including preprocessing fitting inside the pipeline), HGB `fit`, and validation scoring used for candidate selection. The scheme is unchanged: Poisson `alpha=0.01` selected in both scenarios; HGB candidate `lr03_it500` selected in both scenarios; all candidate grids and saved model configuration remain unchanged.

### 3.2 Evidence from regression tests

- `test_modeling_frames_cover_only_train_and_validation_permitted_dates` asserts:
  - returned row counts are exactly `281,754` train-all, `276,210` train-usable (minimum date `2020-03-07`), and `72,468` validation;
  - returned split labels are only `train` / `validation`, dates obey the permitted ranges, train max date `<` validation min date, and validation max date `< 2025-01-01`;
  - no test date and no `(date, ward_no)` test key appears in any returned frame.
- `test_modeling_frames_reject_test_relabeling_and_ignore_test_mutations` asserts:
  - relabeling a 2025 test row as `train` or `validation` raises `ValueError("Split labels do not match ...")`;
  - moving a train row's date into the 2025 range also raises `ValueError`;
  - setting all test-row targets to `999999` and all test-row feature values to `-12345` produces **identical** returned train/validation frames (`pd.testing.assert_frame_equal`), proving test rows cannot leak into fitting/preprocessing/selection inputs.
- Existing `test_model_config_and_no_test_tuning` continues to verify `test_used_for_training_or_selection == False` and that selected candidates equal validation-deviance minima (no test metric in config).
- Existing `test_weekday_baseline_uses_training_data_only` continues to verify the weekday averages match training rows only.

---

## 4. Tests added and full-suite result

### 4.1 New Phase F1.1 regression tests (8)

1. `test_saved_model_artifacts_reproduce_saved_predictions` — reloads `poisson_<scenario>.joblib` and `hgb_<scenario>.joblib` for both scenarios, predicts on all `106,128` saved validation+test ward-days per scenario/model, clips at zero, and compares against saved predictions (`max abs diff < 1e-9`; tested values reproduce exactly within tolerance).
2. `test_saved_model_config_and_artifact_parameters` — verifies Poisson pipeline structure (`history_log_std` log1p+StandardScaler over 8 history features, `is_weekend` passthrough, `calendar_onehot` drop-first/handle-unknown-ignore non-sparse over `day_of_week`/`month`), `PoissonRegressor` `alpha=0.01`, `max_iter=1000`, `tol=1e-6`, fitted coefficients/intercept; verifies HGB `loss="poisson"`, `learning_rate=0.03`, `max_iter=500`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`, `early_stopping=False`, `random_state=42`, categorical indices `[8, 9]`, `n_iter_=500`, and agreement with `model_config.json`.
3. `test_alias_scenario_artifacts_and_history_are_separate` — verifies separate artifact files/bytes per scenario/model, differing Poisson fitted coefficients/intercepts, differing HGB predictions on the same validation feature matrix, each scenario's target/history features recomputed only from its own panel target (full feature rebuild for both scenarios), and target differences confined to alias wards 3 and 65.
4. `test_all_metrics_overall_across_four_levels_match_predictions` — independently recomputes all 96 `metrics_overall.csv` rows across 2 scenarios × 2 splits × 6 models × 4 aggregation levels (`ward_day`, `city_day`, `city_month`, `ward_month`) for all metric fields (`n_units`, sums, means, MAE, RMSE, WAPE, Poisson deviance, bias).
5. `test_diagnostic_tables_match_predictions` — independently recomputes `ward_performance.csv` (4,752 rows), `monthly_citywide_series.csv` (216 rows), `slice_metrics.csv` (228 rows), `residual_summary.csv` (24 rows), `residual_by_actual_bin.csv` (144 rows), `errors_by_day_of_week.csv` (168 rows), `metrics_by_year.csv` (24 rows), and `city_zero_days_analysis.csv` (24 rows), including thresholds and city-zero-day values.
6. `test_alias_sensitivity_tables_match_predictions` — recomputes `alias_sensitivity_overall.csv` (48 rows), `alias_sensitivity_wards_3_65.csv` (24 rows), `alias_city_sensitivity.csv` (12 rows), and `alias_city_daily_comparison.csv` (3,216 rows) against saved predictions and metric tables, including deltas.
7. `test_modeling_frames_cover_only_train_and_validation_permitted_dates` — isolation evidence described in §3.2.
8. `test_modeling_frames_reject_test_relabeling_and_ignore_test_mutations` — isolation evidence described in §3.2.

### 4.2 Full suite result

Command actually run from repository root:

```bash
PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q -p no:cacheprovider
```

Actual result:

```text
.............................................                            [100%]
45 passed in 24.90s
```

Total: **45 passed** = 25 pre-existing Phase A–E tests + 20 Phase F1/F1.1 tests (`tests/test_forecasting_baseline.py`: 12 original + 8 new). No tests were skipped or failed. Read-only pytest flags were used.

---

## 5. Confirmation that existing predictions and artifacts are unchanged

Before any edits, SHA-256 hashes were recorded for all 41 existing files under `models/baseline/` and `reports/forecasting/` other than `baseline_model_report.md` (i.e., all saved features, joblib models, model config, weekday averages, predictions, metrics, diagnostics, summary JSON, figures, and audit files). After implementing code/tests/report/README changes and running the full test suite, `sha256sum -c` reported **all 41 files OK (0 mismatches)**.

Key unchanged hashes include:

| File | SHA-256 (pre-edit = post-edit) |
|---|---|
| `models/baseline/predictions_alias_applied.csv.gz` | `0f796e5d335b0d45ac4b766fb4787da2d56abc5a05d66694e10a52313e3ef461` |
| `models/baseline/predictions_alias_withheld.csv.gz` | `a221e0274e565582ca6abe22c625419eb952f41fd565d389fdfb3356fae34c8b` |
| `models/baseline/poisson_alias_applied.joblib` | `6909ddd9b7949e37e17d0aa43cf18f8d1a01e962c8d8be755373afd248d7d74c` |
| `models/baseline/poisson_alias_withheld.joblib` | `5dc97f4194ee921c9dced8bb090909c735e74dc27327d045cb45c90ee3c2e9e3` |
| `models/baseline/hgb_alias_applied.joblib` | `10b0fab24d3ed47aacd3e985d0856ed88e789efb75a4fc8ee7154263e84a7e05` |
| `models/baseline/hgb_alias_withheld.joblib` | `6b0b3fab60a7577e1994e61bf3735d92f3d46b9c89e3ff34b325a0de9a61f332` |
| `models/baseline/model_config.json` | `641731ae19e76db82bf1e918f3d7db693b6818d12dae19fa74e6aae326e158f2` |
| `reports/forecasting/metrics_overall.csv` | `dcc538884876993213a088f39621bfef3961f03ec4451415ab5cc8b72f32114c` |
| `reports/forecasting/city_zero_days_analysis.csv` | `d78e0cd4f1b1d1673777c824bd1d33078ba5f02efa86dc0d4a6963c04317c5a4` |
| `reports/forecasting/evaluation_summary.json` | `334083209a8a85696daa5eda65da4e98d421d6a3b5cb21dd3f27cec16a7adcfa` |

No model fitting, prediction generation, or evaluation script was executed in Phase F1.1; only pytest (read-only flags), hash checks, and read-only analysis scripts were run. Existing prediction/model artifacts and evaluation outputs are byte-identical.

---

## 6. Baseline report correction

`reports/forecasting/baseline_model_report.md` §7.3 now lists the top five largest HGB city-day test misses in accurate order:

| Rank | Date | Actual | HGB prediction | Error (actual − prediction) |
|---:|---|---:|---:|---:|
| 1 | 2025-05-19 | 1,529 | 884 | -645 |
| 2 | 2025-06-13 | 1,431 | 988 | -443 |
| 3 | 2025-06-11 | 1,377 | 1,004 | -373 |
| 4 | 2025-06-09 | 1,286 | 924.79 | -361.21 |
| 5 | 2025-05-21 | 1,321 | 983.27 | -337.73 |

The list previously omitted `2025-06-09` and listed `2025-05-21` as 4th. No verified metric table or metric value was changed.

---

## 7. Suspected outage handling and sensitivity results

### 7.1 Policy formalized (also documented in baseline report §7.1.1)

- The five all-ward zero dates (`2023-02-20` in training; `2024-08-30`, `2024-08-31`, `2024-09-01`, `2024-09-02` in validation) are treated as **suspected (not confirmed) reporting outages/anomalies**, not confirmed demand and not confirmed outages.
- **Original observations are preserved:** no zero replacement, no imputation, no row deletion; **no outage indicator** was added to features or models.
- **Original all-date metrics remain the primary benchmark.** No existing metric table or report metric value was replaced.
- **Sensitivity evaluation:** validation metrics recomputed excluding **only** the four consecutive 2024 validation dates (`2024-08-30`–`2024-09-02`; 792 ward-days, 4 city-days); remaining sample 71,676 ward-days / 362 city-days. Test metrics are unchanged (no test zero dates). Training data unchanged.
- **`2023-02-20` is considered separately:** it lies in training, not validation/test. It remains in the original training observations and lag/rolling histories because no deletion/zero replacement or retraining was performed in F1.1; its effect on fitted parameters is therefore not isolated by the validation-date sensitivity and is not claimed to be resolved.

### 7.2 Key sensitivity results (primary `alias_applied`, validation)

| Model | City-day MAE all → excl. | City-day WAPE all → excl. | City-day deviance all → excl. | Ward-day MAE all → excl. | Ward-day WAPE all → excl. | Ward-day deviance all → excl. |
|---|---:|---:|---:|---:|---:|---:|
| naive_lag1 | 113.14 → 112.09 | 0.2000 → 0.1960 | 157.56 → 154.69 | 2.0085 → 2.0190 | 0.7031 → 0.6991 | 9.7886 → 9.8734 |
| naive_lag7 | 129.75 → 123.03 | 0.2294 → 0.2151 | 274.55 → 261.28 | 2.1108 → 2.0930 | 0.7389 → 0.7247 | 10.9608 → 10.9996 |
| naive_mean28 | 118.69 → 112.47 | 0.2098 → 0.1967 | 54.67 → 40.22 | 1.6404 → 1.6206 | 0.5743 → 0.5611 | 1.8493 → 1.7937 |
| weekday_mean_train | 269.31 → 269.06 | 0.4761 → 0.4705 | 252.58 → 248.91 | 1.8729 → 1.8773 | 0.6556 → 0.6500 | 2.9748 → 2.9751 |
| poisson_glm | 92.98 → 87.73 | 0.1644 → 0.1534 | 36.89 → 24.74 | 1.6249 → 1.6111 | 0.5688 → 0.5578 | 1.7802 → 1.7365 |
| hgb_poisson | 89.28 → 84.27 | 0.1578 → 0.1474 | 36.45 → 24.86 | 1.5817 → 1.5689 | 0.5537 → 0.5432 | 1.7591 → 1.7179 |

**Effect on comparisons:** Validation city-day deviance falls materially after excluding the four suspected outage dates for the ML models and `naive_mean28`. `hgb_poisson` keeps the best city-day MAE/WAPE after exclusion (`84.27` / `0.1474` vs `poisson_glm` `87.73` / `0.1534`), but the **city-day deviance ranking flips**: `poisson_glm` becomes marginally best (`24.74` vs `24.86`), whereas on all dates `hgb_poisson` was best (`36.45` vs `36.89`). At ward-day level, `hgb_poisson` remains best on MAE, WAPE, and deviance after exclusion. City-day bias shifts more negative for all models (e.g., `poisson_glm` `+1.58 → -4.68`) because removing zero-actual days removes overprediction contributions. The alias-withheld validation sensitivity shows the same direction (`hgb_poisson` city-day deviance `36.27 → 24.90`, `poisson_glm` `36.62 → 24.56`, `naive_mean28` `54.07 → 39.82`; Poisson marginally best after exclusion). Full primary tables, including bias, are in `reports/forecasting/baseline_model_report.md` §7.1.1.

---

## 8. Remaining warnings and limitations

- **Ward × Category × Week 1–4 week forecasting (audit F10):** still **not supported** by F1 artifacts and **not started**. This remains a scope/design gate: raw data contain categories, but a weekly category panel, category pooling, multi-horizon targets, and rolling-origin validation would be required as separate work before F2 or later use. F2 remains daily ward-level; this capability is explicitly deferred.
- **Independent re-audit:** Phase F1.1 was self-verified with the full test suite and hash checks; no new independent audit was performed. The original audit's PASS WITH WARNINGS verdict remains historical context.
- **Provisional aliases and population provenance:** `Someshwara → ward 3 Atturu` and `Subedarapalya → ward 65 Kadu Malleshwar Ward` remain provisional/unverified; population provenance remains `unverified_census_year`. Both alias scenarios are preserved; no alias mappings were changed.
- **Suspected outages:** the five all-ward zero dates are suspected, not confirmed, reporting outages; no outage indicator was invented or added by design. Original observations and all-date metrics are preserved as primary; validation sensitivity excludes only the four 2024 dates. `2023-02-20` remains in training because F1.1 did not retrain.
- **No retraining/refit determinism check:** allowed F1.1 scope excluded new/replacement training. Artifact reproducibility was verified by reloading saved joblib artifacts and matching saved predictions; model coefficients/parameters are unchanged.
- **Known F1 model limitations remain:** historical-only single-step daily forecasts; no OSM/weather/static covariates; 2024–2025 volume level shift (+73.8% in 2024 vs 2023); high-demand underforecasting; zero-inflation/tail errors; weak/ambiguous ML advantage over `naive_mean28` at ward-day level on 2025 test; city-day aggregation cancellation artifacts; short 170-day test period.
- **Documentation/data caveats outside F1.1:** raw source URLs/dates unknown; weather is study-area-representative rather than ward-specific; OSM coverage/bias limitations. These were not changed.

---

## 9. Phase boundary confirmation

Phase F1.1 stops here. **Phase F2 has not been started.** No OSM or weather features were used, no new or replacement model training was run, no existing predictions/model artifacts/raw datasets/Phase A–E outputs were altered, no alias mappings were changed, and reproducibility is preserved.
