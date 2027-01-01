# Phase F2.3a Independent Read-Only Audit

**Audit date:** 2027-01-01  
**Project:** `/home/akio/capstone/Civic_Intelligence_Capstone`  
**Branch / HEAD:** `feature/daily-forecasting` / `6e5574e746e74509f63cede151a9a02b88b88f25`  
**Auditor role:** Independent read-only reviewer  
**Sole output created by this audit:** `reports/forecasting/phase_f2_model_selection_independent_audit.md`

---

## 1. Executive verdict

**Decision: SAFE AFTER SPECIFIED CORRECTIONS.**

The F2.3a candidate selection, metric calculation, model artifacts, leakage controls, and input-file integrity are sound and independently verified:

- All 60 candidate validation rows are present exactly once, with the pre-registered grids (4 Poisson + 6 HGB per experiment/scenario) and no duplicates or missing candidates.
- All 12 selected configurations are exactly the lowest validation ward-day mean Poisson deviance winners within their experiment/model/scenario groups, and they match the frozen JSON, candidate CSV, and model artifacts.
- Independent recomputation of all 64 selected-configuration validation rows (48 B/C/D rows + 16 saved F1 A rows) matched saved outputs to within floating-point tolerance (B/C/D maximum difference `0.0`; A maximum difference `2.91e-11` on `pred_sum` due to saved F1 precision).
- All 12 selected joblib artifacts load, contain the recorded hyperparameters/preprocessing, and reproduce validation predictions deterministically. Independent validation metrics reproduce the saved tables exactly.
- Training used only usable 2020–2023 rows, validation used only 2024 rows, preprocessing is train-only, and no 2025 test target values were loaded or evaluated by the audit verification computations.
- All 13 F1 artifact hashes and all 8 F2.2 feature/metadata hashes match expected and recorded values; no F1 or F2.2 file was modified.
- The full test suite passes: **72 passed**.

However, **required F2.1 validation diagnostics and several pre-specified comparisons are missing from F2.3a outputs/report**, and per-row validation predictions were not saved for direct prediction-vector comparison. These are completeness/traceability gaps, not selection or metric-calculation errors. The frozen selections themselves should not be changed. The specified corrections in §11 must be completed before authorizing F2.3b.

---

## 2. Files inspected

Inspected source and tests:

- `src/train_f2_selection.py`
- `tests/test_f2_model_selection.py`
- `src/forecasting_utils.py`, `src/build_f2_features.py`, `src/train_baseline.py` (methodology and guard comparison)
- `tests/test_f2_features.py`, `tests/test_forecasting_baseline.py` (integrity/test context)

Inspected F2.3a artifacts and outputs:

- `models/f2/selection/selected_configs.json`
- `models/f2/selection/training_metadata.json`
- `models/f2/selection/model_selection_summary.json`
- All 12 `models/f2/selection/selected_models/*.joblib` files (loaded and evaluated on 2024 validation rows only)
- `reports/forecasting/phase_f2_candidate_validation_metrics.csv`
- `reports/forecasting/phase_f2_selected_model_metrics.csv`
- `reports/forecasting/phase_f2_fixed_config_sensitivity.csv`
- `reports/forecasting/phase_f2_experiment_comparison.csv`
- `reports/forecasting/phase_f2_model_selection_report.md`

Inspected reference/context documents and inputs:

- `reports/forecasting/phase_f2_feature_integration_audit.md` (F2.1 requirements)
- `reports/forecasting/phase_f2_independent_audit.md` (F2.2 audit)
- `reports/forecasting/phase_f2_feature_engineering_report.md`
- `models/f2/feature_schema.json`, `models/f2/feature_build_summary.json`
- `models/f2/features_<alias>_<B|C|D>.csv.gz` — train/validation rows only, with test lines skipped before target parsing
- `models/baseline/` — 13 F1 artifacts hashed; F1 feature tables and saved artifacts loaded on validation rows only; `model_config.json`
- `reports/forecasting/metrics_overall.csv` — validation rows only parsed for the F1 A reference

No source code, tests, models, feature datasets, configurations, or pre-existing reports were edited. No model was trained or retrained. No 2025 test predictions were generated. No commit, stage, push, or branch change was made.

---

## 3. Candidate-selection verification

**PASS.**

- Candidate CSV contains exactly **60 rows** = 3 experiments (B/C/D) × 2 alias scenarios × (4 Poisson candidates + 6 HGB candidates).
- All candidate rows have `status == "ok"`, zero failed candidates, and zero duplicate `(scenario, experiment, model_family, candidate_id)` keys.
- Candidate grids, candidate order, and parameter JSONs match the pre-registered grids exactly:
  - Poisson: `alpha_0.01`, `alpha_0.1`, `alpha_1.0`, `alpha_10.0`, each `max_iter=1000`, `tol=1e-6`.
  - HGB: `base`, `lr03_it500`, `lr08_it250`, `leaves63`, `leaf100_l2_5`, `leaf20` with the exact pre-registered parameters.
- For each of the 12 experiment/model/scenario combinations, exactly one row is marked `selected`, ranks are consistent, and the selected row has the minimum validation row-level Poisson deviance; tie handling follows pre-registered candidate order.
- Selected candidate IDs, parameters, and deviances match `selected_configs.json` exactly. All 12 artifacts have the expected names, exist, hash-match their configuration entries, and load successfully.
- Fixed-configuration candidate rows exist in the candidate CSV for every B/C/D combination; fixed sensitivity did not alter selection.

### 3.1 Selected candidates independently confirmed

| Alias scenario | Exp | Model family | Selected candidate | Validation ward-day Poisson deviance | MAE | RMSE | WAPE | Pred − actual total | Artifact/hash match |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| alias_applied | B | poisson_glm | `alpha_0.01` | 1.801252 | 1.558272 | 2.669899 | 0.545488 | -26,454.23 | yes |
| alias_applied | B | hgb_poisson | `lr03_it500` | 1.830282 | 1.560698 | 2.727396 | 0.546338 | -36,284.50 | yes |
| alias_applied | C | poisson_glm | `alpha_0.01` | 1.773300 | 1.626682 | 2.776811 | 0.569436 | +2,468.48 | yes |
| alias_applied | C | hgb_poisson | `base` | 1.741862 | 1.576759 | 2.662588 | 0.551960 | -9,840.01 | yes |
| alias_applied | D | poisson_glm | `alpha_0.01` | 1.785710 | 1.556094 | 2.660836 | 0.544726 | -24,469.46 | yes |
| alias_applied | D | hgb_poisson | `lr03_it500` | 1.789465 | 1.554183 | 2.693809 | 0.544057 | -32,008.67 | yes |
| alias_withheld | B | poisson_glm | `alpha_0.01` | 1.778179 | 1.546410 | 2.647768 | 0.550332 | -21,321.79 | yes |
| alias_withheld | B | hgb_poisson | `base` | 1.810854 | 1.540551 | 2.705829 | 0.548247 | -36,428.57 | yes |
| alias_withheld | C | poisson_glm | `alpha_0.01` | 1.763162 | 1.610288 | 2.763970 | 0.573065 | +2,752.41 | yes |
| alias_withheld | C | hgb_poisson | `lr03_it500` | 1.718498 | 1.552355 | 2.637029 | 0.552448 | -10,253.28 | yes |
| alias_withheld | D | poisson_glm | `alpha_0.01` | 1.764570 | 1.545059 | 2.640885 | 0.549851 | -19,385.59 | yes |
| alias_withheld | D | hgb_poisson | `base` | 1.766690 | 1.532185 | 2.665562 | 0.545270 | -31,075.77 | yes |

---

## 4. Independent metric verification

**PASS** for all reported validation metrics, with only negligible floating-point tolerance on the saved F1 A reference.

### Method

- Loaded only train/validation rows from F2/B/C/D and F1 feature files using independent two-pass filtering: locate `split` from date/split metadata, skip all non-kept lines before reading `target`/features. No 2025 test target or feature values were parsed.
- Recomputed `MAE`, `RMSE`, `WAPE`, mean Poisson deviance, `actual_sum`, `pred_sum`, `mean_actual`, `mean_prediction`, `bias_mean`, `bias_total`, and `bias_pct` independently at all four levels (`ward_day`, `city_day`, `city_month`, `ward_month`), using the documented F1 definitions and `eps=1e-6` prediction floor for Poisson deviance.
- Re-derived `city_day`, `city_month`, and `ward_month` aggregations directly from validation data and model predictions.

### Results

- Validation sample per scenario/experiment: **72,468 rows** (`2024-01-01`..`2024-12-31`), with unit counts `ward_day=72,468`, `city_day=366`, `city_month=12`, `ward_month=2,376`.
- B=C=D validation target and key columns are identical within each scenario.
- Alias scenarios share the same validation keys but have different targets: **603 differing rows**, maximum absolute difference 41; actual totals are **207,016** (`alias_applied`) and **203,632** (`alias_withheld`).
- All 48 B/C/D selected-configuration validation rows across all four levels reproduce exactly:
  - vs `phase_f2_selected_model_metrics.csv`: max absolute difference **0.0**
  - vs `selected_configs.json` level metrics: max absolute difference **0.0**
  - vs selected row in `phase_f2_candidate_validation_metrics.csv` (ward-day): max absolute difference **0.0**
- All 16 experiment A validation rows across four levels were verified from saved F1 artifacts on validation features, and compared with saved F1 `metrics_overall.csv` validation rows, the F2 selected-metrics CSV, and A's frozen config:
  - max absolute difference **2.9103830456733704e-11**, located at `alias_applied / hgb_poisson / ward_month / pred_sum`, consistent with saved F1 decimal precision and summation order; well within `1e-9` tolerance.
  - All other A metrics matched exactly or within `1e-12`.
- Candidate CSV internal identities (mean actual/pred, WAPE vs MAE, bias total/mean/pct, actual totals, row counts) checked for all 60 rows: max error **3.89e-16**.
- `phase_f2_experiment_comparison.csv` (64 rows): all deltas and relative deltas versus A independently recomputed with max error **0.0**.
- Experiment A was not retrained or reselected; its selected candidate IDs/parameters match saved F1 `models/baseline/model_config.json`: Poisson `alpha_0.01`, HGB `lr03_it500` in both scenarios.

### Fixed-configuration sensitivity verification

- `phase_f2_fixed_config_sensitivity.csv` has **48 rows** (4 levels × 12 B/C/D combo), with correct fixed IDs (`poisson_alpha_0.01` or `lr03_it500`), fixed parameters, selection flags, and deltas versus A (max delta error **0.0**).
- Max internal metric-identity error across fixed rows: **2.27e-12**.
- **9 of 12** fixed configurations are also the frozen selected configuration; for those, all four levels reproduce the independently recomputed selected-model metrics with difference **0.0**.
- The **3 of 12** fixed configurations that are not selected are HGB `lr03_it500` for `alias_applied`/C, `alias_withheld`/B, and `alias_withheld`/D. Their fixed configuration model artifacts/predictions were not saved, and retraining is not permitted in this audit. Their **ward-day** rows match the corresponding fixed-candidate rows in the candidate CSV exactly (**0.0** difference), and their other three levels pass internal metric-identity checks. Their city/ward-month levels cannot be independently recomputed at this time without re-fitting; see correction C3.

Ward-day sensitivity values for those three non-selected fixed cases (fixed values recorded separately; selection unchanged):

| Alias | Exp | Fixed HGB candidate | Fixed deviance | Selected candidate | Selected deviance |
|---|---|---|---:|---|---:|
| alias_applied | C | `lr03_it500` | 1.742236 | `base` | 1.741862 |
| alias_withheld | B | `lr03_it500` | 1.813976 | `base` | 1.810854 |
| alias_withheld | D | `lr03_it500` | 1.769952 | `base` | 1.766690 |

---

## 5. Model reproducibility results

**PASS for model loading, parameter match, preprocessing, and metric reproduction. Partial gap for direct prediction-vector comparison because row-level validation predictions were not persisted.**

- **12/12** selected artifacts loaded successfully and matched configured SHA-256 hashes.
- Re-predicted all 12 models on the correct 2024 validation features for their experiment/alias scenario; predictions were finite, non-negative after clipping, and identical across repeated predictions (max determinism difference **0.0**).
- Clipped-negative-prediction counts match saved config and candidate rows for all 12 configurations (all **0** raw negative predictions).
- Hyperparameters and structure verified against saved config:
  - Poisson pipelines: `feature_names_in_` equals the ordered schema feature list; selected `alpha`, `max_iter=1000`, and `tol=1e-6` match config.
  - HGB models: exact learning rate, iterations, leaves, minimum leaf samples, L2 regularization; `loss="poisson"`, `early_stopping=False`, `random_state=42`, `n_features_in_` equals feature count (44/20/53), categorical indices match `day_of_week`/`month` positions (indices 8 and 9).
- **Poisson preprocessing is train-only:** independently recomputed history, OSM, and weather means/scales from usable 2020–2023 training rows; all saved scaler means and scales match train-only values with max difference **0.0**.
  - Combined train+validation means differ from the saved scaler means for history (up to `0.0744`) and weather (up to `0.1663` for standard features; `0.0196` for log1p features), confirming scalers were not fitted on train+validation.
  - OSM is static per ward and train/validation cover the same 198 wards, so the combined mean coincides with train mean within `8.9e-16`, as expected; the exact train-only match and static block confirm train-only fitting.
  - Calendar encoder categories reflect the training calendar.
- **Reproducibility metric comparison:** independently reproduced validation metrics match saved outputs with max difference **0.0** for all B/C/D selected rows at all four levels.
- **Row-level prediction-vector gap:** F2.3a did not save per-row validation prediction tables or prediction hashes. Therefore the requested direct comparison “reproduced predictions vs saved validation predictions” is **not available** (prediction-vector max absolute difference: **N/A**). Reproducibility was instead verified via deterministic re-prediction and exact reproduction of every saved metric table. F2.1 §6.9.8 expected saved prediction reproducibility; this should be corrected or explicitly waived.

---

## 6. Leakage and test-isolation review

**PASS** for source guards and test coverage; audit computations accessed only validation/train rows and never parsed real 2025 test targets. (See audit-process disclosure in §10.)

Verified controls:

1. **Two-pass loader:** `load_f2_train_validation` first reads only `date` and `split` metadata, validates split row counts/date bounds/day coverage, then uses `skiprows` to exclude `split == "test"` lines before reading target/features. `test_target_values_loaded` and `test_features_loaded` are `false` in metadata; loaded frame cannot contain `split=="test"` or dates `>= 2025-01-01`.
2. **Date/split guards:** `prepare_f2_modeling_frames` enforces exact F1 split labels/dates; `train_and_select_candidates` independently rejects train/validation rows outside their date bounds and any `"test"` split row. Training data validated to 281,754 rows (`2020-02-08`..`2023-12-31`), usable training 276,210 rows (`2020-03-07`..`2023-12-31`, 5,544 startup rows excluded), validation 72,468 rows (`2024-01-01`..`2024-12-31`). Zero missing feature values in usable train/validation.
3. **F1 A reference isolation:** `load_f1_validation_metrics_only` filters lines to validation split before parsing metric fields; independent audit parser found exactly 48 validation rows and never read test rows into its metric calculations.
4. **Test-target mutation protections:** F2.3a tests place a non-numeric sentinel in synthetic test target cells; a naive full-file `pd.to_numeric` fails, while the F2.3a loader succeeds because test lines are skipped before parsing. Mutating synthetic test targets to different values leaves loaded frames and selected candidates/predictions unchanged. Tests also verify poisoned/rejected test-period dates and `split == "test"` rows fail training/selection.
5. **Alias separation:** both scenarios evaluated independently with their own target and history features; validation targets differ on 603 rows (max diff 41); keys/scenarios are never substituted.
6. **No other-scenario target or future features:** schema feature lists exclude target names, other-scenario targets, alias/provisional flags, raw same-day weather source columns, and all F2 forbidden columns. Feature lists are exactly 11/44/20/53 for A/B/C/D. Weather feature definitions are prior-only (`t-1` or `t-7..t-1` rolling after `shift(1)`). All six F2 file headers exactly match `date, ward_no, target, <experiment features>, split`; no extra target columns.
7. **F1 base feature equality:** B/C/D validation base 11 features and targets match the saved F1 validation table for each scenario with max absolute difference **0.0**.
8. **No test predictions or test metrics in F2.3a:** metadata/summary confirm `test_evaluation_performed=false`, `test_targets_loaded=false`, `test_predictions_generated=false`; no 2025 predictions or test-target access performed by this audit.

---

## 7. Validation diagnostic coverage

F2.1 §6.8 requires a broad suite of validation diagnostics. F2.3a currently reports only aggregate metrics at the four levels, both alias scenarios, selected/fixed configs, and F1 comparison deltas. Coverage is **4 PASS / 12 MISSING** across the audit checklist sub-items.

| Required diagnostic / comparison | Status | Evidence / note |
|---|---|---|
| Per-ward performance | **MISSING** | No per-ward table, columns, or report section. |
| Zero-demand and positive-demand slices | **MISSING** | No zero-actual or positive-actual slice metrics. |
| High-demand ward-day (`actual >= 10`) performance | **MISSING** | No high-demand slice; below-10 slice also absent. |
| Alias wards 3 and 65 vs other wards | **MISSING** | No ward-3/65 vs other-ward analysis. |
| City-day and city-month performance | **PASS** | Aggregate city-day and city-month metrics exist for all selected/fixed configs in CSVs and report section 5.2. No city-day zero/positive/high-demand/diagnostic breakdown. |
| Day-of-week patterns | **MISSING** | No day-of-week diagnostic metrics. |
| Monthly/yearly patterns | **MISSING** | `city_month` aggregate metrics exist, but no monthly time-series/pattern analysis and no yearly metrics. |
| Residual and actual-count-bin analysis | **MISSING** | No residual summary and no errors-by-actual-count-bin table. |
| Validation sensitivity excluding only `2024-08-30` through `2024-09-02` | **MISSING** | No outage-date exclusion sensitivity output anywhere in F2.3a. |
| Alias-applied vs alias-withheld sensitivity | **PASS** | Both scenarios are evaluated and reported separately in all F2.3a outputs with independent selections. |
| Pre-specified comparison A vs B | **PASS** | Explicit deltas versus A exist at all four levels for all experiments/scenarios/models in `phase_f2_experiment_comparison.csv`; slice-based direction checks are unavailable because slices are missing. |
| Pre-specified comparison A vs C | **PASS** | Same as above. |
| Pre-specified comparison B vs D | **MISSING** | No explicit B-vs-D contrast; absolute metrics allow derivation, but the pre-specified ablation is not reported as a contrast. |
| Pre-specified comparison C vs D | **MISSING** | No explicit C-vs-D contrast. |
| Pre-specified comparison B vs C | **MISSING** | No explicit B-vs-C contrast. |
| Additional F2.1 diagnostics: city-day zero/positive and high-demand `>= train p95`; monthly city-wide series; city-zero-day analysis; direction checks across high-demand/zero slices | **MISSING** | None of these slice/series diagnostics are present; only aggregate city-day/city-month metrics exist. |

Report completeness observation: the report does correctly distinguish validation evidence from future test evidence and does not claim 2025 test performance. It highlights C improvements versus A. It does not explicitly note that D Poisson under `alias_withheld` also improves ward-day deviance versus A by about 0.30%; the comparison CSV contains that result. This is an omission in narrative completeness, not a numerical error.

---

## 8. Artifact-integrity results

**PASS.**

- **F1 artifacts:** 13/13 files present with exact expected SHA-256 hashes; no F1 file modified. `selected_configs.json` and `training_metadata.json` F1 input hashes match the expected set; A's artifact references match saved F1 model files.
- **F2.2 feature/metadata artifacts:** exactly 8 direct files under `models/f2/`; 8/8 SHA-256 hashes match expected and recorded values:
  - `features_alias_applied_B.csv.gz`: `5334a4db...08d`
  - `features_alias_applied_C.csv.gz`: `cbe86e64...aab`
  - `features_alias_applied_D.csv.gz`: `d323baa1...c15`
  - `features_alias_withheld_B.csv.gz`: `e6893431...441`
  - `features_alias_withheld_C.csv.gz`: `219b54b6...8a5`
  - `features_alias_withheld_D.csv.gz`: `add2d7fe...c75`
  - `feature_schema.json`: `e274379e...d54`
  - `feature_build_summary.json`: `60605191...ba7`
- **Feature schema hash:** matches `selected_configs.json`, `training_metadata.json`, and current `models/f2/feature_schema.json`.
- **Selected model artifacts:** exactly the expected 12 files, all load successfully, all hashes match `selected_configs.json`; `model_selection_summary.json` selected IDs/params/artifact references match `selected_configs.json`.
- **Freeze metadata:** freeze timestamp consistent across config/metadata/summary/report; version, seed, split bounds/row ranges, schema/data hashes, preprocessing, selected params, and per-level validation metrics are present. No discrepancies.
- **Post-audit integrity:** all 20 F2.3a output files (3 JSON, 12 artifacts, 4 CSVs, selection report) remained byte-identical after audit scripts and pytest (hash snapshot verified).
- Key F2.3a output hashes before this audit report was added:
  - `selected_configs.json`: `b393c676...`
  - `training_metadata.json`: `004e3a9b...`
  - `model_selection_summary.json`: `f9d187ed...`
  - `phase_f2_candidate_validation_metrics.csv`: `cf3d7d0e...`
  - `phase_f2_selected_model_metrics.csv`: `c6a2ed65...`
  - `phase_f2_fixed_config_sensitivity.csv`: `b9bb345c...`
  - `phase_f2_experiment_comparison.csv`: `05719452...`
  - `phase_f2_model_selection_report.md`: `5c61cc59...`

---

## 9. Test-suite result

**PASS.**

Command run unchanged:

```text
.venv/bin/python -m pytest -q
```

Actual output:

```text
........................................................................ [100%]
72 passed in 56.33s
```

This comprises the 15 new F2.3a tests plus 57 pre-existing F1/F2.2/pre-F1 tests. No tests or source code were modified to make them pass.

---

## 10. Discrepancies and limitations

1. **Missing required F2.1 validation diagnostics and comparisons (major completeness gap, not a selection error):** 12 of 16 audited diagnostic/comparison sub-items are missing, including all slice/per-ward/residual/day-of-week/yearly/outage-sensitivity analyses and explicit B-vs-D, C-vs-D, and B-vs-C contrasts. See §7.
2. **No saved row-level validation predictions:** direct prediction-vector comparison was not possible; saved metric tables reproduced exactly instead. F2.1 §6.9.8 expects reproducible saved predictions. See correction C3.
3. **Fixed-sensitivity verification scope:** 9/12 fixed configurations were independently reproduced at all levels; 3/12 non-selected HGB fixed configurations only have saved candidate ward-day metrics and fixed CSV rows, and no saved artifacts/predictions, so their city/ward-month values could only be checked for internal consistency without prohibited retraining.
4. **Report narrative omission (minor):** report does not mention that D Poisson under `alias_withheld` also reduces ward-day deviance versus A (`-0.30%`); comparison CSV includes it. No false metric statement was found.
5. **F1 A rounding difference (non-material):** maximum `2.91e-11` difference on `pred_sum` for `ward_month` due to saved F1 precision; within tolerance, not a discrepancy.
6. **Known/inherited caveats:** selection used one validation year and one selection metric; HGB retains systematic negative aggregate bias in several combinations; Poisson C has slight positive bias; OSM is a static 2026 snapshot used retrospectively; weather features are prior-only representative-station values, not real-time forecasts. These are documented as limitations and do not invalidate the selection procedure. No 2025 test evidence exists for F2.3a.
7. **Audit-process disclosure:** a preliminary shell preview (`sed -n '1,30p' reports/forecasting/metrics_overall.csv`) displayed the header, 24 validation rows, and the first 3 aggregate 2025 test metric rows before the audit script was run. Those test rows were not used in any verification, calculation, table, or decision in this report; all verification reads of `metrics_overall.csv` parsed validation rows only, and no 2025 test targets or feature values from the feature datasets were accessed. No test predictions were generated.
8. **Outstanding repository state:** F2.3a work remains uncommitted/untracked on `feature/daily-forecasting`; this audit did not stage, commit, or push anything.

---

## 11. Specified corrections and explicit decision

### Specified corrections required before F2.3b

The following corrections must be completed and verified using **validation data only**, without changing the frozen selected configurations and without accessing 2025 test targets:

- **C1. Produce missing validation diagnostics:** add the required per-ward performance; zero/positive-demand slices; high-demand ward-day `>= 10` and below-10 slices; alias wards 3 and 65 versus other wards; city-day zero/positive and high-demand `>= train p95`; day-of-week and yearly metrics; monthly city-wide series; city-zero-day analysis; residual summary; errors by actual-count bin; and validation sensitivity excluding only `2024-08-30` through `2024-09-02`. Cover A–D (A from saved F1 reference), both alias scenarios, both model families, and both selected and fixed configurations where applicable.
- **C2. Produce explicit pre-specified comparison tables/narrative:** A vs B, A vs C, B vs D, C vs D, and B vs C, including both scenarios, both model families, ward-day/city-day/city-month/ward-month levels, and direction checks across high-demand/zero slices where available. Preserve the frozen selections and report degradation as well as improvement.
- **C3. Save row-level validation predictions (or equivalent reproducible prediction artifacts) for the frozen selected models**, and either save validation predictions/artifacts for the three non-selected fixed-config HGB combinations or record an approved scope waiver, so prediction-vector reproducibility and all-level fixed sensitivity can be independently audited.
- **C4. Update the F2.3a report** to include the missing diagnostics/comparisons and explicitly note D/`alias_withheld` Poisson's validation deviance improvement versus A; keep the validation-versus-test distinction explicit and do not add 2025 test results in this phase.
- **C5. Re-run the full test suite** after corrections, including checks that no test-target access occurs and that F1/F2.2 hashes remain unchanged.

### Explicit decision

**SAFE AFTER SPECIFIED CORRECTIONS.**

The frozen F2.3a selections, metrics, artifacts, leakage controls, and integrity are independently validated and should not be reselected or modified. F2.3b is **not** authorized until corrections C1–C5 are completed and reviewed. This audit did not perform any corrections and did not begin F2.3b.

---

*End of independent read-only audit report.*
