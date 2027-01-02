# Independent Audit — Phase F2.3b Final Test Evaluation

**Audit date:** 2027-01-02  
**Repository:** `/home/akio/capstone/Civic_Intelligence_Capstone`  
**Object under audit:** the completed Phase F2.3b evaluation on the `2025-01-01`..`2025-06-19` test period, its frozen predictions/metrics/comparisons/diagnostics, its report, and its new tests  
**Audit decision:** **PASS WITH CONDITIONS** (see Section 12)

---

## 1. Audit scope

This was a read-only, independent audit of the already-produced Phase F2.3b test evaluation. The audit:

- verified Git state and the provenance of the current HEAD commit without changing Git state;
- independently checked source test data, split labels, alias differences, and target totals;
- verified frozen configurations, model-selection provenance, protected artifacts, and prediction-file integrity;
- independently recomputed all metrics, comparisons, diagnostics, and validation-vs-test tables from the saved prediction files and frozen validation inputs;
- reviewed the scientific and narrative claims in `reports/forecasting/phase_f2_test_evaluation_report.md`;
- ran the full test suite and inspected `tests/test_f2_test_evaluation.py`;
- recorded discrepancies and limitations.

The audit did **not** retrain models, tune on 2025 data, modify frozen configurations, regenerate predictions or metrics, run `src/evaluate_f2_test.py`, modify existing reports/tests/artifacts, or perform any Git write operation. All independent checks were run with bytecode/cache writing disabled to avoid generated artifacts. The only file created by this audit is this report.

---

## 2. Git investigation

### 2.1 Current state (read-only inspection)

- Branch: `feature/daily-forecasting`
- HEAD: `7d4fdbb19b9c2d024c6effa1f1afaf8cbd547b14`
- `origin/feature/daily-forecasting` also points at `7d4fdbb`
- `main` and `feature/weekly-forecasting` remain at `77672bf`
- Commit metadata:
  - author/committer: `HarshK213 <hkushwaha21305@gmail.com>`
  - commit timestamp: `2027-01-01T14:35:40+05:30`
  - subject: `Refactor code structure for improved readability and maintainability`
- Reflog shows `7d4fdbb` was created directly on `feature/daily-forecasting` after `6e5574e` (`feat: add leakage-safe F2 spatial and weather features`).
- Working-tree status at audit start:
  - `M reports/forecasting/phase_f2_test_evaluation_report.md`
  - `?? tests/test_f2_test_evaluation.py`
  - no staged changes (`git diff --cached` empty)

### 2.2 What is and is not in `7d4fdbb`

`7d4fdbb` changes 99 files and includes the F2.3b test predictions, manifests, metrics/comparisons/diagnostics, `src/evaluate_f2_test.py`, F2.3a validation predictions/manifests/selected models, and other F1/F2 artifacts. It also commits a **pre-correction** version of `reports/forecasting/phase_f2_test_evaluation_report.md` (for example, the committed copy contains the old `2026-01-01` date and old validation date bounds). It does **not** contain `tests/test_f2_test_evaluation.py`.

The current working-tree report differs from HEAD by 14 insertions and 14 deletions. Those unstaged edits correct the evaluation date, validation period (`2024-01-01`..`2024-12-31`, 366 days), demand-slice table values/ranges, and related narrative wording. The audit did not make or revert these edits.

### 2.3 Explanation of the “no commit” discrepancy

The stored evaluation manifest records:

- `started_at_utc`: `2027-01-01T08:51:35+00:00`
- `created_at_utc`: `2027-01-01T08:51:47+00:00`
- `runtime_seconds`: `11.905`
- `head_commit`: `6e5574e746e74509f63cede151a9a02b88b88f25`
- `branch`: `feature/daily-forecasting`

The manifest therefore shows that the evaluation ran while HEAD was `6e5574e`. Commit `7d4fdbb` was created about 14 minutes later at `2027-01-01T14:35:40+05:30` and committed the generated outputs and evaluation script. This is consistent with a user/tooling commit made **after** the evaluation run, not a commit made by the earlier evaluation process. Thus the earlier statement that no commit was run can be true for the evaluation session/at evaluation time while current HEAD already contains the F2.3b outputs. The audit made no Git changes and cannot attribute the post-evaluation commit beyond the observable chronology.

### 2.4 Protected-file snapshot

The pre-F2.3b external snapshot `/tmp/opencode/f2_3b_pre_snapshot.json` contains 205 files. All 205 paths still exist and their SHA-256 hashes are byte-identical to the snapshot. No pre-existing file was modified during or after evaluation, and the audit generated no new repository artifact other than this audit report. The `.pytest_cache` directory and existing Python bytecode caches are ignored by Git and were not used for writing during the audit.

---

## 3. Test data integrity

Independent checks were performed directly from the source feature files (`models/baseline/features_alias_{applied,withheld}.csv.gz` and `models/f2/features_alias_{applied,withheld}_{B,C,D}.csv.gz`), not only from the evaluation manifest.

- Full source files contain 387,882 rows each: 281,754 train, 72,468 validation, 33,660 test.
- Split labels agree with the frozen date bounds everywhere; there are no rows outside defined splits.
- Test panel for every scenario and experiment A–D:
  - 33,660 rows; 170 dates (`2025-01-01`..`2025-06-19`); wards `1..198`.
  - Every date has all 198 wards; every ward has all 170 dates.
  - Unique `(date, ward_no)` keys; no duplicates; no missing or non-finite features/targets; no negative or non-integer targets.
  - Test targets/keys are identical across experiments A–D within each scenario.

| Test-target statistic | `alias_applied` | `alias_withheld` |
|---|---:|---:|
| Rows | 33,660 | 33,660 |
| Total actuals | 126,972 | 124,503 |
| Mean ward-day actual | 3.7721925 | 3.6988414 |
| Zero / positive ward-days | 5,997 / 27,663 | 6,310 / 27,350 |
| `actual >= 10` / `< 10` | 3,210 / 30,450 | 3,093 / 30,567 |
| Maximum ward-day actual | 93 | 93 |
| City-day minimum / maximum | 346 (`2025-01-26`) / 1,529 (`2025-05-19`) | 345 (`2025-01-26`) / 1,512 (`2025-05-19`) |
| Zero city-days | 0 | 0 |
| City-days `>=` train p95 | 160 | 160 |
| Train-only city-day p95, independently recomputed | 455.7999999999997 | 448.0 |

The train-only p95 thresholds were recomputed from the training split only and match the frozen validation manifest and test diagnostics exactly.

**Alias differences:** 313 rows differ, all in wards 3 and 65; total difference is 2,469. `alias_applied >= alias_withheld` on every row; withheld alias-ward targets are all zero; other wards are identical; applied alias-ward total is 2,469. No alias leakage into non-alias wards was observed.

No 2024 outage date (`2024-08-30`..`2024-09-02`) falls inside the 2025 test period.

---

## 4. Frozen model/configuration verification

- `models/f2/selection/selected_configs.json` hash: `b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3`.
- `feature_schema.json` hash: `e274379ed466ed950d99e340a49bd2658cb00cd26657f6d14ea32daa2da9ed54`.
- Frozen split bounds match train `2020-02-08`..`2023-12-31`, validation `2024-01-01`..`2024-12-31`, test `2025-01-01`..`2025-06-19`.
- Feature counts match the report: A = 11, B = 44, C = 20, D = 53.
- All 16 scenario × experiment × model-family combinations map to the selected configuration IDs and artifact paths/hashes in `selected_configs.json` and the test manifest; experiment A maps to saved F1 artifacts, B/C/D to frozen F2.3a selected models.
- All 65 protected paths recorded in `protected_artifact_verification.verified_hashes` still match their recorded SHA-256 hashes. This includes the 15 validation prediction files, validation manifest/`SHA256SUMS`, F1/F2.2 artifacts, previous reports, and the 12 selected F2.3a model artifacts.
- The validation prediction directory contains exactly the 15 expected prediction files plus `manifest.json` and `SHA256SUMS`; every `SHA256SUMS` entry matches, and the directory has not been overwritten or merged into the test directory.
- No model refitting, tuning, recalibration, or configuration revision is evidenced; the audit itself loaded only saved predictions for recomputation.

---

## 5. Prediction integrity

- `models/f2/selection/test_predictions/` contains exactly 18 files: the 16 expected `test_{experiment}_{scenario}_{family}.csv.gz` files, `manifest.json`, and `SHA256SUMS`.
- All 16 SHA-256 hashes match both `manifest.json` and `SHA256SUMS`.
- File hashes:
  - `SHA256SUMS`: `adf8324fb483c4021495e5658b1c6b74d8ea002b181640e5cc8abfd712359c58`
  - `manifest.json` / report manifest copy: `8abd9a351f1147628080dd8534e19970c0025e1781e7562be06d7ab3c509b815`
  - report copy and prediction-directory manifest are byte-identical.
- Every prediction file has the expected columns in order:
  `date, ward_no, alias_scenario, experiment, model_family, config_type, configuration_id, actual, prediction`.
- Every file has 33,660 rows, is sorted by `(date, ward_no)`, has unique keys, covers the full test panel, has the expected constant scenario/experiment/family/config metadata, and matches the source actuals for its scenario.
- All predictions are finite and non-negative. All 16 files have strictly positive saved predictions (minimum ranges from `0.0036` to `0.3264`) and zero saved zero-count predictions, so the recorded `n_raw_predictions_clipped = 0` is consistent with the saved predictions; no evidence of clipping-induced distortion was found.
- Deterministic gzip reproduction succeeded: re-serializing each saved table with empty embedded filename and `mtime=0` reproduces the recorded SHA-256 for all 16 files.
- Experiment A reproduces saved F1 test predictions:
  - maximum absolute prediction difference: `1.2434497875801753e-14`
  - maximum absolute actual difference: `0.0`
  - maximum metric difference: `2.9103830456733704e-11`
  These match the manifest's recorded reproduction checks.

---

## 6. Independent metric calculations

All 64 metric rows (4 aggregation levels × 16 combinations) were recomputed from the 16 saved prediction files using the frozen metric definitions (MAE, RMSE, WAPE, Poisson deviance, bias mean/total/percent, actual/prediction sums, unit counts). No saved metrics were used as inputs to the recomputation.

- Recomputed rows: 64.
- Maximum absolute difference against `reports/forecasting/phase_f2_test_metrics.csv`: `2.55e-11` (on `bias_total`, floating-point summation order); `n_units`, `actual_sum`, `pred_sum`, means, MAE, RMSE, WAPE, Poisson deviance, and bias mean matched at `0.0`.
- Independent values confirm the report's key ward-day results, for example:
  - `alias_applied`, ward-day: B Poisson MAE 1.780454 / PD 1.861582 / bias −18.707%; D Poisson MAE 1.778310 / PD 1.858486 / bias −18.798%; A Poisson MAE 1.852772 / PD 1.727584 / bias +0.852%; C Poisson MAE 1.852531 / PD 1.726516 / bias +0.811%.
  - `alias_withheld`, ward-day: B Poisson MAE 1.752086 / PD 1.806848 / bias −15.495%; D Poisson MAE 1.750026 / PD 1.804107 / bias −15.580%; A Poisson MAE 1.832489 / PD 1.719891 / bias +0.883%; C Poisson MAE 1.832103 / PD 1.718801 / bias +0.830%.
  - City-day: A/C Poisson MAE 81.45–83.38 and PD 15.34–15.82; B/D Poisson MAE 128.14–150.43 and PD 34.43–45.71; B/D HGB MAE 193.33–197.10 and PD 79.13–79.47.
- Validation-vs-test outputs were independently checked from the frozen validation predictions and validation metrics:
  - 64 metric rows, 80 ranking rows, 3,168 per-ward comparison rows, and 128 slice-comparison rows all reproduced (7,586 checks, 0 errors).
  - All 16 combinations have higher test ward-day MAE than validation (`+0.205` to `+0.301`), and lower test ward-day WAPE.
  - `best_changed=True` occurs in 39 of 80 ranking rows, matching the report.
- Primary report-level quantitative conclusions (trade-offs, underprediction, ranking instability, high-demand errors) are supported by the independent recomputations.

---

## 7. Comparison verification

All 288 rows of `reports/forecasting/phase_f2_test_comparisons.csv` (6 comparisons × 2 scenarios × 2 families × 12 contexts) were recomputed independently from the saved predictions, including the `>=10` ward-day slices and the scenario-specific train-p95 city-day slices (455.7999999999997 applied; 448.0 withheld).

- Comparison ordering and definitions match: `experiment_2 - experiment_1`, config type `selected`, correct selected configuration IDs for each side.
- All base metrics, deltas, relative deltas, `delta_bias_total_pct_of_actual`, improve/worsen booleans, direction labels, absolute-bias flags, trade-off summaries, and cross-scenario/model consistency labels were checked.
- Result: **0 field errors, 0 flag errors, 0 consistency errors; maximum absolute difference 0.0** across all checked numeric columns.
- Key verified comparisons:
  - `A_vs_B` / `A_vs_D` Poisson ward-day: MAE improves (about −3.9% to −4.5%) while Poisson deviance worsens (+4.9% to +7.8%); city-day MAE worsens roughly +57% to +81%.
  - HGB B/D ward-day MAE worsens about +2.1% to +2.3%, not the `+2.7%` upper bound stated in the executive summary.
  - `A_vs_C` Poisson ward-day changes are near zero (≤0.03% MAE; PD about −0.06%); C city-day overall PD changes about −1.1%.
  - `B_vs_D` and `A_vs_C` Poisson-deviance consistency is not uniformly “mixed” at every primary aggregation level (see Section 11).

---

## 8. Diagnostic verification

Independent recomputation from the 16 saved prediction files checked 8,364 diagnostic assertions with **0 errors**, covering all diagnostic and validation-vs-test tables:

| Diagnostic output | Rows | Result |
|---|---:|---|
| `phase_f2_test_per_ward.csv` | 3,168 | All 16 × 198 ward metrics match |
| `phase_f2_test_demand_slices.csv` | 64 | Negative/positive/`>=10`/`<10` slices match |
| `phase_f2_test_alias_ward_slices.csv` | 64 | Ward 3, ward 65, alias-3/65, other wards match |
| `phase_f2_test_city_day_slices.csv` | 64 | Zero, positive, `>=p95`, `<p95` slices match |
| `phase_f2_test_calendar_patterns.csv` | 224 | Day-of-week, month, year aggregates match |
| `phase_f2_test_monthly_city_series.csv` | 96 | Monthly totals/bias/error metrics match |
| `phase_f2_test_city_zero_days.csv` | 16 | Zero city-days = 0; NaN policy fields correct |
| `phase_f2_test_residual_summary.csv` | 16 | Residual summary/quantiles/percentages match |
| `phase_f2_test_actual_count_bins.csv` | 96 | All actual-count bins match |
| `phase_f2_test_worst_wards.csv` | 160 | Top-10 ward ranking and values match |
| `phase_f2_test_worst_city_dates.csv` | 160 | Top-10 city dates and totals match |
| `phase_f2_test_worst_ward_days.csv` | 160 | Top-10 ward-days and errors match |
| `phase_f2_test_vs_validation_metrics.csv` | 64 | All validation/test/delta values match |
| `phase_f2_test_vs_validation_ranking.csv` | 80 | Values, ranks, best experiment, changes match |
| `phase_f2_test_vs_validation_per_ward.csv` | 3,168 | All validation/test/delta ward rows match |
| `phase_f2_test_vs_validation_slices.csv` | 128 | All split-demanded slice comparisons match |

Additional independently verified diagnostics:

- Ward 25 is the worst-MAE ward for all 16 test combinations (A Poisson applied MAE 8.92, WAPE 0.485, bias +33.0%; B/D Poisson ~6.0).
- Worst test city day for every experiment/family/scenario is `2025-05-19` (actual 1,529 applied / 1,512 withheld; A Poisson prediction ~968).
- 968 `16+` ward-days contain 20,445 actuals (16.1% of applied total); average MAE in that bin is 8.72.
- Zero-demand ward-days: 5,997 applied / 6,310 withheld; WAPE and bias percent are correctly NaN when actual sum is zero.
- `phase_f2_test_city_zero_days.csv` correctly records 0 zero-city days and complete 170-date inclusion.

---

## 9. Scientific interpretation review

### 9.1 Claims supported by independent evidence

- **No frozen model uniformly improves on experiment A.** Poisson B/D lower ward-day MAE/RMSE/WAPE modestly but worsen ward-day Poisson deviance, aggregate bias, and city-level errors; HGB B/D degrade ward-day error and calibration; C is near-neutral for Poisson and inconsistent/worse for HGB at city level.
- **High-demand underprediction is real and concentrated in HGB/B/D models.** For applied `actual >= 10` ward-days, D HGB bias is about −41.4%, A HGB about −35.1%, and B/D Poisson about −28.5%, while A Poisson is about −8.1%.
- **Calibration/aggregation matters.** A/C Poisson are near-unbiased and strong at city-day level; B/D models shift to large negative bias and worse city-day errors. The conclusion is properly framed as descriptive and metric-dependent.
- **Alias handling is separable and faithful.** Applied alias wards 3/65 have substantial real demand/error; withheld alias wards have zero actuals with near-zero HGB predictions and small positive Poisson predictions; no alias leakage into other wards was found.
- **Validation-to-test persistence is limited.** All 16 combinations worsen in absolute ward-day MAE and lower WAPE on higher-demand test data; per-ward MAE worsens for 153–164 of 198 wards; rankings change in 39/80 rows; city-day and slice shifts are documented.
- **Caveats are appropriate:** single 2026 OSM snapshot, single representative weather series, lagged historical weather rather than forecasts, provisional alias wards, one city/period, no causal/significance claims.

### 9.2 Narrative discrepancies found

These are reporting/narrative issues; the underlying numerical artifacts and independent recomputations are internally consistent.

1. **Validation “dominant error hotspot” claim (Section 8, “Spatial validation-to-test changes”):** The report says “Ward 25 remains the dominant error hotspot in both periods.” In the frozen validation per-ward table (selected configurations), the worst ward is ward 129 for 12/16 combinations, ward 150 for 2/16, and ward 85 for 2/16; ward 25 is rank 4 or 5 in validation (for applied A Poisson, validation MAE is 4.99 vs 5.87 for ward 129). Ward 25 is indeed the worst test ward for all 16 combinations. The validation claim should be corrected.
2. **High-demand city-day PD percentages (Section 9, “C vs A”):** The report says “On high-demand city days (`>= train p95`), C Poisson shows a small PD improvement (~−1.1%) whereas C HGB degrades strongly (+32.9%/+37.7%).” Independent slice values for `A_vs_C` on `city_day_high_demand_ge_train_p95` are C Poisson −0.79% in both scenarios and C HGB +34.69% (applied) / +39.21% (withheld). The quoted −1.1% / +32.9% / +37.7% are the **overall city-day** values (`city_day_all`), not the high-demand slice. Either the context or the numbers should be corrected.
3. **HGB B/D ward-day MAE range (Executive summary):** The report states HGB B/D worsen ward-day MAE by “+2.1% to +2.7%”. Independent values for A_vs_B and A_vs_D are +2.148%, +2.339%, +2.313%, and +2.338% (about +2.1% to +2.3%). The +2.7% figure corresponds to `C_vs_D` HGB (+2.66% applied), not B/D versus A.
4. **Consistency-label simplification (Section 5.3):** The statement that `A_vs_C` and `B_vs_D` are “mixed at primary levels” is imprecise: `A_vs_C` Poisson-deviance is `consistent_degradation` at `ward_month_all`, and `B_vs_D` Poisson-deviance is `consistent_improvement` at `city_month_all` and `ward_month_all` (while ward-day/city-day are mixed). This does not overturn the substantive conclusion that effects are small/mixed, but the qualification should be accurate.

No discrepancy was found in the stored metrics, predictions, comparisons, diagnostic tables, manifest hashes, or protected artifacts.

---

## 10. Test results

**Command executed (with environment controls to prevent generated bytecode/pytest-cache writes):**

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_ADDOPTS='-p no:cacheprovider' .venv/bin/python -m pytest -q
```

**Actual result:** `91 passed in 102.11s (0:01:42)`.

Inspection of `tests/test_f2_test_evaluation.py` (1,590 lines; 13 test functions, with `test_metrics` a fixture):

- Checks data-validation failure modes and valid test panels.
- Checks alias target-difference validation and failure modes.
- Checks frozen inputs/protected hashes and 65 protected artifacts.
- Checks deterministic prediction files, manifest, `SHA256SUMS`, gzip metadata, and alias-scenario separation.
- Checks experiment A reproduction against saved F1 predictions/metrics.
- Recomputes all four aggregation levels against saved test metrics.
- Checks all 288 comparisons for arithmetic, flags, trade-offs, and consistency labels.
- Checks per-ward, worst-case, demand/city/zero-day, residual, calendar, monthly, and actual-count-bin diagnostics.
- Checks validation-vs-test metric/ranking/per-ward/slice outputs and protected validation directory.
- Checks the report contains required sections and caveat strings.

**Test coverage gap:** The report test verifies section presence and selected keywords, but does not recompute or assert the specific narrative numbers that fail above (validation hotspot, high-demand city-slice percentages, executive-summary MAE range). The tests therefore pass while those report text discrepancies remain.

---

## 11. Discrepancies and limitations

### 11.1 Audit discrepancies

1. **Narrative errors in the evaluation report** (Section 9.2): validation hotspot statement, high-demand city-day PD percentages/context, HGB B/D MAE range, and one consistency-label simplification. These are minor to moderate reporting errors, not artifact corruption or numerical failure.
2. **Uncommitted report corrections and tests:** Current HEAD `7d4fdbb` contains a stale pre-correction report, while the corrected report is unstaged and `tests/test_f2_test_evaluation.py` is untracked. The working tree passes all tests; a clean checkout of HEAD would not include the tests or the report corrections.
3. **Git chronology discrepancy:** The manifest records evaluation at HEAD `6e5574e`; HEAD is now `7d4fdbb`, created ~14 minutes after the recorded evaluation finish time and containing the evaluation outputs. This is explained in Section 2.3 and does not indicate the audit changed Git state.
4. **Test suite gap:** `tests/test_f2_test_evaluation.py` does not catch the report narrative discrepancies listed above.
5. **Clipping claim scope:** Saved predictions are strictly positive and consistent with `n_raw_predictions_clipped=0`; the audit did not re-run model inference, so it verifies consistency of saved outputs and manifest rather than independently regenerating raw unclipped model outputs.

### 11.2 Evaluation limitations (acknowledged in report)

- Frozen one-time test evaluation; test results must not be used to retune F2 configurations in this phase.
- OSM features are a static 2026 snapshot, not time-matched 2025 data.
- Weather is one representative series with historical lagged features, not forecast weather.
- Wards 3 and 65 are provisional aliases; alias scenarios are distinct.
- One city/period only; test has 170 days, including only 19 June days and zero zero-city days.
- Metrics are descriptive point estimates without uncertainty intervals or significance tests.

---

## 12. Final decision

**PASS WITH CONDITIONS**

**Basis for pass:** The frozen/config integrity, test data integrity, prediction-file determinism/hashes, independent metric and comparison recomputation, diagnostic reproduction, validation-vs-test reproduction, protected-artifact checks, and full test run all pass. The saved evaluation artifacts are internally consistent and independently reproducible, and the core scientific conclusions are supported by the data.

**Conditions before the repository state is considered final:**

1. Correct the report narrative discrepancies in Section 9.2:
   - replace or qualify the validation “Ward 25 remains the dominant error hotspot in both periods” statement (validation worst is ward 129 in 12/16 combinations);
   - correct the high-demand city-day `A_vs_C` PD percentages/context in Section 9 (use high-demand slice values: C Poisson −0.79%, C HGB +34.69%/+39.21%; or explicitly label the existing figures as overall city-day);
   - change the HGB B/D ward-day MAE worsening range from `+2.1% to +2.7%` to about `+2.1% to +2.3%` (or state accurately which comparison yields +2.7%);
   - qualify the `A_vs_C`/`B_vs_D` consistency statement to match the stored per-context labels.
2. Integrate the corrected report and `tests/test_f2_test_evaluation.py` into version control after review (the current HEAD report is stale and the test file is untracked), without modifying any frozen F1/F2.2/F2.3a configuration, prediction, metric, or protected artifact.
3. Optionally extend the report tests to assert the narrative/context numbers that failed this audit, or generate such summary values from the saved tables.

The audit itself did not perform these corrective or Git actions. The audit made **no** change to any existing file or Git state and created only this independent audit report.
