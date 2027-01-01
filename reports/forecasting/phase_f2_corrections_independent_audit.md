# Phase F2.3a Corrections Independent Audit (C1–C5)

**Audit date:** 2027-01-01  
**Project:** `/home/akio/capstone/Civic_Intelligence_Capstone`  
**Branch / HEAD:** `feature/daily-forecasting` / `6e5574e746e74509f63cede151a9a02b88b88f25`  
**Auditor role:** Independent read-only reviewer  
**Sole output created by this audit:** `reports/forecasting/phase_f2_corrections_independent_audit.md`

---

## 1. Decision

**Decision: PASS WITH CONDITIONS — safe to proceed to F2.3b after the documentation-only C4 report corrections listed in §10.**

C1, C2, C3, and C5 are independently verified with no artifact, calculation, or test blockers. All frozen selections, F1 artifacts, F2.2 artifacts, selected models, and original candidate metrics remain unchanged. The only findings requiring attention are three minor descriptive inaccuracies/overgeneralizations in the updated F2.3a report (`reports/forecasting/phase_f2_model_selection_report.md`) under C4; they do not affect any frozen model, selection, prediction artifact, diagnostic table, comparison table, or test result. The report should be corrected before proceeding. No model retraining, reselection, prediction regeneration, or artifact changes are required or permitted.

---

## 2. Scope, restrictions, and method

This audit independently checked completed corrections C1–C5 from the prior audit decision (`SAFE AFTER SPECIFIED CORRECTIONS`). It did not start F2.3b, retrain or reselect frozen models, modify any source/model/dataset/report/config/test file, stage/commit/push, or change branches. Only `.venv/bin/python` was used for calculations and tests.

- No 2025 test target, feature, prediction, or metric was accessed, parsed, loaded into an analysis frame, calculated, or displayed by the audit calculations. Audit calculations used only saved 2024 validation prediction files (`models/f2/selection/validation_predictions/*.csv.gz`), frozen 2024 validation metric tables, frozen `selected_configs.json`, the prediction manifest, correction outputs, and existing reports.
- The independent audit did not load the F1/F2 raw feature files directly. Running the repository test suite did exercise the repository's two-pass validation-only loader, which skips 2025 test lines before target/feature parsing as asserted by the tests and manifest.
- The audit did inspect correction pipeline/test code and existing reports. The implementer's corrections report was treated as claims to verify, not as proof.
- Protected-state rechecks were performed after the full test run to confirm no source/artifact changes occurred during testing.

---

## 3. Repository state and protected hashes

**PASS.**

- Branch is `feature/daily-forecasting`; HEAD is `6e5574e746e74509f63cede151a9a02b88b88f25`.
- Before this audit report was created, `git status --porcelain=v1` showed 24 untracked entries and no staged entries; no commit/push was performed. After this report is created there will be one additional untracked file (this audit report) and no other change from the audit.
- Baseline snapshot `/tmp/opencode/f2_3a_before_corrections_hashes.json` contains 41 files. Recheck after correction work and after the test run:
  - 40 of 41 files are byte-identical to baseline.
  - 0 files are missing.
  - The only changed baseline file is `reports/forecasting/phase_f2_model_selection_report.md` (`5c61cc59e8cb0078f360ae111431ceb3111dfb4878ec6c5721c7ee2bb61dec35` → `7738dc2d263fe6d20d4ee89f919ff8a3ad36c927c7a2cf5a904e007cdf56f4f4`), which was intentionally updated by C4.
- Frozen selection/config hash:
  - `models/f2/selection/selected_configs.json`: `b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3` (matches baseline and manifest).
- Original candidate metrics hash:
  - `reports/forecasting/phase_f2_candidate_validation_metrics.csv`: `cf3d7d0e5db5fc3ae56384f813807b9e3190b97e070341e7b65d82478485ec6f` (matches baseline and manifest).
- Manifest copies are byte-identical (SHA-256 `d71480486330a0df2dd2fd7bac705237ccf159590d1ddc61dfa4ee25c0a9efb6`):
  - `reports/forecasting/phase_f2_validation_prediction_manifest.json`
  - `models/f2/selection/validation_predictions/manifest.json`
- `SHA256SUMS` SHA-256 is `28f9f3cedc32752e451fe67f41c0aaf188d95972a3d629c5972299e1d315e219`; its 15 entries match the 15 `.csv.gz` hashes in the manifest and on disk.
- 13 F1 artifact hashes, 8 F2.2 feature/metadata hashes, and 12 selected-model artifact hashes all match frozen/recorded values; no hash mismatch, missing file, or extra prediction file was found.
- No repository-source `.pyc` or `__pycache__` files were found outside `.venv`. `.pytest_cache` is pre-existing and was refreshed by the test run; it is not a source/model/data/report/config/test artifact.

---

## 4. C1 — Validation diagnostics

**PASS.**

All ten required diagnostic CSV tables exist with the expected columns, condition coverage, and row counts:

| Table | Shape / rows | Conditions (scenario × experiment/family/config) |
| --- | ---: | --- |
| `phase_f2_validation_per_ward.csv` | 5,544 × 20 | 28 × 198 wards |
| `phase_f2_validation_demand_slices.csv` | 112 × 22 | 28 × 4 slices |
| `phase_f2_validation_alias_ward_slices.csv` | 112 × 20 | 28 × 4 ward groups |
| `phase_f2_validation_city_day_slices.csv` | 112 × 21 | 28 × 4 slices |
| `phase_f2_validation_calendar_patterns.csv` | 560 × 21 | 28 × (7 + 12 + 1) |
| `phase_f2_validation_monthly_city_series.csv` | 336 × 16 | 28 × 12 months |
| `phase_f2_validation_city_zero_days.csv` | 28 × 24 | 28 condition rows |
| `phase_f2_validation_residual_summary.csv` | 28 × 26 | 28 condition rows |
| `phase_f2_validation_actual_count_bins.csv` | 168 × 23 | 28 × 6 bins |
| `phase_f2_validation_outage_sensitivity.csv` | 224 × 23 | 28 × 2 analyses × 4 levels |

Independent checks:

- **B/C/D row-level recomputation:** For all B/C/D conditions and all ten tables, I recomputed metrics/partitions/slices/quantiles/bins/monthly/calendar/outage values directly from the saved 2024 prediction rows. Result: **0 mismatches**.
- **A reference verification:** No row-level A validation prediction CSV is saved by design. I verified all A rows against frozen F1 saved validation metrics and cross-table identities (partition sums, slice totals, calendar/monthly reconstructions, zero-day identities, residual mean/variance/order identities, bin partitions, and outage primary/sensitivity derivations). Result: **40/40 scenario × model-family × table check families passed, 0 real discrepancies**. All four A configuration IDs match `selected_configs.json`.
- **Thresholds:** Training-derived city-day actual p95 is `455.7999999999997` (reported `455.8`) for `alias_applied` and `448.0` for `alias_withheld`, identical across A–D rows. High validation city-day counts are 223 (`alias_applied`) and 224 (`alias_withheld`).
- **Slices/partitions:** Demand slices partition all 72,468 ward-days; zero actual counts are 18,171 (`alias_applied`) and 18,774 (`alias_withheld`); high demand `actual >= 10` count is 4,083; lower-demand count is 68,385 (`alias_applied`). Alias ward groups are ward 3 (366), ward 65 (366), combined 732, other 71,736; `alias_applied` wards 3+65 actual total 3,384, `alias_withheld` 0, other wards 203,632 in both. Calendar partitions reproduce all 72,468 ward-days; monthly `n_days` sums to 366.
- **City-zero days / outage sensitivity:** Zero-city dates are exactly `2024-08-30`, `2024-08-31`, `2024-09-01`, `2024-09-02` (4 dates, 792 ward-days). Outage sensitivity excludes exactly these 4 dates and leaves 71,676 ward-day units, 362 city-days, 12 city-months, and 2,376 ward-months; primary rows match saved frozen metrics within tolerance and sensitivity rows match independent recomputation.
- **Residuals/bins:** Residual definition is `prediction - actual`; quantiles, under/over/exact shares, mean/variance/RMSE identity, and sorted ordering all checked. Bin bounds `(-0.5, 0.5]`, etc. (`16+` upper bound `inf`) and all six bin memberships/counts/metrics checked from prediction rows.
- **Report C1 section:** All diagnostic counts, key findings, thresholds, and example values in the report's §7 were independently reproduced (see §7 below).

---

## 5. C2 — Explicit ablation comparisons

**PASS.**

- `reports/forecasting/phase_f2_explicit_ablation_comparisons.csv` has **480 rows × 68 columns**: 5 comparisons (`A_vs_B`, `A_vs_C`, `B_vs_D`, `C_vs_D`, `B_vs_C`) × 2 config types (`selected`, `fixed_sensitivity`) × 2 scenarios × 2 model families × 12 metric contexts. There are no duplicate keys; all 480 expected keys are present and no extra keys exist.
- Both sides of all 480 rows were independently recomputed/cross-checked: B/C/D directly from saved prediction rows; A from frozen F1 level metrics plus C1 A slice rows (with all four A levels checked). Result: **0 metric mismatches**.
- All `exp2 - exp1` deltas for MAE/RMSE/WAPE/Poisson deviance/bias mean/bias total/bias percent, relative percentage deltas, `delta_bias_total_pct_of_actual`, direction strings, improve flags, absolute-bias-improved flags, metric trade-off summaries, interpretation guards, threshold/slice metadata, configuration IDs, and `n_scenario_model_cells=4` all matched independent calculation (**0 issues**).
- Consistency labels across all 120 comparison/config/context groups matched the recomputed four-cell labels (**0 issues**); comparison labels always `exp1 vs exp2` and `experiment_1`/`experiment_2` agree with `comparison`.
- The three non-selected fixed HGB configurations are correctly reproduced and mapped; fixed comparisons use A's frozen baseline for A and the recreated fixed artifacts for the three non-selected cases. All nine selected-equivalent fixed cases reuse the frozen selected prediction/artifact mapping.
- The specific `D / alias_withheld / Poisson GLM` versus A result was independently recomputed from the D prediction file: Poisson deviance `1.7645696468` vs A `1.7699004288`, delta `-0.0053307820`, relative `-0.301191%`; MAE `1.545059` vs `1.608458` (`-3.94%`), WAPE `0.549851` vs `0.572414`, aggregate bias `-19,385.59` vs `+906.85`. These match the report.
- Report summary ranges for selected and fixed comparisons were checked against the CSV; all were correct except the minor A-vs-C GLM range discrepancy listed in §7.

---

## 6. C3 — Saved predictions and fixed-configuration reproduction

**PASS.**

- `models/f2/selection/validation_predictions/` contains exactly 15 `.csv.gz` files: 12 selected B/C/D files and 3 non-selected fixed HGB files. All have 72,468 rows, exact expected columns, 2024-only dates, 198 wards, unique keys, sorted `(date, ward_no)`, finite non-negative predictions and actuals, and metadata/config IDs matching the manifest. No extra/missing files.
- `SHA256SUMS` has 15 matching entries; every file hash matches both `SHA256SUMS` and the manifest; the two manifest copies are byte-identical.
- Scenario targets: both scenarios have identical keys; targets differ on 603 rows (wards 3 and 65 only), maximum absolute difference 41; totals are 207,016 (`alias_applied`) and 203,632 (`alias_withheld`); 3,384 difference is exactly the alias-ward applied total.
- Prediction-derived metrics independently reproduce:
  - selected metric table with max absolute difference `5.8207660913e-11`;
  - fixed-sensitivity metric table with max absolute difference `5.8207660913e-11`;
  - candidate ward-day metrics with max absolute difference `2.9103830457e-11`;
  - all checked comparisons/diagnostics with zero meaningful discrepancies.
- Fixed HGB artifacts: all 3 exist under `models/f2/selection/fixed_config_models/`, hashes match the manifest, parameters are exactly `learning_rate=0.03, max_iter=500, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0`, training rows are 276,210 (`2020-03-07`..`2023-12-31`), validation fitting is false, test rows loaded is false, and no predictions were clipped.
- Independent fixed-vs-selected ward-day Poisson deviance recomputation:
  - `alias_applied/C/hgb_poisson`: fixed `1.7422355215` vs selected `1.7418617267` (`+0.0003737948`);
  - `alias_withheld/B/hgb_poisson`: fixed `1.8139757324` vs selected `1.8108536077` (`+0.0031221247`);
  - `alias_withheld/D/hgb_poisson`: fixed `1.7699522999` vs selected `1.7666900460` (`+0.0032622538`).
- The 12 selected model artifacts and frozen selections remain unchanged; no retraining was performed by this audit.

---

## 7. C4 — Updated F2.3a report and discrepancies

**PASS WITH CONDITIONS (documentation corrections required).**

The report includes §§7–9 diagnostics, explicit comparisons, the D/`alias_withheld` Poisson result, saved-prediction/fixed reproduction documentation, validation-only framing, and required scientific caveats (2026 OSM snapshot, representative historical weather series, uncertain provisional aliases, one-year descriptive validation, no 2025 claims). Numeric claims were checked against artifacts:

**Verified accurate (examples):**
- Selected/fixed metric tables and fixed-minus-selected values in §§5–6 and §9 match frozen tables and the manifest.
- Per-ward D/applied/HGB MAE range `0.435`–`4.333` and worst wards 129, 150, 85, 25, 5; zero/high/lower ward-day counts; D/applied/HGB zero/high slice values; A/applied/HGB high-demand MAE/bias; alias-ward 3+65 values; city-day high-demand values; calendar/monthly/monthly-WAPE/Sunday/Monday values; zero-day shares; residual values; bin values; outage example deviances; and all 28-condition sign claims ("all models overpredict zero-demand and underpredict high-demand ward/city days") match.
- `D / alias_withheld / Poisson GLM` versus A values, deltas, and `-0.301%`/about `0.30%` claim match; validation-only and no-2025-result framing is explicit.
- The D/`alias_withheld` report caveat about aggregate underprediction and the three fixed HGB trade-offs match the tables.

**Discrepancies requiring correction:**

1. **A-vs-C GLM percentage range is wrong.** `phase_f2_model_selection_report.md` line 255 states `GLM slightly worse (+0.11% to +0.28% MAE/WAPE)`. Independent values from the 480-row comparison CSV are:
   - `alias_applied`: relative delta MAE `+0.11249%`, WAPE `+0.11249%`;
   - `alias_withheld`: relative delta MAE `+0.11375%`, WAPE `+0.11375%`.
   
   The range is about `+0.11%` to `+0.11%` (exact `+0.1125%` to `+0.1138%`), not up to `+0.28%`. The `+0.28%` upper value is not supported by either selected or fixed A-vs-C GLM rows.
2. **Outage-sensitivity statement overgeneralizes across aggregation levels.** Report line 244 says `Excluding zero-actual outage days lowers error metrics` after noting results are at all four levels. Independent comparison of sensitivity minus primary rows shows MAE/RMSE/WAPE/Poisson deviance:
   - **ward_day** and **city_day**: lower in all 28 conditions (no increases);
   - **city_month** and **ward_month**: increase in 22 of 28 conditions for each metric (with mixed decreases/increases in the remainder).
   
   The statement should be qualified to ward-day/city-day metrics or explicitly state that monthly-level metrics can increase.
3. **Fixed-sensitivity "same directional patterns" is overbroad.** Report line 260 says `Fixed-sensitivity comparisons show the same directional patterns`. Main all-data deviance patterns and the listed examples are correct, but fixed versus selected direction flags differ in four context/cell combinations because three fixed configs differ from selected:
   - `ward_month_all`, `A_vs_C`, `alias_applied/hgb_poisson`: deviance direction (selected degraded vs fixed improved);
   - `ward_day_zero_actual`, `A_vs_C`, `alias_applied/hgb_poisson`: RMSE direction (selected improved vs fixed degraded);
   - `ward_day_lower_demand_lt_10`, `B_vs_D`, `alias_withheld/hgb_poisson`: MAE/WAPE/deviance directions differ;
   - `city_day_zero_actual`, `A_vs_C`, `alias_applied/hgb_poisson`: MAE/RMSE/deviance directions differ.
   
   The narrative should refer to the main all-data comparison patterns or acknowledge these slice/month-cell exceptions.

**Clarification (not a false value):** Report line 241 gives zero-day totals `1,797.25` (selected D/withheld HGB) to `2,287.84` (selected C/applied Poisson GLM). Both endpoint values are correct, and all 28 rows are positive. Across all 28 condition rows the actual minimum is `1,793.73` (fixed D/withheld HGB); if the sentence is intended as a full 28-row range, clarify that `1,797.25` is the selected-configuration minimum.

**Preservation note:** The baseline snapshot records only report hashes, not pre-correction report text; therefore byte-level preservation of report §§1–6 cannot be independently diffed. All numeric table values in the report that were checked match frozen CSV/artifact values.

---

## 8. C5 — Tests, integrity, and guardrails

**PASS.**

- Inspected `tests/test_f2_selection_corrections.py` (6 tests) and the relevant tests in `tests/test_f2_model_selection.py` (15 tests). The new tests substantively cover manifest/SHA256SUMS/hash agreement, prediction schema/count/date/key/sort/non-negativity checks, alias target separation, all selected prediction/metric reproduction, fixed HGB recreation/artifact reproduction, diagnostic row counts/partitions/thresholds/outage exclusion, comparison completeness/arithmetic/labels/consistency, frozen artifact/config/candidate hash preservation, and no-test-target-access guardrails.
- Test limitations: some diagnostic/artifact tests use repository metric helpers or representative-condition recomputation, and the report-content test checks presence of key strings/numbers rather than every narrative range; this explains why the three C4 descriptive discrepancies above do not fail the suite.
- Independent full-suite run:
  - Command: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest -q`
  - Result: **78 passed in 89.92s** (0 failed, 0 skipped). The implementer reported `78 passed in 89.74s`; count/outcome agree, timing differs normally.
- Manifest/test isolation fields confirm `test_targets_loaded=false`, `test_features_loaded=false`, `test_predictions_generated=false`, `test_metrics_computed=false`, and 33,660 test lines skipped per file before target/feature parsing.
- Post-test protected hash check: 40/41 baseline files unchanged; only the intentionally C4-updated report differs; no repository source `.pyc`/`__pycache__` created.

---

## 9. Independent-calculations summary and discrepancies

| Area | Independent check | Result |
| --- | --- | --- |
| C1 B/C/D diagnostics | All 10 tables recomputed from saved 2024 predictions | 0 mismatches |
| C1 A diagnostics | Frozen F1 metrics + cross-table/partition identities | 0 real discrepancies; A row-level prediction file not saved |
| C2 comparisons | 480 rows: both sides, deltas, flags, labels, consistency | 0 mismatches |
| C3 predictions/metrics | 15 files invariants, hashes, scenario separation, metric reproduction | 0 mismatches; diffs ≤ `5.82e-11` |
| C3 fixed HGB | 3 artifacts/params/training counts/prediction metrics | 0 mismatches |
| C4 report claims | Numeric checks against CSVs/manifest | 3 narrative discrepancies + 1 clarification noted above |
| C5 tests/integrity | Full suite and post-run protected hashes | 78 passed; hashes unchanged |

No artifact, model, metric table, manifest, or diagnostic calculation failed audit verification. The only failed checks are descriptive report wording/ranges in C4, all documentation-only.

---

## 10. Limitations and conditions

### Limitations
- The audit did not access any 2025 test target/feature/prediction/metric; validation-only conclusions cannot establish 2025 performance.
- Experiment A has no saved row-level validation prediction artifact; audit verification used frozen F1 validation metrics and cross-table identities (the test suite separately re-predicts the unchanged F1 artifacts under the validation-only loader).
- The audit did not rerun the correction pipeline or retrain fixed HGB models; it verified the saved artifacts, predictions, and existing metrics from disk.
- Only hashes, not pre-correction report content, were available for the report baseline.
- `.pytest_cache` was refreshed by the test run (pre-existing cache; no repo source bytecode created).

### Conditions (documentation-only, before F2.3b)
1. Correct the A-vs-C GLM relative MAE/WAPE statement in `reports/forecasting/phase_f2_model_selection_report.md` line 255 from `+0.11% to +0.28%` to approximately `+0.11%` (exact `+0.1125%` to `+0.1138%`).
2. Qualify the outage-sensitivity sentence at line 244: removing the four zero city-days lowers ward-day and city-day error metrics consistently, while city-month and ward-month error metrics increase in 22 of 28 conditions for each metric.
3. Qualify the fixed-sensitivity directional-pattern statement at line 260 to the main all-data comparison patterns or note the four fixed-versus-selected direction exceptions identified in §7.
4. Optional clarity: label `1,797.25` as the selected-configuration minimum if the zero-day sentence is intended to describe a range across all 28 condition rows (full 28-row minimum `1,793.73`, fixed D/withheld HGB).

No changes to frozen selections, models, datasets, predictions, diagnostics, comparisons, tests, or hashes are needed. Once these report-text conditions are addressed, all C1–C5 corrections are satisfactory and F2.3b may proceed under its separate authorization.
