# Phase F2.3a Corrections Report (C1–C5)

**Phase:** F2.3a completeness and traceability corrections  
**Date (UTC):** 2027-01-01  
**Branch / HEAD:** `feature/daily-forecasting` / `6e5574e746e74509f63cede151a9a02b88b88f25`  
**Scope:** Validation-only corrections required by the independent audit (`reports/forecasting/phase_f2_model_selection_independent_audit.md`, verdict `SAFE AFTER SPECIFIED CORRECTIONS`). Frozen selections were not changed or reselected; F1 and F2.2 artifacts were not modified; 2025 test targets were not loaded, parsed, evaluated, or predicted. F2.3b was not started. No commit, stage, or push was performed.

## Overall verdict

| Correction | Description | Status |
| --- | --- | --- |
| C1 | Missing validation diagnostics (per-ward, demand/alias/city slices, calendar, monthly series, zero days, residuals, actual-count bins, exact 4-day outage sensitivity) | **PASS** |
| C2 | Explicit pre-specified comparisons A vs B, A vs C, B vs D, C vs D, B vs C with trade-offs and direction checks | **PASS** |
| C3 | Saved row-level 2024 validation predictions for 12 selected models plus 3 non-selected fixed HGB reproductions | **PASS** |
| C4 | Updated F2.3a report including diagnostics, comparisons, D/`alias_withheld` Poisson result, and caveats | **PASS** |
| C5 | Full test suite re-run with validation-only, reproduction, hash, diagnostics, ablation, and frozen-artifact checks | **PASS** |

All corrections were implemented by a new standalone pipeline, `src/analyze_f2_selection_corrections.py`, which only reads frozen inputs and writes new files; `src/train_f2_selection.py` was not modified. All computations and tests used `.venv/bin/python`.

## C1 — Validation diagnostics: PASS

**Work performed.** Produced the 10 required validation-only diagnostic tables covering A–D (A from saved F1 reference), both alias scenarios, both model families, and selected/fixed configurations (28 condition rows per table):

- `reports/forecasting/phase_f2_validation_per_ward.csv` — per-ward 2024 metrics (198 wards × 28 rows = 5,544).
- `reports/forecasting/phase_f2_validation_demand_slices.csv` — ward-day zero/positive/high `actual >= 10`/lower `< 10` (112 rows).
- `reports/forecasting/phase_f2_validation_alias_ward_slices.csv` — ward 3, ward 65, wards 3+65, other 196 wards (112 rows).
- `reports/forecasting/phase_f2_validation_city_day_slices.csv` — city-day zero/positive/high `>= train p95`/below p95 (112 rows). Thresholds are training-derived city-day actual p95: `455.8` applied (223 high validation days), `448.0` withheld (224 high validation days), verified identical in A reference/B/C/D.
- `reports/forecasting/phase_f2_validation_calendar_patterns.csv` — day-of-week (7), month (12), year (2024 only, 1) = 560 rows.
- `reports/forecasting/phase_f2_validation_monthly_city_series.csv` — 12-month city-wide series (336 rows).
- `reports/forecasting/phase_f2_validation_city_zero_days.csv` — city-zero-day analysis for exactly `2024-08-30`..`2024-09-02` (28 rows; 4 days, 792 ward-days).
- `reports/forecasting/phase_f2_validation_residual_summary.csv` — residual definition `prediction - actual`, mean/median/quantiles, over/under/exact shares (28 rows).
- `reports/forecasting/phase_f2_validation_actual_count_bins.csv` — documented bins `(-0.5,0.5]`, `(0.5,1.5]`, `(1.5,3.5]`, `(3.5,7.5]`, `(7.5,15.5]`, `(15.5,inf)` (168 rows).
- `reports/forecasting/phase_f2_validation_outage_sensitivity.csv` — primary vs sensitivity excluding exactly `2024-08-30`, `2024-08-31`, `2024-09-01`, `2024-09-02` at all four levels (224 rows; 71,676 ward-day units remain; primary rows exactly match saved metrics).

**Verification.** New tests in `tests/test_f2_selection_corrections.py` independently verify row counts, configuration/scenario coverage, slice partitions and totals, threshold derivation from training-only city-day totals, exact 4-day exclusion, partition sums, residual quantile/identity checks, bin membership and metrics from saved prediction rows, and that primary outage rows equal the frozen metric tables. The correction pipeline also verified selected/fixed metric reproductions (max absolute difference `2.91e-11` vs candidate CSV; `5.82e-11` vs saved fixed/selected metric tables).

**Limitations.** Diagnostics are descriptive 2024 validation analyses, not statistical significance tests and not 2025 test evidence. Zero city-days may reflect reporting/outage behavior; WAPE and bias percentage are undefined when actual total is zero and are left missing. High-demand thresholds are defined from prior splits and are not re-tuned.

## C2 — Explicit pre-specified ablation comparisons: PASS

**Work performed.** Generated `reports/forecasting/phase_f2_explicit_ablation_comparisons.csv` (480 rows = 5 comparisons × 2 config types × 2 alias scenarios × 2 model families × 12 contexts). Comparisons are A vs B, A vs C, B vs D, C vs D, and B vs C; contexts include all four aggregation levels, ward-day zero/positive/high `>=10`/lower `<10`, and city-day zero/positive/high `>= train p95`/below p95. Deltas are consistently `delta = exp2 - exp1` with absolute and relative deltas, direction/improve flags, trade-off summaries, and cross-scenario/model consistency labels. Both selected and fixed-sensitivity configurations are covered; A fixed comparisons use A's saved F1 baseline; the 3 non-selected fixed HGB cases use recreated exact artifacts (C3.2).

**Verification.** Tests check row counts, completeness/uniqueness across all comparison/config/scenario/family/context cells, arithmetic identity of deltas and relative deltas, direction/improve flags, undefined WAPE on zero-actual slices, consistency flags across the four scenario/model cells, fixed-vs-selected configuration IDs, and explicit required narrative/results in the report (including D/`alias_withheld` Poisson deviance `1.764570` vs A `1.769900`, about `0.30%` lower). The correction pipeline verified algorithm arithmetic and consistency labels.

**Limitations.** All comparisons are descriptive 2024 validation differences, not statistical significance tests and not 2025 test outcomes. Metrics can disagree: lower MAE/RMSE/WAPE does not always coincide with lower Poisson deviance or lower aggregate bias. Slice results (zero, lower-demand, below-p95) can differ in direction from all-data results and are reported as such rather than generalized.

## C3 — Saved validation predictions and fixed-configuration reproduction: PASS

### C3.1 Row-level predictions for all 12 selected models: PASS

**Work performed.** Saved deterministic gzip CSV predictions in `models/f2/selection/validation_predictions/` for the 12 frozen selected B/C/D configurations (`selected_<experiment>_<scenario>_<model_family>.csv.gz`). Each file has 72,468 rows sorted by `(date, ward_no)`, 2024-only dates, unique keys, columns `date, ward_no, alias_scenario, experiment, model_family, config_type, configuration_id, actual, prediction`, finite non-negative predictions, and a SHA-256 recorded in the manifest and `SHA256SUMS`. Gzip headers use `mtime=0` and stable ordering/line endings for deterministic bytes. `reports/forecasting/phase_f2_validation_prediction_manifest.json` is byte-identical to `models/f2/selection/validation_predictions/manifest.json`. Experiment A was not retrained; its saved F1 artifacts were re-predicted in tests and reproduce the A rows in saved metrics within saved F1 rounding tolerance (`2.91e-11`).

**Verification.** Tests verify manifest/SHA256SUMS/file-hash agreement, 12 selected files, row counts, columns, 2024-only dates, unique keys, sorted order, scenario separation (603 differing target rows; max difference 41; actual totals 207,016 vs 203,632), finite/non-negative predictions, exact artifact-to-saved-prediction reproduction from all 12 frozen artifacts, and independent recomputation of all four aggregation levels reproducing `phase_f2_selected_model_metrics.csv` and `selected_configs.json`.

### C3.2 Three non-selected fixed HGB cases: PASS

**Work performed.** For `alias_applied/C/lr03_it500`, `alias_withheld/B/lr03_it500`, and `alias_withheld/D/lr03_it500` (all non-selected relative to frozen `base`), recreated the exact fixed HGB model using F1 hyperparameters `learning_rate=0.03, max_iter=500, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0`, usable 2020–2023 training rows only (276,210 rows, `2020-03-07`..`2023-12-31`), and identical F2 preprocessing/feature order. Saved recreated model artifacts under `models/f2/selection/fixed_config_models/` and fixed prediction files (`fixed_<experiment>_<scenario>_<model_family>.csv.gz`). Saved independent metrics at all four aggregation levels in `models/f2/selection/fixed_config_reproduction_metrics.csv`. The other 9 fixed configurations equal the selected configuration and reuse frozen selected artifacts/predictions (recorded in `fixed_configuration_mapping`).

**Verification.** Tests verify fixed params/config IDs, selected vs fixed candidate rows, 276,210 training rows/dates, no validation fitting, `test_rows_loaded=false`, zero clipped predictions, artifact hash/load/prediction reproduction, exact match of all-level metrics against saved fixed CSV (max abs difference `2.91e-11`) and candidate ward-day metrics (max abs difference `2.91e-11`), and that fixed-minus-selected differences are recorded without changing selections. The correction pipeline reported max abs differences `1.02e-12`–`2.91e-11` across the 3 cases.

Fixed-versus-selected validation ward-day deviance: C applied 1.742236 vs selected 1.741862 (+0.000374); B withheld 1.813976 vs 1.810854 (+0.003122); D withheld 1.769952 vs 1.766690 (+0.003262). Selections remain unchanged and valid on the recorded validation criterion.

**Limitations.** Fixed cases are sensitivity/reproducibility artifacts only. They are not new candidates, not reselected, and not 2025 test evaluations.

## C4 — Updated F2.3a report: PASS

**Work performed.** Updated `reports/forecasting/phase_f2_model_selection_report.md` with sections 7–9 covering all C1 diagnostics, all five explicit C2 comparisons with degradation/improvement trade-offs and slice directions, the explicit D/`alias_withheld` Poisson vs A result (`1.764570` vs `1.769900`, ~`0.30%` lower validation deviance), saved prediction/fixed reproduction documentation, manifest details, and updated output inventory/limitations. The report keeps 2024-validation-only framing and states no 2025 test results.

**Verification.** Tests assert required report content (diagnostic/comparison/reproduction references, D Poisson values, ~0.30% improvement, validation-only framing) and corrections report contains C1–C5 and PASS. Existing report sections 1–6 were preserved; selection tables are unchanged.

**Limitations.** Narrative results remain descriptive 2024 validation evidence; no generalization or 2025 performance claim is made.

## C5 — Tests, integrity, and guardrails: PASS

**Work performed and verification.** Added `tests/test_f2_selection_corrections.py` covering validation-only loading, no 2025 target access, prediction row counts/unique keys/2024-only/finite/non-negative checks, artifact-to-saved-prediction reproduction, aggregated metric reproduction, hash checks, diagnostics correctness and thresholds, exact 4-day outage exclusion, explicit comparisons, alias separation, fixed config reproduction, and frozen artifact/config/candidate integrity. Ran the full suite with `.venv/bin/python -m pytest -q` (result recorded below). Pre- and post-correction SHA-256 snapshots verified unchanged:

- 13 F1 artifacts: unchanged; 8 F2.2 feature/metadata files: unchanged; 12 selected model artifacts: unchanged.
- `models/f2/selection/selected_configs.json`: unchanged, SHA-256 `b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3`.
- `reports/forecasting/phase_f2_candidate_validation_metrics.csv`: unchanged, SHA-256 `cf3d7d0e5db5fc3ae56384f813807b9e3190b97e070341e7b65d82478485ec6f`.
- Existing F2.3a frozen metric CSVs and model artifacts unchanged. The report MD is intentionally updated by C4; correction/diagnostic/prediction outputs are new files.

**Full-suite result:** command `.venv/bin/python -m pytest -q` produced **78 passed in 89.74s** (0 failed, 0 skipped), comprising the 15 existing F2.3a tests, 6 new correction tests, and 57 pre-existing tests.

**Isolation result.** `test_targets_loaded=false`, `test_features_loaded=false`, `test_predictions_generated=false`, `test_metrics_computed=false`; 33,660 test lines per file were skipped before target/feature parsing. No 2025 test target, feature, prediction, or metric was loaded or generated.

**Limitations.** The corrections do not alter the frozen F2.3a selections or authorize F2.3b; independent review is pending. Remaining scientific caveats from F2.1/F2.2 apply: OSM is a static 2026 snapshot used retrospectively; weather is one representative series with historical prior-only features (not an operational forecast); provisional aliases are uncertain; validation is one year and cannot establish generalization or 2025 test performance. Repository changes remain uncommitted/unstaged/unpushed.
