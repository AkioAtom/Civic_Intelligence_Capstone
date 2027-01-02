# Phase F2.3b — Final Evaluation on the 2025 Test Period

**Evaluation date:** 2027-01-01  
**Scope:** Authorized one-time final evaluation of frozen F2 configurations on the previously untouched 2025 test period (`2025-01-01`..`2025-06-19`)  
**Frozen configuration hash (`selected_configs.json`):** `b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3`  
**Test-evaluation manifest SHA-256:** `8abd9a351f1147628080dd8534e19970c0025e1781e7562be06d7ab3c509b815`

## 1. Executive summary

- **All preconditions passed before results were computed.** Every experiment/scenario test file contained exactly 33,660 rows, 170 consecutive dates, 198 wards, unique `(date, ward_no)` keys, complete date/ward panels, correct split labels, no missing or non-finite test features or targets, and no negative targets. Alias differences were confined to wards 3 and 65, with 313 differing rows and 2,469 total difference in `alias_applied` over `alias_withheld`; withheld alias-ward targets were all zero. Test totals were 126,972 (`alias_applied`) and 124,503 (`alias_withheld`). No 2025 test city-day had zero total demand, and no 2024 outage date fell inside the 2025 test period.
- **All 16 frozen experiment/scenario/model combinations were evaluated exactly once without fitting, tuning, recalibration, clipping rule changes, or reselection.** Sixteen deterministic test-prediction files were written under `models/f2/selection/test_predictions/`, with a manifest and `SHA256SUMS`; 64 metric rows, 288 comparison rows, full diagnostics, and validation-vs-test tables were generated.
- **No frozen model uniformly improves on experiment A (F1) on the 2025 test set.** This conclusion is metric-, family-, and aggregation-level-dependent:
  - **OSM additions (B vs A; D vs A):** Poisson B/D models lower ward-day MAE/RMSE/WAPE by roughly 3.9%–4.5% relative to A, but worsen ward-day Poisson deviance (+4.9% to +7.8%), city-day errors (MAE roughly +57% to +81%), and aggregate bias (to about −15% to −19% for B and D vs about +0.9% for A). HGB B/D worsen ward-day MAE/RMSE/WAPE as well relative to A across both alias scenarios (+2.1% to +2.3% MAE for A_vs_B and A_vs_D). On the primary ward-day Poisson-deviance criterion, B and D consistently degrade relative to A across all four scenario/family cells.
  - **Weather additions (C vs A; D vs B):** C is nearly indistinguishable from A on average. Poisson ward-day changes are less than 0.1% in MAE/WAPE, and C's city-day Poisson-deviance change is tiny (−1.1%). HGB C lowers ward-day MAE by 0.2%–0.3% but worsens Poisson deviance and city-day errors. B-vs-D incremental weather changes are similarly small and mixed, with slight Poisson gains and HGB losses. Weather features do not deliver a robust overall test improvement.
  - **Alias scenarios and alias wards:** Overall results are very similar between `alias_applied` and `alias_withheld`, with slightly larger absolute errors in `alias_applied` because alias wards 3 and 65 contribute real demand. Under `alias_applied`, alias wards have higher MAE (about 2.5–2.9) than other wards; under `alias_withheld`, withheld alias wards have zero actuals and receive near-zero HGB predictions and small positive Poisson predictions. No evidence suggests that alias information leaked into non-alias wards or that the two scenarios were conflated.
  - **Demand regime:** Errors and underprediction concentrate in high-demand ward-days and city-days. HGB and B/D models substantially underpredict high-demand ward-days (e.g., D HGB bias about −41% for `actual >= 10`), while zero-demand ward-day error is comparatively modest in MAE but non-trivial in Poisson deviance. The worst city-day error for every experiment/family/scenario occurred on `2025-05-19` (actual 1,529; A Poisson predicted about 968).
- **Validation performance did not fully persist on test.** Test mean ward-day demand was higher than validation mean demand (3.77 vs 2.86 applied; 3.70 vs 2.81 withheld). Consequently, absolute ward-day MAE increased for all 16 combinations (+0.205 to +0.301), while relative WAPE fell for all (−0.052 to −0.078) and ward-day Poisson deviance improved for all A models and C Poisson but worsened for C HGB and all B/D models. City-day error improved for A and C Poisson (validation included four zero-city days absent from test), but worsened strongly for B and D, confirming that B/D's test-period problems are not explained only by validation's zero-demand city days.
- **Rankings are unstable across validation and test.** Poisson D remains best at ward-day MAE/RMSE/WAPE and C best at Poisson deviance, but HGB's best ward-day error model changes from D (validation) to C (test), and HGB's best Poisson-deviance/bias model changes from C to A. City-level and monthly best experiments change frequently. Absolute-bias rankings change for every scenario/family at every level.
- **Scientific caveats remain binding:** the OSM data are a single 2026 snapshot; weather comes from one representative series and C/D use historical lagged weather, not forecasts; ward 3/65 aliases are provisional; results cover one Bengaluru test period; and all statements are descriptive predictive associations, not causal effects. No frozen configuration was revised after seeing test results.

## 2. Test dataset and evaluation integrity

### 2.1 Test data verification (completed before predictions/results)

| Check | `alias_applied` | `alias_withheld` |
|---|---:|---:|
| Rows per experiment (A/B/C/D) | 33,660 | 33,660 |
| Dates | 2025-01-01..2025-06-19 (170) | 2025-01-01..2025-06-19 (170) |
| Wards | 198 (1..198) | 198 (1..198) |
| Unique `(date, ward_no)` per experiment | Yes, no duplicates | Yes, no duplicates |
| Rows per date / dates per ward | 198 / 170 | 198 / 170 |
| Missing/non-finite feature values | 0 | 0 |
| Missing/non-finite or negative targets | 0 | 0 |
| Split labels match date bounds | Yes | Yes |
| Test targets identical across experiments A–D | Yes | Yes |
| Total actual complaints | 126,972 | 124,503 |
| Mean ward-day actual | 3.7722 | 3.6988 |
| Zero / positive ward-days | 5,997 / 27,663 | 6,310 / 27,350 |
| `actual >= 10` / `< 10` ward-days | 3,210 / 30,450 | 3,093 / 30,567 |
| Maximum ward-day actual | 93 | 93 |
| Monthly totals (Jan..Jun) | 18,702 / 17,957 / 21,366 / 21,656 / 26,803 / 20,488 | 18,309 / 17,606 / 20,945 / 21,189 / 26,337 / 20,117 |
| City-day minimum (date) | 346 (`2025-01-26`) | 345 (`2025-01-26`) |
| City-day maximum (date) | 1,529 (`2025-05-19`) | 1,512 (`2025-05-19`) |
| City-day median | 711 | 696 |
| Zero-city days | 0 | 0 |
| Train-only city-day p95 threshold | 455.80 | 448.00 |
| City-days `>= train p95` | 160 | 160 |
| 2024 outage dates inside test period | None | None |

The train-only city-day p95 thresholds were independently recomputed from the frozen F1 feature files (training split only) and matched the validation manifest exactly. All 2025 test dates are included in primary metrics; no test-date exclusion was applied. The 2024 outage dates (`2024-08-30`..`2024-09-02`) were investigated as a separate historical issue and do not overlap the 2025 test period. The 2025 zero-city-day analysis found zero such days in both scenarios, so no outage-like zero-demand city day affects the primary test metrics.

**Alias target-difference verification:** `alias_applied >= alias_withheld` on every row; differences occurred only in wards 3 and 65 (313 rows; sum 2,469; applied alias-ward total 2,469; withheld alias-ward total 0); all other wards had identical targets across scenarios.

### 2.2 Frozen-input verification and non-modification

Before any prediction or result was generated, the new evaluation script verified SHA-256 hashes for:

- the 19 protected validation outputs recorded by F2.3a;
- 13 F1 artifacts (features, predictions, metrics, models);
- 8 F2.2 feature artifacts;
- 12 frozen F2.3a selected model artifacts;
- the 15 validation prediction files via `validation_predictions/SHA256SUMS`;
- `selected_configs.json`, `feature_schema.json`, validation manifests, and the prior F2.3a/model-selection reports.

All hashes matched before and after evaluation; the validation-prediction directory contents were unchanged. The final external pre/post snapshot check confirmed all 205 pre-existing relevant files were byte-identical. No F1/F2.2/F2.3a validation prediction, model, configuration, source, manifest, metric, diagnostic, or prior report was modified.

### 2.3 Reproduction check for experiment A and clipping convention

Experiment A used the saved frozen F1 Poisson GLM and HGB-Poisson artifacts. On the 2025 test rows, A predictions matched the saved F1 test predictions with maximum absolute difference `1.24e-14`; actual values matched exactly. Recomputed A test metrics matched the saved F1 test metrics to within `2.91e-11`. This confirms that the 2025 test feature rows and the evaluation metric paths are consistent with the frozen F1 pipeline.

All models used the frozen `predict_nonnegative` rule. No negative raw predictions required clipping in any of the 16 frozen model/test combinations (`n_raw_predictions_clipped = 0` for all); predictions are therefore naturally non-negative under the frozen artifacts, and unusual/negative predictions were not removed or altered. Observed zero-count and unusual ward-days were retained.

### 2.4 New F2.3b outputs

| Output | Rows / count | Notes |
|---|---:|---|
| `models/f2/selection/test_predictions/test_{exp}_{scenario}_{family}.csv.gz` | 16 files × 33,660 rows | Sorted by `(date, ward_no)`, deterministic gzip (mtime 0), columns: `date, ward_no, alias_scenario, experiment, model_family, config_type, configuration_id, actual, prediction` |
| `models/f2/selection/test_predictions/manifest.json` | 16 prediction entries | Same content as `reports/forecasting/phase_f2_test_evaluation_manifest.json` |
| `models/f2/selection/test_predictions/SHA256SUMS` | 16 lines | SHA-256 `adf8324fb483c4021495e5658b1c6b74d8ea002b181640e5cc8abfd712359c58` |
| `reports/forecasting/phase_f2_test_metrics.csv` | 64 | 4 levels × 16 combinations |
| `reports/forecasting/phase_f2_test_comparisons.csv` | 288 | 6 comparisons × 2 scenarios × 2 families × 12 contexts |
| `reports/forecasting/phase_f2_test_evaluation_manifest.json` | 1 | Report-side manifest copy |
| `reports/forecasting/phase_f2_test_*.csv` diagnostics | 3,168 + 64 + 64 + 64 + 224 + 96 + 16 + 16 + 96 + 160 + 160 + 160 | Per-ward, demand, alias-ward, city-day, calendar, monthly-city, city-zero, residual, actual-count-bin, worst-ward, worst-city-date, worst-ward-day tables |
| `reports/forecasting/phase_f2_test_vs_validation_*.csv` | 64 + 80 + 3,168 + 128 | Metric-level, ranking, per-ward, and demand/city-slice comparisons |

## 3. Frozen model mapping

All 16 combinations used the frozen selected configuration recorded in `selected_configs.json`; no model was refit or reselected. Feature counts: A = 11, B = 44, C = 20, D = 53.

| Scenario | Exp | Family | Configuration ID | Frozen key parameters | Artifact |
|---|---|---|---|---|---:|
| `alias_applied` | A | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | F1 `models/baseline/poisson_alias_applied.joblib` (11 features) |
| `alias_applied` | A | `hgb_poisson` | `lr03_it500` | lr=0.03, max_iter=500, leaves=31, min_leaf=50, l2=1.0 | F1 `models/baseline/hgb_alias_applied.joblib` (11) |
| `alias_applied` | B | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `models/f2/selection/selected_models/B_alias_applied_poisson_glm.joblib` (44) |
| `alias_applied` | B | `hgb_poisson` | `lr03_it500` | lr=0.03, max_iter=500, leaves=31, min_leaf=50, l2=1.0 | `.../B_alias_applied_hgb_poisson.joblib` (44) |
| `alias_applied` | C | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `.../C_alias_applied_poisson_glm.joblib` (20) |
| `alias_applied` | C | `hgb_poisson` | `base` | lr=0.05, max_iter=300, leaves=31, min_leaf=50, l2=1.0 | `.../C_alias_applied_hgb_poisson.joblib` (20) |
| `alias_applied` | D | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `.../D_alias_applied_poisson_glm.joblib` (53) |
| `alias_applied` | D | `hgb_poisson` | `lr03_it500` | lr=0.03, max_iter=500, leaves=31, min_leaf=50, l2=1.0 | `.../D_alias_applied_hgb_poisson.joblib` (53) |
| `alias_withheld` | A | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | F1 `models/baseline/poisson_alias_withheld.joblib` (11) |
| `alias_withheld` | A | `hgb_poisson` | `lr03_it500` | lr=0.03, max_iter=500, leaves=31, min_leaf=50, l2=1.0 | F1 `models/baseline/hgb_alias_withheld.joblib` (11) |
| `alias_withheld` | B | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `.../B_alias_withheld_poisson_glm.joblib` (44) |
| `alias_withheld` | B | `hgb_poisson` | `base` | lr=0.05, max_iter=300, leaves=31, min_leaf=50, l2=1.0 | `.../B_alias_withheld_hgb_poisson.joblib` (44) |
| `alias_withheld` | C | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `.../C_alias_withheld_poisson_glm.joblib` (20) |
| `alias_withheld` | C | `hgb_poisson` | `lr03_it500` | lr=0.03, max_iter=500, leaves=31, min_leaf=50, l2=1.0 | `.../C_alias_withheld_hgb_poisson.joblib` (20) |
| `alias_withheld` | D | `poisson_glm` | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-6 | `.../D_alias_withheld_poisson_glm.joblib` (53) |
| `alias_withheld` | D | `hgb_poisson` | `base` | lr=0.05, max_iter=300, leaves=31, min_leaf=50, l2=1.0 | `.../D_alias_withheld_hgb_poisson.joblib` (53) |

The full artifact hashes, feature counts, prediction-file hashes, and clipping counts for all 16 entries are recorded in the manifests. Experiment A's configuration ID is metadata-only for the saved F1 artifacts; it was not used to refit A.

## 4. Test metrics at all four aggregation levels

Metrics are computed on properly aggregated units: ward-day rows, city-day sums (198 wards/day), city-month sums (monthly total), and ward-month sums (6 months per ward; 1,188 units). Bias is `prediction - actual`; positive bias means overprediction. All 170 test dates are included.

### 4.1 Ward-day

| Scenario | Exp | Family | n | Actual sum | Pred sum | MAE | RMSE | WAPE | Poisson dev. | Bias mean | Bias total | Bias % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 33660 | 126972 | 128053.92 | 1.8528 | 3.0181 | 0.4912 | 1.7276 | 0.0321 | 1081.92 | 0.852 |
| alias_applied | A | hgb_poisson | 33660 | 126972 | 114736.39 | 1.8130 | 2.9838 | 0.4806 | 1.7422 | -0.3635 | -12235.61 | -9.636 |
| alias_applied | B | poisson_glm | 33660 | 126972 | 103219.89 | 1.7805 | 2.9144 | 0.4720 | 1.8616 | -0.7056 | -23752.11 | -18.707 |
| alias_applied | B | hgb_poisson | 33660 | 126972 | 94226.73 | 1.8520 | 3.1222 | 0.4909 | 1.9834 | -0.9728 | -32745.27 | -25.789 |
| alias_applied | C | poisson_glm | 33660 | 126972 | 128002.01 | 1.8525 | 3.0152 | 0.4911 | 1.7265 | 0.0306 | 1030.01 | 0.811 |
| alias_applied | C | hgb_poisson | 33660 | 126972 | 113306.59 | 1.8069 | 2.9598 | 0.4790 | 1.7520 | -0.4060 | -13665.41 | -10.763 |
| alias_applied | D | poisson_glm | 33660 | 126972 | 103103.51 | 1.7783 | 2.9118 | 0.4714 | 1.8585 | -0.7091 | -23868.49 | -18.798 |
| alias_applied | D | hgb_poisson | 33660 | 126972 | 94413.11 | 1.8549 | 3.1262 | 0.4917 | 1.9843 | -0.9673 | -32558.89 | -25.643 |
| alias_withheld | A | poisson_glm | 33660 | 124503 | 125602.60 | 1.8325 | 3.0029 | 0.4954 | 1.7199 | 0.0327 | 1099.60 | 0.883 |
| alias_withheld | A | hgb_poisson | 33660 | 124503 | 112519.55 | 1.7847 | 2.9500 | 0.4825 | 1.7203 | -0.3560 | -11983.45 | -9.625 |
| alias_withheld | B | poisson_glm | 33660 | 124503 | 105211.47 | 1.7521 | 2.8639 | 0.4737 | 1.8068 | -0.5731 | -19291.53 | -15.495 |
| alias_withheld | B | hgb_poisson | 33660 | 124503 | 91628.42 | 1.8264 | 3.0997 | 0.4938 | 1.9691 | -0.9767 | -32874.58 | -26.405 |
| alias_withheld | C | poisson_glm | 33660 | 124503 | 125535.89 | 1.8321 | 2.9997 | 0.4953 | 1.7188 | 0.0307 | 1032.89 | 0.830 |
| alias_withheld | C | hgb_poisson | 33660 | 124503 | 110779.09 | 1.7806 | 2.9385 | 0.4814 | 1.7381 | -0.4077 | -13723.91 | -11.023 |
| alias_withheld | D | poisson_glm | 33660 | 124503 | 105105.77 | 1.7500 | 2.8613 | 0.4731 | 1.8041 | -0.5763 | -19397.23 | -15.580 |
| alias_withheld | D | hgb_poisson | 33660 | 124503 | 92149.22 | 1.8264 | 3.0934 | 0.4938 | 1.9631 | -0.9612 | -32353.78 | -25.986 |

### 4.2 City-day

| Scenario | Exp | Family | n | Actual sum | Pred sum | MAE | RMSE | WAPE | Poisson dev. | Bias mean | Bias total | Bias % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 170 | 126972 | 128053.92 | 83.2490 | 113.5701 | 0.1115 | 15.8167 | 6.3643 | 1081.92 | 0.852 |
| alias_applied | A | hgb_poisson | 170 | 126972 | 114736.39 | 101.7012 | 136.9423 | 0.1362 | 23.4156 | -71.9742 | -12235.61 | -9.636 |
| alias_applied | B | poisson_glm | 170 | 126972 | 103219.89 | 150.4306 | 185.2488 | 0.2014 | 45.7075 | -139.7183 | -23752.11 | -18.707 |
| alias_applied | B | hgb_poisson | 170 | 126972 | 94226.73 | 196.9205 | 232.7580 | 0.2637 | 77.7044 | -192.6193 | -32745.27 | -25.789 |
| alias_applied | C | poisson_glm | 170 | 126972 | 128002.01 | 83.3803 | 112.1212 | 0.1116 | 15.6368 | 6.0589 | 1030.01 | 0.811 |
| alias_applied | C | hgb_poisson | 170 | 126972 | 113306.59 | 115.9587 | 152.3632 | 0.1553 | 31.1196 | -80.3848 | -13665.41 | -10.763 |
| alias_applied | D | poisson_glm | 170 | 126972 | 103103.51 | 150.2690 | 184.2486 | 0.2012 | 45.1941 | -140.4029 | -23868.49 | -18.798 |
| alias_applied | D | hgb_poisson | 170 | 126972 | 94413.11 | 195.6020 | 231.8800 | 0.2619 | 79.4701 | -191.5229 | -32558.89 | -25.643 |
| alias_withheld | A | poisson_glm | 170 | 124503 | 125602.60 | 81.6371 | 111.5274 | 0.1115 | 15.5152 | 6.4682 | 1099.60 | 0.883 |
| alias_withheld | A | hgb_poisson | 170 | 124503 | 112519.55 | 99.5965 | 134.6813 | 0.1360 | 22.9845 | -70.4909 | -11983.45 | -9.625 |
| alias_withheld | B | poisson_glm | 170 | 124503 | 105211.47 | 128.1354 | 162.1610 | 0.1750 | 34.8810 | -113.4796 | -19291.53 | -15.495 |
| alias_withheld | B | hgb_poisson | 170 | 124503 | 91628.42 | 197.0982 | 232.5232 | 0.2691 | 79.1250 | -193.3799 | -32874.58 | -26.405 |
| alias_withheld | C | poisson_glm | 170 | 124503 | 125535.89 | 81.4547 | 110.0636 | 0.1112 | 15.3361 | 6.0759 | 1032.89 | 0.830 |
| alias_withheld | C | hgb_poisson | 170 | 124503 | 110779.09 | 115.8836 | 150.9043 | 0.1582 | 31.6502 | -80.7289 | -13723.91 | -11.023 |
| alias_withheld | D | poisson_glm | 170 | 124503 | 105105.77 | 128.1417 | 161.0870 | 0.1750 | 34.4304 | -114.1014 | -19397.23 | -15.580 |
| alias_withheld | D | hgb_poisson | 170 | 124503 | 92149.22 | 193.3313 | 229.7759 | 0.2640 | 79.3824 | -190.3163 | -32353.78 | -25.986 |

### 4.3 City-month

| Scenario | Exp | Family | n | Actual sum | Pred sum | MAE | RMSE | WAPE | Poisson dev. | Bias mean | Bias total | Bias % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 6 | 126972 | 128053.92 | 779.2607 | 1084.2652 | 0.0368 | 45.6855 | 180.3208 | 1081.92 | 0.852 |
| alias_applied | A | hgb_poisson | 6 | 126972 | 114736.39 | 2039.2683 | 2237.8021 | 0.0964 | 262.0385 | -2039.2683 | -12235.61 | -9.636 |
| alias_applied | B | poisson_glm | 6 | 126972 | 103219.89 | 3958.6847 | 4066.3857 | 0.1871 | 893.3552 | -3958.6847 | -23752.11 | -18.707 |
| alias_applied | B | hgb_poisson | 6 | 126972 | 94226.73 | 5457.5458 | 5569.9156 | 0.2579 | 1802.9079 | -5457.5458 | -32745.27 | -25.789 |
| alias_applied | C | poisson_glm | 6 | 126972 | 128002.01 | 711.7831 | 1081.4076 | 0.0336 | 43.6319 | 171.6682 | 1030.01 | 0.811 |
| alias_applied | C | hgb_poisson | 6 | 126972 | 113306.59 | 2277.5687 | 2490.1925 | 0.1076 | 328.3962 | -2277.5687 | -13665.41 | -10.763 |
| alias_applied | D | poisson_glm | 6 | 126972 | 103103.51 | 3978.0817 | 4046.1412 | 0.1880 | 890.3984 | -3978.0817 | -23868.49 | -18.798 |
| alias_applied | D | hgb_poisson | 6 | 126972 | 94413.11 | 5426.4820 | 5507.0737 | 0.2564 | 1764.2949 | -5426.4820 | -32558.89 | -25.643 |
| alias_withheld | A | poisson_glm | 6 | 124503 | 125602.60 | 776.6288 | 1084.2644 | 0.0374 | 46.4715 | 183.2662 | 1099.60 | 0.883 |
| alias_withheld | A | hgb_poisson | 6 | 124503 | 112519.55 | 1997.2414 | 2193.6984 | 0.0963 | 257.1102 | -1997.2414 | -11983.45 | -9.625 |
| alias_withheld | B | poisson_glm | 6 | 124503 | 105211.47 | 3215.2556 | 3317.8527 | 0.1549 | 596.5448 | -3215.2556 | -19291.53 | -15.495 |
| alias_withheld | B | hgb_poisson | 6 | 124503 | 91628.42 | 5479.0974 | 5589.7154 | 0.2640 | 1855.8768 | -5479.0974 | -32874.58 | -26.405 |
| alias_withheld | C | poisson_glm | 6 | 124503 | 125535.89 | 708.1161 | 1079.9275 | 0.0341 | 44.2180 | 172.1492 | 1032.89 | 0.830 |
| alias_withheld | C | hgb_poisson | 6 | 124503 | 110779.09 | 2287.3184 | 2540.7764 | 0.1102 | 354.4745 | -2287.3184 | -13723.91 | -11.023 |
| alias_withheld | D | poisson_glm | 6 | 124503 | 105105.77 | 3232.8721 | 3294.8471 | 0.1558 | 593.1823 | -3232.8721 | -19397.23 | -15.580 |
| alias_withheld | D | hgb_poisson | 6 | 124503 | 92149.22 | 5392.2962 | 5480.5727 | 0.2599 | 1789.9423 | -5392.2962 | -32353.78 | -25.986 |

### 4.4 Ward-month

| Scenario | Exp | Family | n | Actual sum | Pred sum | MAE | RMSE | WAPE | Poisson dev. | Bias mean | Bias total | Bias % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 1188 | 126972 | 128053.92 | 16.0630 | 32.2308 | 0.1503 | 3.6479 | 0.9107 | 1081.92 | 0.852 |
| alias_applied | A | hgb_poisson | 1188 | 126972 | 114736.39 | 13.6782 | 28.1874 | 0.1280 | 3.2789 | -10.2993 | -12235.61 | -9.636 |
| alias_applied | B | poisson_glm | 1188 | 126972 | 103219.89 | 21.3025 | 28.0501 | 0.1993 | 8.2242 | -19.9934 | -23752.11 | -18.707 |
| alias_applied | B | hgb_poisson | 1188 | 126972 | 94226.73 | 27.7790 | 39.8066 | 0.2599 | 10.8094 | -27.5634 | -32745.27 | -25.789 |
| alias_applied | C | poisson_glm | 1188 | 126972 | 128002.01 | 16.1125 | 32.3639 | 0.1508 | 3.6563 | 0.8670 | 1030.01 | 0.811 |
| alias_applied | C | hgb_poisson | 1188 | 126972 | 113306.59 | 14.4142 | 27.3810 | 0.1349 | 3.3665 | -11.5029 | -13665.41 | -10.763 |
| alias_applied | D | poisson_glm | 1188 | 126972 | 103103.51 | 21.3401 | 27.9573 | 0.1997 | 8.2173 | -20.0913 | -23868.49 | -18.798 |
| alias_applied | D | hgb_poisson | 1188 | 126972 | 94413.11 | 27.6410 | 39.9071 | 0.2586 | 10.5358 | -27.4065 | -32558.89 | -25.643 |
| alias_withheld | A | poisson_glm | 1188 | 124503 | 125602.60 | 16.0711 | 32.5991 | 0.1533 | 3.8798 | 0.9256 | 1099.60 | 0.883 |
| alias_withheld | A | hgb_poisson | 1188 | 124503 | 112519.55 | 13.4402 | 27.6287 | 0.1282 | 3.2092 | -10.0871 | -11983.45 | -9.625 |
| alias_withheld | B | poisson_glm | 1188 | 124503 | 105211.47 | 19.1933 | 25.1971 | 0.1831 | 6.9852 | -16.2387 | -19291.53 | -15.495 |
| alias_withheld | B | hgb_poisson | 1188 | 124503 | 91628.42 | 27.9005 | 40.5798 | 0.2662 | 11.1366 | -27.6722 | -32874.58 | -26.405 |
| alias_withheld | C | poisson_glm | 1188 | 124503 | 125535.89 | 16.1120 | 32.7047 | 0.1537 | 3.8855 | 0.8694 | 1032.89 | 0.830 |
| alias_withheld | C | hgb_poisson | 1188 | 124503 | 110779.09 | 14.5385 | 28.0738 | 0.1387 | 3.5514 | -11.5521 | -13723.91 | -11.023 |
| alias_withheld | D | poisson_glm | 1188 | 124503 | 105105.77 | 19.1742 | 25.1055 | 0.1830 | 6.9763 | -16.3276 | -19397.23 | -15.580 |
| alias_withheld | D | hgb_poisson | 1188 | 124503 | 92149.22 | 27.4833 | 40.0797 | 0.2622 | 10.6533 | -27.2338 | -32353.78 | -25.986 |

### 4.5 Reading the four levels

- **Ward-day:** A Poisson is close to unbiased (+0.8% to +0.9%), while A HGB is already underbiased (−9.6%); B/D models underpredict by about 15%–26%. B/D Poisson lowers ward-day MAE/RMSE/WAPE relative to A, but the improvement coincides with a large negative bias and worse Poisson deviance. HGB B/D is worse than A on ward-day MAE/RMSE/WAPE.
- **City-day:** Aggregation exposes the calibration and high-demand failures. A and C Poisson are essentially tied and best at city-day (A slightly better on applied MAE/WAPE; C slightly better on applied RMSE/Poisson deviance and slightly better on withheld MAE/WAPE/RMSE/Poisson deviance); A/C HGB are clearly worse than their Poisson counterparts. B/D city-day errors are roughly 1.5–2.4× larger than A/C Poisson, with severe underprediction.
- **City-month and ward-month:** The same ordering holds. A/C Poisson have low monthly WAPE (0.034–0.037 city-month; 0.150–0.154 ward-month), whereas B/D models have 0.155–0.264 city-month WAPE and underprediction of 15%–26%. HGB A has lower ward-month MAE than HGB B/D and than Poisson A, but worse monthly bias/calibration than A Poisson.
- **No model is uniformly best across levels and metrics.** This is a substantive test result rather than a selection change: the frozen configurations were retained, and the trade-offs are reported explicitly.

## 5. Experiment comparisons on test

All six required comparisons (`A_vs_B`, `A_vs_C`, `A_vs_D`, `B_vs_D`, `C_vs_D`, `B_vs_C`) use the explicit delta definition **`experiment_2 - experiment_1`**: negative error deltas mean improvement, positive deltas mean worsening; bias deltas are in the original complaint-count units and are also expressed relative to actual totals. Each comparison is produced for both alias scenarios, both model families, and 12 metric contexts (ward-day, city-day, city-month, ward-month all-data; ward-day zero/positive/`>=10`/`<10`; city-day zero/positive/`>= train p95`/below). The full file has 288 rows (`reports/forecasting/phase_f2_test_comparisons.csv`) and includes absolute and relative deltas for MAE/RMSE/WAPE/Poisson deviance, bias changes, improve/worsen flags, trade-off summaries, and consistency labels across the four scenario/family cells.

### 5.1 Ward-day comparisons (all 16 combinations)

| Comparison | Scenario | Family | ΔMAE | ΔMAE % | ΔRMSE | ΔRMSE % | ΔWAPE | ΔPD | ΔPD % | ΔBias total | Trade-off |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A_vs_B | alias_applied | poisson_glm | -0.0723 | -3.90% | -0.1036 | -3.43% | -0.0192 | 0.1340 | 7.76% | -24834.03 | mixed_metric_tradeoff |
| A_vs_B | alias_applied | hgb_poisson | 0.0390 | 2.15% | 0.1383 | 4.64% | 0.0103 | 0.2412 | 13.84% | -20509.66 | consistent_error_degradation |
| A_vs_C | alias_applied | poisson_glm | -0.0002 | -0.01% | -0.0028 | -0.09% | -0.0001 | -0.0011 | -0.06% | -51.92 | consistent_error_improvement |
| A_vs_C | alias_applied | hgb_poisson | -0.0061 | -0.34% | -0.0240 | -0.81% | -0.0016 | 0.0098 | 0.56% | -1429.80 | mixed_metric_tradeoff |
| A_vs_D | alias_applied | poisson_glm | -0.0745 | -4.02% | -0.1063 | -3.52% | -0.0197 | 0.1309 | 7.58% | -24950.42 | mixed_metric_tradeoff |
| A_vs_D | alias_applied | hgb_poisson | 0.0419 | 2.31% | 0.1424 | 4.77% | 0.0111 | 0.2422 | 13.90% | -20323.28 | consistent_error_degradation |
| B_vs_D | alias_applied | poisson_glm | -0.0021 | -0.12% | -0.0027 | -0.09% | -0.0006 | -0.0031 | -0.17% | -116.38 | consistent_error_improvement |
| B_vs_D | alias_applied | hgb_poisson | 0.0030 | 0.16% | 0.0041 | 0.13% | 0.0008 | 0.0010 | 0.05% | 186.38 | consistent_error_degradation |
| C_vs_D | alias_applied | poisson_glm | -0.0742 | -4.01% | -0.1035 | -3.43% | -0.0197 | 0.1320 | 7.64% | -24898.50 | mixed_metric_tradeoff |
| C_vs_D | alias_applied | hgb_poisson | 0.0480 | 2.66% | 0.1665 | 5.62% | 0.0127 | 0.2323 | 13.26% | -18893.48 | consistent_error_degradation |
| B_vs_C | alias_applied | poisson_glm | 0.0721 | 4.05% | 0.1008 | 3.46% | 0.0191 | -0.1351 | -7.26% | 24782.12 | mixed_metric_tradeoff |
| B_vs_C | alias_applied | hgb_poisson | -0.0450 | -2.43% | -0.1624 | -5.20% | -0.0119 | -0.2314 | -11.67% | 19079.86 | consistent_error_improvement |
| A_vs_B | alias_withheld | poisson_glm | -0.0804 | -4.39% | -0.1390 | -4.63% | -0.0217 | 0.0870 | 5.06% | -20391.13 | mixed_metric_tradeoff |
| A_vs_B | alias_withheld | hgb_poisson | 0.0417 | 2.34% | 0.1497 | 5.08% | 0.0113 | 0.2489 | 14.47% | -20891.14 | consistent_error_degradation |
| A_vs_C | alias_withheld | poisson_glm | -0.0004 | -0.02% | -0.0031 | -0.10% | -0.0001 | -0.0011 | -0.06% | -66.70 | consistent_error_improvement |
| A_vs_C | alias_withheld | hgb_poisson | -0.0041 | -0.23% | -0.0115 | -0.39% | -0.0011 | 0.0178 | 1.04% | -1740.46 | mixed_metric_tradeoff |
| A_vs_D | alias_withheld | poisson_glm | -0.0825 | -4.50% | -0.1416 | -4.72% | -0.0223 | 0.0842 | 4.90% | -20496.83 | mixed_metric_tradeoff |
| A_vs_D | alias_withheld | hgb_poisson | 0.0417 | 2.34% | 0.1434 | 4.86% | 0.0113 | 0.2428 | 14.11% | -20370.33 | consistent_error_degradation |
| B_vs_D | alias_withheld | poisson_glm | -0.0021 | -0.12% | -0.0026 | -0.09% | -0.0006 | -0.0027 | -0.15% | -105.70 | consistent_error_improvement |
| B_vs_D | alias_withheld | hgb_poisson | -0.0000 | -0.00% | -0.0064 | -0.21% | -0.0000 | -0.0061 | -0.31% | 520.81 | consistent_error_improvement |
| C_vs_D | alias_withheld | poisson_glm | -0.0821 | -4.48% | -0.1384 | -4.62% | -0.0222 | 0.0853 | 4.96% | -20430.13 | mixed_metric_tradeoff |
| C_vs_D | alias_withheld | hgb_poisson | 0.0458 | 2.57% | 0.1548 | 5.27% | 0.0124 | 0.2250 | 12.94% | -18629.87 | consistent_error_degradation |
| B_vs_C | alias_withheld | poisson_glm | 0.0800 | 4.57% | 0.1358 | 4.74% | 0.0216 | -0.0880 | -4.87% | 20324.43 | mixed_metric_tradeoff |
| B_vs_C | alias_withheld | hgb_poisson | -0.0458 | -2.51% | -0.1612 | -5.20% | -0.0124 | -0.2310 | -11.73% | 19150.67 | consistent_error_improvement |

### 5.2 City-day comparisons (all 16 combinations)

| Comparison | Scenario | Family | ΔMAE | ΔMAE % | ΔRMSE | ΔRMSE % | ΔWAPE | ΔPD | ΔPD % | ΔBias total | Trade-off |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A_vs_B | alias_applied | poisson_glm | 67.1816 | 80.70% | 71.6788 | 63.11% | 0.0899 | 29.8908 | 188.98% | -24834.03 | consistent_error_degradation |
| A_vs_B | alias_applied | hgb_poisson | 95.2193 | 93.63% | 95.8157 | 69.97% | 0.1275 | 54.2888 | 231.85% | -20509.66 | consistent_error_degradation |
| A_vs_C | alias_applied | poisson_glm | 0.1313 | 0.16% | -1.4489 | -1.28% | 0.0002 | -0.1799 | -1.14% | -51.92 | mixed_metric_tradeoff |
| A_vs_C | alias_applied | hgb_poisson | 14.2576 | 14.02% | 15.4209 | 11.26% | 0.0191 | 7.7040 | 32.90% | -1429.80 | consistent_error_degradation |
| A_vs_D | alias_applied | poisson_glm | 67.0200 | 80.51% | 70.6785 | 62.23% | 0.0897 | 29.3774 | 185.74% | -24950.42 | consistent_error_degradation |
| A_vs_D | alias_applied | hgb_poisson | 93.9009 | 92.33% | 94.9378 | 69.33% | 0.1257 | 56.0545 | 239.39% | -20323.28 | consistent_error_degradation |
| B_vs_D | alias_applied | poisson_glm | -0.1616 | -0.11% | -1.0002 | -0.54% | -0.0002 | -0.5134 | -1.12% | -116.38 | consistent_error_improvement |
| B_vs_D | alias_applied | hgb_poisson | -1.3185 | -0.67% | -0.8780 | -0.38% | -0.0018 | 1.7657 | 2.27% | 186.38 | mixed_metric_tradeoff |
| C_vs_D | alias_applied | poisson_glm | 66.8888 | 80.22% | 72.1274 | 64.33% | 0.0896 | 29.5573 | 189.02% | -24898.50 | consistent_error_degradation |
| C_vs_D | alias_applied | hgb_poisson | 79.6433 | 68.68% | 79.5169 | 52.19% | 0.1066 | 48.3505 | 155.37% | -18893.48 | consistent_error_degradation |
| B_vs_C | alias_applied | poisson_glm | -67.0504 | -44.57% | -73.1277 | -39.48% | -0.0898 | -30.0707 | -65.79% | 24782.12 | consistent_error_improvement |
| B_vs_C | alias_applied | hgb_poisson | -80.9618 | -41.11% | -80.3948 | -34.54% | -0.1084 | -46.5848 | -59.95% | 19079.86 | consistent_error_improvement |
| A_vs_B | alias_withheld | poisson_glm | 46.4984 | 56.96% | 50.6336 | 45.40% | 0.0635 | 19.3658 | 124.82% | -20391.13 | consistent_error_degradation |
| A_vs_B | alias_withheld | hgb_poisson | 97.5017 | 97.90% | 97.8419 | 72.65% | 0.1331 | 56.1406 | 244.25% | -20891.14 | consistent_error_degradation |
| A_vs_C | alias_withheld | poisson_glm | -0.1823 | -0.22% | -1.4638 | -1.31% | -0.0002 | -0.1791 | -1.15% | -66.70 | consistent_error_improvement |
| A_vs_C | alias_withheld | hgb_poisson | 16.2871 | 16.35% | 16.2230 | 12.05% | 0.0222 | 8.6657 | 37.70% | -1740.46 | consistent_error_degradation |
| A_vs_D | alias_withheld | poisson_glm | 46.5046 | 56.97% | 49.5596 | 44.44% | 0.0635 | 18.9152 | 121.91% | -20496.83 | consistent_error_degradation |
| A_vs_D | alias_withheld | hgb_poisson | 93.7348 | 94.11% | 95.0946 | 70.61% | 0.1280 | 56.3980 | 245.37% | -20370.33 | consistent_error_degradation |
| B_vs_D | alias_withheld | poisson_glm | 0.0062 | 0.00% | -1.0740 | -0.66% | 0.0000 | -0.4506 | -1.29% | -105.70 | mixed_metric_tradeoff |
| B_vs_D | alias_withheld | hgb_poisson | -3.7669 | -1.91% | -2.7473 | -1.18% | -0.0051 | 0.2574 | 0.33% | 520.81 | mixed_metric_tradeoff |
| C_vs_D | alias_withheld | poisson_glm | 46.6869 | 57.32% | 51.0233 | 46.36% | 0.0637 | 19.0943 | 124.51% | -20430.13 | consistent_error_degradation |
| C_vs_D | alias_withheld | hgb_poisson | 77.4478 | 66.83% | 78.8716 | 52.27% | 0.1057 | 47.7322 | 150.81% | -18629.87 | consistent_error_degradation |
| B_vs_C | alias_withheld | poisson_glm | -46.6807 | -36.43% | -52.0973 | -32.13% | -0.0637 | -19.5449 | -56.03% | 20324.43 | consistent_error_improvement |
| B_vs_C | alias_withheld | hgb_poisson | -81.2147 | -41.21% | -81.6189 | -35.10% | -0.1109 | -47.4749 | -60.00% | 19150.67 | consistent_error_improvement |

### 5.3 Comparison interpretation and consistency

- **A vs B (incremental OSM): mixed and largely unfavorable.** Poisson B lowers ward-day MAE/RMSE/WAPE by 3.9%–4.4%, but worsens ward-day Poisson deviance by 5.1%–7.8% and city-day MAE by 57%–81%. HGB B worsens all error metrics and Poisson deviance at both ward-day and city-day levels. Bias becomes strongly negative for all B models. City-month/ward-month results confirm the degradation (e.g., B Poisson city-month WAPE 0.155–0.187 vs A Poisson 0.034–0.037).
- **A vs C (incremental weather): essentially neutral for Poisson, worse for HGB at city level.** Poisson ward-day differences are near zero (|MAE %| ≤ 0.02% but slightly negative; Poisson deviance −0.06%). C Poisson city-day is slightly better in RMSE/Poisson deviance but slightly worse in MAE/WAPE depending on scenario; city-month WAPE improves 8.7%–8.8%. HGB C improves ward-day MAE by 0.2%–0.3% but worsens ward-day Poisson deviance by 0.6%–1.0% and city-day MAE by 14%–16%; city-month HGB degrades.
- **A vs D (combined OSM + weather): mirrors A vs B, not an additive win.** D Poisson retains B's small ward-day MAE/WAPE gain but worsens Poisson deviance (+4.9%–7.6%) and city-level errors; D HGB degrades badly. Adding weather does not repair B's aggregate underprediction.
- **B vs D (incremental weather given OSM): small and mixed.** Ward-day Poisson improves slightly (−0.12% MAE, −0.15% to −0.17% Poisson deviance), while HGB changes are negligible to slightly worse; city-day results are mixed by family/scenario. City-month shows small Poisson WAPE worsening/trade-off and HGB improvement. This is not a robust weather gain.
- **C vs D (incremental OSM given weather): mirrors A vs B.** D Poisson ward-day MAE improves 4.0%–4.5% relative to C but Poisson deviance worsens 4.9%–7.6%, and city-level errors degrade sharply. HGB D degrades all metrics. The OSM-associated city-level/calibration penalty persists after weather features are present.
- **B vs C (relative OSM vs weather contribution): metric-dependent reversal.** For Poisson, B has lower ward-day MAE/RMSE/WAPE than C, but C has better Poisson deviance and far better city-level errors/bias. For HGB, C has lower MAE/RMSE/WAPE than B, but B has better Poisson deviance at city-month and some aggregate slices. This demonstrates that "best experiment" depends on the loss function and aggregation level.
- **Consistency across the four scenario×family cells (primary contexts):** Poisson deviance shows consistent degradation for `A_vs_B`, `A_vs_D`, and `C_vs_D` across all primary aggregation levels, and consistent improvement for `B_vs_C`. For the remaining comparisons, `A_vs_C` Poisson deviance is mixed at `ward_day_all`, `city_day_all`, and `city_month_all`, but is `consistent_degradation` at `ward_month_all`; `B_vs_D` Poisson deviance is mixed at `ward_day_all` and `city_day_all`, but is `consistent_improvement` at `city_month_all` and `ward_month_all` (the effects are small). MAE/WAPE are often "mixed" between families because Poisson B/D gains in ward-day MAE contrast with HGB losses. The comparison CSV records these consistency labels per context.
- **Bias changes:** A has small positive bias (+0.8% to +0.9%); B/D move to −15% to −26%. C remains close to A (+0.8% to +0.9%). In the alias-ward subset, B/D Poisson slightly improve alias-ward WAPE relative to A, but that subset (2 of 198 wards; 2,469 of 126,972 actuals, 1.9%) cannot offset the aggregate calibration degradation.

## 6. Per-ward and demand diagnostics

### 6.1 Demand-level ward-day slices (all 16 combinations, `alias_applied`; withheld has the same pattern)

| Slice | Units | Actual sum | Mean MAE | Range MAE | Mean Poisson dev. | Mean bias total |
|---|---:|---:|---:|---:|---:|---:|
| Zero actual (`actual == 0`) | 5,997 | 0 | 1.159 | 1.018–1.327 | 2.317 | +6,949 |
| Positive actual (`actual > 0`) | 27,663 | 126,972 | 1.968 | 1.917–2.035 | 1.724 | −24,038 |
| High demand (`actual >= 10`) | 3,210 | 47,284 | 5.610 | 5.132–6.493 | 5.099 | −13,316 |
| Lower demand (`actual < 10`) | 30,450 | 79,688 | 1.425 | 1.366–1.507 | 1.485 | −3,773 |

- On **zero-demand ward-days**, A Poisson predicts moderate positive values (MAE 1.271; bias +7,620), B/D Poisson reduces this error (MAE about 1.03) and bias, while HGB variants have zero-demand MAE 1.02–1.33. Zero-demand WAPE and bias % are undefined (`actual_sum = 0`) and are left blank/NaN; MAE, RMSE, and Poisson deviance are reported.
- On **positive-demand ward-days**, A Poisson has MAE 1.979 (applied) and A HGB 1.918; B/D models have higher MAE (about 1.94–2.04) and much larger underprediction on HGB. The ward-day aggregate MAE gain of B/D Poisson over A comes mainly from zero-demand rows, not from improved positive-demand or high-demand accuracy.
- On **high-demand ward-days (`actual >= 10`)**, A Poisson MAE 5.132 / WAPE 34.8% / bias −8.1%; A HGB MAE 5.634 / WAPE 38.3% / bias −35.1%. B/D HGB has MAE 6.42–6.49 and bias about −41% to −42%; B/D Poisson has MAE 5.11–5.24 and bias about −25% to −28% across scenarios (applied about −28%, withheld about −25%). HGB's high-demand underprediction is a dominant source of its city-level error.
- **Actual-count bins** (applied): MAE rises monotonically with the actual count bin, from about 0.71 in `0 < actual <= 1` to 8.71 in `actual > 15` on average; high actual bins are severely underpredicted for HGB and B/D (e.g., `16+` bias: A HGB −45.8%, B/D HGB about −48% to −49%; A Poisson −14.9%, B/D Poisson about −32% to −35%). All 968 `16+` ward-days represent 20,445 complaints (16.1% of total) and are a key high-demand segment.

### 6.2 City-day slices (frozen training p95 thresholds)

- The frozen train-only p95 thresholds are **455.8** (`alias_applied`) and **448.0** (`alias_withheld`). On test, **160 of 170 city-days** are at or above the applied threshold (160/170 withheld); the 10 below-threshold days have 4,112 actuals under `alias_applied` and 4,032 under `alias_withheld`. There are **zero** city-days with zero actuals, unlike validation (4 zero-city days under each scenario).
- On high city-demand days (`>= p95`), A Poisson has MAE 81.4 (applied), WAPE 10.6%, Poisson deviance 14.74, bias −44.7 (−0.04% of actual); D Poisson has MAE 156.9, WAPE 20.4%, Poisson deviance 47.50, bias −24,050 (−19.6%). On the 10 below-threshold city-days, A Poisson has MAE 112.7 and positive bias +1,127 (+27.4%), whereas D Poisson has MAE 44.4 with small bias; thus the aggregate story is not simply "always over/underpredict" — errors shift across regimes. HGB underprediction on high city-demand days is large (A HGB bias −12,924, −10.5%; D HGB −32,437, −26.4%).
- **Zero-city-day analysis:** independent of the 2024 outage dates, both scenarios have `n_zero_days = 0`, so zero-day MAE/RMSE/Poisson deviance/share-of-error fields are `NaN`/0 and no zero-day correction or exclusion is warranted. Primary metrics include all 170 dates. The 2024 outage-date list is disjoint from the 2025 test period.

### 6.3 Alias-ward diagnostics

- Under `alias_applied`, wards 3 and 65 have 2,469 actuals (1.94% of total; ward 3 = 2,114, ward 65 = 355). A Poisson alias-ward MAE is 2.890 (WAPE 39.8%, bias +12.9%); A HGB MAE 2.666 (WAPE 36.7%, bias −15.5%). B/D Poisson lower alias-ward MAE to 2.519–2.529 (WAPE 34.7%–34.8%) with bias about −6.1%; B/D HGB alias-ward MAE 2.854–2.866 (WAPE 39.3%–39.5%) with bias −25.4% to −26.6%.
- Under `alias_withheld`, alias wards 3/65 have **zero actuals**; HGB models predict near zero (MAE 0.005–0.011; bias 1.6–3.8 total) and Poisson models predict small positive values (MAE 0.350–0.505; bias 119–172 total). No alias information was transferred into other wards: other-ward actual totals are exactly equal across scenarios (124,503) and `other_wards` diagnostics are correspondingly very similar.
- The alias scenarios remain separate throughout; no observations were removed, and `alias_applied`/`alias_withheld` were never combined or substituted in metrics.

### 6.4 Residual, calibration, and worst-case diagnostics

- **Residual distribution (prediction − actual, ward-day):** A Poisson has mean +0.032 and median +0.179 (applied), 45.9% underprediction and 54.1% overprediction; A HGB mean −0.364 and median +0.125, 47.5% underprediction. B/D models shift to strongly negative residuals (means −0.71 to −0.97; median −0.26 to −0.36) and 56%–58% underprediction. Tail extremes are driven by rare high-demand ward-days: A Poisson min residual −81.1, max +30.6; A HGB min −86.4, max +20.5. The `pct_exact` field is 0 because predictions are continuous; zero-actual exactness is not a meaningful calibration target.
- **Calendar patterns:** Across all 16 combinations, mean ward-day MAE is highest on Monday/Tuesday/Wednesday (~1.92–1.94) and lowest on Sunday (1.494), while WAPE is higher on Sunday (0.570) and Saturday (0.485) due to lower Sunday demand. Monthly mean MAE rises from 1.59 in January to 2.36 in June, reflecting rising demand and the high-demand June dates (17 test dates have city total ≥1,000, 11 ≥1,200; June includes 19 days and several of the largest days). A Poisson tracks monthly level reasonably (e.g., applied January bias +0.5%, May +8.4%, June +2.0%), while B/D HGB and Poisson systematically underpredict every month (applied June D Poisson −22.2%, B HGB −30.9%). June has only 19 test days but disproportionately high demand, so monthly comparisons are based on 19 days for June.
- **Worst wards:** Ward 25 has the highest MAE for every experiment/family/scenario (A Poisson applied MAE 8.92, WAPE 48%, bias +33%; B/D Poisson MAE about 6.0, bias near 0; B/D HGB remains high). Ward 194 and ward 129/150 are other high-error wards for A/C Poisson; B/D redistribute errors toward other wards (e.g., ward 194 remains difficult). Ward 25's actual total is 3,128 over 170 days; its extreme days include `2025-02-07` actual 77 vs A Poisson prediction 17.6.
- **Worst city dates:** `2025-05-19` is the worst city day for A/B/C/D Poisson applied (actual 1,529; A prediction 968, B 758, D 797; underprediction 33%–50%). `2025-06-13` (actual 1,431) and `2025-06-11` (1,377) are also severe underprediction days. `2025-01-23` is the worst single ward-day for A/B/C/D Poisson applied: ward 194 actual 93 vs predictions 8.3–11.9 (error 81–85). `2025-04-03` ward 197 actual 72 vs predictions 4.8–5.5. These extreme observations were retained; they are unusual but valid counts and their presence is reported, not removed.
- **Aggregate totals check:** Every model's total prediction is exactly the sum of its saved row-level predictions; actual totals equal 126,972 (`alias_applied`) and 124,503 (`alias_withheld`) at all levels, confirming proper aggregation across ward-day, city-day, city-month, and ward-month. `actual_sum` is identical across models within scenario/level; comparison rows verify matching unit counts and actual sums.

## 7. Validation-versus-test comparison

The comparison uses frozen validation metrics/diagnostics (`2024-01-01`..`2024-12-31`, 366 days, 72,468 ward-days; 4 zero-city days per scenario) against the 2025 test period (170 days, 33,660 ward-days; 0 zero-city days). No validation or test configuration was changed. Full outputs: `phase_f2_test_vs_validation_metrics.csv` (64 rows), `phase_f2_test_vs_validation_ranking.csv` (80 rows), `phase_f2_test_vs_validation_per_ward.csv` (3,168 rows), and `phase_f2_test_vs_validation_slices.csv` (128 rows).

### 7.1 Ward-day validation vs test (all 16 combinations)

| Scenario | Exp | Family | Val MAE | Test MAE | ΔMAE | Val WAPE | Test WAPE | ΔWAPE | Val PD | Test PD | ΔPD | Val bias total | Test bias total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 1.625 | 1.853 | +0.228 | 0.569 | 0.491 | -0.078 | 1.780 | 1.728 | -0.053 | 578.6 | 1081.9 |
| alias_applied | A | hgb_poisson | 1.582 | 1.813 | +0.231 | 0.554 | 0.481 | -0.073 | 1.759 | 1.742 | -0.017 | -11776.6 | -12235.6 |
| alias_applied | B | poisson_glm | 1.558 | 1.780 | +0.222 | 0.545 | 0.472 | -0.073 | 1.801 | 1.862 | +0.060 | -26454.2 | -23752.1 |
| alias_applied | B | hgb_poisson | 1.561 | 1.852 | +0.291 | 0.546 | 0.491 | -0.055 | 1.830 | 1.983 | +0.153 | -36284.5 | -32745.3 |
| alias_applied | C | poisson_glm | 1.627 | 1.853 | +0.226 | 0.569 | 0.491 | -0.078 | 1.773 | 1.727 | -0.047 | 2468.5 | 1030.0 |
| alias_applied | C | hgb_poisson | 1.577 | 1.807 | +0.230 | 0.552 | 0.479 | -0.073 | 1.742 | 1.752 | +0.010 | -9840.0 | -13665.4 |
| alias_applied | D | poisson_glm | 1.556 | 1.778 | +0.222 | 0.545 | 0.471 | -0.073 | 1.786 | 1.858 | +0.073 | -24469.5 | -23868.5 |
| alias_applied | D | hgb_poisson | 1.554 | 1.855 | +0.301 | 0.544 | 0.492 | -0.052 | 1.789 | 1.984 | +0.195 | -32008.7 | -32558.9 |
| alias_withheld | A | poisson_glm | 1.608 | 1.832 | +0.224 | 0.572 | 0.495 | -0.077 | 1.770 | 1.720 | -0.050 | 906.9 | 1099.6 |
| alias_withheld | A | hgb_poisson | 1.560 | 1.785 | +0.225 | 0.555 | 0.482 | -0.073 | 1.738 | 1.720 | -0.018 | -11819.5 | -11983.4 |
| alias_withheld | B | poisson_glm | 1.546 | 1.752 | +0.206 | 0.550 | 0.474 | -0.077 | 1.778 | 1.807 | +0.029 | -21321.8 | -19291.5 |
| alias_withheld | B | hgb_poisson | 1.541 | 1.826 | +0.286 | 0.548 | 0.494 | -0.054 | 1.811 | 1.969 | +0.158 | -36428.6 | -32874.6 |
| alias_withheld | C | poisson_glm | 1.610 | 1.832 | +0.222 | 0.573 | 0.495 | -0.078 | 1.763 | 1.719 | -0.044 | 2752.4 | 1032.9 |
| alias_withheld | C | hgb_poisson | 1.552 | 1.781 | +0.228 | 0.552 | 0.481 | -0.071 | 1.718 | 1.738 | +0.020 | -10253.3 | -13723.9 |
| alias_withheld | D | poisson_glm | 1.545 | 1.750 | +0.205 | 0.550 | 0.473 | -0.077 | 1.765 | 1.804 | +0.040 | -19385.6 | -19397.2 |
| alias_withheld | D | hgb_poisson | 1.532 | 1.826 | +0.294 | 0.545 | 0.494 | -0.051 | 1.767 | 1.963 | +0.196 | -31075.8 | -32353.8 |

**Interpretation:** Test mean ward-day actuals are materially higher than validation (3.77 vs 2.86 applied; 3.70 vs 2.81 withheld), which raises absolute MAE for every model while lowering WAPE. In relative terms, A models and A/C Poisson preserve or improve ward-day WAPE and Poisson deviance; C HGB improves WAPE slightly but its Poisson deviance worsens slightly; B/D models improve WAPE but their Poisson deviance worsens moderately, consistent with their increased underprediction on test. Validation improvements of B/D Poisson in absolute ward-day error persist (they remain lowest-MAE/RMSE/WAPE), but their validation-time calibration advantage does not: bias becomes much more negative.

### 7.2 City-day validation vs test

| Scenario | Exp | Family | Val MAE | Test MAE | ΔMAE | Val WAPE | Test WAPE | ΔWAPE | Val PD | Test PD | ΔPD | Val bias total | Test bias total |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| alias_applied | A | poisson_glm | 92.981 | 83.249 | -9.732 | 0.164 | 0.111 | -0.053 | 36.891 | 15.817 | -21.074 | 578.6 | 1081.9 |
| alias_applied | A | hgb_poisson | 89.281 | 101.701 | +12.421 | 0.158 | 0.136 | -0.022 | 36.451 | 23.416 | -13.035 | -11776.6 | -12235.6 |
| alias_applied | B | poisson_glm | 104.583 | 150.431 | +45.848 | 0.185 | 0.201 | +0.017 | 45.004 | 45.708 | +0.704 | -26454.2 | -23752.1 |
| alias_applied | B | hgb_poisson | 121.545 | 196.921 | +75.375 | 0.215 | 0.264 | +0.049 | 54.213 | 77.704 | +23.491 | -36284.5 | -32745.3 |
| alias_applied | C | poisson_glm | 91.463 | 83.380 | -8.083 | 0.162 | 0.112 | -0.050 | 35.514 | 15.637 | -19.878 | 2468.5 | 1030.0 |
| alias_applied | C | hgb_poisson | 89.629 | 115.959 | +26.330 | 0.158 | 0.155 | -0.003 | 35.750 | 31.120 | -4.630 | -9840.0 | -13665.4 |
| alias_applied | D | poisson_glm | 101.591 | 150.269 | +48.678 | 0.180 | 0.201 | +0.022 | 41.958 | 45.194 | +3.237 | -24469.5 | -23868.5 |
| alias_applied | D | hgb_poisson | 115.674 | 195.602 | +79.928 | 0.205 | 0.262 | +0.057 | 48.533 | 79.470 | +30.938 | -32008.7 | -32558.9 |
| alias_withheld | A | poisson_glm | 92.299 | 81.637 | -10.662 | 0.166 | 0.111 | -0.054 | 36.623 | 15.515 | -21.108 | 906.9 | 1099.6 |
| alias_withheld | A | hgb_poisson | 88.197 | 99.596 | +11.400 | 0.159 | 0.136 | -0.023 | 36.271 | 22.984 | -13.286 | -11819.5 | -11983.4 |
| alias_withheld | B | poisson_glm | 97.483 | 128.135 | +30.652 | 0.175 | 0.175 | -0.000 | 41.314 | 34.881 | -6.433 | -21321.8 | -19291.5 |
| alias_withheld | B | hgb_poisson | 121.415 | 197.098 | +75.683 | 0.218 | 0.269 | +0.051 | 54.277 | 79.125 | +24.848 | -36428.6 | -32874.6 |
| alias_withheld | C | poisson_glm | 90.776 | 81.455 | -9.321 | 0.163 | 0.111 | -0.052 | 35.282 | 15.336 | -19.946 | 2752.4 | 1032.9 |
| alias_withheld | C | hgb_poisson | 88.385 | 115.884 | +27.498 | 0.159 | 0.158 | -0.001 | 35.295 | 31.650 | -3.644 | -10253.3 | -13723.9 |
| alias_withheld | D | poisson_glm | 94.600 | 128.142 | +33.541 | 0.170 | 0.175 | +0.005 | 38.650 | 34.430 | -4.220 | -19385.6 | -19397.2 |
| alias_withheld | D | hgb_poisson | 113.200 | 193.331 | +80.131 | 0.203 | 0.264 | +0.061 | 47.255 | 79.382 | +32.127 | -31075.8 | -32353.8 |

**City/day and month effects:** A Poisson and C Poisson city-day errors decreased substantially on test (A applied MAE −9.7, PD −21.1), partly because validation had four zero-city days with very large errors and test has none. C HGB also lowers city-day PD despite higher MAE. In contrast, B/D models worsen city-day MAE by 30.7–80.1 and Poisson deviance by up to 32.1 despite the absence of zero-city test days; this is a genuine high-demand/calibration failure rather than a zero-day artifact. City-month and ward-month comparisons show the same: A/C models retain low monthly WAPE and improve/roughly preserve city-month PD, whereas B/D models have much larger monthly errors and higher Poisson deviance than validation. Full city-month and ward-month validation-vs-test rows are in `phase_f2_test_vs_validation_metrics.csv`.

### 7.3 Ranking changes from validation to test

- **Ward-day, Poisson GLM:** D remains best for MAE/RMSE/WAPE in both periods; C remains best for Poisson deviance. Best absolute-bias model changes from A to C. Ranks of A/B/C/D are otherwise stable for error metrics, but A falls from rank 3 to rank 4 on MAE/RMSE/WAPE relative to B/D while C's bias rank changes.
- **Ward-day, HGB-Poisson:** Best MAE/WAPE changes from **D (validation) to C (test)**; best Poisson deviance changes from **C to A**; best absolute bias changes from **C to A**. C remains best RMSE. This is a substantive ranking reversal among frozen HGB models.
- **City-day and monthly levels:** Best-MAE city-day changes from C to A for Poisson, and multiple HGB city-day bests shift from C to A (RMSE, PD, absolute bias); city-month bests shift for both families (e.g., Poisson best RMSE/PD/bias A→C; HGB best MAE/RMSE/WAPE/bias C→A); ward-month best bias changes A→C for both families. In total, `best_changed=True` occurs in 39 of 80 scenario×family×level×metric ranking rows, concentrated in bias and city/month aggregation.
- **Effect persistence:** B/D Poisson's relative ward-day MAE/WAPE advantage persists from validation to test, but its bias and Poisson-deviance advantages do not. Poisson C/A differences remain very small in both periods; HGB C/A differences are modest at ward-day level but larger at city level on test. No frozen model's validation ranking can be treated as stable across all aggregation levels, metrics, and test conditions.
- **Per-ward persistence:** All 16 combinations have 153–164 of 198 wards with higher MAE on test than validation (only 34–45 wards improve). Mean ward-level ΔMAE ranges +0.205 to +0.301, and median ΔMAE +0.13 to +0.19. Even when aggregate WAPE improves, spatial error worsens almost everywhere because demand is higher in 2025.
- **Slice persistence:** On ward-day high-demand (`>=10`) slices, test MAE is lower than validation for 14 of 16 combinations (mean ΔMAE −0.32) and test Poisson deviance is lower for all 16 (mean ΔPD −1.57). Lower-demand (`<10`) and positive slices have higher MAE for all 16 (mean ΔMAE +0.10 and +0.24 respectively), while the zero-actual slice is mixed (MAE higher for 8 of 16; mean ΔMAE +0.02). On city-day high-demand days, mean MAE increases +12.2 (lower for 6 of 16; Poisson A/C test MAE decreases, B/D and HGB increase) while mean PD is near unchanged (mean ΔPD −0.06; lower for 10 of 16); below-p95 city days have mean MAE +5.2 (lower for 8 of 16) but mean PD −24.1 (lower for all 16, better relative calibration on low days). These shifts reflect a different demand mix, not model revisions.
- **Weather-specific validation persistence:** Validation already showed near-tiny C-vs-A differences. On test, C remains nearly tied with A for Poisson and generally worse for HGB at city level. D-vs-B differences remain small/mixed. The data do not support a persistent weather-driven improvement across model families or aggregation levels.

## 8. Spatial findings

- **Test spatial dispersion:** For applied Poisson GLMs, per-ward MAE ranges from 0.60–0.61 (best) to 8.92 (A) or 6.04 (B/D); median ward MAE ≈1.43–1.48, standard deviation ≈0.96–1.24. HGB models have slightly narrower range for B/D (MAE max ~7.37–7.59, vs ~8.01 for A) but worse high-demand errors. Every experiment has the same worst ward, **ward 25**, indicating a genuinely difficult high-demand location rather than one model's isolated artifact.
- **Worst/best wards:** Ward 25 (actual 3,128; A Poisson MAE 8.92, WAPE 48%) is worst for all combinations. Ward 95 is the lowest-MAE ward for applied A/baseline-like models; under withheld, wards 3/65 have near-zero MAE for HGB because their actuals are zero, which is an alias-withholding artifact rather than genuine predictive skill. Other high-error wards include 129, 194, and 150; B/D Poisson reduce ward 25's MAE (to ~6.0) but shift relative error to other wards and do not reduce aggregate bias.
- **Alias wards spatially:** Applied alias wards 3/65 behave as high-demand/low-count wards with substantial errors (ward 3 actual 2,114 over 170 days; A Poisson MAE 4.47, A HGB 4.02; ward 65 actual 355; A Poisson/HGB MAE ~1.31). B/D Poisson reduce ward 3 MAE (to ~3.75) but ward 65 MAE remains ~1.30. Withheld alias wards are zero and HGB predictions are near zero; Poisson predictions are small positive.
- **Spatial validation-to-test changes:** Per-ward test-vs-validation MAE worsens on 153–164 of 198 wards for every combination, with median ΔMAE around +0.13 to +0.19; spatial degradation is broad-based rather than limited to a handful of wards. The ward-3/65 alias wards show expected scenario differences: applied ward 3 MAE rises from validation to test (e.g., A Poisson 3.51→4.47; A HGB 3.34→4.02), while withheld alias wards stay near zero/small with negligible change. In test, ward 25 is the worst ward for all 16 combinations. In validation, the worst ward is ward 129 for 12 of 16 combinations, ward 150 for 2 of 16 combinations, and ward 85 for 2 of 16 combinations; ward 25 ranks fourth or fifth in validation, so it is a dominant test-period hotspot rather than a validation hotspot.
- **Spatial heterogeneity by experiment:** B/D's Poisson ward-day aggregate gain masks strong spatial unevenness: relative to A Poisson, B Poisson improves MAE on 100 of 198 wards under `alias_applied` (105 under `alias_withheld`) and worsens on 98 (93), with a large improvement at ward 25 (MAE 8.92→6.04 applied) offsetting widespread small degradations. Because OSM features are a single 2026 snapshot and static, any spatial association cannot be interpreted as a time-varying OSM effect; the observed pattern is also consistent with model-selection variance and feature distribution shift.

## 9. Weather findings

- **C vs A (weather-only experiment):** Poisson C is virtually identical to Poisson A on test (ward-day MAE difference −0.01% to −0.02%; RMSE −0.09% to −0.10%; Poisson deviance −0.06%; overall city-day MAE ±0.2%, overall city-day PD −1.1%). HGB C improves ward-day MAE by 0.2%–0.3% but worsens ward-day PD by 0.6%–1.0% and overall city-day MAE by 14%–16%/PD by 32.9%–37.7%. C Poisson has near-zero bias like A Poisson and does not show B/D's severe underprediction. On the high-demand city-day slice (`>= train p95`), `A_vs_C` Poisson-deviance changes are −0.79% in both scenarios whereas C HGB degrades strongly by +34.69% (applied) and +39.21% (withheld). Overall city-day `A_vs_C` PD changes are −1.14% (applied) and −1.15% (withheld) for Poisson and +32.90%/+37.70% for HGB, distinct from these high-demand-slice values.
- **D vs B (incremental weather given OSM):** Very small ward-day changes for Poisson (MAE −0.12%, PD −0.15% to −0.17%) and negligible/mixed HGB changes; city-day changes are small (−1.1% PD for applied Poisson but +2.3% for applied HGB; withheld Poisson −1.3%, HGB +0.3%). D does not remove B's aggregate calibration deficit.
- **Within-family comparison B vs C:** For Poisson, C is far better calibrated and has much lower city-level error and Poisson deviance than B, despite B's slightly lower ward-day MAE. For HGB, C has lower ward-day MAE than B but B has lower city-month Poisson deviance in some comparisons; no consistent weather dominance across families.
- **Period/feature interpretation:** The test period includes high-demand May/June days and no zero-city days. Weather features are historical lagged weather, not forecasts, and come from a single representative series. Weather-related features therefore cannot be interpreted as real-time forecast skill or as causal effects; their test association is weak, inconsistent across families/aggregations, and dominated by temporal demand patterns (monthly rising demand; severe high-demand spikes such as `2025-05-19` and June dates). No weather configuration was modified or retuned after test.

## 10. Limitations and interpretation

1. **Frozen, authorized one-time evaluation:** All 2025 test data were accessed only after preconditions passed, and no model was refit, tuned, recalibrated, or reselected. Test results are descriptive and must not be used to revise F2 configurations in this phase.
2. **OSM snapshot timing:** OSM features derive from a 2026 snapshot and are static across historical dates. They are not a time-matched 2025 OSM measure; spatial associations may reflect modern infrastructure patterns rather than conditions in 2025.
3. **Weather scope:** Weather features come from a single representative weather series and C/D use historical lagged weather features, not future weather forecasts. Results do not establish operational weather-forecast benefit or causal weather effects.
4. **Provisional alias wards:** Wards 3 and 65 are provisional aliases; their large applied error (especially ward 3) and near-zero withheld behavior are reported separately. Alias handling is not equivalent to confirmed boundary data.
5. **Single city/period:** Evaluation covers one Bengaluru test period (`2025-01-01`..`2025-06-19`, 170 days), with 198 wards and only 19 June days. Results may not generalize to other cities, seasons, years, or full-year calendar coverage.
6. **Demand regime differences:** Test mean demand is higher than validation and contains several extreme city-days (17 days with city total ≥1,000; max 1,529) and rare extreme ward-days (e.g., 93 complaints). Primary metrics retain all valid unusual observations; zero-city days were checked independently and none occurred in test. Comparisons with validation are affected by demand mix and by validation's four zero-city days.
7. **Metric dependence and trade-offs:** MAE, RMSE, WAPE, Poisson deviance, and bias measure different aspects; Poisson B/D's lower ward-day MAE coexists with worse Poisson deviance, severe underprediction, and much worse city-level error. No single metric or aggregation should be treated as a universal ranking.
8. **No statistical significance or causal claims:** Comparisons are descriptive point estimates on one test period without uncertainty intervals or significance tests; differences should not be overinterpreted, especially near-zero C-vs-A differences. All statements are predictive associations.

## 11. Final conclusion

The authorized Phase F2.3b test evaluation is **complete and integrity-verified**. The frozen F1 baseline (experiment A) and the near-equivalent C Poisson remain the strongest overall references on the 2025 test period for calibration, city-level accuracy, and Poisson deviance (with A Poisson and A HGB trading ward-day MAE against city-level/calibration performance). Adding OSM features (B/D) produces a metric-dependent trade-off: small Poisson ward-day MAE/RMSE/WAPE gains but worse Poisson deviance, severe aggregate underprediction, and substantially worse city-level error; HGB B/D worsens broadly. Adding weather features (C) is nearly neutral for Poisson and inconsistent/worse for HGB at city level, and incremental weather beyond OSM (D vs B) does not yield a robust improvement. Validation rankings do not fully persist to test, and test evaluation confirms that no frozen F2 model uniformly outperforms the F1 baseline. All required prediction files, metrics, comparisons, diagnostics, validation-vs-test tables, manifests, and integrity checks are saved under the paths listed in Section 2.4; no prior artifact was modified, and no configuration was revised.

