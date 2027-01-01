# Phase F2.3a — Training and Validation-Based Model Selection Report

**Phase:** F2.3a (training, validation-based selection, and configuration freeze only)  
**Freeze timestamp (UTC):** `2027-01-01T07:14:45+00:00`  
**Git branch:** `feature/daily-forecasting`  
**Git commit at training:** `6e5574e746e74509f63cede151a9a02b88b88f25`  
**Status:** FROZEN for future F2.3b validation; **F2.3b has not been started** and no 2025 test evaluation was performed.  
**F2.3a corrections:** Completeness/traceability corrections C1–C5 were completed on validation data only; frozen selections, candidate metrics, F1 artifacts, and F2.2 artifacts are unchanged. See `reports/forecasting/phase_f2_model_selection_corrections_report.md`.

## 1. Scope and key results

- Trained and evaluated all pre-registered B (F1 + OSM, 44 features), C (F1 + weather, 20 features), and D (F1 + OSM + weather, 53 features) candidates for both model families and both alias scenarios.
- Fitted only on the chronological training split and selected only on the 2024 validation split, using lowest validation ward-day mean Poisson deviance.
- Reused saved F1 experiment A validation results and model configurations without retraining, overwriting, or reselecting F1.
- 2025 test rows and test targets were excluded from loading, preprocessing, fitting, selection, diagnostics, and outputs.
- All 60 candidate runs completed successfully (60 ok, 0 failed); no fit warnings were recorded.
- Frozen 12 selected B/C/D configurations and saved 12 selected model artifacts. Experiment A references the 4 existing F1 selected configuration/target combinations.

## 2. Data splits, row counts, and test-data isolation

Data source files were the F2.2 feature datasets `models/f2/features_<alias>_<B|C|D>.csv.gz` with the F2 schema at `models/f2/feature_schema.json`.

| exp | train all rows | train usable rows | startup excluded | validation rows | test rows excluded | train usable dates | validation dates |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B | 281,754 | 276,210 | 5,544 | 72,468 | 33,660 | 2020-03-07..2023-12-31 | 2024-01-01..2024-12-31 |
| C | 281,754 | 276,210 | 5,544 | 72,468 | 33,660 | 2020-03-07..2023-12-31 | 2024-01-01..2024-12-31 |
| D | 281,754 | 276,210 | 5,544 | 72,468 | 33,660 | 2020-03-07..2023-12-31 | 2024-01-01..2024-12-31 |

The B, C, and D datasets have identical row counts for both alias scenarios. The training period is `2020-02-08` through `2023-12-31` (281,754 rows per file); the first 28 days (5,544 rows, 2020-02-08..2020-03-06) are excluded for 28-day history warm-up, leaving 276,210 usable training rows from `2020-03-07`. The validation period is `2024-01-01` through `2024-12-31` (72,468 rows per file). The 2025 test period (`2025-01-01`..`2025-06-19`) contains 33,660 rows per file; those rows were skipped before parsing target or feature values.

Isolation controls exercised by the pipeline and tests:

1. The loader reads only `date` and `split` metadata first to locate test lines and then skips those lines before parsing `target` or feature values. `test_target_values_loaded`, `test_features_loaded`, `test_predictions_generated`, and `test_metrics_computed` are all `false`.
2. `prepare_f2_modeling_frames` independently verifies split labels against the chronological F1 date bounds and rejects any 2025-dated row labeled train/validation.
3. Training and candidate selection reject out-of-bound training/validation dates and any `split == "test"` rows.
4. Saved F1 validation reference metrics were read using a validation-only line filter that skips non-validation (including 2025 test) rows before parsing their metric fields. F1 `metrics_overall.csv` test rows were not loaded into the experiment A reference.
5. Synthetic test fixtures place a non-numeric sentinel in test target cells; the F2.3a loader succeeds only because test lines are skipped, while a naive full-file target parse fails.

Validation units by aggregation level are 72,468 row-days (`ward_day`), 366 city-days (`city_day`), 12 city-months (`city_month`), and 2,376 ward-months (`ward_month`) per scenario.

## 3. Experiments and feature schemas

| Exp | Description | Feature count | Features / source |
| --- | --- | ---: | --- |
| A | F1 historical-only benchmark | 11 | Reused saved F1 model artifacts/config and validation metrics; not retrained |
| B | F1 + OSM | 44 | 11 F1 history/calendar + 33 static OSM features, `features_<alias>_B.csv.gz` |
| C | F1 + weather | 20 | 11 F1 history/calendar + 9 prior-only weather features, `features_<alias>_C.csv.gz` |
| D | F1 + OSM + weather | 53 | 11 F1 history/calendar + 33 OSM + 9 weather, `features_<alias>_D.csv.gz` |

Feature schema SHA-256: `e274379ed466ed950d99e340a49bd2658cb00cd26657f6d14ea32daa2da9ed54`. OSM features are joined on `ward_no`; weather features are joined on `date`. All weather features are prior-only (`t-1`, or `t-7..t-1` for 7-day means). Neither target column, the other alias target, alias/provisional flags, same-day weather source columns, nor full-period complaint aggregates are feature columns.

## 4. Preprocessing, seeds, and candidate grids

**Poisson GLM (`sklearn.linear_model.PoissonRegressor`):** F1 `log1p` + `StandardScaler` on the 8 history features; `is_weekend` passthrough; `OneHotEncoder(drop="first", handle_unknown="ignore")` on `day_of_week` and `month`; B/D add `log1p` + `StandardScaler` on the 33 OSM features; C/D add `StandardScaler` on temperature/humidity/wind weather features and `log1p` + `StandardScaler` on precipitation/precipitation-hours weather features. All preprocessing is fit on training rows only. `max_iter=1000`, `tol=1e-6`.

**HGB Poisson (`sklearn.ensemble.HistGradientBoostingRegressor`):** raw numeric features, `loss="poisson"`, `early_stopping=False`, `random_state=42`, categorical feature indices for `day_of_week` and `month` based on the experiment feature order (indices 8 and 9 in A/B/C/D because the F1 base features are first). No random shuffling is used.

| family | candidate id | parameters |
| --- | --- | --- |
| Poisson GLM | `alpha_0.01` | alpha=0.01, max_iter=1000, tol=1e-06 |
| Poisson GLM | `alpha_0.1` | alpha=0.1, max_iter=1000, tol=1e-06 |
| Poisson GLM | `alpha_1.0` | alpha=1.0, max_iter=1000, tol=1e-06 |
| Poisson GLM | `alpha_10.0` | alpha=10.0, max_iter=1000, tol=1e-06 |
| HGB Poisson | `base` | learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0 |
| HGB Poisson | `lr03_it500` | learning_rate=0.03, max_iter=500, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0 |
| HGB Poisson | `lr08_it250` | learning_rate=0.08, max_iter=250, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0 |
| HGB Poisson | `leaves63` | learning_rate=0.05, max_iter=400, max_leaf_nodes=63, min_samples_leaf=50, l2_regularization=1.0 |
| HGB Poisson | `leaf100_l2_5` | learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=5.0 |
| HGB Poisson | `leaf20` | learning_rate=0.05, max_iter=400, max_leaf_nodes=31, min_samples_leaf=20, l2_regularization=1.0 |

Selection metric for every configuration: **validation ward-day mean Poisson deviance** (lower is better). Candidate evaluation tie-break: pre-registered candidate order, with only a strictly lower deviance replacing the current best. Predicted values are clipped at zero before metric computation. All candidates were fit on the same training frames for their alias scenario and experiment.

## 5. Selected configurations and validation metrics

### 5.1 Selected configurations — ward-day validation (selection level)

| alias scenario | exp | model | selected config | Poisson dev. | MAE | RMSE | WAPE | actual total | pred total | bias total | bias mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alias_applied | A | poisson_glm | `alpha_0.01` | 1.780206 | 1.624854 | 2.774249 | 0.568796 | 207,016 | 207,594.63 | 578.63 | 0.007985 |
| alias_applied | A | hgb_poisson | `lr03_it500` | 1.759054 | 1.581702 | 2.694971 | 0.553690 | 207,016 | 195,239.39 | -11,776.61 | -0.162508 |
| alias_applied | B | poisson_glm | `alpha_0.01` | 1.801252 | 1.558272 | 2.669899 | 0.545488 | 207,016 | 180,561.77 | -26,454.23 | -0.365047 |
| alias_applied | B | hgb_poisson | `lr03_it500` | 1.830282 | 1.560698 | 2.727396 | 0.546338 | 207,016 | 170,731.50 | -36,284.50 | -0.500697 |
| alias_applied | C | poisson_glm | `alpha_0.01` | 1.773300 | 1.626682 | 2.776811 | 0.569436 | 207,016 | 209,484.48 | 2,468.48 | 0.034063 |
| alias_applied | C | hgb_poisson | `base` | 1.741862 | 1.576759 | 2.662588 | 0.551960 | 207,016 | 197,175.99 | -9,840.01 | -0.135784 |
| alias_applied | D | poisson_glm | `alpha_0.01` | 1.785710 | 1.556094 | 2.660836 | 0.544726 | 207,016 | 182,546.54 | -24,469.46 | -0.337659 |
| alias_applied | D | hgb_poisson | `lr03_it500` | 1.789465 | 1.554183 | 2.693809 | 0.544057 | 207,016 | 175,007.33 | -32,008.67 | -0.441694 |
| alias_withheld | A | poisson_glm | `alpha_0.01` | 1.769900 | 1.608458 | 2.760920 | 0.572414 | 203,632 | 204,538.85 | 906.85 | 0.012514 |
| alias_withheld | A | hgb_poisson | `lr03_it500` | 1.737988 | 1.559553 | 2.669808 | 0.555010 | 203,632 | 191,812.52 | -11,819.48 | -0.163099 |
| alias_withheld | B | poisson_glm | `alpha_0.01` | 1.778179 | 1.546410 | 2.647768 | 0.550332 | 203,632 | 182,310.21 | -21,321.79 | -0.294224 |
| alias_withheld | B | hgb_poisson | `base` | 1.810854 | 1.540551 | 2.705829 | 0.548247 | 203,632 | 167,203.43 | -36,428.57 | -0.502685 |
| alias_withheld | C | poisson_glm | `alpha_0.01` | 1.763162 | 1.610288 | 2.763970 | 0.573065 | 203,632 | 206,384.41 | 2,752.41 | 0.037981 |
| alias_withheld | C | hgb_poisson | `lr03_it500` | 1.718498 | 1.552355 | 2.637029 | 0.552448 | 203,632 | 193,378.72 | -10,253.28 | -0.141487 |
| alias_withheld | D | poisson_glm | `alpha_0.01` | 1.764570 | 1.545059 | 2.640885 | 0.549851 | 203,632 | 184,246.41 | -19,385.59 | -0.267505 |
| alias_withheld | D | hgb_poisson | `base` | 1.766690 | 1.532185 | 2.665562 | 0.545270 | 203,632 | 172,556.23 | -31,075.77 | -0.428821 |

Detailed selection rationale and parameter JSON are in `models/f2/selection/selected_configs.json` and `models/f2/selection/model_selection_summary.json`. All B/C/D candidates were selected by the lowest validation ward-day mean Poisson deviance; no tie-break was needed in the final results.

### 5.2 Selected models — all validation aggregation levels

| alias | exp | model | level | n units | actual | pred | MAE | RMSE | WAPE | Poisson dev. | bias total | bias mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alias_applied | A | hgb_poisson | city_day | 366 | 207,016 | 195,239.39 | 89.280571 | 141.910650 | 0.157846 | 36.450842 | -11,776.61 | -32.176524 |
| alias_applied | A | hgb_poisson | city_month | 12 | 207,016 | 195,239.39 | 1085.971669 | 1346.991888 | 0.062950 | 97.698539 | -11,776.61 | -981.383986 |
| alias_applied | A | hgb_poisson | ward_day | 72,468 | 207,016 | 195,239.39 | 1.581702 | 2.694971 | 0.553690 | 1.759054 | -11,776.61 | -0.162508 |
| alias_applied | A | hgb_poisson | ward_month | 2,376 | 207,016 | 195,239.39 | 9.756786 | 20.421747 | 0.111982 | 2.100139 | -11,776.61 | -4.956485 |
| alias_applied | A | poisson_glm | city_day | 366 | 207,016 | 207,594.63 | 92.981331 | 144.028744 | 0.164389 | 36.890867 | 578.63 | 1.580949 |
| alias_applied | A | poisson_glm | city_month | 12 | 207,016 | 207,594.63 | 918.052320 | 1329.812372 | 0.053216 | 86.895197 | 578.63 | 48.218931 |
| alias_applied | A | poisson_glm | ward_day | 72,468 | 207,016 | 207,594.63 | 1.624854 | 2.774249 | 0.568796 | 1.780206 | 578.63 | 0.007985 |
| alias_applied | A | poisson_glm | ward_month | 2,376 | 207,016 | 207,594.63 | 12.772162 | 27.013384 | 0.146591 | 3.056658 | 578.63 | 0.243530 |
| alias_applied | B | hgb_poisson | city_day | 366 | 207,016 | 170,731.50 | 121.545366 | 174.926685 | 0.214890 | 54.213062 | -36,284.50 | -99.137990 |
| alias_applied | B | hgb_poisson | city_month | 12 | 207,016 | 170,731.50 | 3023.708684 | 3348.551795 | 0.175274 | 654.745464 | -36,284.50 | -3023.708684 |
| alias_applied | B | hgb_poisson | ward_day | 72,468 | 207,016 | 170,731.50 | 1.560698 | 2.727396 | 0.546338 | 1.830282 | -36,284.50 | -0.500697 |
| alias_applied | B | hgb_poisson | ward_month | 2,376 | 207,016 | 170,731.50 | 16.145703 | 27.196237 | 0.185310 | 5.221953 | -36,284.50 | -15.271256 |
| alias_applied | B | poisson_glm | city_day | 366 | 207,016 | 180,561.77 | 104.582907 | 159.390471 | 0.184900 | 45.003509 | -26,454.23 | -72.279305 |
| alias_applied | B | poisson_glm | city_month | 12 | 207,016 | 180,561.77 | 2204.518796 | 2511.258529 | 0.127788 | 360.993325 | -26,454.23 | -2204.518796 |
| alias_applied | B | poisson_glm | ward_day | 72,468 | 207,016 | 180,561.77 | 1.558272 | 2.669899 | 0.545488 | 1.801252 | -26,454.23 | -0.365047 |
| alias_applied | B | poisson_glm | ward_month | 2,376 | 207,016 | 180,561.77 | 14.656323 | 22.205205 | 0.168216 | 4.689522 | -26,454.23 | -11.133933 |
| alias_applied | C | hgb_poisson | city_day | 366 | 207,016 | 197,175.99 | 89.628596 | 137.180118 | 0.158462 | 35.749632 | -9,840.01 | -26.885262 |
| alias_applied | C | hgb_poisson | city_month | 12 | 207,016 | 197,175.99 | 1016.613934 | 1327.930612 | 0.058930 | 110.253238 | -9,840.01 | -820.000483 |
| alias_applied | C | hgb_poisson | ward_day | 72,468 | 207,016 | 197,175.99 | 1.576759 | 2.662588 | 0.551960 | 1.741862 | -9,840.01 | -0.135784 |
| alias_applied | C | hgb_poisson | ward_month | 2,376 | 207,016 | 197,175.99 | 9.958242 | 19.448099 | 0.114294 | 2.107412 | -9,840.01 | -4.141417 |
| alias_applied | C | poisson_glm | city_day | 366 | 207,016 | 209,484.48 | 91.463301 | 140.475530 | 0.161705 | 35.514468 | 2,468.48 | 6.744493 |
| alias_applied | C | poisson_glm | city_month | 12 | 207,016 | 209,484.48 | 892.126320 | 1364.759720 | 0.051713 | 89.497706 | 2,468.48 | 205.707031 |
| alias_applied | C | poisson_glm | ward_day | 72,468 | 207,016 | 209,484.48 | 1.626682 | 2.776811 | 0.569436 | 1.773300 | 2,468.48 | 0.034063 |
| alias_applied | C | poisson_glm | ward_month | 2,376 | 207,016 | 209,484.48 | 12.879049 | 27.960621 | 0.147818 | 3.104840 | 2,468.48 | 1.038924 |
| alias_applied | D | hgb_poisson | city_day | 366 | 207,016 | 175,007.33 | 115.674367 | 163.486661 | 0.204510 | 48.532569 | -32,008.67 | -87.455388 |
| alias_applied | D | hgb_poisson | city_month | 12 | 207,016 | 175,007.33 | 2667.389346 | 2993.985470 | 0.154619 | 523.011276 | -32,008.67 | -2667.389346 |
| alias_applied | D | hgb_poisson | ward_day | 72,468 | 207,016 | 175,007.33 | 1.554183 | 2.693809 | 0.544057 | 1.789465 | -32,008.67 | -0.441694 |
| alias_applied | D | hgb_poisson | ward_month | 2,376 | 207,016 | 175,007.33 | 14.822645 | 25.275851 | 0.170125 | 4.382946 | -32,008.67 | -13.471663 |
| alias_applied | D | poisson_glm | city_day | 366 | 207,016 | 182,546.54 | 101.590852 | 153.295468 | 0.179611 | 41.957608 | -24,469.46 | -66.856442 |
| alias_applied | D | poisson_glm | city_month | 12 | 207,016 | 182,546.54 | 2039.121494 | 2317.365573 | 0.118201 | 307.629516 | -24,469.46 | -2039.121494 |
| alias_applied | D | poisson_glm | ward_day | 72,468 | 207,016 | 182,546.54 | 1.556094 | 2.660836 | 0.544726 | 1.785710 | -24,469.46 | -0.337659 |
| alias_applied | D | poisson_glm | ward_month | 2,376 | 207,016 | 182,546.54 | 14.264410 | 21.899779 | 0.163718 | 4.447749 | -24,469.46 | -10.298593 |
| alias_withheld | A | hgb_poisson | city_day | 366 | 203,632 | 191,812.52 | 88.196623 | 140.571662 | 0.158521 | 36.270580 | -11,819.48 | -32.293675 |
| alias_withheld | A | hgb_poisson | city_month | 12 | 203,632 | 191,812.52 | 1079.092285 | 1334.629733 | 0.063591 | 97.431112 | -11,819.48 | -984.957083 |
| alias_withheld | A | hgb_poisson | ward_day | 72,468 | 203,632 | 191,812.52 | 1.559553 | 2.669808 | 0.555010 | 1.737988 | -11,819.48 | -0.163099 |
| alias_withheld | A | hgb_poisson | ward_month | 2,376 | 203,632 | 191,812.52 | 9.722619 | 20.471565 | 0.113445 | 2.112838 | -11,819.48 | -4.974531 |
| alias_withheld | A | poisson_glm | city_day | 366 | 203,632 | 204,538.85 | 92.299221 | 142.362553 | 0.165895 | 36.623078 | 906.85 | 2.477737 |
| alias_withheld | A | poisson_glm | city_month | 12 | 203,632 | 204,538.85 | 916.025592 | 1331.328494 | 0.053981 | 88.564246 | 906.85 | 75.570989 |
| alias_withheld | A | poisson_glm | ward_day | 72,468 | 203,632 | 204,538.85 | 1.608458 | 2.760920 | 0.572414 | 1.769900 | 906.85 | 0.012514 |
| alias_withheld | A | poisson_glm | ward_month | 2,376 | 203,632 | 204,538.85 | 12.897901 | 27.475241 | 0.150494 | 3.312168 | 906.85 | 0.381672 |
| alias_withheld | B | hgb_poisson | city_day | 366 | 203,632 | 167,203.43 | 121.414870 | 173.557792 | 0.218226 | 54.276796 | -36,428.57 | -99.531611 |
| alias_withheld | B | hgb_poisson | city_month | 12 | 203,632 | 167,203.43 | 3035.714139 | 3360.062235 | 0.178894 | 671.217661 | -36,428.57 | -3035.714139 |
| alias_withheld | B | hgb_poisson | ward_day | 72,468 | 203,632 | 167,203.43 | 1.540551 | 2.705829 | 0.548247 | 1.810854 | -36,428.57 | -0.502685 |
| alias_withheld | B | hgb_poisson | ward_month | 2,376 | 203,632 | 167,203.43 | 16.220843 | 27.892054 | 0.189267 | 5.393656 | -36,428.57 | -15.331890 |
| alias_withheld | B | poisson_glm | city_day | 366 | 203,632 | 182,310.21 | 97.483096 | 151.244098 | 0.175212 | 41.314309 | -21,321.79 | -58.256260 |
| alias_withheld | B | poisson_glm | city_month | 12 | 203,632 | 182,310.21 | 1776.815940 | 2105.067511 | 0.104707 | 254.901664 | -21,321.79 | -1776.815940 |
| alias_withheld | B | poisson_glm | ward_day | 72,468 | 203,632 | 182,310.21 | 1.546410 | 2.647768 | 0.550332 | 1.778179 | -21,321.79 | -0.294224 |
| alias_withheld | B | poisson_glm | ward_month | 2,376 | 203,632 | 182,310.21 | 13.851649 | 21.166785 | 0.161623 | 4.378522 | -21,321.79 | -8.973818 |
| alias_withheld | C | hgb_poisson | city_day | 366 | 203,632 | 193,378.72 | 88.385283 | 135.746699 | 0.158860 | 35.294536 | -10,253.28 | -28.014413 |
| alias_withheld | C | hgb_poisson | city_month | 12 | 203,632 | 193,378.72 | 1042.154115 | 1323.410518 | 0.061414 | 110.144025 | -10,253.28 | -854.439592 |
| alias_withheld | C | hgb_poisson | ward_day | 72,468 | 203,632 | 193,378.72 | 1.552355 | 2.637029 | 0.552448 | 1.718498 | -10,253.28 | -0.141487 |
| alias_withheld | C | hgb_poisson | ward_month | 2,376 | 203,632 | 193,378.72 | 9.931425 | 19.644428 | 0.115881 | 2.137398 | -10,253.28 | -4.315351 |
| alias_withheld | C | poisson_glm | city_day | 366 | 203,632 | 206,384.41 | 90.775707 | 138.933378 | 0.163157 | 35.282163 | 2,752.41 | 7.520236 |
| alias_withheld | C | poisson_glm | city_month | 12 | 203,632 | 206,384.41 | 888.032632 | 1367.974379 | 0.052332 | 91.297353 | 2,752.41 | 229.367197 |
| alias_withheld | C | poisson_glm | ward_day | 72,468 | 203,632 | 206,384.41 | 1.610288 | 2.763970 | 0.573065 | 1.763162 | 2,752.41 | 0.037981 |
| alias_withheld | C | poisson_glm | ward_month | 2,376 | 203,632 | 206,384.41 | 12.995420 | 28.427987 | 0.151632 | 3.360194 | 2,752.41 | 1.158420 |
| alias_withheld | D | hgb_poisson | city_day | 366 | 203,632 | 172,556.23 | 113.199961 | 160.130035 | 0.203461 | 47.255301 | -31,075.77 | -84.906465 |
| alias_withheld | D | hgb_poisson | city_month | 12 | 203,632 | 172,556.23 | 2589.647193 | 2939.083193 | 0.152607 | 510.706124 | -31,075.77 | -2589.647193 |
| alias_withheld | D | hgb_poisson | ward_day | 72,468 | 203,632 | 172,556.23 | 1.532185 | 2.665562 | 0.545270 | 1.766690 | -31,075.77 | -0.428821 |
| alias_withheld | D | hgb_poisson | ward_month | 2,376 | 203,632 | 172,556.23 | 14.551961 | 25.281567 | 0.169794 | 4.363997 | -31,075.77 | -13.079026 |
| alias_withheld | D | poisson_glm | city_day | 366 | 203,632 | 184,246.41 | 94.600460 | 145.546197 | 0.170031 | 38.650378 | -19,385.59 | -52.966080 |
| alias_withheld | D | poisson_glm | city_month | 12 | 203,632 | 184,246.41 | 1631.737700 | 1921.124075 | 0.096158 | 212.877698 | -19,385.59 | -1615.465451 |
| alias_withheld | D | poisson_glm | ward_day | 72,468 | 203,632 | 184,246.41 | 1.545059 | 2.640885 | 0.549851 | 1.764570 | -19,385.59 | -0.267505 |
| alias_withheld | D | poisson_glm | ward_month | 2,376 | 203,632 | 184,246.41 | 13.520036 | 21.107000 | 0.157753 | 4.193408 | -19,385.59 | -8.158916 |

### 5.3 Fixed-configuration sensitivity (secondary analysis only)

The pre-registered sensitivity configurations were Poisson `alpha=0.01` and HGB `lr03_it500`, evaluated on the same train/validation splits. They were recorded separately and did not alter any selected configuration. Full rows for all four aggregation levels are in `reports/forecasting/phase_f2_fixed_config_sensitivity.csv`.

| alias | exp | model | fixed config | Poisson dev. | MAE | RMSE | WAPE | actual total | pred total | bias total | also selected? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alias_applied | B | hgb_poisson | `lr03_it500` | 1.830282 | 1.560698 | 2.727396 | 0.546338 | 207,016 | 170,731.50 | -36,284.50 | yes |
| alias_applied | B | poisson_glm | `poisson_alpha_0.01` | 1.801252 | 1.558272 | 2.669899 | 0.545488 | 207,016 | 180,561.77 | -26,454.23 | yes |
| alias_applied | C | hgb_poisson | `lr03_it500` | 1.742236 | 1.576929 | 2.665667 | 0.552020 | 207,016 | 197,113.33 | -9,902.67 | no |
| alias_applied | C | poisson_glm | `poisson_alpha_0.01` | 1.773300 | 1.626682 | 2.776811 | 0.569436 | 207,016 | 209,484.48 | 2,468.48 | yes |
| alias_applied | D | hgb_poisson | `lr03_it500` | 1.789465 | 1.554183 | 2.693809 | 0.544057 | 207,016 | 175,007.33 | -32,008.67 | yes |
| alias_applied | D | poisson_glm | `poisson_alpha_0.01` | 1.785710 | 1.556094 | 2.660836 | 0.544726 | 207,016 | 182,546.54 | -24,469.46 | yes |
| alias_withheld | B | hgb_poisson | `lr03_it500` | 1.813976 | 1.539915 | 2.706266 | 0.548021 | 203,632 | 166,986.04 | -36,645.96 | no |
| alias_withheld | B | poisson_glm | `poisson_alpha_0.01` | 1.778179 | 1.546410 | 2.647768 | 0.550332 | 203,632 | 182,310.21 | -21,321.79 | yes |
| alias_withheld | C | hgb_poisson | `lr03_it500` | 1.718498 | 1.552355 | 2.637029 | 0.552448 | 203,632 | 193,378.72 | -10,253.28 | yes |
| alias_withheld | C | poisson_glm | `poisson_alpha_0.01` | 1.763162 | 1.610288 | 2.763970 | 0.573065 | 203,632 | 206,384.41 | 2,752.41 | yes |
| alias_withheld | D | hgb_poisson | `lr03_it500` | 1.769952 | 1.532719 | 2.672338 | 0.545460 | 203,632 | 171,785.28 | -31,846.72 | no |
| alias_withheld | D | poisson_glm | `poisson_alpha_0.01` | 1.764570 | 1.545059 | 2.640885 | 0.549851 | 203,632 | 184,246.41 | -19,385.59 | yes |

Differences between fixed and selected configurations of note are HGB experiment C/`alias_applied` (selected `base`; fixed `lr03_it500`), HGB experiment B/`alias_withheld` (selected `base`; fixed `lr03_it500`), and HGB experiment D/`alias_withheld` (selected `base`; fixed `lr03_it500`). The sensitivity results confirm these selections are data-driven on validation rather than forced by the F1 fixed choices.

## 6. Comparison against F1 experiment A

Experiment A validation metrics were retrieved from the saved F1 `reports/forecasting/metrics_overall.csv` validation rows and checked for compatibility with the F2 validation row counts and saved F1 selected-config metadata. F1 was not retrained, overwritten, or reselected. The full comparison at all four levels is in `reports/forecasting/phase_f2_experiment_comparison.csv` and deltas are included in the selected-model comparison output.

Ward-day validation comparison:

| alias | exp | model | selected config | Poisson dev. | Δ dev. vs A | Δ dev. % | MAE | Δ MAE vs A | Δ MAE % | lower dev.? | lower MAE? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alias_applied | A | hgb_poisson | `lr03_it500` | 1.759054 | 0.000000 | 0.000000% | 1.581702 | 0.000000 | 0.000000% | no | no |
| alias_applied | A | poisson_glm | `alpha_0.01` | 1.780206 | 0.000000 | 0.000000% | 1.624854 | 0.000000 | 0.000000% | no | no |
| alias_applied | B | hgb_poisson | `lr03_it500` | 1.830282 | 0.071228 | 4.049211% | 1.560698 | -0.021004 | -1.327912% | no | yes |
| alias_applied | B | poisson_glm | `alpha_0.01` | 1.801252 | 0.021046 | 1.182211% | 1.558272 | -0.066582 | -4.097731% | no | yes |
| alias_applied | C | hgb_poisson | `base` | 1.741862 | -0.017193 | -0.977377% | 1.576759 | -0.004943 | -0.312491% | yes | yes |
| alias_applied | C | poisson_glm | `alpha_0.01` | 1.773300 | -0.006907 | -0.387984% | 1.626682 | 0.001828 | 0.112490% | yes | no |
| alias_applied | D | hgb_poisson | `lr03_it500` | 1.789465 | 0.030410 | 1.728793% | 1.554183 | -0.027519 | -1.739834% | no | yes |
| alias_applied | D | poisson_glm | `alpha_0.01` | 1.785710 | 0.005504 | 0.309159% | 1.556094 | -0.068759 | -4.231723% | no | yes |
| alias_withheld | A | hgb_poisson | `lr03_it500` | 1.737988 | 0.000000 | 0.000000% | 1.559553 | 0.000000 | 0.000000% | no | no |
| alias_withheld | A | poisson_glm | `alpha_0.01` | 1.769900 | 0.000000 | 0.000000% | 1.608458 | 0.000000 | 0.000000% | no | no |
| alias_withheld | B | hgb_poisson | `base` | 1.810854 | 0.072866 | 4.192542% | 1.540551 | -0.019002 | -1.218442% | no | yes |
| alias_withheld | B | poisson_glm | `alpha_0.01` | 1.778179 | 0.008279 | 0.467739% | 1.546410 | -0.062048 | -3.857625% | no | yes |
| alias_withheld | C | hgb_poisson | `lr03_it500` | 1.718498 | -0.019490 | -1.121413% | 1.552355 | -0.007198 | -0.461548% | yes | yes |
| alias_withheld | C | poisson_glm | `alpha_0.01` | 1.763162 | -0.006739 | -0.380740% | 1.610288 | 0.001830 | 0.113754% | yes | no |
| alias_withheld | D | hgb_poisson | `base` | 1.766690 | 0.028702 | 1.651468% | 1.532185 | -0.027368 | -1.754854% | no | yes |
| alias_withheld | D | poisson_glm | `alpha_0.01` | 1.764570 | -0.005331 | -0.301191% | 1.545059 | -0.063399 | -3.941603% | yes | yes |

### 6.1 Validation evidence versus future test evidence

All results above are **2024 validation evidence only**. They support config freezing for F2.3b, not claims about 2025 test performance. No 2025 test target values were read or evaluated in F2.3a; test performance remains unknown until a separately authorized F2.3b evaluation. In particular, experiment C improves validation Poisson deviance relative to A in both alias scenarios for both model families (with HGB showing the largest deviance reduction, about 1.0%–1.1%), whereas experiments B and D do not improve validation deviance for all model/scenario combinations even where MAE is lower. These validation differences must not be reported as test results.

## 7. Validation diagnostics (C1 corrections)

All diagnostics below use **2024 validation rows only** and cover experiments A–D (A from saved F1 validation metrics), both alias scenarios, both model families, and both selected and fixed configurations (28 configuration/scenario/experiment/model condition rows). They are descriptive diagnostics; they did not influence or change any frozen selection. Machine-readable outputs are under `reports/forecasting/`:

| output file | rows | coverage |
| --- | ---: | --- |
| `phase_f2_validation_per_ward.csv` | 5,544 | 198 wards × 28 condition rows; per-ward 2024 metrics |
| `phase_f2_validation_demand_slices.csv` | 112 | ward-day slices: zero, positive, high `>=10`, lower `<10` |
| `phase_f2_validation_alias_ward_slices.csv` | 112 | ward 3, ward 65, wards 3+65, and other 196 wards |
| `phase_f2_validation_city_day_slices.csv` | 112 | city-day slices: zero, positive, high `>= train p95`, below p95 |
| `phase_f2_validation_calendar_patterns.csv` | 560 | day-of-week (7), month (12), year (2024 only, 1) |
| `phase_f2_validation_monthly_city_series.csv` | 336 | 12-month city-wide series per condition |
| `phase_f2_validation_city_zero_days.csv` | 28 | city-zero-day analysis |
| `phase_f2_validation_residual_summary.csv` | 28 | residual quantiles and over/underprediction shares |
| `phase_f2_validation_actual_count_bins.csv` | 168 | 6 documented actual-count bins |
| `phase_f2_validation_outage_sensitivity.csv` | 224 | primary vs exact 4-day outage-date exclusion at all 4 levels |

Key validation findings:

- **Per-ward heterogeneity:** each ward has 366 validation days and the same scenario target total (207,016 applied; 203,632 withheld). Selected D/`alias_applied` HGB ward-day MAE ranges from 0.435 to 4.333 (worst wards by MAE include wards 129, 150, 85, 25, 5); low-count wards have unstable relative metrics. Ward-level results are descriptive and were not used for selection.
- **Zero versus high-demand ward-days:** there are 18,171 zero-actual ward-days in `alias_applied` (18,774 with withheld aliases), 4,083 high-demand ward-days with `actual >= 10`, and 68,385 lower-demand ward-days (`actual < 10`) in `alias_applied`. Every model overpredicts zero-demand ward-days and underpredicts high-demand ward-days. For selected D/`alias_applied` HGB, zero-demand MAE is 1.054 (predicted total 19,145.91); high-demand MAE is 6.436 with predicted total 33,293.48 vs actual 58,166 (aggregate bias -24,872.52; Poisson deviance 7.587). Selected A/`alias_applied` HGB has high-demand MAE 6.071 and bias -23,325.25. WAPE is undefined for zero-actual slices and is reported as missing rather than zero.
- **Alias wards 3 and 65:** wards 3 and 65 contain 732 ward-days per scenario. Under `alias_applied` their actual total is 3,384, while under `alias_withheld` it is 0; other wards total 203,632 in both scenarios. For selected D/`alias_applied`, HGB predicts 2,947.84 for wards 3+65 (bias -436.16, MAE 2.198) and Poisson GLM predicts 3,392.45 (bias +8.45, MAE 2.202), compared with other-ward MAE 1.548/1.550. Under `alias_withheld`, D/HGB predicts only 4.22 total for wards 3+65 (MAE 0.006), whereas D/Poisson GLM predicts 379.97 (MAE 0.519). Alias scenarios remain separate and are never substituted.
- **City-day slices with training-derived threshold:** the city-day high-demand threshold is the **training-split** city-day actual 95th percentile: `455.8` for `alias_applied` (223 validation days high) and `448.0` for `alias_withheld` (224 high days); the same thresholds were verified in A reference, B, C, and D. All models strongly underpredicted high-demand city-days and overpredicted zero-demand city-days. Selected D/`alias_applied` HGB on high city-days: actual 154,409 vs predicted 123,735.49, bias -30,673.52, MAE 151.216, WAPE 0.218, deviance 56.887. Selected D/`alias_withheld` HGB: actual 152,577 vs predicted 122,544.51, bias -30,032.49, MAE 147.037, deviance 55.228.
- **Calendar and monthly patterns (2024 only):** day-of-week metrics and monthly city-wide series are reported; the year pattern contains only 2024 and no earlier validation years. For selected D/`alias_applied` HGB, all 12 months have negative aggregate bias ranging from -6.53% (2024-05) to -21.69% (2024-07), with monthly city WAPE 0.09–0.29. Sunday has lower MAE (1.285) and higher WAPE (0.614) than Monday (1.668; 0.539), and every day-of-week has negative aggregate bias.
- **City zero days:** exactly four validation city-days have zero total actuals: `2024-08-30`, `2024-08-31`, `2024-09-01`, and `2024-09-02` (792 ward-days). All models predict positive totals on these days; summed over four days, the range is 1,793.73 (fixed D/`alias_withheld` HGB) to 2,287.84 (selected C/`alias_applied` Poisson GLM), and the minimum across selected configurations is 1,797.25 (selected D/`alias_withheld` HGB). These four days account for about 1.62%–1.95% of total absolute error and 1.45%–2.53% of total squared error across the 28 condition rows. This could reflect reporting/outage behavior as well as true low demand; it is not treated as resolved ground truth.
- **Residual summary:** residuals are defined as **`prediction - actual`** (positive = overprediction). For selected D/`alias_applied` HGB: mean -0.442, median +0.020, 5th percentile -4.509, 95th percentile +2.284, 49.55% underpredicted / 50.45% overpredicted. For selected D/`alias_withheld` HGB: mean -0.429, median +0.006, 5th percentile -4.455, 95th percentile +2.280, 48.97% underpredicted / 51.03% overpredicted. For A/`alias_applied` HGB: mean -0.163, median +0.248, 5th percentile -4.122, 95th percentile +2.806.
- **Actual-count bins:** documented boundaries are `[-0.5, 0.5]` (actual 0), `(0.5, 1.5]` (1), `(1.5, 3.5]` (2–3), `(3.5, 7.5]` (4–7), `(7.5, 15.5]` (8–15), and `(15.5, inf)` (16+). For selected D/`alias_applied` HGB, the model overpredicts in bins 0 and 1 (+19,145.91 and +6,267.89 bias) and underpredicts in all higher bins; the worst absolute underprediction is bin 8–15 (bias -20,389.09) and bin 16+ has MAE 11.349 with bias -11,417.55. Errors grow sharply with actual count.
- **Outage sensitivity:** the sensitivity analysis excludes **only** `2024-08-30` through `2024-09-02` (exactly 4 dates, 792 ward-day rows; 71,676 ward-day units remain; 362 city-days remain). Primary rows exactly reproduce the saved primary metrics, and the sensitivity rows are reported separately at all four aggregation levels. Excluding zero-actual outage days lowers ward-day and city-day error metrics in all 28 conditions (for example, D/`alias_applied` HGB ward-day deviance 1.789465 primary vs 1.7572 sensitivity; A/`alias_applied` HGB 1.759054 vs 1.7179), whereas city-month error metrics increase in 22 of 28 conditions for each metric, and ward-month error metrics increase in 22 of 28 conditions for MAE, WAPE, and Poisson deviance (20 of 28 for RMSE); primary metrics are unchanged and remain the selection basis.

## 8. Explicit pre-specified ablation comparisons (C2 corrections)

`reports/forecasting/phase_f2_explicit_ablation_comparisons.csv` contains **480 rows** = 5 explicit comparisons × 2 configuration types (`selected`, `fixed_sensitivity`) × 2 alias scenarios × 2 model families × 12 metric contexts. Comparisons are **A vs B**, **A vs C**, **B vs D**, **C vs D**, and **B vs C**; the 12 contexts are ward-day/city-day/city-month/ward-month all-data metrics plus ward-day zero, positive, high `>=10`, lower `<10` and city-day zero, positive, high `>= train p95`, below train p95. Every comparison is defined as `delta = exp2 - exp1` (negative means exp2 is lower for error metrics; bias shows lower/higher explicitly), with absolute and relative deltas, direction and improve flags, metric trade-off summary, and cross-scenario/model consistency labels. Fixed-sensitivity comparisons use A's saved F1 baseline for A (no separate A fixed configuration), the same fixed choices for B/C/D, and the 3 non-selected fixed HGB cases described in section 9. All differences are descriptive **2024 validation** differences; no significance or 2025 test claim is made.

Selected-configuration ward-day summary (ranges across the four scenario × model-family cells; full detail in the CSV):

| comparison | deviance relative delta range | deviance direction | MAE / WAPE change | RMSE change | aggregate bias change | trade-off |
| --- | --- | --- | --- | --- | --- | --- |
| A vs B | +0.47% to +4.19% | consistent degradation | MAE and WAPE improve (lower) | mixed (GLM lower, HGB higher) | strongly more negative (-22.2k to -27.0k) | mixed: B lowers absolute errors but raises deviance and underprediction |
| A vs C | -0.38% to -1.12% | consistent improvement | HGB improves MAE/WAPE; GLM slightly worse (about +0.11% MAE/WAPE; +0.1125% to +0.1138%) | HGB lower; GLM slightly higher | shifts positive(+1.6k to +1.9k); HGB absolute bias smaller, GLM larger | mixed for GLM; consistent error improvement for HGB |
| B vs D | -0.77% to -2.44% | consistent improvement | MAE -0.0014 to -0.0084; WAPE lower | lower across all 4 cells | less negative (+1.9k to +5.4k), still underpredicted | consistent improvement on all decision errors, though aggregate bias remains negative |
| C vs D | +0.08% to +2.80% | consistent degradation | MAE lower by 0.020–0.071 (GLM larger gain); WAPE lower | GLM lower; HGB higher | strongly more negative (-20.8k to -26.9k) | mixed: D lowers MAE/WAPE but raises deviance and shifts to underprediction |
| B vs C | -0.84% to -5.10% | consistent improvement | C has higher MAE (+0.012 to +0.068) and higher WAPE | GLM higher; HGB lower | shifts toward zero/positive (+24.1k to +28.9k) | mixed: C lowers deviance and aggregate underprediction; B lowers MAE/WAPE |

Notable slice directions across the four scenario/model cells: for both ward-day high demand (`actual >= 10`) and city-day high demand (`>= train p95`), Poisson deviance shows the same consistent pattern as all-data (A vs B degradation, A vs C improvement, B vs D improvement, C vs D degradation, B vs C improvement). On zero-demand ward-days, A vs B and C vs D improve deviance while A vs C, B vs D, and B vs C degrade it; city-day zero-demand directions are A vs B improvement, B vs C degradation, C vs D improvement, with mixed signs for A vs C and B vs D. Lower-demand ward-day (`<10`) comparisons are mixed except B vs D and C vs D, which improve deviance consistently. City-day below-train-p95 shifts are also slice-dependent. WAPE is undefined (`NaN`) on zero-actual slices and is excluded from improvement claims there. Fixed-sensitivity comparisons show the same directional patterns for the main all-data metrics (for example, B vs D deviance -0.77% to -2.43%, C vs D +0.08% to +2.99%, C vs A improvement, B vs C improvement), but not every individual slice agrees: there are four context/cell-specific direction differences between fixed and selected configurations because three fixed HGB configurations differ from selected — (i) `ward_month_all`, `A_vs_C`, `alias_applied/hgb_poisson`: Poisson-deviance direction (selected degraded vs fixed improved); (ii) `ward_day_zero_actual`, `A_vs_C`, `alias_applied/hgb_poisson`: RMSE direction (selected improved vs fixed degraded); (iii) `ward_day_lower_demand_lt_10`, `B_vs_D`, `alias_withheld/hgb_poisson`: MAE/WAPE directions differ (Poisson deviance improves for both); and (iv) `city_day_zero_actual`, `A_vs_C`, `alias_applied/hgb_poisson`: MAE/RMSE/Poisson-deviance directions differ.

The specific **D / `alias_withheld` / Poisson GLM** comparison to A (validation ward-day): Poisson deviance **1.764570 vs 1.769900** (delta -0.005331; **-0.301%**, about **0.30% lower**), MAE 1.545059 vs 1.608458 (-3.94%), WAPE 0.549851 vs 0.572414, and aggregate bias -19,385.59 vs +906.85. This is a small descriptive difference on 2024 validation only; it does not establish superiority, statistical significance, or 2025 test performance. Conversely, several A-versus-B/C/D comparisons degrade deviance or MAE, and those trade-offs are reported above rather than omitted.

## 9. Saved validation predictions and fixed-HGB reproduction (C3 corrections)

**Saved row-level 2024 validation predictions:** `models/f2/selection/validation_predictions/` contains 15 deterministic gzip CSV files (`mtime=0`, fixed line endings, sorted by `(date, ward_no)`): 12 files for the 12 frozen selected B/C/D configurations (`selected_<experiment>_<scenario>_<model_family>.csv.gz`) and 3 files for the non-selected fixed HGB cases (`fixed_<experiment>_<scenario>_<model_family>.csv.gz`). Each file has 72,468 rows, 2024-only dates `2024-01-01`..`2024-12-31`, 198 wards, unique `(date, ward_no)` keys, columns `date, ward_no, alias_scenario, experiment, model_family, config_type, configuration_id, actual, prediction`, finite non-negative predictions, and a recorded SHA-256. The directory also has `SHA256SUMS` and `manifest.json`; an identical manifest copy is `reports/forecasting/phase_f2_validation_prediction_manifest.json`. Experiment A was not retrained and its frozen F1 metrics remain the A reference; its saved F1 artifacts were independently re-predicted on 2024 validation rows in tests and reproduce the A metric rows within `2.91e-11` (saved F1 decimal precision). Tests load every selected B/C/D artifact, re-predict its 2024 validation rows, and reproduce the saved prediction vectors and all four aggregation levels.

**Recreated non-selected fixed HGB configurations:** for the 3 of 12 fixed HGB combinations that were not selected (`alias_applied/C`, `alias_withheld/B`, `alias_withheld/D`; fixed config `lr03_it500` vs selected candidate `base`), the exact pre-registered HGB configuration (`learning_rate=0.03`, `max_iter=500`, `max_leaf_nodes=31`, `min_samples_leaf=50`, `l2_regularization=1.0`) was refit on the same usable 2020–2023 training rows (276,210 rows, `2020-03-07`..`2023-12-31`) using the identical F2 preprocessing and feature order, with no validation fitting and no 2025 test rows loaded. Recreated artifacts are saved under `models/f2/selection/fixed_config_models/`; all four aggregation levels are in `models/f2/selection/fixed_config_reproduction_metrics.csv`. Ward-day reproduction against existing saved rows was within `2.91e-11` (candidate CSV) and all-level metrics within `2.91e-11` (saved fixed sensitivity CSV). All 9 other fixed configurations equal the selected configuration and reuse the frozen selected artifact/prediction. Selections were not altered:

| alias / exp / fixed HGB | selected config | selected dev. | recreated fixed dev. | fixed − selected dev. | fixed / selected MAE | fixed / selected bias total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| alias_applied / C | `base` | 1.741862 | 1.742236 | +0.000374 | 1.576929 / 1.576759 | -9,902.67 / -9,840.01 |
| alias_withheld / B | `base` | 1.810854 | 1.813976 | +0.003122 | 1.539915 / 1.540551 | -36,645.96 / -36,428.57 |
| alias_withheld / D | `base` | 1.766690 | 1.769952 | +0.003262 | 1.532719 / 1.532185 | -31,846.72 / -31,075.77 |

For all three non-selected fixed cases, the fixed configuration has slightly higher validation ward-day Poisson deviance than the frozen selected `base` configuration (and slightly higher MAE except `alias_withheld/B`, where fixed MAE is marginally lower), confirming the recorded selection difference is a validation trade-off rather than a forced F1 choice. The frozen selected configurations and the original 60-row candidate metrics CSV remain unchanged (hashes below).

**Manifest and protected-hash verification:** `phase_f2_validation_prediction_manifest.json` records the 15 prediction hashes, 12 fixed-to-prediction mappings, all-level fixed reproduction checks, diagnostic output files, thresholds, and validation-only isolation (`test_targets_loaded=false`, `test_features_loaded=false`, `test_predictions_generated=false`, `test_metrics_computed=false`; 33,660 test lines per file skipped before target/feature parsing). It also records verification that the 13 F1 artifact hashes, 8 F2.2 artifact hashes, 12 selected-model artifact hashes, frozen `selected_configs.json` (`b393c676...`), and original `phase_f2_candidate_validation_metrics.csv` (`cf3d7d0e...`) were unchanged.

## 10. Frozen artifacts and integrity hashes

Frozen configuration payload: `models/f2/selection/selected_configs.json` (includes freeze timestamp, methodology, Python/sklearn/numpy/pandas/joblib versions, random seeds, split bounds/ranges, feature schema and data hashes, fingerprinted selected artifacts, preprocessing, parameters, selection metric, rationale, and validation metrics). Training metadata: `models/f2/selection/training_metadata.json`. Summary: `models/f2/selection/model_selection_summary.json`.

Selected B/C/D model artifacts (SHA-256 full values are in `selected_configs.json`):

| alias | exp | model | selected artifact | sha256 prefix |
| --- | --- | --- | --- | --- |
| alias_applied | B | poisson_glm | `models/f2/selection/selected_models/B_alias_applied_poisson_glm.joblib` | `da4267291121f0f0…` |
| alias_applied | B | hgb_poisson | `models/f2/selection/selected_models/B_alias_applied_hgb_poisson.joblib` | `cd808f3403890639…` |
| alias_applied | C | poisson_glm | `models/f2/selection/selected_models/C_alias_applied_poisson_glm.joblib` | `5f0b172fa663123f…` |
| alias_applied | C | hgb_poisson | `models/f2/selection/selected_models/C_alias_applied_hgb_poisson.joblib` | `20f07639f3c4c61e…` |
| alias_applied | D | poisson_glm | `models/f2/selection/selected_models/D_alias_applied_poisson_glm.joblib` | `9b744ca2663ca419…` |
| alias_applied | D | hgb_poisson | `models/f2/selection/selected_models/D_alias_applied_hgb_poisson.joblib` | `151a1abc319def87…` |
| alias_withheld | B | poisson_glm | `models/f2/selection/selected_models/B_alias_withheld_poisson_glm.joblib` | `2cc9a4e46ec4816b…` |
| alias_withheld | B | hgb_poisson | `models/f2/selection/selected_models/B_alias_withheld_hgb_poisson.joblib` | `a01b77f7137a606b…` |
| alias_withheld | C | poisson_glm | `models/f2/selection/selected_models/C_alias_withheld_poisson_glm.joblib` | `8149791b93d59280…` |
| alias_withheld | C | hgb_poisson | `models/f2/selection/selected_models/C_alias_withheld_hgb_poisson.joblib` | `7555f1c27630f17b…` |
| alias_withheld | D | poisson_glm | `models/f2/selection/selected_models/D_alias_withheld_poisson_glm.joblib` | `615d273aa2c360de…` |
| alias_withheld | D | hgb_poisson | `models/f2/selection/selected_models/D_alias_withheld_hgb_poisson.joblib` | `399516cb9dbda26b…` |

Integrity checks recorded by the training run:

- F1 artifacts unchanged during F2.3a: **True** (13 files hashed before/after and verified).
- F2.2 feature datasets and metadata unchanged during F2.3a: **True** (8 direct files under `models/f2/` hashed before/after and verified).
- Selected B/C/D artifact paths and hashes are frozen in `selected_configs.json`; A references existing F1 artifacts and audit hashes.
- Output files:
  - `models/f2/selection/selected_configs.json`
  - `models/f2/selection/training_metadata.json`
  - `models/f2/selection/model_selection_summary.json`
  - `models/f2/selection/selected_models/*.joblib` (12 files)
  - `reports/forecasting/phase_f2_candidate_validation_metrics.csv` (60 candidate rows)
  - `reports/forecasting/phase_f2_selected_model_metrics.csv` (64 rows: 4 levels × 16 selected config/target combinations, including A)
  - `reports/forecasting/phase_f2_fixed_config_sensitivity.csv` (48 rows: 4 levels × 12 B/C/D configuration combinations)
  - `reports/forecasting/phase_f2_experiment_comparison.csv` (64 rows)
  - `reports/forecasting/phase_f2_validation_*.csv` (10 C1 diagnostic tables)
  - `reports/forecasting/phase_f2_explicit_ablation_comparisons.csv` (480 rows: 5 comparisons × 2 config types × 2 scenarios × 2 families × 12 contexts)
  - `reports/forecasting/phase_f2_validation_prediction_manifest.json` and `models/f2/selection/validation_predictions/` (15 `.csv.gz` prediction files, `SHA256SUMS`, `manifest.json`)
  - `models/f2/selection/fixed_config_reproduction_metrics.csv` and `models/f2/selection/fixed_config_models/` (3 recreated fixed HGB artifacts)
  - `reports/forecasting/phase_f2_model_selection_corrections_report.md` (C1–C5 mapping and verification)

## 11. Candidate validation metrics appendix

All 60 candidate rows are also available with complete parameters, fit diagnostics, and selection rationale in `reports/forecasting/phase_f2_candidate_validation_metrics.csv`. The table below shows the selection-level (ward-day) metrics for every candidate.

| alias | exp | model | candidate | Poisson dev. | MAE | RMSE | WAPE | actual total | pred total | bias total | selected |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| alias_applied | B | hgb_poisson | `base` | 1.835903 | 1.562382 | 2.732668 | 0.546927 | 207,016 | 169,646.53 | -37,369.47 | no |
| alias_applied | B | hgb_poisson | `lr03_it500` | 1.830282 | 1.560698 | 2.727396 | 0.546338 | 207,016 | 170,731.50 | -36,284.50 | yes |
| alias_applied | B | hgb_poisson | `lr08_it250` | 1.860915 | 1.571348 | 2.755889 | 0.550066 | 207,016 | 167,812.83 | -39,203.17 | no |
| alias_applied | B | hgb_poisson | `leaves63` | 1.890352 | 1.580684 | 2.783473 | 0.553334 | 207,016 | 164,977.02 | -42,038.98 | no |
| alias_applied | B | hgb_poisson | `leaf100_l2_5` | 1.848901 | 1.564630 | 2.737518 | 0.547714 | 207,016 | 167,661.31 | -39,354.69 | no |
| alias_applied | B | hgb_poisson | `leaf20` | 1.865112 | 1.574041 | 2.767204 | 0.551008 | 207,016 | 167,446.61 | -39,569.39 | no |
| alias_applied | B | poisson_glm | `alpha_0.01` | 1.801252 | 1.558272 | 2.669899 | 0.545488 | 207,016 | 180,561.77 | -26,454.23 | yes |
| alias_applied | B | poisson_glm | `alpha_0.1` | 1.811385 | 1.562746 | 2.678069 | 0.547055 | 207,016 | 179,737.77 | -27,278.23 | no |
| alias_applied | B | poisson_glm | `alpha_1.0` | 1.875960 | 1.585351 | 2.733099 | 0.554968 | 207,016 | 172,131.50 | -34,884.50 | no |
| alias_applied | B | poisson_glm | `alpha_10.0` | 2.385258 | 1.785993 | 3.180292 | 0.625205 | 207,016 | 141,066.93 | -65,949.07 | no |
| alias_applied | C | hgb_poisson | `base` | 1.741862 | 1.576759 | 2.662588 | 0.551960 | 207,016 | 197,175.99 | -9,840.01 | yes |
| alias_applied | C | hgb_poisson | `lr03_it500` | 1.742236 | 1.576929 | 2.665667 | 0.552020 | 207,016 | 197,113.33 | -9,902.67 | no |
| alias_applied | C | hgb_poisson | `lr08_it250` | 1.758932 | 1.582976 | 2.681398 | 0.554136 | 207,016 | 195,454.00 | -11,562.00 | no |
| alias_applied | C | hgb_poisson | `leaves63` | 1.764028 | 1.584793 | 2.688436 | 0.554772 | 207,016 | 194,998.96 | -12,017.04 | no |
| alias_applied | C | hgb_poisson | `leaf100_l2_5` | 1.746494 | 1.576939 | 2.665925 | 0.552023 | 207,016 | 196,872.44 | -10,143.56 | no |
| alias_applied | C | hgb_poisson | `leaf20` | 1.750804 | 1.581123 | 2.674138 | 0.553488 | 207,016 | 197,514.01 | -9,501.99 | no |
| alias_applied | C | poisson_glm | `alpha_0.01` | 1.773300 | 1.626682 | 2.776811 | 0.569436 | 207,016 | 209,484.48 | 2,468.48 | yes |
| alias_applied | C | poisson_glm | `alpha_0.1` | 1.775035 | 1.620529 | 2.753662 | 0.567282 | 207,016 | 207,267.85 | 251.85 | no |
| alias_applied | C | poisson_glm | `alpha_1.0` | 1.785460 | 1.596942 | 2.688761 | 0.559026 | 207,016 | 196,656.31 | -10,359.69 | no |
| alias_applied | C | poisson_glm | `alpha_10.0` | 2.286237 | 1.794129 | 3.163993 | 0.628053 | 207,016 | 152,813.64 | -54,202.36 | no |
| alias_applied | D | hgb_poisson | `base` | 1.791701 | 1.555952 | 2.696264 | 0.544677 | 207,016 | 174,863.42 | -32,152.58 | no |
| alias_applied | D | hgb_poisson | `lr03_it500` | 1.789465 | 1.554183 | 2.693809 | 0.544057 | 207,016 | 175,007.33 | -32,008.67 | yes |
| alias_applied | D | hgb_poisson | `lr08_it250` | 1.822711 | 1.565398 | 2.724830 | 0.547983 | 207,016 | 172,581.53 | -34,434.47 | no |
| alias_applied | D | hgb_poisson | `leaves63` | 1.851574 | 1.569488 | 2.744917 | 0.549415 | 207,016 | 168,032.56 | -38,983.44 | no |
| alias_applied | D | hgb_poisson | `leaf100_l2_5` | 1.798873 | 1.554428 | 2.696809 | 0.544143 | 207,016 | 172,922.69 | -34,093.31 | no |
| alias_applied | D | hgb_poisson | `leaf20` | 1.808172 | 1.560144 | 2.712937 | 0.546144 | 207,016 | 173,893.99 | -33,122.01 | no |
| alias_applied | D | poisson_glm | `alpha_0.01` | 1.785710 | 1.556094 | 2.660836 | 0.544726 | 207,016 | 182,546.54 | -24,469.46 | yes |
| alias_applied | D | poisson_glm | `alpha_0.1` | 1.797184 | 1.559448 | 2.668862 | 0.545900 | 207,016 | 180,857.47 | -26,158.53 | no |
| alias_applied | D | poisson_glm | `alpha_1.0` | 1.859311 | 1.580005 | 2.721168 | 0.553096 | 207,016 | 172,794.03 | -34,221.97 | no |
| alias_applied | D | poisson_glm | `alpha_10.0` | 2.366252 | 1.780200 | 3.169838 | 0.623176 | 207,016 | 141,213.09 | -65,802.91 | no |
| alias_withheld | B | hgb_poisson | `base` | 1.810854 | 1.540551 | 2.705829 | 0.548247 | 203,632 | 167,203.43 | -36,428.57 | yes |
| alias_withheld | B | hgb_poisson | `lr03_it500` | 1.813976 | 1.539915 | 2.706266 | 0.548021 | 203,632 | 166,986.04 | -36,645.96 | no |
| alias_withheld | B | hgb_poisson | `lr08_it250` | 1.840200 | 1.548131 | 2.731400 | 0.550945 | 203,632 | 164,841.80 | -38,790.20 | no |
| alias_withheld | B | hgb_poisson | `leaves63` | 1.873388 | 1.557885 | 2.755219 | 0.554416 | 203,632 | 161,836.59 | -41,795.41 | no |
| alias_withheld | B | hgb_poisson | `leaf100_l2_5` | 1.826771 | 1.544036 | 2.714769 | 0.549487 | 203,632 | 164,749.45 | -38,882.55 | no |
| alias_withheld | B | hgb_poisson | `leaf20` | 1.840365 | 1.549254 | 2.732939 | 0.551344 | 203,632 | 164,712.47 | -38,919.53 | no |
| alias_withheld | B | poisson_glm | `alpha_0.01` | 1.778179 | 1.546410 | 2.647768 | 0.550332 | 203,632 | 182,310.21 | -21,321.79 | yes |
| alias_withheld | B | poisson_glm | `alpha_0.1` | 1.789314 | 1.548858 | 2.652844 | 0.551204 | 203,632 | 180,579.49 | -23,052.51 | no |
| alias_withheld | B | poisson_glm | `alpha_1.0` | 1.854848 | 1.566652 | 2.700576 | 0.557536 | 203,632 | 171,375.69 | -32,256.31 | no |
| alias_withheld | B | poisson_glm | `alpha_10.0` | 2.376604 | 1.770129 | 3.155014 | 0.629949 | 203,632 | 139,027.52 | -64,604.48 | no |
| alias_withheld | C | hgb_poisson | `base` | 1.721389 | 1.553936 | 2.640785 | 0.553010 | 203,632 | 193,749.21 | -9,882.79 | no |
| alias_withheld | C | hgb_poisson | `lr03_it500` | 1.718498 | 1.552355 | 2.637029 | 0.552448 | 203,632 | 193,378.72 | -10,253.28 | yes |
| alias_withheld | C | hgb_poisson | `lr08_it250` | 1.738493 | 1.560436 | 2.662299 | 0.555324 | 203,632 | 192,113.98 | -11,518.02 | no |
| alias_withheld | C | hgb_poisson | `leaves63` | 1.738576 | 1.561466 | 2.660355 | 0.555690 | 203,632 | 192,364.91 | -11,267.09 | no |
| alias_withheld | C | hgb_poisson | `leaf100_l2_5` | 1.723989 | 1.555184 | 2.641164 | 0.553455 | 203,632 | 193,568.03 | -10,063.97 | no |
| alias_withheld | C | hgb_poisson | `leaf20` | 1.730098 | 1.556767 | 2.652566 | 0.554018 | 203,632 | 192,861.81 | -10,770.19 | no |
| alias_withheld | C | poisson_glm | `alpha_0.01` | 1.763162 | 1.610288 | 2.763970 | 0.573065 | 203,632 | 206,384.41 | 2,752.41 | yes |
| alias_withheld | C | poisson_glm | `alpha_0.1` | 1.764528 | 1.603934 | 2.739189 | 0.570804 | 203,632 | 204,193.42 | 561.42 | no |
| alias_withheld | C | poisson_glm | `alpha_1.0` | 1.773751 | 1.578899 | 2.668123 | 0.561894 | 203,632 | 193,577.28 | -10,054.72 | no |
| alias_withheld | C | poisson_glm | `alpha_10.0` | 2.282322 | 1.777782 | 3.145463 | 0.632672 | 203,632 | 149,859.11 | -53,772.89 | no |
| alias_withheld | D | hgb_poisson | `base` | 1.766690 | 1.532185 | 2.665562 | 0.545270 | 203,632 | 172,556.23 | -31,075.77 | yes |
| alias_withheld | D | hgb_poisson | `lr03_it500` | 1.769952 | 1.532719 | 2.672338 | 0.545460 | 203,632 | 171,785.28 | -31,846.72 | no |
| alias_withheld | D | hgb_poisson | `lr08_it250` | 1.792519 | 1.538657 | 2.689500 | 0.547573 | 203,632 | 169,978.78 | -33,653.22 | no |
| alias_withheld | D | hgb_poisson | `leaves63` | 1.815907 | 1.543307 | 2.706372 | 0.549228 | 203,632 | 166,544.93 | -37,087.07 | no |
| alias_withheld | D | hgb_poisson | `leaf100_l2_5` | 1.783441 | 1.535050 | 2.679127 | 0.546290 | 203,632 | 169,654.37 | -33,977.63 | no |
| alias_withheld | D | hgb_poisson | `leaf20` | 1.787456 | 1.539728 | 2.691841 | 0.547954 | 203,632 | 171,653.60 | -31,978.40 | no |
| alias_withheld | D | poisson_glm | `alpha_0.01` | 1.764570 | 1.545059 | 2.640885 | 0.549851 | 203,632 | 184,246.41 | -19,385.59 | yes |
| alias_withheld | D | poisson_glm | `alpha_0.1` | 1.776416 | 1.546104 | 2.644908 | 0.550223 | 203,632 | 181,761.41 | -21,870.59 | no |
| alias_withheld | D | poisson_glm | `alpha_1.0` | 1.839150 | 1.561976 | 2.689283 | 0.555872 | 203,632 | 172,109.83 | -31,522.17 | no |
| alias_withheld | D | poisson_glm | `alpha_10.0` | 2.357921 | 1.764492 | 3.144614 | 0.627943 | 203,632 | 139,187.52 | -64,444.48 | no |

## 12. Tests and verification

Added `tests/test_f2_model_selection.py` (15 tests) covering:

- chronological train/validation date isolation, exact split row counts, test-row exclusion before target parsing, and explicit rejection of test-period dates or `split == "test"` rows in training/selection;
- train-only preprocessing fit for F1 history, OSM, and weather blocks;
- no target or future-feature leakage (schema allow-lists, forbidden columns, prior-only weather definitions, file-header checks);
- experiment-to-dataset mapping and selected-artifact alignment across A/B/C/D;
- alias-applied versus alias-withheld separation and independent target totals;
- exact pre-registered Poisson and HGB candidate grids, deterministic tie-breaking, and frozen-config completeness/hash integrity;
- synthetic test-target mutation invariance: changing/poisoning test target cells cannot change loaded frames, validation frames, or selected candidates; a naive parse of sentinel test targets fails;
- F1 artifacts and F2.2 direct files unchanged against hard-coded SHA-256 expectations.

Added `tests/test_f2_selection_corrections.py` (6 tests) covering the C1–C5 corrections:

- validation-only loading and no 2025 test-target/feature access through the shared two-pass loader;
- saved prediction artifacts for 15 coverage rows (12 selected + 3 fixed), with row counts, unique keys, 2024-only dates, finite/non-negative predictions, deterministic sorting, hash agreement, and alias separation (603 differing target rows);
- artifact-to-saved-prediction reproduction for all 12 selected models and reproduction of all four aggregation levels from saved rows;
- exact recreation of the 3 non-selected fixed HGB configurations without reselection, including all-level metric comparison against saved fixed and candidate tables;
- C1 diagnostic correctness (per-ward, slices, alias wards, training-derived city-day p95 thresholds, calendar/monthly, city-zero days, residual definition/quantiles, actual-count bins, and exact 4-day outage exclusion with unchanged primary metrics);
- C2 explicit ablation completeness, arithmetic, direction/consistency labels, zero-slice undefined WAPE handling, fixed-vs-selected configuration IDs, and required report narrative/results;
- protected F1/F2.2/selected/candidate/frozen-config hashes unchanged, frozen 12 selections unchanged, and report/corrections-report content checks.

Final full-suite command: `.venv/bin/python -m pytest -q`  
Final result: **78 passed in 89.74s** (0 failed, 0 skipped).

## 13. Limitations, warnings, and unresolved items

- **No failures or fit warnings:** all 60 candidate fits completed; `failed_candidates` and `fit_warnings` are empty.
- **No 2025 test evidence yet:** F2.3b has not begun. Validation results cannot be presented as test performance, and test target values were intentionally not accessed.
- **Validation period scope:** selection used one chronological year (2024) and one selection metric (ward-day Poisson deviance). Other metrics (MAE/RMSE/WAPE, city/ward monthly aggregates, bias) are reported for transparency but did not change selection; they can disagree with the deviance ranking (for example, lower MAE does not always imply lower Poisson deviance).
- **Systematic aggregate underprediction:** several HGB candidates and selected D/C configurations have negative total bias even where MAE is relatively low (for example, selected D/`alias_applied` HGB bias -32,008.67 and D/`alias_withheld` HGB bias -31,075.77 over 72,468 ward-days), and all models underpredict high-demand ward-days and city-days while overpredicting zero-demand units. Poisson GLM biases differ by experiment and alias scenario, including positive bias for weather-only C. These patterns should be monitored in any future evaluation and are not corrected by selection.
- **Feature caveats inherited from F2.1/F2.2:** OSM features are a static **2026 snapshot** used retrospectively (not time-varying for 2020–2024); weather features are one **representative weather series** with prior-day/7-day-lag historical values, not an operational forecast and not same-day weather; weather inputs are historical/reanalysis-style records rather than real-time forecast inputs. The feature datasets were consumed as built and were not modified in F2.3a.
- **Alias scenarios are separate and aliases are uncertain:** `alias_applied` and `alias_withheld` use different targets and independently selected configurations; results for one scenario are not substituted for the other. Provisional alias assignments (including the ward 3/65 sensitivity subset) are uncertain, so alias-scenario results are sensitivity cases rather than known ground truth.
- **Validation diagnostics are descriptive only:** the C1/C2 diagnostics and all comparisons are 2024 validation analyses over one year; they do not establish statistical significance, causality, or generalization to 2025 or other periods. No 2025 test results are reported, and the frozen configurations await a separately authorized F2.3b evaluation.
- **F1 benchmark reuse:** experiment A is a saved reference, so its metrics are only as current as the unchanged F1 artifacts; compatibility checks passed. F1 artifacts and F2.2 feature files were not modified.
- **Repository synchronization:** local work remains on `feature/daily-forecasting`; no commit or push was requested for F2.3a. Earlier push credential limitations are outside this phase's scope.
