"""Phase F1 tests: chronological splits, leakage safety, features, metrics, outputs."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from forecasting_utils import (
    ALL_MODELS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FORBIDDEN_FEATURE_COLUMNS,
    HISTORY_FEATURES,
    MODEL_DESCRIPTIONS,
    SCENARIOS,
    SPLIT_BOUNDS,
    metric_dict,
    poisson_deviance,
    wape,
    build_features,
)
from train_baseline import prepare_modeling_frames

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models" / "baseline"
REPORTS = ROOT / "reports" / "forecasting"


@pytest.fixture(scope="session")
def features_applied() -> pd.DataFrame:
    df = pd.read_csv(MODELS / "features_alias_applied.csv.gz")
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def features_withheld() -> pd.DataFrame:
    df = pd.read_csv(MODELS / "features_alias_withheld.csv.gz")
    df["date"] = pd.to_datetime(df["date"])
    return df


@pytest.fixture(scope="session")
def predictions_applied() -> pd.DataFrame:
    return pd.read_csv(MODELS / "predictions_alias_applied.csv.gz")


@pytest.fixture(scope="session")
def predictions_withheld() -> pd.DataFrame:
    return pd.read_csv(MODELS / "predictions_alias_withheld.csv.gz")


@pytest.fixture(scope="session")
def metrics_overall() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "metrics_overall.csv")


def test_chronological_split_boundaries_and_no_shuffle(features_applied, features_withheld):
    summary = json.loads((MODELS / "feature_summary.json").read_text())
    for scenario, df in [("alias_applied", features_applied), ("alias_withheld", features_withheld)]:
        assert set(df["split"]) == {"train", "validation", "test"}
        for split, (start, end) in SPLIT_BOUNDS.items():
            sub = df[df["split"] == split]
            assert sub["date"].min() == start
            assert sub["date"].max() == end
            assert sub["date"].between(start, end).all()
            expected_days = (end - start).days + 1
            assert sub["date"].nunique() == expected_days
            assert len(sub) == expected_days * 198
            assert (sub.groupby("date")["ward_no"].nunique() == 198).all()

        assert features_applied["date"].between(*SPLIT_BOUNDS["train"]).sum() == 281754
        s = summary["scenarios"][scenario]
        assert s["rows_by_split"] == {"train": 281754, "validation": 72468, "test": 33660}
        assert s["days_by_split"] == {"train": 1423, "validation": 366, "test": 170}
        assert s["date_ranges"]["train"] == ["2020-02-08", "2023-12-31"]
        assert s["date_ranges"]["validation"] == ["2024-01-01", "2024-12-31"]
        assert s["date_ranges"]["test"] == ["2025-01-01", "2025-06-19"]
        assert s["train_rows_with_complete_features"] == 276210
        assert s["train_rows_with_missing_features_excluded"] == 5544
        assert s["train_modeling_date_min"] == "2020-03-07"

    # Strict chronological ordering: no overlap between splits.
    assert features_applied.loc[features_applied["split"] == "train", "date"].max() < (
        features_applied.loc[features_applied["split"] == "validation", "date"].min()
    )
    assert features_applied.loc[features_applied["split"] == "validation", "date"].max() < (
        features_applied.loc[features_applied["split"] == "test", "date"].min()
    )


def test_features_are_shifted_prior_observations_only(features_applied):
    """Recompute every historical feature directly from the prior target values."""
    panel = pd.read_csv(ROOT / "data" / "processed" / "panel_ward_day.csv.gz", usecols=["date", "ward_no", "complaint_count_alias_applied"])
    panel["date"] = pd.to_datetime(panel["date"])
    panel = panel.sort_values(["ward_no", "date"]).reset_index(drop=True)
    y = panel["complaint_count_alias_applied"].astype(float)
    expected = pd.DataFrame({"date": panel["date"], "ward_no": panel["ward_no"], "target": y})
    by_ward = y.groupby(panel["ward_no"])
    for k in (1, 7, 14, 28):
        expected[f"lag_{k}"] = by_ward.shift(k)
    shifted = by_ward.shift(1)
    for k in (7, 14, 28):
        expected[f"roll_mean_{k}"] = shifted.groupby(panel["ward_no"]).transform(
            lambda s, k=k: s.rolling(k, min_periods=k).mean()
        )
    expected["roll_max_7"] = shifted.groupby(panel["ward_no"]).transform(
        lambda s: s.rolling(7, min_periods=7).max()
    )
    expected["day_of_week"] = panel["date"].dt.day_of_week.astype(int)
    expected["month"] = panel["date"].dt.month.astype(int)
    expected["is_weekend"] = (expected["day_of_week"] >= 5).astype(int)

    merged = features_applied.merge(
        expected[["date", "ward_no"] + FEATURE_COLUMNS + ["target"]],
        on=["date", "ward_no"], suffixes=("", "_expected"), validate="one_to_one",
    )
    for col in FEATURE_COLUMNS + ["target"]:
        a = merged[col].to_numpy(dtype=float)
        b = merged[f"{col}_expected"].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        mask = ~np.isnan(a)
        assert np.allclose(a[mask], b[mask], rtol=0, atol=1e-9), col

    # Explicit split-boundary checks: validation day 1 uses 2023-12-31, test day 1 uses 2024-12-31.
    for split_start, lag_date in [("2024-01-01", "2023-12-31"), ("2025-01-01", "2024-12-31")]:
        row = features_applied[(features_applied["date"] == split_start) & (features_applied["ward_no"] == 25)].iloc[0]
        prev = panel[(panel["date"] == lag_date) & (panel["ward_no"] == 25)].iloc[0]
        assert row["lag_1"] == prev["complaint_count_alias_applied"]


def test_no_forbidden_features_or_other_target_in_feature_frame(features_applied, features_withheld):
    expected_columns = ["date", "ward_no", "target"] + FEATURE_COLUMNS + ["split"]
    assert list(features_applied.columns) == expected_columns
    assert list(features_withheld.columns) == expected_columns
    for col in FORBIDDEN_FEATURE_COLUMNS:
        assert col not in features_applied.columns
    assert "alias_applied" not in features_applied.columns
    assert set(CATEGORICAL_FEATURES) == {"day_of_week", "month"}
    assert set(HISTORY_FEATURES) == set(FEATURE_COLUMNS[:8])
    schema = json.loads((MODELS / "feature_schema.json").read_text())
    assert schema["feature_columns"] == FEATURE_COLUMNS
    assert schema["targets"] == {"alias_applied": "complaint_count_alias_applied", "alias_withheld": "complaint_count_alias_withheld"}
    # First 28 days per ward have NaNs in at least one feature; validation/test have none.
    for split in ("validation", "test"):
        assert features_applied.loc[features_applied["split"] == split, FEATURE_COLUMNS].notna().all().all()
    first28 = features_applied[features_applied["lag_28"].isna()]
    assert len(first28) == 198 * 28
    assert (first28.groupby("ward_no")["date"].min() == pd.Timestamp("2020-02-08")).all()


def _synthetic_panel(targets: dict[int, np.ndarray], start: str = "2020-01-01", days: int = 60) -> pd.DataFrame:
    dates = pd.date_range(start, periods=days, freq="D")
    rows = []
    for ward, values in targets.items():
        assert len(values) == days
        for date, value in zip(dates, values):
            rows.append({"date": date, "ward_no": ward, "complaint_count_alias_applied": float(value)})
    return pd.DataFrame(rows)


def test_lag_and_rolling_features_exact_on_known_sequences():
    days = 60
    a = np.arange(days, dtype=float) + 1.0       # ward 1: 1, 2, 3, ...
    b = np.arange(days, dtype=float) * 10.0 + 5  # ward 2: 5, 15, 25, ...
    panel = _synthetic_panel({1: a, 2: b})
    out = build_features(panel, "complaint_count_alias_applied")
    assert len(out) == 2 * days
    assert list(out.columns) == ["date", "ward_no", "target"] + FEATURE_COLUMNS

    w1 = out[out["ward_no"] == 1].sort_values("date").reset_index(drop=True)
    w2 = out[out["ward_no"] == 2].sort_values("date").reset_index(drop=True)
    # Ward separation: ward 1 features never see ward 2 values.
    for i in range(28, days):
        y = a
        assert w1.loc[i, "lag_1"] == y[i - 1]
        assert w1.loc[i, "lag_7"] == y[i - 7]
        assert w1.loc[i, "lag_14"] == y[i - 14]
        assert w1.loc[i, "lag_28"] == y[i - 28]
        assert w1.loc[i, "roll_mean_7"] == pytest.approx(y[i - 7:i].mean())
        assert w1.loc[i, "roll_mean_14"] == pytest.approx(y[i - 14:i].mean())
        assert w1.loc[i, "roll_mean_28"] == pytest.approx(y[i - 28:i].mean())
        assert w1.loc[i, "roll_max_7"] == y[i - 7:i].max()
        assert w2.loc[i, "lag_1"] == b[i - 1]
        assert w2.loc[i, "roll_mean_7"] == pytest.approx(b[i - 7:i].mean())
    # Features at date t never use y[t] itself.
    assert w1.loc[28, "lag_1"] == w1.loc[28, "target"] - 1
    assert w1.loc[28, "roll_mean_7"] == pytest.approx(w1.loc[21:27, "target"].mean())
    # Calendar features.
    assert (w1["day_of_week"] == w1["date"].dt.day_of_week).all()
    assert (w1["month"] == w1["date"].dt.month).all()
    assert (w1["is_weekend"] == (w1["day_of_week"] >= 5).astype(int)).all()
    # Boundary minimum-period NaNs.
    assert w1.loc[:27, "lag_28"].isna().all()
    assert w1.loc[28:, "lag_28"].notna().all()
    # First row: lag_1 NaN; first 7 rows roll windows NaN until 7 prior observations exist.
    assert np.isnan(w1.loc[0, "lag_1"])
    assert w1.loc[:6, "roll_mean_7"].isna().all()
    assert w1.loc[7, "roll_mean_7"] == pytest.approx(a[0:7].mean())


def test_future_target_mutation_does_not_change_past_features_and_past_mutation_only_changes_future():
    days = 45
    target_col = "complaint_count_alias_applied"
    base = np.linspace(1, 9, days)
    panel = _synthetic_panel({1: base.copy()}, days=days)
    original = build_features(panel, target_col)

    future_day = pd.Timestamp("2020-01-01") + pd.Timedelta(days=40)
    mutated = panel.copy()
    mutated.loc[mutated["date"] == future_day, target_col] = 999.0
    changed = build_features(mutated, target_col)
    upto = original["date"] <= future_day
    for col in FEATURE_COLUMNS:
        a = original.loc[upto, col].to_numpy(dtype=float)
        b = changed.loc[upto, col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        mask = ~np.isnan(a)
        assert np.allclose(a[mask], b[mask]), f"{col} at/before mutated date changed"
    assert changed.loc[changed["date"] == future_day, "target"].iloc[0] == 999.0
    # The next day does see the mutated observation (it becomes lag_1).
    after = changed[changed["date"] == future_day + pd.Timedelta(days=1)].iloc[0]
    assert after["lag_1"] == 999.0

    # Past mutation at t-1 changes t's lag_1 but not t's target or t-1's features.
    past_day = pd.Timestamp("2020-01-01") + pd.Timedelta(days=35)
    mutated_past = panel.copy()
    mutated_past.loc[mutated_past["date"] == past_day, target_col] = 777.0
    changed_past = build_features(mutated_past, "complaint_count_alias_applied")
    same_day = original["date"] == past_day
    for col in FEATURE_COLUMNS:
        a = original.loc[same_day, col].to_numpy(dtype=float)
        b = changed_past.loc[same_day, col].to_numpy(dtype=float)
        mask = ~np.isnan(a)
        assert np.allclose(a[mask], b[mask]), f"same-day feature {col} changed"
    next_day = changed_past[changed_past["date"] == past_day + pd.Timedelta(days=1)].iloc[0]
    assert next_day["lag_1"] == 777.0
    assert next_day["roll_max_7"] == 777.0


def test_separate_alias_scenarios(features_applied, features_withheld, predictions_applied, predictions_withheld):
    # Rows/dates/keys and calendar features align between scenarios.
    for col in ["date", "ward_no", "split", "day_of_week", "month", "is_weekend"]:
        pd.testing.assert_series_equal(features_applied[col], features_withheld[col], check_names=False)
    diff_target = features_applied["target"].to_numpy() != features_withheld["target"].to_numpy()
    diff_wards = set(features_applied.loc[diff_target, "ward_no"].unique())
    assert diff_wards == {3, 65}
    assert diff_target.sum() == 3008
    # Only alias wards can have different historical features.
    non_alias = ~features_applied["ward_no"].isin([3, 65])
    for col in HISTORY_FEATURES:
        a = features_applied.loc[non_alias, col].to_numpy(dtype=float)
        b = features_withheld.loc[non_alias, col].to_numpy(dtype=float)
        assert np.array_equal(np.isnan(a), np.isnan(b)), col
        mask = ~np.isnan(a)
        assert np.allclose(a[mask], b[mask], atol=1e-12), col
    # Alias-ward history features do differ because their target histories differ.
    alias_mask = features_applied["ward_no"].isin([3, 65]).to_numpy()
    assert not np.allclose(features_applied.loc[alias_mask, "lag_1"].fillna(-1), features_withheld.loc[alias_mask, "lag_1"].fillna(-1))

    # Verify each scenario target matches its own source column, not the other.
    panel = pd.read_csv(ROOT / "data" / "processed" / "panel_ward_day.csv.gz", usecols=["date", "ward_no", "complaint_count_alias_applied", "complaint_count_alias_withheld"])
    panel["date"] = pd.to_datetime(panel["date"])
    p = panel.set_index(["ward_no", "date"])
    key = list(zip(features_applied["ward_no"], features_applied["date"]))
    assert np.array_equal(features_applied["target"].to_numpy(), p.loc[key, "complaint_count_alias_applied"].to_numpy())
    assert np.array_equal(features_withheld["target"].to_numpy(), p.loc[key, "complaint_count_alias_withheld"].to_numpy())

    # Predictions are scenario-specific and non-negative.
    for df in (predictions_applied, predictions_withheld):
        assert set(df["model"]) == set(ALL_MODELS)
        assert set(df["split"]) == {"validation", "test"}
        key_cols = ["date", "ward_no", "split", "model"]
        assert not df.duplicated(key_cols).any()
    merged = predictions_applied.merge(predictions_withheld, on=["date", "ward_no", "split", "model"], suffixes=("_a", "_w"), validate="one_to_one")
    for model in ALL_MODELS:
        sub = merged[merged["model"] == model]
        # Alias-applied actuals exceed withheld only on wards 3/65; predictions differ there.
        assert (sub["actual_a"] >= sub["actual_w"]).all()
        if model not in ("poisson_glm", "hgb_poisson"):
            changed_wards = set(sub.loc[~np.isclose(sub["prediction_a"], sub["prediction_w"]), "ward_no"].unique())
            assert changed_wards == {3, 65}, model
            # Non-alias wards must be forecast identically under both scenarios for simple baselines.
            assert (sub.loc[~sub["ward_no"].isin([3, 65]), "prediction_a"] == sub.loc[~sub["ward_no"].isin([3, 65]), "prediction_w"]).all()
        else:
            # Globally refitted ML models may shift slightly elsewhere, but alias wards must respond.
            for ward in (3, 65):
                wsub = sub[sub["ward_no"] == ward]
                assert not np.allclose(wsub["prediction_a"].to_numpy(), wsub["prediction_w"].to_numpy())


def test_non_negative_predictions_and_prediction_schema(predictions_applied, predictions_withheld):
    for scenario, df in [("alias_applied", predictions_applied), ("alias_withheld", predictions_withheld)]:
        assert len(df) == (72468 + 33660) * len(ALL_MODELS) == 636768
        assert np.isfinite(df["prediction"]).all()
        assert (df["prediction"] >= 0).all(), scenario
        assert (df["actual"] >= 0).all()
        assert (df["actual"] == df["actual"].round()).all()
        assert np.allclose(df["residual"], df["actual"] - df["prediction"], atol=1e-9)
        assert not df["date"].between("2020-02-08", "2023-12-31").any()
        for split, n_days in [("validation", 366), ("test", 170)]:
            sub = df[df["split"] == split]
            assert len(sub) == n_days * 198 * len(ALL_MODELS)
            assert sub["date"].nunique() == n_days


def test_metric_calculations_manual_and_edge_cases():
    y = np.array([0.0, 1.0, 2.0, 10.0])
    p = np.array([0.5, 1.5, 1.0, 8.0])
    m = metric_dict(y, p)
    assert m["MAE"] == pytest.approx(np.mean([0.5, 0.5, 1.0, 2.0]))
    assert m["RMSE"] == pytest.approx(np.sqrt(np.mean([0.25, 0.25, 1.0, 4.0])))
    assert m["WAPE"] == pytest.approx(4.0 / 13.0)
    assert m["bias_mean"] == pytest.approx(np.mean(p - y))
    # Poisson deviance manual:
    # y=0: 2*mu; y>0: 2*(y*log(y/mu) - (y-mu))
    manual = 2.0 * np.mean([
        0.5,
        1 * np.log(1 / 1.5) - (1 - 1.5),
        2 * np.log(2 / 1.0) - (2 - 1.0),
        10 * np.log(10 / 8.0) - (10 - 8.0),
    ])
    assert m["poisson_deviance"] == pytest.approx(manual)
    # Zero predictions on positive actual get finite huge penalty (not inf/nan).
    dev = poisson_deviance(np.array([1.0, 0.0]), np.array([0.0, 0.0]))
    assert np.isfinite(dev) and dev > 10  # -log(eps)-1 ~ 12.8 with eps=1e-6
    # Undefined WAPE when actual total is zero.
    assert np.isnan(wape(np.array([0.0, 0.0]), np.array([1.0, 2.0])))
    # Shape mismatch raises.
    with pytest.raises(ValueError):
        metric_dict(np.array([1.0]), np.array([1.0, 2.0]))


def test_saved_metrics_match_predictions(predictions_applied, predictions_withheld, metrics_overall):
    assert len(metrics_overall) == 2 * 2 * 6 * 4 == 96
    assert not metrics_overall.duplicated(["scenario", "split", "model", "level"]).any()
    assert set(metrics_overall["level"]) == {"ward_day", "city_day", "city_month", "ward_month"}
    for scenario, df in [("alias_applied", predictions_applied), ("alias_withheld", predictions_withheld)]:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = df[(df["split"] == split) & (df["model"] == model)]
                row = metrics_overall[(metrics_overall["scenario"] == scenario) & (metrics_overall["split"] == split) & (metrics_overall["model"] == model) & (metrics_overall["level"] == "ward_day")].iloc[0]
                m = metric_dict(sub["actual"].to_numpy(float), sub["prediction"].to_numpy(float))
                for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean"):
                    assert row[metric] == pytest.approx(m[metric], rel=1e-5, abs=1e-6), (scenario, split, model, metric)
                assert row["actual_sum"] == pytest.approx(sub["actual"].sum())
                assert row["pred_sum"] == pytest.approx(sub["prediction"].sum())

                # city-day aggregation consistency
                city = sub.groupby("date", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
                crow = metrics_overall[(metrics_overall["scenario"] == scenario) & (metrics_overall["split"] == split) & (metrics_overall["model"] == model) & (metrics_overall["level"] == "city_day")].iloc[0]
                cm = metric_dict(city["actual"].to_numpy(float), city["prediction"].to_numpy(float))
                assert crow["MAE"] == pytest.approx(cm["MAE"], rel=1e-5)
                assert crow["n_units"] == (366 if split == "validation" else 170)

                # monthly city-wide aggregation consistency
                city_month = sub.assign(month=sub["date"].str[:7]).groupby("month", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
                mrow = metrics_overall[(metrics_overall["scenario"] == scenario) & (metrics_overall["split"] == split) & (metrics_overall["model"] == model) & (metrics_overall["level"] == "city_month")].iloc[0]
                mm = metric_dict(city_month["actual"].to_numpy(float), city_month["prediction"].to_numpy(float))
                assert mrow["WAPE"] == pytest.approx(mm["WAPE"], rel=1e-5)
                assert mrow["actual_sum"] == pytest.approx(sub["actual"].sum())

                # ward-month aggregation consistency
                ward_month = sub.assign(month=sub["date"].str[:7]).groupby(["month", "ward_no"], as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
                wrow = metrics_overall[(metrics_overall["scenario"] == scenario) & (metrics_overall["split"] == split) & (metrics_overall["model"] == model) & (metrics_overall["level"] == "ward_month")].iloc[0]
                wm = metric_dict(ward_month["actual"].to_numpy(float), ward_month["prediction"].to_numpy(float))
                assert wrow["MAE"] == pytest.approx(wm["MAE"], rel=1e-5)


def test_evaluation_outputs_and_alias_sensitivity_tables(predictions_applied, predictions_withheld):
    # Ward table completeness.
    ward = pd.read_csv(REPORTS / "ward_performance.csv")
    assert len(ward) == 2 * 2 * 6 * 198 == 4752
    assert not ward.duplicated(["scenario", "split", "model", "ward_no"]).any()
    assert (ward["MAE"] >= 0).all()

    # Alias sensitivity tables.
    alias_overall = pd.read_csv(REPORTS / "alias_sensitivity_overall.csv")
    assert len(alias_overall) == 2 * 6 * 4 == 48
    test_app = alias_overall[(alias_overall["split"] == "test") & (alias_overall["level"] == "ward_day") & (alias_overall["model"] == "hgb_poisson")].iloc[0]
    assert test_app["delta_actual_sum"] == pytest.approx(-2469.0)
    assert test_app["actual_sum_applied"] - test_app["actual_sum_withheld"] == 2469.0
    assert test_app["delta_MAE"] == pytest.approx(test_app["MAE_withheld"] - test_app["MAE_applied"])

    alias_wards = pd.read_csv(REPORTS / "alias_sensitivity_wards_3_65.csv")
    assert set(alias_wards["ward_no"]) == {3, 65}
    assert len(alias_wards) == 2 * 6 * 2
    # Withheld scenario has zero actual and zero forecast for simple history baselines in alias wards.
    simple = alias_wards[(alias_wards["split"] == "test") & (alias_wards["model"].isin(["naive_lag1", "naive_mean28", "naive_lag7"]))]
    assert (simple["actual_sum_withheld"] == 0).all()
    assert (simple["pred_sum_withheld"] == 0).all()

    alias_city = pd.read_csv(REPORTS / "alias_city_sensitivity.csv")
    assert len(alias_city) == 2 * 6
    assert (alias_city["actual_total_applied"] > alias_city["actual_total_withheld"]).all()
    test_city = alias_city[alias_city["split"] == "test"]
    assert np.allclose(test_city["actual_total_diff"], -2469.0)
    val_city = alias_city[alias_city["split"] == "validation"]
    assert np.allclose(val_city["actual_total_diff"], -3384.0)

    # City zero days: five zero city dates overall, four in validation, zero in test.
    summary = json.loads((REPORTS / "evaluation_summary.json").read_text())
    all_zero = summary["thresholds"]["zero_actual_city_dates_all"]
    assert all_zero == ["2023-02-20", "2024-08-30", "2024-08-31", "2024-09-01", "2024-09-02"]
    for scenario in SCENARIOS:
        assert summary["thresholds"]["zero_actual_city_dates_in_eval"][scenario]["validation"] == ["2024-08-30", "2024-08-31", "2024-09-01", "2024-09-02"]
        assert summary["thresholds"]["zero_actual_city_dates_in_eval"][scenario]["test"] == []
    zero = pd.read_csv(REPORTS / "city_zero_days_analysis.csv")
    assert len(zero) == 2 * 2 * 6
    zval = zero[(zero["split"] == "validation") & (zero["scenario"] == "alias_applied")]
    assert (zval["n_zero_days"] == 4).all()
    assert (zval["actual_total"] == 0).all()
    assert (zval["predicted_city_total_sum"] > 0).all()  # all models missed the four outage days
    ztest = zero[zero["split"] == "test"]
    assert (ztest["n_zero_days"] == 0).all()

    # Required CSV outputs exist and figures are non-empty PNGs.
    for name in [
        "metrics_overall.csv", "metrics_ward_day.csv", "metrics_city_day.csv",
        "metrics_monthly_citywide.csv", "metrics_monthly_ward.csv",
        "ward_performance.csv", "monthly_citywide_series.csv", "slice_metrics.csv",
        "residual_summary.csv", "residual_by_actual_bin.csv", "errors_by_day_of_week.csv",
        "metrics_by_year.csv", "alias_sensitivity_overall.csv",
        "alias_sensitivity_wards_3_65.csv", "alias_city_sensitivity.csv",
        "alias_city_daily_comparison.csv", "evaluation_summary.json",
    ]:
        assert (REPORTS / name).exists(), name
    figures = [
        "fig_city_daily_actual_vs_pred_alias_applied.png",
        "fig_city_daily_actual_vs_pred_alias_withheld.png",
        "fig_monthly_citywide_actual_vs_pred_alias_applied.png",
        "fig_monthly_citywide_actual_vs_pred_alias_withheld.png",
        "fig_ward_totals_actual_vs_pred_alias_applied.png",
        "fig_residual_diagnostics_alias_applied.png",
        "fig_alias_impact_wards_3_65.png",
        "fig_error_by_actual_bin_alias_applied.png",
    ]
    for name in figures:
        path = REPORTS / "figures" / name
        assert path.exists() and path.stat().st_size > 10_000, name
    assert set(summary["plot_files"]) == {f"reports/forecasting/figures/{n}" for n in figures}


def test_weekday_baseline_uses_training_data_only(features_applied):
    train = features_applied[features_applied["split"] == "train"]
    expected = train.groupby(["ward_no", "day_of_week"])["target"].mean().rename("expected").reset_index()
    wk = pd.read_csv(MODELS / "weekday_averages_alias_applied.csv")
    merged = wk.merge(expected, on=["ward_no", "day_of_week"], validate="one_to_one")
    assert len(merged) == 198 * 7
    assert np.allclose(merged["weekday_mean_train"], merged["expected"], rtol=0, atol=1e-9)
    # Including validation/test dates would change the mean, confirming the baseline used train only.
    all_mean = features_applied.groupby(["ward_no", "day_of_week"])["target"].mean().rename("all_mean").reset_index()
    merged2 = wk.merge(all_mean, on=["ward_no", "day_of_week"], validate="one_to_one")
    assert not np.allclose(merged2["weekday_mean_train"], merged2["all_mean"])


def test_model_config_and_no_test_tuning(features_applied):
    config = json.loads((MODELS / "model_config.json").read_text())
    assert config["split"]["train"] == ["2020-02-08", "2023-12-31"]
    assert config["split"]["validation"] == ["2024-01-01", "2024-12-31"]
    assert config["split"]["test"] == ["2025-01-01", "2025-06-19"]
    assert config["split"]["shuffle"] is False
    assert config["split"]["test_used_for_training_or_selection"] is False
    assert config["uses_osm_or_weather"] is False
    assert config["all_models"] == ALL_MODELS
    for scenario in SCENARIOS:
        p = config["poisson_glm"]["scenarios"][scenario]
        assert p["selected_alpha"] in config["poisson_glm"]["alpha_candidates"]
        assert len(p["candidate_results"]) == len(config["poisson_glm"]["alpha_candidates"])
        h = config["hgb_poisson"]["scenarios"][scenario]
        assert h["selected_candidate"] in [c["name"] for c in config["hgb_poisson"]["candidates"]]
        assert len(h["candidate_results"]) == len(config["hgb_poisson"]["candidates"])
        assert config["rows"][scenario]["train_rows_usable"] == 276210
        assert config["rows"][scenario]["validation_rows"] == 72468
    # Candidate selection metric must have been validation deviance, not test.
    for scenario in SCENARIOS:
        default = config["hgb_poisson"]["scenarios"][scenario]
        candidates = default["candidate_results"]
        best = min(candidates, key=lambda r: r["validation_poisson_deviance"])
        assert best["name"] == default["selected_candidate"]
        p_candidates = config["poisson_glm"]["scenarios"][scenario]["candidate_results"]
        p_best = min(p_candidates, key=lambda r: r["validation_poisson_deviance"])
        assert p_best["alpha"] == config["poisson_glm"]["scenarios"][scenario]["selected_alpha"]


# ---------------------------------------------------------------------------
# Phase F1.1 hardening regression tests
# ---------------------------------------------------------------------------
def _assert_metric_close(actual, expected, label: str) -> None:
    if pd.isna(expected):
        assert pd.isna(actual), label
    else:
        assert float(actual) == pytest.approx(float(expected), rel=1e-5, abs=1e-6), label


def test_saved_model_artifacts_reproduce_saved_predictions(
    features_applied, features_withheld, predictions_applied, predictions_withheld
):
    for scenario, features, saved in [
        ("alias_applied", features_applied, predictions_applied),
        ("alias_withheld", features_withheld, predictions_withheld),
    ]:
        ev = features[features["split"].isin(["validation", "test"])].copy()
        assert len(ev) == 72468 + 33660 == 106128
        poisson = joblib.load(MODELS / f"poisson_{scenario}.joblib")
        hgb = joblib.load(MODELS / f"hgb_{scenario}.joblib")
        fresh = ev[["date", "ward_no", "split"]].copy()
        fresh["date"] = fresh["date"].dt.strftime("%Y-%m-%d")
        fresh["poisson_glm"] = np.maximum(poisson.predict(ev[FEATURE_COLUMNS]), 0.0)
        fresh["hgb_poisson"] = np.maximum(hgb.predict(ev[FEATURE_COLUMNS].to_numpy()), 0.0)
        assert np.isfinite(fresh[["poisson_glm", "hgb_poisson"]].to_numpy()).all()
        assert (fresh[["poisson_glm", "hgb_poisson"]].to_numpy() >= 0).all()
        for model in ("poisson_glm", "hgb_poisson"):
            saved_m = saved[saved["model"] == model]
            merged = saved_m.merge(
                fresh[["date", "ward_no", "split", model]],
                on=["date", "ward_no", "split"],
                validate="one_to_one",
            )
            assert len(merged) == len(ev) == 106128
            diff = np.abs(
                merged["prediction"].to_numpy(dtype=float)
                - merged[model].to_numpy(dtype=float)
            )
            assert float(diff.max()) < 1e-9, (scenario, model, float(diff.max()))
            for split in ("validation", "test"):
                assert (merged["split"] == split).sum() == (72468 if split == "validation" else 33660)


def test_saved_model_config_and_artifact_parameters():
    config = json.loads((MODELS / "model_config.json").read_text())
    assert config["poisson_glm"]["max_iter"] == 1000
    assert config["poisson_glm"]["tol"] == 1e-6
    assert config["hgb_poisson"]["loss"] == "poisson"
    assert config["hgb_poisson"]["categorical_features"] == CATEGORICAL_FEATURES
    assert config["hgb_poisson"]["early_stopping"] is False

    for scenario in SCENARIOS:
        # Poisson GLM pipeline structure and fitted parameters.
        poisson = joblib.load(MODELS / f"poisson_{scenario}.joblib")
        assert isinstance(poisson, Pipeline)
        assert [name for name, _ in poisson.steps] == ["preprocess", "model"]
        preprocess = poisson.named_steps["preprocess"]
        assert isinstance(preprocess, ColumnTransformer)
        assert [name for name, _, _ in preprocess.transformers] == [
            "history_log_std", "is_weekend", "calendar_onehot",
        ]
        assert list(preprocess.transformers[0][2]) == HISTORY_FEATURES
        assert list(preprocess.transformers[1][2]) == ["is_weekend"]
        assert list(preprocess.transformers[2][2]) == CATEGORICAL_FEATURES
        hist_pipe = preprocess.transformers_[0][1]
        assert isinstance(hist_pipe, Pipeline)
        assert [name for name, _ in hist_pipe.steps] == ["log1p", "scale"]
        assert isinstance(hist_pipe.named_steps["log1p"], FunctionTransformer)
        assert hist_pipe.named_steps["log1p"].func is np.log1p
        assert isinstance(hist_pipe.named_steps["scale"], StandardScaler)
        scaler = hist_pipe.named_steps["scale"]
        assert len(scaler.mean_) == len(scaler.scale_) == len(HISTORY_FEATURES)
        assert np.isfinite(scaler.mean_).all() and np.isfinite(scaler.scale_).all()
        assert preprocess.transformers[1][1] == "passthrough"
        onehot = preprocess.transformers_[2][1]
        assert isinstance(onehot, OneHotEncoder)
        assert onehot.drop == "first"
        assert onehot.handle_unknown == "ignore"
        assert onehot.sparse_output is False

        pconf = config["poisson_glm"]["scenarios"][scenario]
        pmodel = poisson.named_steps["model"]
        assert isinstance(pmodel, PoissonRegressor)
        assert pconf["target_column"] == SCENARIOS[scenario]
        assert pconf["selected_alpha"] == 0.01
        assert pmodel.alpha == pconf["selected_alpha"]
        assert pmodel.max_iter == 1000
        assert pmodel.tol == 1e-6
        assert pmodel.fit_intercept is True
        assert pmodel.coef_.shape == (26,)
        assert np.isfinite(pmodel.coef_).all() and np.isfinite(pmodel.intercept_)
        assert int(pmodel.n_iter_) > 0

        # HGB Poisson loss, hyperparameters, categorical indices and fitted state.
        hgb = joblib.load(MODELS / f"hgb_{scenario}.joblib")
        assert isinstance(hgb, HistGradientBoostingRegressor)
        hconf = config["hgb_poisson"]["scenarios"][scenario]
        expected_params = hconf["selected_params"]
        assert hconf["target_column"] == SCENARIOS[scenario]
        assert hconf["selected_candidate"] == "lr03_it500"
        assert hgb.loss == "poisson"
        assert hgb.learning_rate == 0.03 == expected_params["learning_rate"]
        assert hgb.max_iter == 500 == expected_params["max_iter"]
        assert hgb.max_leaf_nodes == 31 == expected_params["max_leaf_nodes"]
        assert hgb.min_samples_leaf == 50 == expected_params["min_samples_leaf"]
        assert hgb.l2_regularization == 1.0 == expected_params["l2_regularization"]
        assert hgb.early_stopping is False
        assert hgb.random_state == 42 == config["random_state_hgb"]
        time_of_day_idx = FEATURE_COLUMNS.index("day_of_week")
        month_idx = FEATURE_COLUMNS.index("month")
        assert hgb.categorical_features == [time_of_day_idx, month_idx] == [8, 9]
        assert hgb.n_features_in_ == len(FEATURE_COLUMNS) == 11
        assert int(hgb.n_iter_) == hgb.max_iter == 500


def test_alias_scenario_artifacts_and_history_are_separate(features_applied, features_withheld):
    config = json.loads((MODELS / "model_config.json").read_text())
    for scenario, target_column in SCENARIOS.items():
        assert config["poisson_glm"]["scenarios"][scenario]["target_column"] == target_column
        assert config["hgb_poisson"]["scenarios"][scenario]["target_column"] == target_column

    # Separate artifact files with distinct serialized bytes per model/scenario.
    for stem in ("poisson", "hgb"):
        applied_path = MODELS / f"{stem}_alias_applied.joblib"
        withheld_path = MODELS / f"{stem}_alias_withheld.joblib"
        assert applied_path.exists() and withheld_path.exists()
        assert applied_path.read_bytes() != withheld_path.read_bytes()

    # Poisson fitted coefficients/intercepts differ between scenarios.
    p_app = joblib.load(MODELS / "poisson_alias_applied.joblib")
    p_wh = joblib.load(MODELS / "poisson_alias_withheld.joblib")
    assert p_app is not p_wh
    assert not np.allclose(
        p_app.named_steps["model"].coef_, p_wh.named_steps["model"].coef_, rtol=0, atol=1e-12
    )
    assert p_app.named_steps["model"].intercept_ != p_wh.named_steps["model"].intercept_

    # HGB fitted prediction functions differ even on the same validation feature matrix.
    h_app = joblib.load(MODELS / "hgb_alias_applied.joblib")
    h_wh = joblib.load(MODELS / "hgb_alias_withheld.joblib")
    X_val = features_applied.loc[features_applied["split"] == "validation", FEATURE_COLUMNS].to_numpy()
    assert not np.allclose(h_app.predict(X_val), h_wh.predict(X_val), rtol=0, atol=1e-9)

    # Each scenario's target/history features are recomputed from its own target only.
    panel = pd.read_csv(
        ROOT / "data" / "processed" / "panel_ward_day.csv.gz",
        usecols=["date", "ward_no", "complaint_count_alias_applied", "complaint_count_alias_withheld"],
    )
    panel["date"] = pd.to_datetime(panel["date"])
    expected_by_scenario = {}
    for scenario, target_column in SCENARIOS.items():
        expected_by_scenario[scenario] = build_features(panel, target_column)
    for scenario, saved in [
        ("alias_applied", features_applied),
        ("alias_withheld", features_withheld),
    ]:
        expected = expected_by_scenario[scenario]
        assert np.array_equal(saved["ward_no"].to_numpy(), expected["ward_no"].to_numpy())
        assert np.array_equal(saved["date"].to_numpy(), expected["date"].to_numpy())
        assert np.array_equal(saved["target"].to_numpy(), expected["target"].to_numpy())
        for col in FEATURE_COLUMNS:
            a = saved[col].to_numpy(dtype=float)
            b = expected[col].to_numpy(dtype=float)
            assert np.array_equal(np.isnan(a), np.isnan(b)), (scenario, col)
            mask = ~np.isnan(a)
            assert np.allclose(a[mask], b[mask], rtol=0, atol=1e-12), (scenario, col)
    # Only alias wards 3 and 65 can differ between scenario target/history frames.
    expected_app = expected_by_scenario["alias_applied"]
    expected_wh = expected_by_scenario["alias_withheld"]
    differs = ~np.isclose(expected_app["target"].to_numpy(float), expected_wh["target"].to_numpy(float))
    assert set(expected_app.loc[differs, "ward_no"].unique()) == {3, 65}


def test_all_metrics_overall_across_four_levels_match_predictions(
    predictions_applied, predictions_withheld, metrics_overall
):
    metric_fields = [
        "n_units", "actual_sum", "pred_sum", "mean_actual", "mean_prediction",
        "MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean",
    ]
    assert len(metrics_overall) == 96
    for scenario, preds in [
        ("alias_applied", predictions_applied),
        ("alias_withheld", predictions_withheld),
    ]:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)].copy()
                sub["month"] = sub["date"].str[:7]
                city = sub.groupby("date", as_index=False).agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                )
                city_month = sub.groupby("month", as_index=False).agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                )
                ward_month = sub.groupby(["month", "ward_no"], as_index=False).agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                )
                level_frames = {
                    "ward_day": sub,
                    "city_day": city,
                    "city_month": city_month,
                    "ward_month": ward_month,
                }
                for level, frame in level_frames.items():
                    row = metrics_overall[
                        (metrics_overall["scenario"] == scenario)
                        & (metrics_overall["split"] == split)
                        & (metrics_overall["model"] == model)
                        & (metrics_overall["level"] == level)
                    ]
                    assert len(row) == 1, (scenario, split, model, level)
                    row = row.iloc[0]
                    m = metric_dict(
                        frame["actual"].to_numpy(dtype=float),
                        frame["prediction"].to_numpy(dtype=float),
                    )
                    for field in metric_fields:
                        if field == "n_units":
                            assert int(row[field]) == int(m[field]), (scenario, split, model, level, field)
                        else:
                            _assert_metric_close(row[field], m[field], f"{scenario}/{split}/{model}/{level}/{field}")


def test_diagnostic_tables_match_predictions(
    features_applied, features_withheld, predictions_applied, predictions_withheld
):
    summary = json.loads((REPORTS / "evaluation_summary.json").read_text())
    scenario_frames = [
        ("alias_applied", predictions_applied, features_applied),
        ("alias_withheld", predictions_withheld, features_withheld),
    ]

    # --- ward_performance.csv (4,752 rows) ---
    ward = pd.read_csv(REPORTS / "ward_performance.csv")
    assert len(ward) == 4752
    ward_fields = [
        "actual_sum", "pred_sum", "MAE", "RMSE", "WAPE",
        "poisson_deviance", "bias_mean", "mean_actual", "mean_prediction",
    ]
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                saved = ward[
                    (ward["scenario"] == scenario)
                    & (ward["split"] == split)
                    & (ward["model"] == model)
                ].set_index("ward_no")
                assert len(saved) == 198
                for ward_no, g in sub.groupby("ward_no"):
                    row = saved.loc[ward_no]
                    m = metric_dict(
                        g["actual"].to_numpy(dtype=float),
                        g["prediction"].to_numpy(dtype=float),
                    )
                    assert int(row["n_days"]) == len(g)
                    assert int(row["zero_actual_days"]) == int((g["actual"] == 0).sum())
                    for field in ward_fields:
                        _assert_metric_close(
                            row[field], m[field], f"ward/{scenario}/{split}/{model}/{ward_no}/{field}"
                        )

    # --- monthly_citywide_series.csv (216 rows) ---
    monthly = pd.read_csv(REPORTS / "monthly_citywide_series.csv")
    assert len(monthly) == 216
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)].copy()
                sub["month"] = sub["date"].str[:7]
                agg = sub.groupby("month", as_index=False).agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                ).sort_values("month")
                saved = monthly[
                    (monthly["scenario"] == scenario)
                    & (monthly["split"] == split)
                    & (monthly["model"] == model)
                ].sort_values("month")
                assert list(saved["month"]) == list(agg["month"])
                assert np.allclose(saved["actual"], agg["actual"], rtol=0, atol=1e-6)
                assert np.allclose(saved["prediction"], agg["prediction"], rtol=0, atol=1e-6)
                assert np.allclose(
                    saved["error"], agg["prediction"] - agg["actual"], rtol=0, atol=1e-6
                )
                assert np.allclose(
                    saved["abs_error"], (agg["prediction"] - agg["actual"]).abs(), rtol=0, atol=1e-6
                )
                assert np.allclose(
                    saved["residual"], agg["actual"] - agg["prediction"], rtol=0, atol=1e-6
                )

    # --- slice_metrics.csv (228 rows) ---
    slices = pd.read_csv(REPORTS / "slice_metrics.csv")
    assert len(slices) == 228
    seen_slices = set()
    for scenario, preds, features in scenario_frames:
        p95 = float(
            np.quantile(
                features[features["split"] == "train"].groupby("date")["target"].sum().to_numpy(float),
                0.95,
            )
        )
        assert summary["thresholds"]["city_high_demand_ge_train_p95"][scenario] == pytest.approx(p95)
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                y = sub["actual"].to_numpy(dtype=float)
                p = sub["prediction"].to_numpy(dtype=float)
                city = sub.groupby("date", as_index=False).agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                )
                cy = city["actual"].to_numpy(dtype=float)
                cp = city["prediction"].to_numpy(dtype=float)
                slice_defs = [
                    ("ward_day", "zero_actual", y == 0, None),
                    ("ward_day", "positive_actual", y > 0, None),
                    ("ward_day", "high_demand_ge_10", y >= 10, 10),
                    ("ward_day", "below_10", y < 10, 10),
                    ("ward_day", "alias_wards_3_65", sub["ward_no"].isin([3, 65]).to_numpy(), None),
                    ("ward_day", "other_wards", ~sub["ward_no"].isin([3, 65]).to_numpy(), None),
                    ("city_day", "zero_actual", cy == 0, 0.0),
                    ("city_day", "positive_actual", cy > 0, None),
                    ("city_day", "high_demand_ge_train_p95", cy >= p95, p95),
                    ("city_day", "below_train_p95", cy < p95, p95),
                ]
                for level, slice_name, mask, threshold in slice_defs:
                    mask = np.asarray(mask)
                    if mask.sum() == 0:
                        continue
                    key = (scenario, split, model, level, slice_name)
                    seen_slices.add(key)
                    row = slices[
                        (slices["scenario"] == scenario)
                        & (slices["split"] == split)
                        & (slices["model"] == model)
                        & (slices["level"] == level)
                        & (slices["slice"] == slice_name)
                    ]
                    assert len(row) == 1, key
                    row = row.iloc[0]
                    if threshold is None:
                        assert pd.isna(row["threshold"]), key
                    else:
                        assert row["threshold"] == pytest.approx(float(threshold))
                    if level == "ward_day":
                        m = metric_dict(y[mask], p[mask])
                    else:
                        m = metric_dict(cy[mask], cp[mask])
                    for field in [
                        "n_units", "actual_sum", "pred_sum", "mean_actual",
                        "mean_prediction", "MAE", "RMSE", "WAPE",
                        "poisson_deviance", "bias_mean",
                    ]:
                        _assert_metric_close(row[field], m[field], f"slice/{key}/{field}")
    assert len(seen_slices) == len(slices) == 228

    # --- residual_summary.csv (24 rows) ---
    residual_summary = pd.read_csv(REPORTS / "residual_summary.csv")
    assert len(residual_summary) == 24
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                y = sub["actual"].to_numpy(dtype=float)
                p = sub["prediction"].to_numpy(dtype=float)
                res = y - p
                row = residual_summary[
                    (residual_summary["scenario"] == scenario)
                    & (residual_summary["split"] == split)
                    & (residual_summary["model"] == model)
                ]
                assert len(row) == 1
                row = row.iloc[0]
                assert int(row["n"]) == len(res)
                expected = {
                    "mean_actual": float(np.mean(y)),
                    "mean_prediction": float(np.mean(p)),
                    "mean_residual": float(np.mean(res)),
                    "median_residual": float(np.median(res)),
                    "std_residual": float(np.std(res, ddof=0)),
                    "min_residual": float(np.min(res)),
                    "q05_residual": float(np.quantile(res, 0.05)),
                    "q25_residual": float(np.quantile(res, 0.25)),
                    "q75_residual": float(np.quantile(res, 0.75)),
                    "q95_residual": float(np.quantile(res, 0.95)),
                    "max_residual": float(np.max(res)),
                    "pct_underpredicted": float(np.mean(res > 0) * 100.0),
                    "pct_overpredicted": float(np.mean(res < 0) * 100.0),
                    "pct_exact": float(np.mean(res == 0) * 100.0),
                }
                for field, value in expected.items():
                    _assert_metric_close(
                        row[field], value, f"residual/{scenario}/{split}/{model}/{field}"
                    )

    # --- residual_by_actual_bin.csv (144 rows) ---
    residual_bins = pd.read_csv(REPORTS / "residual_by_actual_bin.csv")
    assert len(residual_bins) == 144
    bins = [-0.5, 0.5, 1.5, 3.5, 7.5, 15.5, np.inf]
    labels = ["0", "1", "2-3", "4-7", "8-15", "16+"]
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)].copy()
                sub["actual_bin"] = pd.cut(sub["actual"], bins=bins, labels=labels)
                for label in labels:
                    g = sub[sub["actual_bin"] == label]
                    assert len(g) > 0
                    row = residual_bins[
                        (residual_bins["scenario"] == scenario)
                        & (residual_bins["split"] == split)
                        & (residual_bins["model"] == model)
                        & (residual_bins["actual_bin"] == label)
                    ]
                    assert len(row) == 1
                    row = row.iloc[0]
                    m = metric_dict(
                        g["actual"].to_numpy(dtype=float),
                        g["prediction"].to_numpy(dtype=float),
                    )
                    for field in [
                        "n_units", "actual_sum", "pred_sum", "mean_actual",
                        "mean_prediction", "MAE", "RMSE", "WAPE",
                        "poisson_deviance", "bias_mean",
                    ]:
                        _assert_metric_close(
                            row[field], m[field], f"resbin/{scenario}/{split}/{model}/{label}/{field}"
                        )

    # --- errors_by_day_of_week.csv (168 rows) ---
    dow_table = pd.read_csv(REPORTS / "errors_by_day_of_week.csv")
    assert len(dow_table) == 168
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                for dow, g in sub.groupby("day_of_week"):
                    row = dow_table[
                        (dow_table["scenario"] == scenario)
                        & (dow_table["split"] == split)
                        & (dow_table["model"] == model)
                        & (dow_table["day_of_week"] == dow)
                    ]
                    assert len(row) == 1
                    row = row.iloc[0]
                    m = metric_dict(
                        g["actual"].to_numpy(dtype=float),
                        g["prediction"].to_numpy(dtype=float),
                    )
                    for field in [
                        "n_units", "actual_sum", "pred_sum", "MAE", "RMSE",
                        "WAPE", "poisson_deviance", "bias_mean",
                    ]:
                        _assert_metric_close(
                            row[field], m[field], f"dow/{scenario}/{split}/{model}/{dow}/{field}"
                        )

    # --- metrics_by_year.csv (24 rows) ---
    year_table = pd.read_csv(REPORTS / "metrics_by_year.csv")
    assert len(year_table) == 24
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)].copy()
                sub["year"] = pd.to_datetime(sub["date"]).dt.year
                for year, g in sub.groupby("year"):
                    row = year_table[
                        (year_table["scenario"] == scenario)
                        & (year_table["split"] == split)
                        & (year_table["model"] == model)
                        & (year_table["year"] == year)
                    ]
                    assert len(row) == 1
                    row = row.iloc[0]
                    m = metric_dict(
                        g["actual"].to_numpy(dtype=float),
                        g["prediction"].to_numpy(dtype=float),
                    )
                    for field in [
                        "n_units", "actual_sum", "pred_sum", "MAE", "RMSE",
                        "WAPE", "poisson_deviance", "bias_mean",
                    ]:
                        _assert_metric_close(
                            row[field], m[field], f"year/{scenario}/{split}/{model}/{year}/{field}"
                        )

    # --- city_zero_days_analysis.csv (24 rows) ---
    zero_table = pd.read_csv(REPORTS / "city_zero_days_analysis.csv")
    assert len(zero_table) == 24
    for scenario, preds, _ in scenario_frames:
        for split in ("validation", "test"):
            zero_dates = summary["thresholds"]["zero_actual_city_dates_in_eval"][scenario][split]
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                row = zero_table[
                    (zero_table["scenario"] == scenario)
                    & (zero_table["split"] == split)
                    & (zero_table["model"] == model)
                ]
                assert len(row) == 1
                row = row.iloc[0]
                assert int(row["n_zero_days"]) == len(zero_dates)
                if not zero_dates:
                    assert int(row["n_ward_days"]) == 0
                    assert row["actual_total"] == 0.0
                    continue
                assert set(str(row["zero_dates"]).split(";")) == set(zero_dates)
                zd = sub[sub["date"].isin(zero_dates)]
                city = sub.groupby("date").agg(
                    actual=("actual", "sum"), prediction=("prediction", "sum")
                )
                zd_city = city[city.index.isin(zero_dates)]
                assert int(row["n_ward_days"]) == len(zd) == 198 * len(zero_dates)
                assert row["actual_total"] == pytest.approx(0.0)
                expected = {
                    "pred_sum_ward_days": float(zd["prediction"].sum()),
                    "mean_pred_ward_day": float(zd["prediction"].mean()),
                    "MAE": float(np.mean(np.abs(zd["actual"] - zd["prediction"]))),
                    "RMSE": float(np.sqrt(np.mean((zd["actual"] - zd["prediction"]) ** 2))),
                    "predicted_city_total_sum": float(zd_city["prediction"].sum()),
                    "mean_predicted_city_daily_total": float(zd_city["prediction"].mean()),
                    "max_predicted_city_daily_total": float(zd_city["prediction"].max()),
                }
                for field, value in expected.items():
                    _assert_metric_close(row[field], value, f"city_zero/{scenario}/{split}/{model}/{field}")


def test_alias_sensitivity_tables_match_predictions(
    predictions_applied, predictions_withheld, metrics_overall
):
    alias_overall = pd.read_csv(REPORTS / "alias_sensitivity_overall.csv")
    assert len(alias_overall) == 48
    metric_fields = [
        "n_units", "actual_sum", "pred_sum", "mean_actual", "mean_prediction",
        "MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean",
    ]
    delta_fields = [
        "actual_sum", "pred_sum", "MAE", "RMSE", "WAPE",
        "poisson_deviance", "bias_mean", "mean_actual", "mean_prediction",
    ]
    for split in ("validation", "test"):
        for model in ALL_MODELS:
            for level in ("ward_day", "city_day", "city_month", "ward_month"):
                row = alias_overall[
                    (alias_overall["split"] == split)
                    & (alias_overall["model"] == model)
                    & (alias_overall["level"] == level)
                ]
                assert len(row) == 1
                row = row.iloc[0]
                assert row["scenario_applied"] == "alias_applied"
                assert row["scenario_withheld"] == "alias_withheld"
                app = metrics_overall[
                    (metrics_overall["scenario"] == "alias_applied")
                    & (metrics_overall["split"] == split)
                    & (metrics_overall["model"] == model)
                    & (metrics_overall["level"] == level)
                ].iloc[0]
                wh = metrics_overall[
                    (metrics_overall["scenario"] == "alias_withheld")
                    & (metrics_overall["split"] == split)
                    & (metrics_overall["model"] == model)
                    & (metrics_overall["level"] == level)
                ].iloc[0]
                for field in metric_fields:
                    _assert_metric_close(
                        row[f"{field}_applied"], app[field],
                        f"alias_overall/{split}/{model}/{level}/{field}_applied",
                    )
                    _assert_metric_close(
                        row[f"{field}_withheld"], wh[field],
                        f"alias_overall/{split}/{model}/{level}/{field}_withheld",
                    )
                for field in delta_fields:
                    _assert_metric_close(
                        row[f"delta_{field}"], float(wh[field]) - float(app[field]),
                        f"alias_overall/{split}/{model}/{level}/delta_{field}",
                    )

    # --- alias_sensitivity_wards_3_65.csv (24 rows) ---
    alias_wards = pd.read_csv(REPORTS / "alias_sensitivity_wards_3_65.csv")
    assert len(alias_wards) == 24
    scenario_preds = {
        "alias_applied": predictions_applied,
        "alias_withheld": predictions_withheld,
    }
    ward_fields = [
        "actual_sum", "pred_sum", "MAE", "RMSE", "WAPE",
        "poisson_deviance", "bias_mean", "mean_actual", "mean_prediction",
    ]
    for split in ("validation", "test"):
        for model in ALL_MODELS:
            for ward_no in (3, 65):
                row = alias_wards[
                    (alias_wards["split"] == split)
                    & (alias_wards["model"] == model)
                    & (alias_wards["ward_no"] == ward_no)
                ]
                assert len(row) == 1
                row = row.iloc[0]
                assert row["scenario_applied"] == "alias_applied"
                assert row["scenario_withheld"] == "alias_withheld"
                metrics_by_side = {}
                for side, scenario in [("applied", "alias_applied"), ("withheld", "alias_withheld")]:
                    preds = scenario_preds[scenario]
                    sub = preds[
                        (preds["split"] == split)
                        & (preds["model"] == model)
                        & (preds["ward_no"] == ward_no)
                    ]
                    m = metric_dict(
                        sub["actual"].to_numpy(dtype=float),
                        sub["prediction"].to_numpy(dtype=float),
                    )
                    metrics_by_side[side] = m
                    assert int(row[f"n_days_{side}"]) == len(sub)
                    assert int(row[f"zero_actual_days_{side}"]) == int((sub["actual"] == 0).sum())
                    for field in ward_fields:
                        _assert_metric_close(
                            row[f"{field}_{side}"], m[field],
                            f"alias_wards/{split}/{model}/w{ward_no}/{field}_{side}",
                        )
                for field in [
                    "actual_sum", "pred_sum", "MAE", "RMSE", "WAPE",
                    "poisson_deviance", "bias_mean",
                ]:
                    expected_delta = float(metrics_by_side["withheld"][field]) - float(
                        metrics_by_side["applied"][field]
                    )
                    _assert_metric_close(
                        row[f"delta_{field}"], expected_delta,
                        f"alias_wards/{split}/{model}/w{ward_no}/delta_{field}",
                    )

    # --- alias_city_sensitivity.csv (12 rows) and daily comparison (3,216 rows) ---
    alias_city = pd.read_csv(REPORTS / "alias_city_sensitivity.csv")
    assert len(alias_city) == 12
    daily_cmp = pd.read_csv(REPORTS / "alias_city_daily_comparison.csv")
    assert len(daily_cmp) == 3216
    city_frames = {}
    for scenario, preds in scenario_preds.items():
        city = preds.groupby(["split", "model", "date"], as_index=False).agg(
            actual=("actual", "sum"), prediction=("prediction", "sum")
        )
        city_frames[scenario] = city
    applied_city = city_frames["alias_applied"].rename(
        columns={"actual": "actual_applied", "prediction": "prediction_applied"}
    )
    withheld_city = city_frames["alias_withheld"].rename(
        columns={"actual": "actual_withheld", "prediction": "prediction_withheld"}
    )
    expected_cmp = applied_city.merge(
        withheld_city, on=["split", "model", "date"], validate="one_to_one"
    )
    expected_cmp["actual_diff_withheld_minus_applied"] = (
        expected_cmp["actual_withheld"] - expected_cmp["actual_applied"]
    )
    expected_cmp["prediction_diff_withheld_minus_applied"] = (
        expected_cmp["prediction_withheld"] - expected_cmp["prediction_applied"]
    )
    merged_cmp = daily_cmp.merge(
        expected_cmp, on=["split", "model", "date"], validate="one_to_one", suffixes=("", "_expected")
    )
    assert len(merged_cmp) == len(daily_cmp) == len(expected_cmp) == 3216
    for col in [
        "actual_applied", "prediction_applied", "actual_withheld", "prediction_withheld",
        "actual_diff_withheld_minus_applied", "prediction_diff_withheld_minus_applied",
    ]:
        assert np.allclose(
            merged_cmp[col].to_numpy(float),
            merged_cmp[f"{col}_expected"].to_numpy(float),
            rtol=0, atol=1e-6,
        ), col

    for split in ("validation", "test"):
        for model in ALL_MODELS:
            row = alias_city[(alias_city["split"] == split) & (alias_city["model"] == model)]
            assert len(row) == 1
            row = row.iloc[0]
            a = applied_city[
                (applied_city["split"] == split) & (applied_city["model"] == model)
            ].sort_values("date")
            w = withheld_city[
                (withheld_city["split"] == split) & (withheld_city["model"] == model)
            ].sort_values("date")
            assert list(a["date"]) == list(w["date"])
            diff = w["prediction_withheld"].to_numpy(float) - a["prediction_applied"].to_numpy(float)
            m_app = metric_dict(
                a["actual_applied"].to_numpy(float), a["prediction_applied"].to_numpy(float)
            )
            m_wh = metric_dict(
                w["actual_withheld"].to_numpy(float), w["prediction_withheld"].to_numpy(float)
            )
            assert int(row["n_days"]) == len(a)
            assert row["actual_total_applied"] == pytest.approx(float(a["actual_applied"].sum()))
            assert row["actual_total_withheld"] == pytest.approx(float(w["actual_withheld"].sum()))
            assert row["actual_total_diff"] == pytest.approx(
                float(w["actual_withheld"].sum() - a["actual_applied"].sum())
            )
            assert row["pred_total_applied"] == pytest.approx(float(a["prediction_applied"].sum()))
            assert row["pred_total_withheld"] == pytest.approx(float(w["prediction_withheld"].sum()))
            assert row["pred_total_diff"] == pytest.approx(float(diff.sum()))
            assert row["mean_daily_abs_pred_diff"] == pytest.approx(float(np.mean(np.abs(diff))))
            assert row["max_daily_abs_pred_diff"] == pytest.approx(float(np.max(np.abs(diff))))
            for side, m in [("applied", m_app), ("withheld", m_wh)]:
                _assert_metric_close(
                    row[f"city_day_MAE_{side}"], m["MAE"],
                    f"alias_city/{split}/{model}/MAE_{side}",
                )
                _assert_metric_close(
                    row[f"city_day_WAPE_{side}"], m["WAPE"],
                    f"alias_city/{split}/{model}/WAPE_{side}",
                )
                _assert_metric_close(
                    row[f"city_day_poisson_deviance_{side}"], m["poisson_deviance"],
                    f"alias_city/{split}/{model}/dev_{side}",
                )
                _assert_metric_close(
                    row[f"city_day_bias_{side}"], m["bias_mean"],
                    f"alias_city/{split}/{model}/bias_{side}",
                )


def test_modeling_frames_cover_only_train_and_validation_permitted_dates(features_applied):
    train_all, train, validation = prepare_modeling_frames(features_applied)
    assert len(train_all) == 281754
    assert len(train) == 276210
    assert len(validation) == 72468
    assert set(train_all["split"]) == {"train"}
    assert set(train["split"]) == {"train"}
    assert set(validation["split"]) == {"validation"}

    train_start, train_end = SPLIT_BOUNDS["train"]
    val_start, val_end = SPLIT_BOUNDS["validation"]
    test_start = SPLIT_BOUNDS["test"][0]
    assert train_all["date"].min() == train_start and train_all["date"].max() == train_end
    assert train["date"].min() == pd.Timestamp("2020-03-07")
    assert train["date"].max() == train_end
    assert train["date"].between(train_start, train_end).all()
    assert validation["date"].min() == val_start and validation["date"].max() == val_end
    assert validation["date"].between(val_start, val_end).all()
    assert train["date"].max() < validation["date"].min()
    assert validation["date"].max() < test_start

    test_rows = features_applied[features_applied["split"] == "test"]
    test_dates = set(test_rows["date"])
    test_keys = set(zip(test_rows["date"], test_rows["ward_no"]))
    for frame in (train_all, train, validation):
        assert not frame["date"].isin(test_dates).any()
        assert frame["date"].max() < test_start
        frame_keys = set(zip(frame["date"], frame["ward_no"]))
        assert frame_keys.isdisjoint(test_keys)
        assert frame["split"].isin(["train", "validation"]).all()


def test_modeling_frames_reject_test_relabeling_and_ignore_test_mutations(features_applied):
    # A 2025 test row relabeled as train or validation is rejected by date guards.
    test_idx = features_applied.index[features_applied["split"] == "test"][0]
    for bad_split in ("train", "validation"):
        tampered = features_applied.copy()
        tampered.loc[test_idx, "split"] = bad_split
        with pytest.raises(ValueError, match="Split labels do not match"):
            prepare_modeling_frames(tampered)

    # A train row whose date is moved into the 2025 test range is also rejected.
    train_idx = features_applied.index[features_applied["split"] == "train"][0]
    tampered = features_applied.copy()
    tampered.loc[train_idx, "date"] = pd.Timestamp("2025-01-01")
    with pytest.raises(ValueError, match="Split labels do not match"):
        prepare_modeling_frames(tampered)

    # Mutating test-row targets/features must not change modeling frames at all,
    # proving test rows are physically excluded before fitting/preprocessing.
    baseline = prepare_modeling_frames(features_applied)
    mutated = features_applied.copy()
    test_mask = mutated["split"] == "test"
    assert test_mask.sum() == 33660
    mutated.loc[test_mask, "target"] = 999999.0
    for col in FEATURE_COLUMNS:
        mutated.loc[test_mask, col] = -12345.0
    changed = prepare_modeling_frames(mutated)
    for before, after in zip(baseline, changed):
        pd.testing.assert_frame_equal(before, after)
    # Only train/validation frames remain usable; 2025 rows are absent.
    train_all, train, validation = baseline
    assert train_all["date"].max() < SPLIT_BOUNDS["test"][0]
    assert train["date"].max() < SPLIT_BOUNDS["test"][0]
    assert validation["date"].max() < SPLIT_BOUNDS["test"][0]
