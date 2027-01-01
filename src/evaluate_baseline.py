"""Phase F1 Steps 5-6: Evaluate baseline forecasts and alias sensitivity.

Reads the trained artifacts and validation/test predictions, computes metrics
at ward-day, city-day, monthly, and individual-ward levels, runs slice,
residual and alias sensitivity analyses, saves plots and result CSVs.

The test period (2025-01-01..2025-06-19) is only predicted/evaluated here;
nothing is fitted or selected on it.

Outputs:
  models/baseline/predictions_<scenario>.csv.gz
  reports/forecasting/*.csv
  reports/forecasting/figures/*.png
  reports/forecasting/evaluation_summary.json

Run:
  .venv/bin/python src/evaluate_baseline.py
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from forecasting_utils import (
    ALL_MODELS,
    FEATURE_COLUMNS,
    FIGURES_DIR,
    HIGH_DEMAND_WARD_DAY_THRESHOLD,
    MODEL_DESCRIPTIONS,
    MODELS_DIR,
    REPORTS_DIR,
    SCENARIOS,
    ensure_dirs,
    load_features,
    metric_dict,
    write_json,
)

EVAL_SPLITS = ["validation", "test"]
MODEL_COLORS = {
    "naive_lag1": "#7f7f7f",
    "naive_lag7": "#bcbd22",
    "naive_mean28": "#17becf",
    "weekday_mean_train": "#9467bd",
    "poisson_glm": "#ff7f0e",
    "hgb_poisson": "#d62728",
}
MODEL_LINESTYLES = {
    "naive_lag1": ":",
    "naive_lag7": "-.",
    "naive_mean28": "--",
    "weekday_mean_train": (0, (3, 1, 1, 1)),
    "poisson_glm": "-",
    "hgb_poisson": "-",
}

CORE_COLS = [
    "scenario", "split", "model", "level", "n_units", "actual_sum", "pred_sum",
    "mean_actual", "mean_prediction", "MAE", "RMSE", "WAPE",
    "poisson_deviance", "bias_mean",
]


def _check_predictions(pred: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(pred, dtype=float)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite predictions from {name}")
    if (arr < 0).any():
        raise ValueError(f"Negative predictions from {name}")
    return arr


def build_predictions(scenario: str, features: pd.DataFrame) -> pd.DataFrame:
    """Generate validation+test predictions for all six models in one scenario."""
    ev = features[features["split"].isin(EVAL_SPLITS)].copy()
    assert set(ev["split"]) == set(EVAL_SPLITS)
    assert ev[FEATURE_COLUMNS].notna().all().all()
    actual = ev["target"].to_numpy(dtype=float)

    preds: dict[str, np.ndarray] = {
        "naive_lag1": _check_predictions(ev["lag_1"].to_numpy(dtype=float), "naive_lag1"),
        "naive_lag7": _check_predictions(ev["lag_7"].to_numpy(dtype=float), "naive_lag7"),
        "naive_mean28": _check_predictions(ev["roll_mean_28"].to_numpy(dtype=float), "naive_mean28"),
    }
    wk = pd.read_csv(MODELS_DIR / f"weekday_averages_{scenario}.csv")
    wk_map = wk.set_index(["ward_no", "day_of_week"])["weekday_mean_train"]
    key = pd.MultiIndex.from_frame(ev[["ward_no", "day_of_week"]])
    weekday_pred = wk_map.reindex(key).to_numpy(dtype=float)
    if np.isnan(weekday_pred).any():
        raise ValueError("Missing weekday-average prediction for some ward/day-of-week")
    preds["weekday_mean_train"] = _check_predictions(weekday_pred, "weekday_mean_train")

    poisson = joblib.load(MODELS_DIR / f"poisson_{scenario}.joblib")
    hgb = joblib.load(MODELS_DIR / f"hgb_{scenario}.joblib")
    preds["poisson_glm"] = _check_predictions(
        np.maximum(poisson.predict(ev[FEATURE_COLUMNS]), 0.0), "poisson_glm"
    )
    preds["hgb_poisson"] = _check_predictions(
        np.maximum(hgb.predict(ev[FEATURE_COLUMNS].to_numpy()), 0.0), "hgb_poisson"
    )

    frames = []
    base = ev[["date", "ward_no", "split", "day_of_week", "month"]].reset_index(drop=True)
    for model in ALL_MODELS:
        frame = base.copy()
        frame["model"] = model
        frame["actual"] = actual
        frame["prediction"] = preds[model]
        frame["residual"] = frame["actual"] - frame["prediction"]
        frames.append(frame)
    out = pd.concat(frames, ignore_index=True)
    out = out[["date", "ward_no", "split", "day_of_week", "month", "model", "actual", "prediction", "residual"]]
    return out


def metric_record(scenario: str, split: str, model: str, level: str, y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    m = metric_dict(y, p)
    return {"scenario": scenario, "split": split, "model": model, "level": level, **m}


def slice_record(
    scenario: str, split: str, model: str, level: str, slice_name: str,
    y: np.ndarray, p: np.ndarray, threshold: float | None = None,
) -> dict[str, Any]:
    m = metric_dict(y, p)
    return {
        "scenario": scenario, "split": split, "model": model, "level": level,
        "slice": slice_name, "threshold": threshold, **m,
    }


def main() -> None:
    t0 = time.time()
    ensure_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config = json.loads((MODELS_DIR / "model_config.json").read_text())

    all_metrics: list[dict[str, Any]] = []
    ward_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    zero_rows: list[dict[str, Any]] = []
    residual_rows: list[dict[str, Any]] = []
    residual_bin_rows: list[dict[str, Any]] = []
    dow_rows: list[dict[str, Any]] = []
    year_rows: list[dict[str, Any]] = []
    monthly_series_frames: list[pd.DataFrame] = []
    city_daily_frames: dict[str, pd.DataFrame] = {}
    predictions_by_scenario: dict[str, pd.DataFrame] = {}
    thresholds: dict[str, Any] = {
        "high_demand_ward_day_ge": HIGH_DEMAND_WARD_DAY_THRESHOLD,
        "city_high_demand_ge_train_p95": {},
        "zero_actual_city_dates_in_eval": {},
    }

    for scenario, target_column in SCENARIOS.items():
        print(f"\n=== Evaluating scenario: {scenario} ({target_column}) ===")
        features = load_features(scenario)
        preds = build_predictions(scenario, features)
        predictions_by_scenario[scenario] = preds
        preds_out = preds.copy()
        preds_out["date"] = preds_out["date"].dt.strftime("%Y-%m-%d")
        preds_out.to_csv(MODELS_DIR / f"predictions_{scenario}.csv.gz", index=False, compression="gzip")

        # Training-only city threshold for high-demand city days (never from test).
        train_city = features[features["split"] == "train"].groupby("date")["target"].sum()
        city_p95 = float(np.quantile(train_city.to_numpy(dtype=float), 0.95))
        thresholds["city_high_demand_ge_train_p95"][scenario] = city_p95
        zero_city_dates_all = sorted(
            features.groupby("date")["target"].sum().loc[lambda s: s == 0].index.strftime("%Y-%m-%d").tolist()
        )
        thresholds["zero_actual_city_dates_all"] = sorted(
            set(thresholds.get("zero_actual_city_dates_all", []) + zero_city_dates_all)
        )

        preds["month_str"] = preds["date"].dt.strftime("%Y-%m")
        preds["year"] = preds["date"].dt.year

        # ---------------- city daily / monthly tables ----------------
        city = (
            preds.groupby(["split", "model", "date"], as_index=False)
            .agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
            .sort_values(["split", "model", "date"])
        )
        city["city_residual"] = city["actual"] - city["prediction"]
        city["error"] = city["prediction"] - city["actual"]
        city_daily_frames[scenario] = city.copy()
        zero_dates_by_split = {
            split: sorted(
                city.loc[(city["split"] == split) & (city["actual"] == 0), "date"]
                .dt.strftime("%Y-%m-%d")
                .unique()
                .tolist()
            )
            for split in EVAL_SPLITS
        }
        thresholds["zero_actual_city_dates_in_eval"][scenario] = zero_dates_by_split
        zero_dates = sorted({d for dates in zero_dates_by_split.values() for d in dates})

        city_month = (
            city.assign(month=city["date"].dt.strftime("%Y-%m"))
            .groupby(["split", "model", "month"], as_index=False)
            .agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
            .sort_values(["split", "model", "month"])
        )
        city_month["error"] = city_month["prediction"] - city_month["actual"]
        city_month["abs_error"] = city_month["error"].abs()
        city_month["residual"] = city_month["actual"] - city_month["prediction"]
        ms = city_month.copy()
        ms["scenario"] = scenario
        ms = ms[["scenario", "split", "model", "month", "actual", "prediction", "error", "abs_error", "residual"]]
        monthly_series_frames.append(ms)

        ward_month = (
            preds.groupby(["split", "model", "ward_no", "month_str"], as_index=False)
            .agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
        )

        # ---------------- per split/model metrics ----------------
        for split in EVAL_SPLITS:
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                y = sub["actual"].to_numpy(dtype=float)
                p = sub["prediction"].to_numpy(dtype=float)
                all_metrics.append(metric_record(scenario, split, model, "ward_day", y, p))

                csub = city[(city["split"] == split) & (city["model"] == model)]
                all_metrics.append(metric_record(
                    scenario, split, model, "city_day",
                    csub["actual"].to_numpy(dtype=float), csub["prediction"].to_numpy(dtype=float),
                ))
                msub = city_month[(city_month["split"] == split) & (city_month["model"] == model)]
                all_metrics.append(metric_record(
                    scenario, split, model, "city_month",
                    msub["actual"].to_numpy(dtype=float), msub["prediction"].to_numpy(dtype=float),
                ))
                wmsub = ward_month[(ward_month["split"] == split) & (ward_month["model"] == model)]
                all_metrics.append(metric_record(
                    scenario, split, model, "ward_month",
                    wmsub["actual"].to_numpy(dtype=float), wmsub["prediction"].to_numpy(dtype=float),
                ))

                # ---- slices at ward-day level ----
                slice_defs = [
                    ("ward_day", "zero_actual", y == 0, None),
                    ("ward_day", "positive_actual", y > 0, None),
                    ("ward_day", f"high_demand_ge_{HIGH_DEMAND_WARD_DAY_THRESHOLD}", y >= HIGH_DEMAND_WARD_DAY_THRESHOLD, HIGH_DEMAND_WARD_DAY_THRESHOLD),
                    ("ward_day", f"below_{HIGH_DEMAND_WARD_DAY_THRESHOLD}", y < HIGH_DEMAND_WARD_DAY_THRESHOLD, HIGH_DEMAND_WARD_DAY_THRESHOLD),
                    ("ward_day", "alias_wards_3_65", sub["ward_no"].isin([3, 65]).to_numpy(), None),
                    ("ward_day", "other_wards", ~sub["ward_no"].isin([3, 65]).to_numpy(), None),
                ]
                for level, slice_name, mask, threshold in slice_defs:
                    mask = np.asarray(mask)
                    if mask.sum() == 0:
                        continue
                    slice_rows.append(slice_record(
                        scenario, split, model, level, slice_name, y[mask], p[mask], threshold,
                    ))
                # ---- slices at city-day level ----
                cy = csub["actual"].to_numpy(dtype=float)
                cp = csub["prediction"].to_numpy(dtype=float)
                city_slice_defs = [
                    ("city_day", "zero_actual", cy == 0, 0.0),
                    ("city_day", "positive_actual", cy > 0, None),
                    ("city_day", "high_demand_ge_train_p95", cy >= city_p95, city_p95),
                    ("city_day", "below_train_p95", cy < city_p95, city_p95),
                ]
                for level, slice_name, mask, threshold in city_slice_defs:
                    mask = np.asarray(mask)
                    if mask.sum() == 0:
                        continue
                    slice_rows.append(slice_record(
                        scenario, split, model, level, slice_name, cy[mask], cp[mask], threshold,
                    ))

                # ---- zero city days analysis ----
                split_zero_dates = zero_dates_by_split[split]
                if len(split_zero_dates) == 0:
                    zero_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "n_zero_days": 0, "zero_dates": "", "n_ward_days": 0,
                        "actual_total": 0.0, "pred_sum_ward_days": np.nan,
                        "mean_pred_ward_day": np.nan, "MAE": np.nan, "RMSE": np.nan,
                        "predicted_city_total_sum": np.nan,
                        "mean_predicted_city_daily_total": np.nan,
                        "max_predicted_city_daily_total": np.nan,
                    })
                else:
                    zd_mask = sub["date"].dt.strftime("%Y-%m-%d").isin(split_zero_dates).to_numpy()
                    zd = sub.loc[zd_mask]
                    zd_city = csub[csub["date"].dt.strftime("%Y-%m-%d").isin(split_zero_dates)]
                    zero_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "n_zero_days": len(split_zero_dates),
                        "zero_dates": ";".join(split_zero_dates),
                        "n_ward_days": int(len(zd)),
                        "actual_total": float(zd["actual"].sum()),
                        "pred_sum_ward_days": float(zd["prediction"].sum()),
                        "mean_pred_ward_day": float(zd["prediction"].mean()),
                        "MAE": float(np.mean(np.abs(zd["actual"] - zd["prediction"]))),
                        "RMSE": float(np.sqrt(np.mean((zd["actual"] - zd["prediction"]) ** 2))),
                        "predicted_city_total_sum": float(zd_city["prediction"].sum()),
                        "mean_predicted_city_daily_total": float(zd_city["prediction"].mean()),
                        "max_predicted_city_daily_total": float(zd_city["prediction"].max()),
                    })

                # ---- residual summary (residual = actual - prediction) ----
                res = y - p
                residual_rows.append({
                    "scenario": scenario, "split": split, "model": model,
                    "n": int(len(res)),
                    "mean_actual": float(np.mean(y)), "mean_prediction": float(np.mean(p)),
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
                })

                # ---- residual by actual-count bin ----
                bins = [-0.5, 0.5, 1.5, 3.5, 7.5, 15.5, np.inf]
                labels = ["0", "1", "2-3", "4-7", "8-15", "16+"]
                bin_ids = pd.cut(sub["actual"], bins=bins, labels=labels)
                for label in labels:
                    mask = (bin_ids == label).to_numpy()
                    if mask.sum() == 0:
                        continue
                    m = metric_dict(y[mask], p[mask])
                    residual_bin_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "actual_bin": label, "n_units": int(mask.sum()),
                        "actual_sum": m["actual_sum"], "pred_sum": m["pred_sum"],
                        "mean_actual": m["mean_actual"], "mean_prediction": m["mean_prediction"],
                        "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"], "bias_mean": m["bias_mean"],
                    })

                # ---- errors by day of week ----
                for dow, g in sub.groupby("day_of_week"):
                    m = metric_dict(g["actual"].to_numpy(float), g["prediction"].to_numpy(float))
                    dow_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "day_of_week": int(dow), "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"], "pred_sum": m["pred_sum"],
                        "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"], "bias_mean": m["bias_mean"],
                    })

                # ---- yearly ward-day metrics ----
                for year, g in sub.groupby("year"):
                    m = metric_dict(g["actual"].to_numpy(float), g["prediction"].to_numpy(float))
                    year_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "year": int(year), "n_units": m["n_units"],
                        "actual_sum": m["actual_sum"], "pred_sum": m["pred_sum"],
                        "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"], "bias_mean": m["bias_mean"],
                    })

        # ---------------- ward-level performance ----------------
        for split in EVAL_SPLITS:
            for model in ALL_MODELS:
                sub = preds[(preds["split"] == split) & (preds["model"] == model)]
                for ward_no, g in sub.groupby("ward_no"):
                    m = metric_dict(g["actual"].to_numpy(float), g["prediction"].to_numpy(float))
                    ward_rows.append({
                        "scenario": scenario, "split": split, "model": model,
                        "ward_no": int(ward_no), "n_days": int(len(g)),
                        "zero_actual_days": int((g["actual"] == 0).sum()),
                        "actual_sum": m["actual_sum"], "pred_sum": m["pred_sum"],
                        "MAE": m["MAE"], "RMSE": m["RMSE"], "WAPE": m["WAPE"],
                        "poisson_deviance": m["poisson_deviance"], "bias_mean": m["bias_mean"],
                        "mean_actual": m["mean_actual"], "mean_prediction": m["mean_prediction"],
                    })
        print(f"[{scenario}] predictions saved; basic evaluations complete")

    # ---------------- save core tables ----------------
    metrics_df = pd.DataFrame(all_metrics)[CORE_COLS]
    metrics_df.to_csv(REPORTS_DIR / "metrics_overall.csv", index=False)
    metrics_df[metrics_df["level"] == "ward_day"].to_csv(REPORTS_DIR / "metrics_ward_day.csv", index=False)
    metrics_df[metrics_df["level"] == "city_day"].to_csv(REPORTS_DIR / "metrics_city_day.csv", index=False)
    metrics_df[metrics_df["level"] == "city_month"].to_csv(REPORTS_DIR / "metrics_monthly_citywide.csv", index=False)
    metrics_df[metrics_df["level"] == "ward_month"].to_csv(REPORTS_DIR / "metrics_monthly_ward.csv", index=False)

    ward_df = pd.DataFrame(ward_rows)
    ward_df.to_csv(REPORTS_DIR / "ward_performance.csv", index=False)

    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(REPORTS_DIR / "slice_metrics.csv", index=False)

    zero_df = pd.DataFrame(zero_rows)
    zero_df.to_csv(REPORTS_DIR / "city_zero_days_analysis.csv", index=False)

    residual_df = pd.DataFrame(residual_rows)
    residual_df.to_csv(REPORTS_DIR / "residual_summary.csv", index=False)

    resid_bin_df = pd.DataFrame(residual_bin_rows)
    resid_bin_df.to_csv(REPORTS_DIR / "residual_by_actual_bin.csv", index=False)

    dow_df = pd.DataFrame(dow_rows)
    dow_df.to_csv(REPORTS_DIR / "errors_by_day_of_week.csv", index=False)

    year_df = pd.DataFrame(year_rows)
    year_df.to_csv(REPORTS_DIR / "metrics_by_year.csv", index=False)

    monthly_series = pd.concat(monthly_series_frames, ignore_index=True)
    monthly_series.to_csv(REPORTS_DIR / "monthly_citywide_series.csv", index=False)

    # ---------------- alias sensitivity comparisons ----------------
    app = metrics_df[metrics_df["scenario"] == "alias_applied"].set_index(["split", "model", "level"])
    wh = metrics_df[metrics_df["scenario"] == "alias_withheld"].set_index(["split", "model", "level"])
    alias_overall = app.add_suffix("_applied").join(wh.add_suffix("_withheld")).reset_index()
    for metric in ["actual_sum", "pred_sum", "MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean", "mean_actual", "mean_prediction"]:
        alias_overall[f"delta_{metric}"] = alias_overall[f"{metric}_withheld"] - alias_overall[f"{metric}_applied"]
    alias_overall.to_csv(REPORTS_DIR / "alias_sensitivity_overall.csv", index=False)

    wa = ward_df[ward_df["scenario"] == "alias_applied"].set_index(["split", "model", "ward_no"])
    ww = ward_df[ward_df["scenario"] == "alias_withheld"].set_index(["split", "model", "ward_no"])
    alias_wards = wa.add_suffix("_applied").join(ww.add_suffix("_withheld")).reset_index()
    for metric in ["actual_sum", "pred_sum", "MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean"]:
        alias_wards[f"delta_{metric}"] = alias_wards[f"{metric}_withheld"] - alias_wards[f"{metric}_applied"]
    alias_wards = alias_wards[alias_wards["ward_no"].isin([3, 65])].sort_values(["split", "ward_no", "model"])
    alias_wards.to_csv(REPORTS_DIR / "alias_sensitivity_wards_3_65.csv", index=False)

    # City daily comparison by scenario
    ca = city_daily_frames["alias_applied"].rename(
        columns={"actual": "actual_applied", "prediction": "prediction_applied"}
    )[["split", "model", "date", "actual_applied", "prediction_applied"]]
    cw = city_daily_frames["alias_withheld"].rename(
        columns={"actual": "actual_withheld", "prediction": "prediction_withheld"}
    )[["split", "model", "date", "actual_withheld", "prediction_withheld"]]
    city_cmp = ca.merge(cw, on=["split", "model", "date"], how="inner", validate="one_to_one")
    city_cmp["actual_diff_withheld_minus_applied"] = city_cmp["actual_withheld"] - city_cmp["actual_applied"]
    city_cmp["prediction_diff_withheld_minus_applied"] = city_cmp["prediction_withheld"] - city_cmp["prediction_applied"]
    city_cmp["actual_applied"] = city_cmp["actual_applied"]
    city_cmp_out = city_cmp.copy()
    city_cmp_out["date"] = city_cmp_out["date"].dt.strftime("%Y-%m-%d")
    city_cmp_out.to_csv(REPORTS_DIR / "alias_city_daily_comparison.csv", index=False)

    alias_city_rows = []
    for (split, model), g in city_cmp.groupby(["split", "model"]):
        m_app = metric_dict(g["actual_applied"].to_numpy(float), g["prediction_applied"].to_numpy(float))
        m_wh = metric_dict(g["actual_withheld"].to_numpy(float), g["prediction_withheld"].to_numpy(float))
        diff = (g["prediction_withheld"] - g["prediction_applied"]).to_numpy(float)
        alias_city_rows.append({
            "split": split, "model": model,
            "n_days": int(len(g)),
            "actual_total_applied": float(g["actual_applied"].sum()),
            "actual_total_withheld": float(g["actual_withheld"].sum()),
            "actual_total_diff": float(g["actual_withheld"].sum() - g["actual_applied"].sum()),
            "pred_total_applied": float(g["prediction_applied"].sum()),
            "pred_total_withheld": float(g["prediction_withheld"].sum()),
            "pred_total_diff": float(g["prediction_withheld"].sum() - g["prediction_applied"].sum()),
            "mean_daily_abs_pred_diff": float(np.mean(np.abs(diff))),
            "max_daily_abs_pred_diff": float(np.max(np.abs(diff))),
            "city_day_MAE_applied": m_app["MAE"], "city_day_MAE_withheld": m_wh["MAE"],
            "city_day_WAPE_applied": m_app["WAPE"], "city_day_WAPE_withheld": m_wh["WAPE"],
            "city_day_poisson_deviance_applied": m_app["poisson_deviance"],
            "city_day_poisson_deviance_withheld": m_wh["poisson_deviance"],
            "city_day_bias_applied": m_app["bias_mean"],
            "city_day_bias_withheld": m_wh["bias_mean"],
        })
    alias_city = pd.DataFrame(alias_city_rows)
    alias_city.to_csv(REPORTS_DIR / "alias_city_sensitivity.csv", index=False)

    # ---------------- summary JSON ----------------
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "phase": "F1",
        "targets": {
            "alias_applied": "complaint_count_alias_applied",
            "alias_withheld": "complaint_count_alias_withheld",
        },
        "splits": config["split"],
        "evaluation_rows_per_scenario": int(
            sum(len(v) for v in predictions_by_scenario.values()) // len(predictions_by_scenario)
        ),
        "evaluation_rows_total": int(sum(len(v) for v in predictions_by_scenario.values())),
        "thresholds": thresholds,
        "selected_models": {
            "poisson_glm": {s: config["poisson_glm"]["scenarios"][s]["selected_alpha"] for s in SCENARIOS},
            "hgb_poisson": {s: config["hgb_poisson"]["scenarios"][s]["selected_candidate"] for s in SCENARIOS},
        },
        "model_descriptions": MODEL_DESCRIPTIONS,
        "outputs": {
            "predictions": [f"models/baseline/predictions_{s}.csv.gz" for s in SCENARIOS],
            "metrics_overall": "reports/forecasting/metrics_overall.csv",
            "ward_performance": "reports/forecasting/ward_performance.csv",
            "monthly_citywide_series": "reports/forecasting/monthly_citywide_series.csv",
            "slice_metrics": "reports/forecasting/slice_metrics.csv",
            "city_zero_days_analysis": "reports/forecasting/city_zero_days_analysis.csv",
            "alias_sensitivity_overall": "reports/forecasting/alias_sensitivity_overall.csv",
            "alias_sensitivity_wards_3_65": "reports/forecasting/alias_sensitivity_wards_3_65.csv",
            "alias_city_sensitivity": "reports/forecasting/alias_city_sensitivity.csv",
        },
        "plot_files": [
            "reports/forecasting/figures/fig_city_daily_actual_vs_pred_alias_applied.png",
            "reports/forecasting/figures/fig_city_daily_actual_vs_pred_alias_withheld.png",
            "reports/forecasting/figures/fig_monthly_citywide_actual_vs_pred_alias_applied.png",
            "reports/forecasting/figures/fig_monthly_citywide_actual_vs_pred_alias_withheld.png",
            "reports/forecasting/figures/fig_ward_totals_actual_vs_pred_alias_applied.png",
            "reports/forecasting/figures/fig_residual_diagnostics_alias_applied.png",
            "reports/forecasting/figures/fig_alias_impact_wards_3_65.png",
            "reports/forecasting/figures/fig_error_by_actual_bin_alias_applied.png",
        ],
        "runtime_seconds": round(time.time() - t0, 2),
    }
    write_json(REPORTS_DIR / "evaluation_summary.json", summary)

    # ---------------- plots ----------------
    make_plots(
        predictions_by_scenario=predictions_by_scenario,
        city_daily_frames=city_daily_frames,
        monthly_series=monthly_series,
        residual_bin_df=resid_bin_df,
        ward_df=ward_df,
    )

    print(f"\nEvaluation complete in {time.time() - t0:.1f}s")
    print(f"Prediction rows per scenario: {summary['evaluation_rows_per_scenario']:,} (total {summary['evaluation_rows_total']:,})")
    print("Wrote metrics/analyses to reports/forecasting/")
    print(f"Overall metric rows: {len(metrics_df)}")


def make_plots(
    predictions_by_scenario: dict[str, pd.DataFrame],
    city_daily_frames: dict[str, pd.DataFrame],
    monthly_series: pd.DataFrame,
    residual_bin_df: pd.DataFrame,
    ward_df: pd.DataFrame,
) -> None:
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 7,
        "figure.max_open_warning": 0,
    })

    # 1-2. City daily actual vs predicted for each scenario
    for scenario in SCENARIOS:
        city = city_daily_frames[scenario]
        fig, axes = plt.subplots(2, 1, figsize=(15, 8.5))
        for ax, split in zip(axes, EVAL_SPLITS):
            sub = city[city["split"] == split]
            model0 = ALL_MODELS[0]
            a = sub[sub["model"] == model0].sort_values("date")
            ax.plot(a["date"], a["actual"], color="black", lw=1.8, label="Actual", zorder=5)
            for model in ALL_MODELS:
                m = sub[sub["model"] == model].sort_values("date")
                ax.plot(
                    m["date"], m["prediction"], lw=1.0, alpha=0.8,
                    color=MODEL_COLORS[model], linestyle=MODEL_LINESTYLES[model], label=model,
                )
            ax.set_title(f"{scenario}: city-wide daily complaint totals — {split}")
            ax.set_ylabel("complaints / day")
            ax.set_xlabel("date")
            ax.grid(alpha=0.25)
            ax.legend(ncol=4, loc="upper left", frameon=True)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"fig_city_daily_actual_vs_pred_{scenario}.png")
        plt.close(fig)

    # 3-4. Monthly city-wide actual vs predicted (selected models for readability)
    sel_models = ["naive_lag1", "naive_mean28", "weekday_mean_train", "poisson_glm", "hgb_poisson"]
    for scenario in SCENARIOS:
        ms = monthly_series[monthly_series["scenario"] == scenario]
        months = sorted(ms["month"].unique())
        x = np.arange(len(months))
        actual = ms[(ms["model"] == ALL_MODELS[0])].sort_values("month")["actual"].to_numpy()
        fig, ax = plt.subplots(figsize=(15, 5.5))
        ax.bar(x, actual, color="#d9d9d9", edgecolor="#888888", label="Actual (city-wide monthly)", width=0.8)
        for model in sel_models:
            m = ms[ms["model"] == model].sort_values("month")
            ax.plot(
                x, m["prediction"].to_numpy(), marker="o", ms=2.5, lw=1.2,
                color=MODEL_COLORS[model], linestyle=MODEL_LINESTYLES[model], label=model,
            )
        split_idx = next((i for i, mth in enumerate(months) if mth.startswith("2025-01")), None)
        if split_idx is not None:
            ax.axvline(split_idx - 0.5, color="black", linestyle="--", lw=1)
            ax.text(split_idx - 0.4, ax.get_ylim()[1] * 0.95, "validation | test", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(months, rotation=60, ha="right")
        ax.set_ylabel("complaints / month (city-wide)")
        ax.set_title(f"{scenario}: monthly city-wide complaints — actual vs predicted")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(ncol=3, loc="upper left")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"fig_monthly_citywide_actual_vs_pred_{scenario}.png")
        plt.close(fig)

    # 5. Ward totals actual vs predicted for primary scenario (Poisson & HGB, val & test)
    scenario = "alias_applied"
    preds = predictions_by_scenario[scenario]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for r, model in enumerate(["poisson_glm", "hgb_poisson"]):
        for c, split in enumerate(EVAL_SPLITS):
            ax = axes[r, c]
            sub = preds[(preds["scenario"].eq(scenario) if "scenario" in preds.columns else True)
                        & (preds["split"] == split) & (preds["model"] == model)]
            agg = sub.groupby("ward_no", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
            ax.scatter(agg["actual"], agg["prediction"], s=14, alpha=0.65, color=MODEL_COLORS[model], edgecolors="none")
            hi = max(float(agg["actual"].max()), float(agg["prediction"].max()))
            ax.plot([0, hi], [0, hi], color="black", lw=1, linestyle="--", label="y = x")
            for ward in (3, 65):
                w = agg[agg["ward_no"] == ward]
                if len(w):
                    ax.scatter(w["actual"], w["prediction"], s=28, color="blue", marker="x", zorder=5)
                    ax.annotate(f"w{ward}", (float(w["actual"].iloc[0]), float(w["prediction"].iloc[0])),
                                textcoords="offset points", xytext=(4, 4), fontsize=7, color="blue")
            ax.set_title(f"{model} — {split} (ward totals over period)")
            ax.set_xlabel("actual complaints (ward total)")
            ax.set_ylabel("predicted complaints (ward total)")
            ax.grid(alpha=0.25)
            ax.legend(loc="upper left")
    fig.suptitle("Ward-period totals: actual vs predicted (primary scenario, alias applied)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_ward_totals_actual_vs_pred_alias_applied.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Residual diagnostics for primary HGB
    scenario = "alias_applied"
    preds = predictions_by_scenario[scenario]
    hgb = preds[preds["model"] == "hgb_poisson"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax = axes[0, 0]
    bins = np.arange(-12, 12.5, 0.5)
    for split, color in zip(EVAL_SPLITS, ["#1f77b4", "#d62728"]):
        res = hgb.loc[hgb["split"] == split, "residual"].to_numpy()
        ax.hist(np.clip(res, -12, 12), bins=bins, density=True, histtype="step", lw=1.4, color=color, label=f"{split} (clipped ±12)")
    ax.axvline(0, color="black", lw=0.8, ls="--")
    ax.set_title("HGB residual distribution (actual − prediction)")
    ax.set_xlabel("residual (complaints)")
    ax.set_ylabel("density")
    ax.legend()
    ax.grid(alpha=0.2)

    ax = axes[0, 1]
    for split, color in zip(EVAL_SPLITS, ["#1f77b4", "#d62728"]):
        c = city_daily_frames[scenario]
        c = c[(c["split"] == split) & (c["model"] == "hgb_poisson")].sort_values("date")
        ax.plot(c["date"], c["city_residual"], lw=0.8, color=color, label=split)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_title("HGB city-wide daily residual (actual − predicted)")
    ax.set_xlabel("date")
    ax.set_ylabel("complaints / day")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    bins_order = ["0", "1", "2-3", "4-7", "8-15", "16+"]
    for model in ["naive_mean28", "poisson_glm", "hgb_poisson"]:
        rb = residual_bin_df[
            (residual_bin_df["scenario"] == scenario)
            & (residual_bin_df["split"] == "test")
            & (residual_bin_df["model"] == model)
        ].set_index("actual_bin").reindex(bins_order)
        ax.plot(range(len(bins_order)), rb["MAE"].to_numpy(), marker="o", ms=4, lw=1.2,
                color=MODEL_COLORS[model], label=model)
    ax.set_xticks(range(len(bins_order)))
    ax.set_xticklabels(bins_order)
    ax.set_title("Test MAE by actual complaint count bin")
    ax.set_xlabel("actual complaints in ward-day")
    ax.set_ylabel("MAE")
    ax.legend()
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    for model in ["naive_mean28", "poisson_glm", "hgb_poisson"]:
        rb = residual_bin_df[
            (residual_bin_df["scenario"] == scenario)
            & (residual_bin_df["split"] == "test")
            & (residual_bin_df["model"] == model)
        ].set_index("actual_bin").reindex(bins_order)
        ax.plot(range(len(bins_order)), rb["bias_mean"].to_numpy(), marker="o", ms=4, lw=1.2,
                color=MODEL_COLORS[model], label=model)
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.set_xticks(range(len(bins_order)))
    ax.set_xticklabels(bins_order)
    ax.set_title("Test bias by actual complaint count bin (pred − actual)")
    ax.set_xlabel("actual complaints in ward-day")
    ax.set_ylabel("mean bias (pred − actual)")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.suptitle("Residual and error diagnostics — primary scenario (alias applied)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_residual_diagnostics_alias_applied.png", bbox_inches="tight")
    plt.close(fig)

    # 7. Error by actual-count bin for all models (validation & test, primary)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    bins_order = ["0", "1", "2-3", "4-7", "8-15", "16+"]
    for ax, split in zip(axes, EVAL_SPLITS):
        for model in ALL_MODELS:
            rb = residual_bin_df[
                (residual_bin_df["scenario"] == "alias_applied")
                & (residual_bin_df["split"] == split)
                & (residual_bin_df["model"] == model)
            ].set_index("actual_bin").reindex(bins_order)
            ax.plot(range(len(bins_order)), rb["MAE"].to_numpy(), marker="o", ms=3.5, lw=1.1,
                    color=MODEL_COLORS[model], linestyle=MODEL_LINESTYLES[model], label=model)
        ax.set_xticks(range(len(bins_order)))
        ax.set_xticklabels(bins_order)
        ax.set_title(f"Ward-day MAE by actual count — {split} (alias applied)")
        ax.set_xlabel("actual complaints in ward-day")
        ax.set_ylabel("MAE")
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=2, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_error_by_actual_bin_alias_applied.png")
    plt.close(fig)

    # 8. Alias impact: wards 3 and 65 monthly actual and HGB predictions
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    for ax, ward in zip(axes[:2], [3, 65]):
        xlabels = None
        frames = {}
        for scenario in SCENARIOS:
            p = predictions_by_scenario[scenario]
            sub = p[(p["model"] == "hgb_poisson") & (p["ward_no"] == ward)].copy()
            sub["month"] = sub["date"].dt.strftime("%Y-%m")
            agg = sub.groupby("month", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
            frames[scenario] = agg.sort_values("month")
        months = frames["alias_applied"]["month"].tolist()
        x = np.arange(len(months))
        xlabels = months
        actual_applied = frames["alias_applied"]["actual"].to_numpy()
        ax.bar(x, actual_applied, color="#d9d9d9", edgecolor="#777777", width=0.8, label="Actual (alias applied)")
        ax.plot(x, frames["alias_applied"]["prediction"].to_numpy(), color=MODEL_COLORS["hgb_poisson"],
                marker="o", ms=3, lw=1.3, label="HGB pred (alias applied)")
        ax.plot(x, frames["alias_withheld"]["prediction"].to_numpy(), color="#1f77b4",
                marker="s", ms=3, lw=1.3, label="HGB pred (alias withheld)")
        ax.axhline(0, color="black", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels(xlabels, rotation=60, ha="right")
        ax.set_title(f"Ward {ward} ({'Atturu/Someshwara' if ward == 3 else 'Kadu Malleshwar/Subedarapalya'}): monthly totals")
        ax.set_ylabel("complaints / month")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
    # City monthly HGB predictions by scenario
    ax = axes[2]
    for scenario, color, ls in [("alias_applied", MODEL_COLORS["hgb_poisson"], "-"), ("alias_withheld", "#1f77b4", "--")]:
        p = predictions_by_scenario[scenario]
        sub = p[(p["model"] == "hgb_poisson") & (p["split"].isin(EVAL_SPLITS))].copy()
        sub["month"] = sub["date"].dt.strftime("%Y-%m")
        agg = sub.groupby("month", as_index=False).agg(actual=("actual", "sum"), prediction=("prediction", "sum"))
        ax.plot(range(len(agg)), agg["prediction"].to_numpy(), color=color, ls=ls, lw=1.3,
                label=f"HGB pred ({scenario})")
        if scenario == "alias_applied":
            actual = agg["actual"].to_numpy()
            ax.plot(range(len(agg)), actual, color="black", lw=1.5, label="Actual (alias applied)")
            xlabels_city = agg["month"].tolist()
    ax.set_xticks(range(len(xlabels_city)))
    ax.set_xticklabels(xlabels_city, rotation=60, ha="right")
    ax.set_title("City-wide monthly totals: HGB by scenario")
    ax.set_ylabel("complaints / month")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7)
    fig.suptitle("Alias sensitivity: wards 3 & 65 and city-wide predictions (HGB Poisson)", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig_alias_impact_wards_3_65.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
