"""Phase F1 Steps 3-4: Train historical-only baselines and ML baselines.

Train period:      2020-02-08 .. 2023-12-31
Validation period: 2024-01-01 .. 2024-12-31  (used ONLY for hyperparameter selection)
Final test period: 2025-01-01 .. 2025-06-19  (never loaded for fitting/tuning here)

Test-data isolation is enforced before any preprocessing fit, model fit, or
hyperparameter selection: `prepare_modeling_frames` validates split labels
against the permitted calendar date ranges and returns explicit train-only and
validation-only modeling frames, excluding all 2025 test rows.

For each scenario (alias applied / withheld), historical features are built
from that scenario's target only. Two ML models are fitted:
  * poisson_glm  : PoissonRegressor on log1p(history features) + calendar terms
  * hgb_poisson  : HistGradientBoostingRegressor(loss="poisson")
Simple baselines (lags, rolling mean, weekday averages) need no fitting; the
weekday-average table is computed here from training rows only.

Outputs under models/baseline/:
  poisson_<scenario>.joblib
  hgb_<scenario>.joblib
  weekday_averages_<scenario>.csv
  model_config.json

Run:
  .venv/bin/python src/train_baseline.py
"""
from __future__ import annotations

import platform
import sys
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from forecasting_utils import (
    ALL_MODELS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    ML_MODELS,
    MODELS_DIR,
    SCENARIOS,
    SPLIT_BOUNDS,
    ensure_dirs,
    load_features,
    metric_dict,
    write_json,
)

RANDOM_STATE = 42

# Candidate grids declared before looking at validation results.
POISSON_ALPHA_GRID: list[float] = [0.01, 0.1, 1.0, 10.0]
HGB_CANDIDATES: list[dict[str, Any]] = [
    {"name": "base", "learning_rate": 0.05, "max_iter": 300, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"name": "lr03_it500", "learning_rate": 0.03, "max_iter": 500, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"name": "lr08_it250", "learning_rate": 0.08, "max_iter": 250, "max_leaf_nodes": 31, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"name": "leaves63", "learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 63, "min_samples_leaf": 50, "l2_regularization": 1.0},
    {"name": "leaf100_l2_5", "learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 31, "min_samples_leaf": 100, "l2_regularization": 5.0},
    {"name": "leaf20", "learning_rate": 0.05, "max_iter": 400, "max_leaf_nodes": 31, "min_samples_leaf": 20, "l2_regularization": 1.0},
]


def make_poisson_pipeline(alpha: float) -> Pipeline:
    """Poisson GLM: log1p+standardize history, one-hot day-of-week/month."""
    preprocess = ColumnTransformer(
        transformers=[
            (
                "history_log_std",
                Pipeline(
                    steps=[
                        ("log1p", FunctionTransformer(np.log1p)),
                        ("scale", StandardScaler()),
                    ]
                ),
                HISTORY_FEATURES,
            ),
            ("is_weekend", "passthrough", ["is_weekend"]),
            (
                "calendar_onehot",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("preprocess", preprocess),
            ("model", PoissonRegressor(alpha=alpha, max_iter=1000, tol=1e-6)),
        ]
    )


def make_hgb(params: dict[str, Any]) -> HistGradientBoostingRegressor:
    cat_indices = [FEATURE_COLUMNS.index(c) for c in CATEGORICAL_FEATURES]
    return HistGradientBoostingRegressor(
        loss="poisson",
        categorical_features=cat_indices,
        early_stopping=False,
        random_state=RANDOM_STATE,
        learning_rate=float(params["learning_rate"]),
        max_iter=int(params["max_iter"]),
        max_leaf_nodes=int(params["max_leaf_nodes"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        l2_regularization=float(params["l2_regularization"]),
    )


def _predict_nonneg(model: Any, X: pd.DataFrame) -> np.ndarray:
    if isinstance(model, HistGradientBoostingRegressor):
        raw = model.predict(X[FEATURE_COLUMNS].to_numpy())
    else:
        raw = model.predict(X[FEATURE_COLUMNS])
    return np.maximum(np.asarray(raw, dtype=float), 0.0)


def prepare_modeling_frames(
    features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return explicit train-only and validation-only modeling frames.

    The 2025 test rows are never included in any returned frame. Split labels
    are independently checked against the permitted split date ranges, so a
    test-period row mislabeled as train/validation is rejected rather than
    silently entering fitting, preprocessing, or hyperparameter selection.

    Returns
    -------
    (train_all, train_usable, validation)
        ``train_all`` is the complete training split (used for the training-only
        weekday baseline); ``train_usable`` drops the startup rows with missing
        28-day history (used to fit models); ``validation`` is used only to
        score candidate hyperparameters.
    """
    required = {"date", "ward_no", "split", "target"} | set(FEATURE_COLUMNS)
    missing = sorted(required.difference(features.columns))
    if missing:
        raise KeyError(f"Feature frame missing required columns: {missing}")

    frame = features.copy()
    frame["date"] = pd.to_datetime(frame["date"])

    # Require every row's split label to agree with its permitted date range.
    for split_name, (start, end) in SPLIT_BOUNDS.items():
        in_range = frame["date"].between(start, end).to_numpy()
        labeled = frame["split"].eq(split_name).to_numpy()
        if not np.array_equal(in_range, labeled):
            bad = frame.loc[in_range != labeled, ["date", "split"]].head(5)
            raise ValueError(
                f"Split labels do not match permitted {split_name} date range "
                f"{start.date()}..{end.date()}; mismatched rows:\n{bad}"
            )

    train_bounds = SPLIT_BOUNDS["train"]
    validation_bounds = SPLIT_BOUNDS["validation"]
    test_start = SPLIT_BOUNDS["test"][0]
    columns = ["date", "ward_no", "target"] + FEATURE_COLUMNS + ["split"]

    train_all = frame.loc[frame["split"].eq("train"), columns].copy()
    train = train_all.dropna(subset=FEATURE_COLUMNS).copy()
    validation = frame.loc[frame["split"].eq("validation"), columns].copy()

    # Meaningful permitted-date-range guards (not vacuous date-disjointness).
    assert not train_all.empty and not train.empty and not validation.empty
    assert train_all["date"].between(*train_bounds).all()
    assert train["date"].between(*train_bounds).all()
    assert validation["date"].between(*validation_bounds).all()
    assert train_all["split"].eq("train").all() and train["split"].eq("train").all()
    assert validation["split"].eq("validation").all()
    assert train["date"].max() < validation["date"].min()
    assert (train_all["date"] < test_start).all() and (validation["date"] < test_start).all()
    assert validation[FEATURE_COLUMNS].notna().all().all()

    # No test-period calendar date or test row may appear in modeling frames.
    test_dates = set(frame.loc[frame["split"].eq("test"), "date"])
    assert not train_all["date"].isin(test_dates).any()
    assert not train["date"].isin(test_dates).any()
    assert not validation["date"].isin(test_dates).any()
    return train_all, train, validation


def main() -> None:
    ensure_dirs()
    config: dict[str, Any] = {
        "phase": "F1",
        "phase_name": "Historical-only forecasting baselines",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "uses_osm_or_weather": False,
        "random_state_hgb": RANDOM_STATE,
        "split": {
            "train": ["2020-02-08", "2023-12-31"],
            "validation": ["2024-01-01", "2024-12-31"],
            "test": ["2025-01-01", "2025-06-19"],
            "shuffle": False,
            "test_used_for_training_or_selection": False,
        },
        "feature_columns": FEATURE_COLUMNS,
        "forbidden_features_never_used": [
            "other-scenario target",
            "complaint totals/full-period aggregates from ward_features",
            "alias_applied / provisional_alias flags",
            "OSM features",
            "weather features (incl. same-day weather)",
        ],
        "baselines": {
            "naive_lag1": "prediction = lag_1",
            "naive_lag7": "prediction = lag_7",
            "naive_mean28": "prediction = roll_mean_28",
            "weekday_mean_train": "mean target by (ward_no, day_of_week) over training dates only",
        },
        "poisson_glm": {
            "implementation": "sklearn.linear_model.PoissonRegressor",
            "history_transform": "log1p then StandardScaler on the 8 historical features",
            "calendar": "one-hot day_of_week and month (drop first); is_weekend passthrough",
            "alpha_candidates": POISSON_ALPHA_GRID,
            "selection_metric": "validation mean Poisson deviance",
            "max_iter": 1000,
            "tol": 1e-6,
            "scenarios": {},
        },
        "hgb_poisson": {
            "implementation": "sklearn.ensemble.HistGradientBoostingRegressor",
            "loss": "poisson",
            "categorical_features": CATEGORICAL_FEATURES,
            "early_stopping": False,
            "candidates": HGB_CANDIDATES,
            "selection_metric": "validation mean Poisson deviance",
            "scenarios": {},
        },
        "weekday_baseline": {"scenarios": {}},
        "rows": {},
    }

    for scenario, target in SCENARIOS.items():
        print(f"\n=== Training scenario: {scenario} ({target}) ===")
        features = load_features(scenario)
        # Enforce isolation before any preprocessing fit, model fit, or selection.
        # Only these returned train/validation frames enter fitting and scoring.
        train_all, train, validation = prepare_modeling_frames(features)
        test_rows_loaded = int(features["split"].eq("test").sum())
        assert train_all["date"].max() < SPLIT_BOUNDS["test"][0]
        assert validation["date"].max() < SPLIT_BOUNDS["test"][0]
        assert train["split"].eq("train").all() and validation["split"].eq("validation").all()

        y_train = train["target"].to_numpy(dtype=float)
        y_val = validation["target"].to_numpy(dtype=float)
        print(f"train usable rows: {len(train):,} | validation rows: {len(validation):,}")

        # ---- weekday-average baseline table from training dates only ----
        weekday_table = (
            train_all.groupby(["ward_no", "day_of_week"])["target"]
            .mean()
            .rename("weekday_mean_train")
            .reset_index()
        )
        ward_means = train_all.groupby("ward_no")["target"].mean()
        global_mean = float(train_all["target"].mean())
        assert len(weekday_table) == 198 * 7
        assert weekday_table["weekday_mean_train"].notna().all()
        weekday_table["ward_train_mean"] = weekday_table["ward_no"].map(ward_means)
        weekday_table["global_train_mean"] = global_mean
        weekday_table["missing_weekday_fallback_used"] = False
        weekday_table.to_csv(MODELS_DIR / f"weekday_averages_{scenario}.csv", index=False)
        config["weekday_baseline"]["scenarios"][scenario] = {
            "rows": int(len(weekday_table)),
            "computed_from": "training split 2020-02-08..2023-12-31 only",
            "global_train_mean": global_mean,
            "ward_3_train_mean": float(ward_means.loc[3]),
            "ward_65_train_mean": float(ward_means.loc[65]),
        }

        # ---- Poisson GLM selection on validation ----
        poisson_results: list[dict[str, Any]] = []
        best_poisson: tuple[float, float, Pipeline] | None = None
        for alpha in POISSON_ALPHA_GRID:
            start = time.time()
            model = make_poisson_pipeline(alpha)
            model.fit(train[FEATURE_COLUMNS], y_train)
            pred_val = _predict_nonneg(model, validation)
            metrics = metric_dict(y_val, pred_val)
            row = {
                "alpha": alpha,
                "validation_MAE": round(metrics["MAE"], 6),
                "validation_RMSE": round(metrics["RMSE"], 6),
                "validation_WAPE": round(metrics["WAPE"], 6) if np.isfinite(metrics["WAPE"]) else None,
                "validation_poisson_deviance": round(metrics["poisson_deviance"], 6),
                "validation_bias_mean": round(metrics["bias_mean"], 6),
                "fit_seconds": round(time.time() - start, 2),
                "n_iter": int(model.named_steps["model"].n_iter_),
            }
            poisson_results.append(row)
            print(f"[poisson] alpha={alpha}: val dev={row['validation_poisson_deviance']} WAPE={row['validation_WAPE']} MAE={row['validation_MAE']}")
            if best_poisson is None or metrics["poisson_deviance"] < best_poisson[0]:
                best_poisson = (metrics["poisson_deviance"], alpha, model)
        assert best_poisson is not None
        best_alpha = best_poisson[1]
        best_poisson_model = best_poisson[2]
        joblib.dump(best_poisson_model, MODELS_DIR / f"poisson_{scenario}.joblib")
        config["poisson_glm"]["scenarios"][scenario] = {
            "target_column": target,
            "selected_alpha": best_alpha,
            "selection_metric": "validation mean Poisson deviance",
            "candidate_results": poisson_results,
            "artifact": f"models/baseline/poisson_{scenario}.joblib",
        }
        print(f"[poisson] selected alpha={best_alpha}")

        # ---- HistGradientBoosting Poisson selection on validation ----
        X_train_np = train[FEATURE_COLUMNS].to_numpy()
        hgb_results: list[dict[str, Any]] = []
        best_hgb: tuple[float, dict[str, Any], HistGradientBoostingRegressor] | None = None
        for candidate in HGB_CANDIDATES:
            start = time.time()
            params = {k: v for k, v in candidate.items() if k != "name"}
            model = make_hgb(params)
            model.fit(X_train_np, y_train)
            pred_val = _predict_nonneg(model, validation)
            metrics = metric_dict(y_val, pred_val)
            row = {
                "name": candidate["name"],
                **params,
                "validation_MAE": round(metrics["MAE"], 6),
                "validation_RMSE": round(metrics["RMSE"], 6),
                "validation_WAPE": round(metrics["WAPE"], 6) if np.isfinite(metrics["WAPE"]) else None,
                "validation_poisson_deviance": round(metrics["poisson_deviance"], 6),
                "validation_bias_mean": round(metrics["bias_mean"], 6),
                "fit_seconds": round(time.time() - start, 2),
                "n_iter_": int(model.n_iter_),
            }
            hgb_results.append(row)
            print(f"[hgb] {candidate['name']}: val dev={row['validation_poisson_deviance']} WAPE={row['validation_WAPE']} MAE={row['validation_MAE']}")
            if best_hgb is None or metrics["poisson_deviance"] < best_hgb[0]:
                best_hgb = (metrics["poisson_deviance"], candidate, model)
        assert best_hgb is not None
        best_hgb_candidate = best_hgb[1]
        best_hgb_model = best_hgb[2]
        joblib.dump(best_hgb_model, MODELS_DIR / f"hgb_{scenario}.joblib")
        config["hgb_poisson"]["scenarios"][scenario] = {
            "target_column": target,
            "selected_candidate": best_hgb_candidate["name"],
            "selected_params": {k: v for k, v in best_hgb_candidate.items() if k != "name"},
            "selection_metric": "validation mean Poisson deviance",
            "candidate_results": hgb_results,
            "artifact": f"models/baseline/hgb_{scenario}.joblib",
        }
        print(f"[hgb] selected candidate={best_hgb_candidate['name']}")

        config["rows"][scenario] = {
            "target_column": target,
            "train_dates_rows_raw": int(len(train_all)),
            "train_rows_usable": int(len(train)),
            "train_rows_dropped_missing_28d_history": int(len(train_all) - len(train)),
            "validation_rows": int(len(validation)),
            "test_rows_not_touched_in_training": test_rows_loaded,
            "train_target_sum": float(train_all["target"].sum()),
            "validation_target_sum": float(validation["target"].sum()),
        }

    config["all_models"] = ALL_MODELS
    config["artifacts"] = sorted(p.name for p in MODELS_DIR.glob("*") if p.is_file())
    write_json(MODELS_DIR / "model_config.json", config)
    print("\nWrote models/baseline/model_config.json")
    print(f"Artifacts: {config['artifacts']}")


if __name__ == "__main__":
    main()
