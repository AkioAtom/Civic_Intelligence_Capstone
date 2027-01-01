"""Phase F1 Step 1-2: Build leakage-safe historical baseline features.

For each scenario (alias applied = primary, alias withheld = sensitivity) the
same feature pipeline is run using ONLY that scenario's target history. Weather,
OSM, alias flags, and full-period aggregates are never used.

Outputs:
  models/baseline/features_alias_applied.csv.gz
  models/baseline/features_alias_withheld.csv.gz
  models/baseline/feature_summary.json
  models/baseline/feature_schema.json

Run:
  .venv/bin/python src/build_baseline_features.py
"""
from __future__ import annotations

import json
from typing import Any

import pandas as pd

from forecasting_utils import (
    ALL_MODELS,
    BASELINE_MODELS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    ML_MODELS,
    MODELS_DIR,
    SCENARIOS,
    TARGET_PRIMARY,
    TARGET_SENSITIVITY,
    add_split,
    build_features,
    ensure_dirs,
    load_panel,
    save_features,
    write_json,
)


def main() -> None:
    ensure_dirs()
    panel = load_panel(columns=[TARGET_PRIMARY, TARGET_SENSITIVITY])
    feature_summary: dict[str, Any] = {
        "phase": "F1",
        "uses_osm": False,
        "uses_weather": False,
        "uses_alias_flags_as_features": False,
        "uses_other_scenario_target_as_feature": False,
        "feature_columns": FEATURE_COLUMNS,
        "history_feature_columns": HISTORY_FEATURES,
        "calendar_feature_columns": CATEGORICAL_FEATURES + ["is_weekend"],
        "feature_definitions": {
            "lag_1": "y[t-1]",
            "lag_7": "y[t-7]",
            "lag_14": "y[t-14]",
            "lag_28": "y[t-28]",
            "roll_mean_7": "mean(y[t-7 .. t-1]), shifted before rolling",
            "roll_mean_14": "mean(y[t-14 .. t-1]), shifted before rolling",
            "roll_mean_28": "mean(y[t-28 .. t-1]), shifted before rolling",
            "roll_max_7": "max(y[t-7 .. t-1]), shifted before rolling",
            "day_of_week": "0=Monday .. 6=Sunday",
            "month": "1..12",
            "is_weekend": "1 if day_of_week in {5,6} else 0",
        },
        "missing_feature_policy": (
            "No imputation and no zero filling. Rows before 28 days of ward history exist "
            "have NaN in lag_28/roll_mean_28 and are excluded from model fitting; validation "
            "and test rows all have complete history."
        ),
        "scenarios": {},
    }
    for scenario, target in SCENARIOS.items():
        features = build_features(panel, target)
        features = add_split(features)
        path = save_features(features, scenario)
        train = features[features["split"] == "train"]
        usable = train.dropna(subset=FEATURE_COLUMNS)
        val = features[features["split"] == "validation"]
        test = features[features["split"] == "test"]
        assert val[FEATURE_COLUMNS].notna().all().all()
        assert test[FEATURE_COLUMNS].notna().all().all()
        summary = {
            "target_column": target,
            "rows_total": int(len(features)),
            "rows_by_split": {k: int((features["split"] == k).sum()) for k in ("train", "validation", "test")},
            "days_by_split": {
                k: int(features.loc[features["split"] == k, "date"].nunique())
                for k in ("train", "validation", "test")
            },
            "date_ranges": {
                k: [
                    features.loc[features["split"] == k, "date"].min().strftime("%Y-%m-%d"),
                    features.loc[features["split"] == k, "date"].max().strftime("%Y-%m-%d"),
                ]
                for k in ("train", "validation", "test")
            },
            "train_rows_with_complete_features": int(len(usable)),
            "train_rows_with_missing_features_excluded": int(len(train) - len(usable)),
            "train_modeling_date_min": train.loc[train[FEATURE_COLUMNS].notna().all(axis=1), "date"].min().strftime("%Y-%m-%d"),
            "train_modeling_date_max": train["date"].max().strftime("%Y-%m-%d"),
            "nan_counts_in_features_by_split": {
                k: {
                    col: int(features.loc[features["split"] == k, col].isna().sum())
                    for col in FEATURE_COLUMNS
                }
                for k in ("train", "validation", "test")
            },
            "scenario_target_sum_by_split": {
                k: int(features.loc[features["split"] == k, "target"].sum())
                for k in ("train", "validation", "test")
            },
            "feature_file": str(path.relative_to(MODELS_DIR.parent.parent)),
            "target_equal_to_source_column": bool(
                (
                    features["target"].to_numpy()
                    == panel.set_index(["date", "ward_no"])[target]
                    .reindex(pd.MultiIndex.from_frame(features[["date", "ward_no"]]))
                    .to_numpy()
                ).all()
            ),
        }
        feature_summary["scenarios"][scenario] = summary
        print(f"[{scenario}] target={target} rows={len(features):,} usable_train={len(usable):,} -> {path}")

    write_json(MODELS_DIR / "feature_summary.json", feature_summary)
    write_json(
        MODELS_DIR / "feature_schema.json",
        {
            "feature_columns": FEATURE_COLUMNS,
            "history_features": HISTORY_FEATURES,
            "categorical_model_features": CATEGORICAL_FEATURES,
            "models": {
                "baselines": BASELINE_MODELS,
                "machine_learning": ML_MODELS,
                "all": ALL_MODELS,
            },
            "targets": {"alias_applied": TARGET_PRIMARY, "alias_withheld": TARGET_SENSITIVITY},
            "not_used": ["OSM", "weather", "alias flags", "full-period complaint aggregates"],
        },
    )
    print(json.dumps(feature_summary["scenarios"], indent=2, default=str))


if __name__ == "__main__":
    main()
