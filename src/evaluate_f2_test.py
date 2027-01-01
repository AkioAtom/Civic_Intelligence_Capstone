"""Phase F2.3b authorized one-time final evaluation on the 2025 test split.

Loads the frozen F2.3a configurations and F1 experiment-A artifacts, verifies
the 2025 test data preconditions, predicts all 16 experiment/scenario/model
combinations without refitting or tuning, and writes deterministic test
predictions, metrics, comparisons, diagnostics, and validation-vs-test tables.
No prior artifact is modified.
"""
from __future__ import annotations

import calendar
import gc
import gzip
import json
import math
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from analyze_f2_selection_corrections import (
    ERROR_METRICS,
    METRIC_COLUMNS,
    OUTAGE_EXCLUDED_DATES,
    PREDICTION_COLUMNS,
    _consistency_label,
    _direction,
    _error_improvement_direction,
    _tradeoff_summary,
    city_daily_frame,
    city_day_slice_definitions,
    metric_with_bias,
    metrics_from_frame,
    residual_analysis,
    ward_day_slice_definitions,
)
from forecasting_utils import (
    FEATURE_COLUMNS,
    HIGH_DEMAND_WARD_DAY_THRESHOLD,
    ROOT,
    SCENARIOS,
    SPLIT_BOUNDS,
    TEST_END,
    TEST_START,
)
from train_f2_selection import (
    EXPERIMENTS,
    F1_MODELS_DIR,
    F2_MODELS_DIR,
    FEATURE_SCHEMA_PATH,
    MODEL_FAMILIES,
    REPORTS_DIR,
    SELECTION_DIR,
    VALIDATION_LEVELS,
    predict_nonnegative,
    sha256_file,
)

ALL_EXPERIMENTS = ("A",) + tuple(EXPERIMENTS)
SELECTED_CONFIGS_PATH = SELECTION_DIR / "selected_configs.json"
VALIDATION_MANIFEST_PATH = REPORTS_DIR / "phase_f2_validation_prediction_manifest.json"
VALIDATION_PREDICTIONS_DIR = SELECTION_DIR / "validation_predictions"
VALIDATION_SHA256SUMS_PATH = VALIDATION_PREDICTIONS_DIR / "SHA256SUMS"
VALIDATION_METRICS_PATH = REPORTS_DIR / "phase_f2_selected_model_metrics.csv"
VALIDATION_PER_WARD_PATH = REPORTS_DIR / "phase_f2_validation_per_ward.csv"
VALIDATION_DEMAND_SLICES_PATH = REPORTS_DIR / "phase_f2_validation_demand_slices.csv"
VALIDATION_CITY_SLICES_PATH = REPORTS_DIR / "phase_f2_validation_city_day_slices.csv"
F1_METRICS_PATH = REPORTS_DIR / "metrics_overall.csv"

TEST_PREDICTIONS_DIR = SELECTION_DIR / "test_predictions"
TEST_MANIFEST_REPORT_PATH = REPORTS_DIR / "phase_f2_test_evaluation_manifest.json"
TEST_METRICS_PATH = REPORTS_DIR / "phase_f2_test_metrics.csv"
TEST_COMPARISONS_PATH = REPORTS_DIR / "phase_f2_test_comparisons.csv"
TEST_VS_VALIDATION_METRICS_PATH = REPORTS_DIR / "phase_f2_test_vs_validation_metrics.csv"
TEST_VS_VALIDATION_RANKING_PATH = REPORTS_DIR / "phase_f2_test_vs_validation_ranking.csv"
TEST_VS_VALIDATION_PER_WARD_PATH = REPORTS_DIR / "phase_f2_test_vs_validation_per_ward.csv"
TEST_VS_VALIDATION_SLICES_PATH = REPORTS_DIR / "phase_f2_test_vs_validation_slices.csv"

EXPECTED_TEST_ROWS = 33660
EXPECTED_TEST_DATES = 170
EXPECTED_WARDS = 198
EXPECTED_TEST_MONTHS = 6
EXPECTED_WARD_MONTHS = 1188
EXPECTED_TEST_TARGET_SUMS = {
    "alias_applied": 126972.0,
    "alias_withheld": 124503.0,
}
EXPECTED_ALIAS_WARDS = (3, 65)
EXPECTED_ALIAS_DIFF_ROWS = 313
EXPECTED_ALIAS_DIFF_SUM = 2469.0

# Prior artifacts whose hashes are not all captured in the validation manifest.
EXPECTED_PRIOR_HASHES = {
    "models/f2/selection/validation_predictions/manifest.json": "d71480486330a0df2dd2fd7bac705237ccf159590d1ddc61dfa4ee25c0a9efb6",
    "reports/forecasting/phase_f2_validation_prediction_manifest.json": "d71480486330a0df2dd2fd7bac705237ccf159590d1ddc61dfa4ee25c0a9efb6",
    "models/f2/selection/validation_predictions/SHA256SUMS": "28f9f3cedc32752e451fe67f41c0aaf188d95972a3d629c5972299e1d315e219",
    "reports/forecasting/phase_f2_model_selection_report.md": "51d4a3cf52a470e6e135f4aa62d17ac137e6ca34c87366bfab604c10ccbfe0ba",
    "reports/forecasting/phase_f2_model_selection_corrections_report.md": "98d67368dcf02cf5c20987369b2efc57c2eb25b72f7deb36bdbdc36be0a7845b",
    "reports/forecasting/phase_f2_corrections_independent_audit.md": "5c9f810408438ed37782b2a471691f780e1bb033ea00fcd7d7f26c68026898df",
    "reports/forecasting/phase_f2_model_selection_independent_audit.md": "36b569a268b0398a592cc5f4cfbaf21d9301f0d8f2a71772192e09aa532d50cd",
    "reports/forecasting/phase_f2_feature_engineering_report.md": "2653e8447472bb8c8108c87bc351b6b6134e82b0a8975872fa4d260dbebebed2",
    "reports/forecasting/phase_f2_feature_integration_audit.md": "bbd79bf2be9da1f6170c33cd61b432cd4d5d1d02475c9fd933bf93b56c1775ee",
    "reports/forecasting/phase_f2_independent_audit.md": "8eee5229b79475362c7226a42c1f5a59223e1761f73abb8556918e888a69d6a0",
}

TEST_COMPARISONS = (
    ("A_vs_B", "A", "B", "A vs B - incremental OSM effect"),
    ("A_vs_C", "A", "C", "A vs C - incremental weather effect"),
    ("A_vs_D", "A", "D", "A vs D - combined OSM plus weather effect"),
    ("B_vs_D", "B", "D", "B vs D - incremental weather effect given OSM"),
    ("C_vs_D", "C", "D", "C vs D - incremental OSM effect given weather"),
    ("B_vs_C", "B", "C", "B vs C - relative OSM versus weather contribution"),
)
COMPARISON_CONTEXT_KEYS = (
    "ward_day|all",
    "city_day|all",
    "city_month|all",
    "ward_month|all",
    "ward_day|zero_actual",
    "ward_day|positive_actual",
    "ward_day|high_demand_ge_10",
    "ward_day|lower_demand_lt_10",
    "city_day|zero_actual",
    "city_day|positive_actual",
    "city_day|high_demand_ge_train_p95",
    "city_day|below_train_p95",
)
METRICS_COMPARE = (
    "MAE",
    "RMSE",
    "WAPE",
    "poisson_deviance",
    "bias_mean",
    "bias_total",
    "bias_pct",
)
DIAGNOSTIC_FILENAMES = (
    "phase_f2_test_per_ward.csv",
    "phase_f2_test_demand_slices.csv",
    "phase_f2_test_alias_ward_slices.csv",
    "phase_f2_test_city_day_slices.csv",
    "phase_f2_test_calendar_patterns.csv",
    "phase_f2_test_monthly_city_series.csv",
    "phase_f2_test_city_zero_days.csv",
    "phase_f2_test_residual_summary.csv",
    "phase_f2_test_actual_count_bins.csv",
    "phase_f2_test_worst_wards.csv",
    "phase_f2_test_worst_city_dates.csv",
    "phase_f2_test_worst_ward_days.csv",
)


def _git_value(args: list[str]) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:
        return "unknown"


def _write_csv(path: Path, df: pd.DataFrame) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return sha256_file(path)


def _write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return sha256_file(path)


def validate_test_dataframe(
    df: pd.DataFrame,
    *,
    scenario: str,
    experiment: str,
    feature_columns: list[str],
    expected_rows: int = EXPECTED_TEST_ROWS,
    expected_start: pd.Timestamp | None = None,
    expected_end: pd.Timestamp | None = None,
    expected_dates: int = EXPECTED_TEST_DATES,
    expected_wards: int = EXPECTED_WARDS,
) -> pd.DataFrame:
    """Validate test rows and split metadata; raise AssertionError on drift."""
    expected_start = (
        pd.Timestamp(SPLIT_BOUNDS["test"][0]) if expected_start is None else pd.Timestamp(expected_start)
    )
    expected_end = (
        pd.Timestamp(SPLIT_BOUNDS["test"][1]) if expected_end is None else pd.Timestamp(expected_end)
    )
    expected_cols = ["date", "ward_no", "target", "split"] + list(feature_columns)
    if set(df.columns) != set(expected_cols) or len(df.columns) != len(expected_cols):
        missing = sorted(set(expected_cols) - set(df.columns))
        extra = sorted(set(df.columns) - set(expected_cols))
        raise AssertionError(
            f"{scenario}/{experiment}: unexpected columns; missing={missing}, extra={extra}"
        )
    if len(df) == 0:
        raise AssertionError(f"{scenario}/{experiment}: empty feature file")
    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="raise")
    if work["date"].isna().any():
        raise AssertionError(f"{scenario}/{experiment}: unparseable dates")
    work["ward_no"] = pd.to_numeric(work["ward_no"], errors="raise").astype(int)
    work["split"] = work["split"].astype(str)
    if not work["split"].isin(["train", "validation", "test"]).all():
        raise AssertionError(f"{scenario}/{experiment}: unknown split label")
    expected_split = np.full(len(work), "outside", dtype=object)
    for name in ("train", "validation", "test"):
        start, end = SPLIT_BOUNDS[name]
        mask = work["date"].between(start, end).to_numpy()
        expected_split[mask] = name
    if (expected_split == "outside").any():
        bad = work.loc[expected_split == "outside", "date"]
        raise AssertionError(
            f"{scenario}/{experiment}: dates outside defined splits: {bad.min()}..{bad.max()}"
        )
    if not np.array_equal(expected_split, work["split"].to_numpy()):
        raise AssertionError(f"{scenario}/{experiment}: split labels disagree with date bounds")

    test = (
        work[work["split"].eq("test")]
        .sort_values(["date", "ward_no"], kind="mergesort")
        .reset_index(drop=True)
    )
    if len(test) != expected_rows:
        raise AssertionError(
            f"{scenario}/{experiment}: test rows {len(test)} != {expected_rows}"
        )
    if test.duplicated(["date", "ward_no"]).any():
        raise AssertionError(f"{scenario}/{experiment}: duplicate (date, ward_no) test keys")
    if test["date"].min() != expected_start or test["date"].max() != expected_end:
        raise AssertionError(
            f"{scenario}/{experiment}: test bounds {test['date'].min()}..{test['date'].max()} "
            f"!= {expected_start}..{expected_end}"
        )
    unique_dates = pd.DatetimeIndex(sorted(test["date"].unique()))
    expected_range = pd.date_range(expected_start, expected_end, freq="D")
    if len(unique_dates) != expected_dates or not unique_dates.equals(expected_range):
        raise AssertionError(
            f"{scenario}/{experiment}: test dates {len(unique_dates)} != {expected_dates} or gaps"
        )
    unique_wards = np.sort(test["ward_no"].unique())
    if len(unique_wards) != expected_wards or not np.array_equal(
        unique_wards, np.arange(1, expected_wards + 1)
    ):
        raise AssertionError(f"{scenario}/{experiment}: expected wards 1..{expected_wards}")
    counts_by_date = test.groupby("date").size()
    counts_by_ward = test.groupby("ward_no").size()
    if not (counts_by_date == expected_wards).all() or len(counts_by_date) != expected_dates:
        raise AssertionError(f"{scenario}/{experiment}: incomplete date panel")
    if not (counts_by_ward == expected_dates).all() or len(counts_by_ward) != expected_wards:
        raise AssertionError(f"{scenario}/{experiment}: incomplete ward panel")

    target = pd.to_numeric(test["target"], errors="raise").astype(float)
    if target.isna().any() or not np.isfinite(target.to_numpy()).all():
        raise AssertionError(f"{scenario}/{experiment}: missing/non-finite test target")
    if (target < 0).any():
        raise AssertionError(f"{scenario}/{experiment}: negative test target")
    if not np.allclose(target.to_numpy(), np.round(target.to_numpy())):
        raise AssertionError(f"{scenario}/{experiment}: non-integer complaint counts")
    test["target"] = target

    features = test[list(feature_columns)].apply(pd.to_numeric, errors="raise").astype(float)
    if features.isna().any().any() or not np.isfinite(features.to_numpy()).all():
        raise AssertionError(f"{scenario}/{experiment}: missing/non-finite test features")
    for col in feature_columns:
        test[col] = features[col].to_numpy()

    test_dates = set(test["date"].dt.strftime("%Y-%m-%d").unique())
    if not test_dates.isdisjoint(set(OUTAGE_EXCLUDED_DATES)):
        raise AssertionError(
            f"{scenario}/{experiment}: 2024 outage date unexpectedly inside 2025 test period"
        )
    return test


def validate_alias_target_differences(
    applied: pd.DataFrame,
    withheld: pd.DataFrame,
    *,
    alias_wards: tuple[int, ...] = EXPECTED_ALIAS_WARDS,
    expected_diff_rows: int = EXPECTED_ALIAS_DIFF_ROWS,
    expected_diff_sum: float = EXPECTED_ALIAS_DIFF_SUM,
    expected_sums: dict[str, float] | None = EXPECTED_TEST_TARGET_SUMS,
) -> dict[str, Any]:
    """Verify applied >= withheld and differences only in alias wards 3 and 65."""
    a = applied.sort_values(["date", "ward_no"], kind="mergesort").reset_index(drop=True)
    w = withheld.sort_values(["date", "ward_no"], kind="mergesort").reset_index(drop=True)
    if len(a) != len(w):
        raise AssertionError("Alias scenarios have different test row counts")
    if not (
        np.array_equal(pd.to_datetime(a["date"]).to_numpy(), pd.to_datetime(w["date"]).to_numpy())
        and np.array_equal(a["ward_no"].to_numpy(), w["ward_no"].to_numpy())
    ):
        raise AssertionError("Alias scenario keys differ")
    ya = a["target"].to_numpy(float)
    yw = w["target"].to_numpy(float)
    if (ya < yw).any():
        raise AssertionError("alias_withheld target exceeds alias_applied target")
    diff = ya - yw
    diff_mask = diff != 0
    if int(diff_mask.sum()) != expected_diff_rows:
        raise AssertionError(
            f"alias target difference rows {int(diff_mask.sum())} != {expected_diff_rows}"
        )
    diff_wards = set(a.loc[diff_mask, "ward_no"].astype(int).unique().tolist())
    if not diff_wards.issubset(set(alias_wards)):
        raise AssertionError(f"Alias differences found outside alias wards: {sorted(diff_wards)}")
    if not math.isclose(float(diff.sum()), float(expected_diff_sum), abs_tol=1e-9):
        raise AssertionError(f"Alias target difference sum {diff.sum()} != {expected_diff_sum}")
    alias_mask = a["ward_no"].isin(alias_wards).to_numpy()
    if not (yw[alias_mask] == 0).all():
        raise AssertionError("alias_withheld targets in alias wards are not all zero")
    if expected_sums is not None:
        for scenario_name, arr in (("alias_applied", ya), ("alias_withheld", yw)):
            expected = float(expected_sums[scenario_name])
            if not math.isclose(float(arr.sum()), expected, abs_tol=1e-9):
                raise AssertionError(
                    f"{scenario_name} test target sum {arr.sum()} != {expected}"
                )
    return {
        "rows": int(len(a)),
        "alias_wards": sorted(int(x) for x in alias_wards),
        "diff_rows": int(diff_mask.sum()),
        "diff_sum": float(diff.sum()),
        "diff_wards": sorted(int(x) for x in diff_wards),
        "applied_alias_ward_sum": float(ya[alias_mask].sum()),
        "withheld_alias_ward_sum": float(yw[alias_mask].sum()),
        "applied_total": float(ya.sum()),
        "withheld_total": float(yw.sum()),
        "other_wards_identical": bool(
            np.array_equal(ya[~alias_mask], yw[~alias_mask])
        ),
        "applied_ge_withheld_all_rows": True,
    }

def verify_frozen_inputs(
    configs: dict[str, Any],
    schema: dict[str, Any],
    validation_manifest: dict[str, Any],
) -> dict[str, Any]:
    """Verify all frozen F1/F2.2/F2.3a artifacts against recorded hashes."""
    expected: dict[str, str] = {}
    protected = validation_manifest["protected_artifact_verification"]
    for group in (
        "protected_output_hashes_verified",
        "f1_artifact_hashes_verified",
        "f2_2_artifact_hashes_verified",
        "selected_artifact_hashes_verified",
    ):
        expected.update(protected[group])
    expected.update(EXPECTED_PRIOR_HASHES)
    mismatches = []
    checked: dict[str, str] = {}
    for rel_path, expected_hash in sorted(expected.items()):
        path = ROOT / rel_path
        if not path.is_file():
            mismatches.append((rel_path, "missing", expected_hash))
            continue
        actual = sha256_file(path)
        checked[rel_path] = actual
        if actual != expected_hash:
            mismatches.append((rel_path, actual, expected_hash))
    if mismatches:
        raise AssertionError(f"Frozen artifact hash mismatch: {mismatches[:5]}")

    validation_pred_files = []
    for line in VALIDATION_SHA256SUMS_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, filename = line.split(None, 1)
        filename = filename.strip()
        path = VALIDATION_PREDICTIONS_DIR / filename
        if not path.is_file():
            raise AssertionError(f"Missing validation prediction file: {filename}")
        actual = sha256_file(path)
        if actual != digest:
            raise AssertionError(f"Validation prediction hash mismatch: {filename}")
        validation_pred_files.append(filename)
        checked[path.relative_to(ROOT).as_posix()] = actual
    if len(validation_pred_files) != 15:
        raise AssertionError(
            f"Expected 15 validation prediction files, verified {len(validation_pred_files)}"
        )

    if sha256_file(SELECTED_CONFIGS_PATH) != validation_manifest[
        "frozen_selected_config_sha256"
    ]:
        raise AssertionError("selected_configs.json hash differs from validation manifest")
    if sha256_file(FEATURE_SCHEMA_PATH) != configs["feature_schema_sha256"]:
        raise AssertionError("feature_schema.json hash differs from selected configs")
    if ([str(x) for x in configs["split_bounds"]["test"]] != [TEST_START, TEST_END]):
        raise AssertionError("Frozen test split bounds changed")

    for experiment in ALL_EXPERIMENTS:
        exp_cfg = configs["experiments"][experiment]
        if experiment == "A":
            expected_features = list(FEATURE_COLUMNS)
        else:
            expected_features = list(schema["experiments"][experiment]["feature_columns"])
        if list(exp_cfg["feature_columns"]) != expected_features:
            raise AssertionError(f"Frozen feature order mismatch for experiment {experiment}")
        if list(exp_cfg.get("feature_columns", [])) != list(
            configs["experiments"][experiment]["feature_columns"]
        ):
            raise AssertionError(f"Feature column metadata mismatch for {experiment}")
        for scenario in SCENARIOS:
            for family in MODEL_FAMILIES:
                rec = exp_cfg["scenarios"][scenario][family]
                if experiment == "A":
                    art_path = ROOT / rec["f1_model_config_artifact"]
                    art_sha = rec["artifact_sha256"]
                else:
                    art_path = ROOT / rec["artifact"]["path"]
                    art_sha = rec["artifact"]["sha256"]
                if not art_path.is_file():
                    raise AssertionError(f"Missing frozen artifact {art_path}")
                if sha256_file(art_path) != art_sha:
                    raise AssertionError(f"Frozen artifact hash mismatch: {art_path}")
                if art_path.relative_to(ROOT).as_posix() not in expected:
                    raise AssertionError(f"Unlisted frozen model artifact: {art_path}")
                if expected[art_path.relative_to(ROOT).as_posix()] != art_sha:
                    raise AssertionError(f"Config/manifest hash disagreement: {art_path}")
    return {
        "verified_file_count": len(checked),
        "verified_hashes": checked,
        "validation_prediction_files_verified": len(validation_pred_files),
        "all_hashes_match": True,
    }


def compute_training_city_p95(
    scenario: str, validation_manifest: dict[str, Any]
) -> float:
    """Recompute train-split city-day p95 and verify against frozen F2.3a value."""
    path = F1_MODELS_DIR / f"features_{scenario}.csv.gz"
    frame = pd.read_csv(path, usecols=["date", "split", "target"])
    train = frame[frame["split"].eq("train")].copy()
    train["date"] = pd.to_datetime(train["date"])
    start, end = SPLIT_BOUNDS["train"]
    if not train["date"].between(start, end).all():
        raise AssertionError("Training split contains dates outside train bounds")
    if (train["split"] != "train").any():
        raise AssertionError("Invalid training split")
    city = train.groupby("date")["target"].sum()
    p95 = float(np.quantile(city.to_numpy(dtype=float), 0.95))
    expected = float(
        validation_manifest["thresholds"][scenario]["train_city_day_p95_threshold"]
    )
    if not math.isclose(p95, expected, rel_tol=0, abs_tol=1e-12):
        raise AssertionError(
            f"Recomputed train city-day p95 {p95} != frozen {expected} for {scenario}"
        )
    return p95


def load_and_validate_all_test_frames(
    configs: dict[str, Any],
    schema: dict[str, Any],
    validation_manifest: dict[str, Any],
) -> tuple[dict[tuple[str, str], pd.DataFrame], dict[str, Any]]:
    """Load every A-D test frame, validate all preconditions before any result."""
    test_frames: dict[tuple[str, str], pd.DataFrame] = {}
    summaries: dict[str, Any] = {}
    thresholds: dict[str, float] = {}
    for scenario in SCENARIOS:
        thresholds[scenario] = compute_training_city_p95(scenario, validation_manifest)
        base_keys = None
        base_actual = None
        for experiment in ALL_EXPERIMENTS:
            exp_cfg = configs["experiments"][experiment]
            feature_columns = list(exp_cfg["feature_columns"])
            if experiment == "A":
                path = F1_MODELS_DIR / f"features_{scenario}.csv.gz"
            else:
                path = F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
            raw = pd.read_csv(path)
            test = validate_test_dataframe(
                raw,
                scenario=scenario,
                experiment=experiment,
                feature_columns=feature_columns,
            )
            del raw
            if base_keys is None:
                base_keys = test[["date", "ward_no"]].copy()
                base_actual = test["target"].to_numpy(dtype=float)
            else:
                if not test[["date", "ward_no"]].equals(base_keys):
                    raise AssertionError(
                        f"{scenario}/{experiment}: test keys differ from experiment A"
                    )
                if not np.array_equal(test["target"].to_numpy(dtype=float), base_actual):
                    raise AssertionError(
                        f"{scenario}/{experiment}: test targets differ from experiment A"
                    )
            test_frames[(scenario, experiment)] = test
        frames = {e: test_frames[(scenario, e)] for e in ALL_EXPERIMENTS}
        # Summary and independent zero-city-day check.
        base = frames["A"]
        city = base.groupby("date")["target"].sum().sort_index()
        zero_dates = [d.strftime("%Y-%m-%d") for d in city.index[city == 0]]
        if zero_dates:
            raise AssertionError(f"Unexpected 2025 zero-city days: {zero_dates}")
        months = sorted(base["date"].dt.strftime("%Y-%m").unique().tolist())
        if months != ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]:
            raise AssertionError(f"Unexpected test months: {months}")
        target = base["target"].to_numpy(dtype=float)
        duplicates_checked = []
        for experiment in ALL_EXPERIMENTS:
            frame = frames[experiment]
            duplicates_checked.append(
                bool(frame.duplicated(["date", "ward_no"]).any())
            )
        summaries[scenario] = {
            "rows": int(len(base)),
            "dates": int(base["date"].nunique()),
            "start": base["date"].min().strftime("%Y-%m-%d"),
            "end": base["date"].max().strftime("%Y-%m-%d"),
            "wards": int(base["ward_no"].nunique()),
            "months": len(months),
            "month_labels": months,
            "ward_month_units": int(len(months) * EXPECTED_WARDS),
            "actual_sum": float(target.sum()),
            "actual_mean": float(target.mean()),
            "zero_ward_days": int((target == 0).sum()),
            "positive_ward_days": int((target > 0).sum()),
            "high_demand_ge_10_ward_days": int(
                (target >= HIGH_DEMAND_WARD_DAY_THRESHOLD).sum()
            ),
            "lower_demand_lt_10_ward_days": int(
                (target < HIGH_DEMAND_WARD_DAY_THRESHOLD).sum()
            ),
            "max_ward_day_actual": float(target.max()),
            "city_day_actual_sum": float(city.sum()),
            "city_day_min": float(city.min()),
            "city_day_min_date": city.idxmin().strftime("%Y-%m-%d"),
            "city_day_max": float(city.max()),
            "city_day_max_date": city.idxmax().strftime("%Y-%m-%d"),
            "city_day_median": float(city.median()),
            "city_day_high_ge_train_p95_count": int(
                (city >= thresholds[scenario]).sum()
            ),
            "zero_city_days": len(zero_dates),
            "zero_city_dates": zero_dates,
            "test_rows_missing_values": 0,
            "feature_nan_or_inf": 0,
            "target_nan_or_inf": 0,
            "duplicate_date_ward_any_experiment": bool(any(duplicates_checked)),
            "all_198_wards_each_date": True,
            "each_ward_170_dates": True,
            "split_labels_match_date_bounds": True,
            "alias_wards_3_65_present": bool(
                set([3, 65]).issubset(set(base["ward_no"].unique().tolist()))
            ),
            "alias_applied_total": (
                float(base["target"].sum()) if scenario == "alias_applied" else None
            ),
            "alias_withheld_total": (
                float(base["target"].sum()) if scenario == "alias_withheld" else None
            ),
            "train_city_day_p95_threshold": thresholds[scenario],
            "train_p95_matches_frozen_validation_manifest": True,
            "outage_2024_dates_overlap_test": [],
            "primary_includes_all_test_dates": True,
        }
    alias_stats = validate_alias_target_differences(
        test_frames[("alias_applied", "A")],
        test_frames[("alias_withheld", "A")],
    )
    summaries["alias_applied"]["city_day_high_ge_train_p95_count"] = int(
        (
            test_frames[("alias_applied", "A")]
            .groupby("date")["target"]
            .sum()
            >= thresholds["alias_applied"]
        ).sum()
    )
    summaries["alias_withheld"]["city_day_high_ge_train_p95_count"] = int(
        (
            test_frames[("alias_withheld", "A")]
            .groupby("date")["target"]
            .sum()
            >= thresholds["alias_withheld"]
        ).sum()
    )
    for scenario in SCENARIOS:
        summaries[scenario]["alias_wards_3_65_only_differences"] = True
    summaries["alias_target_differences"] = alias_stats
    summaries["thresholds"] = thresholds
    summaries["zero_city_day_investigation"] = {
        "primary_policy": "include all 2025 test dates; no exclusions",
        "test_zero_city_days_by_scenario": {
            s: summaries[s]["zero_city_days"] for s in SCENARIOS
        },
        "test_zero_city_dates_by_scenario": {
            s: summaries[s]["zero_city_dates"] for s in SCENARIOS
        },
        "prior_2024_outage_dates": list(OUTAGE_EXCLUDED_DATES),
        "prior_2024_outage_dates_present_in_2025_test": [],
        "notes": (
            "2025 zero-city days were checked independently of the 2024 outage "
            "dates. No 2025 test city-day has zero total actuals, so no zero-day "
            "outage-like pattern occurs in the test period."
        ),
    }
    return test_frames, summaries


def compute_test_context_metrics(
    dates: pd.Series | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
    train_city_p95: float,
) -> dict[str, dict[str, Any]]:
    """Four aggregation levels plus ward-day and city-day demand slices."""
    y = np.asarray(actual, dtype=float)
    p = np.asarray(prediction, dtype=float)
    levels = metrics_from_frame(dates, ward_no, y, p)
    city = city_daily_frame(dates, y, p)
    city_y = city["actual"].to_numpy(dtype=float)
    city_p = city["prediction"].to_numpy(dtype=float)
    contexts: dict[str, dict[str, Any]] = {}
    for level in VALIDATION_LEVELS:
        contexts[f"{level}|all"] = {
            "level": level,
            "slice": "all",
            "metric_context": f"{level}_all",
            "threshold": None,
            "slice_rule": "all 2025 test rows",
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": levels[level],
        }
    for name, mask, threshold, rule in ward_day_slice_definitions(y):
        contexts[f"ward_day|{name}"] = {
            "level": "ward_day",
            "slice": name,
            "metric_context": f"ward_day_{name}",
            "threshold": threshold,
            "slice_rule": rule,
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": metric_with_bias(y[mask], p[mask]),
        }
    for name, mask, threshold, rule in city_day_slice_definitions(city_y, train_city_p95):
        contexts[f"city_day|{name}"] = {
            "level": "city_day",
            "slice": name,
            "metric_context": f"city_day_{name}",
            "threshold": threshold,
            "slice_rule": rule,
            "train_city_day_p95_threshold": train_city_p95,
            "metrics": metric_with_bias(city_y[mask], city_p[mask]),
        }
    return contexts


def prediction_table(
    dates: pd.Series | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
    *,
    scenario: str,
    experiment: str,
    model_family: str,
    config_type: str,
    configuration_id: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates).dt.strftime("%Y-%m-%d"),
            "ward_no": np.asarray(ward_no, dtype=int),
            "alias_scenario": scenario,
            "experiment": experiment,
            "model_family": model_family,
            "config_type": config_type,
            "configuration_id": configuration_id,
            "actual": np.asarray(actual, dtype=float),
            "prediction": np.asarray(prediction, dtype=float),
        }
    )
    df = df.sort_values(["date", "ward_no"], kind="mergesort").reset_index(drop=True)
    return df[PREDICTION_COLUMNS]


def _write_test_prediction_file(
    df: pd.DataFrame, path: Path, *, scenario: str, experiment: str, model_family: str
) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            df.to_csv(gz, index=False, lineterminator="\n")
    dates = pd.to_datetime(df["date"])
    return {
        "file": path.relative_to(ROOT).as_posix(),
        "filename": path.name,
        "sha256": sha256_file(path),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "scenario": scenario,
        "experiment": experiment,
        "model_family": model_family,
        "config_type": str(df["config_type"].iloc[0]),
        "configuration_id": str(df["configuration_id"].iloc[0]),
        "date_min": dates.min().strftime("%Y-%m-%d"),
        "date_max": dates.max().strftime("%Y-%m-%d"),
        "unique_date_ward_keys": bool(not df.duplicated(["date", "ward_no"]).any()),
        "sorted_by_date_then_ward": bool(
            df[["date", "ward_no"]]
            .equals(df.sort_values(["date", "ward_no"], kind="mergesort")[["date", "ward_no"]])
        ),
        "only_2025_test_dates": bool(
            dates.between(SPLIT_BOUNDS["test"][0], SPLIT_BOUNDS["test"][1]).all()
        ),
        "prediction_finite": bool(np.isfinite(df["prediction"].to_numpy(float)).all()),
        "prediction_nonnegative": bool((df["prediction"].to_numpy(float) >= 0).all()),
        "prediction_min": float(df["prediction"].min()),
        "prediction_max": float(df["prediction"].max()),
        "prediction_zero_count": int((df["prediction"].to_numpy(float) == 0).sum()),
        "actual_sum": float(df["actual"].sum()),
        "prediction_sum": float(df["prediction"].sum()),
    }

def generate_predictions_metrics_and_contexts(
    configs: dict[str, Any],
    test_frames: dict[tuple[str, str], pd.DataFrame],
    summaries: dict[str, Any],
) -> tuple[
    dict[str, dict[tuple[str, str], np.ndarray]],
    dict[str, dict[tuple[str, str], dict[str, Any]]],
    dict[str, dict[tuple[str, str], dict[str, Any]]],
    dict[str, dict[str, Any]],
    list[dict[str, Any]],
    dict[str, float],
]:
    predictions: dict[str, dict[tuple[str, str], np.ndarray]] = {}
    meta_by_scenario: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    contexts_by_scenario: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    manifest_entries: dict[str, dict[str, Any]] = {}
    metric_rows: list[dict[str, Any]] = []
    repro_checks = {
        "f1_saved_test_predictions_max_abs_diff": 0.0,
        "f1_saved_test_actual_max_abs_diff": 0.0,
        "f1_saved_test_metrics_max_abs_diff": 0.0,
    }
    TEST_PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)

    for scenario in SCENARIOS:
        base = test_frames[(scenario, "A")]
        base_dates = base["date"].reset_index(drop=True)
        base_wards = base["ward_no"].to_numpy(dtype=int)
        base_actual = base["target"].to_numpy(dtype=float)
        p95 = summaries["thresholds"][scenario]
        f1_saved = pd.read_csv(F1_MODELS_DIR / f"predictions_{scenario}.csv.gz")
        f1_saved["date"] = pd.to_datetime(f1_saved["date"])
        predictions[scenario] = {}
        meta_by_scenario[scenario] = {}
        contexts_by_scenario[scenario] = {}

        for experiment in ALL_EXPERIMENTS:
            frame = test_frames[(scenario, experiment)]
            if not np.array_equal(frame["date"].to_numpy(), base_dates.to_numpy()):
                raise AssertionError(f"Date keys changed for {scenario}/{experiment}")
            if not np.array_equal(frame["ward_no"].to_numpy(dtype=int), base_wards):
                raise AssertionError(f"Ward keys changed for {scenario}/{experiment}")
            if not np.array_equal(frame["target"].to_numpy(dtype=float), base_actual):
                raise AssertionError(f"Targets changed for {scenario}/{experiment}")
            feature_columns = list(
                configs["experiments"][experiment]["feature_columns"]
            )
            for family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][family]
                if experiment == "A":
                    artifact_rel = rec["f1_model_config_artifact"]
                    artifact_sha = rec["artifact_sha256"]
                    selection_source = "saved_f1_artifact_test_reference"
                    source_note = "frozen F1 model artifact re-predicted on 2025 test rows; not retrained"
                else:
                    artifact_rel = rec["artifact"]["path"]
                    artifact_sha = rec["artifact"]["sha256"]
                    selection_source = "frozen_f2_3a_selected_config"
                    source_note = "frozen selected F2.3a model artifact; no retraining or tuning"
                artifact_path = ROOT / artifact_rel
                if sha256_file(artifact_path) != artifact_sha:
                    raise AssertionError(f"Artifact hash changed: {artifact_rel}")
                model = joblib.load(artifact_path)
                pred, clipped = predict_nonnegative(
                    model, frame, feature_columns, family
                )
                n_features = getattr(model, "n_features_in_", None)
                if n_features is not None and int(n_features) != len(feature_columns):
                    raise AssertionError(
                        f"Model feature count {n_features} != {len(feature_columns)} for "
                        f"{scenario}/{experiment}/{family}"
                    )
                if experiment == "A":
                    saved = (
                        f1_saved[
                            f1_saved["split"].eq("test")
                            & f1_saved["model"].eq(family)
                        ]
                        .sort_values(["date", "ward_no"], kind="mergesort")
                        .reset_index(drop=True)
                    )
                    if len(saved) != len(base_dates):
                        raise AssertionError("Saved F1 test prediction row count mismatch")
                    if not (
                        np.array_equal(saved["date"].to_numpy(), base_dates.to_numpy())
                        and np.array_equal(
                            saved["ward_no"].to_numpy(dtype=int), base_wards
                        )
                    ):
                        raise AssertionError("Saved F1 test prediction keys mismatch")
                    actual_diff = float(
                        np.max(
                            np.abs(
                                saved["actual"].to_numpy(float) - base_actual
                            )
                        )
                    )
                    pred_diff = float(
                        np.max(
                            np.abs(
                                saved["prediction"].to_numpy(float) - pred
                            )
                        )
                    )
                    repro_checks["f1_saved_test_actual_max_abs_diff"] = max(
                        repro_checks["f1_saved_test_actual_max_abs_diff"], actual_diff
                    )
                    repro_checks["f1_saved_test_predictions_max_abs_diff"] = max(
                        repro_checks["f1_saved_test_predictions_max_abs_diff"], pred_diff
                    )
                    if actual_diff > 1e-8 or pred_diff > 1e-8:
                        raise AssertionError(
                            f"A test predictions disagree with saved F1 test predictions: "
                            f"actual_diff={actual_diff}, pred_diff={pred_diff}"
                        )
                key = (experiment, family)
                predictions[scenario][key] = pred
                meta = {
                    "scenario": scenario,
                    "experiment": experiment,
                    "model_family": family,
                    "config_type": "selected",
                    "configuration_id": rec["selected_candidate_id"],
                    "selected_params": rec.get("selected_params"),
                    "artifact_path": artifact_rel,
                    "artifact_sha256": artifact_sha,
                    "n_raw_predictions_clipped": int(clipped),
                    "selection_source": selection_source,
                    "source_note": source_note,
                    "feature_count": len(feature_columns),
                }
                meta_by_scenario[scenario][key] = meta
                pred_df = prediction_table(
                    base_dates,
                    base_wards,
                    base_actual,
                    pred,
                    scenario=scenario,
                    experiment=experiment,
                    model_family=family,
                    config_type="selected",
                    configuration_id=rec["selected_candidate_id"],
                )
                filename = f"test_{experiment}_{scenario}_{family}.csv.gz"
                entry = _write_test_prediction_file(
                    pred_df,
                    TEST_PREDICTIONS_DIR / filename,
                    scenario=scenario,
                    experiment=experiment,
                    model_family=family,
                )
                entry.update(
                    {
                        "artifact_path": artifact_rel,
                        "artifact_sha256": artifact_sha,
                        "n_raw_predictions_clipped": int(clipped),
                        "prediction_clipping_convention": "frozen predict_nonnegative clips negative raw predictions to zero",
                        "selection_source": selection_source,
                    }
                )
                manifest_entries[filename] = entry
                ctx = compute_test_context_metrics(
                    base_dates, base_wards, base_actual, pred, p95
                )
                contexts_by_scenario[scenario][key] = ctx
                for level in VALIDATION_LEVELS:
                    m = ctx[f"{level}|all"]["metrics"]
                    metric_rows.append(
                        {
                            "scenario": scenario,
                            "experiment": experiment,
                            "model_family": family,
                            "test_level": level,
                            "split": "test",
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "selection_source": selection_source,
                            "selected_candidate_id": rec["selected_candidate_id"],
                            "artifact_path": artifact_rel,
                            "artifact_sha256": artifact_sha,
                            "prediction_file": entry["file"],
                            "n_raw_predictions_clipped": int(clipped),
                            "test_start": TEST_START,
                            "test_end": TEST_END,
                        }
                    )
                del model
            gc.collect()
        del f1_saved
        gc.collect()

    # Verify A test metrics reproduce the saved F1 test metric rows.
    metrics_df = pd.DataFrame(metric_rows)
    f1_metrics = pd.read_csv(F1_METRICS_PATH)
    f1_test = f1_metrics[f1_metrics["split"].eq("test")]
    compare_cols = [
        "n_units",
        "actual_sum",
        "pred_sum",
        "mean_actual",
        "mean_prediction",
        "MAE",
        "RMSE",
        "WAPE",
        "poisson_deviance",
        "bias_mean",
    ]
    for scenario in SCENARIOS:
        for family in MODEL_FAMILIES:
            for level in VALIDATION_LEVELS:
                row = metrics_df[
                    metrics_df["scenario"].eq(scenario)
                    & metrics_df["experiment"].eq("A")
                    & metrics_df["model_family"].eq(family)
                    & metrics_df["test_level"].eq(level)
                ]
                saved = f1_test[
                    f1_test["scenario"].eq(scenario)
                    & f1_test["model"].eq(family)
                    & f1_test["level"].eq(level)
                ]
                if len(row) != 1 or len(saved) != 1:
                    raise AssertionError(
                        f"Missing F1 test metric row for {scenario}/{family}/{level}"
                    )
                for col in compare_cols:
                    if col not in saved.columns:
                        continue
                    diff = abs(float(row.iloc[0][col]) - float(saved.iloc[0][col]))
                    repro_checks["f1_saved_test_metrics_max_abs_diff"] = max(
                        repro_checks["f1_saved_test_metrics_max_abs_diff"], diff
                    )
                    if diff > 1e-8:
                        raise AssertionError(
                            f"A test metric mismatch vs saved F1: "
                            f"{scenario}/{family}/{level}/{col} diff={diff}"
                        )
    if len(manifest_entries) != 16:
        raise AssertionError(f"Expected 16 test prediction files, got {len(manifest_entries)}")
    return (
        predictions,
        meta_by_scenario,
        contexts_by_scenario,
        manifest_entries,
        metric_rows,
        repro_checks,
    )


def build_test_comparison_rows(
    scenario: str,
    contexts: dict[tuple[str, str], dict[str, Any]],
    meta_lookup: dict[tuple[str, str], dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for comparison_id, exp1, exp2, label in TEST_COMPARISONS:
        for family in MODEL_FAMILIES:
            key1 = (exp1, family)
            key2 = (exp2, family)
            meta1 = meta_lookup[key1]
            meta2 = meta_lookup[key2]
            for context_key in COMPARISON_CONTEXT_KEYS:
                c1 = contexts[key1][context_key]
                c2 = contexts[key2][context_key]
                m1 = c1["metrics"]
                m2 = c2["metrics"]
                if int(m1["n_units"]) != int(m2["n_units"]):
                    raise AssertionError("Comparison unit count mismatch")
                if not math.isclose(
                    float(m1["actual_sum"]),
                    float(m2["actual_sum"]),
                    rel_tol=0,
                    abs_tol=1e-9,
                ):
                    raise AssertionError("Comparison actual total mismatch")
                actual_sum = float(m2["actual_sum"])
                deltas = {
                    metric: float(m2[metric]) - float(m1[metric])
                    for metric in (
                        "MAE",
                        "RMSE",
                        "WAPE",
                        "poisson_deviance",
                        "bias_mean",
                        "bias_total",
                        "bias_pct",
                    )
                }
                relative = {}
                for metric in ERROR_METRICS:
                    base = float(m1[metric])
                    delta = deltas[metric]
                    relative[metric] = (
                        100.0 * delta / base
                        if np.isfinite(base)
                        and base != 0.0
                        and np.isfinite(delta)
                        else float("nan")
                    )
                delta_bias_total_pct_of_actual = (
                    100.0 * deltas["bias_total"] / actual_sum
                    if actual_sum != 0.0
                    else float("nan")
                )
                error_delta_values = {metric: deltas[metric] for metric in ERROR_METRICS}
                abs_bias_1 = abs(float(m1["bias_total"]))
                abs_bias_2 = abs(float(m2["bias_total"]))
                row = {
                    "comparison": comparison_id,
                    "comparison_label": label,
                    "experiment_1": exp1,
                    "experiment_2": exp2,
                    "scenario": scenario,
                    "model_family": family,
                    "config_type": "selected",
                    "configuration_id_1": meta1["configuration_id"],
                    "configuration_id_2": meta2["configuration_id"],
                    "delta_definition": "experiment_2 - experiment_1",
                    "metric_context": c1["metric_context"],
                    "test_level": c1["level"],
                    "slice": c1["slice"],
                    "slice_rule": c1["slice_rule"],
                    "threshold": c1["threshold"],
                    "train_city_day_p95_threshold": c1[
                        "train_city_day_p95_threshold"
                    ],
                    "n_units_1": int(m1["n_units"]),
                    "n_units_2": int(m2["n_units"]),
                    "actual_sum_1": float(m1["actual_sum"]),
                    "actual_sum_2": float(m2["actual_sum"]),
                    "pred_sum_1": float(m1["pred_sum"]),
                    "pred_sum_2": float(m2["pred_sum"]),
                    "mean_actual_1": float(m1["mean_actual"]),
                    "mean_actual_2": float(m2["mean_actual"]),
                    "mean_prediction_1": float(m1["mean_prediction"]),
                    "mean_prediction_2": float(m2["mean_prediction"]),
                    "MAE_1": float(m1["MAE"]),
                    "MAE_2": float(m2["MAE"]),
                    "RMSE_1": float(m1["RMSE"]),
                    "RMSE_2": float(m2["RMSE"]),
                    "WAPE_1": float(m1["WAPE"]),
                    "WAPE_2": float(m2["WAPE"]),
                    "poisson_deviance_1": float(m1["poisson_deviance"]),
                    "poisson_deviance_2": float(m2["poisson_deviance"]),
                    "bias_mean_1": float(m1["bias_mean"]),
                    "bias_mean_2": float(m2["bias_mean"]),
                    "bias_total_1": float(m1["bias_total"]),
                    "bias_total_2": float(m2["bias_total"]),
                    "bias_pct_1": float(m1["bias_pct"]),
                    "bias_pct_2": float(m2["bias_pct"]),
                    "delta_MAE": deltas["MAE"],
                    "delta_RMSE": deltas["RMSE"],
                    "delta_WAPE": deltas["WAPE"],
                    "delta_poisson_deviance": deltas["poisson_deviance"],
                    "delta_bias_mean": deltas["bias_mean"],
                    "delta_bias_total": deltas["bias_total"],
                    "delta_bias_pct": deltas["bias_pct"],
                    "relative_delta_MAE_pct": relative["MAE"],
                    "relative_delta_RMSE_pct": relative["RMSE"],
                    "relative_delta_WAPE_pct": relative["WAPE"],
                    "relative_delta_poisson_deviance_pct": relative["poisson_deviance"],
                    "delta_bias_total_pct_of_actual": delta_bias_total_pct_of_actual,
                    "direction_MAE": _error_improvement_direction(deltas["MAE"]),
                    "direction_RMSE": _error_improvement_direction(deltas["RMSE"]),
                    "direction_WAPE": _error_improvement_direction(deltas["WAPE"]),
                    "direction_poisson_deviance": _error_improvement_direction(
                        deltas["poisson_deviance"]
                    ),
                    "direction_bias_total": _direction(deltas["bias_total"]),
                    "absolute_bias_improved": bool(abs_bias_2 < abs_bias_1),
                    "absolute_bias_worsened": bool(abs_bias_2 > abs_bias_1),
                    "improved_MAE": bool(
                        np.isfinite(deltas["MAE"]) and deltas["MAE"] < 0
                    ),
                    "improved_RMSE": bool(
                        np.isfinite(deltas["RMSE"]) and deltas["RMSE"] < 0
                    ),
                    "improved_WAPE": bool(
                        np.isfinite(deltas["WAPE"]) and deltas["WAPE"] < 0
                    ),
                    "improved_poisson_deviance": bool(
                        np.isfinite(deltas["poisson_deviance"])
                        and deltas["poisson_deviance"] < 0
                    ),
                    "worsened_MAE": bool(
                        np.isfinite(deltas["MAE"]) and deltas["MAE"] > 0
                    ),
                    "worsened_RMSE": bool(
                        np.isfinite(deltas["RMSE"]) and deltas["RMSE"] > 0
                    ),
                    "worsened_WAPE": bool(
                        np.isfinite(deltas["WAPE"]) and deltas["WAPE"] > 0
                    ),
                    "worsened_poisson_deviance": bool(
                        np.isfinite(deltas["poisson_deviance"])
                        and deltas["poisson_deviance"] > 0
                    ),
                    "metric_tradeoff_summary": _tradeoff_summary(error_delta_values),
                    "interpretation_guard": (
                        "Descriptive 2025 test difference only; not statistical "
                        "significance; frozen configurations were not revised."
                    ),
                }
                rows.append(row)
    return rows

def build_test_diagnostics(
    predictions: dict[str, dict[tuple[str, str], np.ndarray]],
    contexts_by_scenario: dict[str, dict[tuple[str, str], dict[str, Any]]],
    meta_by_scenario: dict[str, dict[tuple[str, str], dict[str, Any]]],
    test_frames: dict[tuple[str, str], pd.DataFrame],
    summaries: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in DIAGNOSTIC_FILENAMES
    }
    for scenario in SCENARIOS:
        base = test_frames[(scenario, "A")]
        base_dates = base["date"].reset_index(drop=True)
        base_wards = base["ward_no"].to_numpy(dtype=int)
        base_actual = base["target"].to_numpy(dtype=float)
        p95 = summaries["thresholds"][scenario]
        date_str = base_dates.dt.strftime("%Y-%m-%d")
        for experiment in ALL_EXPERIMENTS:
            for family in MODEL_FAMILIES:
                key = (experiment, family)
                pred = predictions[scenario][key]
                meta = meta_by_scenario[scenario][key]
                contexts = contexts_by_scenario[scenario][key]
                meta_fields = {
                    "scenario": scenario,
                    "experiment": experiment,
                    "model_family": family,
                    "config_type": "selected",
                    "configuration_id": meta["configuration_id"],
                }
                # 1. Per-ward performance.
                ward_frame = pd.DataFrame(
                    {
                        "ward_no": base_wards,
                        "actual": base_actual,
                        "prediction": pred,
                        "date": base_dates.to_numpy(),
                    }
                )
                per_ward_local = []
                for ward_no, group in ward_frame.groupby("ward_no", sort=True):
                    m = metric_with_bias(
                        group["actual"].to_numpy(float),
                        group["prediction"].to_numpy(float),
                    )
                    row = {
                        **meta_fields,
                        "ward_no": int(ward_no),
                        "n_days": int(len(group)),
                        "zero_actual_days": int((group["actual"] == 0).sum()),
                        **{k: m[k] for k in METRIC_COLUMNS},
                    }
                    rows["phase_f2_test_per_ward.csv"].append(row)
                    per_ward_local.append(row)
                for rank, row in enumerate(
                    sorted(
                        per_ward_local,
                        key=lambda r: (-float(r["MAE"]), int(r["ward_no"])),
                    )[:10],
                    start=1,
                ):
                    rows["phase_f2_test_worst_wards.csv"].append(
                        {"worst_rank": rank, **row}
                    )

                # 2. Ward-day demand slices.
                for name, ctx in contexts.items():
                    if ctx["level"] == "ward_day" and ctx["slice"] != "all":
                        m = ctx["metrics"]
                        rows["phase_f2_test_demand_slices.csv"].append(
                            {
                                **meta_fields,
                                "slice": ctx["slice"],
                                "slice_rule": ctx["slice_rule"],
                                "threshold": ctx["threshold"],
                                "n_units": m["n_units"],
                                "n_days": m["n_units"],
                                "actual_sum": m["actual_sum"],
                                "pred_sum": m["pred_sum"],
                                "mean_actual": m["mean_actual"],
                                "mean_prediction": m["mean_prediction"],
                                "MAE": m["MAE"],
                                "RMSE": m["RMSE"],
                                "WAPE": m["WAPE"],
                                "poisson_deviance": m["poisson_deviance"],
                                "bias_mean": m["bias_mean"],
                                "bias_total": m["bias_total"],
                                "bias_pct": m["bias_pct"],
                                "metric_limitation": (
                                    "WAPE and bias_pct are undefined when actual_sum == 0; "
                                    "use MAE/RMSE/Poisson deviance for zero-demand predictions."
                                    if ctx["slice"] == "zero_actual"
                                    else ""
                                ),
                            }
                        )

                # 3. Alias ward slices.
                alias_groups = [
                    ("ward_3", base_wards == 3, 1, "ward_no == 3"),
                    ("ward_65", base_wards == 65, 1, "ward_no == 65"),
                    (
                        "alias_wards_3_65",
                        np.isin(base_wards, [3, 65]),
                        2,
                        "ward_no in {3, 65}",
                    ),
                    (
                        "other_wards",
                        ~np.isin(base_wards, [3, 65]),
                        int(np.unique(base_wards[~np.isin(base_wards, [3, 65])]).size),
                        "ward_no not in {3, 65}",
                    ),
                ]
                for group_name, mask, n_wards, rule in alias_groups:
                    m = metric_with_bias(base_actual[mask], pred[mask])
                    rows["phase_f2_test_alias_ward_slices.csv"].append(
                        {
                            **meta_fields,
                            "ward_group": group_name,
                            "ward_group_rule": rule,
                            "n_wards": int(n_wards),
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                        }
                    )

                # 4. City-day slices using the frozen training p95 threshold.
                for name, ctx in contexts.items():
                    if ctx["level"] == "city_day" and ctx["slice"] != "all":
                        m = ctx["metrics"]
                        rows["phase_f2_test_city_day_slices.csv"].append(
                            {
                                **meta_fields,
                                "slice": ctx["slice"],
                                "slice_rule": ctx["slice_rule"],
                                "threshold": ctx["threshold"],
                                "train_city_day_p95_threshold": p95,
                                "threshold_basis": (
                                    "training-period (2020-02-08..2023-12-31) city-day "
                                    "actual p95 from train split only; test excluded"
                                ),
                                "n_units": m["n_units"],
                                "n_days": m["n_units"],
                                "actual_sum": m["actual_sum"],
                                "pred_sum": m["pred_sum"],
                                "mean_actual": m["mean_actual"],
                                "mean_prediction": m["mean_prediction"],
                                "MAE": m["MAE"],
                                "RMSE": m["RMSE"],
                                "WAPE": m["WAPE"],
                                "poisson_deviance": m["poisson_deviance"],
                                "bias_mean": m["bias_mean"],
                                "bias_total": m["bias_total"],
                                "bias_pct": m["bias_pct"],
                                "metric_limitation": (
                                    "WAPE and bias_pct are undefined when actual_sum == 0; "
                                    "use MAE/RMSE/Poisson deviance for zero-demand city-days."
                                    if ctx["slice"] == "zero_actual"
                                    else ""
                                ),
                            }
                        )

                # 5. Calendar patterns: day-of-week, month, year.
                dow_series = base_dates.dt.day_of_week
                month_series = base_dates.dt.strftime("%Y-%m")
                year_series = base_dates.dt.year
                for dow in sorted(dow_series.unique()):
                    mask = (dow_series == dow).to_numpy()
                    m = metric_with_bias(base_actual[mask], pred[mask])
                    rows["phase_f2_test_calendar_patterns.csv"].append(
                        {
                            **meta_fields,
                            "pattern_type": "day_of_week",
                            "pattern_value": str(int(dow)),
                            "pattern_label": calendar.day_name[int(dow)],
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "note": "2025 test ward-day metrics by day of week",
                        }
                    )
                for month in sorted(month_series.unique()):
                    mask = (month_series == month).to_numpy()
                    m = metric_with_bias(base_actual[mask], pred[mask])
                    rows["phase_f2_test_calendar_patterns.csv"].append(
                        {
                            **meta_fields,
                            "pattern_type": "month",
                            "pattern_value": str(month),
                            "pattern_label": str(month),
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "note": "2025 test ward-day metrics by calendar month (Jan-Jun)",
                        }
                    )
                for year in sorted(year_series.unique()):
                    mask = (year_series == year).to_numpy()
                    m = metric_with_bias(base_actual[mask], pred[mask])
                    rows["phase_f2_test_calendar_patterns.csv"].append(
                        {
                            **meta_fields,
                            "pattern_type": "year",
                            "pattern_value": str(int(year)),
                            "pattern_label": str(int(year)),
                            "n_units": m["n_units"],
                            "actual_sum": m["actual_sum"],
                            "pred_sum": m["pred_sum"],
                            "mean_actual": m["mean_actual"],
                            "mean_prediction": m["mean_prediction"],
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "bias_mean": m["bias_mean"],
                            "bias_total": m["bias_total"],
                            "bias_pct": m["bias_pct"],
                            "note": (
                                "Test split covers only calendar year 2025 (Jan 1-Jun 19); "
                                "no multi-year test comparison is possible."
                            ),
                        }
                    )

                # 6. Monthly city-wide series.
                city = city_daily_frame(base_dates, base_actual, pred)
                city["month"] = city["date"].dt.strftime("%Y-%m")
                for month, group in city.groupby("month", sort=True):
                    m = metric_with_bias(
                        group["actual"].to_numpy(float),
                        group["prediction"].to_numpy(float),
                    )
                    actual_total = float(group["actual"].sum())
                    prediction_total = float(group["prediction"].sum())
                    bias_total = prediction_total - actual_total
                    bias_pct = (
                        100.0 * bias_total / actual_total
                        if actual_total != 0.0
                        else float("nan")
                    )
                    rows["phase_f2_test_monthly_city_series.csv"].append(
                        {
                            **meta_fields,
                            "month": str(month),
                            "n_days": int(len(group)),
                            "actual": actual_total,
                            "prediction": prediction_total,
                            "bias": bias_total,
                            "bias_pct": bias_pct,
                            "MAE": m["MAE"],
                            "RMSE": m["RMSE"],
                            "WAPE": m["WAPE"],
                            "poisson_deviance": m["poisson_deviance"],
                            "error_metric_unit": (
                                "city-day values within the month; bias/bias_pct use "
                                "monthly city-wide totals"
                            ),
                        }
                    )

                # 7. City-zero-day analysis (independent of 2024 outage dates).
                city_zero = city[city["actual"] == 0].sort_values("date")
                zero_date_strs = [
                    d.strftime("%Y-%m-%d") for d in city_zero["date"].tolist()
                ]
                residual_rows = pred - base_actual
                overall_abs_sum = float(np.sum(np.abs(residual_rows)))
                overall_sq_sum = float(np.sum(residual_rows**2))
                if zero_date_strs:
                    zero_mask = date_str.isin(zero_date_strs).to_numpy()
                    zero_actual = base_actual[zero_mask]
                    zero_pred = pred[zero_mask]
                    zero_m = metric_with_bias(zero_actual, zero_pred)
                    zero_abs_sum = float(np.sum(np.abs(zero_pred - zero_actual)))
                    zero_sq_sum = float(np.sum((zero_pred - zero_actual) ** 2))
                    zero_row = {
                        "n_zero_days": len(zero_date_strs),
                        "zero_dates": ";".join(zero_date_strs),
                        "n_ward_days": int(zero_mask.sum()),
                        "actual_total": float(zero_actual.sum()),
                        "pred_sum_ward_days": float(zero_pred.sum()),
                        "predicted_city_total_sum": float(city_zero["prediction"].sum()),
                        "mean_pred_ward_day": float(zero_pred.mean()),
                        "mean_predicted_city_daily_total": float(
                            city_zero["prediction"].mean()
                        ),
                        "max_predicted_city_daily_total": float(
                            city_zero["prediction"].max()
                        ),
                        "zero_day_MAE": zero_m["MAE"],
                        "zero_day_RMSE": zero_m["RMSE"],
                        "zero_day_poisson_deviance": zero_m["poisson_deviance"],
                        "zero_day_bias_total": zero_m["bias_total"],
                        "zero_day_abs_error_sum": zero_abs_sum,
                        "overall_abs_error_sum": overall_abs_sum,
                        "share_of_overall_abs_error_pct": (
                            100.0 * zero_abs_sum / overall_abs_sum
                            if overall_abs_sum != 0.0
                            else float("nan")
                        ),
                        "zero_day_squared_error_sum": zero_sq_sum,
                        "overall_squared_error_sum": overall_sq_sum,
                        "share_of_overall_squared_error_pct": (
                            100.0 * zero_sq_sum / overall_sq_sum
                            if overall_sq_sum != 0.0
                            else float("nan")
                        ),
                    }
                else:
                    zero_row = {
                        "n_zero_days": 0,
                        "zero_dates": "",
                        "n_ward_days": 0,
                        "actual_total": 0.0,
                        "pred_sum_ward_days": 0.0,
                        "predicted_city_total_sum": 0.0,
                        "mean_pred_ward_day": float("nan"),
                        "mean_predicted_city_daily_total": float("nan"),
                        "max_predicted_city_daily_total": float("nan"),
                        "zero_day_MAE": float("nan"),
                        "zero_day_RMSE": float("nan"),
                        "zero_day_poisson_deviance": float("nan"),
                        "zero_day_bias_total": 0.0,
                        "zero_day_abs_error_sum": 0.0,
                        "overall_abs_error_sum": overall_abs_sum,
                        "share_of_overall_abs_error_pct": float("nan"),
                        "zero_day_squared_error_sum": 0.0,
                        "overall_squared_error_sum": overall_sq_sum,
                        "share_of_overall_squared_error_pct": float("nan"),
                    }
                zero_row.update(
                    {
                        "outage_2024_dates_in_test_period": 0,
                        "zero_day_policy": (
                            "2025 zero-city days investigated independently of the four "
                            "2024 outage dates; primary metrics include all test dates."
                        ),
                    }
                )
                rows["phase_f2_test_city_zero_days.csv"].append(
                    {**meta_fields, **zero_row}
                )

                # 8. Residual summary and actual-count bins.
                residual_summary, residual_bins = residual_analysis(base_actual, pred)
                rows["phase_f2_test_residual_summary.csv"].append(
                    {**meta_fields, **residual_summary}
                )
                for bin_row in residual_bins:
                    rows["phase_f2_test_actual_count_bins.csv"].append(
                        {**meta_fields, **bin_row}
                    )

                # 9. Worst city dates and worst individual ward-days.
                city_err = city.copy()
                city_err["date_str"] = city_err["date"].dt.strftime("%Y-%m-%d")
                city_err["residual_total"] = (
                    city_err["prediction"] - city_err["actual"]
                )
                city_err["abs_error_total"] = city_err["residual_total"].abs()
                city_err["squared_error_total"] = city_err["residual_total"] ** 2
                actual_vals = city_err["actual"].to_numpy(dtype=float)
                nonzero_mask = actual_vals != 0
                city_err["bias_pct"] = np.where(
                    nonzero_mask,
                    100.0
                    * city_err["residual_total"].to_numpy(dtype=float)
                    / np.where(nonzero_mask, actual_vals, 1.0),
                    np.nan,
                )
                city_records = city_err.sort_values(
                    ["abs_error_total", "date_str"],
                    ascending=[False, True],
                    kind="mergesort",
                )
                for rank, (_, rec) in enumerate(city_records.head(10).iterrows(), start=1):
                    rows["phase_f2_test_worst_city_dates.csv"].append(
                        {
                            "worst_rank": rank,
                            **meta_fields,
                            "date": rec["date_str"],
                            "n_wards": EXPECTED_WARDS,
                            "actual_total": float(rec["actual"]),
                            "prediction_total": float(rec["prediction"]),
                            "residual_total": float(rec["residual_total"]),
                            "abs_error_total": float(rec["abs_error_total"]),
                            "squared_error_total": float(rec["squared_error_total"]),
                            "bias_pct": float(rec["bias_pct"]),
                        }
                    )
                ward_day_err = pd.DataFrame(
                    {
                        "date": date_str,
                        "ward_no": base_wards,
                        "actual": base_actual,
                        "prediction": pred,
                    }
                )
                ward_day_err["residual"] = (
                    ward_day_err["prediction"] - ward_day_err["actual"]
                )
                ward_day_err["abs_error"] = ward_day_err["residual"].abs()
                wd_records = ward_day_err.sort_values(
                    ["abs_error", "date", "ward_no"],
                    ascending=[False, True, True],
                    kind="mergesort",
                )
                for rank, (_, rec) in enumerate(wd_records.head(10).iterrows(), start=1):
                    rows["phase_f2_test_worst_ward_days.csv"].append(
                        {
                            "worst_rank": rank,
                            **meta_fields,
                            "date": rec["date"],
                            "ward_no": int(rec["ward_no"]),
                            "actual": float(rec["actual"]),
                            "prediction": float(rec["prediction"]),
                            "residual": float(rec["residual"]),
                            "abs_error": float(rec["abs_error"]),
                        }
                    )
    return rows

def build_validation_vs_test_outputs(
    metric_rows: list[dict[str, Any]],
    diagnostic_rows: dict[str, list[dict[str, Any]]],
) -> dict[str, pd.DataFrame]:
    test_metrics = pd.DataFrame(metric_rows)
    val_metrics = pd.read_csv(VALIDATION_METRICS_PATH).rename(
        columns={"validation_level": "test_level"}
    )
    validation_level_output: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for experiment in ALL_EXPERIMENTS:
            for family in MODEL_FAMILIES:
                for level in VALIDATION_LEVELS:
                    v = val_metrics[
                        val_metrics["scenario"].eq(scenario)
                        & val_metrics["experiment"].eq(experiment)
                        & val_metrics["model_family"].eq(family)
                        & val_metrics["test_level"].eq(level)
                    ]
                    t = test_metrics[
                        test_metrics["scenario"].eq(scenario)
                        & test_metrics["experiment"].eq(experiment)
                        & test_metrics["model_family"].eq(family)
                        & test_metrics["test_level"].eq(level)
                    ]
                    if len(v) != 1 or len(t) != 1:
                        raise AssertionError(
                            f"Missing validation/test metric row for {scenario}/{experiment}/{family}/{level}"
                        )
                    vrow, trow = v.iloc[0], t.iloc[0]
                    row = {
                        "scenario": scenario,
                        "experiment": experiment,
                        "model_family": family,
                        "level": level,
                        "validation_start": SPLIT_BOUNDS["validation"][0].strftime(
                            "%Y-%m-%d"
                        ),
                        "validation_end": SPLIT_BOUNDS["validation"][1].strftime(
                            "%Y-%m-%d"
                        ),
                        "test_start": TEST_START,
                        "test_end": TEST_END,
                        "validation_n_units": int(vrow["n_units"]),
                        "test_n_units": int(trow["n_units"]),
                        "validation_actual_sum": float(vrow["actual_sum"]),
                        "test_actual_sum": float(trow["actual_sum"]),
                        "validation_pred_sum": float(vrow["pred_sum"]),
                        "test_pred_sum": float(trow["pred_sum"]),
                    }
                    for metric in METRICS_COMPARE:
                        vv = float(vrow[metric])
                        tv = float(trow[metric])
                        delta = tv - vv
                        rel = (
                            100.0 * delta / vv
                            if np.isfinite(vv)
                            and vv != 0.0
                            and np.isfinite(delta)
                            else float("nan")
                        )
                        row[f"validation_{metric}"] = vv
                        row[f"test_{metric}"] = tv
                        row[f"delta_{metric}_test_minus_validation"] = delta
                        row[f"relative_delta_{metric}_pct"] = rel
                    validation_level_output.append(row)

    ranking_rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for family in MODEL_FAMILIES:
            for level in VALIDATION_LEVELS:
                for rank_metric in (
                    "MAE",
                    "RMSE",
                    "WAPE",
                    "poisson_deviance",
                    "abs_bias_total",
                ):
                    vals_v: dict[str, float] = {}
                    vals_t: dict[str, float] = {}
                    for experiment in ALL_EXPERIMENTS:
                        v = val_metrics[
                            val_metrics["scenario"].eq(scenario)
                            & val_metrics["experiment"].eq(experiment)
                            & val_metrics["model_family"].eq(family)
                            & val_metrics["test_level"].eq(level)
                        ].iloc[0]
                        t = test_metrics[
                            test_metrics["scenario"].eq(scenario)
                            & test_metrics["experiment"].eq(experiment)
                            & test_metrics["model_family"].eq(family)
                            & test_metrics["test_level"].eq(level)
                        ].iloc[0]
                        if rank_metric == "abs_bias_total":
                            vals_v[experiment] = abs(float(v["bias_total"]))
                            vals_t[experiment] = abs(float(t["bias_total"]))
                        else:
                            vals_v[experiment] = float(v[rank_metric])
                            vals_t[experiment] = float(t[rank_metric])
                    vseries = pd.Series(vals_v)
                    tseries = pd.Series(vals_t)
                    vrank = vseries.rank(method="min")
                    trank = tseries.rank(method="min")
                    vbest = min(ALL_EXPERIMENTS, key=lambda e: (vals_v[e], e))
                    tbest = min(ALL_EXPERIMENTS, key=lambda e: (vals_t[e], e))
                    row = {
                        "scenario": scenario,
                        "model_family": family,
                        "test_level": level,
                        "ranking_metric": rank_metric,
                        "lower_is_better": True,
                    }
                    for experiment in ALL_EXPERIMENTS:
                        row[f"validation_value_{experiment}"] = float(
                            vals_v[experiment]
                        )
                        row[f"test_value_{experiment}"] = float(vals_t[experiment])
                        row[f"validation_rank_{experiment}"] = int(vrank[experiment])
                        row[f"test_rank_{experiment}"] = int(trank[experiment])
                        row[f"rank_change_{experiment}"] = int(
                            trank[experiment] - vrank[experiment]
                        )
                    row["validation_best_experiment"] = vbest
                    row["test_best_experiment"] = tbest
                    row["best_changed"] = bool(vbest != tbest)
                    ranking_rows.append(row)

    val_pw = pd.read_csv(VALIDATION_PER_WARD_PATH)
    val_pw = val_pw[val_pw["config_type"].eq("selected")].copy()
    test_pw = pd.DataFrame(diagnostic_rows["phase_f2_test_per_ward.csv"])
    key_cols = ["scenario", "experiment", "model_family", "ward_no"]
    metric_cols = list(METRICS_COMPARE)
    val_keep = val_pw[
        key_cols
        + ["n_days", "zero_actual_days", "n_units", "actual_sum", "pred_sum"]
        + metric_cols
    ].rename(
        columns={
            c: f"validation_{c}"
            for c in ["n_days", "zero_actual_days", "n_units", "actual_sum", "pred_sum"]
            + metric_cols
        }
    )
    test_keep = test_pw[
        key_cols
        + ["n_days", "zero_actual_days", "n_units", "actual_sum", "pred_sum"]
        + metric_cols
    ].rename(
        columns={
            c: f"test_{c}"
            for c in ["n_days", "zero_actual_days", "n_units", "actual_sum", "pred_sum"]
            + metric_cols
        }
    )
    pw = val_keep.merge(test_keep, on=key_cols, how="inner", sort=True)
    if len(pw) != 16 * EXPECTED_WARDS:
        raise AssertionError(f"Expected 3168 per-ward comparison rows, got {len(pw)}")
    pw_out = pw[key_cols].copy()
    pw_out["validation_n_days"] = pw["validation_n_days"].astype(int)
    pw_out["test_n_days"] = pw["test_n_days"].astype(int)
    pw_out["validation_zero_actual_days"] = pw["validation_zero_actual_days"].astype(int)
    pw_out["test_zero_actual_days"] = pw["test_zero_actual_days"].astype(int)
    pw_out["validation_actual_sum"] = pw["validation_actual_sum"].astype(float)
    pw_out["test_actual_sum"] = pw["test_actual_sum"].astype(float)
    for metric in metric_cols:
        pw_out[f"validation_{metric}"] = pw[f"validation_{metric}"].astype(float)
        pw_out[f"test_{metric}"] = pw[f"test_{metric}"].astype(float)
        pw_out[f"delta_{metric}_test_minus_validation"] = (
            pw_out[f"test_{metric}"] - pw_out[f"validation_{metric}"]
        )

    val_demand = pd.read_csv(VALIDATION_DEMAND_SLICES_PATH)
    val_city = pd.read_csv(VALIDATION_CITY_SLICES_PATH)
    val_demand = val_demand[val_demand["config_type"].eq("selected")].copy()
    val_city = val_city[val_city["config_type"].eq("selected")].copy()
    val_demand["level"] = "ward_day"
    val_city["level"] = "city_day"
    test_demand = pd.DataFrame(diagnostic_rows["phase_f2_test_demand_slices.csv"])
    test_city = pd.DataFrame(diagnostic_rows["phase_f2_test_city_day_slices.csv"])
    test_demand["level"] = "ward_day"
    test_city["level"] = "city_day"
    val_slices = pd.concat([val_demand, val_city], ignore_index=True)
    test_slices = pd.concat([test_demand, test_city], ignore_index=True)
    slice_keys = ["scenario", "experiment", "model_family", "level", "slice"]
    slices_output: list[dict[str, Any]] = []
    for _, vrow in val_slices.iterrows():
        matches = test_slices[
            test_slices["scenario"].eq(vrow["scenario"])
            & test_slices["experiment"].eq(vrow["experiment"])
            & test_slices["model_family"].eq(vrow["model_family"])
            & test_slices["level"].eq(vrow["level"])
            & test_slices["slice"].eq(vrow["slice"])
        ]
        if len(matches) != 1:
            raise AssertionError(
                f"Missing test slice row for {vrow['scenario']}/{vrow['experiment']}/{vrow['model_family']}/{vrow['level']}/{vrow['slice']}"
            )
        trow = matches.iloc[0]
        row = {
            "scenario": vrow["scenario"],
            "experiment": vrow["experiment"],
            "model_family": vrow["model_family"],
            "level": vrow["level"],
            "slice": vrow["slice"],
            "slice_rule": trow["slice_rule"],
            "threshold": trow["threshold"],
            "validation_n_units": int(vrow["n_units"]),
            "test_n_units": int(trow["n_units"]),
        }
        for metric in METRICS_COMPARE:
            vv = float(vrow[metric])
            tv = float(trow[metric])
            row[f"validation_{metric}"] = vv
            row[f"test_{metric}"] = tv
            row[f"delta_{metric}_test_minus_validation"] = tv - vv
        slices_output.append(row)
    slices_df = pd.DataFrame(slices_output)
    if len(slices_df) != 16 * 8:
        raise AssertionError(f"Expected 128 validation-vs-test slice rows, got {len(slices_df)}")
    return {
        "metrics": pd.DataFrame(validation_level_output),
        "ranking": pd.DataFrame(ranking_rows),
        "per_ward": pw_out.reset_index(drop=True),
        "slices": slices_df,
    }

def run_evaluation() -> dict[str, Any]:
    t0 = time.time()
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    configs = json.loads(SELECTED_CONFIGS_PATH.read_text(encoding="utf-8"))
    schema = json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))
    validation_manifest = json.loads(
        VALIDATION_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    validation_pred_dir_before = sorted(
        p.name for p in VALIDATION_PREDICTIONS_DIR.iterdir() if p.is_file()
    )
    verification_before = verify_frozen_inputs(configs, schema, validation_manifest)

    # Data-integrity preconditions are fully checked before predictions/results.
    test_frames, test_summary = load_and_validate_all_test_frames(
        configs, schema, validation_manifest
    )

    (
        predictions,
        meta_by_scenario,
        contexts_by_scenario,
        manifest_entries,
        metric_rows,
        repro_checks,
    ) = generate_predictions_metrics_and_contexts(configs, test_frames, test_summary)
    metrics_df = pd.DataFrame(metric_rows)
    if len(metrics_df) != 16 * 4:
        raise AssertionError(f"Expected 64 test metric rows, got {len(metrics_df)}")

    comparison_rows: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        comparison_rows.extend(
            build_test_comparison_rows(
                scenario,
                contexts_by_scenario[scenario],
                meta_by_scenario[scenario],
            )
        )
    comparison_df = pd.DataFrame(comparison_rows)
    group_cols = ["comparison", "metric_context", "test_level", "slice"]
    for metric in ERROR_METRICS:
        col = f"consistency_{metric}_across_scenarios_models"
        comparison_df[col] = "indeterminate"
        for _, idx in comparison_df.groupby(group_cols, sort=False).groups.items():
            deltas = comparison_df.loc[idx, f"delta_{metric}"].astype(float).tolist()
            comparison_df.loc[idx, col] = _consistency_label(deltas)
    comparison_df["n_scenario_model_cells"] = (
        comparison_df.groupby(group_cols, sort=False)["scenario"]
        .transform("size")
        .astype(int)
    )
    if len(comparison_df) != len(TEST_COMPARISONS) * 2 * 2 * len(COMPARISON_CONTEXT_KEYS):
        raise AssertionError(f"Unexpected comparison row count: {len(comparison_df)}")
    if set(comparison_df["comparison"].unique()) != {
        c[0] for c in TEST_COMPARISONS
    }:
        raise AssertionError("Required comparison set not exactly reproduced")

    output_hashes: dict[str, str] = {}
    output_hashes[TEST_METRICS_PATH.relative_to(ROOT).as_posix()] = _write_csv(
        TEST_METRICS_PATH, metrics_df
    )
    output_hashes[TEST_COMPARISONS_PATH.relative_to(ROOT).as_posix()] = _write_csv(
        TEST_COMPARISONS_PATH, comparison_df
    )

    diagnostic_rows = build_test_diagnostics(
        predictions,
        contexts_by_scenario,
        meta_by_scenario,
        test_frames,
        test_summary,
    )
    diagnostic_counts: dict[str, int] = {}
    for filename in DIAGNOSTIC_FILENAMES:
        df = pd.DataFrame(diagnostic_rows[filename])
        path = REPORTS_DIR / filename
        output_hashes[path.relative_to(ROOT).as_posix()] = _write_csv(path, df)
        diagnostic_counts[filename] = int(len(df))

    validation_outputs = build_validation_vs_test_outputs(
        metric_rows, diagnostic_rows
    )
    validation_output_paths = {
        "phase_f2_test_vs_validation_metrics.csv": validation_outputs["metrics"],
        "phase_f2_test_vs_validation_ranking.csv": validation_outputs["ranking"],
        "phase_f2_test_vs_validation_per_ward.csv": validation_outputs["per_ward"],
        "phase_f2_test_vs_validation_slices.csv": validation_outputs["slices"],
    }
    validation_output_counts: dict[str, int] = {}
    for filename, df in validation_output_paths.items():
        path = REPORTS_DIR / filename
        output_hashes[path.relative_to(ROOT).as_posix()] = _write_csv(path, df)
        validation_output_counts[filename] = int(len(df))

    sha256sums_path = TEST_PREDICTIONS_DIR / "SHA256SUMS"
    sha256sums_lines = [
        f"{manifest_entries[name]['sha256']}  {name}"
        for name in sorted(manifest_entries)
    ]
    sha256sums_path.write_text(
        "\n".join(sha256sums_lines) + "\n", encoding="utf-8"
    )
    sha256sums_sha = sha256_file(sha256sums_path)

    verification_after = verify_frozen_inputs(configs, schema, validation_manifest)
    if verification_before["verified_hashes"] != verification_after["verified_hashes"]:
        raise AssertionError("Protected artifact hashes changed during test evaluation")
    validation_pred_dir_after = sorted(
        p.name for p in VALIDATION_PREDICTIONS_DIR.iterdir() if p.is_file()
    )
    if validation_pred_dir_before != validation_pred_dir_after:
        raise AssertionError("Validation prediction directory contents changed")

    frozen_mapping: list[dict[str, Any]] = []
    for scenario in SCENARIOS:
        for experiment in ALL_EXPERIMENTS:
            for family in MODEL_FAMILIES:
                meta = meta_by_scenario[scenario][(experiment, family)]
                entry = manifest_entries[
                    f"test_{experiment}_{scenario}_{family}.csv.gz"
                ]
                frozen_mapping.append(
                    {
                        "scenario": scenario,
                        "experiment": experiment,
                        "model_family": family,
                        "config_type": "selected",
                        "configuration_id": meta["configuration_id"],
                        "selected_params": meta["selected_params"],
                        "feature_count": meta["feature_count"],
                        "artifact_path": meta["artifact_path"],
                        "artifact_sha256": meta["artifact_sha256"],
                        "selection_source": meta["selection_source"],
                        "source_note": meta["source_note"],
                        "prediction_file": entry["file"],
                        "prediction_sha256": entry["sha256"],
                        "n_raw_predictions_clipped": meta[
                            "n_raw_predictions_clipped"
                        ],
                        "rows": entry["rows"],
                    }
                )

    finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = {
        "phase": "F2.3b final test evaluation",
        "created_at_utc": finished_at,
        "started_at_utc": started_at,
        "runtime_seconds": round(time.time() - t0, 3),
        "branch": _git_value(["rev-parse", "--abbrev-ref", "HEAD"]),
        "head_commit": _git_value(["rev-parse", "HEAD"]),
        "authorized_one_time_final_test_evaluation": True,
        "test_data_accessed": True,
        "test_targets_loaded": True,
        "test_features_loaded": True,
        "test_predictions_generated": True,
        "test_metrics_computed": True,
        "frozen_configs_used_without_refit_tuning_or_reselection": True,
        "frozen_selected_config_sha256": sha256_file(SELECTED_CONFIGS_PATH),
        "feature_schema_sha256": sha256_file(FEATURE_SCHEMA_PATH),
        "protected_artifact_verification": {
            "verified_file_count_before": verification_before["verified_file_count"],
            "verified_file_count_after": verification_after["verified_file_count"],
            "validation_prediction_files_verified": verification_before[
                "validation_prediction_files_verified"
            ],
            "all_protected_hashes_match": bool(
                verification_before["all_hashes_match"]
                and verification_after["all_hashes_match"]
                and verification_before["verified_hashes"]
                == verification_after["verified_hashes"]
            ),
            "protected_hashes_unchanged_after": True,
            "validation_prediction_directory_unchanged": True,
            "verified_hashes": verification_before["verified_hashes"],
        },
        "test_dataset_validation": test_summary,
        "test_prediction_configuration_mapping": frozen_mapping,
        "metrics_reproduction_checks": repro_checks,
        "test_predictions_directory": TEST_PREDICTIONS_DIR.relative_to(ROOT).as_posix(),
        "prediction_file_count": len(manifest_entries),
        "prediction_file_naming_and_sort": (
            "Deterministic CSV gzip files named test_<experiment>_<scenario>_"
            "<model_family>.csv.gz, sorted by (date, ward_no); gzip mtime=0, "
            "empty embedded filename; columns " + ", ".join(PREDICTION_COLUMNS)
        ),
        "prediction_files": manifest_entries,
        "sha256sums_file": sha256sums_path.relative_to(ROOT).as_posix(),
        "sha256sums_file_sha256": sha256sums_sha,
        "metrics_file": TEST_METRICS_PATH.relative_to(ROOT).as_posix(),
        "comparisons_file": TEST_COMPARISONS_PATH.relative_to(ROOT).as_posix(),
        "output_files": output_hashes,
        "counts": {
            "test_prediction_files": len(manifest_entries),
            "metric_rows": int(len(metrics_df)),
            "comparison_rows": int(len(comparison_df)),
            "diagnostic_rows": diagnostic_counts,
            "validation_vs_test_output_rows": validation_output_counts,
            "experiment_scenario_family_combinations": 16,
        },
        "report_manifest_copy": TEST_MANIFEST_REPORT_PATH.relative_to(ROOT).as_posix(),
        "zero_city_day_investigation": test_summary[
            "zero_city_day_investigation"
        ],
        "scientific_caveats": [
            "OSM features come from a 2026 snapshot and are static over time.",
            "Weather features come from a single representative weather series; C/D use historical lagged weather features, not future weather forecasts.",
            "Wards 3 and 65 are provisional aliases; alias_applied and alias_withheld are evaluated and reported separately and never substituted.",
            "Evaluation uses one Bengaluru test period (2025-01-01..2025-06-19) only.",
            "Results are descriptive predictive associations, not causal effects or statistical significance claims.",
            "Frozen configurations were not revised or reselected based on 2025 test results.",
        ],
        "notes": [
            "All 2025 test data were accessed only for this authorized final evaluation.",
            "All 2025 test data-integrity preconditions were validated before generating predictions or results.",
            "Experiment A reuses frozen F1 model artifacts and reproduces saved F1 test predictions and metrics; B/C/D reuse 12 frozen F2.3a selected artifacts.",
            "Frozen predict_nonnegative was used for every model; numbers of raw negative predictions clipped to zero are recorded.",
            "Primary metrics include all 170 test dates; no test-date exclusion was applied.",
            "No prior artifact was modified; verification uses hashes recorded by F2.3a plus prior report hashes.",
        ],
    }
    manifest_path = TEST_PREDICTIONS_DIR / "manifest.json"
    _write_json(manifest_path, manifest)
    TEST_MANIFEST_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_MANIFEST_REPORT_PATH.write_bytes(manifest_path.read_bytes())
    if manifest_path.read_bytes() != TEST_MANIFEST_REPORT_PATH.read_bytes():
        raise AssertionError("Test manifests differ")

    return {
        "manifest": manifest_path.relative_to(ROOT).as_posix(),
        "report_manifest": TEST_MANIFEST_REPORT_PATH.relative_to(ROOT).as_posix(),
        "prediction_file_count": len(manifest_entries),
        "metric_rows": int(len(metrics_df)),
        "comparison_rows": int(len(comparison_df)),
        "diagnostic_rows": diagnostic_counts,
        "validation_vs_test_rows": validation_output_counts,
        "protected_hashes_unchanged": True,
        "sha256sums_sha256": sha256sums_sha,
        "runtime_seconds": manifest["runtime_seconds"],
        "test_summary": {
            s: {
                "rows": test_summary[s]["rows"],
                "dates": test_summary[s]["dates"],
                "wards": test_summary[s]["wards"],
                "actual_sum": test_summary[s]["actual_sum"],
                "zero_city_days": test_summary[s]["zero_city_days"],
                "high_demand_ge_10": test_summary[s][
                    "high_demand_ge_10_ward_days"
                ],
                "train_p95": test_summary[s]["train_city_day_p95_threshold"],
            }
            for s in SCENARIOS
        },
    }


if __name__ == "__main__":
    result = run_evaluation()
    print(json.dumps(result, indent=2, default=str))





