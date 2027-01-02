"""Phase F2.3b final 2025 test-evaluation integrity and reproduction tests.

These tests validate the already-produced authorized test outputs against the
saved frozen artifacts. They do not fit, retrain, tune, or reselect any model
and do not rewrite any evaluation artifact.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analyze_f2_selection_corrections import (
    PREDICTION_COLUMNS,
    metric_with_bias,
)
from evaluate_f2_test import (
    ALL_EXPERIMENTS,
    COMPARISON_CONTEXT_KEYS,
    DIAGNOSTIC_FILENAMES,
    EXPECTED_ALIAS_DIFF_ROWS,
    EXPECTED_ALIAS_DIFF_SUM,
    EXPECTED_ALIAS_WARDS,
    EXPECTED_PRIOR_HASHES,
    EXPECTED_TEST_ROWS,
    EXPECTED_TEST_TARGET_SUMS,
    EXPECTED_WARDS,
    F1_METRICS_PATH,
    SELECTED_CONFIGS_PATH,
    TEST_COMPARISONS,
    TEST_COMPARISONS_PATH,
    TEST_MANIFEST_REPORT_PATH,
    TEST_METRICS_PATH,
    TEST_PREDICTIONS_DIR,
    TEST_VS_VALIDATION_METRICS_PATH,
    TEST_VS_VALIDATION_PER_WARD_PATH,
    TEST_VS_VALIDATION_RANKING_PATH,
    TEST_VS_VALIDATION_SLICES_PATH,
    VALIDATION_MANIFEST_PATH,
    VALIDATION_METRICS_PATH,
    VALIDATION_PER_WARD_PATH,
    VALIDATION_PREDICTIONS_DIR,
    VALIDATION_DEMAND_SLICES_PATH,
    VALIDATION_CITY_SLICES_PATH,
    validate_alias_target_differences,
    validate_test_dataframe,
    verify_frozen_inputs,
)
from forecasting_utils import FEATURE_COLUMNS, ROOT, SCENARIOS
from train_f2_selection import (
    EXPERIMENTS,
    FEATURE_SCHEMA_PATH,
    MODEL_FAMILIES,
    REPORTS_DIR,
    sha256_file,
)

REPORT_PATH = REPORTS_DIR / "phase_f2_test_evaluation_report.md"
PRED_DIR = TEST_PREDICTIONS_DIR
VAL_DIR = VALIDATION_PREDICTIONS_DIR
METRIC_COLS = (
    "MAE",
    "RMSE",
    "WAPE",
    "poisson_deviance",
    "bias_mean",
    "bias_total",
    "bias_pct",
)
EXPECTED_COMBOS = [
    (scenario, experiment, family)
    for scenario in SCENARIOS
    for experiment in ALL_EXPERIMENTS
    for family in MODEL_FAMILIES
]
LEVEL_SIZES = {
    "ward_day": 33660,
    "city_day": 170,
    "city_month": 6,
    "ward_month": 1188,
}
SLICE_COUNTS = {
    "alias_applied": {
        "zero_actual": 5997,
        "positive_actual": 27663,
        "high_demand_ge_10": 3210,
        "lower_demand_lt_10": 30450,
    },
    "alias_withheld": {
        "zero_actual": 6310,
        "positive_actual": 27350,
        "high_demand_ge_10": 3093,
        "lower_demand_lt_10": 30567,
    },
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def manifest() -> dict:
    return json.loads((PRED_DIR / "manifest.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def validation_manifest() -> dict:
    return json.loads(VALIDATION_MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def configs() -> dict:
    return json.loads(SELECTED_CONFIGS_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def schema() -> dict:
    return json.loads(FEATURE_SCHEMA_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def test_metrics() -> pd.DataFrame:
    return pd.read_csv(TEST_METRICS_PATH)


@pytest.fixture(scope="session")
def comparisons() -> pd.DataFrame:
    return pd.read_csv(TEST_COMPARISONS_PATH)


@pytest.fixture(scope="session")
def predictions(manifest: dict) -> dict[tuple[str, str, str], pd.DataFrame]:
    loaded: dict[tuple[str, str, str], pd.DataFrame] = {}
    for entry in manifest["test_prediction_configuration_mapping"]:
        key = (entry["scenario"], entry["experiment"], entry["model_family"])
        loaded[key] = pd.read_csv(ROOT / entry["prediction_file"])
    assert len(loaded) == 16
    return loaded


def _sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _close(a: float, b: float, atol: float = 1e-9) -> bool:
    return bool(np.isclose(a, b, rtol=0, atol=atol, equal_nan=True))


def _valid_synthetic_test_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"],
            "ward_no": [1, 2, 1, 2],
            "target": [0.0, 1.0, 2.0, 3.0],
            "split": ["test", "test", "test", "test"],
            "f1": [0.1, 0.2, 0.3, 0.4],
        }
    )


# ---------------------------------------------------------------------------
# Precondition helpers: validation failure modes
# ---------------------------------------------------------------------------
def test_test_dataframe_validation_accepts_valid_panel_and_rejects_drift():
    kwargs = dict(
        scenario="alias_applied",
        experiment="A",
        feature_columns=["f1"],
        expected_rows=4,
        expected_start="2025-01-01",
        expected_end="2025-01-02",
        expected_dates=2,
        expected_wards=2,
    )
    base = _valid_synthetic_test_frame()
    out = validate_test_dataframe(base, **kwargs)
    assert len(out) == 4
    assert list(out.columns) == ["date", "ward_no", "target", "split", "f1"]
    assert out["ward_no"].tolist() == [1, 2, 1, 2]
    assert out["target"].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert out["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2025-01-01",
        "2025-01-01",
        "2025-01-02",
        "2025-01-02",
    ]

    cases = []

    missing_col = base.drop(columns=["f1"])
    cases.append((missing_col, kwargs, "unexpected columns"))

    extra_col = base.assign(extra=1.0)
    cases.append((extra_col, kwargs, "unexpected columns"))

    wrong_split = base.copy()
    wrong_split.loc[0, "split"] = "validation"
    cases.append((wrong_split, kwargs, "split labels disagree"))

    unknown_split = base.copy()
    unknown_split.loc[0, "split"] = "holdout"
    cases.append((unknown_split, kwargs, "unknown split label"))

    outside_test = base.copy()
    outside_test.loc[0, "date"] = "2025-06-20"
    cases.append((outside_test, kwargs, "dates outside defined splits"))

    duplicate = pd.concat([base, base.iloc[[0]]], ignore_index=True)
    dup_kwargs = {**kwargs, "expected_rows": 5}
    cases.append((duplicate, dup_kwargs, "duplicate"))

    incomplete_panel = base.iloc[[0, 1, 2]].copy()
    panel_kwargs = {**kwargs, "expected_rows": 3}
    cases.append((incomplete_panel, panel_kwargs, "incomplete date panel"))

    missing_ward = base.copy()
    missing_ward.loc[1, "ward_no"] = 3
    cases.append((missing_ward, kwargs, "expected wards"))

    wrong_bounds = base.copy()
    around_bounds = {**kwargs, "expected_end": "2025-01-03"}
    cases.append((wrong_bounds, around_bounds, "test bounds"))

    wrong_row_count = base.iloc[:3].copy()
    around_rows = {**kwargs, "expected_rows": 4}
    cases.append((wrong_row_count, around_rows, "test rows 3 != 4"))

    negative_target = base.copy()
    negative_target.loc[0, "target"] = -1.0
    cases.append((negative_target, kwargs, "negative test target"))

    fractional_target = base.copy()
    fractional_target.loc[0, "target"] = 1.5
    cases.append((fractional_target, kwargs, "non-integer"))

    nan_target = base.copy()
    nan_target.loc[0, "target"] = np.nan
    cases.append((nan_target, kwargs, "missing/non-finite test target"))

    nan_feature = base.copy()
    nan_feature.loc[0, "f1"] = np.nan
    cases.append((nan_feature, kwargs, "missing/non-finite test features"))

    inf_feature = base.copy()
    inf_feature.loc[0, "f1"] = np.inf
    cases.append((inf_feature, kwargs, "missing/non-finite test features"))

    for frame, call_kwargs, match in cases:
        with pytest.raises(AssertionError, match=match):
            validate_test_dataframe(frame, **call_kwargs)


def test_alias_target_difference_validation_and_failure_modes():
    applied = pd.DataFrame(
        {"date": ["2025-01-01", "2025-01-01"], "ward_no": [3, 4], "target": [2.0, 3.0]}
    )
    withheld = pd.DataFrame(
        {"date": ["2025-01-01", "2025-01-01"], "ward_no": [3, 4], "target": [0.0, 3.0]}
    )
    stats = validate_alias_target_differences(
        applied,
        withheld,
        expected_diff_rows=1,
        expected_diff_sum=2.0,
        expected_sums={"alias_applied": 5.0, "alias_withheld": 3.0},
    )
    assert stats["rows"] == 2
    assert stats["alias_wards"] == [3, 65]
    assert stats["diff_rows"] == 1
    assert stats["diff_sum"] == 2.0
    assert stats["diff_wards"] == [3]
    assert stats["applied_alias_ward_sum"] == 2.0
    assert stats["withheld_alias_ward_sum"] == 0.0
    assert stats["applied_total"] == 5.0
    assert stats["withheld_total"] == 3.0
    assert stats["other_wards_identical"] is True
    assert stats["applied_ge_withheld_all_rows"] is True

    def call(a: list[float], w: list[float], **overrides):
        defaults = dict(
            expected_diff_rows=1,
            expected_diff_sum=math.fsum(a) - math.fsum(w),
            expected_sums={"alias_applied": math.fsum(a), "alias_withheld": math.fsum(w)},
        )
        defaults.update(overrides)
        aa = applied.assign(target=a)
        ww = withheld.assign(target=w)
        return validate_alias_target_differences(aa, ww, **defaults)

    with pytest.raises(AssertionError, match="exceeds"):
        call([0.0, 0.0], [1.0, 0.0])

    with pytest.raises(AssertionError, match="outside alias wards"):
        call([0.0, 2.0], [0.0, 0.0], expected_diff_rows=1, expected_diff_sum=2.0)

    with pytest.raises(AssertionError, match="not all zero"):
        call([2.0, 0.0], [1.0, 0.0], expected_diff_rows=1, expected_diff_sum=1.0)

    with pytest.raises(AssertionError, match="difference rows"):
        call([1.0, 1.0], [0.0, 0.0], expected_diff_rows=1, expected_diff_sum=2.0)

    with pytest.raises(AssertionError, match="difference sum"):
        call([2.0, 0.0], [0.0, 0.0], expected_diff_rows=1, expected_diff_sum=3.0)

    with pytest.raises(AssertionError, match="target sum"):
        call([2.0, 0.0], [0.0, 0.0], expected_diff_rows=1, expected_diff_sum=2.0,
             expected_sums={"alias_applied": 9.0, "alias_withheld": 0.0})


# ---------------------------------------------------------------------------
# Frozen inputs, outputs, and deterministic prediction files
# ---------------------------------------------------------------------------
def test_frozen_inputs_and_protected_artifacts_remain_unchanged(
    manifest: dict,
    validation_manifest: dict,
    configs: dict,
    schema: dict,
):
    verification = verify_frozen_inputs(configs, schema, validation_manifest)
    assert verification["all_hashes_match"] is True
    assert verification["validation_prediction_files_verified"] == 15
    assert verification["verified_file_count"] == manifest[
        "protected_artifact_verification"
    ]["verified_file_count_before"]
    assert verification["verified_file_count"] == 65
    assert verification["verified_hashes"] == manifest[
        "protected_artifact_verification"
    ]["verified_hashes"]

    # Every recorded protected hash still matches bytes on disk now.
    protected = manifest["protected_artifact_verification"]["verified_hashes"]
    assert len(protected) == 65
    for rel_path, expected_hash in protected.items():
        assert sha256_file(ROOT / rel_path) == expected_hash, rel_path

    assert sha256_file(SELECTED_CONFIGS_PATH) == manifest[
        "frozen_selected_config_sha256"
    ]
    assert sha256_file(FEATURE_SCHEMA_PATH) == manifest["feature_schema_sha256"]
    assert list(configs["split_bounds"]["test"]) == ["2025-01-01", "2025-06-19"]
    assert list(FEATURE_COLUMNS) == list(
        configs["experiments"]["A"]["feature_columns"]
    )

    # Mapping matches the frozen selected configurations and saved artifacts.
    mapping = manifest["test_prediction_configuration_mapping"]
    assert len(mapping) == 16
    assert {
        (r["scenario"], r["experiment"], r["model_family"]) for r in mapping
    } == set(EXPECTED_COMBOS)
    by_combo = {
        (r["scenario"], r["experiment"], r["model_family"]): r for r in mapping
    }
    for scenario, experiment, family in EXPECTED_COMBOS:
        entry = by_combo[(scenario, experiment, family)]
        rec = configs["experiments"][experiment]["scenarios"][scenario][family]
        if experiment == "A":
            artifact_path = rec["f1_model_config_artifact"]
            artifact_sha = rec["artifact_sha256"]
            assert entry["selection_source"] == "saved_f1_artifact_test_reference"
            assert entry["config_type"] == "selected"
        else:
            artifact_path = rec["artifact"]["path"]
            artifact_sha = rec["artifact"]["sha256"]
            assert entry["selection_source"] == "frozen_f2_3a_selected_config"
            assert entry["config_type"] == "selected"
        assert entry["configuration_id"] == rec["selected_candidate_id"]
        assert entry["artifact_path"] == artifact_path
        assert entry["artifact_sha256"] == artifact_sha
        assert entry["selected_params"] == rec["selected_params"]
        assert sha256_file(ROOT / artifact_path) == artifact_sha
        assert entry["feature_count"] == len(rec["feature_columns"])
        assert entry["feature_count"] == {
            "A": 11, "B": 44, "C": 20, "D": 53
        }[experiment]
        assert entry["rows"] == EXPECTED_TEST_ROWS
        assert entry["n_raw_predictions_clipped"] == 0

    assert manifest["authorized_one_time_final_test_evaluation"] is True
    assert manifest["test_data_accessed"] is True
    assert manifest["test_targets_loaded"] is True
    assert manifest["test_features_loaded"] is True
    assert manifest["test_predictions_generated"] is True
    assert manifest["test_metrics_computed"] is True
    assert manifest["frozen_configs_used_without_refit_tuning_or_reselection"] is True
    pv = manifest["protected_artifact_verification"]
    assert pv["all_protected_hashes_match"] is True
    assert pv["protected_hashes_unchanged_after"] is True
    assert pv["validation_prediction_directory_unchanged"] is True
    assert pv["verified_file_count_before"] == pv["verified_file_count_after"]


def test_test_prediction_files_manifest_sha256sums_and_determinism(
    manifest: dict,
    predictions: dict[tuple[str, str, str], pd.DataFrame],
):
    assert (PRED_DIR / "manifest.json").is_file()
    assert TEST_MANIFEST_REPORT_PATH.is_file()
    assert (PRED_DIR / "manifest.json").read_bytes() == TEST_MANIFEST_REPORT_PATH.read_bytes()

    expected_names = {
        f"test_{experiment}_{scenario}_{family}.csv.gz"
        for scenario, experiment, family in EXPECTED_COMBOS
    }
    files_in_dir = {p.name for p in PRED_DIR.iterdir() if p.is_file()}
    assert files_in_dir == expected_names | {"manifest.json", "SHA256SUMS"}
    assert {p.name for p in PRED_DIR.glob("*.csv.gz")} == expected_names

    entries = manifest["prediction_files"]
    assert set(entries) == expected_names
    assert manifest["prediction_file_count"] == 16

    sums_path = PRED_DIR / "SHA256SUMS"
    lines = sums_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 16
    assert [line.split("  ", 1)[1] for line in lines] == sorted(expected_names)
    sums_map = {line.split("  ", 1)[1]: line.split("  ", 1)[0] for line in lines}
    assert manifest["sha256sums_file"] == "models/f2/selection/test_predictions/SHA256SUMS"
    assert manifest["sha256sums_file_sha256"] == sha256_file(sums_path)

    mapping_by_file = {
        Path(r["prediction_file"]).name: r
        for r in manifest["test_prediction_configuration_mapping"]
    }
    base_actuals: dict[str, pd.DataFrame] = {}
    for name in sorted(expected_names):
        path = PRED_DIR / name
        entry = entries[name]
        config_entry = mapping_by_file[name]
        assert sha256_file(path) == entry["sha256"]
        assert sums_map[name] == entry["sha256"]
        assert entry["file"] == path.relative_to(ROOT).as_posix()
        assert entry["rows"] == EXPECTED_TEST_ROWS
        assert entry["columns"] == list(PREDICTION_COLUMNS)
        assert entry["unique_date_ward_keys"] is True
        assert entry["sorted_by_date_then_ward"] is True
        assert entry["only_2025_test_dates"] is True
        assert entry["prediction_finite"] is True
        assert entry["prediction_nonnegative"] is True
        assert entry["n_raw_predictions_clipped"] == 0
        assert entry["configuration_id"] == config_entry["configuration_id"]
        assert entry["artifact_path"] == config_entry["artifact_path"]
        assert entry["artifact_sha256"] == config_entry["artifact_sha256"]

        df = predictions[
            (entry["scenario"], entry["experiment"], entry["model_family"])
        ]
        assert list(df.columns) == list(PREDICTION_COLUMNS)
        assert len(df) == EXPECTED_TEST_ROWS
        assert not df.duplicated(["date", "ward_no"]).any()
        assert df["date"].nunique() == 170
        assert df["ward_no"].nunique() == EXPECTED_WARDS
        assert df["date"].min() == "2025-01-01"
        assert df["date"].max() == "2025-06-19"
        assert df["date"].between("2025-01-01", "2025-06-19").all()
        assert list(zip(df["date"], df["ward_no"])) == sorted(
            zip(df["date"], df["ward_no"])
        )
        assert set(df["alias_scenario"]) == {entry["scenario"]}
        assert set(df["experiment"]) == {entry["experiment"]}
        assert set(df["model_family"]) == {entry["model_family"]}
        assert set(df["config_type"]) == {"selected"}
        assert set(df["configuration_id"]) == {entry["configuration_id"]}

        actual = df["actual"].to_numpy(float)
        pred = df["prediction"].to_numpy(float)
        assert np.isfinite(actual).all() and (actual >= 0).all()
        assert np.allclose(actual, np.round(actual))
        assert np.isfinite(pred).all() and (pred >= 0).all()
        expected_total = EXPECTED_TEST_TARGET_SUMS[entry["scenario"]]
        assert float(df["actual"].sum()) == expected_total
        assert entry["actual_sum"] == expected_total
        assert math.isclose(float(df["prediction"].sum()), entry["prediction_sum"], abs_tol=1e-8)
        assert float(df["prediction"].min()) == entry["prediction_min"]
        assert float(df["prediction"].max()) == entry["prediction_max"]
        assert int((pred == 0).sum()) == entry["prediction_zero_count"]

        if entry["scenario"] not in base_actuals:
            base_actuals[entry["scenario"]] = df[["date", "ward_no", "actual"]].copy()
        else:
            pd.testing.assert_frame_equal(
                base_actuals[entry["scenario"]],
                df[["date", "ward_no", "actual"]],
                check_dtype=False,
            )

        # Deterministic gzip header: mtime=0 and empty embedded filename.
        raw = path.read_bytes()
        assert raw[:2] == b"\x1f\x8b"
        assert raw[3] & 0x08 == 0
        assert int.from_bytes(raw[4:8], "little") == 0

        # Re-serialize exactly from the saved table; hash must match the file.
        buf = io.BytesIO()
        with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0) as gz:
            df.to_csv(gz, index=False, lineterminator="\n")
        assert _sha_bytes(buf.getvalue()) == entry["sha256"]

    # Alias scenarios differ only on alias wards 3 and 65, as targets.
    applied = base_actuals["alias_applied"]
    withheld = base_actuals["alias_withheld"]
    merged = applied.merge(
        withheld, on=["date", "ward_no"], suffixes=("_applied", "_withheld"), validate="1:1"
    )
    diff = merged["actual_applied"] - merged["actual_withheld"]
    assert (diff >= 0).all()
    assert int((diff != 0).sum()) == EXPECTED_ALIAS_DIFF_ROWS
    assert float(diff.sum()) == EXPECTED_ALIAS_DIFF_SUM
    assert set(merged.loc[diff != 0, "ward_no"].astype(int)) == set(EXPECTED_ALIAS_WARDS)
    assert (merged.loc[merged["ward_no"].isin(EXPECTED_ALIAS_WARDS), "actual_withheld"] == 0).all()


def test_experiment_a_reproduces_saved_f1_test_predictions_and_metrics(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    test_metrics: pd.DataFrame,
):
    f1_metrics = pd.read_csv(F1_METRICS_PATH)
    for scenario in SCENARIOS:
        fp = pd.read_csv(
            ROOT
            / "models"
            / "baseline"
            / f"predictions_{scenario}.csv.gz",
            usecols=["date", "ward_no", "split", "model", "actual", "prediction"],
        )
        test_fp = fp[fp["split"].eq("test")].copy()
        assert len(test_fp) == 6 * EXPECTED_TEST_ROWS
        for family in MODEL_FAMILIES:
            fam_fp = test_fp[test_fp["model"].eq(family)][
                ["date", "ward_no", "actual", "prediction"]
            ].sort_values(["date", "ward_no"]).reset_index(drop=True)
            saved = predictions[(scenario, "A", family)]
            pd.testing.assert_frame_equal(
                fam_fp,
                saved[["date", "ward_no", "actual", "prediction"]],
                check_dtype=False,
                atol=1e-10,
                rtol=0,
            )
            fm = f1_metrics[
                f1_metrics["scenario"].eq(scenario)
                & f1_metrics["split"].eq("test")
                & f1_metrics["model"].eq(family)
            ]
            for level in ("ward_day", "city_day", "city_month", "ward_month"):
                frow = fm[fm["level"].eq(level)]
                trow = test_metrics[
                    test_metrics["scenario"].eq(scenario)
                    & test_metrics["experiment"].eq("A")
                    & test_metrics["model_family"].eq(family)
                    & test_metrics["test_level"].eq(level)
                ]
                assert len(frow) == 1 and len(trow) == 1
                frow = frow.iloc[0]
                trow = trow.iloc[0]
                for col in (
                    "n_units", "actual_sum", "pred_sum", "mean_actual",
                    "mean_prediction", "MAE", "RMSE", "WAPE",
                    "poisson_deviance", "bias_mean",
                ):
                    assert math.isclose(
                        float(frow[col]), float(trow[col]), rel_tol=0, abs_tol=1e-8
                    ), (scenario, family, level, col)

    # The script's recorded reproduction checks are within numerical tolerance.
    repro = json.loads((PRED_DIR / "manifest.json").read_text())["metrics_reproduction_checks"]
    assert 0.0 <= repro["f1_saved_test_predictions_max_abs_diff"] <= 1e-10
    assert repro["f1_saved_test_actual_max_abs_diff"] == 0.0
    assert 0.0 <= repro["f1_saved_test_metrics_max_abs_diff"] <= 1e-8


# ---------------------------------------------------------------------------
# Metrics reproduction
# ---------------------------------------------------------------------------
def test_saved_predictions_reproduce_all_metrics_levels(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    manifest: dict,
    test_metrics: pd.DataFrame,
):
    assert len(test_metrics) == 16 * 4
    assert not test_metrics.duplicated(
        ["scenario", "experiment", "model_family", "test_level"]
    ).any()
    assert set(test_metrics["experiment"]) == set(ALL_EXPERIMENTS)
    assert set(test_metrics["model_family"]) == set(MODEL_FAMILIES)
    assert set(test_metrics["test_level"]) == set(LEVEL_SIZES)
    assert (test_metrics["n_raw_predictions_clipped"] == 0).all()
    assert (test_metrics["split"] == "test").all()
    assert (test_metrics["test_start"] == "2025-01-01").all()
    assert (test_metrics["test_end"] == "2025-06-19").all()

    metrics_lookup = test_metrics.set_index(
        ["scenario", "experiment", "model_family", "test_level"]
    )
    mapping = {
        (r["scenario"], r["experiment"], r["model_family"]): r
        for r in manifest["test_prediction_configuration_mapping"]
    }

    for scenario, experiment, family in EXPECTED_COMBOS:
        df = predictions[(scenario, experiment, family)]
        df = df.assign(month=df["date"].str.slice(0, 7))
        units = {
            "ward_day": df[["actual", "prediction"]],
            "city_day": df.groupby("date", sort=True)[["actual", "prediction"]].sum(),
            "city_month": df.groupby("month", sort=True)[["actual", "prediction"]].sum(),
            "ward_month": df.groupby(["ward_no", "month"], sort=True)[
                ["actual", "prediction"]
            ].sum(),
        }
        expected_actual = EXPECTED_TEST_TARGET_SUMS[scenario]
        for level, unit in units.items():
            row = metrics_lookup.loc[(scenario, experiment, family, level)]
            expected = metric_with_bias(
                unit["actual"].to_numpy(float), unit["prediction"].to_numpy(float)
            )
            assert int(row["n_units"]) == LEVEL_SIZES[level]
            assert len(unit) == LEVEL_SIZES[level]
            assert float(unit["actual"].sum()) == expected_actual
            assert float(unit["prediction"].sum()) == pytest.approx(
                row["pred_sum"], abs=1e-8
            )
            for col in (
                "n_units", "actual_sum", "pred_sum", "mean_actual",
                "mean_prediction", "MAE", "RMSE", "WAPE",
                "poisson_deviance", "bias_mean", "bias_total", "bias_pct",
            ):
                saved = float(row[col])
                computed = float(expected[col])
                assert math.isclose(saved, computed, rel_tol=0, abs_tol=1e-9), (
                    scenario, experiment, family, level, col, saved, computed
                )
            entry = mapping[(scenario, experiment, family)]
            assert row["selection_source"] == entry["selection_source"]
            assert row["selected_candidate_id"] == entry["configuration_id"]
            assert row["artifact_path"] == entry["artifact_path"]
            assert row["artifact_sha256"] == entry["artifact_sha256"]
            assert row["prediction_file"] == entry["prediction_file"]

        # Same actual totals across models for a scenario/level.
        for level in LEVEL_SIZES:
            sub = test_metrics[
                test_metrics["scenario"].eq(scenario)
                & test_metrics["test_level"].eq(level)
            ]
            assert sub["actual_sum"].nunique() == 1
            assert float(sub["actual_sum"].iloc[0]) == expected_actual


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------
def test_six_comparisons_are_complete_and_arithmetically_correct(
    comparisons: pd.DataFrame,
    test_metrics: pd.DataFrame,
):
    assert len(comparisons) == 6 * 2 * 2 * 12
    assert set(comparisons["comparison"]) == {c[0] for c in TEST_COMPARISONS}
    assert set(comparisons["scenario"]) == set(SCENARIOS)
    assert set(comparisons["model_family"]) == set(MODEL_FAMILIES)
    assert set(comparisons["metric_context"]) == {
        key.replace("|", "_") for key in COMPARISON_CONTEXT_KEYS
    }
    assert (comparisons["n_scenario_model_cells"] == 4).all()
    assert (comparisons["delta_definition"] == "experiment_2 - experiment_1").all()
    assert (comparisons["config_type"] == "selected").all()
    assert not comparisons.duplicated(
        ["comparison", "scenario", "model_family", "metric_context"]
    ).any()

    comp_def = {c[0]: c for c in TEST_COMPARISONS}
    metric_lookup = test_metrics.set_index(
        ["scenario", "experiment", "model_family", "test_level"]
    )
    primary_contexts = {
        "ward_day_all": "ward_day",
        "city_day_all": "city_day",
        "city_month_all": "city_month",
        "ward_month_all": "ward_month",
    }

    error_metrics = ("MAE", "RMSE", "WAPE", "poisson_deviance")
    for _, row in comparisons.iterrows():
        comparison = row["comparison"]
        _, exp1, exp2, _ = comp_def[comparison]
        assert row["experiment_1"] == exp1 and row["experiment_2"] == exp2
        assert row["scenario"] in SCENARIOS
        assert row["model_family"] in MODEL_FAMILIES
        n1, n2 = int(row["n_units_1"]), int(row["n_units_2"])
        a1, a2 = float(row["actual_sum_1"]), float(row["actual_sum_2"])
        assert n1 == n2
        assert math.isclose(a1, a2, rel_tol=0, abs_tol=1e-9)
        for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean", "bias_total", "bias_pct"):
            delta = float(row[f"{metric}_2"]) - float(row[f"{metric}_1"])
            assert _close(float(row[f"delta_{metric}"]), delta), (
                comparison, row["scenario"], row["model_family"], row["metric_context"], metric
            )
        for metric in error_metrics:
            base = float(row[f"{metric}_1"])
            delta = float(row[f"delta_{metric}"])
            relative = float(row[f"relative_delta_{metric}_pct"])
            if np.isfinite(base) and base != 0 and np.isfinite(delta):
                assert math.isclose(relative, 100.0 * delta / base, rel_tol=0, abs_tol=1e-9)
            else:
                assert np.isnan(relative)
        expected_bias_pct_of_actual = (
            100.0 * float(row["delta_bias_total"]) / a2 if a2 != 0 else np.nan
        )
        assert _close(
            float(row["delta_bias_total_pct_of_actual"]), expected_bias_pct_of_actual
        )

        directions = {
            "MAE": "improved",
            "RMSE": "improved",
            "WAPE": "improved",
            "poisson_deviance": "improved",
        }
        signs = {}
        for metric in error_metrics:
            delta = float(row[f"delta_{metric}"])
            expected_dir = (
                "indeterminate" if not np.isfinite(delta)
                else "improved" if delta < 0
                else "degraded" if delta > 0
                else "unchanged"
            )
            # *_improved / *_worsened booleans are defined for error metrics.
            assert bool(row[f"improved_{metric}"]) == bool(np.isfinite(delta) and delta < 0)
            assert bool(row[f"worsened_{metric}"]) == bool(np.isfinite(delta) and delta > 0)
            signs[metric] = expected_dir
        # The four error direction columns are stored for all four error metrics.
        assert row["direction_MAE"] == signs["MAE"]
        assert row["direction_RMSE"] == signs["RMSE"]
        assert row["direction_WAPE"] == signs["WAPE"]
        assert row["direction_poisson_deviance"] == signs["poisson_deviance"]
        bias_delta = float(row["delta_bias_total"])
        assert row["direction_bias_total"] == (
            "indeterminate" if not np.isfinite(bias_delta)
            else "lower" if bias_delta < 0
            else "higher" if bias_delta > 0
            else "unchanged"
        )

        abs1 = abs(float(row["bias_total_1"]))
        abs2 = abs(float(row["bias_total_2"]))
        assert bool(row["absolute_bias_improved"]) == (abs2 < abs1)
        assert bool(row["absolute_bias_worsened"]) == (abs2 > abs1)

        finite = [float(row[f"delta_{m}"]) for m in error_metrics if np.isfinite(row[f"delta_{m}"])]
        if not finite:
            expected_tradeoff = "indeterminate"
        elif all(v < 0 for v in finite):
            expected_tradeoff = "consistent_error_improvement"
        elif all(v > 0 for v in finite):
            expected_tradeoff = "consistent_error_degradation"
        elif all(v == 0 for v in finite):
            expected_tradeoff = "no_change"
        elif any(v < 0 for v in finite) and any(v > 0 for v in finite):
            expected_tradeoff = "mixed_metric_tradeoff"
        else:
            expected_tradeoff = "mixed_or_unchanged"
        assert row["metric_tradeoff_summary"] == expected_tradeoff

        # Primary contexts connect exactly back to the metrics table.
        if row["slice"] == "all":
            level = primary_contexts[row["metric_context"]]
            for exp, suffix in ((exp1, "1"), (exp2, "2")):
                m = metric_lookup.loc[(row["scenario"], exp, row["model_family"], level)]
                assert int(row[f"n_units_{suffix}"]) == int(m["n_units"])
                for metric in ("actual_sum", "pred_sum", "mean_actual", "mean_prediction",
                               "MAE", "RMSE", "WAPE", "poisson_deviance",
                               "bias_mean", "bias_total", "bias_pct"):
                    assert math.isclose(
                        float(row[f"{metric}_{suffix}"]), float(m[metric]),
                        rel_tol=0, abs_tol=1e-9,
                    )

    # Consistency labels across the four scenario x family cells.
    group_cols = ["comparison", "metric_context", "test_level", "slice"]
    for _, idx in comparisons.groupby(group_cols, sort=False).groups.items():
        g = comparisons.loc[idx]
        assert len(g) == 4
        for metric in error_metrics:
            vals = g[f"delta_{metric}"].astype(float).tolist()
            label = (
                "indeterminate" if any(not np.isfinite(v) for v in vals)
                else "no_change" if all(v == 0 for v in vals)
                else "consistent_improvement" if all(v < 0 for v in vals)
                else "consistent_degradation" if all(v > 0 for v in vals)
                else "mixed"
            )
            assert set(g[f"consistency_{metric}_across_scenarios_models"]) == {label}

    def one(comparison, scenario, family, context):
        r = comparisons[
            comparisons["comparison"].eq(comparison)
            & comparisons["scenario"].eq(scenario)
            & comparisons["model_family"].eq(family)
            & comparisons["metric_context"].eq(context)
        ]
        assert len(r) == 1
        return r.iloc[0]

    # Key documented trade-off patterns.
    ab_pois = one("A_vs_B", "alias_applied", "poisson_glm", "ward_day_all")
    assert ab_pois["delta_MAE"] < 0 and ab_pois["delta_poisson_deviance"] > 0
    assert ab_pois["delta_bias_total"] < 0
    assert ab_pois["metric_tradeoff_summary"] == "mixed_metric_tradeoff"
    assert ab_pois["consistency_poisson_deviance_across_scenarios_models"] == "consistent_degradation"
    ab_hgb = one("A_vs_B", "alias_applied", "hgb_poisson", "ward_day_all")
    assert ab_hgb["metric_tradeoff_summary"] == "consistent_error_degradation"
    assert ab_hgb["consistency_poisson_deviance_across_scenarios_models"] == "consistent_degradation"

    ac_pois = one("A_vs_C", "alias_applied", "poisson_glm", "ward_day_all")
    assert abs(ac_pois["delta_MAE"]) < 0.001
    assert ac_pois["delta_poisson_deviance"] < 0
    assert ac_pois["consistency_MAE_across_scenarios_models"] == "consistent_improvement"
    assert ac_pois["consistency_poisson_deviance_across_scenarios_models"] == "mixed"

    cd_pois = one("C_vs_D", "alias_applied", "poisson_glm", "ward_day_all")
    assert cd_pois["delta_MAE"] < 0 and cd_pois["delta_poisson_deviance"] > 0
    assert cd_pois["consistency_poisson_deviance_across_scenarios_models"] == "consistent_degradation"

    bc_pois_city = one("B_vs_C", "alias_applied", "poisson_glm", "city_day_all")
    assert bc_pois_city["delta_MAE"] < 0
    assert bc_pois_city["consistency_MAE_across_scenarios_models"] == "consistent_improvement"
    assert bc_pois_city["consistency_poisson_deviance_across_scenarios_models"] == "consistent_improvement"

    # Zero-actual slices have undefined WAPE/delta WAPE; other errors remain finite.
    zero_rows = comparisons[comparisons["slice"].eq("zero_actual")]
    assert len(zero_rows) > 0
    assert zero_rows["WAPE_1"].isna().all() and zero_rows["WAPE_2"].isna().all()
    assert zero_rows["delta_WAPE"].isna().all()
    assert zero_rows["improved_WAPE"].eq(False).all()
    assert zero_rows["worsened_WAPE"].eq(False).all()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
def test_per_ward_and_worst_diagnostics(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    manifest: dict,
):
    pw = pd.read_csv(REPORTS_DIR / "phase_f2_test_per_ward.csv")
    assert len(pw) == 16 * EXPECTED_WARDS
    assert list(pw.columns[:6]) == [
        "scenario", "experiment", "model_family", "config_type",
        "configuration_id", "ward_no",
    ]
    assert not pw.duplicated(["scenario", "experiment", "model_family", "ward_no"]).any()
    assert (pw["config_type"] == "selected").all()

    for scenario, experiment, family in EXPECTED_COMBOS:
        sub = pw[
            pw["scenario"].eq(scenario)
            & pw["experiment"].eq(experiment)
            & pw["model_family"].eq(family)
        ].sort_values("ward_no")
        assert len(sub) == EXPECTED_WARDS
        assert sub["ward_no"].tolist() == list(range(1, EXPECTED_WARDS + 1))
        assert (sub["n_days"] == 170).all()
        assert (sub["n_units"] == 170).all()
        assert sub["actual_sum"].sum() == EXPECTED_TEST_TARGET_SUMS[scenario]
        assert np.isfinite(sub["MAE"]).all() and (sub["MAE"] >= 0).all()
        assert np.isfinite(sub["bias_total"]).all()

        df = predictions[(scenario, experiment, family)]
        grp = df.groupby("ward_no", sort=True)
        recomputed = pd.DataFrame(
            {
                "actual_sum": grp["actual"].sum(),
                "pred_sum": grp["prediction"].sum(),
                "MAE": grp.apply(
                    lambda g: np.mean(np.abs(g["prediction"] - g["actual"])),
                    include_groups=False,
                ),
                "RMSE": grp.apply(
                    lambda g: np.sqrt(np.mean((g["prediction"] - g["actual"]) ** 2)),
                    include_groups=False,
                ),
                "bias_total": grp.apply(
                    lambda g: np.sum(g["prediction"] - g["actual"]),
                    include_groups=False,
                ),
            }
        ).reset_index()
        check = sub.merge(recomputed, on="ward_no", suffixes=("", "_r"), validate="1:1")
        assert len(check) == EXPECTED_WARDS
        for col in ("actual_sum", "pred_sum", "MAE", "RMSE", "bias_total"):
            assert np.allclose(
                check[col].to_numpy(float), check[f"{col}_r"].to_numpy(float),
                rtol=0, atol=1e-8, equal_nan=True,
            ), (scenario, experiment, family, col)

    # Alias ward target differences and separation.
    app = pw[pw["scenario"].eq("alias_applied")].set_index(
        ["experiment", "model_family", "ward_no"]
    )
    wh = pw[pw["scenario"].eq("alias_withheld")].set_index(
        ["experiment", "model_family", "ward_no"]
    )
    assert (app.loc[(slice(None), slice(None), [3, 65]), "actual_sum"].sum()) == 8 * 2469.0
    assert (wh.loc[(slice(None), slice(None), [3, 65]), "actual_sum"].sum()) == 0.0
    other_a = pw[
        pw["scenario"].eq("alias_applied") & ~pw["ward_no"].isin(EXPECTED_ALIAS_WARDS)
    ].groupby(["experiment", "model_family"])["actual_sum"].sum()
    other_w = pw[
        pw["scenario"].eq("alias_withheld") & ~pw["ward_no"].isin(EXPECTED_ALIAS_WARDS)
    ].groupby(["experiment", "model_family"])["actual_sum"].sum()
    pd.testing.assert_series_equal(other_a, other_w)

    # Alias-ward slice diagnostics.
    alias = pd.read_csv(REPORTS_DIR / "phase_f2_test_alias_ward_slices.csv")
    assert len(alias) == 64
    assert set(alias["ward_group"]) == {
        "ward_3", "ward_65", "alias_wards_3_65", "other_wards"
    }
    group_n = {
        "ward_3": 1, "ward_65": 1, "alias_wards_3_65": 2, "other_wards": 196
    }
    for (scenario, experiment, family), sub in alias.groupby(
        ["scenario", "experiment", "model_family"]
    ):
        assert len(sub) == 4
        for _, row in sub.iterrows():
            assert int(row["n_wards"]) == group_n[row["ward_group"]]
            assert int(row["n_units"]) == 170 * group_n[row["ward_group"]]
            if row["ward_group"] == "other_wards":
                assert float(row["actual_sum"]) == 124503.0
            if row["ward_group"] == "alias_wards_3_65" and scenario == "alias_applied":
                assert float(row["actual_sum"]) == 2469.0
            if row["ward_group"] in ("ward_3", "ward_65", "alias_wards_3_65") and scenario == "alias_withheld":
                assert float(row["actual_sum"]) == 0.0
                assert np.isnan(float(row["WAPE"])) and np.isnan(float(row["bias_pct"]))
            else:
                assert np.isfinite(float(row["WAPE"]))
            assert np.isfinite(float(row["MAE"]))

    # Worst wards top-10 equals per-ward top-10 MAE, and ward 25 is universally worst.
    worst_w = pd.read_csv(REPORTS_DIR / "phase_f2_test_worst_wards.csv")
    assert len(worst_w) == 16 * 10
    for (scenario, experiment, family), sub in worst_w.groupby(
        ["scenario", "experiment", "model_family"]
    ):
        assert sub["worst_rank"].tolist() == list(range(1, 11))
        p = pw[
            pw["scenario"].eq(scenario)
            & pw["experiment"].eq(experiment)
            & pw["model_family"].eq(family)
        ]
        expected = p.sort_values(["MAE", "ward_no"], ascending=[False, True]).head(10)
        assert sub["ward_no"].tolist() == expected["ward_no"].tolist()
        assert np.allclose(sub["MAE"].to_numpy(float), expected["MAE"].to_numpy(float))
        assert int(sub.iloc[0]["ward_no"]) == 25
        assert np.all(np.diff(sub["MAE"].to_numpy(float)) <= 1e-12)

    # Worst city dates: top-10 by absolute city total error; 2025-05-19 universally worst.
    worst_cd = pd.read_csv(REPORTS_DIR / "phase_f2_test_worst_city_dates.csv")
    assert len(worst_cd) == 16 * 10
    for (scenario, experiment, family), sub in worst_cd.groupby(
        ["scenario", "experiment", "model_family"]
    ):
        assert sub["worst_rank"].tolist() == list(range(1, 11))
        assert np.all(np.diff(sub["abs_error_total"].to_numpy(float)) <= 1e-8)
        assert (sub["n_wards"] == EXPECTED_WARDS).all()
        assert (sub["date"] >= "2025-01-01").all()
        assert (sub["date"] <= "2025-06-19").all()
        assert sub.iloc[0]["date"] == "2025-05-19"
        assert float(sub.iloc[0]["actual_total"]) == (
            1529.0 if scenario == "alias_applied" else 1512.0
        )
        assert np.allclose(
            sub["residual_total"].to_numpy(float),
            sub["prediction_total"].to_numpy(float) - sub["actual_total"].to_numpy(float),
            atol=1e-8,
        )
        assert np.allclose(
            sub["abs_error_total"].to_numpy(float),
            np.abs(sub["residual_total"].to_numpy(float)),
            atol=1e-8,
        )

        df = predictions[(scenario, experiment, family)]
        city = df.groupby("date", as_index=False).agg(
            actual=("actual", "sum"), prediction=("prediction", "sum")
        )
        city["abs_error"] = (city["prediction"] - city["actual"]).abs()
        city = city.sort_values(["abs_error", "date"], ascending=[False, True]).head(10)
        assert sub["date"].tolist() == city["date"].tolist()
        assert np.allclose(
            sub["actual_total"].to_numpy(float), city["actual"].to_numpy(float)
        )
        if scenario == "alias_applied" and experiment == "A" and family == "poisson_glm":
            assert math.isclose(
                float(sub.iloc[0]["prediction_total"]), 967.9499731056, abs_tol=1e-6
            )

    # Worst ward-days: top-10 by absolute row error and matching saved predictions.
    worst_wd = pd.read_csv(REPORTS_DIR / "phase_f2_test_worst_ward_days.csv")
    assert len(worst_wd) == 16 * 10
    for (scenario, experiment, family), sub in worst_wd.groupby(
        ["scenario", "experiment", "model_family"]
    ):
        assert sub["worst_rank"].tolist() == list(range(1, 11))
        assert np.all(np.diff(sub["abs_error"].to_numpy(float)) <= 1e-8)
        assert np.allclose(
            sub["residual"].to_numpy(float),
            sub["prediction"].to_numpy(float) - sub["actual"].to_numpy(float),
            atol=1e-8,
        )
        assert np.allclose(
            sub["abs_error"].to_numpy(float),
            np.abs(sub["residual"].to_numpy(float)),
            atol=1e-8,
        )
        df = predictions[(scenario, experiment, family)].copy()
        df["abs_error"] = (df["prediction"] - df["actual"]).abs()
        expected = df.sort_values(
            ["abs_error", "date", "ward_no"], ascending=[False, True, True]
        ).head(10)
        assert list(zip(sub["date"], sub["ward_no"])) == list(
            zip(expected["date"], expected["ward_no"])
        )
        assert np.allclose(
            sub["actual"].to_numpy(float), expected["actual"].to_numpy(float)
        )
        assert np.allclose(
            sub["prediction"].to_numpy(float), expected["prediction"].to_numpy(float)
        )
        if scenario == "alias_applied" and experiment == "A" and family == "poisson_glm":
            assert sub.iloc[0]["date"] == "2025-01-23"
            assert int(sub.iloc[0]["ward_no"]) == 194
            assert float(sub.iloc[0]["actual"]) == 93.0
            assert math.isclose(
                float(sub.iloc[0]["prediction"]), 11.8904859173, abs_tol=1e-6
            )

    assert pw["ward_no"].nunique() == EXPECTED_WARDS
    assert manifest["counts"]["diagnostic_rows"]["phase_f2_test_per_ward.csv"] == len(pw)
    assert manifest["counts"]["diagnostic_rows"]["phase_f2_test_alias_ward_slices.csv"] == len(alias)
    assert manifest["counts"]["diagnostic_rows"]["phase_f2_test_worst_wards.csv"] == len(worst_w)
    assert manifest["counts"]["diagnostic_rows"]["phase_f2_test_worst_city_dates.csv"] == len(worst_cd)
    assert manifest["counts"]["diagnostic_rows"]["phase_f2_test_worst_ward_days.csv"] == len(worst_wd)


def test_demand_city_and_zero_day_diagnostics(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    manifest: dict,
):
    demand = pd.read_csv(REPORTS_DIR / "phase_f2_test_demand_slices.csv")
    city = pd.read_csv(REPORTS_DIR / "phase_f2_test_city_day_slices.csv")
    zero = pd.read_csv(REPORTS_DIR / "phase_f2_test_city_zero_days.csv")
    assert len(demand) == 64 and len(city) == 64 and len(zero) == 16
    assert set(demand["slice"]) == set(SLICE_COUNTS["alias_applied"])
    assert set(city["slice"]) == {
        "zero_actual", "positive_actual", "high_demand_ge_train_p95", "below_train_p95"
    }
    thresholds = {
        s: manifest["test_dataset_validation"][s]["train_city_day_p95_threshold"]
        for s in SCENARIOS
    }
    assert thresholds["alias_applied"] == pytest.approx(455.7999999999997)
    assert thresholds["alias_withheld"] == pytest.approx(448.0)

    for scenario, experiment, family in EXPECTED_COMBOS:
        d = demand[
            demand["scenario"].eq(scenario)
            & demand["experiment"].eq(experiment)
            & demand["model_family"].eq(family)
        ]
        assert len(d) == 4
        assert set(d["slice"]) == set(SLICE_COUNTS[scenario])
        for _, row in d.iterrows():
            count = SLICE_COUNTS[scenario][row["slice"]]
            assert int(row["n_units"]) == count
            assert np.isfinite(float(row["MAE"])) and np.isfinite(float(row["RMSE"]))
            if row["slice"] == "zero_actual":
                assert float(row["actual_sum"]) == 0.0
                assert np.isnan(float(row["WAPE"]))
                assert np.isnan(float(row["bias_pct"]))
            else:
                assert np.isfinite(float(row["WAPE"]))
                assert np.isfinite(float(row["poisson_deviance"]))
        zero_r = d[d["slice"].eq("zero_actual")].iloc[0]
        pos_r = d[d["slice"].eq("positive_actual")].iloc[0]
        high_r = d[d["slice"].eq("high_demand_ge_10")].iloc[0]
        low_r = d[d["slice"].eq("lower_demand_lt_10")].iloc[0]
        total = EXPECTED_TEST_TARGET_SUMS[scenario]
        assert int(zero_r["n_units"]) + int(pos_r["n_units"]) == EXPECTED_TEST_ROWS
        assert int(high_r["n_units"]) + int(low_r["n_units"]) == EXPECTED_TEST_ROWS
        assert float(pos_r["actual_sum"]) == total
        assert float(high_r["actual_sum"]) + float(low_r["actual_sum"]) == total

        c = city[
            city["scenario"].eq(scenario)
            & city["experiment"].eq(experiment)
            & city["model_family"].eq(family)
        ]
        assert len(c) == 4
        assert np.allclose(
            c["train_city_day_p95_threshold"].to_numpy(float), thresholds[scenario]
        )
        c_by_slice = {row["slice"]: row for _, row in c.iterrows()}
        assert int(c_by_slice["zero_actual"]["n_units"]) == 0
        assert int(c_by_slice["positive_actual"]["n_units"]) == 170
        assert int(c_by_slice["high_demand_ge_train_p95"]["n_units"]) == 160
        assert int(c_by_slice["below_train_p95"]["n_units"]) == 10
        assert np.isnan(float(c_by_slice["zero_actual"]["WAPE"]))
        assert float(c_by_slice["positive_actual"]["actual_sum"]) == total
        assert float(c_by_slice["high_demand_ge_train_p95"]["actual_sum"]) + float(
            c_by_slice["below_train_p95"]["actual_sum"]
        ) == total

        df = predictions[(scenario, experiment, family)]
        city_daily = df.groupby("date", sort=True)[["actual", "prediction"]].sum()
        high_actual = city_daily["actual"] >= thresholds[scenario]
        assert int(high_actual.sum()) == 160
        assert float(c_by_slice["high_demand_ge_train_p95"]["actual_sum"]) == float(
            city_daily.loc[high_actual, "actual"].sum()
        )
        assert float(c_by_slice["below_train_p95"]["actual_sum"]) == float(
            city_daily.loc[~high_actual, "actual"].sum()
        )

    # Zero-city-day investigation: none in 2025 and no overlap with 2024 outage dates.
    assert (zero["n_zero_days"] == 0).all()
    assert zero["zero_dates"].isna().all()
    assert (zero["n_ward_days"] == 0).all()
    assert (zero["actual_total"] == 0.0).all()
    assert zero["zero_day_MAE"].isna().all()
    assert zero["zero_day_RMSE"].isna().all()
    assert zero["zero_day_poisson_deviance"].isna().all()
    assert (zero["outage_2024_dates_in_test_period"] == 0).all()
    assert zero["zero_day_policy"].str.contains("primary metrics include all test dates").all()
    assert not zero.duplicated(["scenario", "experiment", "model_family"]).any()
    zero_summary = manifest["zero_city_day_investigation"]
    assert zero_summary["test_zero_city_days_by_scenario"] == {
        "alias_applied": 0, "alias_withheld": 0
    }
    assert zero_summary["prior_2024_outage_dates"] == [
        "2024-08-30", "2024-08-31", "2024-09-01", "2024-09-02"
    ]
    assert zero_summary["prior_2024_outage_dates_present_in_2025_test"] == []
    assert manifest["test_dataset_validation"]["alias_applied"]["zero_city_days"] == 0
    assert manifest["test_dataset_validation"]["alias_withheld"]["zero_city_days"] == 0


def test_residual_calendar_monthly_and_actual_bin_diagnostics(
    predictions: dict[tuple[str, str, str], pd.DataFrame],
    test_metrics: pd.DataFrame,
):
    residual = pd.read_csv(REPORTS_DIR / "phase_f2_test_residual_summary.csv")
    calendar = pd.read_csv(REPORTS_DIR / "phase_f2_test_calendar_patterns.csv")
    monthly = pd.read_csv(REPORTS_DIR / "phase_f2_test_monthly_city_series.csv")
    bins = pd.read_csv(REPORTS_DIR / "phase_f2_test_actual_count_bins.csv")
    assert len(residual) == 16 and len(calendar) == 16 * 14
    assert len(monthly) == 16 * 6 and len(bins) == 16 * 6

    metrics_lookup = test_metrics[test_metrics["test_level"].eq("ward_day")].set_index(
        ["scenario", "experiment", "model_family"]
    )
    expected_bin_labels = ["0", "1", "2-3", "4-7", "8-15", "16+"]

    for scenario, experiment, family in EXPECTED_COMBOS:
        df = predictions[(scenario, experiment, family)]
        y = df["actual"].to_numpy(float)
        p = df["prediction"].to_numpy(float)
        resid = p - y

        r = residual[
            residual["scenario"].eq(scenario)
            & residual["experiment"].eq(experiment)
            & residual["model_family"].eq(family)
        ]
        assert len(r) == 1
        row = r.iloc[0]
        assert int(row["n_observations"]) == EXPECTED_TEST_ROWS
        assert row["residual_definition"] == "prediction - actual"
        assert math.isclose(float(row["mean_residual"]), float(np.mean(resid)), abs_tol=1e-8)
        assert math.isclose(float(row["median_residual"]), float(np.median(resid)), abs_tol=1e-8)
        assert math.isclose(float(row["min_residual"]), float(np.min(resid)), abs_tol=1e-8)
        assert math.isclose(float(row["max_residual"]), float(np.max(resid)), abs_tol=1e-8)
        for q, col in ((0.01, "quantile_01"), (0.05, "quantile_05"),
                       (0.10, "quantile_10"), (0.25, "quantile_25"),
                       (0.50, "quantile_50"), (0.75, "quantile_75"),
                       (0.90, "quantile_90"), (0.95, "quantile_95"),
                       (0.99, "quantile_99")):
            assert math.isclose(
                float(row[col]), float(np.quantile(resid, q)), abs_tol=1e-8
            )
        assert math.isclose(float(row["bias_total"]), float(np.sum(resid)), abs_tol=1e-6)
        assert math.isclose(float(row["bias_mean"]), float(np.mean(resid)), abs_tol=1e-8)
        assert math.isclose(
            float(row["pct_underpredicted"]), 100.0 * float((p < y).mean()), abs_tol=1e-8
        )
        assert math.isclose(
            float(row["pct_overpredicted"]), 100.0 * float((p > y).mean()), abs_tol=1e-8
        )
        assert float(row["pct_exact"]) == 0.0
        assert math.isclose(
            float(row["pct_underpredicted"]) + float(row["pct_overpredicted"]),
            100.0, abs_tol=1e-8,
        )
        metric_row = metrics_lookup.loc[(scenario, experiment, family)]
        assert math.isclose(float(row["bias_mean"]), float(metric_row["bias_mean"]), abs_tol=1e-8)
        assert math.isclose(float(row["bias_total"]), float(metric_row["bias_total"]), abs_tol=1e-6)

        cal = calendar[
            calendar["scenario"].eq(scenario)
            & calendar["experiment"].eq(experiment)
            & calendar["model_family"].eq(family)
        ]
        assert len(cal) == 14
        assert set(cal["pattern_type"]) == {"day_of_week", "month", "year"}
        assert len(cal[cal["pattern_type"].eq("day_of_week")]) == 7
        assert len(cal[cal["pattern_type"].eq("month")]) == 6
        assert len(cal[cal["pattern_type"].eq("year")]) == 1
        total = EXPECTED_TEST_TARGET_SUMS[scenario]
        dow = cal[cal["pattern_type"].eq("day_of_week")]
        mons = cal[cal["pattern_type"].eq("month")]
        year = cal[cal["pattern_type"].eq("year")].iloc[0]
        assert dow["pattern_label"].tolist() == [
            "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
        ]
        assert mons["pattern_value"].tolist() == [
            "2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"
        ]
        assert year["pattern_value"] == "2025"
        assert float(dow["actual_sum"].sum()) == total
        assert float(mons["actual_sum"].sum()) == total
        assert float(year["actual_sum"]) == total
        assert int(year["n_units"]) == EXPECTED_TEST_ROWS
        assert np.isfinite(cal["MAE"]).all()
        assert (dow["n_units"].sum()) == EXPECTED_TEST_ROWS
        # Month unit counts sum to 170 days * 198 wards.
        assert int(mons["n_units"].sum()) == EXPECTED_TEST_ROWS

        mon = monthly[
            monthly["scenario"].eq(scenario)
            & monthly["experiment"].eq(experiment)
            & monthly["model_family"].eq(family)
        ]
        assert len(mon) == 6
        assert mon["month"].tolist() == mons["pattern_value"].tolist()
        assert np.allclose(
            mon["actual"].to_numpy(float), mons["actual_sum"].to_numpy(float)
        )
        assert np.allclose(
            mon["prediction"].to_numpy(float), mons["pred_sum"].to_numpy(float)
        )
        assert np.allclose(
            mon["bias"].to_numpy(float), mon["prediction"] - mon["actual"]
        )
        assert nan_allclose_with_nan(
            mon["bias"].to_numpy(float) / mon["actual"].to_numpy(float) * 100.0,
            mon["bias_pct"].to_numpy(float),
        )
        assert int(mon["n_days"].sum()) == 170
        assert int(mon.loc[mon["month"].eq("2025-06"), "n_days"].iloc[0]) == 19
        assert float(mon["actual"].sum()) == total

        b = bins[
            bins["scenario"].eq(scenario)
            & bins["experiment"].eq(experiment)
            & bins["model_family"].eq(family)
        ]
        assert b["actual_bin"].astype(str).tolist() == expected_bin_labels
        assert int(b["n_units"].sum()) == EXPECTED_TEST_ROWS
        assert float(b["actual_sum"].sum()) == total
        # Reconstruct counts and sums for each actual-count bin.
        bin_masks = [
            y == 0,
            (y > 0) & (y <= 1),
            (y > 1) & (y <= 3),
            (y > 3) & (y <= 7),
            (y > 7) & (y <= 15),
            y > 15,
        ]
        for idx, mask in enumerate(bin_masks):
            row = b.iloc[idx]
            assert int(row["n_units"]) == int(mask.sum())
            assert float(row["actual_sum"]) == float(y[mask].sum())
            if idx > 0:
                assert np.isfinite(float(row["WAPE"]))
            else:
                assert np.isnan(float(row["WAPE"]))


def nan_allclose_with_nan(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return bool(np.all((np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=0, atol=1e-8)))


# ---------------------------------------------------------------------------
# Validation-versus-test outputs
# ---------------------------------------------------------------------------
def test_validation_vs_test_metric_ranking_per_ward_and_slice_outputs(
    test_metrics: pd.DataFrame,
):
    vmetrics_out = pd.read_csv(TEST_VS_VALIDATION_METRICS_PATH)
    ranking = pd.read_csv(TEST_VS_VALIDATION_RANKING_PATH)
    pw_comp = pd.read_csv(TEST_VS_VALIDATION_PER_WARD_PATH)
    slices_comp = pd.read_csv(TEST_VS_VALIDATION_SLICES_PATH)
    assert len(vmetrics_out) == 64
    assert len(ranking) == 80
    assert len(pw_comp) == 16 * EXPECTED_WARDS
    assert len(slices_comp) == 16 * 8

    val_metrics = pd.read_csv(VALIDATION_METRICS_PATH).rename(
        columns={"validation_level": "test_level"}
    )
    assert len(val_metrics) == 64
    test_lookup = test_metrics.set_index(
        ["scenario", "experiment", "model_family", "test_level"]
    )
    val_lookup = val_metrics.set_index(
        ["scenario", "experiment", "model_family", "test_level"]
    )
    assert not vmetrics_out.duplicated(
        ["scenario", "experiment", "model_family", "level"]
    ).any()
    for _, row in vmetrics_out.iterrows():
        key = (row["scenario"], row["experiment"], row["model_family"], row["level"])
        t = test_lookup.loc[key]
        v = val_lookup.loc[key]
        assert row["validation_start"] == "2024-01-01"
        assert row["validation_end"] == "2024-12-31"
        assert row["test_start"] == "2025-01-01"
        assert row["test_end"] == "2025-06-19"
        assert int(row["test_n_units"]) == int(t["n_units"])
        assert int(row["validation_n_units"]) == int(v["n_units"])
        assert float(row["test_actual_sum"]) == float(t["actual_sum"])
        assert float(row["validation_actual_sum"]) == float(v["actual_sum"])
        assert float(row["test_pred_sum"]) == pytest.approx(float(t["pred_sum"]), abs=1e-8)
        assert float(row["validation_pred_sum"]) == pytest.approx(float(v["pred_sum"]), abs=1e-8)
        for metric in METRIC_COLS:
            vv = float(v[metric])
            tv = float(t[metric])
            assert math.isclose(float(row[f"validation_{metric}"]), vv, rel_tol=0, abs_tol=1e-9)
            assert math.isclose(float(row[f"test_{metric}"]), tv, rel_tol=0, abs_tol=1e-9)
            assert math.isclose(
                float(row[f"delta_{metric}_test_minus_validation"]),
                tv - vv, rel_tol=0, abs_tol=1e-9,
            )
            rel = (
                100.0 * (tv - vv) / vv
                if np.isfinite(vv) and vv != 0 and np.isfinite(tv - vv)
                else np.nan
            )
            if np.isnan(rel):
                assert np.isnan(float(row[f"relative_delta_{metric}_pct"]))
            else:
                assert math.isclose(
                    float(row[f"relative_delta_{metric}_pct"]), rel,
                    rel_tol=0, abs_tol=1e-9,
                )

    # Validation has 366 city days and 4 zero-city days; test has 170 and zero.
    a_app = vmetrics_out[
        vmetrics_out["scenario"].eq("alias_applied")
        & vmetrics_out["experiment"].eq("A")
        & vmetrics_out["model_family"].eq("poisson_glm")
    ].set_index("level")
    assert int(a_app.loc["ward_day", "validation_n_units"]) == 72468
    assert int(a_app.loc["city_day", "validation_n_units"]) == 366
    assert int(a_app.loc["ward_month", "validation_n_units"]) == 2376
    assert int(a_app.loc["city_month", "validation_n_units"]) == 12
    assert a_app.loc["ward_day", "delta_MAE_test_minus_validation"] == pytest.approx(0.2279, abs=1e-3)
    assert a_app.loc["ward_day", "delta_WAPE_test_minus_validation"] == pytest.approx(-0.0776, abs=1e-3)
    assert a_app.loc["ward_day", "delta_poisson_deviance_test_minus_validation"] == pytest.approx(-0.0526, abs=1e-3)
    assert a_app.loc["city_day", "delta_MAE_test_minus_validation"] == pytest.approx(-9.732, abs=1e-2)
    assert a_app.loc["city_day", "delta_poisson_deviance_test_minus_validation"] == pytest.approx(-21.074, abs=1e-2)

    # Ranking table arithmetic from validation and test metrics.
    rank_metrics = ("MAE", "RMSE", "WAPE", "poisson_deviance", "abs_bias_total")
    assert not ranking.duplicated(
        ["scenario", "model_family", "test_level", "ranking_metric"]
    ).any()
    for _, row in ranking.iterrows():
        scenario = row["scenario"]
        family = row["model_family"]
        level = row["test_level"]
        rank_metric = row["ranking_metric"]
        assert rank_metric in rank_metrics
        assert bool(row["lower_is_better"]) is True
        vals_v = {}
        vals_t = {}
        for exp in ALL_EXPERIMENTS:
            vrow = val_lookup.loc[(scenario, exp, family, level)]
            trow = test_lookup.loc[(scenario, exp, family, level)]
            if rank_metric == "abs_bias_total":
                vv = abs(float(vrow["bias_total"]))
                tv = abs(float(trow["bias_total"]))
            else:
                vv = float(vrow[rank_metric])
                tv = float(trow[rank_metric])
            vals_v[exp] = vv
            vals_t[exp] = tv
            assert math.isclose(float(row[f"validation_value_{exp}"]), vv, rel_tol=0, abs_tol=1e-9)
            assert math.isclose(float(row[f"test_value_{exp}"]), tv, rel_tol=0, abs_tol=1e-9)
        vrank = pd.Series(vals_v).rank(method="min")
        trank = pd.Series(vals_t).rank(method="min")
        for exp in ALL_EXPERIMENTS:
            assert int(row[f"validation_rank_{exp}"]) == int(vrank[exp])
            assert int(row[f"test_rank_{exp}"]) == int(trank[exp])
            assert int(row[f"rank_change_{exp}"]) == int(trank[exp] - vrank[exp])
        vbest = min(ALL_EXPERIMENTS, key=lambda e: (vals_v[e], e))
        tbest = min(ALL_EXPERIMENTS, key=lambda e: (vals_t[e], e))
        assert row["validation_best_experiment"] == vbest
        assert row["test_best_experiment"] == tbest
        assert bool(row["best_changed"]) == (vbest != tbest)
    assert int(ranking["best_changed"].sum()) == 39

    # Per-ward validation/test comparison matches both source tables.
    val_pw = pd.read_csv(VALIDATION_PER_WARD_PATH)
    val_pw = val_pw[val_pw["config_type"].eq("selected")].copy()
    test_pw = pd.read_csv(REPORTS_DIR / "phase_f2_test_per_ward.csv")
    keys = ["scenario", "experiment", "model_family", "ward_no"]
    val_idx = val_pw.set_index(keys)
    test_idx = test_pw.set_index(keys)
    pw_idx = pw_comp.set_index(keys)
    assert len(pw_idx) == 3168
    assert set(pw_idx.index) == set(val_idx.index) == set(test_idx.index)
    for idx in pw_idx.index:
        row = pw_idx.loc[idx]
        v = val_idx.loc[idx]
        t = test_idx.loc[idx]
        assert int(row["validation_n_days"]) == int(v["n_days"])
        assert int(row["test_n_days"]) == int(t["n_days"]) == 170
        assert int(row["validation_zero_actual_days"]) == int(v["zero_actual_days"])
        assert int(row["test_zero_actual_days"]) == int(t["zero_actual_days"])
        assert float(row["validation_actual_sum"]) == float(v["actual_sum"])
        assert float(row["test_actual_sum"]) == float(t["actual_sum"])
        for metric in METRIC_COLS:
            vv = float(v[metric])
            tv = float(t[metric])
            assert _close(float(row[f"validation_{metric}"]), vv)
            assert _close(float(row[f"test_{metric}"]), tv)
            assert _close(float(row[f"delta_{metric}_test_minus_validation"]), tv - vv)

    # Slice comparison matches validation and test slice tables.
    val_demand = pd.read_csv(VALIDATION_DEMAND_SLICES_PATH)
    val_city = pd.read_csv(VALIDATION_CITY_SLICES_PATH)
    val_demand = val_demand[val_demand["config_type"].eq("selected")].copy()
    val_city = val_city[val_city["config_type"].eq("selected")].copy()
    val_demand["level"] = "ward_day"
    val_city["level"] = "city_day"
    val_slices = pd.concat([val_demand, val_city], ignore_index=True)
    test_demand = pd.read_csv(REPORTS_DIR / "phase_f2_test_demand_slices.csv")
    test_city = pd.read_csv(REPORTS_DIR / "phase_f2_test_city_day_slices.csv")
    test_demand["level"] = "ward_day"
    test_city["level"] = "city_day"
    test_slices = pd.concat([test_demand, test_city], ignore_index=True)
    skeys = ["scenario", "experiment", "model_family", "level", "slice"]
    val_s_idx = val_slices.set_index(skeys)
    test_s_idx = test_slices.set_index(skeys)
    comp_s_idx = slices_comp.set_index(skeys)
    assert len(comp_s_idx) == 128
    assert set(comp_s_idx.index) == set(val_s_idx.index) == set(test_s_idx.index)
    city_zero_keys = [
        k for k in comp_s_idx.index if k[3] == "city_day" and k[4] == "zero_actual"
    ]
    assert len(city_zero_keys) == 16
    for key in comp_s_idx.index:
        row = comp_s_idx.loc[key]
        v = val_s_idx.loc[key]
        t = test_s_idx.loc[key]
        assert int(row["validation_n_units"]) == int(v["n_units"])
        assert int(row["test_n_units"]) == int(t["n_units"])
        assert row["slice_rule"] == t["slice_rule"]
        for metric in METRIC_COLS:
            vv = float(v[metric])
            tv = float(t[metric])
            assert _close(float(row[f"validation_{metric}"]), vv)
            assert _close(float(row[f"test_{metric}"]), tv)
            assert _close(float(row[f"delta_{metric}_test_minus_validation"]), tv - vv)
        if key[3] == "city_day" and key[4] == "zero_actual":
            assert int(row["validation_n_units"]) == 4
            assert int(row["test_n_units"]) == 0
            assert np.isnan(float(row["test_MAE"]))
            assert np.isfinite(float(row["validation_MAE"]))
        if key[3] == "city_day" and key[4] == "high_demand_ge_train_p95":
            assert int(row["test_n_units"]) == 160


# ---------------------------------------------------------------------------
# Protected validation outputs and final report
# ---------------------------------------------------------------------------
def test_validation_outputs_are_separate_and_untouched(
    manifest: dict,
    validation_manifest: dict,
):
    assert (VAL_DIR / "manifest.json").is_file()
    assert (VAL_DIR / "SHA256SUMS").is_file()
    assert (VAL_DIR / "manifest.json").read_bytes() == VALIDATION_MANIFEST_PATH.read_bytes()
    val_files = sorted(p.name for p in VAL_DIR.iterdir() if p.is_file())
    assert len(val_files) == 17  # 15 prediction files + manifest + SHA256SUMS
    assert set(val_files) == {
        "manifest.json", "SHA256SUMS",
        "fixed_B_alias_withheld_hgb_poisson.csv.gz",
        "fixed_C_alias_applied_hgb_poisson.csv.gz",
        "fixed_D_alias_withheld_hgb_poisson.csv.gz",
        "selected_B_alias_applied_hgb_poisson.csv.gz",
        "selected_B_alias_applied_poisson_glm.csv.gz",
        "selected_B_alias_withheld_hgb_poisson.csv.gz",
        "selected_B_alias_withheld_poisson_glm.csv.gz",
        "selected_C_alias_applied_hgb_poisson.csv.gz",
        "selected_C_alias_applied_poisson_glm.csv.gz",
        "selected_C_alias_withheld_hgb_poisson.csv.gz",
        "selected_C_alias_withheld_poisson_glm.csv.gz",
        "selected_D_alias_applied_hgb_poisson.csv.gz",
        "selected_D_alias_applied_poisson_glm.csv.gz",
        "selected_D_alias_withheld_hgb_poisson.csv.gz",
        "selected_D_alias_withheld_poisson_glm.csv.gz",
    }
    lines = (VAL_DIR / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 15
    val_hashes = {}
    for line in lines:
        digest, name = line.split("  ", 1)
        val_hashes[name] = digest
        assert sha256_file(VAL_DIR / name) == digest
    assert set(val_hashes) == {
        name for name in val_files if name not in ("manifest.json", "SHA256SUMS")
    }
    assert sha256_file(VAL_DIR / "SHA256SUMS") == EXPECTED_PRIOR_HASHES[
        "models/f2/selection/validation_predictions/SHA256SUMS"
    ]
    assert sha256_file(VAL_DIR / "manifest.json") == EXPECTED_PRIOR_HASHES[
        "models/f2/selection/validation_predictions/manifest.json"
    ]
    # No validation prediction file is overwritten or placed in the test dir.
    val_csv = {name for name in val_files if name.endswith(".csv.gz")}
    test_csv = {p.name for p in PRED_DIR.iterdir() if p.name.endswith(".csv.gz")}
    assert not (val_csv & test_csv)
    assert sha256_file(VAL_DIR / "manifest.json") != sha256_file(PRED_DIR / "manifest.json")
    assert sha256_file(VAL_DIR / "SHA256SUMS") != sha256_file(PRED_DIR / "SHA256SUMS")
    # The F2.3b protected snapshot still matches all validation prediction hashes.
    protected = manifest["protected_artifact_verification"]["verified_hashes"]
    for name, digest in val_hashes.items():
        assert protected[f"models/f2/selection/validation_predictions/{name}"] == digest


def test_final_report_exists_with_required_sections_and_caveats(
    manifest: dict,
):
    assert REPORT_PATH.is_file()
    text = REPORT_PATH.read_text(encoding="utf-8")
    assert len(text) > 10_000
    required_sections = [
        "## 1. Executive summary",
        "## 2. Test dataset and evaluation integrity",
        "## 3. Frozen model mapping",
        "## 4. Test metrics at all four aggregation levels",
        "## 5. Experiment comparisons on test",
        "## 6. Per-ward and demand diagnostics",
        "## 7. Validation-versus-test comparison",
        "## 8. Spatial findings",
        "## 9. Weather findings",
        "## 10. Limitations and interpretation",
        "## 11. Final conclusion",
    ]
    for section in required_sections:
        assert section in text, section
    for needle in (
        "33,660", "170", "198", "126,972", "124,503", "2025-01-01",
        "2025-06-19", "A_vs_B", "A_vs_C", "A_vs_D", "B_vs_D",
        "C_vs_D", "B_vs_C", "alias_applied", "alias_withheld",
        "ward-day", "city-day", "city-month", "ward-month",
        "2026 snapshot", "single representative weather series",
        "historical lagged weather", "provisional alias",
        "predictive associations, not causal",
    ):
        assert needle.lower() in text.lower(), needle
    for stale in ("2024-08-28", "362 days", "大有"):
        assert stale not in text
    # Report is not listed in the frozen manifest output hashes.
    assert "reports/forecasting/phase_f2_test_evaluation_report.md" not in manifest[
        "output_files"
    ]


# ---------------------------------------------------------------------------
# Report narrative consistency against saved numeric tables
# ---------------------------------------------------------------------------
def _normalized_report_text() -> str:
    return " ".join(REPORT_PATH.read_text(encoding="utf-8").split())


def _signed_pct(value: float, digits: int) -> str:
    return f"{float(value):+.{digits}f}%".replace("-", "−")


def _comparison_value(
    comparisons: pd.DataFrame,
    comparison: str,
    scenario: str,
    family: str,
    context: str,
    column: str,
) -> float:
    sub = comparisons[
        comparisons["comparison"].eq(comparison)
        & comparisons["scenario"].eq(scenario)
        & comparisons["model_family"].eq(family)
        & comparisons["metric_context"].eq(context)
    ]
    assert len(sub) == 1, (comparison, scenario, family, context)
    return float(sub.iloc[0][column])


def test_report_validation_hotspot_claim_matches_saved_per_ward_tables():
    text = _normalized_report_text()
    lower = text.lower()

    val_pw = pd.read_csv(VALIDATION_PER_WARD_PATH)
    selected = val_pw[val_pw["config_type"].eq("selected")]
    group_cols = ["scenario", "experiment", "model_family"]
    assert selected.groupby(group_cols).ngroups == 16
    val_worst = selected.loc[selected.groupby(group_cols)["MAE"].idxmax()]
    worst_counts = val_worst["ward_no"].astype(int).value_counts().to_dict()
    assert set(worst_counts) == {129, 150, 85}
    assert sum(worst_counts.values()) == 16
    for ward in (129, 150, 85):
        assert f"ward {ward} for {worst_counts[ward]} of 16 combinations" in lower

    ranks = []
    for _, group in selected.groupby(group_cols):
        mae25 = float(group.loc[group["ward_no"].eq(25), "MAE"].iloc[0])
        ranks.append(int((group["MAE"] > mae25).sum()) + 1)
    assert set(ranks) == {4, 5}
    assert "ward 25 ranks fourth or fifth in validation" in lower

    test_pw = pd.read_csv(REPORTS_DIR / "phase_f2_test_per_ward.csv")
    test_worst = test_pw.loc[test_pw.groupby(group_cols)["MAE"].idxmax()]
    assert set(test_worst["ward_no"].astype(int)) == {25}
    assert "in test, ward 25 is the worst ward for all 16 combinations" in lower
    assert "ward 25 remains the dominant error hotspot in both periods" not in lower


def test_report_high_demand_city_day_figures_match_comparison_table(
    comparisons: pd.DataFrame,
):
    text = _normalized_report_text()
    context_high = "city_day_high_demand_ge_train_p95"
    context_overall = "city_day_all"

    high_poisson = {
        scenario: _comparison_value(
            comparisons, "A_vs_C", scenario, "poisson_glm", context_high,
            "relative_delta_poisson_deviance_pct",
        )
        for scenario in SCENARIOS
    }
    high_hgb = {
        scenario: _comparison_value(
            comparisons, "A_vs_C", scenario, "hgb_poisson", context_high,
            "relative_delta_poisson_deviance_pct",
        )
        for scenario in SCENARIOS
    }
    overall_poisson = {
        scenario: _comparison_value(
            comparisons, "A_vs_C", scenario, "poisson_glm", context_overall,
            "relative_delta_poisson_deviance_pct",
        )
        for scenario in SCENARIOS
    }
    overall_hgb = {
        scenario: _comparison_value(
            comparisons, "A_vs_C", scenario, "hgb_poisson", context_overall,
            "relative_delta_poisson_deviance_pct",
        )
        for scenario in SCENARIOS
    }

    high_poisson_fmt = {_signed_pct(v, 2) for v in high_poisson.values()}
    assert len(high_poisson_fmt) == 1
    high_poisson_text = next(iter(high_poisson_fmt))
    assert high_poisson_text != _signed_pct(overall_poisson["alias_applied"], 2)

    expected_high = (
        "On the high-demand city-day slice (`>= train p95`), `A_vs_C` "
        f"Poisson-deviance changes are {high_poisson_text} in both scenarios "
        "whereas C HGB degrades strongly by "
        f"{_signed_pct(high_hgb['alias_applied'], 2)} (applied) and "
        f"{_signed_pct(high_hgb['alias_withheld'], 2)} (withheld)."
    )
    assert expected_high in text

    expected_overall = (
        "Overall city-day `A_vs_C` PD changes are "
        f"{_signed_pct(overall_poisson['alias_applied'], 2)} (applied) and "
        f"{_signed_pct(overall_poisson['alias_withheld'], 2)} (withheld) "
        "for Poisson and "
        f"{_signed_pct(overall_hgb['alias_applied'], 2)}/"
        f"{_signed_pct(overall_hgb['alias_withheld'], 2)} for HGB, "
        "distinct from these high-demand-slice values."
    )
    assert expected_overall in text
    assert (
        "On high-demand city days (`>= train p95`), C Poisson shows a small PD "
        "improvement (~−1.1%)"
    ) not in text


def test_report_hgb_bd_mae_range_matches_comparisons(
    comparisons: pd.DataFrame,
):
    text = _normalized_report_text()
    rows = comparisons[
        comparisons["comparison"].isin(["A_vs_B", "A_vs_D"])
        & comparisons["scenario"].isin(SCENARIOS)
        & comparisons["model_family"].eq("hgb_poisson")
        & comparisons["metric_context"].eq("ward_day_all")
    ]
    assert len(rows) == 4
    values = rows["relative_delta_MAE_pct"].astype(float)
    expected_range = f"+{values.min():.1f}% to +{values.max():.1f}%"
    expected_claim = (
        "HGB B/D worsen ward-day MAE/RMSE/WAPE as well relative to A "
        f"across both alias scenarios ({expected_range} MAE for A_vs_B and A_vs_D)."
    )
    assert expected_claim in text
    assert (
        "HGB B/D worsen ward-day MAE/RMSE/WAPE as well (+2.1% to +2.7% MAE)"
        not in text
    )


def test_report_consistency_labels_match_comparison_table(
    comparisons: pd.DataFrame,
):
    text = _normalized_report_text()
    primary_contexts = (
        "ward_day_all",
        "city_day_all",
        "city_month_all",
        "ward_month_all",
    )

    def labels(comparison: str, context: str) -> set[str]:
        sub = comparisons[
            comparisons["comparison"].eq(comparison)
            & comparisons["metric_context"].eq(context)
        ]
        assert len(sub) == 4
        return set(sub["consistency_poisson_deviance_across_scenarios_models"])

    for comparison in ("A_vs_B", "A_vs_D", "C_vs_D"):
        for context in primary_contexts:
            assert labels(comparison, context) == {"consistent_degradation"}
    for context in primary_contexts:
        assert labels("B_vs_C", context) == {"consistent_improvement"}

    for context in ("ward_day_all", "city_day_all", "city_month_all"):
        assert labels("A_vs_C", context) == {"mixed"}
    for context in ("ward_day_all", "city_day_all"):
        assert labels("B_vs_D", context) == {"mixed"}
    a_ward_month = labels("A_vs_C", "ward_month_all")
    b_city_month = labels("B_vs_D", "city_month_all")
    b_ward_month = labels("B_vs_D", "ward_month_all")
    assert len(a_ward_month) == 1
    assert len(b_city_month) == 1
    assert b_ward_month == b_city_month
    a_ward_month_label = next(iter(a_ward_month))
    b_month_label = next(iter(b_city_month))
    assert a_ward_month_label != "mixed"
    assert b_month_label != "mixed"

    expected_claim = (
        "For the remaining comparisons, `A_vs_C` Poisson deviance is mixed at "
        "`ward_day_all`, `city_day_all`, and `city_month_all`, but is "
        f"`{a_ward_month_label}` at `ward_month_all`; `B_vs_D` Poisson deviance "
        "is mixed at `ward_day_all` and `city_day_all`, but is "
        f"`{b_month_label}` at `city_month_all` and `ward_month_all` "
        "(the effects are small)."
    )
    assert expected_claim in text
    assert "`A_vs_C` and `B_vs_D` are mixed at primary levels" not in text
