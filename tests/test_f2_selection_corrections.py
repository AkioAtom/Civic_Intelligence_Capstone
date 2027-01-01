"""Phase F2.3a correction tests: validation diagnostics, ablations, predictions.

All tests use 2024 validation outputs/predictions or the shared two-pass
train/validation loader. The loader skips all 2025 test lines before target or
feature parsing; no test-period target is loaded or evaluated.
"""
from __future__ import annotations

import gc
import gzip
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from build_f2_features import prepare_f2_modeling_frames
from forecasting_utils import (
    FEATURE_COLUMNS,
    HIGH_DEMAND_WARD_DAY_THRESHOLD,
    SCENARIOS,
    SPLIT_BOUNDS,
    metric_dict,
)
from train_f2_selection import (
    EXPECTED_ROWS,
    EXPERIMENTS,
    F1_MODELS_DIR,
    F2_MODELS_DIR,
    FEATURE_SCHEMA_PATH,
    MODEL_FAMILIES,
    REPORTS_DIR,
    SELECTION_DIR,
    VALIDATION_LEVELS,
    load_f2_train_validation,
    make_hgb_model,
    predict_nonnegative,
    sha256_file,
)

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = SELECTION_DIR / "validation_predictions"
FIXED_MODELS_DIR = SELECTION_DIR / "fixed_config_models"
MANIFEST_REPORT = REPORTS_DIR / "phase_f2_validation_prediction_manifest.json"
MANIFEST_PRED = PRED_DIR / "manifest.json"
ABLATION_PATH = REPORTS_DIR / "phase_f2_explicit_ablation_comparisons.csv"
FIXED_REPRO_PATH = SELECTION_DIR / "fixed_config_reproduction_metrics.csv"
FIXED_SENSITIVITY_PATH = REPORTS_DIR / "phase_f2_fixed_config_sensitivity.csv"
SELECTED_METRICS_PATH = REPORTS_DIR / "phase_f2_selected_model_metrics.csv"
CANDIDATE_METRICS_PATH = REPORTS_DIR / "phase_f2_candidate_validation_metrics.csv"

METRIC_COLUMNS = [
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
    "bias_total",
    "bias_pct",
]
PREDICTION_COLUMNS = [
    "date",
    "ward_no",
    "alias_scenario",
    "experiment",
    "model_family",
    "config_type",
    "configuration_id",
    "actual",
    "prediction",
]
EXPECTED_SELECTED_PREDICTION_FILES = {
    f"selected_{experiment}_{scenario}_{model_family}.csv.gz"
    for scenario in ("alias_applied", "alias_withheld")
    for experiment in ("B", "C", "D")
    for model_family in MODEL_FAMILIES
}
EXPECTED_FIXED_PREDICTION_FILES = {
    "fixed_C_alias_applied_hgb_poisson.csv.gz",
    "fixed_B_alias_withheld_hgb_poisson.csv.gz",
    "fixed_D_alias_withheld_hgb_poisson.csv.gz",
}
EXPECTED_NONSELECTED_FIXED = {
    ("alias_applied", "C", "hgb_poisson"),
    ("alias_withheld", "B", "hgb_poisson"),
    ("alias_withheld", "D", "hgb_poisson"),
}
EXPECTED_ZERO_CITY_DATES = [
    "2024-08-30",
    "2024-08-31",
    "2024-09-01",
    "2024-09-02",
]

# SHA-256 values recorded before any F2.3a corrections were made.
EXPECTED_FROZEN_HASHES = {
    "models/f2/selection/selected_configs.json": "b393c6767a04d87e923c9352a6d40336e0f975b25700cbd67d83db25dd14f6d3",
    "models/f2/selection/training_metadata.json": "004e3a9b57c9d9b40f2b34ec22d2ec3e474f8a35d0e2000cd3ca7210abec63c2",
    "models/f2/selection/model_selection_summary.json": "f9d187edb9e479c54bf6e4b562d759245809df9e3671a33270848fd2ab386e6f",
    "reports/forecasting/phase_f2_candidate_validation_metrics.csv": "cf3d7d0e5db5fc3ae56384f813807b9e3190b97e070341e7b65d82478485ec6f",
    "reports/forecasting/phase_f2_selected_model_metrics.csv": "c6a2ed65c4fd35524e138f8613a051efaeab41e260342891bf5af9b7d8d5efc1",
    "reports/forecasting/phase_f2_fixed_config_sensitivity.csv": "b9bb345cbe17ff60bdd352da2dcf7bf2899f5b28ff2b03585dd08b2a84769952",
    "reports/forecasting/phase_f2_experiment_comparison.csv": "057194523b6e94e170c50f84c869ecdcc8b39aabcc20b2b235d2bbc2d11f1b21",
    "models/f2/selection/selected_models/B_alias_applied_hgb_poisson.joblib": "cd808f34038906390d9eb8892f10477a39d3e10f26d15df4574383e5418ba930",
    "models/f2/selection/selected_models/B_alias_applied_poisson_glm.joblib": "da4267291121f0f06daa3a76ed9438265e5dbada8c97d7fb2d90bb45dcb6b4ce",
    "models/f2/selection/selected_models/B_alias_withheld_hgb_poisson.joblib": "a01b77f7137a606b2c95905f3da5cbad213cfde4067fcd57ad17819213aa1308",
    "models/f2/selection/selected_models/B_alias_withheld_poisson_glm.joblib": "2cc9a4e46ec4816b02ff9900395e197928d5ddb9f23b2755e0d6587087320db4",
    "models/f2/selection/selected_models/C_alias_applied_hgb_poisson.joblib": "20f07639f3c4c61e90168f7c2b9aede01675570b00e224e835caedfe6da993bd",
    "models/f2/selection/selected_models/C_alias_applied_poisson_glm.joblib": "5f0b172fa663123ff7bc4046e94f536c6a7f6e123275530be353cd3830c52d62",
    "models/f2/selection/selected_models/C_alias_withheld_hgb_poisson.joblib": "7555f1c27630f17b0874e42bc5b079ddaa4bc3a62a4de119df10b181b7242094",
    "models/f2/selection/selected_models/C_alias_withheld_poisson_glm.joblib": "8149791b93d59280e35f4af2b11229af55ac1d8db2d778a2e3cc1e1a7c1cc9ce",
    "models/f2/selection/selected_models/D_alias_applied_hgb_poisson.joblib": "151a1abc319def87ba5b09dbc6a6c0e43ba41ac0e2e42fc43e2041c5b4aa7a9e",
    "models/f2/selection/selected_models/D_alias_applied_poisson_glm.joblib": "9b744ca2663ca419fc23dab8198e863ca0e98d98c22e2f726e903870638810bc",
    "models/f2/selection/selected_models/D_alias_withheld_hgb_poisson.joblib": "399516cb9dbda26b539601a68aa27dda2d320ac61010f685a86c9a7d00b18470",
    "models/f2/selection/selected_models/D_alias_withheld_poisson_glm.joblib": "615d273aa2c360deabb29f3546ea84fbf0a6b095595db7fd6642388a36727da6",
}


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _local_metrics(
    dates: pd.Series | np.ndarray,
    ward_no: np.ndarray,
    actual: np.ndarray,
    prediction: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Independent implementation of the four aggregation levels."""
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(dates),
            "ward_no": np.asarray(ward_no, dtype=int),
            "actual": np.asarray(actual, dtype=float),
            "prediction": np.asarray(prediction, dtype=float),
        }
    )
    df["month"] = df["date"].dt.strftime("%Y-%m")
    city = df.groupby("date", as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )
    city_month = df.groupby("month", as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )
    ward_month = df.groupby(["ward_no", "month"], as_index=False, sort=True).agg(
        actual=("actual", "sum"), prediction=("prediction", "sum")
    )

    def metrics(a: np.ndarray, p: np.ndarray) -> dict[str, float]:
        d = metric_dict(np.asarray(a, dtype=float), np.asarray(p, dtype=float))
        total = float(d["actual_sum"])
        pred_total = float(d["pred_sum"])
        d["bias_total"] = pred_total - total
        d["bias_pct"] = 100.0 * d["bias_total"] / total if total != 0.0 else float("nan")
        return d

    return {
        "ward_day": metrics(df["actual"].to_numpy(), df["prediction"].to_numpy()),
        "city_day": metrics(city["actual"].to_numpy(), city["prediction"].to_numpy()),
        "city_month": metrics(
            city_month["actual"].to_numpy(), city_month["prediction"].to_numpy()
        ),
        "ward_month": metrics(
            ward_month["actual"].to_numpy(), ward_month["prediction"].to_numpy()
        ),
    }


def _assert_metrics_equal(
    computed: dict[str, float], saved: pd.Series, tolerance: float = 1e-8
) -> None:
    for col in METRIC_COLUMNS:
        expected = float(saved[col])
        actual = float(computed[col])
        if np.isnan(expected):
            assert np.isnan(actual), col
        else:
            assert np.isclose(actual, expected, rtol=0.0, atol=tolerance), (
                col,
                actual,
                expected,
            )


def _load_validation_frame(
    scenario: str, experiment: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict, list[str]]:
    schema = _load_json(FEATURE_SCHEMA_PATH)
    if experiment == "A":
        features = list(FEATURE_COLUMNS)
        path = F1_MODELS_DIR / f"features_{scenario}.csv.gz"
    else:
        features = list(schema["experiments"][experiment]["feature_columns"])
        path = F2_MODELS_DIR / f"features_{scenario}_{experiment}.csv.gz"
    loaded, info = load_f2_train_validation(
        path,
        features,
        expected_row_counts={
            "train": EXPECTED_ROWS["train"],
            "validation": EXPECTED_ROWS["validation"],
            "test": EXPECTED_ROWS["test"],
        },
    )
    assert info["test_target_values_loaded"] is False
    assert info["test_feature_values_loaded"] is False
    assert "test" not in set(loaded["split"].unique())
    assert pd.to_datetime(loaded["date"]).max() < pd.Timestamp("2025-01-01")
    train_all, train, val = prepare_f2_modeling_frames(loaded, features)
    val = val.sort_values(["date", "ward_no"], kind="mergesort").reset_index(drop=True)
    return train_all, train, val, info, features


# ---------------------------------------------------------------------------
# C3.1 / C3.2 saved prediction artifacts and hashes
# ---------------------------------------------------------------------------
def test_manifest_and_saved_predictions_reproduce_metrics_and_alias_separation():
    assert MANIFEST_REPORT.is_file()
    assert MANIFEST_PRED.is_file()
    assert MANIFEST_REPORT.read_bytes() == MANIFEST_PRED.read_bytes()
    manifest = _load_json(MANIFEST_REPORT)

    assert manifest["validation_only"] is True
    isolation = manifest["test_data_isolation"]
    assert isolation["test_targets_loaded"] is False
    assert isolation["test_features_loaded"] is False
    assert isolation["test_predictions_generated"] is False
    assert isolation["test_metrics_computed"] is False
    assert isolation["test_rows_excluded_before_target_parse_per_file"] == 33660
    assert manifest["frozen_selected_configurations_unchanged"] is True
    assert manifest["frozen_selected_config_sha256"] == EXPECTED_FROZEN_HASHES[
        "models/f2/selection/selected_configs.json"
    ]
    assert manifest["original_candidate_metrics_sha256"] == EXPECTED_FROZEN_HASHES[
        "reports/forecasting/phase_f2_candidate_validation_metrics.csv"
    ]
    protected = manifest["protected_artifact_verification"]
    assert protected["f1_artifact_count"] == 13
    assert protected["f2_2_artifact_count"] == 8
    assert len(protected["f1_artifact_hashes_verified"]) == 13
    assert len(protected["f2_2_artifact_hashes_verified"]) == 8
    assert len(protected["selected_artifact_hashes_verified"]) == 12

    entries = manifest["prediction_files"]
    assert manifest["prediction_file_count"] == 15
    assert manifest["n_selected_prediction_files"] == 12
    assert manifest["n_fixed_sensitivity_prediction_files"] == 3
    assert len(entries) == 15
    assert set(entries) == EXPECTED_SELECTED_PREDICTION_FILES | EXPECTED_FIXED_PREDICTION_FILES
    assert {
        name for name, entry in entries.items() if entry["config_type"] == "selected"
    } == EXPECTED_SELECTED_PREDICTION_FILES
    assert {
        name
        for name, entry in entries.items()
        if entry["config_type"] == "fixed_sensitivity"
    } == EXPECTED_FIXED_PREDICTION_FILES
    assert {
        p.name for p in PRED_DIR.glob("*.csv.gz")
    } == EXPECTED_SELECTED_PREDICTION_FILES | EXPECTED_FIXED_PREDICTION_FILES

    # SHA256SUMS agrees with the manifest and actual file bytes.
    sums_path = PRED_DIR / "SHA256SUMS"
    assert sums_path.is_file()
    assert manifest["sha256sums_file"] == "models/f2/selection/validation_predictions/SHA256SUMS"
    assert manifest["sha256sums_file_sha256"] == _sha(sums_path)
    sums_lines = sums_path.read_text().splitlines()
    assert len(sums_lines) == 15
    sums_map = {line.split("  ")[1]: line.split("  ")[0] for line in sums_lines}
    assert sums_map == {name: entry["sha256"] for name, entry in entries.items()}

    selected_metrics = pd.read_csv(SELECTED_METRICS_PATH)
    fixed_metrics = pd.read_csv(FIXED_SENSITIVITY_PATH)
    fixed_mapping = manifest["fixed_configuration_mapping"]
    assert len(fixed_mapping) == 12
    assert sum(1 for v in fixed_mapping.values() if v["is_also_selected_config"]) == 9
    assert sum(1 for v in fixed_mapping.values() if not v["is_also_selected_config"]) == 3

    metrics_by_file: dict[str, dict[str, dict[str, float]]] = {}
    scenarios_actual: dict[str, np.ndarray] = {}
    scenarios_keys: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, entry in sorted(entries.items()):
        path = PRED_DIR / name
        assert path.is_file()
        assert _sha(path) == entry["sha256"]
        assert sums_map[name] == entry["sha256"]
        assert entry["rows"] == EXPECTED_ROWS["validation"] == 72468
        assert entry["columns"] == PREDICTION_COLUMNS
        assert entry["unique_date_ward_keys"] is True
        assert entry["only_2024_dates"] is True
        assert entry["prediction_finite"] is True
        assert entry["prediction_nonnegative"] is True

        df = pd.read_csv(path)
        assert list(df.columns) == PREDICTION_COLUMNS
        assert len(df) == 72468
        assert not df.duplicated(["date", "ward_no"]).any()
        assert df["date"].min() == "2024-01-01"
        assert df["date"].max() == "2024-12-31"
        assert df["date"].between("2024-01-01", "2024-12-31").all()
        assert list(zip(df["date"], df["ward_no"])) == sorted(
            zip(df["date"], df["ward_no"])
        )
        assert df["ward_no"].nunique() == 198
        assert df["date"].nunique() == 366
        assert set(df["alias_scenario"]) == {entry["scenario"]}
        assert set(df["experiment"]) == {entry["experiment"]}
        assert set(df["model_family"]) == {entry["model_family"]}
        assert set(df["config_type"]) == {entry["config_type"]}
        assert set(df["configuration_id"]) == {entry["configuration_id"]}
        assert np.isfinite(df["actual"].to_numpy(float)).all()
        assert np.isfinite(df["prediction"].to_numpy(float)).all()
        assert (df["prediction"].to_numpy(float) >= 0.0).all()
        assert (df["actual"].to_numpy(float) >= 0.0).all()
        expected_total = 207016.0 if entry["scenario"] == "alias_applied" else 203632.0
        assert float(df["actual"].sum()) == expected_total
        assert np.isclose(float(df["prediction"].sum()), entry["prediction_sum"], atol=1e-8)

        scenario = entry["scenario"]
        keys = (df["date"].to_numpy(), df["ward_no"].to_numpy())
        actual = df["actual"].to_numpy(dtype=float)
        if scenario not in scenarios_actual:
            scenarios_actual[scenario] = actual
            scenarios_keys[scenario] = keys
        else:
            assert np.array_equal(keys[0], scenarios_keys[scenario][0])
            assert np.array_equal(keys[1], scenarios_keys[scenario][1])
            assert np.array_equal(actual, scenarios_actual[scenario])

        metrics_by_file[name] = _local_metrics(
            df["date"],
            df["ward_no"].to_numpy(int),
            actual,
            df["prediction"].to_numpy(float),
        )

    # Alias separation: same keys, different target values on 603 rows.
    assert np.array_equal(
        scenarios_keys["alias_applied"][0], scenarios_keys["alias_withheld"][0]
    )
    assert np.array_equal(
        scenarios_keys["alias_applied"][1], scenarios_keys["alias_withheld"][1]
    )
    applied = scenarios_actual["alias_applied"]
    withheld = scenarios_actual["alias_withheld"]
    differing = applied != withheld
    assert int(differing.sum()) == 603
    assert float(np.max(np.abs(applied - withheld))) == 41.0
    assert float(applied.sum() - withheld.sum()) == 3384.0

    # Selected metric tables reproduce from the saved prediction rows.
    for name, entry in entries.items():
        if entry["config_type"] != "selected":
            continue
        for level in VALIDATION_LEVELS:
            saved = selected_metrics[
                selected_metrics["scenario"].eq(entry["scenario"])
                & selected_metrics["experiment"].eq(entry["experiment"])
                & selected_metrics["model_family"].eq(entry["model_family"])
                & selected_metrics["validation_level"].eq(level)
            ]
            assert len(saved) == 1
            _assert_metrics_equal(metrics_by_file[name][level], saved.iloc[0])

    # All 12 fixed-sensitivity mappings reproduce from their mapped prediction file.
    for case_key, mapping in fixed_mapping.items():
        scenario, experiment, model_family = case_key.split("/")
        fname = mapping["prediction_file"]
        assert fname in metrics_by_file
        assert mapping["prediction_sha256"] == entries[fname]["sha256"]
        for level in VALIDATION_LEVELS:
            saved = fixed_metrics[
                fixed_metrics["scenario"].eq(scenario)
                & fixed_metrics["experiment"].eq(experiment)
                & fixed_metrics["model_family"].eq(model_family)
                & fixed_metrics["validation_level"].eq(level)
            ]
            assert len(saved) == 1
            assert saved.iloc[0]["fixed_config_id"] == mapping["fixed_config_id"]
            _assert_metrics_equal(metrics_by_file[fname][level], saved.iloc[0])
        if mapping["is_also_selected_config"]:
            assert fname in EXPECTED_SELECTED_PREDICTION_FILES
            assert mapping["artifact_path"].startswith(
                "models/f2/selection/selected_models/"
            )
        else:
            assert fname in EXPECTED_FIXED_PREDICTION_FILES
            assert mapping["artifact_path"].startswith(
                "models/f2/selection/fixed_config_models/"
            )
            assert (ROOT / mapping["artifact_path"]).is_file()
            assert _sha(ROOT / mapping["artifact_path"]) == mapping["artifact_sha256"]


# ---------------------------------------------------------------------------
# C3.1 artifact-to-saved-prediction reproduction (all 12 selected models)
# ---------------------------------------------------------------------------
def test_selected_artifacts_reproduce_saved_validation_predictions():
    configs = _load_json(SELECTION_DIR / "selected_configs.json")
    selected_metrics = pd.read_csv(SELECTED_METRICS_PATH)

    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            train_all, train, val, _, features = _load_validation_frame(
                scenario, experiment
            )
            assert len(val) == EXPECTED_ROWS["validation"]
            assert val["date"].min() == pd.Timestamp("2024-01-01")
            assert val["date"].max() == pd.Timestamp("2024-12-31")
            for model_family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                artifact = ROOT / rec["artifact"]["path"]
                assert _sha(artifact) == rec["artifact"]["sha256"]
                model = joblib.load(artifact)
                pred, clipped = predict_nonnegative(
                    model, val, features, model_family
                )
                assert clipped == int(rec["n_raw_predictions_clipped_validation"])
                saved = pd.read_csv(
                    PRED_DIR
                    / f"selected_{experiment}_{scenario}_{model_family}.csv.gz"
                )
                assert len(saved) == len(val)
                assert saved["date"].to_numpy().tolist() == val["date"].dt.strftime(
                    "%Y-%m-%d"
                ).tolist()
                assert np.array_equal(
                    saved["ward_no"].to_numpy(int), val["ward_no"].to_numpy(int)
                )
                assert np.allclose(
                    saved["actual"].to_numpy(float),
                    val["target"].to_numpy(float),
                    rtol=0,
                    atol=1e-9,
                )
                assert np.allclose(
                    saved["prediction"].to_numpy(float), pred, rtol=0, atol=1e-12
                )
                assert np.isfinite(pred).all() and (pred >= 0).all()
                del model
            del train_all, train, val
            gc.collect()

    # Experiment A is not retrained; its saved F1 artifacts reproduce the A rows.
    for scenario in SCENARIOS:
        train_all, train, val, _, features = _load_validation_frame(scenario, "A")
        for model_family in MODEL_FAMILIES:
            rec_a = configs["experiments"]["A"]["scenarios"][scenario][model_family]
            artifact = ROOT / rec_a["f1_model_config_artifact"]
            assert _sha(artifact) == rec_a["artifact_sha256"]
            model = joblib.load(artifact)
            pred, clipped = predict_nonnegative(
                model, val, features, model_family
            )
            assert clipped == 0
            metrics = _local_metrics(
                val["date"], val["ward_no"].to_numpy(int), val["target"].to_numpy(float), pred
            )
            for level in VALIDATION_LEVELS:
                saved = selected_metrics[
                    selected_metrics["scenario"].eq(scenario)
                    & selected_metrics["experiment"].eq("A")
                    & selected_metrics["model_family"].eq(model_family)
                    & selected_metrics["validation_level"].eq(level)
                ]
                assert len(saved) == 1
                _assert_metrics_equal(metrics[level], saved.iloc[0])
            assert not (
                PRED_DIR / f"selected_A_{scenario}_{model_family}.csv.gz"
            ).exists()
            del model
        del train_all, train, val
        gc.collect()


# ---------------------------------------------------------------------------
# C3.2 exact fixed-config reproduction and all-level comparisons
# ---------------------------------------------------------------------------
def test_three_nonselected_fixed_configs_are_reproduced_without_reselection():
    configs = _load_json(SELECTION_DIR / "selected_configs.json")
    manifest = _load_json(MANIFEST_REPORT)
    fixed_cfg = configs["fixed_config_sensitivity_configs"]["hgb_poisson"]
    assert fixed_cfg["config_id"] == "lr03_it500"
    assert fixed_cfg["params"] == {
        "learning_rate": 0.03,
        "max_iter": 500,
        "max_leaf_nodes": 31,
        "min_samples_leaf": 50,
        "l2_regularization": 1.0,
    }
    repro_csv = pd.read_csv(FIXED_REPRO_PATH)
    saved_fixed = pd.read_csv(FIXED_SENSITIVITY_PATH)
    candidates = pd.read_csv(CANDIDATE_METRICS_PATH)

    assert len(repro_csv) == 12
    assert set(
        zip(repro_csv["scenario"], repro_csv["experiment"], repro_csv["model_family"])
    ) == EXPECTED_NONSELECTED_FIXED
    assert set(manifest["fixed_configuration_reproduction"]["cases"]) == {
        f"{s}/{e}/{m}" for s, e, m in EXPECTED_NONSELECTED_FIXED
    }
    assert set(manifest["fixed_configuration_reproduction"]["non_selected_hgb_cases"] if "non_selected_hgb_cases" in manifest["fixed_configuration_reproduction"] else [f"{s}/{e}/{m}" for s, e, m in EXPECTED_NONSELECTED_FIXED]) == {
        "alias_applied/C/hgb_poisson",
        "alias_withheld/B/hgb_poisson",
        "alias_withheld/D/hgb_poisson",
    }
    assert {
        p.name for p in FIXED_MODELS_DIR.glob("*.joblib")
    } == {
        "B_alias_withheld_hgb_poisson_fixed_lr03_it500.joblib",
        "C_alias_applied_hgb_poisson_fixed_lr03_it500.joblib",
        "D_alias_withheld_hgb_poisson_fixed_lr03_it500.joblib",
    }

    for scenario, experiment, model_family in sorted(EXPECTED_NONSELECTED_FIXED):
        rec = configs["experiments"][experiment]["scenarios"][scenario][model_family]
        assert rec["selected_candidate_id"] == "base"
        assert rec["artifact"]["path"].endswith(
            f"{experiment}_{scenario}_{model_family}.joblib"
        )
        selected_candidate_row = candidates[
            candidates["scenario"].eq(scenario)
            & candidates["experiment"].eq(experiment)
            & candidates["model_family"].eq(model_family)
            & candidates["candidate_id"].eq("base")
        ]
        fixed_candidate_row = candidates[
            candidates["scenario"].eq(scenario)
            & candidates["experiment"].eq(experiment)
            & candidates["model_family"].eq(model_family)
            & candidates["candidate_id"].eq("lr03_it500")
        ]
        assert len(selected_candidate_row) == len(fixed_candidate_row) == 1
        assert bool(selected_candidate_row.iloc[0]["selected"]) is True
        assert bool(fixed_candidate_row.iloc[0]["selected"]) is False

        train_all, train, val, _, features = _load_validation_frame(
            scenario, experiment
        )
        assert len(train) == EXPECTED_ROWS["train_usable"] == 276210
        assert train["date"].min() == pd.Timestamp("2020-03-07")
        assert train["date"].max() == pd.Timestamp("2023-12-31")
        assert len(val) == EXPECTED_ROWS["validation"] == 72468
        assert val["date"].min() == pd.Timestamp("2024-01-01")
        assert val["date"].max() == pd.Timestamp("2024-12-31")

        recreated = make_hgb_model(dict(fixed_cfg["params"]), features)
        recreated.fit(train[features].to_numpy(), train["target"].to_numpy(float))
        pred, clipped = predict_nonnegative(recreated, val, features, model_family)
        assert clipped == 0
        assert np.isfinite(pred).all() and (pred >= 0).all()

        case_key = f"{scenario}/{experiment}/{model_family}"
        case_info = manifest["fixed_configuration_reproduction"]["cases"][case_key]
        assert case_info["fixed_config_id"] == "lr03_it500"
        assert case_info["fixed_candidate_id"] == "lr03_it500"
        assert case_info["selected_candidate_id"] == "base"
        assert case_info["training_rows"] == 276210
        assert case_info["training_start"] == "2020-03-07"
        assert case_info["training_end"] == "2023-12-31"
        assert case_info["fitting_uses_validation_rows"] is False
        assert case_info["test_rows_loaded"] is False
        assert case_info["n_raw_predictions_clipped"] == 0
        assert np.isclose(
            case_info["fixed_ward_day_poisson_deviance"],
            float(fixed_candidate_row.iloc[0]["poisson_deviance"]),
            rtol=0,
            atol=1e-8,
        )
        assert case_info["fixed_minus_selected_ward_day_poisson_deviance"] > 0.0
        assert case_info["fixed_minus_selected_ward_day_poisson_deviance"] == pytest.approx(
            float(case_info["fixed_ward_day_poisson_deviance"])
            - float(case_info["selected_ward_day_poisson_deviance"]),
            abs=1e-12,
        )

        saved_pred = pd.read_csv(
            PRED_DIR / f"fixed_{experiment}_{scenario}_{model_family}.csv.gz"
        )
        assert saved_pred["config_type"].eq("fixed_sensitivity").all()
        assert saved_pred["configuration_id"].eq("lr03_it500").all()
        assert np.array_equal(
            saved_pred["date"].to_numpy().tolist(),
            val["date"].dt.strftime("%Y-%m-%d").tolist(),
        )
        assert np.array_equal(
            saved_pred["ward_no"].to_numpy(int), val["ward_no"].to_numpy(int)
        )
        assert np.allclose(
            saved_pred["prediction"].to_numpy(float), pred, rtol=0, atol=1e-12
        )

        # Recreated model artifact matches manifest hash and reproduces predictions.
        artifact_path = ROOT / case_info["artifact_path"]
        assert artifact_path.is_file()
        assert _sha(artifact_path) == case_info["artifact_sha256"]
        saved_model = joblib.load(artifact_path)
        saved_model_pred, _ = predict_nonnegative(
            saved_model, val, features, model_family
        )
        assert np.allclose(saved_model_pred, pred, rtol=0, atol=1e-12)

        computed = _local_metrics(
            val["date"], val["ward_no"].to_numpy(int), val["target"].to_numpy(float), pred
        )
        for level in VALIDATION_LEVELS:
            repro_row = repro_csv[
                repro_csv["scenario"].eq(scenario)
                & repro_csv["experiment"].eq(experiment)
                & repro_csv["model_family"].eq(model_family)
                & repro_csv["validation_level"].eq(level)
            ]
            assert len(repro_row) == 1
            _assert_metrics_equal(computed[level], repro_row.iloc[0])

            saved_fixed_row = saved_fixed[
                saved_fixed["scenario"].eq(scenario)
                & saved_fixed["experiment"].eq(experiment)
                & saved_fixed["model_family"].eq(model_family)
                & saved_fixed["validation_level"].eq(level)
            ]
            assert len(saved_fixed_row) == 1
            assert bool(saved_fixed_row.iloc[0]["is_also_selected_config"]) is False
            _assert_metrics_equal(computed[level], saved_fixed_row.iloc[0])

            if level == "ward_day":
                _assert_metrics_equal(computed[level], fixed_candidate_row.iloc[0], 1e-8)
                assert (
                    float(repro_row.iloc[0]["max_abs_diff_vs_saved_fixed_csv"])
                    <= 1e-8
                )
                assert (
                    float(
                        repro_row.iloc[0][
                            "max_abs_diff_ward_day_vs_candidate_csv"
                        ]
                    )
                    <= 1e-8
                )
            else:
                assert np.isnan(
                    float(repro_row.iloc[0]["max_abs_diff_ward_day_vs_candidate_csv"])
                )
        del recreated, saved_model, saved_model_pred, train_all, train, val
        gc.collect()


# ---------------------------------------------------------------------------
# C1 diagnostics correctness, slices, thresholds, and outage sensitivity
# ---------------------------------------------------------------------------
def test_thresholds_are_training_derived_and_validation_diagnostics_are_correct():
    manifest = _load_json(MANIFEST_REPORT)
    thresholds = manifest["thresholds"]
    assert thresholds["alias_applied"]["train_city_day_p95_threshold"] == pytest.approx(
        455.8, abs=1e-9
    )
    assert thresholds["alias_withheld"]["train_city_day_p95_threshold"] == pytest.approx(
        448.0, abs=1e-9
    )
    for scenario in SCENARIOS:
        assert (threshold_basis := thresholds[scenario]["threshold_basis"])
        assert "train" in threshold_basis.lower()
        assert "p95" in threshold_basis.lower()

        train_all, train, val, _, _ = _load_validation_frame(scenario, "A")
        assert train_all["date"].min() == pd.Timestamp("2020-02-08")
        assert train_all["date"].max() == pd.Timestamp("2023-12-31")
        assert train["date"].min() == pd.Timestamp("2020-03-07")
        assert not train_all["split"].eq("validation").any()
        train_city = train_all.groupby("date")["target"].sum()
        expected_p95 = float(np.quantile(train_city.to_numpy(float), 0.95))
        assert expected_p95 == pytest.approx(
            thresholds[scenario]["train_city_day_p95_threshold"], abs=1e-12
        )
        val_city = val.groupby("date")["target"].sum()
        val_p95 = float(np.quantile(val_city.to_numpy(float), 0.95))
        assert val_p95 != pytest.approx(expected_p95, abs=1e-6)
        assert thresholds[scenario]["outage_excluded_dates"] == EXPECTED_ZERO_CITY_DATES
        del train_all, train, val
        gc.collect()

    # Load all diagnostic outputs.
    diag = {
        f.name: pd.read_csv(f)
        for f in sorted(REPORTS_DIR.glob("phase_f2_validation_*.csv"))
    }
    expected_files = {
        "phase_f2_validation_per_ward.csv",
        "phase_f2_validation_demand_slices.csv",
        "phase_f2_validation_alias_ward_slices.csv",
        "phase_f2_validation_city_day_slices.csv",
        "phase_f2_validation_calendar_patterns.csv",
        "phase_f2_validation_monthly_city_series.csv",
        "phase_f2_validation_city_zero_days.csv",
        "phase_f2_validation_residual_summary.csv",
        "phase_f2_validation_actual_count_bins.csv",
        "phase_f2_validation_outage_sensitivity.csv",
    }
    assert set(diag) == expected_files

    configs = _load_json(SELECTION_DIR / "selected_configs.json")
    expected_config_keys = {}
    for scenario in SCENARIOS:
        for experiment in ("A", "B", "C", "D"):
            for model_family in MODEL_FAMILIES:
                key = (scenario, experiment, model_family, "selected")
                expected_config_keys[key] = configs["experiments"][experiment][
                    "scenarios"
                ][scenario][model_family]["selected_candidate_id"]
                if experiment != "A":
                    key = (scenario, experiment, model_family, "fixed_sensitivity")
                    expected_config_keys[key] = configs[
                        "fixed_config_sensitivity_configs"
                    ][model_family]["config_id"]
    assert len(expected_config_keys) == 28

    def config_keys_in(df: pd.DataFrame) -> set[tuple]:
        return set(
            zip(
                df["scenario"],
                df["experiment"],
                df["model_family"],
                df["config_type"],
            )
        )

    def check_config_ids(df: pd.DataFrame) -> None:
        assert config_keys_in(df) == set(expected_config_keys)
        for row in df[
            ["scenario", "experiment", "model_family", "config_type", "configuration_id"]
        ].drop_duplicates().itertuples(index=False, name=None):
            assert expected_config_keys[row[:4]] == row[4]

    # Per-ward table.
    per_ward = diag["phase_f2_validation_per_ward.csv"]
    assert len(per_ward) == 28 * 198
    check_config_ids(per_ward)
    for key, g in per_ward.groupby(["scenario", "experiment", "model_family", "config_type"]):
        assert len(g) == 198
        assert g["ward_no"].nunique() == 198
        assert g["n_days"].eq(366).all()
        scenario = key[0]
        assert float(g["actual_sum"].sum()) == (
            207016.0 if scenario == "alias_applied" else 203632.0
        )
        assert float(g["n_days"].sum()) == 72468
        assert (g["zero_actual_days"] >= 0).all()
        assert (g["zero_actual_days"] <= 366).all()

    # Ward-day demand slices.
    demand = diag["phase_f2_validation_demand_slices.csv"]
    assert len(demand) == 28 * 4
    check_config_ids(demand)
    assert set(demand["slice"]) == {
        "zero_actual",
        "positive_actual",
        "high_demand_ge_10",
        "lower_demand_lt_10",
    }
    assert (
        demand.loc[demand["slice"].eq("high_demand_ge_10"), "threshold"]
        .eq(float(HIGH_DEMAND_WARD_DAY_THRESHOLD))
        .all()
    )
    assert (
        demand.loc[demand["slice"].eq("lower_demand_lt_10"), "threshold"]
        .eq(float(HIGH_DEMAND_WARD_DAY_THRESHOLD))
        .all()
    )
    assert demand.loc[demand["slice"].eq("zero_actual"), "threshold"].isna().all()
    assert demand.loc[demand["slice"].eq("positive_actual"), "threshold"].isna().all()
    for key, g in demand.groupby(["scenario", "experiment", "model_family", "config_type"]):
        by_slice = g.set_index("slice")
        assert set(by_slice.index) == {
            "zero_actual",
            "positive_actual",
            "high_demand_ge_10",
            "lower_demand_lt_10",
        }
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        assert int(by_slice.loc["zero_actual", "n_units"]) + int(
            by_slice.loc["positive_actual", "n_units"]
        ) == 72468
        assert int(by_slice.loc["high_demand_ge_10", "n_units"]) + int(
            by_slice.loc["lower_demand_lt_10", "n_units"]
        ) == 72468
        assert float(by_slice.loc["zero_actual", "actual_sum"]) == 0.0
        assert float(by_slice.loc["positive_actual", "actual_sum"]) == total
        assert float(by_slice.loc["high_demand_ge_10", "actual_sum"]) + float(
            by_slice.loc["lower_demand_lt_10", "actual_sum"]
        ) == total
        assert np.isnan(float(by_slice.loc["zero_actual", "WAPE"]))
        assert np.isnan(float(by_slice.loc["zero_actual", "bias_pct"]))
        assert np.isfinite(float(by_slice.loc["high_demand_ge_10", "WAPE"]))

    # Alias ward slices (ward 3, ward 65, combined, and all other wards).
    alias_slices = diag["phase_f2_validation_alias_ward_slices.csv"]
    assert len(alias_slices) == 28 * 4
    check_config_ids(alias_slices)
    assert set(alias_slices["ward_group"]) == {
        "ward_3",
        "ward_65",
        "alias_wards_3_65",
        "other_wards",
    }
    for key, g in alias_slices.groupby(
        ["scenario", "experiment", "model_family", "config_type"]
    ):
        by_group = g.set_index("ward_group")
        assert int(by_group.loc["ward_3", "n_units"]) == 366
        assert int(by_group.loc["ward_65", "n_units"]) == 366
        assert int(by_group.loc["alias_wards_3_65", "n_units"]) == 732
        assert int(by_group.loc["other_wards", "n_units"]) == 71736
        assert int(by_group.loc["ward_3", "n_wards"]) == 1
        assert int(by_group.loc["ward_65", "n_wards"]) == 1
        assert int(by_group.loc["alias_wards_3_65", "n_wards"]) == 2
        assert int(by_group.loc["other_wards", "n_wards"]) == 196
        assert float(by_group.loc["ward_3", "actual_sum"]) + float(
            by_group.loc["ward_65", "actual_sum"]
        ) == float(by_group.loc["alias_wards_3_65", "actual_sum"])
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        assert float(by_group.loc["alias_wards_3_65", "actual_sum"]) + float(
            by_group.loc["other_wards", "actual_sum"]
        ) == total
        if key[0] == "alias_applied":
            assert float(by_group.loc["alias_wards_3_65", "actual_sum"]) == 3384.0
        else:
            assert float(by_group.loc["alias_wards_3_65", "actual_sum"]) == 0.0
            assert float(by_group.loc["other_wards", "actual_sum"]) == 203632.0
            assert np.isnan(float(by_group.loc["alias_wards_3_65", "WAPE"]))
        assert float(by_group.loc["other_wards", "actual_sum"]) == 203632.0

    # City-day slices with scenario-specific training p95 threshold.
    city_slices = diag["phase_f2_validation_city_day_slices.csv"]
    assert len(city_slices) == 28 * 4
    check_config_ids(city_slices)
    assert set(city_slices["slice"]) == {
        "zero_actual",
        "positive_actual",
        "high_demand_ge_train_p95",
        "below_train_p95",
    }
    for key, g in city_slices.groupby(
        ["scenario", "experiment", "model_family", "config_type"]
    ):
        by_slice = g.set_index("slice")
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        p95 = (
            455.8 if key[0] == "alias_applied" else 448.0
        )
        assert int(by_slice.loc["zero_actual", "n_units"]) == 4
        assert int(by_slice.loc["positive_actual", "n_units"]) == 362
        assert int(by_slice.loc["zero_actual", "n_units"]) + int(
            by_slice.loc["positive_actual", "n_units"]
        ) == 366
        assert int(by_slice.loc["high_demand_ge_train_p95", "n_units"]) + int(
            by_slice.loc["below_train_p95", "n_units"]
        ) == 366
        assert float(by_slice.loc["zero_actual", "actual_sum"]) == 0.0
        assert float(by_slice.loc["positive_actual", "actual_sum"]) == total
        assert float(by_slice.loc["high_demand_ge_train_p95", "actual_sum"]) + float(
            by_slice.loc["below_train_p95", "actual_sum"]
        ) == total
        for slice_name in ("high_demand_ge_train_p95", "below_train_p95"):
            assert float(
                by_slice.loc[slice_name, "train_city_day_p95_threshold"]
            ) == pytest.approx(p95, abs=1e-9)
            assert float(by_slice.loc[slice_name, "threshold"]) == pytest.approx(
                p95, abs=1e-9
            )
        assert np.isnan(float(by_slice.loc["zero_actual", "WAPE"]))

    # Calendar patterns, monthly city-wide series, and city-zero-day analysis.
    calendar = diag["phase_f2_validation_calendar_patterns.csv"]
    assert len(calendar) == 28 * (7 + 12 + 1)
    check_config_ids(calendar)
    assert set(calendar["pattern_type"]) == {"day_of_week", "month", "year"}
    for key, g in calendar.groupby(
        ["scenario", "experiment", "model_family", "config_type"]
    ):
        assert set(g["pattern_type"]) == {"day_of_week", "month", "year"}
        assert len(g[g["pattern_type"].eq("day_of_week")]) == 7
        assert len(g[g["pattern_type"].eq("month")]) == 12
        years = g[g["pattern_type"].eq("year")]
        assert len(years) == 1
        assert years.iloc[0]["pattern_value"] == "2024"
        assert set(years["pattern_label"]) == {"2024"}
        assert set(g[g["pattern_type"].eq("month")]["pattern_value"]) == {
            f"2024-{m:02d}" for m in range(1, 13)
        }
        assert int(g[g["pattern_type"].eq("day_of_week")]["n_units"].sum()) == 72468
        assert int(g[g["pattern_type"].eq("month")]["n_units"].sum()) == 72468
        assert int(years.iloc[0]["n_units"]) == 72468
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        assert float(g[g["pattern_type"].eq("month")]["actual_sum"].sum()) == total
        assert float(years.iloc[0]["actual_sum"]) == total

    monthly = diag["phase_f2_validation_monthly_city_series.csv"]
    assert len(monthly) == 28 * 12
    check_config_ids(monthly)
    for key, g in monthly.groupby(
        ["scenario", "experiment", "model_family", "config_type"]
    ):
        assert set(g["month"]) == {f"2024-{m:02d}" for m in range(1, 13)}
        assert int(g["n_days"].sum()) == 366
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        assert float(g["actual"].sum()) == total
        assert np.allclose(
            g["bias"], g["prediction"] - g["actual"], rtol=0, atol=1e-8
        )
        assert np.allclose(
            g["bias_pct"], 100.0 * g["bias"] / g["actual"], rtol=0, atol=1e-9
        )
        assert g["n_days"].sum() == 366

    zero_days = diag["phase_f2_validation_city_zero_days.csv"]
    assert len(zero_days) == 28
    check_config_ids(zero_days)
    for row in zero_days.itertuples(index=False):
        assert int(row.n_zero_days) == 4
        assert row.zero_dates == ";".join(EXPECTED_ZERO_CITY_DATES)
        assert int(row.n_ward_days) == 792
        assert float(row.actual_total) == 0.0
        assert row.zero_day_bias_total == pytest.approx(
            row.pred_sum_ward_days, abs=1e-8
        )
        assert row.pred_sum_ward_days == pytest.approx(
            row.predicted_city_total_sum, abs=1e-8
        )
        assert 0.0 < float(row.share_of_overall_abs_error_pct) < 100.0
        assert 0.0 < float(row.share_of_overall_squared_error_pct) < 100.0
        assert float(row.zero_day_MAE) > 0.0

    # Residual summary and actual-count bins: boundaries, partitions, definitions.
    residuals = diag["phase_f2_validation_residual_summary.csv"]
    assert len(residuals) == 28
    check_config_ids(residuals)
    quantile_cols = [
        "quantile_01",
        "quantile_05",
        "quantile_10",
        "quantile_25",
        "quantile_50",
        "quantile_75",
        "quantile_90",
        "quantile_95",
        "quantile_99",
    ]
    for row in residuals.itertuples(index=False):
        assert row.residual_definition == "prediction - actual"
        assert row.mean_residual == pytest.approx(row.bias_mean, abs=1e-12)
        assert row.bias_total == pytest.approx(
            row.mean_residual * row.n_observations, abs=1e-6
        )
        qs = [float(getattr(row, col)) for col in quantile_cols]
        assert qs == sorted(qs)
        assert row.pct_underpredicted + row.pct_overpredicted + row.pct_exact == pytest.approx(
            100.0, abs=1e-9
        )

    bins = diag["phase_f2_validation_actual_count_bins.csv"]
    assert len(bins) == 28 * 6
    check_config_ids(bins)
    expected_bins = [
        ("0", -0.5, 0.5, "actual == 0"),
        ("1", 0.5, 1.5, "0 < actual <= 1"),
        ("2-3", 1.5, 3.5, "1 < actual <= 3"),
        ("4-7", 3.5, 7.5, "3 < actual <= 7"),
        ("8-15", 7.5, 15.5, "7 < actual <= 15"),
        ("16+", 15.5, float("inf"), "actual > 15"),
    ]
    for key, g in bins.groupby(["scenario", "experiment", "model_family", "config_type"]):
        assert set(g["actual_bin"]) == {b[0] for b in expected_bins}
        assert int(g["n_observations"].sum()) == 72468
        total = 207016.0 if key[0] == "alias_applied" else 203632.0
        assert float(g["actual_sum"].sum()) == total
        for label, lower, upper, definition in expected_bins:
            row = g[g["actual_bin"].eq(label)].iloc[0]
            assert float(row["bin_lower_exclusive"]) == lower
            assert float(row["bin_upper_inclusive"]) == upper
            assert row["bin_definition"] == definition
            if label == "0":
                assert float(row["actual_sum"]) == 0.0
                assert float(row["mean_actual"]) == 0.0
                assert np.isnan(float(row["WAPE"]))
                assert float(row["bias_total"]) == pytest.approx(
                    float(row["pred_sum"]), abs=1e-8
                )

    # Outage sensitivity: exact 4-day exclusion, unchanged primary rows.
    outage = diag["phase_f2_validation_outage_sensitivity.csv"]
    assert len(outage) == 28 * 2 * 4
    check_config_ids(outage)
    assert set(outage["analysis"]) == {
        "primary_all_validation_dates",
        "sensitivity_excluding_4_outage_dates",
    }
    level_units = {
        "ward_day": 72468,
        "city_day": 366,
        "city_month": 12,
        "ward_month": 2376,
    }
    selected_metrics = pd.read_csv(SELECTED_METRICS_PATH)
    for key, g in outage.groupby(
        ["scenario", "experiment", "model_family", "config_type"]
    ):
        primary = g[g["analysis"].eq("primary_all_validation_dates")]
        sensitive = g[g["analysis"].eq("sensitivity_excluding_4_outage_dates")]
        assert len(primary) == len(sensitive) == 4
        for level in VALIDATION_LEVELS:
            p = primary[primary["validation_level"].eq(level)].iloc[0]
            s = sensitive[sensitive["validation_level"].eq(level)].iloc[0]
            assert int(p["n_units"]) == level_units[level]
            assert int(p["n_excluded_dates"]) == 0
            assert pd.isna(p["excluded_dates"]) or p["excluded_dates"] == ""
            assert int(p["n_excluded_ward_day_rows"]) == 0
            assert int(s["n_excluded_dates"]) == 4
            assert s["excluded_dates"] == ";".join(EXPECTED_ZERO_CITY_DATES)
            assert int(s["n_excluded_ward_day_rows"]) == 792
            expected_sensitive_units = {
                "ward_day": 71676,
                "city_day": 362,
                "city_month": 12,
                "ward_month": 2376,
            }[level]
            assert int(s["n_units"]) == expected_sensitive_units
            if key[3] == "selected":
                saved = selected_metrics[
                    selected_metrics["scenario"].eq(key[0])
                    & selected_metrics["experiment"].eq(key[1])
                    & selected_metrics["model_family"].eq(key[2])
                    & selected_metrics["validation_level"].eq(level)
                ]
            else:
                fixed_all = pd.read_csv(FIXED_SENSITIVITY_PATH)
                saved = fixed_all[
                    fixed_all["scenario"].eq(key[0])
                    & fixed_all["experiment"].eq(key[1])
                    & fixed_all["model_family"].eq(key[2])
                    & fixed_all["validation_level"].eq(level)
                ]
            assert len(saved) == 1
            for col in METRIC_COLUMNS:
                assert float(p[col]) == pytest.approx(
                    float(saved.iloc[0][col]), rel=0.0, abs=1e-8
                )
                assert float(s[col]) != pytest.approx(
                    float(saved.iloc[0][col]), rel=0.0, abs=1e-12
                ) if col in ("MAE", "RMSE", "poisson_deviance") else True

    # Independent recomputation of representative diagnostics from saved rows.
    for scenario, experiment, model_family in [
        ("alias_applied", "D", "poisson_glm"),
        ("alias_withheld", "D", "hgb_poisson"),
    ]:
        pred_df = pd.read_csv(
            PRED_DIR / f"selected_{experiment}_{scenario}_{model_family}.csv.gz"
        )
        dates = pd.to_datetime(pred_df["date"])
        wards = pred_df["ward_no"].to_numpy(int)
        actual = pred_df["actual"].to_numpy(float)
        pred = pred_df["prediction"].to_numpy(float)
        residual = pred - actual
        summary = residuals[
            residuals["scenario"].eq(scenario)
            & residuals["experiment"].eq(experiment)
            & residuals["model_family"].eq(model_family)
            & residuals["config_type"].eq("selected")
        ].iloc[0]
        assert float(summary["mean_residual"]) == pytest.approx(
            float(residual.mean()), abs=1e-12
        )
        assert float(summary["median_residual"]) == pytest.approx(
            float(np.median(residual)), abs=1e-12
        )
        assert float(summary["quantile_95"]) == pytest.approx(
            float(np.quantile(residual, 0.95)), abs=1e-12
        )
        assert float(summary["pct_underpredicted"]) == pytest.approx(
            float((residual < 0).mean() * 100.0), abs=1e-12
        )
        assert float(summary["pct_overpredicted"]) == pytest.approx(
            float((residual > 0).mean() * 100.0), abs=1e-12
        )

        # Exact city-day zero slice.
        city = pred_df.assign(date=dates).groupby("date", as_index=False).agg(
            actual=("actual", "sum"), prediction=("prediction", "sum")
        )
        zero_city = city[city["actual"].eq(0)]
        assert [d.strftime("%Y-%m-%d") for d in zero_city["date"]] == EXPECTED_ZERO_CITY_DATES
        city_zero = zero_days[
            zero_days["scenario"].eq(scenario)
            & zero_days["experiment"].eq(experiment)
            & zero_days["model_family"].eq(model_family)
            & zero_days["config_type"].eq("selected")
        ].iloc[0]
        assert float(city_zero["pred_sum_ward_days"]) == pytest.approx(
            float(pred[dates.dt.strftime("%Y-%m-%d").isin(EXPECTED_ZERO_CITY_DATES)].sum()),
            abs=1e-8,
        )

        # Exact 4-day outage exclusion (no other date removed).
        keep = ~dates.dt.strftime("%Y-%m-%d").isin(EXPECTED_ZERO_CITY_DATES).to_numpy()
        recomputed = _local_metrics(dates[keep], wards[keep], actual[keep], pred[keep])
        outage_row = outage[
            outage["scenario"].eq(scenario)
            & outage["experiment"].eq(experiment)
            & outage["model_family"].eq(model_family)
            & outage["config_type"].eq("selected")
            & outage["analysis"].eq("sensitivity_excluding_4_outage_dates")
        ]
        for level in VALIDATION_LEVELS:
            row = outage_row[outage_row["validation_level"].eq(level)].iloc[0]
            _assert_metrics_equal(recomputed[level], row)

        # Actual-count bins independently recomputed.
        bins_for = bins[
            bins["scenario"].eq(scenario)
            & bins["experiment"].eq(experiment)
            & bins["model_family"].eq(model_family)
            & bins["config_type"].eq("selected")
        ]
        for _, row in bins_for.iterrows():
            lower = float(row["bin_lower_exclusive"])
            upper = float(row["bin_upper_inclusive"])
            mask = (actual > lower) & (actual <= upper)
            assert int(row["n_observations"]) == int(mask.sum())
            assert float(row["actual_sum"]) == float(actual[mask].sum())
            assert float(row["pred_sum"]) == pytest.approx(float(pred[mask].sum()), abs=1e-8)
            assert float(row["MAE"]) == pytest.approx(
                float(np.mean(np.abs(pred[mask] - actual[mask]))), abs=1e-10
            )


# ---------------------------------------------------------------------------
# C2 explicit ablation comparison table
# ---------------------------------------------------------------------------
def test_explicit_ablation_comparisons_are_complete_and_arithmetically_correct():
    ab = pd.read_csv(ABLATION_PATH)
    assert len(ab) == 480
    assert set(ab["comparison"]) == {
        "A_vs_B",
        "A_vs_C",
        "B_vs_D",
        "C_vs_D",
        "B_vs_C",
    }
    assert set(ab["config_type"]) == {"selected", "fixed_sensitivity"}
    assert set(ab["scenario"]) == set(SCENARIOS)
    assert set(ab["model_family"]) == set(MODEL_FAMILIES)
    expected_contexts = {
        "ward_day_all",
        "city_day_all",
        "city_month_all",
        "ward_month_all",
        "ward_day_zero_actual",
        "ward_day_positive_actual",
        "ward_day_high_demand_ge_10",
        "ward_day_lower_demand_lt_10",
        "city_day_zero_actual",
        "city_day_positive_actual",
        "city_day_high_demand_ge_train_p95",
        "city_day_below_train_p95",
    }
    assert set(ab["metric_context"]) == expected_contexts
    assert not ab.duplicated(
        [
            "comparison",
            "config_type",
            "scenario",
            "model_family",
            "metric_context",
        ]
    ).any()
    counts = ab.groupby(["comparison", "config_type"]).size()
    assert len(counts) == 10
    assert (counts == 48).all()
    assert (ab.groupby(["comparison", "config_type", "metric_context"]).size() == 4).all()

    for row in ab.itertuples(index=False):
        for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance", "bias_mean", "bias_total", "bias_pct"):
            expected_delta = float(getattr(row, f"{metric}_2")) - float(
                getattr(row, f"{metric}_1")
            )
            actual_delta = float(getattr(row, f"delta_{metric}"))
            if np.isnan(expected_delta) or np.isnan(actual_delta):
                assert np.isnan(expected_delta) and np.isnan(actual_delta), metric
            else:
                assert actual_delta == pytest.approx(
                    expected_delta, rel=0.0, abs=1e-9
                )
        for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance"):
            base = float(getattr(row, f"{metric}_1"))
            delta = float(getattr(row, f"delta_{metric}"))
            rel = float(getattr(row, f"relative_delta_{metric}_pct"))
            if base == 0.0 or not np.isfinite(base):
                assert np.isnan(rel)
            else:
                assert rel == pytest.approx(100.0 * delta / base, rel=0.0, abs=1e-9)
            direction = getattr(row, f"direction_{metric}")
            if not np.isfinite(delta):
                assert direction == "indeterminate"
            else:
                assert direction == (
                    "improved" if delta < 0 else "degraded" if delta > 0 else "unchanged"
                )
            assert bool(getattr(row, f"improved_{metric}")) is (delta < 0)
        delta_bias = float(row.delta_bias_total)
        assert row.direction_bias_total == (
            "lower" if delta_bias < 0 else "higher" if delta_bias > 0 else "unchanged"
        )
        assert bool(row.absolute_bias_improved) is (
            abs(float(row.bias_total_2)) < abs(float(row.bias_total_1))
        )
        assert row.interpretation_guard == (
            "Descriptive 2024 validation difference only; not statistical significance and not a 2025 test result."
        )
        assert row.comparison_label.startswith(row.comparison.replace("_vs_", " vs "))
        assert row.experiment_1 == row.comparison.split("_vs_")[0]
        assert row.experiment_2 == row.comparison.split("_vs_")[1]
        if row.config_type == "fixed_sensitivity":
            if row.experiment_1 == "A":
                expected_id = "alpha_0.01" if row.model_family == "poisson_glm" else "lr03_it500"
                assert row.configuration_id_1 == expected_id
            if row.model_family == "poisson_glm":
                assert row.configuration_id_2 in (
                    "poisson_alpha_0.01",
                    "alpha_0.01",
                )
            else:
                assert row.configuration_id_2 == "lr03_it500"

    # Consistency columns aggregate the four scenario/model cells per context.
    group_cols = ["comparison", "config_type", "metric_context"]
    for metric in ("MAE", "RMSE", "WAPE", "poisson_deviance"):
        col = f"consistency_{metric}_across_scenarios_models"
        for _, g in ab.groupby(group_cols):
            assert int(g["n_scenario_model_cells"].iloc[0]) == 4
            vals = g[f"delta_{metric}"].astype(float).tolist()
            label = g[col].iloc[0]
            assert g[col].nunique() == 1
            if all(not np.isfinite(v) for v in vals):
                expected = "indeterminate"
            elif all(v == 0 for v in vals):
                expected = "no_change"
            elif all(v < 0 for v in vals):
                expected = "consistent_improvement"
            elif all(v > 0 for v in vals):
                expected = "consistent_degradation"
            else:
                expected = "mixed"
            assert label == expected

    # Explicit key results and trade-offs required by the audit.
    def one(comparison, config_type, scenario, model_family, context):
        row = ab[
            ab["comparison"].eq(comparison)
            & ab["config_type"].eq(config_type)
            & ab["scenario"].eq(scenario)
            & ab["model_family"].eq(model_family)
            & ab["metric_context"].eq(context)
        ]
        assert len(row) == 1
        return row.iloc[0]

    d_improves = one(
        "A_vs_C", "selected", "alias_withheld", "poisson_glm", "ward_day_all"
    )
    # A_vs_C uses exp1=A, exp2=C: confirmation of the separate D-vs-A result
    # is in the fixed/selected ward-day metrics; D read below from B_vs_D+C_vs_D.
    assert float(d_improves["poisson_deviance_2"]) == pytest.approx(1.763162, abs=1e-6)

    # D / alias_withheld / Poisson versus A (compute from stored A/C/D comparisons).
    a_row = one("A_vs_C", "selected", "alias_withheld", "poisson_glm", "ward_day_all")
    c_to_d = one("C_vs_D", "selected", "alias_withheld", "poisson_glm", "ward_day_all")
    d_dev = float(a_row["poisson_deviance_2"]) + float(c_to_d["delta_poisson_deviance"])
    # C_vs_D has exp1=C, exp2=D, so delta is D - C.
    assert d_dev == pytest.approx(1.764570, abs=1e-6)
    a_dev = float(a_row["poisson_deviance_1"])
    assert a_dev == pytest.approx(1.769900, abs=1e-6)
    expected_delta = d_dev - a_dev
    expected_rel = 100.0 * expected_delta / a_dev
    assert expected_delta < 0.0
    assert expected_rel == pytest.approx(-0.301191, abs=1e-5)
    assert abs(expected_rel) == pytest.approx(0.30, abs=0.01)

    # B/C/D selected ablation patterns across scenarios/models.
    for scenario in SCENARIOS:
        for family in MODEL_FAMILIES:
            b_vs_d = one("B_vs_D", "selected", scenario, family, "ward_day_all")
            assert b_vs_d["delta_poisson_deviance"] < 0
            assert b_vs_d["delta_MAE"] < 0
            c_vs_d = one("C_vs_D", "selected", scenario, family, "ward_day_all")
            assert c_vs_d["delta_poisson_deviance"] > 0
            b_vs_c = one("B_vs_C", "selected", scenario, family, "ward_day_all")
            assert b_vs_c["delta_poisson_deviance"] < 0
            a_vs_b = one("A_vs_B", "selected", scenario, family, "ward_day_all")
            assert a_vs_b["delta_poisson_deviance"] > 0
            assert a_vs_b["delta_MAE"] < 0
            assert a_vs_b["metric_tradeoff_summary"] == "mixed_metric_tradeoff"
            a_vs_c = one("A_vs_C", "selected", scenario, family, "ward_day_all")
            assert a_vs_c["delta_poisson_deviance"] < 0
            if family == "hgb_poisson":
                assert a_vs_c["delta_MAE"] < 0
                assert a_vs_c["metric_tradeoff_summary"] == "consistent_error_improvement"
            else:
                assert a_vs_c["delta_MAE"] > 0
                assert a_vs_c["metric_tradeoff_summary"] == "mixed_metric_tradeoff"
            for context in (
                "ward_day_zero_actual",
                "ward_day_high_demand_ge_10",
                "city_day_zero_actual",
                "city_day_high_demand_ge_train_p95",
            ):
                row = one("A_vs_B", "selected", scenario, family, context)
                assert np.isfinite(float(row["delta_poisson_deviance"]))
                if context.endswith("zero_actual"):
                    assert np.isnan(float(row["delta_WAPE"]))
                else:
                    assert np.isfinite(float(row["delta_WAPE"]))
            # Fixed sensitivity comparisons exist too and B/D contrast is consistent.
            fixed_b_vs_d = one("B_vs_D", "fixed_sensitivity", scenario, family, "ward_day_all")
            assert fixed_b_vs_d["delta_poisson_deviance"] < 0
            assert one("A_vs_B", "fixed_sensitivity", scenario, family, "ward_day_all")[
                "configuration_id_2"
            ] in ("poisson_alpha_0.01", "lr03_it500")
            assert one("A_vs_B", "fixed_sensitivity", scenario, family, "city_day_zero_actual")[
                "config_type"
            ] == "fixed_sensitivity"

    # Degradation and improvement are both represented; zero-slice WAPE is undefined.
    assert (ab["delta_poisson_deviance"] > 0).any()
    assert (ab["delta_poisson_deviance"] < 0).any()
    assert ab["improved_poisson_deviance"].any()
    assert (~ab["improved_poisson_deviance"]).any()
    assert ab.loc[ab["slice"].eq("zero_actual"), "WAPE_1"].isna().all()
    assert ab.loc[ab["slice"].eq("zero_actual"), "delta_WAPE"].isna().all()
    assert ab.loc[ab["slice"].eq("zero_actual"), "improved_WAPE"].eq(False).all()

    # Conservative narrative: report mentions the D/alias_withheld Poisson result
    # and validation-only framing; no test result is reported.
    report = (REPORTS_DIR / "phase_f2_model_selection_report.md").read_text()
    assert "1.764570" in report
    assert "1.769900" in report
    assert "0.30" in report or "0.301" in report
    assert "2024 validation" in report.lower()
    corrections = (REPORTS_DIR / "phase_f2_model_selection_corrections_report.md").read_text()
    for code in ("C1", "C2", "C3", "C4", "C5"):
        assert code in corrections
    assert "PASS" in corrections


# ---------------------------------------------------------------------------
# C5 frozen inputs and original tables are byte-identical
# ---------------------------------------------------------------------------
def test_protected_artifacts_remain_unchanged_after_corrections():
    for rel_path, expected in EXPECTED_FROZEN_HASHES.items():
        path = ROOT / rel_path
        assert path.is_file(), rel_path
        assert _sha(path) == expected, rel_path

    configs = _load_json(SELECTION_DIR / "selected_configs.json")
    # F1 (13) and F2.2 (8) files match the frozen recorded hashes.
    f1_expected = configs["input_integrity"]["f1_artifact_sha256"]
    assert len(f1_expected) == 13
    for rel_path, expected in f1_expected.items():
        assert _sha(ROOT / rel_path) == expected, rel_path
    f2_expected = {
        **configs["input_integrity"]["f2_2_feature_dataset_sha256"],
        **configs["data_hashes"]["f2_2_metadata_sha256"],
    }
    assert len(f2_expected) == 8
    for rel_path, expected in f2_expected.items():
        assert _sha(ROOT / rel_path) == expected, rel_path

    # Frozen selections still select the same 12 configurations.
    candidate_rows = pd.read_csv(CANDIDATE_METRICS_PATH)
    assert len(candidate_rows) == 60
    assert int(candidate_rows["selected"].sum()) == 12
    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            for model_family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                selected_candidate = candidate_rows[
                    candidate_rows["scenario"].eq(scenario)
                    & candidate_rows["experiment"].eq(experiment)
                    & candidate_rows["model_family"].eq(model_family)
                    & candidate_rows["selected"].eq(True)
                ]
                assert len(selected_candidate) == 1
                assert selected_candidate.iloc[0]["candidate_id"] == rec[
                    "selected_candidate_id"
                ]
                assert _sha(ROOT / rec["artifact"]["path"]) == rec["artifact"]["sha256"]
    assert (
        _load_json(SELECTION_DIR / "training_metadata.json")["test_data_isolation"][
            "test_targets_loaded"
        ]
        is False
    )
    manifest = _load_json(MANIFEST_REPORT)
    assert manifest["validation_only"] is True
    assert manifest["test_data_isolation"]["test_targets_loaded"] is False
