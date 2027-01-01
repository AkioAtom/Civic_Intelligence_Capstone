"""Phase F2.3a tests: training, validation-only selection, and frozen configs.

These tests never read the real 2025 test targets. Real F2 feature files are
accessed only through the two-pass train/validation loader, which skips test
lines before parsing target values. Synthetic fixtures place non-numeric
sentinels in test target cells to prove that test targets are not parsed.
"""
from __future__ import annotations

import gc
import hashlib
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline

from build_f2_features import (
    F2_FORBIDDEN_FEATURE_COLUMNS,
    OSM_FEATURE_COLUMNS,
    WEATHER_FEATURE_COLUMNS,
    make_weather_feature_definitions,
    prepare_f2_modeling_frames,
)
from forecasting_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    HISTORY_FEATURES,
    SCENARIOS,
    SPLIT_BOUNDS,
    TARGET_PRIMARY,
    TARGET_SENSITIVITY,
)
from train_f2_selection import (
    EXPECTED_ROWS,
    EXPERIMENTS,
    F1_METRICS_PATH,
    F1_MODELS_DIR,
    F2_MODELS_DIR,
    FIXED_HGB_CANDIDATE,
    FIXED_POISSON_ALPHA,
    MODEL_FAMILIES,
    REPORTS_DIR,
    SELECTED_MODELS_DIR,
    SELECTION_DIR,
    VALIDATION_LEVELS,
    WEATHER_LOG1P_FEATURES,
    WEATHER_STANDARD_ONLY_FEATURES,
    load_f1_validation_metrics_only,
    load_f2_train_validation,
    make_candidate_grid,
    make_hgb_model,
    make_poisson_pipeline,
    select_best_candidate,
    train_and_select_candidates,
    verify_feature_schema_and_file_headers,
)

ROOT = Path(__file__).resolve().parents[1]
F2_MODELS = ROOT / "models" / "f2"
F1_MODELS = ROOT / "models" / "baseline"
REPORTS = ROOT / "reports" / "forecasting"
SELECTION = F2_MODELS / "selection"
SELECTED_MODELS = SELECTION / "selected_models"

EXPECTED_F2_DIRECT_FILES = {
    "feature_build_summary.json",
    "feature_schema.json",
    "features_alias_applied_B.csv.gz",
    "features_alias_applied_C.csv.gz",
    "features_alias_applied_D.csv.gz",
    "features_alias_withheld_B.csv.gz",
    "features_alias_withheld_C.csv.gz",
    "features_alias_withheld_D.csv.gz",
}

EXPECTED_F1_HASHES = {
    "models/baseline/feature_schema.json": "0e29cb808f39f7820675a5d765c629a3343b7abcd267828e3024d7c276e84b34",
    "models/baseline/feature_summary.json": "bc0d776a629492c20db21c6eeee4c0b9c593541d9b876b929a65841d00c4707a",
    "models/baseline/features_alias_applied.csv.gz": "7474d36f11db79ccb5c26674eb271dc846b0ce2c6d3050e3d978d2d7d4702c40",
    "models/baseline/features_alias_withheld.csv.gz": "cf65e70d65a4e86ad71ccbce22e726023a1f1f05f986ba7b103cdd9c65ae58e6",
    "models/baseline/hgb_alias_applied.joblib": "10b0fab24d3ed47aacd3e985d0856ed88e789efb75a4fc8ee7154263e84a7e05",
    "models/baseline/hgb_alias_withheld.joblib": "6b0b3fab60a7577e1994e61bf3735d92f3d46b9c89e3ff34b325a0de9a61f332",
    "models/baseline/model_config.json": "641731ae19e76db82bf1e918f3d7db693b6818d12dae19fa74e6aae326e158f2",
    "models/baseline/poisson_alias_applied.joblib": "6909ddd9b7949e37e17d0aa43cf18f8d1a01e962c8d8be755373afd248d7d74c",
    "models/baseline/poisson_alias_withheld.joblib": "5dc97f4194ee921c9dced8bb090909c735e74dc27327d045cb45c90ee3c2e9e3",
    "models/baseline/predictions_alias_applied.csv.gz": "0f796e5d335b0d45ac4b766fb4787da2d56abc5a05d66694e10a52313e3ef461",
    "models/baseline/predictions_alias_withheld.csv.gz": "a221e0274e565582ca6abe22c625419eb952f41fd565d389fdfb3356fae34c8b",
    "models/baseline/weekday_averages_alias_applied.csv": "d379f77e75d73e8347e345a6922d6c9431db1ddb0bf28cb131959dcaa1abbf77",
    "models/baseline/weekday_averages_alias_withheld.csv": "13b8e11ee57ef7e261c12f18adf346fd7e571631ee01975b2ee44eb9fb55f4cb",
}

EXPECTED_F2_HASHES = {
    "models/f2/feature_schema.json": "e274379ed466ed950d99e340a49bd2658cb00cd26657f6d14ea32daa2da9ed54",
    "models/f2/features_alias_applied_B.csv.gz": "5334a4dbebaff9fd85140804b04cad56ce8f6789dcaf4c4ea2d8894ada23808d",
    "models/f2/features_alias_applied_C.csv.gz": "cbe86e64ce2971b933f70deaacadfb88653a59cae5e0c2898b3bfaa29d273aab",
    "models/f2/features_alias_applied_D.csv.gz": "d323baa1d56f578209dbb45a86bee40a84c8c1531da5ae52adbdac8b6d879c15",
    "models/f2/features_alias_withheld_B.csv.gz": "e6893431802200322540540fe7bdab75d13a8bfab1c35fa16d2947a8d6dd9441",
    "models/f2/features_alias_withheld_C.csv.gz": "219b54b6a4b7bab5777164bf0d1b1e3bdf38bd359a733d6b81ffb19e1d3988a5",
    "models/f2/features_alias_withheld_D.csv.gz": "add2d7fe458ac1cdd92f5c2734b1526fe24f30f479857671359dfcaa67ff6c75",
    "models/f2/feature_build_summary.json": "60605191940acfdb00d83b70349e591c1a6f1fd57c5128be2bcfefcbb4e71ba7",
}

TEST_TARGET_SENTINEL = "__TEST_TARGET_MUST_NOT_BE_READ__"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _synthetic_table(
    experiment: str,
    *,
    scenario: str = "alias_applied",
    test_target: object = TEST_TARGET_SENTINEL,
) -> tuple[pd.DataFrame, list[str]]:
    """Create a valid three-split synthetic table for loader/selection tests."""
    schema = _load_json(F2_MODELS / "feature_schema.json")
    feature_columns = list(schema["experiments"][experiment]["feature_columns"])
    frames = []
    offsets = {"train": 0.0, "validation": 2500.0, "test": 5000.0}
    for split, (start, end) in SPLIT_BOUNDS.items():
        dates = pd.date_range(start, end, freq="D")
        n = len(dates)
        idx = np.arange(n, dtype=float)
        offset = offsets[split]
        data: dict[str, object] = {
            "date": dates.strftime("%Y-%m-%d"),
            "ward_no": np.ones(n, dtype=int),
        }
        if split == "test":
            data["target"] = np.full(n, test_target)
        else:
            data["target"] = 1.0 + ((offset + idx * 3.0) % 7.0)
        for j, col in enumerate(feature_columns):
            if col == "day_of_week":
                vals = np.asarray(dates.day_of_week, dtype=float)
            elif col == "month":
                vals = np.asarray(dates.month, dtype=float)
            elif col == "is_weekend":
                vals = np.asarray(dates.day_of_week >= 5, dtype=float)
            else:
                vals = 0.5 + ((offset + idx * (j + 1.0) + j * 17.0) % 97.0) / 10.0
            data[col] = vals
        data["split"] = np.full(n, split, dtype=object)
        frames.append(pd.DataFrame(data, columns=["date", "ward_no", "target"] + feature_columns + ["split"]))
    table = pd.concat(frames, ignore_index=True)
    return table, feature_columns


def _write_synthetic_gz(path: Path, table: pd.DataFrame) -> Path:
    table.to_csv(path, index=False, compression="gzip")
    return path


@pytest.fixture(scope="session")
def real_b_reference() -> dict:
    """Load only train/validation rows from real B files for both aliases."""
    schema = _load_json(F2_MODELS / "feature_schema.json")
    feature_columns = list(schema["experiments"]["B"]["feature_columns"])
    out: dict = {}
    for scenario in SCENARIOS:
        path = F2_MODELS / f"features_{scenario}_B.csv.gz"
        frame, info = load_f2_train_validation(
            path,
            feature_columns,
            expected_row_counts={
                "train": EXPECTED_ROWS["train"],
                "validation": EXPECTED_ROWS["validation"],
                "test": EXPECTED_ROWS["test"],
            },
        )
        train_all, train, validation = prepare_f2_modeling_frames(frame, feature_columns)
        out[scenario] = {
            "info": info,
            "loaded_rows": int(len(frame)),
            "split_values": sorted(frame["split"].unique().tolist()),
            "max_date": frame["date"].max(),
            "train_all_rows": int(len(train_all)),
            "train_usable_rows": int(len(train)),
            "validation_rows": int(len(validation)),
            "train_min_date": train["date"].min(),
            "train_max_date": train["date"].max(),
            "validation_min_date": validation["date"].min(),
            "validation_max_date": validation["date"].max(),
            "validation_target_sum": float(validation["target"].sum()),
            "target_by_key_train": (
                train.sort_values(["date", "ward_no"])["target"].to_numpy(dtype=float)
            ),
            "target_by_key_validation": (
                validation.sort_values(["date", "ward_no"])["target"].to_numpy(dtype=float)
            ),
            "validation_keys": validation.sort_values(["date", "ward_no"])[
                ["date", "ward_no"]
            ].reset_index(drop=True),
            "feature_missing_train": int(train[feature_columns].isna().sum().sum()),
            "feature_missing_validation": int(
                validation[feature_columns].isna().sum().sum()
            ),
        }
        del frame, train_all, train, validation
        gc.collect()
    return out


# ---------------------------------------------------------------------------
# Output presence, isolation, row counts
# ---------------------------------------------------------------------------
def test_required_outputs_exist_and_have_expected_shapes():
    for name in ("selected_configs.json", "training_metadata.json", "model_selection_summary.json"):
        assert (SELECTION / name).is_file(), name
    expected_models = {
        f"{exp}_{scenario}_{model}.joblib"
        for exp in EXPERIMENTS
        for scenario in SCENARIOS
        for model in MODEL_FAMILIES
    }
    actual_models = {p.name for p in SELECTED_MODELS.iterdir() if p.is_file()}
    assert actual_models == expected_models
    assert len(actual_models) == 12

    for filename, rows in {
        "phase_f2_candidate_validation_metrics.csv": 60,
        "phase_f2_selected_model_metrics.csv": 64,
        "phase_f2_fixed_config_sensitivity.csv": 48,
        "phase_f2_experiment_comparison.csv": 64,
    }.items():
        path = REPORTS / filename
        assert path.is_file(), filename
        df = pd.read_csv(path)
        assert len(df) == rows, filename
    assert (REPORTS / "phase_f2_model_selection_report.md").is_file()


def test_training_metadata_enforces_chronological_train_validation_isolation():
    metadata = _load_json(SELECTION / "training_metadata.json")
    assert metadata["phase"] == "F2.3a"
    assert metadata["split"]["train"] == ["2020-02-08", "2023-12-31"]
    assert metadata["split"]["train_usable_start"] == "2020-03-07"
    assert metadata["split"]["validation"] == ["2024-01-01", "2024-12-31"]
    assert metadata["split"]["test_not_used"] == ["2025-01-01", "2025-06-19"]
    assert metadata["split"]["shuffle"] is False
    assert metadata["split"]["test_used_for_training_or_selection"] is False
    assert metadata["rows_per_experiment_equal_per_scenario"] is True

    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            row = metadata["row_counts"][scenario][experiment]
            assert row["train_all_rows"] == EXPECTED_ROWS["train"] == 281754
            assert row["train_usable_rows"] == EXPECTED_ROWS["train_usable"] == 276210
            assert row["train_startup_rows_excluded"] == 5544
            assert row["validation_rows"] == EXPECTED_ROWS["validation"] == 72468
            assert row["test_rows_excluded_before_target_parse"] == 33660
            assert row["train_all_date_min"] == "2020-02-08"
            assert row["train_all_date_max"] == "2023-12-31"
            assert row["train_usable_date_min"] == "2020-03-07"
            assert row["train_usable_date_max"] == "2023-12-31"
            assert row["validation_date_min"] == "2024-01-01"
            assert row["validation_date_max"] == "2024-12-31"
            assert row["features_missing_in_train_usable"] == 0
            assert row["features_missing_in_validation"] == 0
            assert row["test_target_values_loaded"] is False

    isolation = metadata["test_data_isolation"]
    assert isolation["test_targets_loaded"] is False
    assert isolation["test_features_loaded"] is False
    assert isolation["test_predictions_generated"] is False
    assert isolation["test_metrics_computed"] is False
    assert isolation["test_used_for_training_or_selection"] is False
    assert isolation["test_rows_excluded_per_experiment_per_scenario"] == 33660
    assert metadata["integrity_checks"] == {
        "f1_artifacts_unchanged_during_f2_3a": True,
        "f2_2_feature_datasets_unchanged_during_f2_3a": True,
        "f1_hash_count": 13,
    }


def test_real_b_loader_excludes_test_rows_and_matches_expected_counts(real_b_reference):
    for scenario in SCENARIOS:
        ref = real_b_reference[scenario]
        info = ref["info"]
        assert ref["split_values"] == ["train", "validation"]
        assert ref["max_date"] < SPLIT_BOUNDS["test"][0]
        assert ref["max_date"] == SPLIT_BOUNDS["validation"][1]
        assert info["rows_by_split_in_file_metadata"] == {
            "train": 281754,
            "validation": 72468,
            "test": 33660,
        }
        assert info["rows_loaded_train_validation"] == 354222
        assert info["test_rows_excluded_before_target_parse"] == 33660
        assert info["test_target_values_loaded"] is False
        assert info["test_feature_values_loaded"] is False
        assert ref["train_all_rows"] == 281754
        assert ref["train_usable_rows"] == 276210
        assert ref["validation_rows"] == 72468
        assert ref["train_min_date"] == pd.Timestamp("2020-03-07")
        assert ref["train_max_date"] == pd.Timestamp("2023-12-31")
        assert ref["validation_min_date"] == pd.Timestamp("2024-01-01")
        assert ref["validation_max_date"] == pd.Timestamp("2024-12-31")
        assert ref["feature_missing_train"] == 0
        assert ref["feature_missing_validation"] == 0


# ---------------------------------------------------------------------------
# Synthetic test-target sentinel and mutation invariance
# ---------------------------------------------------------------------------
def test_test_target_sentinel_would_fail_if_parsed_but_loader_skips_it(tmp_path):
    table, feature_columns = _synthetic_table(
        "B", test_target=TEST_TARGET_SENTINEL
    )
    path = _write_synthetic_gz(tmp_path / "features_sentinel_B.csv.gz", table)

    # A naive full-file target read fails on the sentinel test cells.
    full = pd.read_csv(path, usecols=["date", "target"])
    with pytest.raises(ValueError):
        pd.to_numeric(full["target"], errors="raise")

    loaded, info = load_f2_train_validation(path, feature_columns)
    assert info["test_rows_excluded_before_target_parse"] == 170
    assert len(loaded) == len(table) - 170
    assert set(loaded["split"]) == {"train", "validation"}
    assert loaded["date"].max() < SPLIT_BOUNDS["test"][0]
    assert loaded["target"].dtype.kind == "f"
    assert np.isfinite(loaded["target"].to_numpy()).all()
    assert (loaded["target"] >= 0).all()


def test_test_target_mutation_cannot_influence_selection(tmp_path):
    schema = _load_json(F2_MODELS / "feature_schema.json")
    feature_columns = list(schema["experiments"]["B"]["feature_columns"])
    table_a, _ = _synthetic_table("B", test_target=TEST_TARGET_SENTINEL)
    table_b, _ = _synthetic_table("B", test_target=999_999_999.0)
    path_a = _write_synthetic_gz(tmp_path / "a.csv.gz", table_a)
    path_b = _write_synthetic_gz(tmp_path / "b.csv.gz", table_b)

    frame_a, _ = load_f2_train_validation(path_a, feature_columns)
    frame_b, _ = load_f2_train_validation(path_b, feature_columns)
    pd.testing.assert_frame_equal(frame_a, frame_b)

    _, train_a, val_a = prepare_f2_modeling_frames(frame_a, feature_columns)
    _, train_b, val_b = prepare_f2_modeling_frames(frame_b, feature_columns)
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)

    for model_family in MODEL_FAMILIES:
        grid = make_candidate_grid(model_family)
        result_a = train_and_select_candidates(
            train_a,
            val_a,
            feature_columns,
            "B",
            model_family,
            "alias_applied",
            candidate_grid=grid,
        )
        result_b = train_and_select_candidates(
            train_b,
            val_b,
            feature_columns,
            "B",
            model_family,
            "alias_applied",
            candidate_grid=grid,
        )
        assert (
            result_a["selected_record"]["candidate_id"]
            == result_b["selected_record"]["candidate_id"]
        )
        assert np.isclose(
            result_a["selected_record"]["selected_validation_poisson_deviance"],
            result_b["selected_record"]["selected_validation_poisson_deviance"],
            rtol=0,
            atol=1e-12,
        )
        assert np.allclose(result_a["selected_prediction"], result_b["selected_prediction"])


def test_prepare_and_selection_reject_test_period_dates_and_test_split(tmp_path):
    table, feature_columns = _synthetic_table("B")

    bad = table.copy()
    idx = bad.index[bad["split"].eq("train")][-1]
    bad.loc[idx, "date"] = "2025-01-01"
    with pytest.raises(ValueError, match="Split labels do not match"):
        prepare_f2_modeling_frames(bad, feature_columns)

    bad2 = table.copy()
    idx = bad2.index[bad2["split"].eq("validation")][0]
    bad2.loc[idx, "date"] = "2025-01-02"
    with pytest.raises(ValueError, match="Split labels do not match"):
        prepare_f2_modeling_frames(bad2, feature_columns)

    _, train, validation = prepare_f2_modeling_frames(table, feature_columns)
    bad_val = validation.copy()
    bad_val.loc[bad_val.index[0], "date"] = pd.Timestamp("2025-01-01")
    grid = make_candidate_grid("poisson_glm")[:1]
    with pytest.raises(AssertionError):
        train_and_select_candidates(
            train,
            bad_val,
            feature_columns,
            "B",
            "poisson_glm",
            "alias_applied",
            candidate_grid=grid,
        )
    bad_split = validation.copy()
    bad_split.loc[bad_split.index[0], "split"] = "test"
    with pytest.raises(AssertionError):
        train_and_select_candidates(
            train,
            bad_split,
            feature_columns,
            "B",
            "poisson_glm",
            "alias_applied",
            candidate_grid=grid,
        )


# ---------------------------------------------------------------------------
# Preprocessing leakage / train-only fitting
# ---------------------------------------------------------------------------
def test_f2_poisson_preprocessing_is_fit_on_training_rows_only():
    for experiment in ("B", "C"):
        table, feature_columns = _synthetic_table(experiment)
        _, train, validation = prepare_f2_modeling_frames(table, feature_columns)
        pipe = make_poisson_pipeline(experiment, feature_columns, alpha=0.01)
        pipe.fit(train[feature_columns], train["target"].to_numpy(dtype=float))
        assert isinstance(pipe, Pipeline)
        assert isinstance(pipe.named_steps["model"], PoissonRegressor)
        pre = pipe.named_steps["preprocess"]

        hist_scaler = pre.named_transformers_["history_log_std"].named_steps["scale"]
        expected_hist_mean = np.log1p(
            train[HISTORY_FEATURES].to_numpy(dtype=float)
        ).mean(axis=0)
        combined_hist_mean = np.log1p(
            np.vstack(
                [
                    train[HISTORY_FEATURES].to_numpy(dtype=float),
                    validation[HISTORY_FEATURES].to_numpy(dtype=float),
                ]
            )
        ).mean(axis=0)
        assert np.allclose(hist_scaler.mean_, expected_hist_mean, rtol=0, atol=1e-12)
        assert not np.allclose(
            hist_scaler.mean_, combined_hist_mean, rtol=0, atol=1e-9
        )

        if experiment in ("B", "D"):
            osm_scaler = pre.named_transformers_["osm_log_std"].named_steps["scale"]
            expected_osm = np.log1p(
                train[OSM_FEATURE_COLUMNS].to_numpy(dtype=float)
            ).mean(axis=0)
            assert np.allclose(osm_scaler.mean_, expected_osm, rtol=0, atol=1e-12)
        if experiment in ("C", "D"):
            weather_scaler = pre.named_transformers_["weather_standard"]
            assert np.allclose(
                weather_scaler.mean_,
                train[WEATHER_STANDARD_ONLY_FEATURES].to_numpy(dtype=float).mean(axis=0),
                rtol=0,
                atol=1e-12,
            )
            weather_log_scaler = pre.named_transformers_[
                "weather_log_std"
            ].named_steps["scale"]
            assert np.allclose(
                weather_log_scaler.mean_,
                np.log1p(
                    train[WEATHER_LOG1P_FEATURES].to_numpy(dtype=float)
                ).mean(axis=0),
                rtol=0,
                atol=1e-12,
            )


# ---------------------------------------------------------------------------
# Leakage guards, experiment mapping, alias separation
# ---------------------------------------------------------------------------
def test_no_target_or_future_feature_leakage():
    schema = _load_json(F2_MODELS / "feature_schema.json")
    assert schema["targets"] == SCENARIOS
    assert schema["f1_base_features"] == list(FEATURE_COLUMNS)
    assert schema["osm_features"] == list(OSM_FEATURE_COLUMNS)
    assert schema["weather_features"] == list(WEATHER_FEATURE_COLUMNS)
    assert len(OSM_FEATURE_COLUMNS) == 33
    assert len(WEATHER_FEATURE_COLUMNS) == 9

    forbidden_targets = {
        TARGET_PRIMARY,
        TARGET_SENSITIVITY,
        *F2_FORBIDDEN_FEATURE_COLUMNS,
    }
    future_forbidden = {
        "temperature_2m_mean_c",
        "temperature_2m_max_c",
        "temperature_2m_min_c",
        "relative_humidity_2m_mean_pct",
        "precipitation_sum_mm",
        "rain_sum_mm",
        "precipitation_hours",
        "wind_speed_10m_max_kmh",
        "alias_applied",
        "provisional_alias",
    }
    for experiment in ("A", "B", "C", "D"):
        features = schema["experiments"][experiment]["feature_columns"]
        assert len(features) == len(set(features))
        assert not forbidden_targets.intersection(features)
        assert not future_forbidden.intersection(features)
        assert TARGET_PRIMARY not in features
        assert TARGET_SENSITIVITY not in features

    definitions = make_weather_feature_definitions()
    assert set(definitions) == set(WEATHER_FEATURE_COLUMNS)
    for name, definition in definitions.items():
        assert "t-1" in definition, name
        assert "same-day" not in definition.lower(), name
        assert "t-7..t-1" in definition or "t-1" in definition

    # Feature file headers must not carry either target as a feature column.
    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            header = pd.read_csv(
                F2_MODELS / f"features_{scenario}_{experiment}.csv.gz", nrows=0
            ).columns.tolist()
            assert header[:3] == ["date", "ward_no", "target"]
            assert header[-1] == "split"
            assert header.count("target") == 1
            assert TARGET_PRIMARY not in header[3:-1]
            assert TARGET_SENSITIVITY not in header[3:-1]


def test_experiment_to_dataset_mapping_and_selected_artifact_alignment():
    schema = verify_feature_schema_and_file_headers()
    expected_counts = {"A": 11, "B": 44, "C": 20, "D": 53}
    expected_features = {
        "A": list(FEATURE_COLUMNS),
        "B": list(FEATURE_COLUMNS) + list(OSM_FEATURE_COLUMNS),
        "C": list(FEATURE_COLUMNS) + list(WEATHER_FEATURE_COLUMNS),
        "D": list(FEATURE_COLUMNS)
        + list(OSM_FEATURE_COLUMNS)
        + list(WEATHER_FEATURE_COLUMNS),
    }
    configs = _load_json(SELECTION / "selected_configs.json")
    for experiment in ("A", "B", "C", "D"):
        features = schema["experiments"][experiment]["feature_columns"]
        assert features == expected_features[experiment]
        assert len(features) == expected_counts[experiment]
        assert configs["experiments"][experiment]["feature_columns"] == features
        assert configs["experiments"][experiment]["feature_count"] == expected_counts[experiment]
        if experiment != "A":
            assert (
                configs["experiments"][experiment]["feature_file_template"]
                == f"models/f2/features_<scenario>_{experiment}.csv.gz"
            )
            for scenario in SCENARIOS:
                header = pd.read_csv(
                    F2_MODELS / f"features_{scenario}_{experiment}.csv.gz", nrows=0
                ).columns.tolist()
                assert header == ["date", "ward_no", "target"] + features + ["split"]
                for model_family in MODEL_FAMILIES:
                    rec = configs["experiments"][experiment]["scenarios"][scenario][
                        model_family
                    ]
                    assert rec["feature_columns"] == features
                    assert rec["experiment"] == experiment
                    artifact = ROOT / rec["artifact"]["path"]
                    assert artifact.is_file()
                    assert rec["artifact"]["path"] == (
                        f"models/f2/selection/selected_models/"
                        f"{experiment}_{scenario}_{model_family}.joblib"
                    )
                    assert rec["artifact"]["sha256"] == _sha256(artifact)
                    model = joblib.load(artifact)
                    if model_family == "poisson_glm":
                        assert isinstance(model, Pipeline)
                        assert isinstance(model.named_steps["model"], PoissonRegressor)
                    else:
                        assert isinstance(model, HistGradientBoostingRegressor)
                        assert model.n_features_in_ == len(features)
                        assert list(model.categorical_features) == [
                            features.index(c) for c in CATEGORICAL_FEATURES
                        ]
                        assert model.loss == "poisson"
                        assert model.early_stopping is False
                        assert model.random_state == 42
    for scenario in SCENARIOS:
        for model_family in MODEL_FAMILIES:
            rec = configs["experiments"]["A"]["scenarios"][scenario][model_family]
            assert rec["feature_columns"] == list(FEATURE_COLUMNS)
            assert rec["selection_source"] == "saved_f1_validation_metrics"
            assert rec["freeze_action"].startswith("reuse_saved_f1")
            assert rec["artifact_sha256"] == _sha256(ROOT / rec["f1_model_config_artifact"])


def test_alias_scenarios_are_evaluated_independently(real_b_reference):
    ref_applied = real_b_reference["alias_applied"]
    ref_withheld = real_b_reference["alias_withheld"]
    pd.testing.assert_frame_equal(
        ref_applied["validation_keys"], ref_withheld["validation_keys"]
    )
    assert not np.array_equal(
        ref_applied["target_by_key_train"], ref_withheld["target_by_key_train"]
    )
    assert not np.array_equal(
        ref_applied["target_by_key_validation"],
        ref_withheld["target_by_key_validation"],
    )
    assert ref_applied["validation_target_sum"] == 207016.0
    assert ref_withheld["validation_target_sum"] == 203632.0

    selected = pd.read_csv(REPORTS / "phase_f2_selected_model_metrics.csv")
    for scenario, expected_sum in {
        "alias_applied": 207016.0,
        "alias_withheld": 203632.0,
    }.items():
        sub = selected[
            selected["scenario"].eq(scenario)
            & selected["validation_level"].eq("ward_day")
        ]
        assert len(sub) == 8
        assert np.allclose(sub["actual_sum"].astype(float), expected_sum)
        assert selection_actual_sum(scenario) == expected_sum

    configs = _load_json(SELECTION / "selected_configs.json")
    selected_artifacts = selected_configs_artifacts(configs)
    assert len(selected_artifacts) == len(set(selected_artifacts)) == 12


def selection_actual_sum(scenario: str) -> float:
    df = pd.read_csv(REPORTS / "phase_f2_selected_model_metrics.csv")
    row = df[
        df["scenario"].eq(scenario)
        & df["experiment"].eq("B")
        & df["model_family"].eq("poisson_glm")
        & df["validation_level"].eq("ward_day")
    ]
    assert len(row) == 1
    return float(row["actual_sum"].iloc[0])


def selected_configs_artifacts(configs: dict) -> list[str]:
    values = []
    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            for model_family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                if experiment == "A":
                    values.append(rec["f1_model_config_artifact"])
                else:
                    values.append(rec["artifact"]["path"])
    return values


# ---------------------------------------------------------------------------
# Candidate grids, selection determinism, table consistency
# ---------------------------------------------------------------------------
def test_preregistered_candidate_grids_are_exact():
    poisson = make_candidate_grid("poisson_glm")
    assert [c["candidate_id"] for c in poisson] == [
        "alpha_0.01",
        "alpha_0.1",
        "alpha_1.0",
        "alpha_10.0",
    ]
    assert [c["candidate_order"] for c in poisson] == [1, 2, 3, 4]
    assert [c["params"]["alpha"] for c in poisson] == [0.01, 0.1, 1.0, 10.0]
    for c in poisson:
        assert c["params"] == {
            "alpha": c["params"]["alpha"],
            "max_iter": 1000,
            "tol": 1e-6,
        }

    hgb = make_candidate_grid("hgb_poisson")
    expected_hgb = [
        ("base", 0.05, 300, 31, 50, 1.0),
        ("lr03_it500", 0.03, 500, 31, 50, 1.0),
        ("lr08_it250", 0.08, 250, 31, 50, 1.0),
        ("leaves63", 0.05, 400, 63, 50, 1.0),
        ("leaf100_l2_5", 0.05, 400, 31, 100, 5.0),
        ("leaf20", 0.05, 400, 31, 20, 1.0),
    ]
    assert [
        (
            c["candidate_id"],
            c["params"]["learning_rate"],
            c["params"]["max_iter"],
            c["params"]["max_leaf_nodes"],
            c["params"]["min_samples_leaf"],
            c["params"]["l2_regularization"],
        )
        for c in hgb
    ] == expected_hgb
    assert [c["candidate_order"] for c in hgb] == [1, 2, 3, 4, 5, 6]

    for experiment in ("B", "C", "D"):
        features = _load_json(F2_MODELS / "feature_schema.json")["experiments"][
            experiment
        ]["feature_columns"]
        model = make_hgb_model(hgb[1]["params"], features)
        assert model.loss == "poisson"
        assert model.early_stopping is False
        assert model.random_state == 42
        assert list(model.categorical_features) == [
            features.index("day_of_week"),
            features.index("month"),
        ]


def test_deterministic_candidate_selection_tie_breaking():
    rows = [
        {"candidate_id": "b", "candidate_order": 2, "status": "ok", "poisson_deviance": 1.0},
        {"candidate_id": "a", "candidate_order": 1, "status": "ok", "poisson_deviance": 1.0},
        {"candidate_id": "failed", "candidate_order": 0, "status": "failed", "poisson_deviance": 0.1},
        {"candidate_id": "worse", "candidate_order": 3, "status": "ok", "poisson_deviance": 2.0},
    ]
    first = select_best_candidate(rows)
    for _ in range(5):
        assert select_best_candidate(list(reversed(rows)))["candidate_id"] == "a"
        assert select_best_candidate(rows)["candidate_id"] == first["candidate_id"] == "a"


def test_actual_tables_are_consistent_with_selected_configs_and_sensitivity():
    configs = _load_json(SELECTION / "selected_configs.json")
    metadata = _load_json(SELECTION / "training_metadata.json")
    summary = _load_json(SELECTION / "model_selection_summary.json")

    cand = pd.read_csv(REPORTS / "phase_f2_candidate_validation_metrics.csv")
    selected = pd.read_csv(REPORTS / "phase_f2_selected_model_metrics.csv")
    fixed = pd.read_csv(REPORTS / "phase_f2_fixed_config_sensitivity.csv")
    comparison = pd.read_csv(REPORTS / "phase_f2_experiment_comparison.csv")

    required_candidate_cols = {
        "scenario",
        "experiment",
        "model_family",
        "candidate_id",
        "status",
        "candidate_params_json",
        "MAE",
        "RMSE",
        "WAPE",
        "poisson_deviance",
        "actual_sum",
        "pred_sum",
        "bias_total",
        "bias_pct",
        "selection_rationale",
        "selected",
    }
    assert required_candidate_cols.issubset(cand.columns)
    assert len(cand) == 60
    assert cand["status"].eq("ok").all()
    assert cand["selected"].astype(bool).sum() == 12
    assert cand["selection_rationale"].notna().all()

    for scenario in SCENARIOS:
        for experiment in EXPERIMENTS:
            for model_family in MODEL_FAMILIES:
                sub = cand[
                    cand["scenario"].eq(scenario)
                    & cand["experiment"].eq(experiment)
                    & cand["model_family"].eq(model_family)
                ]
                expected_n = 4 if model_family == "poisson_glm" else 6
                assert len(sub) == expected_n
                assert int(sub["selected"].astype(bool).sum()) == 1
                assert np.isfinite(sub["poisson_deviance"].astype(float)).all()
                best = sub.sort_values(
                    ["poisson_deviance", "candidate_order"], kind="mergesort"
                ).iloc[0]
                chosen = sub[sub["selected"].astype(bool)].iloc[0]
                assert chosen["candidate_id"] == best["candidate_id"]
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                assert rec["selected_candidate_id"] == chosen["candidate_id"]
                assert json.loads(chosen["candidate_params_json"]) == rec["selected_params"]
                assert np.isclose(
                    float(chosen["poisson_deviance"]),
                    float(rec["selected_validation_poisson_deviance"]),
                    rtol=0,
                    atol=1e-12,
                )

                sel_rows = selected[
                    selected["scenario"].eq(scenario)
                    & selected["experiment"].eq(experiment)
                    & selected["model_family"].eq(model_family)
                ]
                assert set(sel_rows["validation_level"]) == set(VALIDATION_LEVELS)
                assert len(sel_rows) == 4
                assert sel_rows["selected_candidate_id"].eq(chosen["candidate_id"]).all()
                for level in VALIDATION_LEVELS:
                    c_row = sel_rows[sel_rows["validation_level"].eq(level)].iloc[0]
                    metrics = rec["validation_metrics_all_levels"][level]
                    for metric in (
                        "n_units",
                        "actual_sum",
                        "pred_sum",
                        "MAE",
                        "RMSE",
                        "WAPE",
                        "poisson_deviance",
                        "bias_mean",
                    ):
                        assert np.isclose(
                            float(c_row[metric]),
                            float(metrics[metric]),
                            rtol=0,
                            atol=1e-9,
                        ), (scenario, experiment, model_family, level, metric)

                fix_sub = fixed[
                    fixed["scenario"].eq(scenario)
                    & fixed["experiment"].eq(experiment)
                    & fixed["model_family"].eq(model_family)
                ]
                assert len(fix_sub) == 4
                assert set(fix_sub["validation_level"]) == set(VALIDATION_LEVELS)
                expected_fixed_id = (
                    "poisson_alpha_0.01"
                    if model_family == "poisson_glm"
                    else "lr03_it500"
                )
                assert fix_sub["fixed_config_id"].eq(expected_fixed_id).all()
                fixed_id = (
                    f"alpha_{FIXED_POISSON_ALPHA}"
                    if model_family == "poisson_glm"
                    else FIXED_HGB_CANDIDATE
                )
                fixed_candidate = sub[sub["candidate_id"].eq(fixed_id)].iloc[0]
                fixed_ward = fix_sub[fix_sub["validation_level"].eq("ward_day")].iloc[0]
                assert np.isclose(
                    float(fixed_ward["poisson_deviance"]),
                    float(fixed_candidate["poisson_deviance"]),
                    rtol=0,
                    atol=1e-12,
                )
                assert bool(fixed_ward["is_also_selected_config"]) == (
                    chosen["candidate_id"] == fixed_id
                )

    # Saved F1 optimized reference values were retrieved without retraining.
    f1_validation = load_f1_validation_metrics_only(F1_METRICS_PATH)
    assert "test" not in set(f1_validation["split"])
    assert len(f1_validation) == 48
    for scenario in SCENARIOS:
        for model_family in MODEL_FAMILIES:
            sel_a = selected[
                selected["scenario"].eq(scenario)
                & selected["experiment"].eq("A")
                & selected["model_family"].eq(model_family)
            ]
            assert len(sel_a) == 4
            assert sel_a["selection_source"].eq("saved_f1_validation_metrics").all()
            for _, row in sel_a.iterrows():
                ref = f1_validation[
                    f1_validation["scenario"].eq(scenario)
                    & f1_validation["model"].eq(model_family)
                    & f1_validation["level"].eq(row["validation_level"])
                ].iloc[0]
                for metric in (
                    "n_units",
                    "actual_sum",
                    "pred_sum",
                    "MAE",
                    "RMSE",
                    "WAPE",
                    "poisson_deviance",
                    "bias_mean",
                ):
                    assert np.isclose(
                        float(row[metric]), float(ref[metric]), rtol=0, atol=1e-12
                    )

    # Comparison rows include both alias scenarios and exact deltas vs A.
    assert set(comparison["scenario"]) == set(SCENARIOS)
    assert set(comparison["validation_level"]) == set(VALIDATION_LEVELS)
    assert len(comparison) == 64
    for scenario in SCENARIOS:
        for level in VALIDATION_LEVELS:
            for _, row in comparison[
                comparison["scenario"].eq(scenario)
                & comparison["validation_level"].eq(level)
            ].iterrows():
                a_ref = comparison[
                    comparison["scenario"].eq(scenario)
                    & comparison["experiment"].eq("A")
                    & comparison["model_family"].eq(row["model_family"])
                    & comparison["validation_level"].eq(level)
                ].iloc[0]
                assert float(a_ref["delta_poisson_deviance_vs_A"]) == 0.0
                expected = float(row["poisson_deviance"]) - float(
                    a_ref["poisson_deviance"]
                )
                assert np.isclose(
                    float(row["delta_poisson_deviance_vs_A"]),
                    expected,
                    rtol=0,
                    atol=1e-9,
                )

    assert summary["n_candidate_rows"] == 60
    assert summary["n_successful_candidate_rows"] == 60
    assert summary["n_failed_candidate_rows"] == 0
    assert summary["test_evaluation_performed"] is False
    assert summary["test_targets_loaded"] is False
    assert summary["n_selected_configurations_frozen"] == 12
    assert summary["n_selected_model_artifacts"] == 12
    assert summary["experiment_A_reference"]["retrained"] is False
    assert metadata["failed_candidates"] == []
    assert metadata["fit_warnings"] == []
    assert metadata["n_candidate_training_runs"] == 60
    assert metadata["n_candidate_training_runs_completed"] == 60
    assert summary["fixed_config_sensitivity"]["poisson_glm"]["alpha"] == 0.01
    assert summary["fixed_config_sensitivity"]["hgb_poisson"]["config_id"] == "lr03_it500"


def test_frozen_config_completeness_and_integrity_metadata():
    configs = _load_json(SELECTION / "selected_configs.json")
    metadata = _load_json(SELECTION / "training_metadata.json")
    summary = _load_json(SELECTION / "model_selection_summary.json")

    assert configs["phase"] == "F2.3a"
    assert configs["freeze_status"] == "FROZEN_BEFORE_TEST_EVALUATION"
    datetime.fromisoformat(configs["freeze_timestamp_utc"])
    assert "validation" in configs["freeze_methodology"].lower()
    assert "2025" in configs["freeze_methodology"]
    assert configs["selection_metric"] == "validation ward-day mean Poisson deviance"
    assert configs["python_version"] == metadata["python_version"]
    assert configs["sklearn_version"] == metadata["sklearn_version"]
    assert configs["numpy_version"] == metadata["numpy_version"]
    assert configs["pandas_version"] == metadata["pandas_version"]
    assert configs["joblib_version"] == metadata["joblib_version"]
    assert configs["random_seeds"]["shuffle"] is False
    assert configs["random_seeds"]["hgb_random_state"] == 42
    assert configs["split_bounds"] == {
        "train": ["2020-02-08", "2023-12-31"],
        "validation": ["2024-01-01", "2024-12-31"],
        "test": ["2025-01-01", "2025-06-19"],
    }
    assert configs["split_row_ranges"]["train_all"]["rows_per_scenario_experiment"] == 281754
    assert configs["split_row_ranges"]["train_usable"]["rows_per_scenario_experiment"] == 276210
    assert configs["split_row_ranges"]["validation"]["rows_per_scenario_experiment"] == 72468
    assert configs["split_row_ranges"]["test_not_used_in_f2_3a"][
        "rows_excluded_before_target_parse_per_file"
    ] == 33660
    assert configs["feature_schema_file"] == "models/f2/feature_schema.json"
    assert configs["feature_schema_sha256"] == _sha256(
        F2_MODELS / "feature_schema.json"
    )

    assert configs["input_integrity"]["feature_schema_sha256"] == _sha256(
        F2_MODELS / "feature_schema.json"
    )
    for rel_path, expected in EXPECTED_F2_HASHES.items():
        assert configs["data_hashes"]["f2_2_feature_dataset_sha256"].get(
            rel_path, configs["data_hashes"]["f2_2_metadata_sha256"].get(rel_path)
        ) == expected
        assert _sha256(ROOT / rel_path) == expected
        assert configs["input_integrity"]["f2_2_feature_dataset_sha256"].get(
            rel_path, configs["data_hashes"]["f2_2_metadata_sha256"].get(rel_path)
        ) == expected

    assert configs["input_integrity"]["f1_artifact_sha256"] == EXPECTED_F1_HASHES
    assert configs["input_integrity"]["f1_validation_metrics_source_sha256"] == _sha256(
        F1_METRICS_PATH
    )
    assert configs["input_integrity"]["f1_model_config_source_sha256"] == _sha256(
        F1_MODELS_DIR / "model_config.json"
    )

    for scenario in SCENARIOS:
        for experiment in ("A", "B", "C", "D"):
            assert set(configs["experiments"][experiment]["scenarios"][scenario]) == set(
                MODEL_FAMILIES
            )
            for model_family in MODEL_FAMILIES:
                rec = configs["experiments"][experiment]["scenarios"][scenario][
                    model_family
                ]
                assert rec["model_family"] == model_family
                assert rec["selected_candidate_id"]
                assert rec["selected_params"]
                assert rec["selection_metric"] == "validation ward-day mean Poisson deviance"
                assert "Lowest" in rec["selection_rationale"] or "Saved F1" in rec[
                    "selection_rationale"
                ]
                assert set(rec["preprocessing"]) >= {"fit_on"}
                if experiment == "A":
                    assert "validation_metrics_all_levels" not in rec
                    assert set(rec["saved_f1_validation_metrics_all_levels"]) == set(
                        VALIDATION_LEVELS
                    )
                else:
                    assert set(rec["validation_metrics_all_levels"]) == set(
                        VALIDATION_LEVELS
                    )
                    assert rec["artifact"]["sha256"] == _sha256(
                        ROOT / rec["artifact"]["path"]
                    )
                    assert rec["selection_source"] == "f2_validation_selected"

    # Metadata input hashes cover all 13 F1 + 8 F2.2 files and remain intact.
    assert metadata["input_hashes"]["f1_artifacts"] == EXPECTED_F1_HASHES
    actual_f2_hashes = {
        rel_path: _sha256(ROOT / rel_path)
        for rel_path in sorted(EXPECTED_F2_HASHES)
    }
    assert metadata["input_hashes"]["f2_2_feature_datasets_and_metadata"] == actual_f2_hashes
    assert metadata["feature_schema_sha256"] == EXPECTED_F2_HASHES[
        "models/f2/feature_schema.json"
    ]
    assert metadata["split"]["test_used_for_training_or_selection"] is False
    assert metadata["split"]["shuffle"] is False
    assert configs["random_state_hgb"] == metadata["random_state_hgb"] == 42

    # A's validation metrics in selected_configs are the saved F1 reference only.
    for scenario in SCENARIOS:
        for model_family in MODEL_FAMILIES:
            a_cfg = configs["experiments"]["A"]["scenarios"][scenario][model_family]
            assert a_cfg["f1_validation_metrics_source"] == "reports/forecasting/metrics_overall.csv"
            assert a_cfg["f1_model_config_path"] == "models/baseline/model_config.json"
            assert a_cfg["artifact_sha256"] == EXPECTED_F1_HASHES[
                a_cfg["f1_model_config_artifact"]
            ]
            assert summary["experiment_A_reference"]["compatible_with_F2_validation_rows"] is True


# ---------------------------------------------------------------------------
# Immutability of F1 and F2.2 artifacts
# ---------------------------------------------------------------------------
def test_f1_artifacts_and_f2_2_feature_datasets_are_unchanged():
    f1_files = {p.name for p in F1_MODELS.iterdir() if p.is_file()}
    assert len(f1_files) == 13
    for rel_path, expected in EXPECTED_F1_HASHES.items():
        path = ROOT / rel_path
        assert path.is_file()
        assert _sha256(path) == expected, rel_path
    actual_f1 = {
        f"models/baseline/{name}": _sha256(F1_MODELS / name) for name in sorted(f1_files)
    }
    assert actual_f1 == EXPECTED_F1_HASHES

    direct_f2_files = {p.name for p in F2_MODELS.iterdir() if p.is_file()}
    assert direct_f2_files == EXPECTED_F2_DIRECT_FILES
    for rel_path, expected in EXPECTED_F2_HASHES.items():
        path = ROOT / rel_path
        assert path.is_file()
        assert _sha256(path) == expected, rel_path
    assert _load_json(SELECTION / "training_metadata.json")["integrity_checks"][
        "f1_artifacts_unchanged_during_f2_3a"
    ] is True
    assert _load_json(SELECTION / "training_metadata.json")["integrity_checks"][
        "f2_2_feature_datasets_unchanged_during_f2_3a"
    ] is True
