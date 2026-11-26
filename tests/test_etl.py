import json

import numpy as np
import pandas as pd
import pytest
import yaml

from etl.extract.extract_data import load_model_bundle, read_table
from etl.load.load_data import save_model_bundle, write_ranked_predictions, write_table
from etl.transform.transform_data import (
    build_target,
    clean_id,
    impute_by_group,
    model_input_columns,
    prepare_training_frame,
)
from src.data.feature_engineering import is_engineered
from src.utils.config import get_group_config, load_config, modelling_groups
from src.validation.data_validation import (
    DataValidationError,
    validate_scoring_frame,
    validate_target,
    validate_training_frame,
)


# --- config -----------------------------------------------------------------
def test_group_overrides_and_unknown_group(cfg):
    cfg["groups"]["group_a"].update(base_features=["num_3"], engineered=["t_interaction"], quantile_columns=[])
    g = get_group_config(cfg, "group_a")
    assert g["features"] == ["num_3", "t_interaction"]
    assert model_input_columns(cfg, g) == ["num_3", "num_1"]  # engineering source still supplied
    assert modelling_groups(cfg) == ["group_a", "group_b"]
    with pytest.raises(KeyError):
        get_group_config(cfg, "nope")


def test_environment_overlay_is_deep_merged(tmp_path):
    base = {"training": {"model": "rf", "cv_folds": 5}, "paths": {"logs": "logs"}}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(base))
    (tmp_path / "config.local.yaml").write_text(yaml.safe_dump({"training": {"model": "catboost"}}))
    c = load_config(tmp_path / "config.yaml", env="local")
    assert c["training"] == {"model": "catboost", "cv_folds": 5}
    assert load_config(tmp_path / "config.yaml")["training"]["model"] == "rf"


def test_project_config_is_consistent():
    """The real config/config.yaml: every model feature is an input variable, a registered
    engineered feature, or a quantile dummy of one; every group has the required keys."""
    real = load_config()
    known = set(real["data"]["input_vars"]) | ({real["data"]["group_col"]} - {None})
    for name, block in real["groups"].items():
        assert {"code", "filter_value", "base_features"} <= set(block), name
        g = get_group_config(real, name)
        for f in g["features"]:
            src = f.split("_quantile_")[0]
            assert src in known or is_engineered(src), f"{name}: unknown feature '{f}'"


# --- extract ----------------------------------------------------------------
def test_read_table_roundtrip(tmp_path):
    df = pd.DataFrame({"a": [1, 2]})
    write_table(df, tmp_path / "x.csv")
    pd.testing.assert_frame_equal(read_table(tmp_path / "x.csv"), df)
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path / "missing.csv")


# --- transform --------------------------------------------------------------
def test_clean_id():
    df = pd.DataFrame({"id": [4566.0, "4,566", " 4566 ", None]})
    assert clean_id(df, "id").tolist() == ["4566", "4566", "4566", ""]


def test_build_target():
    df = pd.DataFrame({"status": ["bad", "good", "awful", None]})
    out = build_target(df, "status", "target", positive_values=["bad", "awful"])
    assert out["target"].iloc[:3].tolist() == [1, 0, 1]
    assert np.isnan(out["target"].iloc[3])


def test_prepare_training_frame_filters_group(cfg, training_table):
    a = prepare_training_frame(training_table, cfg, get_group_config(cfg, "group_a"))
    assert a["group"].eq(1).all() and len(a) < len(training_table)
    assert len(prepare_training_frame(training_table, cfg, get_group_config(cfg, "all"))) == len(training_table)


def test_impute_by_group_fills_and_keeps_order(cfg, training_table):
    out, report = impute_by_group(training_table, cfg)
    assert not out[cfg["data"]["input_vars"]].isna().any().any()
    pd.testing.assert_series_equal(out["record_id"], training_table["record_id"])
    assert set(report) == {"0", "1"}


# --- validation ---------------------------------------------------------------
def test_validate_target_rejects_bad_labels():
    with pytest.raises(DataValidationError):
        validate_target(pd.DataFrame({"y": [0, 1, 2] * 5}), "y")
    with pytest.raises(DataValidationError):
        validate_target(pd.DataFrame({"y": [0] * 10 + [1]}), "y")


def test_validate_training_frame_warns(training_table):
    df = training_table.copy()
    df.loc[:200, "num_3"] = np.nan
    rep = validate_training_frame(df, ["num_3", "flag_1"], "target", "record_id")
    assert any("High missingness" in w for w in rep["warnings"])
    with pytest.raises(DataValidationError):
        validate_training_frame(df, ["not_a_column"], "target")


def test_validate_scoring_frame():
    df = pd.DataFrame({"a": [1], "b": [2]})
    assert validate_scoring_frame(df, ["a", "b", "c"], max_absent_share=0.5)["absent_inputs"] == ["c"]
    with pytest.raises(DataValidationError):
        validate_scoring_frame(df, ["a", "x", "y"], max_absent_share=0.2)


# --- load ---------------------------------------------------------------------
def test_ranked_predictions(tmp_path):
    probs = np.array([0.9, 0.1, 0.5, 0.3, 0.7])
    tmp = tmp_path / "p.partial.csv"
    pd.DataFrame({"id": range(5), "probability": probs}).to_csv(tmp, index=False)
    out = pd.read_csv(write_ranked_predictions(tmp, tmp_path / "p.csv", probs, ascending=True, chunksize=2))
    assert out["rank"].tolist() == [5, 1, 3, 2, 4]
    assert not tmp.exists()


def test_bundle_save_and_latest_pointer(cfg, tmp_path):
    bundle = {"model": {"dummy": 1}, "preprocessor": None, "threshold": 0.4, "trained_at": "now"}
    p = save_model_bundle(bundle, tmp_path / "models", "group_a", "rf", ts="20260101_0000")
    assert p.exists() and p.with_suffix(".json").exists()
    assert json.loads((tmp_path / "models/group_a/latest.json").read_text())["bundle"] == p.name
    assert load_model_bundle(cfg, "group_a")["threshold"] == 0.4
