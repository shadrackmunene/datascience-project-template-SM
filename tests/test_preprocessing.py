import numpy as np
import pandas as pd
import pytest

from etl.transform.transform_data import model_input_columns
from pipelines.common import make_preprocessor
from src.data.data_preprocessing import assign_quantile_series
from src.data.feature_engineering import (
    add_engineered_features,
    derive_scoring_columns,
    engineering_sources,
    one_hot_encode,
)
from src.utils.config import get_group_config
from src.utils.synthetic import make_scoring_input

CUTS = {"q25": 1.0, "q50": 2.0, "q75": 3.0, "q90": 4.0}


# --- stateless feature engineering ----------------------------------------------
def test_quantile_buckets_and_nan():
    s = pd.Series([0.5, 1.0, 1.5, 2.0, 3.5, 4.0, 9.0, np.nan])
    assert assign_quantile_series(s, CUTS).tolist() == [1, 1, 2, 2, 4, 4, 5, 0]  # NaN -> no bucket


def test_engineered_features_and_params():
    df = pd.DataFrame({"num_1": [10.0, 5.0], "num_2": [100.0, 0.0], "num_3": [2.0, 1.0], "count_1": [11, 10]})
    out = add_engineered_features(df, ["t_ratio", "t_interaction", "t_flag"], {"count_threshold": 10})
    assert out["t_ratio"].iloc[0] == pytest.approx(0.1)
    assert np.isnan(out["t_ratio"].iloc[1])  # zero denominator -> NaN, not inf
    assert out["t_interaction"].tolist() == [20.0, 5.0]
    assert out["t_flag"].tolist() == [1, 0]
    assert add_engineered_features(df, ["t_flag"], {"count_threshold": 5})["t_flag"].tolist() == [1, 1]
    assert engineering_sources(["t_ratio", "t_interaction"]) == ["num_1", "num_2", "num_3"]
    with pytest.raises(KeyError):
        add_engineered_features(df, ["not_registered"])


def test_one_hot_skips_numeric_and_refuses_high_cardinality():
    df = pd.DataFrame({"cat": ["a", "b", "a"], "num": [0.1, 0.2, 0.3], "ids": ["x1", "x2", "x3"]})
    out = one_hot_encode(df, ["cat", "num"])
    assert list(out.columns) == ["cat_a", "cat_b"]
    with pytest.raises(ValueError):
        one_hot_encode(df, ["ids"], max_levels=2)


def test_derive_scoring_columns_matches_training_names(cfg):
    out = derive_scoring_columns(make_scoring_input(50), cfg["features"]["scoring_categoricals"])
    assert {"cat_1_x", "cat_1_y", "cat_1_z"} <= set(out.columns)
    assert out[["cat_1_x", "cat_1_y", "cat_1_z"]].sum(axis=1).eq(1).all()


# --- fitted preprocessor ------------------------------------------------------------
def _pre(cfg, group="group_a", impute="median"):
    gcfg = get_group_config(cfg, group)
    return make_preprocessor(cfg, gcfg, model_input_columns(cfg, gcfg), impute), gcfg


def test_group_features_resolved(cfg):
    a, b = get_group_config(cfg, "group_a"), get_group_config(cfg, "group_b")
    assert "t_ratio" in a["features"] and "count_1_quantile_5" in a["features"] and "count_1" not in a["features"]
    assert {"t_ratio", "t_interaction"} <= set(b["features"])
    assert set(model_input_columns(cfg, a)) == {"num_1", "num_3", "num_4", "flag_1", "cat_1_x", "num_2", "count_1"}


def test_preprocessor_output_schema(cfg, training_table):
    pre, gcfg = _pre(cfg)
    X = pre.fit(training_table).transform(training_table)
    assert list(X.columns) == gcfg["features"]
    assert not X.isna().any().any()
    assert X.filter(like="count_1_quantile_").sum(axis=1).eq(1).all()
    assert set(pre.cutpoints_) == {"count_1"}


def test_quantile_on_engineered_column(cfg, training_table):
    cfg["groups"]["group_a"]["quantile_columns"] = ["t_ratio"]
    pre, gcfg = _pre(cfg)
    assert "t_ratio_quantile_1" in gcfg["features"] and "t_ratio" not in gcfg["features"]
    X = pre.fit(training_table).transform(training_table)
    assert X.filter(like="t_ratio_quantile_").sum(axis=1).eq(1).all()


def test_preprocessor_is_batch_independent(cfg, training_table):
    """Train/serve consistency: a row's features must not depend on what else is in the batch."""
    pre, _ = _pre(cfg)
    full = pre.fit(training_table).transform(training_table)
    pd.testing.assert_frame_equal(full.iloc[[7]], pre.transform(training_table.iloc[[7]]))


def test_absent_continuous_input_is_imputed_with_warning(cfg, training_table, ds_caplog):
    pre, _ = _pre(cfg)
    pre.fit(training_table)
    X = pre.transform(training_table.drop(columns=["num_4"]))
    assert "num_4" in pre.last_missing_features_ and "absent feature" in ds_caplog.text
    assert not X["num_4"].isna().any()


def test_absent_dummy_level_is_zero_without_warning(cfg, training_table, ds_caplog):
    pre, _ = _pre(cfg)
    pre.fit(training_table)
    X = pre.transform(training_table.drop(columns=["cat_1_x"]))
    assert "absent feature" not in ds_caplog.text
    pd.testing.assert_series_equal(X["cat_1_x"], pre.transform(training_table.assign(cat_1_x=0))["cat_1_x"])


def test_fit_requires_inputs(cfg, training_table):
    pre, _ = _pre(cfg)
    with pytest.raises(KeyError):
        pre.fit(training_table.drop(columns=["num_3"]))


@pytest.mark.parametrize("impute", ["median", "iterative", "none"])
def test_imputation_inside_fit(cfg, training_table, impute):
    df = training_table.copy()
    df.loc[::7, "num_3"] = np.nan
    df.loc[::11, "cat_1_x"] = np.nan
    pre, _ = _pre(cfg, impute=impute)
    X = pre.fit(df).transform(df)
    assert not X.isna().any().any()
    if impute != "none":
        assert set(np.unique(X["cat_1_x"])) <= {0.0, 1.0}  # dummies stay binary


def test_preprocessor_learns_only_from_fit_rows(cfg, training_table):
    """No leakage: transforming new rows must not change the fitted imputer or cut-points."""
    pre, _ = _pre(cfg, impute="iterative")
    pre.fit(training_table.iloc[:200])
    cuts = {k: dict(v) for k, v in pre.cutpoints_.items()}
    stats = pre.imputer_.initial_imputer_.statistics_.copy()
    pre.transform(training_table.iloc[200:])
    assert pre.cutpoints_ == cuts
    np.testing.assert_array_equal(pre.imputer_.initial_imputer_.statistics_, stats)
