import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from etl.transform.transform_data import model_input_columns
from pipelines.common import make_model
from src.models.assessment import repeated_cv, summarise_cv
from src.models.evaluation import classification_metrics
from src.models.thresholds import optimal_threshold_gmean, optimal_threshold_gmean_fast, optimal_threshold_mcc
from src.models.training import build_model, canonical_name, split_data, strip_param_prefixes
from src.models.tuning import cv_score, oof_predictions
from src.utils.config import get_group_config


@pytest.fixture
def separable():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100), np.ones(60)].astype(int)
    proba = np.clip(np.where(y == 1, 0.7, 0.3) + rng.normal(0, 0.08, len(y)), 0, 1)
    return y, proba


def test_thresholds_find_separating_point(separable):
    y, p = separable
    t, g = optimal_threshold_gmean(y, p)
    assert 0.4 < t < 0.6 and g > 0.95
    assert optimal_threshold_gmean_fast(y, p)[1] >= g - 1e-6
    assert optimal_threshold_mcc(y, p)[1] > 0.9


def test_classification_metrics(separable):
    y, p = separable
    m = classification_metrics(y, p, 0.5)
    assert m["roc_auc"] > 0.99 and 0 <= m["brier"] < 0.1
    c = m["confusion"]
    assert c["tp"] + c["fn"] == 60 and c["tn"] + c["fp"] == 100


def test_prefixed_params_reach_the_estimator():
    """Regression: filtering prefixed Optuna names against get_params() silently drops them."""
    params = {"rf_n_estimators": 37, "rf_max_depth": 4, "rf_min_split": 6, "rf_min_leaf": 3, "rf_max_features": "sqrt"}
    assert strip_param_prefixes("rf", params) == {"n_estimators": 37, "max_depth": 4, "min_samples_split": 6,
                                                  "min_samples_leaf": 3, "max_features": "sqrt"}
    m = build_model("rf", params)
    assert (m.n_estimators, m.max_depth, m.min_samples_split, m.min_samples_leaf) == (37, 4, 6, 3)


def test_canonical_names():
    assert [canonical_name(n) for n in ("XGBoost", "RF", "CATBoost", "LGBM", "gaussian nb")] == \
        ["xgboost", "rf", "catboost", "lgbm", "nb"]


def _xy(training_table):
    X = training_table[["num_1", "num_3", "flag_1", "cat_1_x"]]
    return X, training_table["target"]


def test_cv_score_averages_all_folds(training_table, monkeypatch):
    """Regression: an objective that returns inside the CV loop scores only fold 1."""
    import src.models.tuning as tuning

    calls = []
    real = tuning.THRESHOLD_FUNCS["gmean"]
    monkeypatch.setitem(tuning.THRESHOLD_FUNCS, "gmean", lambda y, p: calls.append(1) or real(y, p))
    X, y = _xy(training_table)
    score = cv_score(build_model("rf", {"rf_n_estimators": 20}), X, y, n_splits=4, tune_for="gmean")
    assert len(calls) == 4 and 0 < score <= 1


@pytest.mark.parametrize("target", ["roc_auc", "pr_auc", "neg_brier"])
def test_cv_score_ranking_targets(training_table, target):
    X, y = _xy(training_table)
    s = cv_score(build_model("rf", {"rf_n_estimators": 20}), X, y, n_splits=3, tune_for=target)
    assert (-1 <= s < 0) if target == "neg_brier" else (0 < s <= 1)
    with pytest.raises(ValueError):
        cv_score(build_model("rf"), X, y, tune_for="accuracy")


def test_oof_predictions_shape(training_table):
    X, y = _xy(training_table)
    oof = oof_predictions(build_model("rf", {"rf_n_estimators": 20}), X, y, n_splits=3)
    assert oof.shape == (len(y),) and ((oof >= 0) & (oof <= 1)).all()


def test_optional_backends_build_if_installed():
    pytest.importorskip("xgboost")
    assert build_model("xgboost", {"max_depth": 3, "seed": 1}).get_params()["max_depth"] == 3


def _tabular(cfg, impute="median"):
    gcfg = get_group_config(cfg, "group_a")
    inputs = model_input_columns(cfg, gcfg)
    return make_model(cfg, gcfg, inputs, "rf", {"rf_n_estimators": 30}, impute=impute), inputs


def test_tabular_model_fits_raw_inputs_and_clones_unfitted(cfg, training_table):
    model, inputs = _tabular(cfg)
    X, y = training_table[inputs], training_table["target"]
    p = model.fit(X, y).predict_proba(X)[:, 1]
    assert p.shape == (len(y),) and model.predict(X, 0.5).max() <= 1
    assert not hasattr(clone(model), "preprocessor_")  # clone is unfitted -> refits per CV fold


@pytest.mark.parametrize("method", ["sigmoid", "isotonic"])
def test_tabular_model_calibration(cfg, training_table, method):
    from sklearn.calibration import CalibratedClassifierCV

    model, inputs = _tabular(cfg)
    model.set_params(calibration=method)
    X, y = training_table[inputs], training_table["target"]
    fitted = model.fit(X, y)
    p = fitted.predict_proba(X)[:, 1]
    assert isinstance(fitted.estimator_, CalibratedClassifierCV)
    assert ((p >= 0) & (p <= 1)).all()


def test_repeated_cv_report(cfg, training_table):
    model, inputs = _tabular(cfg, "iterative")
    folds = repeated_cv(model, training_table[inputs], training_table["target"], n_splits=3, n_repeats=2)
    assert len(folds) == 6 and set(folds["repeat"]) == {0, 1}
    s = summarise_cv(folds)
    assert 0.5 < s["roc_auc"]["mean"] <= 1 and s["roc_auc"]["std"] >= 0 and s["n_folds"] == 6


def test_split_data_is_reproducible(training_table):
    df = training_table.drop(columns=["record_id"]).fillna(0)
    a, b = split_data(df, "target"), split_data(df, "target")
    pd.testing.assert_index_equal(a[0].index, b[0].index)
