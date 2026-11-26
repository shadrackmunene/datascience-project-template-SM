import numpy as np
import pandas as pd
import pytest

from src.models.feature_selection import (
    choose_k,
    correlation_clusters,
    nested_selection,
    prune_correlated,
    rank_features,
    selection_frequency,
    univariate_auc,
    univariate_screen,
)


@pytest.fixture
def signal_data():
    """Two informative features, one near-duplicate of the first, and noise."""
    rng = np.random.default_rng(3)
    n = 300
    a, b = rng.normal(size=n), rng.normal(size=n)
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-(1.5 * a + 1.0 * b)))).astype(int)
    X = pd.DataFrame({"a": a, "a_dup": a + rng.normal(0, 0.05, n), "b": b,
                      **{f"noise_{i}": rng.normal(size=n) for i in range(5)}})
    return X, pd.Series(y)


def test_univariate_auc_is_direction_free(signal_data):
    X, y = signal_data
    auc = univariate_auc(X.assign(neg_a=-X["a"]), y)
    assert auc["a"] == pytest.approx(auc["neg_a"]) and auc["a"] > 0.7
    assert auc["noise_0"] < 0.62


def test_correlated_features_cluster_and_prune(signal_data):
    X, y = signal_data
    cl = correlation_clusters(X, 0.9)
    assert cl["a"] == cl["a_dup"] and cl["a"] != cl["b"]
    kept = prune_correlated(X, y, 0.9)
    assert ("a" in kept) != ("a_dup" in kept) and "b" in kept


def test_rank_puts_signal_first(signal_data):
    X, y = signal_data
    r = rank_features(X[["a", "b", "noise_0", "noise_1"]], y, n_splits=3, n_repeats=2)
    assert set(r.index[:2]) == {"a", "b"}


def test_nested_selection_and_one_se_rule(signal_data):
    X, y = signal_data
    curve, picks = nested_selection(X, y, k_grid=(1, 2, 4, None), method="impurity", n_splits=3, n_repeats=1)
    assert set(curve["k"]) == {1, 2, 4, "all"} and len(curve) == 12
    assert choose_k(curve) in {2, 4, "all"}  # 1 feature is clearly worse than 2
    freq = selection_frequency(picks, 2)
    assert freq.index[0] in {"a", "a_dup", "b"} and freq.max() <= 1


def test_screen_table(signal_data):
    X, y = signal_data
    s = univariate_screen(X, y)
    assert {"auc", "direction", "mutual_info", "corr_cluster", "missing_share"} <= set(s.columns)
    assert s.index[0] in {"a", "a_dup"}
