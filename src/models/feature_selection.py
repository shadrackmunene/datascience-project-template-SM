"""Data-driven feature selection for small tabular samples.

Procedure (``nested_selection``), per outer fold of repeated stratified K-fold:
  1. **Redundancy pruning** on outer-train rows: features whose |Spearman rho| > threshold form a
     cluster; keep the member with the strongest univariate AUC.
  2. **Ranking** on outer-train rows: permutation importance (ROC-AUC drop) averaged over an
     inner K-fold, or RF impurity importance (fast).
  3. **Top-k evaluation** on outer-validation rows for every k in ``k_grid``.

Because selection never sees the validation rows, the curve of mean AUC vs k is an honest
estimate of "select k features with this procedure". ``choose_k`` applies the one-standard-
error rule (smallest k within 1 SE of the best), and ``final_ranking`` repeats steps 1-2 on
all rows to produce the list to deploy, with how often each feature was picked across folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.base import clone
from sklearn.feature_selection import mutual_info_classif
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from src.models.training import RANDOM_STATE


def default_estimator(random_state: int = RANDOM_STATE):
    from sklearn.ensemble import RandomForestClassifier

    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                  class_weight="balanced", n_jobs=-1, random_state=random_state)


# ---------------------------------------------------------------------------
# Screening
# ---------------------------------------------------------------------------
def univariate_auc(X: pd.DataFrame, y) -> pd.Series:
    """Direction-free AUC per feature (0.5 = no signal, 1 = perfect ranking)."""
    y = np.asarray(y)
    out = {}
    for c in X.columns:
        v = X[c].to_numpy(dtype=float)
        ok = ~np.isnan(v)
        if ok.sum() < 10 or np.unique(v[ok]).size < 2 or np.unique(y[ok]).size < 2:
            out[c] = 0.5
            continue
        a = roc_auc_score(y[ok], v[ok])
        out[c] = max(a, 1 - a)
    return pd.Series(out)


def correlation_clusters(X: pd.DataFrame, threshold: float = 0.9) -> pd.Series:
    """Cluster id per feature; features in one cluster have |Spearman rho| > threshold (complete linkage)."""
    if X.shape[1] < 2:
        return pd.Series(1, index=X.columns)
    corr = np.clip(X.rank().corr().abs().fillna(0).to_numpy(), 0.0, 1.0)
    np.fill_diagonal(corr, 1.0)
    dist = np.clip(squareform(1 - corr, checks=False), 0.0, None)
    labels = fcluster(linkage(dist, method="complete"), t=1 - threshold, criterion="distance")
    return pd.Series(labels, index=X.columns)


def univariate_screen(X: pd.DataFrame, y, corr_threshold: float = 0.9,
                      random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Descriptive table: missingness, cardinality, univariate AUC + direction, mutual information,
    correlation cluster. For reading, not for selecting (it uses all rows)."""
    y = np.asarray(y)
    Xf = X.fillna(X.median())
    auc_raw = {c: (roc_auc_score(y, Xf[c]) if Xf[c].nunique() > 1 else 0.5) for c in X.columns}
    mi = mutual_info_classif(Xf, y, random_state=random_state,
                             discrete_features=[Xf[c].nunique() <= 2 for c in Xf.columns])
    df = pd.DataFrame({
        "missing_share": X.isna().mean(),
        "n_unique": X.nunique(),
        "auc": pd.Series(auc_raw).clip(lower=0).pipe(lambda s: np.maximum(s, 1 - s)),
        "direction": pd.Series(auc_raw).map(lambda a: "higher -> more positives" if a > 0.5
                                            else "higher -> fewer positives"),
        "mutual_info": pd.Series(mi, index=X.columns),
        "corr_cluster": correlation_clusters(Xf, corr_threshold),
    })
    return df.sort_values("auc", ascending=False)


def prune_correlated(X: pd.DataFrame, y, threshold: float = 0.9) -> list[str]:
    """Keep one feature per high-correlation cluster (the one with the best univariate AUC)."""
    clusters = correlation_clusters(X.fillna(X.median()), threshold)
    auc = univariate_auc(X, y)
    keep = [auc[members].idxmax() for _, members in clusters.groupby(clusters).groups.items()]
    return [c for c in X.columns if c in set(keep)]


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def rank_features(X: pd.DataFrame, y, estimator=None, method: str = "permutation", n_splits: int = 3,
                  n_repeats: int = 3, random_state: int = RANDOM_STATE) -> pd.Series:
    """Importance per feature, sorted descending. Permutation importance = mean drop in ROC-AUC on
    inner validation folds (robust to scale/cardinality); 'impurity' = RF mean decrease in impurity."""
    estimator = estimator if estimator is not None else default_estimator(random_state)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y))
    if method == "impurity":
        m = clone(estimator).fit(X, y)
        return pd.Series(m.feature_importances_, index=X.columns).sort_values(ascending=False)
    if method != "permutation":
        raise ValueError("method must be 'permutation' or 'impurity'")
    imps = []
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=random_state).split(X, y):
        m = clone(estimator).fit(X.iloc[tr], y.iloc[tr])
        r = permutation_importance(m, X.iloc[va], y.iloc[va], scoring="roc_auc", n_repeats=n_repeats,
                                   random_state=random_state, n_jobs=1)
        imps.append(r.importances_mean)
    return pd.Series(np.mean(imps, axis=0), index=X.columns).sort_values(ascending=False)


# ---------------------------------------------------------------------------
# Nested selection
# ---------------------------------------------------------------------------
def nested_selection(X: pd.DataFrame, y, k_grid=(3, 5, 8, 10, 12, 15, 20, None), estimator=None,
                     method: str = "permutation", corr_threshold: float = 0.9, n_splits: int = 5,
                     n_repeats: int = 3, random_state: int = RANDOM_STATE, log=None):
    """Returns (curve, picks): per-fold metrics for each k, and the features picked per fold/k.
    ``None`` in k_grid means "all features left after pruning"."""
    estimator = estimator if estimator is not None else default_estimator(random_state)
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y).astype(int))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    curve, picks = [], []
    for i, (tr, va) in enumerate(rskf.split(X, y)):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        kept = prune_correlated(X_tr, y_tr, corr_threshold)
        ranking = rank_features(X_tr[kept], y_tr, estimator, method, random_state=random_state + i)
        for k in k_grid:
            top = list(ranking.index[: (len(ranking) if k is None else min(k, len(ranking)))])
            m = clone(estimator).fit(X_tr[top], y_tr)
            p = m.predict_proba(X.iloc[va][top])[:, 1]
            yv = y.iloc[va]
            curve.append({"repeat": i // n_splits, "fold": i % n_splits, "k": "all" if k is None else int(k),
                          "n_features": len(top), "roc_auc": roc_auc_score(yv, p),
                          "pr_auc": average_precision_score(yv, p), "brier": brier_score_loss(yv, p)})
            picks.extend({"repeat": i // n_splits, "fold": i % n_splits, "k": "all" if k is None else int(k),
                          "feature": f, "rank": r + 1} for r, f in enumerate(top))
        if log:
            log.info("  outer fold %d/%d done (%d features after pruning)", i + 1, n_splits * n_repeats, len(kept))
    return pd.DataFrame(curve), pd.DataFrame(picks)


def summarise_curve(curve: pd.DataFrame) -> pd.DataFrame:
    g = curve.groupby("k", sort=False)
    out = g[["roc_auc", "pr_auc", "brier", "n_features"]].mean()
    out["roc_auc_se"] = g["roc_auc"].std(ddof=1) / np.sqrt(g.size())
    out["roc_auc_std"] = g["roc_auc"].std(ddof=1)
    return out


def choose_k(curve: pd.DataFrame):
    """One-standard-error rule on mean ROC-AUC: the smallest k whose mean is within 1 SE of the best."""
    s = summarise_curve(curve)
    best = s["roc_auc"].idxmax()
    limit = s.loc[best, "roc_auc"] - s.loc[best, "roc_auc_se"]
    ok = s[s["roc_auc"] >= limit]
    return ok["n_features"].idxmin()


def selection_frequency(picks: pd.DataFrame, k) -> pd.Series:
    """Share of outer folds in which each feature was in the top-k."""
    sub = picks[picks["k"] == k]
    n_folds = sub.groupby(["repeat", "fold"]).ngroups
    return (sub.groupby("feature").size() / max(n_folds, 1)).sort_values(ascending=False)


def final_ranking(X: pd.DataFrame, y, estimator=None, method: str = "permutation", corr_threshold: float = 0.9,
                  random_state: int = RANDOM_STATE) -> pd.Series:
    """Steps 1-2 on all rows: the deployable ranking (take the first k)."""
    kept = prune_correlated(X, y, corr_threshold)
    return rank_features(X[kept], y, estimator, method, n_splits=5, n_repeats=5, random_state=random_state)
