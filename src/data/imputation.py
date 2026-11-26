"""Missing-data handling for the impute-once training table (``pipelines.build_training_data``).

MICE is fitted on each group's full table before any train/test split. That is a small,
deliberate leakage risk traded for every model seeing identical data; if it matters for your
project, set ``training.impute`` to median/iterative so imputation is refitted inside each fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def missing_report(df: pd.DataFrame, threshold: float = 0.3) -> pd.DataFrame:
    """Missing fraction per column, flagging those above ``threshold``."""
    frac = df.isna().mean().sort_values(ascending=False)
    return pd.DataFrame({"missing_fraction": frac, "above_threshold": frac > threshold})


def columns_to_impute(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> tuple[list, list, list]:
    """Return (all, categorical, numeric) columns that contain NaNs, excluding ``exclude``."""
    na = [c for c in df.columns[df.isna().any()] if c not in exclude]
    cat = [c for c in na if df[c].dtype.kind in "OSUb" or str(df[c].dtype) == "category"]
    num = [c for c in na if c not in cat and np.issubdtype(df[c].dtype, np.number)]
    return na, cat, num


def impute_mice(df: pd.DataFrame, num_features: list[str], cat_features: list[str] | None = None,
                random_state: int = 42, max_iter: int = 10) -> pd.DataFrame:
    """MICE (IterativeImputer with random-forest estimators). Returns a new frame."""
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    out = df.copy()
    if num_features and out[num_features].isna().values.any():
        imp = IterativeImputer(estimator=RandomForestRegressor(random_state=random_state), max_iter=max_iter,
                               random_state=random_state)
        out[num_features] = imp.fit_transform(out[num_features])

    if cat_features and out[cat_features].isna().values.any():
        codes = out[cat_features].apply(lambda s: pd.Series(pd.factorize(s)[0], index=s.index).replace(-1, np.nan))
        imp = IterativeImputer(estimator=RandomForestClassifier(random_state=random_state), max_iter=max_iter,
                               random_state=random_state)
        out[cat_features] = np.round(imp.fit_transform(codes))
    return out


def before_after_imputation_stats(df_before: pd.DataFrame, df_after: pd.DataFrame,
                                  num_features: list[str]) -> pd.DataFrame:
    if not num_features:
        return pd.DataFrame()
    before = df_before[num_features].mean().rename("before")
    after = df_after[num_features].mean().rename("after")
    out = pd.concat([before, after], axis=1)
    out["difference"] = out["after"] - out["before"]
    return out
