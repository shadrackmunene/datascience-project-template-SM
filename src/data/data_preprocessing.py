"""Stateful preprocessing, *fitted on training rows only* and reused at scoring time:

    impute raw inputs -> engineered features -> quantile buckets -> select features
    -> fill residual NaN (train medians) -> scale non-binary numerics

Wrapped in ``src.models.TabularModel``, this transformer is refitted inside every CV fold and
saved with the deployed model, so scores never depend on the scoring batch and validation rows
never leak into imputation, cut-points or scaling.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from src.data.feature_engineering import add_engineered_features
from src.utils.logger import LOGGER_NAME

log = logging.getLogger(LOGGER_NAME)
IMPUTERS = ("median", "iterative", "mice_rf", "none")


def _cut_key(q: float) -> str:
    return f"q{int(round(q * 100))}"


def assign_quantile_series(series: pd.Series, cuts: dict) -> np.ndarray:
    """Vectorised bucketing into 1..len(cuts)+1; NaN -> 0 (no bucket), never the top bucket."""
    ordered = [cuts[k] for k in sorted(cuts, key=lambda k: int(k[1:]))]
    vals = series.to_numpy(dtype=float)
    buckets = np.searchsorted(np.asarray(ordered), vals, side="left") + 1
    buckets[np.isnan(vals)] = 0
    return buckets


def make_imputer(kind: str, random_state: int = 42):
    """'median' | 'iterative' (BayesianRidge MICE) | 'mice_rf' (random-forest MICE, slow) | 'none'."""
    if kind == "none":
        return None
    if kind == "median":
        from sklearn.impute import SimpleImputer

        return SimpleImputer(strategy="median", keep_empty_features=True)
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer

    if kind == "iterative":
        return IterativeImputer(max_iter=10, random_state=random_state, keep_empty_features=True)
    if kind == "mice_rf":
        from sklearn.ensemble import RandomForestRegressor

        return IterativeImputer(estimator=RandomForestRegressor(n_estimators=50, random_state=random_state, n_jobs=-1),
                                max_iter=10, random_state=random_state, keep_empty_features=True)
    raise ValueError(f"impute must be one of {IMPUTERS}, got '{kind}'")


class TabularPreprocessor(BaseEstimator, TransformerMixin):
    """Fit on raw training inputs; transform any frame (extra columns are ignored).

    Parameters
    ----------
    features : model feature names (output columns, in order)
    quantile_columns : raw (or engineered) columns replaced by quantile-bucket dummies
    engineered : engineered feature names to build (see ``src.data.feature_engineering``)
    engineering_params : passed to the engineered-feature functions
    input_columns : raw columns consumed; default = numeric columns seen at fit
    impute : see ``make_imputer``
    """

    def __init__(self, features: list[str], quantile_columns=(), quantiles=(0.25, 0.5, 0.75, 0.9),
                 scale_numeric=True, impute="median", engineered=(), engineering_params=None,
                 input_columns=None, random_state=42):
        self.features = features
        self.quantile_columns = quantile_columns
        self.quantiles = quantiles
        self.scale_numeric = scale_numeric
        self.impute = impute
        self.engineered = engineered
        self.engineering_params = engineering_params
        self.input_columns = input_columns
        self.random_state = random_state

    # -- helpers --------------------------------------------------------------
    @staticmethod
    def _numeric(df: pd.DataFrame) -> pd.DataFrame:
        return df.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(float)

    def _impute_inputs(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.imputer_ is None:
            return X
        out = pd.DataFrame(self.imputer_.transform(X), columns=X.columns, index=X.index)
        if self.binary_inputs_:  # keep dummies 0/1 after model-based imputation
            out[self.binary_inputs_] = out[self.binary_inputs_].clip(0, 1).round()
        return out

    def _engineer(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.engineered:
            return X
        return add_engineered_features(X, self.engineered, self.engineering_params)

    def _bin(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        n_buckets = len(self.quantiles) + 1
        for col, cuts in self.cutpoints_.items():
            if col not in out:
                continue
            b = assign_quantile_series(out[col], cuts)
            for i in range(1, n_buckets + 1):
                out[f"{col}_quantile_{i}"] = (b == i).astype(int)
            out = out.drop(columns=[col])
        return out

    # -- sklearn API ----------------------------------------------------------
    def fit(self, df: pd.DataFrame, y=None):
        cols = list(self.input_columns) if self.input_columns is not None else \
            df.select_dtypes(include=[np.number, "bool"]).columns.tolist()
        missing_inputs = [c for c in cols if c not in df.columns]
        if missing_inputs:
            raise KeyError(f"Training frame is missing input columns: {missing_inputs}")
        self.input_columns_ = cols
        X = self._numeric(df[cols])
        self.binary_inputs_ = [c for c in cols if set(X[c].dropna().unique()) <= {0.0, 1.0}]
        self.imputer_ = make_imputer(self.impute, self.random_state)
        if self.imputer_ is not None:
            self.imputer_.fit(X)
        base = self._engineer(self._impute_inputs(X))

        self.cutpoints_ = {}
        for col in self.quantile_columns:
            q = base[col].quantile(list(self.quantiles))
            self.cutpoints_[col] = {_cut_key(k): float(v) for k, v in q.items()}

        F = self._bin(base)
        missing = [f for f in self.features if f not in F.columns]
        if missing:
            raise KeyError(f"Training frame is missing required features: {missing}")
        F = self._numeric(F[self.features])
        self.medians_ = F.median().fillna(0.0)
        self.scale_cols_ = [c for c in self.features if F[c].dropna().nunique() > 2] if self.scale_numeric else []
        self.scaler_ = None
        if self.scale_cols_:
            self.scaler_ = StandardScaler().fit(F[self.scale_cols_].fillna(self.medians_[self.scale_cols_]))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        absent = [c for c in self.input_columns_ if c not in df.columns]
        self.last_missing_features_ = absent
        X = df.reindex(columns=self.input_columns_)
        absent_binary = [c for c in absent if c in self.binary_inputs_]
        absent_cont = [c for c in absent if c not in self.binary_inputs_]
        if absent_binary:  # an unseen dummy level in this batch simply means 0
            X[absent_binary] = 0
        if absent_cont and absent_cont != getattr(self, "_warned_missing", None):
            self._warned_missing = absent_cont
            log.warning("%d absent feature input(s) will be imputed: %s", len(absent_cont), absent_cont)
        X = self._impute_inputs(self._numeric(X))

        F = self._numeric(self._bin(self._engineer(X)).reindex(columns=self.features, fill_value=0))
        F = F.fillna(self.medians_)
        if self.scaler_ is not None:
            F[self.scale_cols_] = self.scaler_.transform(F[self.scale_cols_])
        return F

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.features, dtype=object)
