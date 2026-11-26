"""Deterministic (stateless) feature engineering shared by training and scoring.

>>> PROJECT-SPECIFIC: replace the example features below with your own. <<<

Each engineered feature is registered with the raw columns it needs, so the pipelines know
which inputs to supply. A feature function takes the frame and the ``features.engineering_params``
dict from the config and returns one column. Register a feature, then list its name in
``features.engineered`` (or a group's ``engineered``) to use it. Unused features cost nothing.

Anything that must be *fitted* (cut-points, scalers, imputers) does not belong here; it lives
in ``src.data.data_preprocessing.TabularPreprocessor`` so it is refitted inside every CV fold.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

FeatureFn = Callable[[pd.DataFrame, dict], pd.Series]
REGISTRY: dict[str, tuple[list[str], FeatureFn]] = {}


def register(name: str, sources: list[str]):
    """Decorator: add a feature to the registry with the raw columns it reads."""
    def deco(fn: FeatureFn) -> FeatureFn:
        REGISTRY[name] = (list(sources), fn)
        return fn
    return deco


# ---------------------------------------------------------------------------
# Example features (TODO: replace with your project's features)
# ---------------------------------------------------------------------------
@register("num_1_per_num_2", ["num_1", "num_2"])
def _ratio(df: pd.DataFrame, params: dict) -> pd.Series:
    """Ratio. A zero denominator gives NaN (filled later), never inf."""
    return df["num_1"] / df["num_2"].replace(0, np.nan)


@register("num_1_x_num_3", ["num_1", "num_3"])
def _interaction(df: pd.DataFrame, params: dict) -> pd.Series:
    return df["num_1"] * df["num_3"]


@register("count_1_above_threshold", ["count_1"])
def _flag(df: pd.DataFrame, params: dict) -> pd.Series:
    """Threshold flag; the cut-off comes from the config so it is not hard-coded."""
    return (df["count_1"] > params.get("count_threshold", 10)).astype(int)


# ---------------------------------------------------------------------------
# Machinery (generic; no need to edit)
# ---------------------------------------------------------------------------
def engineered_names() -> list[str]:
    return list(REGISTRY)


def is_engineered(name: str) -> bool:
    return name in REGISTRY


def engineering_sources(names) -> list[str]:
    """Raw columns needed to build the given engineered features."""
    unknown = [n for n in names if n not in REGISTRY]
    if unknown:
        raise KeyError(f"Unknown engineered feature(s) {unknown}. Registered: {engineered_names()}")
    return list(dict.fromkeys(c for n in names for c in REGISTRY[n][0]))


def add_engineered_features(df: pd.DataFrame, names=None, params: dict | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with the requested engineered columns added (all registered if None)."""
    names = engineered_names() if names is None else list(names)
    engineering_sources(names)  # validates names
    out = df.copy()
    for n in names:
        out[n] = REGISTRY[n][1](out, params or {})
    return out


def one_hot_encode(df: pd.DataFrame, columns: list[str], max_levels: int = 50) -> pd.DataFrame:
    """Full (non-dropped) integer dummies for the *text* categorical columns present in ``df``.

    No level is dropped, so the output does not depend on which levels appear in a batch; the
    model's feature list picks the dummies it needs. Numeric columns are skipped, and columns
    with more than ``max_levels`` levels raise rather than exploding into thousands of columns.
    """
    cols = [c for c in columns if c in df.columns
            and (df[c].dtype == object or str(df[c].dtype) in ("category", "string", "bool"))]
    if not cols:
        return pd.DataFrame(index=df.index)
    too_many = {c: int(df[c].nunique()) for c in cols if df[c].nunique() > max_levels}
    if too_many:
        raise ValueError(f"Refusing to one-hot encode high-cardinality columns: {too_many}")
    return pd.get_dummies(df[cols].astype("object"), prefix=cols, dummy_na=False).astype(int)


def derive_scoring_columns(df: pd.DataFrame, categoricals: list[str]) -> pd.DataFrame:
    """Turn raw scoring data into the training column space.

    PROJECT-SPECIFIC hook: add any recoding your cleaning step applied to the training data
    (renames, sentinel values to NaN, unit conversions) so scoring rows match training rows.
    """
    out = df.copy()
    # Example: negative sentinels mean "missing".
    # for col in ("distance_m",):
    #     if col in out:
    #         out[col] = out[col].where(out[col] >= 0)
    dummies = one_hot_encode(out, categoricals)
    dummies = dummies.drop(columns=[c for c in dummies.columns if c in out.columns])
    return pd.concat([out, dummies], axis=1)
