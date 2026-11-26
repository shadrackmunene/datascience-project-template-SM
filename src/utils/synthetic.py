"""Synthetic data matching the example config. Used by the tests and by
``pipelines.make_example_data`` so the whole workflow runs before any real data exists.

Delete or replace once the project has real data; nothing else depends on it except tests.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CATEGORIES = ["x", "y", "z"]


def _features(rng: np.random.Generator, n: int, group: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({
        "num_1": rng.lognormal(3 + 0.5 * group, 0.6, n),   # scale differs by group
        "num_2": rng.poisson(20, n) + 1.0,
        "num_3": rng.uniform(0, 1, n),
        "num_4": rng.normal(0, 1, n),
        "count_1": rng.poisson(10, n),
        "flag_1": rng.integers(0, 2, n),
        "flag_2": rng.integers(0, 2, n),
    })
    df["cat_1"] = rng.choice(CATEGORIES, n, p=[0.5, 0.3, 0.2])
    return df


def _logit(df: pd.DataFrame, group: np.ndarray) -> np.ndarray:
    z1 = (np.log(df["num_1"]) - np.log(df["num_1"]).groupby(group).transform("mean")).to_numpy()
    return 1.2 * z1 - 1.5 * (df["num_3"].to_numpy() - 0.5) + 1.0 * df["flag_1"].to_numpy() \
        - 0.7 * (df["cat_1"] == "x").to_numpy() - 0.3


def make_cleaned_table(n: int = 400, seed: int = 0, missing_share: float = 0.05, id_col: str = "record_id",
                       group_col: str = "group", target: str = "target") -> pd.DataFrame:
    """One-hot encoded modelling table with a binary target and a little missingness."""
    rng = np.random.default_rng(seed)
    group = rng.integers(0, 2, n)
    df = _features(rng, n, group)
    df[target] = (rng.uniform(size=n) < 1 / (1 + np.exp(-_logit(df, group)))).astype(int)
    df = pd.concat([df.drop(columns="cat_1"), pd.get_dummies(df["cat_1"], prefix="cat_1").astype(int)], axis=1)
    for c in ("cat_1_x", "cat_1_y", "cat_1_z"):
        if c not in df:
            df[c] = 0
    for col in ("num_2", "num_4"):
        df.loc[rng.uniform(size=n) < missing_share, col] = np.nan
    df.insert(0, group_col, group)
    df.insert(0, id_col, [f"R{100000 + i}" for i in range(n)])
    return df


def make_scoring_input(n: int = 230, seed: int = 1, group_value: int = 1, id_col: str = "record_id",
                       group_col: str = "group") -> pd.DataFrame:
    """Unlabelled data in its raw form (text categorical), as it would arrive for scoring."""
    rng = np.random.default_rng(seed)
    group = np.full(n, group_value)
    df = _features(rng, n, group)
    df.insert(0, group_col, group_value)
    df.insert(0, id_col, [f"S{group_value}_{i:06d}" for i in range(n)])
    return df
