"""Lightweight data contracts checked at pipeline boundaries.

Hard failures raise ``DataValidationError``; soft issues are returned as warnings in a
report dict so pipelines can log them (and tests can assert on them).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.utils.logger import LOGGER_NAME

log = logging.getLogger(LOGGER_NAME)


class DataValidationError(ValueError):
    """Raised when a dataset breaks a pipeline contract."""


def validate_required_columns(df: pd.DataFrame, columns: list[str], context: str = "") -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise DataValidationError(f"{context or 'Frame'} is missing required columns: {missing}")


def validate_target(df: pd.DataFrame, target: str, min_class_count: int = 5) -> dict:
    validate_required_columns(df, [target], "Target check")
    y = df[target]
    if y.isna().any():
        raise DataValidationError(f"Target '{target}' has {int(y.isna().sum())} missing values")
    values = set(pd.unique(y))
    if not values <= {0, 1}:
        raise DataValidationError(f"Target '{target}' must be binary 0/1, found {sorted(values)}")
    counts = y.value_counts().to_dict()
    if len(counts) < 2 or min(counts.values()) < min_class_count:
        raise DataValidationError(f"Target '{target}' has too few examples per class: {counts}")
    return {"class_counts": {int(k): int(v) for k, v in counts.items()}, "positive_rate": float(y.mean())}


def validate_training_frame(df: pd.DataFrame, features: list[str], target: str, id_col: str | None = None,
                            max_missing_fraction: float = 0.3) -> dict:
    """Contract for the modelling table entering ``train_pipeline``.

    ``features`` here are the raw *input* columns (before engineering and binning).
    """
    validate_required_columns(df, features + [target], "Training frame")
    report = {"n_rows": int(len(df)), "warnings": []}
    report.update(validate_target(df, target))

    num = df[features].select_dtypes(include=[np.number])
    non_numeric = sorted(set(features) - set(num.columns))
    if non_numeric:
        raise DataValidationError(f"Non-numeric feature columns: {non_numeric}")

    miss = df[features].isna().mean()
    high = miss[miss > max_missing_fraction]
    if not high.empty:
        report["warnings"].append(f"High missingness (> {max_missing_fraction:.0%}): {high.round(3).to_dict()}")

    inf_cols = [c for c in num.columns if np.isinf(num[c]).any()]
    if inf_cols:
        report["warnings"].append(f"Infinite values in: {inf_cols}")

    constant = [c for c in features if df[c].nunique(dropna=True) <= 1]
    if constant:
        report["warnings"].append(f"Constant features (no signal): {constant}")

    if id_col and id_col in df:
        dups = int(df[id_col].duplicated().sum())
        if dups:
            report["warnings"].append(f"{dups} duplicated '{id_col}' values")

    for w in report["warnings"]:
        log.warning(w)
    return report


def validate_scoring_frame(df: pd.DataFrame, required: list[str], max_absent_share: float = 0.2) -> dict:
    """Fail if too many model inputs are absent from a scoring batch (they would be imputed)."""
    absent = [c for c in required if c not in df.columns]
    share = len(absent) / max(len(required), 1)
    if share > max_absent_share:
        raise DataValidationError(
            f"{len(absent)}/{len(required)} model inputs absent from scoring data ({share:.0%}): {absent}"
        )
    if absent:
        log.warning("Scoring data lacks %d model input(s); they will be filled: %s", len(absent), absent)
    return {"n_rows": int(len(df)), "absent_inputs": absent}
