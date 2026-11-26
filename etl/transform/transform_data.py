"""Transform: turn extracted tables into model-ready frames.

Stateless transforms only; anything fitted (imputer, cut-points, scaler) lives in
``src.data.TabularPreprocessor`` and is stored with the model.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.data.feature_engineering import derive_scoring_columns, engineering_sources, is_engineered
from src.data.imputation import columns_to_impute, impute_mice, missing_report
from src.utils.logger import LOGGER_NAME

log = logging.getLogger(LOGGER_NAME)


def clean_id(df: pd.DataFrame, col: str) -> pd.Series:
    """Normalise IDs for joining: 4566.0 / '4,566' / ' 4566 ' -> '4566'; missing -> ''."""
    def _one(x):
        if isinstance(x, (int, float, np.integer, np.floating)) and not pd.isna(x):
            return str(int(round(x)))
        return x

    return (df[col].apply(_one).astype(str).str.replace(",", "", regex=False).str.strip()
            .replace({"nan": "", "None": ""}))


def build_target(df: pd.DataFrame, source_col: str, target: str = "target", positive_values=(1,)) -> pd.DataFrame:
    """target = 1 where ``source_col`` is in ``positive_values``, 0 otherwise, NaN where the source is NaN."""
    out = df.copy()
    out[target] = out[source_col].isin(list(positive_values)).astype(float)
    out.loc[out[source_col].isna(), target] = np.nan
    return out


def filter_group(df: pd.DataFrame, group_col: str | None, value) -> pd.DataFrame:
    if value is None or group_col is None:
        return df.copy()
    return df[df[group_col] == value].copy()


def engineered_to_build(cfg: dict, gcfg: dict) -> list[str]:
    """Engineered features a group's preprocessor must compute: its own plus any quantile
    column that is itself an engineered feature."""
    qcols = gcfg.get("quantile_columns", cfg["features"]["quantile_bins"]["columns"])
    return list(dict.fromkeys(list(gcfg.get("engineered", [])) + [q for q in qcols if is_engineered(q)]))


def model_input_columns(cfg: dict, gcfg: dict) -> list[str]:
    """Raw columns a model consumes: non-engineered base features, the sources of its engineered
    features, and raw quantile columns. Engineered columns are built inside the preprocessor."""
    qcols = gcfg.get("quantile_columns", cfg["features"]["quantile_bins"]["columns"])
    base = [c for c in gcfg["base_features"] if not is_engineered(c)]
    raw_q = [q for q in qcols if not is_engineered(q)]
    return list(dict.fromkeys(base + engineering_sources(engineered_to_build(cfg, gcfg)) + raw_q))


def prepare_training_frame(df: pd.DataFrame, cfg: dict, gcfg: dict) -> pd.DataFrame:
    """Group filter. Imputation and feature engineering happen later, inside the fitted
    preprocessor (per CV fold). PROJECT-SPECIFIC row-level corrections can go here."""
    return filter_group(df, cfg["data"].get("group_col"), gcfg.get("filter_value")).reset_index(drop=True)


def prepare_scoring_frame(chunk: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    return derive_scoring_columns(chunk, cfg["features"].get("scoring_categoricals", []))


def impute_by_group(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """MICE-impute each group separately (or the whole table if there is no group column).
    Returns (frame, report)."""
    d = cfg["data"]
    gcol = d.get("group_col")
    seed = cfg["project"].get("random_state", 42)
    exclude = tuple(c for c in (d["target"], d["id_col"], gcol) if c)
    parts, report = [], {}
    groups = df.groupby(gcol, sort=True) if gcol else [("all", df)]
    for value, part in groups:
        miss = missing_report(part[[c for c in d["input_vars"] if c in part]], d["max_missing_fraction"])
        _, cat, num = columns_to_impute(part, exclude=exclude)
        log.info("Group %s: imputing %d numeric / %d categorical columns", value, len(num), len(cat))
        parts.append(impute_mice(part, num, cat, random_state=seed))
        report[str(value)] = {"n_rows": int(len(part)), "imputed_numeric": num, "imputed_categorical": cat,
                              "high_missing": miss.index[miss["above_threshold"]].tolist()}
    out = pd.concat(parts, axis=0).sort_index()
    return out.loc[:, ~out.columns.duplicated()], report
