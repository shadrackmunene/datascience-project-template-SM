"""Helpers shared by the pipelines: load a group's frame, build its preprocessor and model."""
from __future__ import annotations

import pandas as pd

from etl.extract.extract_data import read_training_table
from etl.transform.transform_data import engineered_to_build, model_input_columns, prepare_training_frame
from src.data.data_preprocessing import TabularPreprocessor
from src.models.tabular_model import TabularModel
from src.models.training import build_model
from src.utils.config import get_group_config, resolve_path
from src.utils.logger import get_logger


def pipeline_logger(cfg: dict):
    return get_logger(log_dir=resolve_path(cfg, cfg["paths"]["logs"]))


def make_preprocessor(cfg: dict, gcfg: dict, inputs: list[str], impute: str | None = None) -> TabularPreprocessor:
    f, t = cfg["features"], cfg["training"]
    return TabularPreprocessor(
        features=gcfg["features"],
        quantile_columns=list(gcfg.get("quantile_columns", f["quantile_bins"]["columns"])),
        quantiles=tuple(f["quantile_bins"]["quantiles"]),
        scale_numeric=f.get("scale_numeric", True),
        impute=impute or t.get("impute", "median"),
        engineered=engineered_to_build(cfg, gcfg),
        engineering_params=dict(f.get("engineering_params") or {}),
        input_columns=inputs,
        random_state=cfg["project"]["random_state"],
    )


def make_model(cfg: dict, gcfg: dict, inputs: list[str], model_name: str, params: dict | None = None,
               impute: str | None = None, use_smote: bool = False, calibration: str | None = None) -> TabularModel:
    seed = cfg["project"]["random_state"]
    return TabularModel(make_preprocessor(cfg, gcfg, inputs, impute), build_model(model_name, params or {}, seed),
                        use_smote=use_smote, random_state=seed, calibration=calibration)


def load_group_frame(cfg: dict, gcfg: dict, training_table=None) -> pd.DataFrame:
    return prepare_training_frame(read_training_table(cfg, training_table), cfg, gcfg)


def group_xy(cfg: dict, group: str, training_table=None):
    """(group config, input columns, X, y) for one group, indices reset."""
    gcfg = get_group_config(cfg, group)
    frame = load_group_frame(cfg, gcfg, training_table)
    inputs = model_input_columns(cfg, gcfg)
    X = frame[inputs].reset_index(drop=True)
    y = frame[cfg["data"]["target"]].astype(int).reset_index(drop=True)
    return gcfg, inputs, X, y
