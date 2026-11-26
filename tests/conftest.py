"""Shared fixtures. Everything here is synthetic; tests never read real project data.

The suite runs on ``tests/test_config.yaml`` and the test-only engineered features registered
below, so it is independent of the project's own config and feature definitions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.feature_engineering import REGISTRY, register
from src.utils.config import load_config
from src.utils.synthetic import make_cleaned_table, make_scoring_input

TEST_CONFIG = Path(__file__).with_name("test_config.yaml")

# --- test-only engineered features ------------------------------------------------
if "t_ratio" not in REGISTRY:
    register("t_ratio", ["num_1", "num_2"])(lambda df, p: df["num_1"] / df["num_2"].replace(0, np.nan))
    register("t_interaction", ["num_1", "num_3"])(lambda df, p: df["num_1"] * df["num_3"])
    register("t_flag", ["count_1"])(lambda df, p: (df["count_1"] > p.get("count_threshold", 10)).astype(int))


@pytest.fixture
def ds_caplog(caplog):
    """caplog for the project logger (which does not propagate to the root logger)."""
    import logging

    from src.utils.logger import LOGGER_NAME

    logger = logging.getLogger(LOGGER_NAME)
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger=LOGGER_NAME)
    yield caplog
    logger.removeHandler(caplog.handler)


@pytest.fixture
def training_table():
    return make_cleaned_table(400, seed=0)


@pytest.fixture
def cfg(tmp_path):
    """Test config with its project root redirected to a temp directory."""
    c = load_config(TEST_CONFIG)
    c["_meta"]["root"] = str(tmp_path)
    return c


@pytest.fixture
def project(cfg, tmp_path, training_table):
    """Temp project on disk: cleaned + training tables and one scoring input per group."""
    (tmp_path / "data/processed").mkdir(parents=True)
    (tmp_path / "data/external").mkdir(parents=True)
    training_table.to_csv(tmp_path / "data/processed/training_table.csv", index=False)
    training_table.to_csv(tmp_path / "data/processed/cleaned_table.csv", index=False)
    make_scoring_input(230, seed=1, group_value=1).to_csv(tmp_path / "data/external/scoring_input_a.csv", index=False)
    make_scoring_input(230, seed=2, group_value=0).to_csv(tmp_path / "data/external/scoring_input_b.csv", index=False)
    return cfg
