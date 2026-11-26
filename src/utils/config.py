"""Configuration loading.

Reads ``config/config.yaml`` and optionally deep-merges ``config/config.<DS_ENV>.yaml`` on top.
``DS_CONFIG`` points to an alternative base file.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"
ENV_VAR = "DS_ENV"
CONFIG_VAR = "DS_CONFIG"


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (override or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = val
    return out


def load_config(path: str | Path | None = None, env: str | None = None) -> dict[str, Any]:
    """Load the project config, applying an optional environment overlay."""
    path = Path(path or os.environ.get(CONFIG_VAR, DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    env = env or os.environ.get(ENV_VAR)
    if env:
        overlay = path.with_name(f"{path.stem}.{env}{path.suffix}")
        if overlay.exists():
            with open(overlay, encoding="utf-8") as fh:
                cfg = _deep_merge(cfg, yaml.safe_load(fh) or {})

    cfg.setdefault("_meta", {})["root"] = str(Path(cfg.get("project", {}).get("root", PROJECT_ROOT)))
    return cfg


def resolve_path(cfg: dict, rel: str | Path | None) -> Path | None:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    if rel is None:
        return None
    p = Path(rel)
    return p if p.is_absolute() else Path(cfg["_meta"]["root"]) / p


def quantile_dummy_names(column: str, n_quantiles: int) -> list[str]:
    return [f"{column}_quantile_{i}" for i in range(1, n_quantiles + 2)]


def get_group_config(cfg: dict, group: str) -> dict[str, Any]:
    """Return a group block with the full model feature list resolved.

    Model features = ``base_features`` + engineered features + quantile dummies
    (``<col>_quantile_1`` ... ``_<n+1>``). A group may override ``engineered`` and
    ``quantile_columns``; otherwise the ``features`` defaults apply.
    """
    if group not in cfg["groups"]:
        raise KeyError(f"Unknown group '{group}'. Options: {list(cfg['groups'])}")
    g = copy.deepcopy(cfg["groups"][group])
    g["name"] = group

    fcfg = cfg["features"]
    g["engineered"] = list(g.get("engineered", fcfg.get("engineered", [])))
    g["quantile_columns"] = list(g.get("quantile_columns", fcfg["quantile_bins"]["columns"]))
    n_q = len(fcfg["quantile_bins"]["quantiles"])
    dummies = [d for col in g["quantile_columns"] for d in quantile_dummy_names(col, n_q)]
    # a quantile column (raw or engineered) is replaced by its dummies, never kept as-is
    base = [f for f in g["base_features"] if f not in g["quantile_columns"]]
    engineered = [f for f in g["engineered"] if f not in g["quantile_columns"]]
    g["features"] = list(dict.fromkeys(base + engineered + dummies))
    return g


def modelling_groups(cfg: dict) -> list[str]:
    """Groups with a concrete filter value (the per-group models); falls back to all groups."""
    named = [g for g, b in cfg["groups"].items() if b.get("filter_value") is not None]
    return named or list(cfg["groups"])
