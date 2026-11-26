"""Extract: read source tables, scoring inputs and model bundles. No transformation here."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pandas as pd

from src.utils.config import resolve_path


def read_table(path: str | Path, **kwargs) -> pd.DataFrame:
    """Read csv / xlsx / parquet / pkl by file extension."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path, **kwargs)
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(path, **kwargs)
    if suffix == ".parquet":
        return pd.read_parquet(path, **kwargs)
    if suffix == ".pkl":
        return pd.read_pickle(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def read_cleaned_table(cfg: dict, usecols: list[str] | None = None) -> pd.DataFrame:
    """Output of the cleaning step (``data.cleaned_table``)."""
    return read_table(resolve_path(cfg, cfg["data"]["cleaned_table"]), usecols=usecols)


def read_training_table(cfg: dict, path: str | Path | None = None) -> pd.DataFrame:
    """Imputed modelling table produced by ``pipelines.build_training_data``."""
    return read_table(resolve_path(cfg, path or cfg["data"]["training_table"]))


def file_sha256(path: str | Path, chunk: int = 1 << 20) -> str:
    """Content hash recorded in model bundles, proving which exact data a model was trained on."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def iter_scoring_input(path: str | Path, chunksize: int = 200_000) -> Iterator[pd.DataFrame]:
    """Stream a (possibly very large) CSV in chunks."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False)


def load_model_bundle(cfg: dict, scope: str, path: str | Path | None = None) -> dict:
    """Load a saved bundle; defaults to the pointer in ``models/<scope>/latest.json``."""
    if path is None:
        pointer = resolve_path(cfg, cfg["paths"]["models"]) / scope / "latest.json"
        if not pointer.exists():
            raise FileNotFoundError(f"No trained model for '{scope}' ({pointer}). Run the train pipeline first.")
        path = pointer.parent / json.loads(pointer.read_text())["bundle"]
    return joblib.load(path)
