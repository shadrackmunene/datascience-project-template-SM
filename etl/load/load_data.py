"""Load: persist tables, predictions and versioned model bundles."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata


def timestamp(fmt: str = "%Y%m%d_%H%M") -> str:
    return datetime.now().strftime(fmt)


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.ndarray, pd.Index)):
        return o.tolist()
    return str(o)


def write_json(obj: dict, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")
    return path


def write_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".csv":
        df.to_csv(path, index=index)
    elif suffix in (".xlsx", ".xls"):
        df.to_excel(path, index=index)
    elif suffix == ".parquet":
        df.to_parquet(path, index=index)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return path


def save_model_bundle(bundle: dict, models_dir: str | Path, scope: str, model_name: str, ts: str | None = None) -> Path:
    """Save ``models/<scope>/<model>_<ts>.joblib`` + metadata JSON and point ``latest.json`` at it."""
    ts = ts or timestamp()
    out_dir = Path(models_dir) / scope
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{model_name}_{ts}.joblib"
    joblib.dump(bundle, path)
    meta = {k: v for k, v in bundle.items() if k not in ("model", "preprocessor")}
    write_json(meta, path.with_suffix(".json"))
    write_json({"bundle": path.name, "updated": ts}, out_dir / "latest.json")
    return path


def write_ranked_predictions(tmp_path: Path, final_path: Path, probabilities: np.ndarray, ascending: bool = True,
                             chunksize: int = 200_000, rank_col: str = "rank") -> Path:
    """Second pass over a chunk-scored CSV: add a global rank (1 = lowest probability if ascending)."""
    ranks = rankdata(probabilities if ascending else -probabilities, method="ordinal").astype(int)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    start = 0
    for i, chunk in enumerate(pd.read_csv(tmp_path, chunksize=chunksize, low_memory=False)):
        chunk[rank_col] = ranks[start:start + len(chunk)]
        start += len(chunk)
        chunk.to_csv(final_path, mode="w" if i == 0 else "a", header=i == 0, index=False)
    Path(tmp_path).unlink(missing_ok=True)
    return final_path
