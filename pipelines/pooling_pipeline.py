"""Pipeline 7: is one pooled model better than one model per group?

Every variant is scored *within each group* on the *same* held-out rows (repeated K-fold
stratified by group x target), so the comparison is paired. A pooled AUC across groups would be
inflated by differing base rates alone, so it is never reported.

Variants (each group's metrics come only from that group's held-out rows):
  separate|own            per-group model, that group's configured features (production)
  separate|union          per-group model, union of all groups' features
  pooled|union+group      one model on all groups, union features + the group indicator
  pooled|union            same without the indicator (a pure "global" model)

Transfer test ("new group, no local data"): ``pooled|union`` is trained on the OTHER groups only
and scores every row of the held-out group (bootstrap 95% CI on AUC).

``--save-pooled`` then fits a pooled variant on all rows and saves it in ``models/pooled/`` with
per-group decision thresholds (from out-of-fold predictions).

Requires ``data.group_col`` (numeric codes) and at least two groups with a ``filter_value``.

    python -m pipelines.pooling_pipeline
    python -m pipelines.pooling_pipeline --save-pooled auto
"""
from __future__ import annotations

import argparse
import copy
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from etl.extract.extract_data import file_sha256, read_training_table
from etl.load.load_data import save_model_bundle, timestamp, write_json, write_table
from etl.transform.transform_data import model_input_columns
from pipelines.common import make_model, pipeline_logger
from pipelines.score_pipeline import POOLED_SCOPE
from src.data.feature_engineering import is_engineered
from src.models.thresholds import THRESHOLD_FUNCS
from src.models.training import canonical_name
from src.utils.config import get_group_config, load_config, modelling_groups, resolve_path

METRICS = ["roc_auc", "pr_auc", "brier"]
REFERENCE = "separate|own"
ORDER = [REFERENCE, "separate|union", "pooled|union+group", "pooled|union"]
_SPEC = "__pooling_spec__"


def _metrics(y, p) -> dict:
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p)}


# --- feature specs ------------------------------------------------------------
def _parts(cfg: dict, group: str) -> dict:
    g = get_group_config(cfg, group)
    base = [f for f in g["base_features"] if not is_engineered(f) and f not in g["quantile_columns"]]
    return {"base": base, "engineered": g["engineered"], "quantile_columns": g["quantile_columns"]}


def union_parts(cfg: dict, groups) -> dict:
    parts = [_parts(cfg, g) for g in groups]
    return {k: list(dict.fromkeys(f for p in parts for f in p[k])) for k in ("base", "engineered", "quantile_columns")}


def spec(cfg: dict, parts: dict, model_name: str, extra=()) -> dict:
    """Model factory for a feature definition (as a temporary group block)."""
    c = copy.deepcopy(cfg)
    c["groups"][_SPEC] = {"code": "spec", "filter_value": None,
                          "base_features": [f for f in parts["base"] if f not in extra] + list(extra),
                          "engineered": list(parts["engineered"]), "quantile_columns": list(parts["quantile_columns"])}
    gcfg = get_group_config(c, _SPEC)
    inputs = model_input_columns(c, gcfg)
    return {"features": gcfg["features"], "inputs": inputs, "make": lambda: make_model(c, gcfg, inputs, model_name)}


class _Data:
    def __init__(self, cfg, groups):
        d = cfg["data"]
        self.gcol = d.get("group_col")
        if not self.gcol:
            raise ValueError("Pooling needs data.group_col")
        self.values = {g: cfg["groups"][g]["filter_value"] for g in groups}
        frame = read_training_table(cfg)
        self.frame = frame[frame[self.gcol].isin(self.values.values())].reset_index(drop=True)
        self.y = self.frame[d["target"]].astype(int)
        self.group = self.frame[self.gcol].map({v: k for k, v in self.values.items()})
        self.strata = self.group.astype(str) + "_" + self.y.astype(str)

    def fit_predict(self, sp, tr_idx, te_idx):
        m = sp["make"]()
        m.fit(self.frame.loc[tr_idx, sp["inputs"]].reset_index(drop=True), self.y.loc[tr_idx].reset_index(drop=True))
        return m.predict_proba(self.frame.loc[te_idx, sp["inputs"]].reset_index(drop=True))[:, 1]


def build_specs(cfg, groups, model_name):
    gcol = cfg["data"]["group_col"]
    parts = union_parts(cfg, groups)
    if gcol in parts["base"]:
        raise ValueError(f"Remove the group column '{gcol}' from the per-group base_features before pooling")
    pooled = {"pooled|union+group": spec(cfg, parts, model_name, [gcol]), "pooled|union": spec(cfg, parts, model_name)}
    separate = {g: {"separate|own": spec(cfg, _parts(cfg, g), model_name),
                    "separate|union": spec(cfg, parts, model_name)} for g in groups}
    return pooled, separate


# --- reporting ----------------------------------------------------------------
def bootstrap_auc(y, p, n=500, seed=0) -> tuple[float, float]:
    rng, y, p = np.random.default_rng(seed), np.asarray(y), np.asarray(p)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) == 2:
            vals.append(roc_auc_score(y[i], p[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summarise(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (group, variant), g in folds.groupby(["group", "variant"], sort=False, observed=True):
        ref = folds[(folds["group"] == group) & (folds["variant"] == REFERENCE)].sort_values("fold_id")
        g = g.sort_values("fold_id")
        row = {"group": group, "variant": variant, "n_folds": len(g)}
        for m in METRICS:
            row[f"{m}_mean"], row[f"{m}_std"] = round(g[m].mean(), 4), round(g[m].std(ddof=1), 4)
            if variant != REFERENCE:
                diff = g[m].to_numpy() - ref[m].to_numpy()
                row[f"{m}_delta_vs_separate"] = round(float(diff.mean()), 4)
                row[f"{m}_win_rate_vs_separate"] = round(float(np.mean(diff < 0 if m == "brier" else diff > 0)), 3)
        rows.append(row)
    return pd.DataFrame(rows)


def best_pooled_variant(summary: pd.DataFrame) -> str:
    """Pooled variant with the highest mean within-group AUC delta (equal weight per group)."""
    pooled = summary[summary["variant"].astype(str).str.startswith("pooled|")]
    return str(pooled.groupby("variant", observed=True)["roc_auc_delta_vs_separate"].mean().idxmax())


def train_pooled(cfg, data: _Data, sp: dict, variant: str, model_name: str, summary=None, transfer=None,
                 n_splits=5, save=True) -> dict:
    """Fit a pooled variant on all rows; per-group thresholds from out-of-fold predictions."""
    log = pipeline_logger(cfg)
    seed, t = cfg["project"]["random_state"], cfg["training"]
    oof = pd.Series(np.nan, index=data.frame.index)
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(data.frame, data.strata):
        oof.iloc[va] = data.fit_predict(sp, data.frame.index[tr], data.frame.index[va])
    thresholds, oof_metrics = {}, {}
    for g in data.values:
        m = data.group.eq(g)
        thr, score = THRESHOLD_FUNCS[t["threshold_metric"]](data.y[m], oof[m])
        thresholds[g] = float(thr)
        oof_metrics[g] = {**_metrics(data.y[m], oof[m]), f"{t['threshold_metric']}_at_threshold": float(score)}
        log.info("Pooled %s | %s: OOF AUC=%.3f | threshold=%.3f", variant, g, oof_metrics[g]["roc_auc"], thr)

    model = sp["make"]().fit(data.frame[sp["inputs"]], data.y)
    within = summary[summary["variant"].astype(str) == variant].to_dict("records") if summary is not None else None
    table = cfg["data"]["training_table"]
    bundle = {
        "model": model, "preprocessor": model.preprocessor_, "scope": POOLED_SCOPE, "model_name": model_name,
        "variant": variant, "groups": list(data.values), "group_col": data.gcol, "group_values": data.values,
        "features": sp["features"], "input_columns": sp["inputs"],
        "threshold": float(np.mean(list(thresholds.values()))),  # fallback only; use thresholds_by_group
        "thresholds_by_group": thresholds, "threshold_metric": t["threshold_metric"], "params": {},
        "oof_within_group": oof_metrics, "within_group_cv": within, "transfer": transfer,
        "n_train": int(len(data.y)), "rows_by_group": data.group.value_counts().to_dict(),
        "training_table": str(table), "training_table_sha256": file_sha256(resolve_path(cfg, table)),
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__},
    }
    if save:
        slug = variant.split("|")[1].replace("+", "_")
        path = save_model_bundle(bundle, resolve_path(cfg, cfg["paths"]["models"]), POOLED_SCOPE,
                                 f"{model_name}_{slug}", timestamp())
        bundle["path"] = str(path)
        log.info("Saved pooled bundle -> %s", path)
    return bundle


def run(cfg, groups=None, model_name=None, n_splits=5, n_repeats=5, save=True, save_pooled=None) -> dict:
    log = pipeline_logger(cfg)
    groups = list(groups or modelling_groups(cfg))
    if len(groups) < 2:
        raise ValueError(f"Pooling needs at least two groups with a filter_value; got {groups}")
    seed = cfg["project"]["random_state"]
    model_name = canonical_name(model_name or cfg["training"]["model"])
    data = _Data(cfg, groups)
    pooled, separate = build_specs(cfg, groups, model_name)
    log.info("=== Pooling test %s | model=%s | rows=%s | union features=%s ===", groups, model_name,
             data.group.value_counts().to_dict(), pooled["pooled|union"]["features"])

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    rows = []
    for fold_id, (tr, va) in enumerate(rskf.split(data.frame, data.strata)):
        tr, va = pd.Index(tr), pd.Index(va)
        pooled_preds = {name: pd.Series(data.fit_predict(sp, tr, va), index=va) for name, sp in pooled.items()}
        for g in groups:
            tr_g, va_g = tr[data.group.loc[tr].eq(g).to_numpy()], va[data.group.loc[va].eq(g).to_numpy()]
            preds = {name: pd.Series(data.fit_predict(sp, tr_g, va_g), index=va_g) for name, sp in separate[g].items()}
            preds.update({name: p.loc[va_g] for name, p in pooled_preds.items()})
            for name, p in preds.items():
                rows.append({"group": g, "variant": name, "fold_id": fold_id, **_metrics(data.y.loc[va_g], p)})
        log.info("fold %d/%d done", fold_id + 1, n_splits * n_repeats)

    folds = pd.DataFrame(rows)
    folds["variant"] = pd.Categorical(folds["variant"], [v for v in ORDER if v in set(folds["variant"])], ordered=True)
    summary = summarise(folds.sort_values(["group", "variant", "fold_id"]))
    for _, r in summary.iterrows():
        log.info("%-12s %-20s AUC=%.3f+/-%.3f  Brier=%.3f  dAUC vs separate=%s", r["group"], r["variant"],
                 r["roc_auc_mean"], r["roc_auc_std"], r["brier_mean"], r.get("roc_auc_delta_vs_separate", "-"))

    transfer = {"pooled|union": {}}
    for g in groups:
        src, dst = data.frame.index[data.group.ne(g)], data.frame.index[data.group.eq(g)]
        p = data.fit_predict(pooled["pooled|union"], src, dst)
        lo, hi = bootstrap_auc(data.y.loc[dst], p, seed=seed)
        transfer["pooled|union"][g] = {"trained_on": sorted(set(groups) - {g}), **_metrics(data.y.loc[dst], p),
                                       "roc_auc_ci95": [lo, hi], "n": int(len(dst))}
        log.info("Transfer pooled|union -> %-10s AUC=%.3f [%.3f, %.3f]", g,
                 transfer["pooled|union"][g]["roc_auc"], lo, hi)

    settings = {"groups": groups, "model": model_name, "n_splits": n_splits, "n_repeats": n_repeats,
                "union_features": pooled["pooled|union"]["features"]}
    out = {"summary": summary, "folds": folds, "transfer": transfer, "settings": settings}
    if save:
        ts, base = timestamp(), resolve_path(cfg, cfg["paths"]["reports"]) / "pooling"
        write_table(summary, base / f"pooling_summary_{ts}.csv")
        write_table(folds, base / f"pooling_folds_{ts}.csv")
        write_json({"transfer": transfer, "settings": settings}, base / f"pooling_transfer_{ts}.json")
        log.info("Reports written -> %s", base)

    if save_pooled:
        variant = best_pooled_variant(summary) if save_pooled == "auto" else save_pooled
        if variant not in pooled:
            raise ValueError(f"Unknown pooled variant '{variant}'; choose from {list(pooled)}")
        log.info("Training pooled model: %s", variant)
        out["pooled_bundle"] = train_pooled(cfg, data, pooled[variant], variant, model_name, summary,
                                            transfer.get(variant.replace("+group", "")), n_splits, save)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--groups", nargs="+", default=None, help="default: every group with a filter_value")
    p.add_argument("--model", default=None, help="default: training.model from config")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--save-pooled", default=None, help="'auto' (best pooled variant) or a variant name")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.groups, a.model, a.folds, a.repeats, save_pooled=a.save_pooled)


if __name__ == "__main__":
    main()
