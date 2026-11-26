"""Pipeline 4: compare modelling choices with repeated stratified K-fold (paired, same folds).

Every variant (model family x per-fold imputation x training table) is scored on identical outer
folds, so differences are paired: the report gives each variant's mean +/- std and, against the
reference (first) variant, the mean per-fold difference and the share of folds it wins. Default
hyper-parameters are used, which suits choosing *data/preprocessing* options; tune afterwards.

    python -m pipelines.evaluate_pipeline --group group_a --models rf catboost
    python -m pipelines.evaluate_pipeline --group group_b --impute none median iterative \
        --training-table data/processed/training_table_unimputed.csv
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from etl.load.load_data import timestamp, write_table
from pipelines.common import group_xy, make_model, pipeline_logger
from src.models.assessment import HEADLINE, format_summary, repeated_cv, summarise_cv
from src.models.training import canonical_name
from src.utils.config import load_config, resolve_path

PAIRED = ["roc_auc", "pr_auc", "gmean", "brier"]


def paired_columns(folds: pd.DataFrame, ref: pd.DataFrame, metrics=PAIRED, suffix: str = "ref") -> dict:
    """Mean per-fold difference and win rate vs the reference (lower Brier is better)."""
    row = {}
    for m in metrics:
        diff = folds[m].to_numpy() - ref[m].to_numpy()
        row[f"{m}_delta_vs_{suffix}"] = round(float(diff.mean()), 4)
        row[f"{m}_win_rate_vs_{suffix}"] = round(float(np.mean(diff < 0 if m == "brier" else diff > 0)), 3)
    return row


def run(cfg, group, models=("rf",), imputes=("none",), training_table=None, n_splits=5, n_repeats=5,
        use_smote=False, save=True) -> pd.DataFrame:
    log = pipeline_logger(cfg)
    gcfg, inputs, X, y = group_xy(cfg, group, training_table)
    seed, thr_metric = cfg["project"]["random_state"], cfg["training"]["threshold_metric"]
    rows, ref = [], None
    for m, imp in itertools.product(models, imputes):
        name = canonical_name(m)
        label = f"{name}|impute={imp}"
        model = make_model(cfg, gcfg, inputs, name, impute=imp, use_smote=use_smote)
        folds = repeated_cv(model, X, y, n_splits, n_repeats, thr_metric, random_state=seed)
        s = summarise_cv(folds)
        row = {"group": group, "variant": label, "model": name, "impute": imp, "n_folds": s["n_folds"],
               "prevalence": round(s["positive_rate"], 4)}
        for k in HEADLINE:
            row[f"{k}_mean"], row[f"{k}_std"] = round(s[k]["mean"], 4), round(s[k]["std"], 4)
        if ref is None:
            ref = folds
        else:
            row.update(paired_columns(folds, ref))
        rows.append(row)
        log.info("%-32s %s", label, format_summary(s))

    out = pd.DataFrame(rows)
    if save:
        path = resolve_path(cfg, cfg["paths"]["reports"]) / "tables" / f"cv_comparison_{group}_{timestamp()}.csv"
        write_table(out, path)
        log.info("Comparison written -> %s (reference = first row)", path)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True)
    p.add_argument("--models", nargs="+", default=["rf"])
    p.add_argument("--impute", nargs="+", default=["none"], choices=["none", "median", "iterative", "mice_rf"])
    p.add_argument("--training-table", default=None, help="e.g. the _unimputed table to test per-fold imputation")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--smote", action="store_true")
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.group, a.models, a.impute, a.training_table, a.folds, a.repeats, a.smote)


if __name__ == "__main__":
    main()
