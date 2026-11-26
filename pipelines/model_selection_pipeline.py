"""Pipeline 6: choose the model family and calibration with tuned models on identical folds.

For each model (default rf, xgboost, catboost):
  1. untuned defaults -> repeated CV
  2. Optuna-tuned (``--tune-for``; tuning CV uses a different seed from the evaluation folds)
     -> repeated CV, uncalibrated and with each ``--calibration`` method
All variants share the same repeated stratified folds, so per-fold differences are paired
against the reference (first) variant.

Caveat: params are tuned on all rows, so tuned rows are slightly optimistic. The optimism is
similar across model families, so the *comparison* is fair; quote the feature-selection nested
numbers as the honest level.

    python -m pipelines.model_selection_pipeline --group group_a
    python -m pipelines.model_selection_pipeline --group group_b --models rf catboost --n-trials 100
"""
from __future__ import annotations

import argparse

import pandas as pd

from etl.load.load_data import timestamp, write_json, write_table
from pipelines.common import group_xy, make_model, make_preprocessor, pipeline_logger
from pipelines.evaluate_pipeline import paired_columns
from src.models.assessment import HEADLINE, format_summary, repeated_cv, summarise_cv
from src.models.training import canonical_name, strip_param_prefixes
from src.models.tuning import run_study
from src.utils.config import load_config, resolve_path


def recommend(table: pd.DataFrame, auc_tolerance: float = 0.01) -> dict:
    """Highest mean AUC; among variants within ``auc_tolerance`` of it, the lowest Brier."""
    best_auc = table["roc_auc_mean"].max()
    near = table[table["roc_auc_mean"] >= best_auc - auc_tolerance]
    return near.sort_values(["brier_mean", "roc_auc_mean"], ascending=[True, False]).iloc[0].to_dict()


def run(cfg, group, models=("rf", "xgboost", "catboost"), n_trials=60, sampler="tpe", tune_for="roc_auc",
        calibrations=("sigmoid",), n_splits=5, n_repeats=5, save=True) -> dict:
    log = pipeline_logger(cfg)
    gcfg, inputs, X, y = group_xy(cfg, group)
    seed, thr_metric = cfg["project"]["random_state"], cfg["training"]["threshold_metric"]
    log.info("=== Model selection %s | rows=%d | features=%s ===", group, len(y), gcfg["features"])

    rows, ref, best_params = [], None, {}

    def record(label, model_name, tuned, calibration, params):
        nonlocal ref
        model = make_model(cfg, gcfg, inputs, model_name, params, calibration=calibration)
        folds = repeated_cv(model, X, y, n_splits, n_repeats, thr_metric, random_state=seed)
        s = summarise_cv(folds)
        row = {"group": group, "variant": label, "model": model_name, "tuned": tuned,
               "calibration": calibration or "none", "n_folds": s["n_folds"]}
        for m in HEADLINE:
            row[f"{m}_mean"], row[f"{m}_std"] = round(s[m]["mean"], 4), round(s[m]["std"], 4)
        if ref is None:
            ref = folds
        else:
            row.update(paired_columns(folds, ref, ["roc_auc", "pr_auc", "brier", "gmean"]))
        rows.append(row)
        log.info("%-32s %s", label, format_summary(s))

    for m in models:
        name = canonical_name(m)
        record(f"{name}|default", name, False, None, {})
        if n_trials > 0 and name != "nb":
            study = run_study(X, y, name, n_trials, sampler, n_splits, tune_for, use_smote=False,
                              random_state=seed + 7, study_name=f"select_{group}_{name}",
                              preprocessor=make_preprocessor(cfg, gcfg, inputs))
            best_params[name] = {"optuna": study.best_params,
                                 "estimator": strip_param_prefixes(name, study.best_params),
                                 f"tuning_cv_{tune_for}": float(study.best_value)}
            log.info("%s tuned: CV %s = %.4f", name, tune_for, study.best_value)
            for cal in (None, *calibrations):
                record(f"{name}|tuned|cal={cal or 'none'}", name, True, cal, study.best_params)

    table = pd.DataFrame(rows)
    rec = recommend(table)
    log.info("Recommended: %s (AUC %.3f, Brier %.3f)", rec["variant"], rec["roc_auc_mean"], rec["brier_mean"])
    out = {"group": group, "table": table, "best_params": best_params, "recommended": rec,
           "settings": {"n_trials": n_trials, "sampler": sampler, "tune_for": tune_for, "n_splits": n_splits,
                        "n_repeats": n_repeats, "features": gcfg["features"]}}
    if save:
        ts = timestamp()
        base = resolve_path(cfg, cfg["paths"]["reports"]) / "model_selection"
        write_table(table, base / f"{group}_model_selection_{ts}.csv")
        write_json({k: v for k, v in out.items() if k != "table"}, base / f"{group}_model_selection_{ts}.json")
        log.info("Report written -> %s", base)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True)
    p.add_argument("--models", nargs="+", default=["rf", "xgboost", "catboost"])
    p.add_argument("--n-trials", type=int, default=60)
    p.add_argument("--sampler", default="tpe", choices=["tpe", "random"])
    p.add_argument("--tune-for", default="roc_auc")
    p.add_argument("--calibration", nargs="*", default=["sigmoid"], choices=["sigmoid", "isotonic"])
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--config", default=None)
    a = p.parse_args(argv)
    run(load_config(a.config), a.group, a.models, a.n_trials, a.sampler, a.tune_for, a.calibration, a.folds,
        a.repeats)


if __name__ == "__main__":
    main()
