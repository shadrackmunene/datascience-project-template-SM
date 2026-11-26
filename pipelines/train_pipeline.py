"""Pipeline 2: train one group's model and save a versioned bundle.

Steps: load training table -> group filter -> validate -> stratified split -> (optional) Optuna CV
tuning on TRAIN, each candidate a ``TabularModel`` (imputation, engineering, binning, scaling,
SMOTE refitted per fold) -> threshold from out-of-fold TRAIN predictions -> hold-out metrics
-> repeated stratified K-fold on ALL rows (headline estimate) -> refit on all rows -> save
``models/<group>/<model>_<ts>.joblib`` (+ .json metadata) and point ``latest.json`` at it.

    python -m pipelines.train_pipeline --group group_a
    python -m pipelines.train_pipeline --group group_b --model rf --n-trials 50
"""
from __future__ import annotations

import argparse
import platform

import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from etl.extract.extract_data import file_sha256
from etl.load.load_data import save_model_bundle, timestamp
from etl.transform.transform_data import model_input_columns
from pipelines.common import load_group_frame, make_model, make_preprocessor, pipeline_logger
from src.models.assessment import format_summary, repeated_cv, summarise_cv
from src.models.evaluation import classification_metrics
from src.models.thresholds import THRESHOLD_FUNCS
from src.models.training import canonical_name, strip_param_prefixes
from src.models.tuning import oof_predictions, run_study
from src.utils.config import get_group_config, load_config, resolve_path
from src.validation.data_validation import validate_training_frame


def run(cfg: dict, group: str, model_name: str | None = None, n_trials: int | None = None,
        training_table=None, save: bool = True) -> dict:
    log = pipeline_logger(cfg)
    gcfg = get_group_config(cfg, group)
    d, t = cfg["data"], cfg["training"]
    seed = cfg["project"]["random_state"]
    model_name = canonical_name(model_name or t["model"])
    n_trials = t["n_trials"] if n_trials is None else n_trials
    smote_final = bool(t.get("smote_in_final_fit", False))
    calibration = t.get("calibration") or None
    log.info("=== Training %s | model=%s | trials=%d | tune_for=%s | calibration=%s | impute=%s ===", group,
             model_name, n_trials, t["tune_for"], calibration, t.get("impute"))
    if bool(t.get("use_smote")) != smote_final:
        log.warning("use_smote (tuning) != smote_in_final_fit: hyper-parameters are tuned for a different model "
                    "than the one deployed.")

    frame = load_group_frame(cfg, gcfg, training_table)
    inputs = model_input_columns(cfg, gcfg)
    data_report = validate_training_frame(frame, inputs, d["target"], d["id_col"], d["max_missing_fraction"])
    n_missing = int(frame[inputs].isna().sum().sum())
    if t.get("impute", "none") == "none" and n_missing:
        log.warning("impute=none but the training table has %d missing input values; they will be filled with "
                    "training medians. Rebuild it with pipelines.build_training_data.", n_missing)
    log.info("Rows=%d | positive rate=%.3f", data_report["n_rows"], data_report["positive_rate"])

    X, y = frame[inputs].reset_index(drop=True), frame[d["target"]].astype(int).reset_index(drop=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=t["test_size"], random_state=seed, stratify=y if t.get("stratify", True) else None)
    X_tr, X_te, y_tr, y_te = (o.reset_index(drop=True) for o in (X_tr, X_te, y_tr, y_te))

    def model_with(params):
        return make_model(cfg, gcfg, inputs, model_name, params, use_smote=smote_final, calibration=calibration)

    # 1. Tune on TRAIN (preprocessing refitted inside every fold)
    params, cv_best = {}, None
    if n_trials > 0 and model_name != "nb":
        study = run_study(X_tr, y_tr, model_name, n_trials, t["sampler"], t["cv_folds"], t["tune_for"],
                          t["use_smote"], random_state=seed, study_name=f"{group}_{model_name}",
                          preprocessor=make_preprocessor(cfg, gcfg, inputs))
        params, cv_best = study.best_params, float(study.best_value)
        log.info("Best tuning CV %s = %.4f", t["tune_for"], cv_best)

    # 2. Threshold from out-of-fold TRAIN predictions (never from the test set)
    oof = oof_predictions(model_with(params), X_tr, y_tr, t["cv_folds"], use_smote=False, random_state=seed)
    threshold, oof_score = THRESHOLD_FUNCS[t["threshold_metric"]](y_tr, oof)
    log.info("Threshold (%s on OOF) = %.3f (score %.4f)", t["threshold_metric"], threshold, oof_score)

    # 3. Single hold-out (noisy on small samples; the repeated CV below is the headline)
    model = model_with(params).fit(X_tr, y_tr)
    test_metrics = classification_metrics(y_te, model.predict_proba(X_te)[:, 1], threshold)
    log.info("Hold-out | AUC=%.3f PR-AUC=%.3f G-mean=%.3f recall=%.3f specificity=%.3f",
             test_metrics["roc_auc"], test_metrics["pr_auc"], test_metrics["gmean"],
             test_metrics["recall"], test_metrics["specificity"])

    # 4. Headline estimate: repeated stratified K-fold over all rows (slightly optimistic when
    #    params were tuned on 80% of these rows)
    cv_summary = None
    if t.get("cv_repeats", 0):
        folds = repeated_cv(model_with(params), X, y, t["cv_folds"], t["cv_repeats"], t["threshold_metric"],
                            random_state=seed)
        cv_summary = summarise_cv(folds)
        log.info("Repeated CV (%dx%d) | %s | prevalence=%.3f", t["cv_repeats"], t["cv_folds"],
                 format_summary(cv_summary), cv_summary["positive_rate"])

    # 5. Refit on all rows for deployment
    if t.get("refit_on_full_data", True):
        model = model_with(params).fit(X, y)

    table = training_table or d["training_table"]
    bundle = {
        "model": model,                          # TabularModel: call predict_proba on raw input columns
        "preprocessor": model.preprocessor_,
        "scope": group,
        "model_name": model_name,
        "features": gcfg["features"],
        "input_columns": inputs,
        "threshold": float(threshold),
        "threshold_metric": t["threshold_metric"],
        "params": strip_param_prefixes(model_name, params),
        "impute": t.get("impute"),
        "calibration": calibration,
        "tune_for": t["tune_for"],
        "cv_best_score": cv_best,
        "oof_threshold_score": float(oof_score),
        "test_metrics": test_metrics,
        "repeated_cv": cv_summary,
        "data_report": data_report,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "quantile_cutpoints": model.preprocessor_.cutpoints_,
        "refit_on_full_data": bool(t.get("refit_on_full_data", True)),
        "training_table": str(table),
        "training_table_sha256": file_sha256(resolve_path(cfg, table)),
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__, "pandas": pd.__version__},
    }
    if save:
        path = save_model_bundle(bundle, resolve_path(cfg, cfg["paths"]["models"]), group, model_name, timestamp())
        bundle["path"] = str(path)
        log.info("Saved bundle -> %s", path)
    return bundle


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, help="A key under `groups` in the config")
    p.add_argument("--model", default=None, help="xgboost | rf | lgbm | catboost | nb (default from config)")
    p.add_argument("--n-trials", type=int, default=None, help="Optuna trials (0 = no tuning)")
    p.add_argument("--training-table", default=None, help="Override data.training_table")
    p.add_argument("--config", default=None)
    args = p.parse_args(argv)
    run(load_config(args.config), args.group, args.model, args.n_trials, args.training_table)


if __name__ == "__main__":
    main()
