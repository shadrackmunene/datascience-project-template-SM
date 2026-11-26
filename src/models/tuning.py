"""Hyper-parameter tuning with Optuna + stratified K-fold CV.

The objective averages *every* fold, uses only the model's features, and takes training rows
only, so the caller controls the hold-out.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from src.models.thresholds import THRESHOLD_FUNCS
from src.models.training import RANDOM_STATE, apply_smote, build_model, smote_within_group, suggest_params


def _neg_brier(y, p):
    return -brier_score_loss(y, p)


# Threshold-free objectives: much less noisy than best-threshold G-mean on small validation folds.
RANKING_SCORERS = {"roc_auc": roc_auc_score, "pr_auc": average_precision_score, "neg_brier": _neg_brier}
TUNE_TARGETS = [*THRESHOLD_FUNCS, *RANKING_SCORERS]


def _fold_score(tune_for, y, proba):
    if tune_for in RANKING_SCORERS:
        return float(RANKING_SCORERS[tune_for](y, proba))
    return THRESHOLD_FUNCS[tune_for](y, proba)[1]


def cv_score(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, tune_for: str = "roc_auc",
             use_smote: bool = False, groups: pd.Series | None = None, random_state: int = RANDOM_STATE) -> float:
    """Mean fold score (``tune_for``: gmean | mcc at the best threshold, or roc_auc | pr_auc | neg_brier).
    SMOTE, if used, is applied inside each training fold only."""
    if tune_for not in TUNE_TARGETS:
        raise ValueError(f"tune_for must be one of {TUNE_TARGETS}")
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = []
    for tr, va in skf.split(X, y):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        if use_smote:
            if groups is not None:
                X_tr, y_tr = smote_within_group(X_tr, y_tr, groups.iloc[tr], random_state)
            else:
                X_tr, y_tr = apply_smote(X_tr, y_tr, random_state)
        m = clone(model).fit(X_tr, y_tr)
        scores.append(_fold_score(tune_for, y.iloc[va], m.predict_proba(X.iloc[va])[:, 1]))
    return float(np.mean(scores))


def oof_predictions(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, use_smote: bool = False,
                    random_state: int = RANDOM_STATE) -> np.ndarray:
    """Out-of-fold probabilities on the training set, used to pick the decision threshold
    without touching the test set."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        X_tr, y_tr = X.iloc[tr], y.iloc[tr]
        if use_smote:
            X_tr, y_tr = apply_smote(X_tr, y_tr, random_state)
        oof[va] = clone(model).fit(X_tr, y_tr).predict_proba(X.iloc[va])[:, 1]
    return oof


def make_objective(X_train: pd.DataFrame, y_train: pd.Series, model_name: str = "xgboost", n_splits: int = 5,
                   tune_for: str = "roc_auc", use_smote: bool = False, groups: pd.Series | None = None,
                   random_state: int = RANDOM_STATE, preprocessor=None):
    """Optuna objective. With ``preprocessor`` each candidate is a ``TabularModel`` on raw inputs, so
    imputation, binning, scaling and SMOTE are refitted inside each fold."""
    from src.models.tabular_model import TabularModel

    def objective(trial):
        params = suggest_params(trial, model_name)
        est = build_model(model_name, params, random_state)
        if preprocessor is not None:
            model = TabularModel(preprocessor, est, use_smote=use_smote, random_state=random_state)
            return cv_score(model, X_train, y_train, n_splits, tune_for, False, None, random_state)
        return cv_score(est, X_train, y_train, n_splits, tune_for, use_smote, groups, random_state)

    return objective


def run_study(X_train, y_train, model_name="xgboost", n_trials=50, sampler="tpe", n_splits=5, tune_for="roc_auc",
              use_smote=False, groups=None, random_state=RANDOM_STATE, study_name=None, preprocessor=None):
    """Create and run an Optuna study; returns it (``study.best_params`` are prefixed names)."""
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    samplers = {"random": optuna.samplers.RandomSampler, "tpe": optuna.samplers.TPESampler}
    study = optuna.create_study(direction="maximize", study_name=study_name,
                                sampler=samplers[sampler](seed=random_state))
    study.optimize(make_objective(X_train, y_train, model_name, n_splits, tune_for, use_smote, groups, random_state,
                                  preprocessor),
                   n_trials=n_trials, show_progress_bar=False)
    return study
