"""Honest performance estimates for small samples: repeated stratified K-fold.

Each outer fold:
  1. picks the decision threshold from inner out-of-fold predictions on the outer-train rows;
  2. fits on the outer-train rows (a ``TabularModel`` refits imputation and scaling too);
  3. scores the outer-validation rows at that threshold.

With a few hundred rows, one 80/20 split moves AUC by +/-0.05 or more between seeds, so make
model choices on the repeated-CV mean, with its spread.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import RepeatedStratifiedKFold

from src.models.evaluation import classification_metrics
from src.models.thresholds import THRESHOLD_FUNCS
from src.models.training import RANDOM_STATE
from src.models.tuning import oof_predictions

HEADLINE = ["roc_auc", "pr_auc", "brier", "gmean", "mcc", "recall", "specificity", "precision", "f1"]


def repeated_cv(model, X: pd.DataFrame, y: pd.Series, n_splits: int = 5, n_repeats: int = 5,
                threshold_metric: str = "gmean", inner_splits: int = 3,
                random_state: int = RANDOM_STATE) -> pd.DataFrame:
    """Per-fold metrics table (n_splits * n_repeats rows)."""
    X = X.reset_index(drop=True)
    y = pd.Series(np.asarray(y).astype(int))
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    rows = []
    for i, (tr, va) in enumerate(rskf.split(X, y)):
        X_tr, y_tr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True)
        inner = oof_predictions(model, X_tr, y_tr, inner_splits, use_smote=False, random_state=random_state + i)
        thr = THRESHOLD_FUNCS[threshold_metric](y_tr, inner)[0]
        fitted = clone(model).fit(X_tr, y_tr)
        m = classification_metrics(y.iloc[va], fitted.predict_proba(X.iloc[va])[:, 1], thr)
        m.pop("confusion")
        rows.append({"repeat": i // n_splits, "fold": i % n_splits, **m})
    return pd.DataFrame(rows)


def summarise_cv(folds: pd.DataFrame, metrics=HEADLINE) -> dict:
    """mean / std / 2.5-97.5% fold spread per metric, plus the prevalence (the PR-AUC baseline)."""
    out = {}
    for m in metrics:
        v = folds[m].astype(float)
        out[m] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "p2.5": float(v.quantile(0.025)), "p97.5": float(v.quantile(0.975))}
    out["positive_rate"] = float(folds["positive_rate"].mean())
    out["n_folds"] = int(len(folds))
    return out


def format_summary(summary: dict, metrics=("roc_auc", "pr_auc", "gmean", "brier")) -> str:
    return " | ".join(f"{m}={summary[m]['mean']:.3f}+/-{summary[m]['std']:.3f}" for m in metrics)
