"""Model evaluation: pure metric computation (used by pipelines) plus diagnostic plots (notebooks).

Plotting libraries and SHAP are imported lazily.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------------------
# Metrics (no plotting)
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_proba, threshold: float = 0.5) -> dict:
    """All headline metrics at a given threshold. PR-AUC is average precision."""
    y_true = np.asarray(y_true).astype(int)
    y_proba = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    ks = ks_2samp(y_proba[y_true == 1], y_proba[y_true == 0])
    return {
        "threshold": float(threshold),
        "n": int(len(y_true)),
        "positive_rate": float(y_true.mean()),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "specificity": float(spec),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "gmean": float(np.sqrt(sens * spec)),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
        "brier": brier_score_loss(y_true, y_proba),
        "ks_statistic": float(ks.statistic),
        "ks_pvalue": float(ks.pvalue),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def baseline_comparison(data: pd.DataFrame, target: str, features=None, test_size: float = 0.2,
                        models=None, verbose: bool = True) -> pd.DataFrame:
    """Quick single-split comparison of several classifiers (exploration only; use the
    model-selection pipeline for decisions)."""
    from src.models.training import build_model, split_data

    cols = [target] + list(features) if features is not None else list(data.columns)
    X_train, X_test, y_train, y_test = split_data(data[cols], target, test_size=test_size)
    if models is None:
        from sklearn.linear_model import LogisticRegression
        from sklearn.tree import DecisionTreeClassifier

        models = [("logistic", LogisticRegression(max_iter=500)), ("tree", DecisionTreeClassifier(random_state=0))]
        for name in ("rf", "xgboost", "lgbm", "catboost", "nb"):
            try:
                models.append((name, build_model(name)))
            except ImportError:
                pass
    rows = []
    for name, model in models:
        try:
            model.fit(X_train, y_train)
        except Exception as e:  # noqa: BLE001 - a broken backend shouldn't kill the comparison
            print(f"Skipping {name}: {type(e).__name__}: {e}")
            continue
        m = classification_metrics(y_test, model.predict_proba(X_test)[:, 1], 0.5)
        m.pop("confusion")
        rows.append({"model": name, **m})
    out = pd.DataFrame(rows).set_index("model")
    if verbose:
        print(out[["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc", "brier"]].round(4))
    return out


# ---------------------------------------------------------------------------
# Plotting helpers (notebook use)
# ---------------------------------------------------------------------------
def _finish(fig, show: bool, save_path: str | Path | None):
    import matplotlib.pyplot as plt

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_roc(y_true, y_proba, title="ROC curve", show=True, save_path=None):
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_true, y_proba):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title=title)
    ax.legend()
    ax.grid(alpha=0.3)
    _finish(fig, show, save_path)


def _feature_importance(model, X_test, y_test, top_n):
    names = np.asarray(X_test.columns)
    if hasattr(model, "feature_importances_"):
        vals, label = np.asarray(model.feature_importances_), "Importance"
    elif hasattr(model, "coef_"):
        c = np.asarray(model.coef_)
        vals, label = (np.abs(c) if c.ndim == 1 else np.abs(c).sum(axis=0)), "|Coefficient|"
    else:
        from sklearn.inspection import permutation_importance

        r = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=0, n_jobs=-1)
        vals, label = r.importances_mean, "Permutation importance"
    idx = np.argsort(vals)[::-1][:top_n]
    return names[idx], vals[idx], label


def _shap_values(model, X):
    import shap

    if hasattr(model, "feature_importances_") or hasattr(model, "get_booster"):
        explainer = shap.TreeExplainer(model)
    elif hasattr(model, "coef_"):
        explainer = shap.LinearExplainer(model, X)
    else:
        explainer = shap.KernelExplainer(model.predict_proba, shap.sample(X, min(100, len(X))))
    sv = explainer.shap_values(X)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) > 1 else sv[0]
    elif getattr(sv, "ndim", 2) == 3:
        sv = sv[:, :, 1]
    return explainer, sv


def plot_model_diagnostics(model, X_test, y_test, threshold=0.5, title_prefix="Model", top_n=20, show=True,
                           save_dir=None, include_shap=True):
    """ROC, feature importance, confusion matrix, SHAP summary and KS chart.

    ``model`` is a bare estimator and ``X_test`` its *transformed* features. For a fitted
    ``TabularModel`` pass ``model.estimator_`` and ``model.transform(X_raw)``.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    X_test = X_test if isinstance(X_test, pd.DataFrame) else pd.DataFrame(X_test)
    y_test = np.asarray(y_test)
    proba = model.predict_proba(X_test)[:, 1]
    y_pred = (proba >= threshold).astype(int)
    out = (lambda n: Path(save_dir) / f"{title_prefix}_{n}.png".replace(" ", "_")) if save_dir else (lambda n: None)

    plot_roc(y_test, proba, f"{title_prefix}: ROC curve", show, out("roc"))

    try:
        names, vals, label = _feature_importance(model, X_test, y_test, top_n)
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.barh(names[::-1], vals[::-1])
        ax.set(xlabel=label, title=f"{title_prefix}: feature importance")
        _finish(fig, show, out("importance"))
    except Exception as e:  # noqa: BLE001 - diagnostics must not crash a notebook
        print("Could not plot feature importance:", e)

    disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
    disp.ax_.set_title(f"{title_prefix}: confusion matrix (threshold {threshold:.2f})")
    _finish(disp.figure_, show, out("confusion"))

    if include_shap:
        try:
            import shap

            _, sv = _shap_values(model, X_test)
            shap.summary_plot(sv, X_test, show=False)
            _finish(plt.gcf(), show, out("shap"))
        except Exception as e:  # noqa: BLE001
            print("SHAP could not be computed or plotted:", e)

    pos, neg = proba[y_test == 1], proba[y_test == 0]
    values = np.sort(np.unique(proba))
    cdf_pos = np.searchsorted(np.sort(pos), values, side="right") / max(len(pos), 1)
    cdf_neg = np.searchsorted(np.sort(neg), values, side="right") / max(len(neg), 1)
    i = int(np.argmax(np.abs(cdf_pos - cdf_neg)))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(values, cdf_pos, label="Positive class (1)")
    ax.plot(values, cdf_neg, label="Negative class (0)")
    ax.vlines(values[i], cdf_neg[i], cdf_pos[i], linestyle="--", color="grey",
              label=f"KS = {abs(cdf_pos[i] - cdf_neg[i]):.3f}")
    ax.set(title=f"{title_prefix}: KS plot", xlabel="Predicted probability", ylabel="Cumulative share")
    ax.legend()
    ax.grid(alpha=0.3)
    _finish(fig, show, out("ks"))


def explain_prediction(model, X: pd.DataFrame, n: int = 1, show: bool = True) -> pd.DataFrame:
    """SHAP contributions for the n-th (1-based) row of ``X`` (tree models), with a waterfall plot."""
    import shap

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame with feature names")
    if not 1 <= n <= len(X):
        raise ValueError(f"`n` must be between 1 and {len(X)}")
    row = X.iloc[[n - 1]]
    explainer = shap.TreeExplainer(model, feature_perturbation="interventional")
    sv = explainer.shap_values(row)
    if isinstance(sv, list):
        vals, base = sv[1][0], explainer.expected_value[1]
    else:
        vals, base = sv[0], explainer.expected_value
    contrib = pd.DataFrame({"feature": row.columns, "feature_value": row.iloc[0].values, "shap_contribution": vals}) \
        .sort_values("shap_contribution", key=np.abs, ascending=False)
    if show:
        shap.plots.waterfall(shap.Explanation(values=vals, base_values=base, data=row.iloc[0],
                                              feature_names=row.columns))
    return contrib
