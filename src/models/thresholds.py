"""Decision-threshold selection.

G-mean = sqrt(sensitivity * specificity) balances minority and majority recall.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, matthews_corrcoef

_GRID = np.linspace(0.01, 0.99, 100)


def _rates(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn + 1e-9)
    spec = tn / (tn + fp + 1e-9)
    return sens, spec, fn / (tp + fn + 1e-9)


def optimal_threshold_gmean(y_true, y_proba, thresholds=_GRID):
    best_t, best = 0.5, 0.0
    for t in thresholds:
        sens, spec, _ = _rates(y_true, (np.asarray(y_proba) >= t).astype(int))
        g = np.sqrt(sens * spec)
        if g > best:
            best_t, best = float(t), float(g)
    return best_t, best


def optimal_threshold_mcc(y_true, y_proba, thresholds=_GRID):
    best_t, best = 0.5, -1.0
    for t in thresholds:
        m = matthews_corrcoef(y_true, (np.asarray(y_proba) >= t).astype(int))
        if m > best:
            best_t, best = float(t), float(m)
    return best_t, best


def optimal_threshold_metrics(y_true, y_proba, thresholds=_GRID) -> dict:
    """Best threshold under G-mean, MCC and minimum false-negative rate."""
    g_t, g = optimal_threshold_gmean(y_true, y_proba, thresholds)
    m_t, m = optimal_threshold_mcc(y_true, y_proba, thresholds)
    best_fn_t, best_fn = 0.5, 1.0
    for t in thresholds:
        _, _, fnr = _rates(y_true, (np.asarray(y_proba) >= t).astype(int))
        if fnr < best_fn:
            best_fn_t, best_fn = float(t), float(fnr)
    return {"gmean": (g_t, g), "mcc": (m_t, m), "fn_penalty": (best_fn_t, -best_fn)}


def _cumulative(y_true, y_proba):
    y_true, y_proba = np.asarray(y_true), np.asarray(y_proba)
    order = np.argsort(-y_proba)
    yt, yp = y_true[order], y_proba[order]
    P, N = (yt == 1).sum(), (yt == 0).sum()
    tp, fp = np.cumsum(yt == 1), np.cumsum(yt == 0)
    return yp, tp, fp, P - tp, N - fp


def optimal_threshold_gmean_fast(y_true, y_proba):
    """O(n log n) version evaluating every observed probability as a threshold."""
    yp, tp, fp, fn, tn = _cumulative(y_true, y_proba)
    sens = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) != 0)
    spec = np.divide(tn, tn + fp, out=np.zeros_like(tn, dtype=float), where=(tn + fp) != 0)
    g = np.sqrt(sens * spec)
    i = int(np.argmax(g))
    return float(yp[i]), float(g[i])


def optimal_threshold_mcc_fast(y_true, y_proba):
    yp, tp, fp, fn, tn = _cumulative(y_true, y_proba)
    num = tp * tn - fp * fn
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.divide(num, den, out=np.zeros_like(num, dtype=float), where=den != 0)
    i = int(np.argmax(mcc))
    return float(yp[i]), float(mcc[i])


THRESHOLD_FUNCS = {"gmean": optimal_threshold_gmean, "mcc": optimal_threshold_mcc}
