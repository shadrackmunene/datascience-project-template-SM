"""Model registry, search spaces, data splitting and SMOTE helpers.

Model libraries are imported lazily so the package imports without every backend installed.
To add a model family: add a search space in ``suggest_params`` and a constructor in ``build_model``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
MODELS = ("xgboost", "rf", "lgbm", "catboost", "nb")

# Optuna parameter names carry a per-model prefix; these maps translate them to estimator arguments.
_PREFIX = {"rf": "rf_", "catboost": "cb_", "lgbm": "lgbm_", "xgboost": "", "nb": ""}
_ALIASES = {"rf": {"min_split": "min_samples_split", "min_leaf": "min_samples_leaf"}}


def canonical_name(model_name: str) -> str:
    n = model_name.lower()
    for key in ("xgboost", "catboost", "lgbm", "rf"):
        if key in n:
            return key
    if "random forest" in n or "randomforest" in n:
        return "rf"
    return "nb"


def strip_param_prefixes(model_name: str, params: dict) -> dict:
    """Translate Optuna names (e.g. ``rf_min_leaf``) to estimator args (``min_samples_leaf``).

    Filtering prefixed names with ``k in Estimator().get_params()`` silently drops every one of
    them, leaving a "tuned" model on defaults; always go through this function.
    """
    name = canonical_name(model_name)
    prefix, aliases = _PREFIX[name], _ALIASES.get(name, {})
    out = {}
    for k, v in params.items():
        k2 = k[len(prefix):] if prefix and k.startswith(prefix) else k
        out[aliases.get(k2, k2)] = v
    return out


def suggest_params(trial, model_name: str) -> dict:
    """Optuna search spaces per model family."""
    name = canonical_name(model_name)
    if name == "xgboost":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 800),
            "subsample": trial.suggest_float("subsample", 0.2, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 0, 10),
            "reg_lambda": trial.suggest_float("reg_lambda", 0, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0, 10),
            "max_delta_step": trial.suggest_int("max_delta_step", 0, 10),
        }
    if name == "rf":
        return {
            "rf_n_estimators": trial.suggest_int("rf_n_estimators", 100, 1000),
            "rf_max_depth": trial.suggest_int("rf_max_depth", 3, 30),
            "rf_min_split": trial.suggest_int("rf_min_split", 2, 20),
            "rf_min_leaf": trial.suggest_int("rf_min_leaf", 1, 10),
            "rf_max_features": trial.suggest_categorical("rf_max_features", ["sqrt", "log2", None]),
        }
    if name == "catboost":
        return {
            "cb_iterations": trial.suggest_int("cb_iterations", 100, 1000),
            "cb_depth": trial.suggest_int("cb_depth", 3, 10),
            "cb_learning_rate": trial.suggest_float("cb_learning_rate", 1e-3, 0.1, log=True),
            "cb_l2_leaf_reg": trial.suggest_float("cb_l2_leaf_reg", 1, 10),
            "cb_border_count": trial.suggest_int("cb_border_count", 32, 255),
            "cb_scale_pos_weight": trial.suggest_float("cb_scale_pos_weight", 1, 10),
            "cb_model_size_reg": trial.suggest_float("cb_model_size_reg", 0, 10),
            "cb_bootstrap_type": trial.suggest_categorical("cb_bootstrap_type", ["Bayesian", "Bernoulli", "MVS"]),
        }
    if name == "lgbm":
        return {
            "lgbm_n_estimators": trial.suggest_int("lgbm_n_estimators", 100, 1000),
            "lgbm_max_depth": trial.suggest_int("lgbm_max_depth", 3, 30),
            "lgbm_learning_rate": trial.suggest_float("lgbm_learning_rate", 1e-3, 0.1, log=True),
            "lgbm_num_leaves": trial.suggest_int("lgbm_num_leaves", 20, 3000),
            "lgbm_min_child_samples": trial.suggest_int("lgbm_min_child_samples", 5, 100),
            "lgbm_subsample": trial.suggest_float("lgbm_subsample", 0.2, 1.0),
            "lgbm_colsample_bytree": trial.suggest_float("lgbm_colsample_bytree", 0.2, 1.0),
            "lgbm_reg_alpha": trial.suggest_float("lgbm_reg_alpha", 0, 10),
            "lgbm_reg_lambda": trial.suggest_float("lgbm_reg_lambda", 0, 10),
            "lgbm_min_split_gain": trial.suggest_float("lgbm_min_split_gain", 0, 10),
        }
    return {}


def build_model(model_name: str, params: dict | None = None, random_state: int = RANDOM_STATE):
    """Instantiate an estimator from (possibly prefixed) params."""
    name = canonical_name(model_name)
    p = strip_param_prefixes(name, params or {})
    if name == "xgboost":
        from xgboost import XGBClassifier

        p.pop("seed", None)
        return XGBClassifier(**{"random_state": random_state, "n_jobs": -1, "objective": "binary:logistic",
                                "eval_metric": "logloss", **p})
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(**{"class_weight": "balanced", "n_jobs": -1, "random_state": random_state, **p})
    if name == "catboost":
        from catboost import CatBoostClassifier

        return CatBoostClassifier(**{"random_seed": random_state, "verbose": False, "allow_writing_files": False, **p})
    if name == "lgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(**{"random_state": random_state, "n_jobs": -1, "verbose": -1, **p})
    from sklearn.naive_bayes import GaussianNB

    return GaussianNB()


def split_data(data: pd.DataFrame, target: str, test_size: float = 0.2, stratify: bool = True,
               random_state: int = RANDOM_STATE):
    X = data.drop(columns=[target])
    y = data[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y if stratify else None)


def apply_smote(X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE):
    from imblearn.over_sampling import SMOTE

    min_class = int(y.value_counts().min())
    if y.nunique() < 2 or min_class < 2:
        return X, y
    return SMOTE(random_state=random_state, k_neighbors=min(5, min_class - 1)).fit_resample(X, y)


def smote_within_group(X: pd.DataFrame, y: pd.Series, group_col, random_state: int = RANDOM_STATE):
    """Apply SMOTE separately inside each group."""
    groups = pd.Series(np.asarray(group_col), index=X.index)
    Xs, ys = [], []
    for g in groups.unique():
        m = groups == g
        Xg, yg = apply_smote(X[m], y[m], random_state)
        Xs.append(Xg)
        ys.append(yg)
    return pd.concat(Xs, axis=0), pd.concat(ys, axis=0)
