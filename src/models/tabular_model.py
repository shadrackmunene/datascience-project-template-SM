"""``TabularModel``: preprocessor + (optional SMOTE) + classifier as one sklearn estimator.

Because it is a single estimator on *raw* inputs, ``clone``/CV refits imputation, quantile
cut-points, scaling and SMOTE inside each fold, so no information leaks from validation rows.
The fitted object is what gets saved and later scores new data.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone

from src.models.training import RANDOM_STATE, apply_smote


class TabularModel(BaseEstimator, ClassifierMixin):
    """``calibration``: None, "sigmoid" (Platt) or "isotonic". When set, the classifier is wrapped in
    ``CalibratedClassifierCV`` (``calibration_cv`` internal folds, averaged), so probabilities are
    calibrated on rows each sub-model did not see. On a few hundred rows prefer "sigmoid"."""

    def __init__(self, preprocessor, estimator, use_smote: bool = False, random_state: int = RANDOM_STATE,
                 calibration: str | None = None, calibration_cv: int = 3):
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.use_smote = use_smote
        self.random_state = random_state
        self.calibration = calibration
        self.calibration_cv = calibration_cv

    def fit(self, X, y):
        self.preprocessor_ = clone(self.preprocessor).fit(X)
        Xt, yt = self.preprocessor_.transform(X), y
        if self.use_smote:
            Xt, yt = apply_smote(Xt, y, self.random_state)
        est = clone(self.estimator)
        if self.calibration:
            from sklearn.calibration import CalibratedClassifierCV

            est = CalibratedClassifierCV(est, method=self.calibration, cv=self.calibration_cv)
        self.estimator_ = est.fit(Xt, yt)
        self.classes_ = np.asarray(self.estimator_.classes_)
        return self

    def transform(self, X):
        return self.preprocessor_.transform(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(self.preprocessor_.transform(X))

    def predict(self, X, threshold: float = 0.5):
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    @property
    def feature_names_(self):
        return list(self.preprocessor_.features)
