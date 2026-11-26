"""Modelling library. In notebooks: ``import src.models as ml``."""
from src.models.assessment import format_summary, repeated_cv, summarise_cv
from src.models.evaluation import (
    baseline_comparison,
    classification_metrics,
    explain_prediction,
    plot_model_diagnostics,
    plot_roc,
)
from src.models.tabular_model import TabularModel
from src.models.thresholds import (
    optimal_threshold_gmean,
    optimal_threshold_gmean_fast,
    optimal_threshold_mcc,
    optimal_threshold_mcc_fast,
    optimal_threshold_metrics,
)
from src.models.training import (
    apply_smote,
    build_model,
    canonical_name,
    smote_within_group,
    split_data,
    strip_param_prefixes,
)
from src.models.tuning import cv_score, make_objective, oof_predictions, run_study

__all__ = [
    "TabularModel", "apply_smote", "baseline_comparison", "build_model", "canonical_name", "classification_metrics",
    "cv_score", "explain_prediction", "format_summary", "make_objective", "oof_predictions",
    "optimal_threshold_gmean", "optimal_threshold_gmean_fast", "optimal_threshold_mcc", "optimal_threshold_mcc_fast",
    "optimal_threshold_metrics", "plot_model_diagnostics", "plot_roc", "repeated_cv", "run_study",
    "smote_within_group", "split_data", "strip_param_prefixes", "summarise_cv",
]
