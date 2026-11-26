# Architecture

## Data flow

```
data/raw/*  ──► cleaning (notebook or etl/transform) ──► data.cleaned_table
                                                           │
                        pipelines.build_training_data      ▼
             target -> keep id/group/input_vars -> MICE per group (fixed seed)
                                                           │
                                                           ▼
                                   data.training_table (+ _unimputed audit copy)
                                                           │
                pipelines.train_pipeline --group G         ▼
   group filter -> validate -> stratified split -> [Optuna CV on TRAIN] -> OOF threshold (TRAIN)
   -> hold-out metrics -> repeated CV on all rows -> refit on all rows
   -> models/G/<model>_<ts>.joblib (+ .json, latest.json)
                                                           │
data/external/<scoring_input>.csv ──► pipelines.score_pipeline ◄┘
   chunked read -> derive_scoring_columns (same feature code) -> saved TabularModel
   -> probability -> threshold -> global rank -> data/predictions/predictions_<code>_<ts>.csv
```

`feature_selection`, `model_selection`, `evaluate` and `pooling` are decision pipelines: they write reports that tell you what to put in the config.

## Module map

| Layer | Module | Responsibility |
|---|---|---|
| config | `config/config.yaml`, `src/utils/config.py` | Paths and settings; `DS_ENV` overlays; resolves each group's feature list |
| extract | `etl/extract/extract_data.py` | Read tables (csv/xlsx/parquet/pkl), SHA-256 file hashes, chunked iterator, model-bundle loader |
| transform | `etl/transform/transform_data.py` | Target construction, ID cleaning, group filter, model input columns, scoring-frame transform, per-group imputation |
| load | `etl/load/load_data.py` | Table/JSON writers, versioned bundles + `latest.json`, two-pass ranked predictions |
| features | `src/data/feature_engineering.py` | Registry of stateless engineered features (project-specific), one-hot encoding, scoring-side recoding hook |
| preprocessing | `src/data/data_preprocessing.py` | `TabularPreprocessor`: impute -> engineer -> bin -> select -> fill -> scale, fitted on training rows only |
| imputation | `src/data/imputation.py` | Missingness report, MICE for the impute-once table |
| models | `src/models/tabular_model.py` | `TabularModel`: preprocessor + optional SMOTE + classifier (+ optional calibration) as one sklearn estimator |
| models | `src/models/training.py`, `tuning.py`, `thresholds.py` | Registry with lazy imports, Optuna search spaces, CV scoring, OOF predictions, threshold rules |
| models | `src/models/assessment.py`, `evaluation.py`, `feature_selection.py` | Repeated-CV assessment, metrics and plots, nested feature selection |
| validation | `src/validation/data_validation.py` | Contracts at pipeline boundaries (raise `DataValidationError`) |
| utils | `src/utils/logger.py`, `synthetic.py` | Console + rotating-file logging; synthetic data for tests and the example |
| pipelines | `pipelines/*.py` | Command-line entry points; shared helpers in `pipelines/common.py` |

## Design decisions

1. **One estimator per model.** `TabularModel` takes *raw* input columns. Cloning it gives an unfitted copy, so every CV fold refits imputation, cut-points, scaling, SMOTE and calibration on that fold's training rows only. The saved bundle is the same object, so scoring cannot drift from training.
2. **Impute once, upstream.** `build_training_data` runs MICE with a fixed seed and writes the table every model trains on (`training.impute: none`). Every model sees identical data, and the bundle's SHA-256 proves which file it was. The trade-off is a small leakage risk (imputation sees all rows); `evaluate_pipeline --impute ...` against the `_unimputed` table measures whether it matters.
3. **Thresholds from out-of-fold training predictions.** Picking the threshold on the test set inflates every threshold-dependent metric.
4. **Threshold-free tuning objective.** `tune_for: roc_auc` (default) is much less noisy on small validation folds than best-threshold G-mean.
5. **Repeated CV as the headline; paired comparisons.** One 80/20 split on a few hundred rows moves AUC by ±0.05. All comparison pipelines reuse identical folds and report per-fold deltas and win rates.
6. **Engineered features in a registry.** Each feature declares its source columns, so pipelines supply exactly the inputs needed and feature selection can offer every registered feature whose sources exist.
7. **Scoring robustness.** Absent dummy levels mean 0 (no warning), absent continuous inputs are imputed with a warning, numeric columns are never one-hot encoded, more than 20% absent inputs is an error, and NaN never lands in a quantile bucket.
8. **Tests independent of the project.** The suite uses `tests/test_config.yaml` and test-only features, so editing the real config or features never breaks it. One test checks the real config's internal consistency.

## Bugs this structure prevents

These were found in the project this template was extracted from, and each has a regression test.

| Bug | Prevention | Test |
|---|---|---|
| Tuning objective returned inside the CV loop, so only fold 1 was scored | `cv_score` averages every fold | `test_cv_score_averages_all_folds` |
| Tuning used every column instead of the model's features | Objective takes `X` built from the model's inputs | pipeline tests |
| Optuna params filtered with `k in Estimator().get_params()`, silently dropping prefixed names (tuned models ran on defaults) | `strip_param_prefixes` | `test_prefixed_params_reach_the_estimator`, `test_tuning_applies_prefixed_params` |
| Scaler refitted on each scoring batch; quantile cut-points hard-coded | Fitted preprocessor saved in the bundle | `test_preprocessor_is_batch_independent`, `test_scores_do_not_depend_on_chunk_size` |
| An engineered feature never built at scoring time (zero-filled silently) | Same `add_engineered_features` in training and scoring; inputs derived from the registry | `test_train_then_score` |
| NaN inputs placed in the top quantile bucket | NaN -> bucket 0 | `test_quantile_buckets_and_nan` |
| Imputation fitted on all rows before the split | Imputation inside the preprocessor, or once upstream by design | `test_preprocessor_learns_only_from_fit_rows` |
| Decision threshold tuned on the test set | OOF training predictions | `train_pipeline` |
| PR-AUC computed with axes reversed | `average_precision_score` | `test_classification_metrics` |
| Numeric column one-hot encoded into thousands of dummies | `one_hot_encode` skips numerics and caps levels | `test_one_hot_skips_numeric_and_refuses_high_cardinality` |
| A quantile column that is also an engineered feature listed twice (raw and binned) | `get_group_config` replaces it with its dummies | `test_quantile_on_engineered_column` |

## Old -> new file mapping

When restructuring an existing project into this template, record the mapping here.

| Old | New | Notes |
|---|---|---|
| | | |
