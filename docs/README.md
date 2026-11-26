# Developer guide

## 1. Setup

1. `conda env create -f environment.yml && conda activate ds-project`
2. `pip install -e .` from the repo root.
3. `pytest`. Every test should pass in a few minutes; the pipeline tests build a temporary project from synthetic data.
4. Put the data files in place (they are not in git): see [../data/README.md](../data/README.md).

## 2. Workflow

| Step | Command | Output |
|---|---|---|
| 0. (example only) synthetic data | `python -m pipelines.make_example_data` | `data/processed/cleaned_table.csv`, `data/external/scoring_input_*.csv` |
| 1. Modelling table, imputed once | `python -m pipelines.build_training_data` | `data.training_table` + `_unimputed` audit copy + `reports/data_quality/` |
| 2. Feature selection per group | `python -m pipelines.feature_selection_pipeline --group <g>` | `reports/feature_selection/<g>_selection_<ts>.json` with `config_snippet` |
| 3. Model family and calibration | `python -m pipelines.model_selection_pipeline --group <g>` | `reports/model_selection/` |
| 4. Data/imputation options (optional) | `python -m pipelines.evaluate_pipeline --group <g> --impute none median iterative --training-table data/processed/training_table_unimputed.csv` | `reports/tables/cv_comparison_*` |
| 5. Pooled vs per-group (optional) | `python -m pipelines.pooling_pipeline [--save-pooled auto]` | `reports/pooling/`, `models/pooled/` |
| 6. Train | `python -m pipelines.train_pipeline --group <g>` | `models/<g>/<model>_<ts>.joblib` + `.json`, `latest.json` |
| 7. Score | `python -m pipelines.score_pipeline --group <g> [--pooled-model]` | `data/predictions/predictions_<code>_<ts>.csv` + `.summary.json` |

`python -m pipelines.run_pipeline --steps build train score` runs steps 1, 6 and 7 for every group. Logs go to the console and `logs/pipeline.log`.

### Reading the results

- Use the **repeated-CV mean ± std** as the headline. The single hold-out split is supporting evidence only.
- Treat AUC differences below about 0.02 as noise unless the paired **fold win rate** is clearly above 0.5.
- With imbalanced classes, read PR-AUC against the base rate (`prevalence` / `positive_rate`), together with Brier score, G-mean and per-class recall.
- Feature selection: quote `honest_estimate_at_k_star` (nested), not the `comparison` block, which is optimistic.

## 3. Configuration

- `config/config.yaml` is the single source of truth: input files, target, groups and their features, quantile bins, model type, trials, CV folds, threshold metric, scoring chunk size and output column names.
- For machine- or environment-specific overrides, create `config/config.<env>.yaml` with only the keys to change and set `DS_ENV=<env>` (see `config/config.example.yaml`). Overlays are git-ignored.
- `DS_CONFIG=path\to\other.yaml` points at a different base file.
- A group's features are `base_features` + `engineered` (default `features.engineered`) + quantile dummies of `quantile_columns` (default `features.quantile_bins.columns`).

## 4. Outputs

| Artifact | Location |
|---|---|
| Imputed training table | `data.training_table` (+ `<name>_unimputed.csv`) |
| Imputation / data-quality report | `reports/data_quality/imputation_report_<ts>.json` |
| Model bundle (fitted `TabularModel`, threshold, metrics) | `models/<group>/<model>_<ts>.joblib` |
| Bundle metadata (params, features, CV, OOF and test metrics, cut-points, data hash, versions) | same name, `.json` |
| Current model pointer | `models/<group>/latest.json` (edit it or pass `--bundle` to roll back) |
| Ranked predictions | `data/predictions/predictions_<code>_<ts>.csv` |
| Scoring summary (rows, predicted positive share, absent inputs) | same name, `.summary.json` |

Prediction columns: every input column (or `scoring.keep_columns`), plus `probability`, `predicted_label` (probability ≥ the bundle's threshold) and `rank` (1 = lowest probability by default).

## 5. Notebooks

Notebooks are for exploration. Each one starts with a cell that finds the repo root, so it runs from anywhere in the project; import from `src` (`import src.models as ml`). Anything that feeds a deliverable goes through the pipelines.

## 6. Extending

- **New engineered feature:** register it in `src/data/feature_engineering.py` with its source columns, list it in `features.engineered` or a group's `engineered`, and add a test.
- **Scoring data in a different shape from training:** add the recoding to `derive_scoring_columns`.
- **New model family:** add a search space in `suggest_params` and a constructor in `build_model` (`src/models/training.py`).
- **New group:** add a block under `groups`. No code changes.
- **New data check:** add it to `src/validation/data_validation.py`.
- **Single population (no groups):** set `data.group_col: null` and keep one group with `filter_value: null`. Pooling then does not apply.
