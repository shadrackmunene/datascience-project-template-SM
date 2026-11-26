# Data science project template

A config-driven layout for tabular binary-classification projects (who will default, which site will under-perform, which household is eligible). It is built so that results are honest on small samples and reproducible later:

- **No leakage.** Imputation, quantile binning, scaling, SMOTE and calibration all live inside one estimator (`TabularModel`), so cross-validation refits them in every fold. Decision thresholds come from out-of-fold *training* predictions, never the test set.
- **Honest numbers.** The headline is repeated stratified K-fold (mean ± std), not a single 80/20 split. Model, feature and pooling comparisons are paired on identical folds, with fold win rates.
- **Reproducible models.** Each saved model bundle records its parameters, features, threshold, CV results, the training file's SHA-256 and library versions. `latest.json` points at the version in use.
- **Train/serve consistency.** Scoring uses the same feature code and the *saved* preprocessor, streams large files in chunks, fills absent dummy columns with 0, and warns on absent continuous inputs.

> **New project?** Click **Use this template**, clone, then work through [Adapting the template](#adapting-the-template).

## Quick start (runs on synthetic data)

```powershell
conda env create -f environment.yml
conda activate ds-project
pip install -e .                                   # makes src, etl and pipelines importable
pytest                                             # synthetic data only; never touches data/

python -m pipelines.make_example_data              # synthetic data where config.yaml expects it
python -m pipelines.run_pipeline --steps build train score
```

## Pipelines

Every pipeline is `python -m pipelines.<name>` and takes `--help`. Settings come from [config/config.yaml](config/config.yaml), not code.

| Goal | Command |
|---|---|
| Build the modelling table (impute once, fixed seed) | `python -m pipelines.build_training_data` |
| Select features for a group (writes a report and a config snippet) | `python -m pipelines.feature_selection_pipeline --group group_a` |
| Choose the model family and calibration (paired, tuned vs default) | `python -m pipelines.model_selection_pipeline --group group_a` |
| Compare data or imputation options on identical folds | `python -m pipelines.evaluate_pipeline --group group_a --models rf catboost` |
| Is one pooled model better than one per group? (+ transfer test) | `python -m pipelines.pooling_pipeline --save-pooled auto` |
| Train one group | `python -m pipelines.train_pipeline --group group_a` |
| Score with the latest model | `python -m pipelines.score_pipeline --group group_a` |
| Score with a specific model version | `python -m pipelines.score_pipeline --group group_a --bundle models/group_a/catboost_<ts>.joblib` |
| Everything | `python -m pipelines.run_pipeline --steps build train score` |

## Layout

```
config/        config.yaml (+ optional config.<env>.yaml overlays via DS_ENV)
data/          raw/ interim/ processed/ external/ predictions/   (git-ignored; see data/README.md)
etl/           extract/ transform/ load/   (one job per stage, each testable alone)
src/           data/ (preprocessor, feature engineering, imputation), models/, validation/, utils/,
               visualization/, analysis/
pipelines/     command-line entry points (see the table above)
tests/         pytest on synthetic data, with its own config (tests/test_config.yaml)
notebooks/     numbered, exploration only; archive/ for old notebooks
docs/          developer guide, architecture, model card, restructuring brief
models/        versioned bundles per group (git-ignored)
reports/       tables/ figures/ feature_selection/ model_selection/ pooling/ data_quality/
archive/       superseded code kept for reference
```

## Adapting the template

1. **Rename.** Set `project.name` in `config/config.yaml`, `name` in `pyproject.toml` and `environment.yml`.
2. **Data.** Put source files in `data/raw/`. Write the cleaning step (a notebook in `notebooks/` or code in `etl/transform/`) that produces `data.cleaned_table`: one row per unit, categoricals one-hot encoded.
3. **Config.** Set `data.id_col`, `target` (or `target_source_col` + `target_positive_values`), `group_col` (or `null`), `input_vars`, and one block per group under `groups`.
4. **Features.** Replace the example features in [src/data/feature_engineering.py](src/data/feature_engineering.py) and add any scoring-side recoding to `derive_scoring_columns`.
5. **Clean up.** Delete `pipelines/make_example_data.py` and the example data once real data is in place. `src/utils/synthetic.py` stays because the tests use it.
6. **Run.** `build_training_data` → `feature_selection_pipeline` (paste the snippet into the group's block) → `model_selection_pipeline` (set `training.model`) → `train_pipeline` → `score_pipeline`.
7. **Document.** Fill in [docs/model_card.md](docs/model_card.md) as decisions are made.

The tests run on their own config and test-only features, so they keep passing as you change the project config. `tests/test_etl.py::test_project_config_is_consistent` checks that your real config only references known columns and registered features.

Restructuring an existing repository into this shape? Use the brief in [docs/restructure_prompt.md](docs/restructure_prompt.md).

More detail: [docs/README.md](docs/README.md) · [docs/architecture.md](docs/architecture.md) · [docs/model_card.md](docs/model_card.md)

> **Data handling:** `data/` and `models/` are git-ignored. Raw data may hold personal information: never commit it, never paste row-level values into tickets or chat tools, and share outputs at an aggregate level only.
