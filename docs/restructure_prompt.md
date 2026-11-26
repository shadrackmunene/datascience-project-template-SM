# Restructuring brief (for an AI coding assistant)

Use this brief to restructure an existing, messy project repository into this template's shape. Paste it into Claude Code (or a similar assistant) from the root of the repository you want to restructure, after filling in the project context. It is the brief this template was originally produced from, generalised.

---

Restructure this repository into a production-grade, data-science-centric project. Reuse the existing code wherever possible: port and fix it rather than rewriting from scratch. Never delete working code; move anything superseded to archive/.

Project context (fill in, or infer and confirm):
- Project: [PROJECT_NAME]. Goal: [e.g. predict X for Y].
- Target: [column], defined as [rule]. Unit of analysis: [e.g. site, customer, household].
- Groups modelled separately (if any): [e.g. country, region].
- Scoring data: [e.g. a large grid or new records, with path and approximate size].

## Data-handling rules (always apply)
- Never print, quote or summarise row-level values from raw data. Look only at column names, row counts, data types, missing rates and category labels.
- If columns contain names, phone numbers, GPS coordinates, IDs or photos, stop and tell me before going further.
- Tests use synthetic data only. data/ and models/ go in .gitignore.

## Step 1: Audit (read-only; report back before changing anything)
1. Inventory every script, notebook and data file, and say what each one does.
2. Find bugs and leakage risks, for example:
   - preprocessing fitted on all rows before the train/test split;
   - the decision threshold tuned on the test set;
   - tuning loops that return early;
   - training and scoring building features differently.
3. Propose a mapping from old files to new ones, and wait for my go-ahead.

## Step 2: Target structure
Follow the layout of the datascience-project-template (see its README.md and docs/architecture.md):

```
config/config.yaml        Single source of truth: paths, target, per-group feature lists, training and scoring settings.
                          Optional config.<env>.yaml overrides via the DS_ENV environment variable.
data/{raw,interim,processed,external,predictions}/ (+ README.md, git-ignored)
etl/extract/              Readers, file hashing (SHA-256), chunked iterators for large files, model-bundle loader.
etl/transform/            Cleaning, target construction, group filters, and the scoring-frame transform, which must use
                          the same feature code as training.
etl/load/                 Table and JSON writers; versioned bundles models/<group>/<model>_<timestamp>.joblib plus a .json
                          metadata file and a latest.json pointer; ranked prediction writer.
src/data/                 Preprocessor (sklearn-style fit/transform: impute -> engineered features -> bins -> select -> scale),
                          stateless feature engineering, imputation helpers.
src/models/               Model registry with lazy imports, Optuna search spaces, threshold functions, metrics, and a single
                          estimator wrapping preprocessor + model (SMOTE and calibration optional) so cross-validation refits
                          everything inside each fold. Repeated-CV assessment, feature selection.
src/validation/           Schema, target and scoring-frame checks that raise clear errors.
src/utils/                Config loader (finds the repo root), rotating logger (console + logs/pipeline.log).
pipelines/                Command-line entry points, run as python -m pipelines.<name>:
  build_training_data     Impute ONCE (fixed seed) and save the modelling table, keeping an un-imputed audit copy and an
                          imputation report. Training reads this file and never re-imputes; each model records its hash.
  feature_selection       Candidates = features available in BOTH training and scoring data. Correlation pruning, permutation
                          importance, nested repeated CV over k with the one-standard-error rule, stability selection.
                          Writes a report and a config snippet.
  model_selection         Default vs tuned (AUC objective) for several model families, with and without calibration, on
                          IDENTICAL repeated folds. Paired deltas and fold win rates. Recommends the best AUC, using Brier
                          score to break ties.
  train                   Tune (optional), pick the threshold on out-of-fold training predictions, hold-out metrics,
                          repeated-CV headline, refit on all rows, save a versioned model.
  score                   Chunked scoring with the saved model (no refitting), global ranking, summary JSON.
  evaluate / pooling      Paired comparisons of data and model options. Pooled vs per-group models scored within each group
                          on shared folds, plus a transfer test (train on the other groups, predict the held-out one).
  run_pipeline            Orchestrator: --steps build train score.
tests/                    pytest with synthetic fixtures in conftest.py: unit tests per module plus an end-to-end
                          train -> save -> reload -> score test. Tests use their own config so project changes don't break them.
docs/                     README.md (setup, run-command table, outputs, how to extend), architecture.md (module map,
                          old->new file mapping, bugs fixed), model_card.md (target, data, honest repeated-CV results,
                          decisions, backlog).
notebooks/                Numbered, for exploration only; each one finds the repo root and imports from src/.
                          Old notebooks go to notebooks/archive/.
reports/{tables,figures,feature_selection,model_selection,pooling,data_quality}/
models/, archive/, logs/
README.md, environment.yml (pinned conda env), requirements.txt, pyproject.toml (pytest pythonpath ".", ruff line
length 120), .gitignore
```

## Step 3: Engineering rules
- No leakage: every fitted step (imputation, binning, scaling, SMOTE, calibration) lives inside the estimator wrapper. Thresholds come from out-of-fold training predictions.
- Report repeated stratified K-fold results (mean ± std) as the headline. A single hold-out split is supporting evidence only. Treat differences below about 0.02 AUC as noise unless the paired fold win rate says otherwise.
- With imbalanced classes, report PR-AUC against the base rate, plus Brier score, G-mean and per-class recall.
- Scoring must survive absent dummy columns (fill with 0), warn on absent continuous inputs, never one-hot encode numeric columns, and stream large files in chunks.
- Save everything needed for reproducibility in the model metadata: parameters, features, threshold, CV results, data hash, library versions.
- Make no change without a test. Run the full test suite at the end and report the exact pass/fail counts.

## Step 4: Deliverables
1. The restructured repository with all tests passing.
2. docs/architecture.md listing every bug found and how it was fixed.
3. A short summary: what moved where, what was archived, what still needs my decision, and the exact commands to build, train and score.
