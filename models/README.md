# models/ (git-ignored except this file)

- `<group>/<model>_<YYYYMMDD_HHMM>.joblib`: a bundle holding the fitted `TabularModel` (preprocessor + classifier), the threshold, the feature and input lists, metrics and training metadata.
- `<group>/<model>_<ts>.json`: human-readable metadata for that bundle (params, CV results, data hash, library versions).
- `<group>/latest.json`: the bundle `score_pipeline` uses by default. To roll back, edit it or pass `--bundle`.
- `pooled/`: pooled multi-group models from `pipelines.pooling_pipeline --save-pooled`, with per-group thresholds.
- `archive/`: legacy artefacts kept for reference.
