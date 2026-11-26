# data/ (git-ignored)

| Folder | Contents | Produced by |
|---|---|---|
| `raw/` | Source extracts exactly as received. **May contain personal data: never commit or share.** | Client / partner |
| `interim/` | Intermediate parses and merges | Cleaning notebooks / `etl/transform` |
| `processed/` | `cleaned_table` (one row per unit, one-hot encoded), `training_table` (imputed) and its `_unimputed` copy | Cleaning step, `pipelines.build_training_data` |
| `external/` | Data to score (can be large; it is read in chunks) | Partner / GIS / upstream system |
| `predictions/` | Scored and ranked files plus `.summary.json` | `pipelines.score_pipeline` |

Point `config/config.yaml` (`data.cleaned_table`, `data.training_table`, `groups.*.scoring_input`) at the files you want. Version files with a date suffix rather than overwriting them; each model bundle records the SHA-256 of its training table.
