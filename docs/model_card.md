# Model card: [PROJECT NAME]

_Last updated: [date] · Owner: [name]_

## 1. Purpose

- **Question:** [e.g. which candidate locations are likely to under-perform?]
- **Decision supported:** [who uses the scores, and how]
- **Unit of analysis:** [site / customer / household]
- **Out of scope:** [uses the model must not be put to]

## 2. Target

- **Definition:** `target = 1` when [rule], from column `[source]`.
- **Prevalence:** [overall and per group]
- **Known label issues:** [delays, proxies, noisy labels]

## 3. Data

| Item | Value |
|---|---|
| Training table | `data/processed/...` (SHA-256 in each bundle) |
| Rows per group | |
| Time period / geography | |
| Imputation | MICE per group, fixed seed, once upstream (`pipelines.build_training_data`) |
| Scoring data | `data/external/...` ([rows], [size]) |
| Personal data present? | [yes/no: what, and how it is protected] |

## 4. Features

Per group, from `config/config.yaml` (feature-selection report: `reports/feature_selection/...`).

| Group | Features | How chosen |
|---|---|---|
| | | |

## 5. Model

| Group | Family | Tuning | Calibration | Threshold rule | Bundle |
|---|---|---|---|---|---|
| | | | | G-mean on OOF train predictions | `models/<group>/...` |

## 6. Performance (honest estimates)

Repeated stratified K-fold ([k] folds × [r] repeats), mean ± std. PR-AUC should be read against the base rate.

| Group | ROC-AUC | PR-AUC (base rate) | Brier | G-mean | Recall (1) | Specificity |
|---|---|---|---|---|---|---|
| | | | | | | |

Nested feature-selection estimate at k*: [value]. Single hold-out (supporting only): [value].

## 7. Decisions log

| Date | Decision | Evidence (report path) |
|---|---|---|
| | | |

## 8. Limitations and risks

- [sample size, label noise, shifts between training and scoring populations, fairness considerations]

## 9. Backlog

- [ ]
