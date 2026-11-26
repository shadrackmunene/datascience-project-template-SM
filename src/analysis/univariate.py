"""Univariate association tests between features and a grouping (target, cluster, segment)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def univariate_tests(df: pd.DataFrame, features, group_col: str, alpha: float = 0.05) -> pd.DataFrame:
    """ANOVA (eta^2) for numeric features, chi-square (Cramer's V) for categoricals."""
    results = []
    for column in features:
        if column == group_col or column not in df.columns:
            continue
        tmp = df[[column, group_col]].dropna()
        if tmp[group_col].nunique() < 2:
            continue
        col = tmp[column]

        if pd.api.types.is_numeric_dtype(col) and col.nunique() > 2:
            groups = [col[tmp[group_col] == c] for c in tmp[group_col].unique()]
            if any(g.nunique() < 2 for g in groups):
                continue
            stat, p = stats.f_oneway(*groups)
            ss_between = sum(len(g) * (g.mean() - col.mean()) ** 2 for g in groups)
            ss_total = ((col - col.mean()) ** 2).sum()
            effect, test = (ss_between / ss_total if ss_total > 0 else 0.0), "ANOVA"
        else:
            if col.nunique() < 2:
                continue
            table = pd.crosstab(col, tmp[group_col])
            if min(table.shape) < 2:
                continue
            stat, p, _, _ = stats.chi2_contingency(table)
            r, k = table.shape
            effect, test = np.sqrt(stat / table.values.sum() / min(k - 1, r - 1)), "Chi-square"

        results.append({"feature": column, "test_type": test, "statistic": stat, "p_value": p,
                        "effect_size": effect, "significant": p < alpha, "n_obs": len(tmp)})

    cols = ["feature", "test_type", "statistic", "p_value", "effect_size", "significant", "n_obs"]
    if not results:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(results)[cols].sort_values(["p_value", "effect_size"], ascending=[True, False]) \
        .reset_index(drop=True)
