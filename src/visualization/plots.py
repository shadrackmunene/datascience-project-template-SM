"""Exploratory plots for notebooks. Matplotlib/seaborn are imported lazily."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Replace with your organisation's palette.
PALETTE = ["#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD", "#8C564B"]


def countplot_with_n_pct(df: pd.DataFrame, x: str, hue: str, title: str | None = None, figsize=(10, 6),
                         palette=PALETTE, stacked: bool = False, pct_decimals: int = 0, ax=None):
    """Grouped count bars labelled 'n (x%)' (share within each x), or 100% stacked bars."""
    import matplotlib.pyplot as plt

    counts = df.groupby([x, hue]).size().unstack(fill_value=0)
    shares = counts.div(counts.sum(axis=1), axis=0)
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    if stacked:
        (shares * 100).plot(kind="bar", stacked=True, ax=ax, color=palette[: shares.shape[1]], width=0.8)
        ax.set_ylabel("Share (%)")
    else:
        counts.plot(kind="bar", ax=ax, color=palette[: counts.shape[1]], width=0.8)
        ax.set_ylabel("Count")
        for container, col in zip(ax.containers, counts.columns, strict=True):
            labels = [f"{n} ({p:.{pct_decimals}%})" for n, p in zip(counts[col], shares[col], strict=True)]
            ax.bar_label(container, labels=labels, fontsize=9)
    ax.set_xlabel("")
    ax.set_title(title or f"{hue} by {x}")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title=hue)
    return ax


def distribution_by_target(df: pd.DataFrame, columns: list[str], target: str, bins: int = 30, ncols: int = 3):
    """Overlaid histograms of each column split by the binary target."""
    import matplotlib.pyplot as plt

    nrows = int(np.ceil(len(columns) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 3.5 * nrows), squeeze=False)
    for ax, col in zip(axes.ravel(), columns, strict=False):   # more axes than columns is fine
        for value, color in zip(sorted(df[target].dropna().unique()), PALETTE, strict=False):
            ax.hist(df.loc[df[target] == value, col].dropna(), bins=bins, alpha=0.5, density=True,
                    color=color, label=f"{target}={value}")
        ax.set_title(col)
        ax.legend()
    for ax in axes.ravel()[len(columns):]:
        ax.set_visible(False)
    fig.tight_layout()
    return fig


def missingness_bar(df: pd.DataFrame, top_n: int = 30, ax=None):
    import matplotlib.pyplot as plt

    miss = df.isna().mean().sort_values(ascending=False).head(top_n)
    if ax is None:
        _, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(miss))))
    ax.barh(miss.index[::-1], miss.values[::-1], color=PALETTE[0])
    ax.set(xlabel="Missing share", title="Missingness by column")
    return ax
