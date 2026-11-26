"""K-means segmentation helpers. Plotting imports are lazy."""
from __future__ import annotations

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def _prep(data: pd.DataFrame, scale_data: bool):
    return StandardScaler().fit_transform(data) if scale_data else data.to_numpy()


def elbow_and_silhouette(data: pd.DataFrame, max_k: int = 10, scale_data: bool = True,
                         random_state: int = 42) -> pd.DataFrame:
    """Inertia (k = 1..max_k) and silhouette (k >= 2) to help choose the number of clusters."""
    X = _prep(data, scale_data)
    rows = []
    for k in range(1, max_k + 1):
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X, km.labels_) if k > 1 else float("nan")})
    return pd.DataFrame(rows)


def plot_elbow(scores: pd.DataFrame):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(scores["k"], scores["inertia"], marker="o")
    axes[0].set(title="Elbow method", xlabel="Number of clusters", ylabel="Inertia")
    axes[1].plot(scores["k"], scores["silhouette"], marker="o")
    axes[1].set(title="Silhouette score", xlabel="Number of clusters", ylabel="Silhouette")
    fig.tight_layout()
    return fig


def perform_clustering(data: pd.DataFrame, n_clusters: int, random_state: int = 42):
    """Returns (copy of data with a 'cluster' column, cluster centres in scaled space)."""
    km = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10).fit(StandardScaler().fit_transform(data))
    out = data.copy()
    out["cluster"] = km.labels_
    return out, km.cluster_centers_
