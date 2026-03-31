"""
================================================================================
Script: clustering.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script performs baseline clustering on the full-sample dataset using two
methods:

1. Hierarchical clustering (average linkage, correlation distance)
2. K-Means clustering (on return profiles)

The goal is to compare clustering approaches and establish a strong static
market structure baseline before moving into sector evaluation and stability.

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports

1. Project Paths + Constants

2. Load Data
   - Load distance matrix (for hierarchical)
   - Load return matrix (for K-Means)

3. Validate Distance Matrix

4. Hierarchical Clustering
   - Average linkage
   - k = 8 clusters

5. K-Means Clustering
   - Runs on transposed returns (stocks as samples)
   - k = 8 clusters

6. Save Outputs
   - Save both clustering label sets
   - Save summary comparing methods

7. Execute
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

DIST_MATRIX_PATH = DATA_DIR / "distance_matrix.parquet"
RETURNS_PATH = DATA_DIR / "clean_returns.parquet"

HIER_LABELS_PATH = DATA_DIR / "hierarchical_labels.csv"
KMEANS_LABELS_PATH = DATA_DIR / "kmeans_labels.csv"

LINKAGE_PATH = DATA_DIR / "hierarchical_linkage.npy"
SUMMARY_PATH = DATA_DIR / "clustering_summary.json"

K = 8
LINKAGE_METHOD = "average"
RANDOM_STATE = 42


##### Step Two: Load Data
def load_distance_matrix(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_returns(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


##### Step Three: Validate Distance Matrix
def validate_distance_matrix(distance: pd.DataFrame) -> pd.DataFrame:
    dist = ((distance + distance.T) / 2.0).copy()

    for i in range(len(dist)):
        dist.iat[i, i] = 0.0

    if not np.isfinite(dist.to_numpy()).all():
        raise ValueError("Distance matrix contains non-finite values")

    return dist


##### Step Four: Hierarchical Clustering
def run_hierarchical(distance: pd.DataFrame, k: int):
    condensed = squareform(distance.to_numpy(), checks=True)
    linkage_matrix = linkage(condensed, method=LINKAGE_METHOD)
    labels = fcluster(linkage_matrix, t=k, criterion="maxclust")

    return pd.Series(labels, index=distance.index), linkage_matrix


##### Step Five: K-Means Clustering
def run_kmeans(returns: pd.DataFrame, k: int):
    X = returns.T  # stocks as rows

    model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = model.fit_predict(X)

    return pd.Series(labels + 1, index=X.index)  # shift to 1-based


##### Step Six: Save Outputs
def save_labels(labels: pd.Series, path: Path):
    df = labels.rename("cluster").reset_index()
    df.columns = ["ticker", "cluster"]
    df.to_csv(path, index=False)


def run_pipeline() -> Dict:
    distance = validate_distance_matrix(load_distance_matrix(DIST_MATRIX_PATH))
    returns = load_returns(RETURNS_PATH)

    # Hierarchical
    hier_labels, linkage_matrix = run_hierarchical(distance, K)
    np.save(LINKAGE_PATH, linkage_matrix)
    save_labels(hier_labels, HIER_LABELS_PATH)

    # K-Means
    kmeans_labels = run_kmeans(returns, K)
    save_labels(kmeans_labels, KMEANS_LABELS_PATH)

    # Summaries
    hier_sizes = hier_labels.value_counts().sort_index()
    kmeans_sizes = kmeans_labels.value_counts().sort_index()

    summary = {
        "k": K,
        "hierarchical_cluster_sizes": hier_sizes.to_dict(),
        "kmeans_cluster_sizes": kmeans_sizes.to_dict(),
        "hierarchical_max_cluster": int(hier_sizes.max()),
        "kmeans_max_cluster": int(kmeans_sizes.max()),
        "hierarchical_min_cluster": int(hier_sizes.min()),
        "kmeans_min_cluster": int(kmeans_sizes.min()),
    }

    with open(SUMMARY_PATH, "w") as f:
        json.dump(summary, f, indent=2)

    return summary


################################################################################

##### Step Seven: Execute
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Clustering Script Starting")

    summary = run_pipeline()

    print("\nSummary:")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\nClustering Script Complete")
    print("-----------------------------------------------------------\n")