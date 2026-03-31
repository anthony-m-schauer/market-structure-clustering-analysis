"""
================================================================================
Script: similarity.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script computes similarity structures from the clean return panel created
in returns.py. It produces the baseline full-sample correlation matrix and the
corresponding distance matrix used for clustering.

These outputs form the static structure baseline of the project and are used by:
- clustering.py: hierarchical clustering on correlation-distance
- sector_eval.py: compare discovered clusters to sector labels
- stability.py: later rolling-window extensions will reuse the same logic

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for matrix computation and file I/O

1. Project Paths + Constants
   - Define input and output artifact paths
   - Keep similarity artifacts organized and reproducible

2. Load Clean Return Data
   - Load the strict-completeness return panel from returns.py
   - Ensure date index and sorted rows

3. Compute Correlation Matrix
   - Compute the full-sample return correlation matrix
   - Use Pearson correlation as the baseline similarity measure
   - This gives the first static view of latent co-movement structure

4. Clean Correlation Matrix
   - Replace any non-finite values if they appear
   - Force diagonal values to equal 1.0
   - Keep the matrix numerically stable for downstream use

5. Convert Correlation to Distance
   - Transform correlation into clustering distance using:
     d(i,j) = sqrt(0.5 * (1 - corr(i,j)))
   - This is a standard distance transformation for correlation-based clustering

6. Save Similarity Artifacts
   - Save the correlation matrix to data/correlation_matrix.parquet
   - Save the distance matrix to data/distance_matrix.parquet
   - Save a small similarity summary report to data/similarity_summary.json

7. Execute (Optional)
   - Run the full similarity pipeline end-to-end for quick validation
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

CLEAN_RETURNS_PATH = DATA_DIR / "clean_returns.parquet"

CORR_MATRIX_PATH = DATA_DIR / "correlation_matrix.parquet"
DIST_MATRIX_PATH = DATA_DIR / "distance_matrix.parquet"
SIMILARITY_SUMMARY_PATH = DATA_DIR / "similarity_summary.json"


##### Step Two: Load Clean Return Data
def load_clean_returns(path: Path = CLEAN_RETURNS_PATH) -> pd.DataFrame:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()
    return returns


##### Step Three: Compute Correlation Matrix
def compute_pearson_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    corr = returns.corr(method="pearson")
    return corr


##### Step Four: Clean Correlation Matrix
def clean_correlation_matrix(corr: pd.DataFrame) -> pd.DataFrame:
    corr_clean = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0).copy()

    # Force symmetry and create a writable copy
    corr_clean = ((corr_clean + corr_clean.T) / 2.0).copy()

    # Set diagonal explicitly
    for i in range(len(corr_clean)):
        corr_clean.iat[i, i] = 1.0

    return corr_clean


##### Step Five: Convert Correlation to Distance
def correlation_to_distance(corr: pd.DataFrame) -> pd.DataFrame:
    distance = np.sqrt(0.5 * (1.0 - corr))
    distance = pd.DataFrame(distance, index=corr.index, columns=corr.columns).copy()
    
    # Set diagonal explicitly
    for i in range(len(distance)):
        distance.iat[i, i] = 0.0
    
    return distance


##### Step Six: Save Similarity Artifacts
def save_summary(summary: Dict, path: Path = SIMILARITY_SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


##### Step Six: Save Similarity Artifacts
def save_summary(summary: Dict, path: Path = SIMILARITY_SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_similarity_pipeline(
    returns_path: Path = CLEAN_RETURNS_PATH,
) -> Dict:
    returns = load_clean_returns(returns_path)

    corr = compute_pearson_correlation(returns)
    corr_clean = clean_correlation_matrix(corr)

    distance = correlation_to_distance(corr_clean)

    corr_clean.to_parquet(CORR_MATRIX_PATH)
    distance.to_parquet(DIST_MATRIX_PATH)

    print(f"NaNs in correlation matrix: {corr_clean.isna().sum().sum()}")
    print(f"NaNs in distance matrix: {distance.isna().sum().sum()}")

    upper_mask = np.triu(np.ones(corr_clean.shape, dtype=bool), k=1)
    corr_values = corr_clean.where(upper_mask).stack().to_numpy()
    corr_values = corr_values[np.isfinite(corr_values)]

    summary = {
        "returns_shape": [int(returns.shape[0]), int(returns.shape[1])],
        "correlation_matrix_shape": [int(corr_clean.shape[0]), int(corr_clean.shape[1])],
        "distance_matrix_shape": [int(distance.shape[0]), int(distance.shape[1])],
        "num_pairwise_correlations": int(len(corr_values)),
        "mean_pairwise_correlation": float(np.mean(corr_values)),
        "median_pairwise_correlation": float(np.median(corr_values)),
        "min_pairwise_correlation": float(np.min(corr_values)),
        "max_pairwise_correlation": float(np.max(corr_values)),
    }

    save_summary(summary, SIMILARITY_SUMMARY_PATH)
    return summary


################################################################################

##### Step Seven: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Similarity Script Starting")

    summary = run_similarity_pipeline()

    print("\nSummary:")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\nSimilarity Script Complete")
    print("-----------------------------------------------------------\n")