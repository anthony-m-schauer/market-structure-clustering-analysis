"""
================================================================================
Script: stability.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script evaluates the temporal stability of clustering using rolling windows.
It supports two modes:

1. Baseline mode:
   - K-Means on raw stock return profiles

2. Enhanced mode:
   - PCA + K-Means on standardized stock return profiles

The goal is to compare whether the enhanced clustering method produces more
stable and interpretable structure over time.

This script supports:
- dynamic structure analysis
- method comparison
- later regime overlays
- final project conclusions about persistence of market structure

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for clustering, matching, PCA, and file I/O

1. Project Paths + Constants
   - Define input/output artifact paths
   - Define rolling window and clustering settings

2. Load Clean Return Data
   - Load the strict-completeness return panel
   - Ensure datetime index and sorted rows

3. Build Rolling Windows
   - Create overlapping fixed-length windows
   - Use a monthly step size for temporal tracking

4. Run Window-Level Clustering
   - Baseline mode: raw returns + K-Means
   - Enhanced mode: standardized returns + PCA + K-Means
   - Save one label per ticker per window

5. Summarize Window-Level Cluster Structure
   - Compute cluster sizes per window
   - Compute entropy of cluster distribution

6. Align Labels Across Adjacent Windows
   - Align current labels to previous labels before turnover calculation
   - Prevent false turnover from label renumbering

7. Compute Stability Metrics
   - Compute ARI, NMI, turnover rate, and number of changed tickers

8. Save Stability Artifacts
   - Save rolling labels
   - Save per-window summaries
   - Save adjacent-window stability metrics
   - Save overall summary report

9. Execute (Optional)
   - Run the full rolling stability pipeline end-to-end
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

CLEAN_RETURNS_PATH = DATA_DIR / "clean_returns.parquet"

BASELINE_ROLLING_LABELS_PATH = DATA_DIR / "rolling_kmeans_labels.csv"
BASELINE_ROLLING_CLUSTER_SUMMARY_PATH = DATA_DIR / "rolling_kmeans_cluster_summary.csv"
BASELINE_STABILITY_METRICS_PATH = DATA_DIR / "stability_metrics.csv"
BASELINE_STABILITY_SUMMARY_PATH = DATA_DIR / "stability_summary.json"

ENHANCED_ROLLING_LABELS_PATH = DATA_DIR / "enhanced_rolling_kmeans_labels.csv"
ENHANCED_ROLLING_CLUSTER_SUMMARY_PATH = DATA_DIR / "enhanced_rolling_kmeans_cluster_summary.csv"
ENHANCED_STABILITY_METRICS_PATH = DATA_DIR / "enhanced_stability_metrics.csv"
ENHANCED_STABILITY_SUMMARY_PATH = DATA_DIR / "enhanced_stability_summary.json"

WINDOW_SIZE = 252
STEP_SIZE = 21

K = 8
RANDOM_STATE = 42
TARGET_EXPLAINED_VARIANCE = 0.90


##### Step Two: Load Clean Return Data
def load_clean_returns(path: Path = CLEAN_RETURNS_PATH) -> pd.DataFrame:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()
    return returns


##### Step Three: Build Rolling Windows
def build_rolling_windows(
    returns: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
) -> List[Tuple[int, pd.Timestamp, pd.Timestamp, pd.DataFrame]]:
    windows = []

    if len(returns) < window_size:
        raise ValueError("Return panel is shorter than the requested rolling window size.")

    for start_idx in range(0, len(returns) - window_size + 1, step_size):
        end_idx = start_idx + window_size
        window_df = returns.iloc[start_idx:end_idx].copy()

        window_id = len(windows) + 1
        window_start = window_df.index[0]
        window_end = window_df.index[-1]

        windows.append((window_id, window_start, window_end, window_df))

    return windows


##### Step Four: Run Window-Level Clustering
def run_baseline_kmeans_window(
    returns_window: pd.DataFrame,
    k: int = K,
    random_state: int = RANDOM_STATE,
) -> pd.Series:
    X = returns_window.T.copy()

    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10,
    )

    labels = model.fit_predict(X) + 1
    return pd.Series(labels, index=X.index.astype(str), name="cluster")


def run_enhanced_kmeans_window(
    returns_window: pd.DataFrame,
    k: int = K,
    random_state: int = RANDOM_STATE,
    target_explained_variance: float = TARGET_EXPLAINED_VARIANCE,
) -> pd.Series:
    X = returns_window.T.copy()

    scaler = StandardScaler(with_mean=True, with_std=True)
    X_scaled = scaler.fit_transform(X)

    full_pca = PCA()
    full_pca.fit(X_scaled)

    cumulative_variance = np.cumsum(full_pca.explained_variance_ratio_)
    n_components = int(np.searchsorted(cumulative_variance, target_explained_variance) + 1)

    pca = PCA(n_components=n_components)
    embedding = pca.fit_transform(X_scaled)

    model = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10,
    )

    labels = model.fit_predict(embedding) + 1
    return pd.Series(labels, index=X.index.astype(str), name="cluster")


##### Step Five: Summarize Window-Level Cluster Structure
def compute_cluster_entropy(labels: pd.Series) -> Dict[str, float]:
    counts = labels.value_counts().sort_index()
    proportions = counts / counts.sum()

    shannon_entropy = float(-(proportions * np.log(proportions)).sum())

    if len(counts) > 1:
        normalized_entropy = float(shannon_entropy / np.log(len(counts)))
    else:
        normalized_entropy = 0.0

    return {
        "shannon_entropy": shannon_entropy,
        "normalized_entropy": normalized_entropy,
    }


def summarize_window(
    window_id: int,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    labels: pd.Series,
    k: int = K,
) -> Dict:
    cluster_sizes = labels.value_counts().sort_index()
    entropy_metrics = compute_cluster_entropy(labels)

    summary = {
        "window_id": int(window_id),
        "window_start": window_start.date().isoformat(),
        "window_end": window_end.date().isoformat(),
        "num_tickers": int(len(labels)),
        "num_clusters_observed": int(labels.nunique()),
        "smallest_cluster_size": int(cluster_sizes.min()),
        "largest_cluster_size": int(cluster_sizes.max()),
        "mean_cluster_size": float(cluster_sizes.mean()),
        "median_cluster_size": float(cluster_sizes.median()),
        "shannon_entropy": entropy_metrics["shannon_entropy"],
        "normalized_entropy": entropy_metrics["normalized_entropy"],
    }

    for cluster_id in range(1, k + 1):
        summary[f"cluster_{cluster_id}_size"] = int(cluster_sizes.get(cluster_id, 0))

    return summary


##### Step Six: Align Labels Across Adjacent Windows
def align_labels_to_reference(
    reference_labels: pd.Series,
    target_labels: pd.Series,
) -> pd.Series:
    reference_labels = reference_labels.sort_index().astype(int)
    target_labels = target_labels.reindex(reference_labels.index).sort_index().astype(int)

    contingency = pd.crosstab(reference_labels, target_labels)

    cost_matrix = contingency.to_numpy().max() - contingency.to_numpy()
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    mapping = {
        contingency.columns[col_idx]: contingency.index[row_idx]
        for row_idx, col_idx in zip(row_ind, col_ind)
    }

    aligned = target_labels.map(mapping)

    if aligned.isna().any():
        unmapped_labels = sorted(set(target_labels.unique()) - set(mapping.keys()))
        next_label = int(max(reference_labels.max(), target_labels.max()) + 1)

        aligned = aligned.astype("float")
        for old_label in unmapped_labels:
            aligned[target_labels == old_label] = next_label
            next_label += 1

    return pd.Series(aligned, index=reference_labels.index).astype(int)


##### Step Seven: Compute Stability Metrics
def compute_transition_metrics(
    previous_window_id: int,
    current_window_id: int,
    previous_window_end: pd.Timestamp,
    current_window_end: pd.Timestamp,
    previous_labels: pd.Series,
    current_labels: pd.Series,
    previous_window_entropy: float,
    current_window_entropy: float,
) -> Dict:
    previous_labels = previous_labels.sort_index().astype(int)
    current_labels = current_labels.reindex(previous_labels.index).sort_index().astype(int)

    ari = float(adjusted_rand_score(previous_labels, current_labels))
    nmi = float(normalized_mutual_info_score(previous_labels, current_labels))

    aligned_current = align_labels_to_reference(previous_labels, current_labels)
    changed = previous_labels != aligned_current

    return {
        "previous_window_id": int(previous_window_id),
        "current_window_id": int(current_window_id),
        "previous_window_end": previous_window_end.date().isoformat(),
        "current_window_end": current_window_end.date().isoformat(),
        "ari": ari,
        "nmi": nmi,
        "turnover_rate": float(changed.mean()),
        "num_changed_tickers": int(changed.sum()),
        "previous_window_entropy": float(previous_window_entropy),
        "current_window_entropy": float(current_window_entropy),
    }


##### Step Eight: Save Stability Artifacts
def save_summary(summary: Dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_stability_pipeline(
    returns_path: Path = CLEAN_RETURNS_PATH,
    window_size: int = WINDOW_SIZE,
    step_size: int = STEP_SIZE,
    k: int = K,
    random_state: int = RANDOM_STATE,
    mode: str = "baseline",
) -> Dict:
    if mode not in {"baseline", "enhanced"}:
        raise ValueError("mode must be either 'baseline' or 'enhanced'")

    returns = load_clean_returns(returns_path)
    windows = build_rolling_windows(returns, window_size=window_size, step_size=step_size)

    if mode == "baseline":
        labels_output_path = BASELINE_ROLLING_LABELS_PATH
        cluster_summary_output_path = BASELINE_ROLLING_CLUSTER_SUMMARY_PATH
        metrics_output_path = BASELINE_STABILITY_METRICS_PATH
        summary_output_path = BASELINE_STABILITY_SUMMARY_PATH
    else:
        labels_output_path = ENHANCED_ROLLING_LABELS_PATH
        cluster_summary_output_path = ENHANCED_ROLLING_CLUSTER_SUMMARY_PATH
        metrics_output_path = ENHANCED_STABILITY_METRICS_PATH
        summary_output_path = ENHANCED_STABILITY_SUMMARY_PATH

    rolling_labels_records: List[Dict] = []
    rolling_window_summaries: List[Dict] = []

    labels_by_window: Dict[int, pd.Series] = {}
    window_meta: Dict[int, Dict] = {}

    print(f"Step Three: Built {len(windows)} rolling windows.")
    print(f"Step Four: Running rolling clustering in {mode} mode...")

    for idx, (window_id, window_start, window_end, window_df) in enumerate(windows, start=1):
        print(
            f"  Window {idx}/{len(windows)}: "
            f"{window_start.date().isoformat()} -> {window_end.date().isoformat()}"
        )

        if mode == "baseline":
            labels = run_baseline_kmeans_window(window_df, k=k, random_state=random_state)
        else:
            labels = run_enhanced_kmeans_window(window_df, k=k, random_state=random_state)

        labels_by_window[window_id] = labels

        window_summary = summarize_window(window_id, window_start, window_end, labels, k=k)
        rolling_window_summaries.append(window_summary)

        window_meta[window_id] = {
            "window_start": window_start,
            "window_end": window_end,
            "normalized_entropy": window_summary["normalized_entropy"],
        }

        for ticker, cluster in labels.items():
            rolling_labels_records.append({
                "window_id": int(window_id),
                "window_start": window_start.date().isoformat(),
                "window_end": window_end.date().isoformat(),
                "ticker": str(ticker),
                "cluster": int(cluster),
            })

    rolling_labels_df = pd.DataFrame(rolling_labels_records)
    rolling_window_summary_df = pd.DataFrame(rolling_window_summaries)

    print("Step Seven: Computing adjacent-window stability metrics...")

    transition_records: List[Dict] = []
    sorted_window_ids = sorted(labels_by_window.keys())

    for previous_window_id, current_window_id in zip(sorted_window_ids[:-1], sorted_window_ids[1:]):
        metrics = compute_transition_metrics(
            previous_window_id=previous_window_id,
            current_window_id=current_window_id,
            previous_window_end=window_meta[previous_window_id]["window_end"],
            current_window_end=window_meta[current_window_id]["window_end"],
            previous_labels=labels_by_window[previous_window_id],
            current_labels=labels_by_window[current_window_id],
            previous_window_entropy=window_meta[previous_window_id]["normalized_entropy"],
            current_window_entropy=window_meta[current_window_id]["normalized_entropy"],
        )
        transition_records.append(metrics)

    stability_metrics_df = pd.DataFrame(transition_records)

    rolling_labels_df.to_csv(labels_output_path, index=False)
    rolling_window_summary_df.to_csv(cluster_summary_output_path, index=False)
    stability_metrics_df.to_csv(metrics_output_path, index=False)

    summary = {
        "mode": mode,
        "returns_shape": [int(returns.shape[0]), int(returns.shape[1])],
        "window_size": int(window_size),
        "step_size": int(step_size),
        "k": int(k),
        "num_windows": int(len(windows)),
        "num_adjacent_window_comparisons": int(len(stability_metrics_df)),
        "mean_ari": float(stability_metrics_df["ari"].mean()),
        "median_ari": float(stability_metrics_df["ari"].median()),
        "min_ari": float(stability_metrics_df["ari"].min()),
        "max_ari": float(stability_metrics_df["ari"].max()),
        "mean_nmi": float(stability_metrics_df["nmi"].mean()),
        "median_nmi": float(stability_metrics_df["nmi"].median()),
        "mean_turnover_rate": float(stability_metrics_df["turnover_rate"].mean()),
        "median_turnover_rate": float(stability_metrics_df["turnover_rate"].median()),
        "max_turnover_rate": float(stability_metrics_df["turnover_rate"].max()),
        "mean_window_entropy": float(rolling_window_summary_df["normalized_entropy"].mean()),
        "median_window_entropy": float(rolling_window_summary_df["normalized_entropy"].median()),
    }

    save_summary(summary, summary_output_path)
    return summary


################################################################################

##### Step Nine: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Stability Script Starting")

    summary = run_stability_pipeline(
        returns_path=CLEAN_RETURNS_PATH,
        window_size=WINDOW_SIZE,
        step_size=STEP_SIZE,
        k=K,
        random_state=RANDOM_STATE,
        mode="enhanced",
    )

    print("\nSummary:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nStability Script Complete")
    print("-----------------------------------------------------------\n")