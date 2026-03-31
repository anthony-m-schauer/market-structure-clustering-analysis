"""
================================================================================
Script: plots.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script creates the core project figures from the saved artifacts generated
by the baseline and enhanced pipelines. The goal is to produce clean,
reproducible visual outputs for interpretation, reporting, and later portfolio
presentation.

This script supports:
- static structure interpretation
- baseline vs enhanced method comparison
- sector comparison interpretation
- temporal stability interpretation
- regime sensitivity interpretation

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for plotting, matrix handling, and file I/O

1. Project Paths + Constants
   - Define input artifact paths
   - Define figure output directory for saved charts

2. Load Project Artifacts
   - Load baseline and enhanced summaries, matrices, labels, and metrics
   - Parse date columns correctly where needed

3. Plot Static Structure Figures
   - Plot the full-sample correlation heatmap
   - Plot the hierarchical dendrogram
   - Plot baseline vs enhanced cluster size comparison

4. Plot Sector Evaluation Figures
   - Plot baseline vs enhanced sector alignment metrics
   - Plot baseline and enhanced cluster purity by cluster

5. Plot Stability Figures
   - Plot baseline vs enhanced rolling ARI and turnover over time
   - Plot baseline vs enhanced entropy over time

6. Plot Regime Comparison Figures
   - Plot realized volatility over time
   - Plot baseline vs enhanced mean regime metrics

7. Save Figures
   - Save all figures to reports/figures

8. Execute (Optional)
   - Run the full plotting pipeline end-to-end
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")
FIG_DIR = Path("reports") / "figures"

CORR_MATRIX_PATH = DATA_DIR / "correlation_matrix.parquet"
HIER_LINKAGE_PATH = DATA_DIR / "hierarchical_linkage.npy"

CLUSTERING_SUMMARY_PATH = DATA_DIR / "clustering_summary.json"
ENHANCED_CLUSTERING_SUMMARY_JSON_PATH = DATA_DIR / "enhanced_clustering_summary.json"

BASELINE_PURITY_PATH = DATA_DIR / "baseline_kmeans_cluster_purity.csv"
ENHANCED_PURITY_PATH = DATA_DIR / "enhanced_kmeans_cluster_purity.csv"
SECTOR_EVAL_SUMMARY_PATH = DATA_DIR / "sector_eval_summary.json"

BASELINE_STABILITY_METRICS_PATH = DATA_DIR / "stability_metrics.csv"
ENHANCED_STABILITY_METRICS_PATH = DATA_DIR / "enhanced_stability_metrics.csv"

BASELINE_ROLLING_CLUSTER_SUMMARY_PATH = DATA_DIR / "rolling_kmeans_cluster_summary.csv"
ENHANCED_ROLLING_CLUSTER_SUMMARY_PATH = DATA_DIR / "enhanced_rolling_kmeans_cluster_summary.csv"

REALIZED_VOL_V2_PATH = DATA_DIR / "realized_volatility_v2.csv"
BASELINE_REGIME_SUMMARY_PATH = DATA_DIR / "baseline_regime_summary_v2.csv"
ENHANCED_REGIME_SUMMARY_PATH = DATA_DIR / "enhanced_regime_summary_v2.csv"


##### Step Two: Load Project Artifacts
def _ensure_figure_dir() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_correlation_matrix(path: Path = CORR_MATRIX_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


def load_linkage_matrix(path: Path = HIER_LINKAGE_PATH) -> np.ndarray:
    return np.load(path)


def load_baseline_clustering_summary(path: Path = CLUSTERING_SUMMARY_PATH) -> dict:
    return load_json(path)


def load_enhanced_clustering_summary(path: Path = ENHANCED_CLUSTERING_SUMMARY_JSON_PATH) -> dict:
    return load_json(path)


def load_purity(path: Path) -> pd.DataFrame:
    purity = pd.read_csv(path)
    purity["cluster"] = purity["cluster"].astype(int)
    return purity.sort_values("cluster").reset_index(drop=True)


def load_sector_eval_summary(path: Path = SECTOR_EVAL_SUMMARY_PATH) -> dict:
    return load_json(path)


def load_stability_metrics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["current_window_end"] = pd.to_datetime(df["current_window_end"])
    return df.sort_values("current_window_end").reset_index(drop=True)


def load_rolling_cluster_summary(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["window_end"] = pd.to_datetime(df["window_end"])
    return df.sort_values("window_end").reset_index(drop=True)


def load_realized_vol_v2(path: Path = REALIZED_VOL_V2_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def load_regime_summary_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


##### Step Three: Plot Static Structure Figures
def plot_correlation_heatmap(corr: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 8))
    plt.imshow(corr.values, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.title("Full-Sample Correlation Matrix")
    plt.xlabel("Stocks")
    plt.ylabel("Stocks")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_dendrogram_figure(linkage_matrix: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(12, 6))
    dendrogram(linkage_matrix, no_labels=True, color_threshold=None)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.xlabel("Stocks")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_cluster_size_comparison(
    baseline_summary: dict,
    enhanced_summary: dict,
    output_path: Path,
) -> None:
    baseline_sizes = baseline_summary["kmeans_cluster_sizes"]
    baseline_x = sorted(int(k) for k in baseline_sizes.keys())
    baseline_y = [int(baseline_sizes[str(k)]) for k in baseline_x]

    enhanced_rows = enhanced_summary["k_sweep_summary"]
    enhanced_k8 = next(row for row in enhanced_rows if int(row["k"]) == 8)
    enhanced_x = list(range(1, 9))
    enhanced_y = [int(enhanced_k8.get(f"cluster_{k}_size", 0) or 0) for k in enhanced_x]

    x = np.arange(1, 9)
    width = 0.4

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, baseline_y, width=width, label="Baseline K-Means")
    plt.bar(x + width / 2, enhanced_y, width=width, label="Enhanced PCA + K-Means")
    plt.title("Cluster Size Comparison (k = 8)")
    plt.xlabel("Cluster")
    plt.ylabel("Number of Stocks")
    plt.xticks(x)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


##### Step Four: Plot Sector Evaluation Figures
def plot_sector_alignment_comparison(sector_summary: dict, output_path: Path) -> None:
    methods = []
    weighted_purity = []
    average_purity = []
    nmi = []

    for key in ["baseline_kmeans", "enhanced_kmeans_k8", "hierarchical"]:
        if key in sector_summary:
            methods.append(key)
            weighted_purity.append(float(sector_summary[key]["weighted_purity"]))
            average_purity.append(float(sector_summary[key]["average_purity"]))
            nmi.append(float(sector_summary[key]["nmi_vs_sector"]))

    x = np.arange(len(methods))
    width = 0.25

    plt.figure(figsize=(10, 5))
    plt.bar(x - width, weighted_purity, width=width, label="Weighted Purity")
    plt.bar(x, average_purity, width=width, label="Average Purity")
    plt.bar(x + width, nmi, width=width, label="NMI vs Sector")
    plt.title("Sector Alignment Comparison")
    plt.xlabel("Method")
    plt.ylabel("Metric Value")
    plt.xticks(x, methods, rotation=15, ha="right")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_cluster_purity_comparison(
    baseline_purity: pd.DataFrame,
    enhanced_purity: pd.DataFrame,
    output_path: Path,
) -> None:
    clusters = sorted(set(baseline_purity["cluster"]).union(set(enhanced_purity["cluster"])))

    baseline_map = baseline_purity.set_index("cluster")["purity"].to_dict()
    enhanced_map = enhanced_purity.set_index("cluster")["purity"].to_dict()

    baseline_values = [float(baseline_map.get(c, 0.0)) for c in clusters]
    enhanced_values = [float(enhanced_map.get(c, 0.0)) for c in clusters]

    x = np.arange(len(clusters))
    width = 0.4

    plt.figure(figsize=(10, 5))
    plt.bar(x - width / 2, baseline_values, width=width, label="Baseline K-Means")
    plt.bar(x + width / 2, enhanced_values, width=width, label="Enhanced PCA + K-Means")
    plt.title("Cluster Purity Comparison (k = 8)")
    plt.xlabel("Cluster")
    plt.ylabel("Purity")
    plt.xticks(x, clusters)
    plt.ylim(0, 1.05)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


##### Step Five: Plot Stability Figures
def plot_stability_comparison(
    baseline_stability: pd.DataFrame,
    enhanced_stability: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.figure(figsize=(11, 6))
    plt.plot(baseline_stability["current_window_end"], baseline_stability["ari"], label="Baseline ARI")
    plt.plot(enhanced_stability["current_window_end"], enhanced_stability["ari"], label="Enhanced ARI")
    plt.plot(baseline_stability["current_window_end"], baseline_stability["turnover_rate"], label="Baseline Turnover")
    plt.plot(enhanced_stability["current_window_end"], enhanced_stability["turnover_rate"], label="Enhanced Turnover")
    plt.title("Baseline vs Enhanced Stability Over Time")
    plt.xlabel("Window End Date")
    plt.ylabel("Metric Value")
    plt.legend(ncol=2)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_entropy_comparison(
    baseline_rolling_summary: pd.DataFrame,
    enhanced_rolling_summary: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.figure(figsize=(11, 5))
    plt.plot(
        baseline_rolling_summary["window_end"],
        baseline_rolling_summary["normalized_entropy"],
        label="Baseline Entropy",
    )
    plt.plot(
        enhanced_rolling_summary["window_end"],
        enhanced_rolling_summary["normalized_entropy"],
        label="Enhanced Entropy",
    )
    plt.title("Baseline vs Enhanced Cluster Entropy Over Time")
    plt.xlabel("Window End Date")
    plt.ylabel("Normalized Entropy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


##### Step Six: Plot Regime Comparison Figures
def plot_realized_volatility(realized_vol: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 5))
    plt.plot(realized_vol["date"], realized_vol["realized_volatility"])
    plt.title("Realized Market Volatility Over Time")
    plt.xlabel("Date")
    plt.ylabel("Annualized Realized Volatility")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_regime_metric_comparison(
    baseline_regime: pd.DataFrame,
    enhanced_regime: pd.DataFrame,
    metric_col: str,
    metric_label: str,
    output_path: Path,
) -> None:
    regime_order = ["low_vol", "mid_vol", "high_vol"]

    baseline_map = baseline_regime.set_index("vol_regime")[metric_col].to_dict()
    enhanced_map = enhanced_regime.set_index("vol_regime")[metric_col].to_dict()

    baseline_values = [float(baseline_map.get(r, np.nan)) for r in regime_order]
    enhanced_values = [float(enhanced_map.get(r, np.nan)) for r in regime_order]

    x = np.arange(len(regime_order))
    width = 0.4

    plt.figure(figsize=(8, 5))
    plt.bar(x - width / 2, baseline_values, width=width, label="Baseline")
    plt.bar(x + width / 2, enhanced_values, width=width, label="Enhanced")
    plt.title(f"Regime Comparison: {metric_label}")
    plt.xlabel("Volatility Regime")
    plt.ylabel(metric_label)
    plt.xticks(x, regime_order)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


##### Step Seven: Save Figures
def run_plots_pipeline() -> None:
    _ensure_figure_dir()

    corr = load_correlation_matrix()
    linkage_matrix = load_linkage_matrix()

    baseline_cluster_summary = load_baseline_clustering_summary()
    enhanced_cluster_summary = load_enhanced_clustering_summary()

    baseline_purity = load_purity(BASELINE_PURITY_PATH)
    enhanced_purity = load_purity(ENHANCED_PURITY_PATH)
    sector_summary = load_sector_eval_summary()

    baseline_stability = load_stability_metrics(BASELINE_STABILITY_METRICS_PATH)
    enhanced_stability = load_stability_metrics(ENHANCED_STABILITY_METRICS_PATH)

    baseline_rolling_summary = load_rolling_cluster_summary(BASELINE_ROLLING_CLUSTER_SUMMARY_PATH)
    enhanced_rolling_summary = load_rolling_cluster_summary(ENHANCED_ROLLING_CLUSTER_SUMMARY_PATH)

    realized_vol = load_realized_vol_v2()
    baseline_regime = load_regime_summary_table(BASELINE_REGIME_SUMMARY_PATH)
    enhanced_regime = load_regime_summary_table(ENHANCED_REGIME_SUMMARY_PATH)

    plot_correlation_heatmap(corr, FIG_DIR / "correlation_heatmap.png")
    plot_dendrogram_figure(linkage_matrix, FIG_DIR / "hierarchical_dendrogram.png")
    plot_cluster_size_comparison(
        baseline_cluster_summary,
        enhanced_cluster_summary,
        FIG_DIR / "cluster_size_comparison_k8.png",
    )

    plot_sector_alignment_comparison(
        sector_summary,
        FIG_DIR / "sector_alignment_comparison.png",
    )
    plot_cluster_purity_comparison(
        baseline_purity,
        enhanced_purity,
        FIG_DIR / "cluster_purity_comparison_k8.png",
    )

    plot_stability_comparison(
        baseline_stability,
        enhanced_stability,
        FIG_DIR / "stability_comparison.png",
    )
    plot_entropy_comparison(
        baseline_rolling_summary,
        enhanced_rolling_summary,
        FIG_DIR / "entropy_comparison.png",
    )

    plot_realized_volatility(
        realized_vol,
        FIG_DIR / "realized_volatility_v2.png",
    )
    plot_regime_metric_comparison(
        baseline_regime,
        enhanced_regime,
        metric_col="mean_ari",
        metric_label="Mean ARI",
        output_path=FIG_DIR / "regime_mean_ari_comparison.png",
    )
    plot_regime_metric_comparison(
        baseline_regime,
        enhanced_regime,
        metric_col="mean_turnover_rate",
        metric_label="Mean Turnover Rate",
        output_path=FIG_DIR / "regime_mean_turnover_comparison.png",
    )


################################################################################

##### Step Eight: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Plots Script Starting")

    run_plots_pipeline()

    print(f"\nFigures saved to: {FIG_DIR}")
    print("\nPlots Script Complete")
    print("-----------------------------------------------------------\n")