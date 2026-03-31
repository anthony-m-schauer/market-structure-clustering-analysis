"""
================================================================================
Script: sector_eval.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script evaluates how strongly different clustering methods align with
traditional sector labels. It compares:

1. Baseline K-Means labels
2. Enhanced PCA + K-Means labels
3. Hierarchical labels (comparison baseline)

The goal is to test whether the enhanced clustering method improves the ability
to identify structure beyond sectors while preserving interpretability.

Outputs from this script support:
- method comparison
- static structure interpretation
- final reporting and portfolio narrative

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for data manipulation, retrieval, and metrics

1. Project Paths + Constants
   - Define input paths for label files and sector map
   - Define output paths for tables, purity summaries, and JSON summary

2. Utility Helpers
   - Ensure the data directory exists
   - Normalize tickers consistently across files
   - Save JSON outputs cleanly

3. Load Cluster Labels
   - Load each clustering label file
   - Standardize ticker formatting for valid joins

4. Retrieve Sector Map
   - Prefer cached sector map if available
   - Otherwise fetch from Wikipedia with robust fallback logic
   - Cache sector map locally for reproducibility

5. Build Cluster-Sector Evaluation Tables
   - Merge cluster labels with sector labels
   - Build cluster × sector count tables
   - Preserve only overlapping valid tickers

6. Compute Sector Alignment Metrics
   - Compute dominant sector and purity per cluster
   - Compute weighted purity
   - Compute average purity
   - Compute NMI between clusters and sectors

7. Save Sector Evaluation Artifacts
   - Save one cluster × sector table per method
   - Save one per-cluster purity table per method
   - Save a combined summary JSON

8. Execute (Optional)
   - Run the full sector evaluation pipeline end-to-end
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from io import StringIO
from pathlib import Path
from typing import Dict, Tuple

import pandas as pd
import requests
import urllib3
from requests.exceptions import RequestException
from sklearn.metrics import normalized_mutual_info_score


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

BASELINE_KMEANS_LABELS_PATH = DATA_DIR / "kmeans_labels.csv"
ENHANCED_K8_LABELS_PATH = DATA_DIR / "enhanced_kmeans_labels_k8.csv"
HIER_LABELS_PATH = DATA_DIR / "hierarchical_labels.csv"

SECTOR_MAP_PATH = DATA_DIR / "sector_map.csv"

BASELINE_SECTOR_TABLE_PATH = DATA_DIR / "baseline_kmeans_cluster_sector_table.csv"
ENHANCED_SECTOR_TABLE_PATH = DATA_DIR / "enhanced_kmeans_cluster_sector_table.csv"
HIER_SECTOR_TABLE_PATH = DATA_DIR / "hierarchical_cluster_sector_table.csv"

BASELINE_PURITY_PATH = DATA_DIR / "baseline_kmeans_cluster_purity.csv"
ENHANCED_PURITY_PATH = DATA_DIR / "enhanced_kmeans_cluster_purity.csv"
HIER_PURITY_PATH = DATA_DIR / "hierarchical_cluster_purity.csv"

SECTOR_EVAL_SUMMARY_PATH = DATA_DIR / "sector_eval_summary.json"

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


##### Step Two: Utility Helpers
def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_ticker(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-")


def save_summary(summary: Dict, path: Path = SECTOR_EVAL_SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


##### Step Three: Load Cluster Labels
def load_labels(path: Path) -> pd.DataFrame:
    labels = pd.read_csv(path)

    required_cols = {"ticker", "cluster"}
    missing = required_cols - set(labels.columns)
    if missing:
        raise ValueError(f"Label file {path} is missing required columns: {sorted(missing)}")

    labels = labels[["ticker", "cluster"]].copy()
    labels["ticker"] = labels["ticker"].astype(str).map(_normalize_ticker)
    labels["cluster"] = labels["cluster"].astype(int)

    labels = labels.drop_duplicates(subset="ticker").sort_values("ticker").reset_index(drop=True)
    return labels


##### Step Four: Retrieve Sector Map
def fetch_sector_map_from_wikipedia() -> pd.DataFrame:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(WIKI_URL, headers=headers, timeout=30, verify=True)
        response.raise_for_status()
    except RequestException:
        urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
        response = requests.get(WIKI_URL, headers=headers, timeout=30, verify=False)
        response.raise_for_status()

    tables = pd.read_html(StringIO(response.text))
    sp500 = tables[0].copy()

    sector_map = sp500[["Symbol", "GICS Sector"]].copy()
    sector_map.columns = ["ticker", "sector"]
    sector_map["ticker"] = sector_map["ticker"].astype(str).map(_normalize_ticker)
    sector_map["sector"] = sector_map["sector"].astype(str).str.strip()

    sector_map = sector_map.drop_duplicates(subset="ticker").sort_values("ticker").reset_index(drop=True)
    return sector_map


def load_or_fetch_sector_map(path: Path = SECTOR_MAP_PATH, refresh: bool = False) -> pd.DataFrame:
    _ensure_data_dir()

    if path.exists() and not refresh:
        sector_map = pd.read_csv(path)
        sector_map = sector_map[["ticker", "sector"]].copy()
        sector_map["ticker"] = sector_map["ticker"].astype(str).map(_normalize_ticker)
        sector_map["sector"] = sector_map["sector"].astype(str).str.strip()
        sector_map = sector_map.drop_duplicates(subset="ticker").sort_values("ticker").reset_index(drop=True)
        return sector_map

    print("Step Four: Fetching sector map...")
    sector_map = fetch_sector_map_from_wikipedia()
    sector_map.to_csv(path, index=False)
    print(f"Step Four complete. Sector map saved: {path}")

    return sector_map


##### Step Five: Build Cluster-Sector Evaluation Tables
def build_cluster_sector_table(
    labels: pd.DataFrame,
    sector_map: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    merged = labels.merge(sector_map, on="ticker", how="inner")
    merged = merged.drop_duplicates(subset="ticker").copy()

    if merged.empty:
        raise ValueError("No overlapping tickers found between cluster labels and sector map.")

    table = pd.crosstab(merged["cluster"], merged["sector"]).sort_index()
    return merged, table


##### Step Six: Compute Sector Alignment Metrics
def compute_purity_metrics(cluster_sector_table: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    row_totals = cluster_sector_table.sum(axis=1)
    dominant_counts = cluster_sector_table.max(axis=1)
    dominant_sector = cluster_sector_table.idxmax(axis=1)
    purity = dominant_counts / row_totals

    purity_df = pd.DataFrame({
        "cluster": cluster_sector_table.index.astype(int),
        "cluster_size": row_totals.astype(int).to_numpy(),
        "dominant_sector": dominant_sector.to_numpy(),
        "dominant_sector_count": dominant_counts.astype(int).to_numpy(),
        "purity": purity.to_numpy(),
    })

    weighted_purity = float((purity * row_totals).sum() / row_totals.sum())
    average_purity = float(purity.mean())

    metrics = {
        "weighted_purity": weighted_purity,
        "average_purity": average_purity,
    }

    return purity_df, metrics


def compute_nmi(merged: pd.DataFrame) -> float:
    return float(normalized_mutual_info_score(merged["cluster"], merged["sector"]))


##### Step Seven: Save Sector Evaluation Artifacts
def evaluate_one_method(
    labels_path: Path,
    sector_map: pd.DataFrame,
    table_output_path: Path,
    purity_output_path: Path,
) -> Dict:
    labels = load_labels(labels_path)
    merged, table = build_cluster_sector_table(labels, sector_map)

    purity_df, purity_metrics = compute_purity_metrics(table)
    nmi = compute_nmi(merged)

    table.to_csv(table_output_path)
    purity_df.to_csv(purity_output_path, index=False)

    dominant_counts = table.max(axis=1)
    cluster_sizes = table.sum(axis=1)

    summary = {
        "num_labeled_tickers": int(len(labels)),
        "num_matched_tickers": int(len(merged)),
        "num_clusters": int(merged["cluster"].nunique()),
        "num_sectors": int(merged["sector"].nunique()),
        "weighted_purity": purity_metrics["weighted_purity"],
        "average_purity": purity_metrics["average_purity"],
        "nmi_vs_sector": nmi,
        "smallest_cluster_size": int(cluster_sizes.min()),
        "largest_cluster_size": int(cluster_sizes.max()),
        "max_dominant_sector_share": float((dominant_counts / cluster_sizes).max()),
        "min_dominant_sector_share": float((dominant_counts / cluster_sizes).min()),
    }

    return summary


def run_sector_eval_pipeline(refresh_sector_map: bool = False) -> Dict:
    sector_map = load_or_fetch_sector_map(refresh=refresh_sector_map)

    summary = {}

    summary["baseline_kmeans"] = evaluate_one_method(
        labels_path=BASELINE_KMEANS_LABELS_PATH,
        sector_map=sector_map,
        table_output_path=BASELINE_SECTOR_TABLE_PATH,
        purity_output_path=BASELINE_PURITY_PATH,
    )

    if ENHANCED_K8_LABELS_PATH.exists():
        summary["enhanced_kmeans_k8"] = evaluate_one_method(
            labels_path=ENHANCED_K8_LABELS_PATH,
            sector_map=sector_map,
            table_output_path=ENHANCED_SECTOR_TABLE_PATH,
            purity_output_path=ENHANCED_PURITY_PATH,
        )

    if HIER_LABELS_PATH.exists():
        summary["hierarchical"] = evaluate_one_method(
            labels_path=HIER_LABELS_PATH,
            sector_map=sector_map,
            table_output_path=HIER_SECTOR_TABLE_PATH,
            purity_output_path=HIER_PURITY_PATH,
        )

    summary["sector_map"] = {
        "num_sector_mapped_tickers": int(sector_map["ticker"].nunique()),
        "num_unique_sectors": int(sector_map["sector"].nunique()),
    }

    save_summary(summary, SECTOR_EVAL_SUMMARY_PATH)
    return summary


################################################################################

##### Step Eight: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Sector Evaluation Script Starting")

    summary = run_sector_eval_pipeline(refresh_sector_map=False)

    print("\nSummary:")
    for method_name, method_summary in summary.items():
        print(f"{method_name}: {method_summary}")

    print("\nSector Evaluation Script Complete")
    print("-----------------------------------------------------------\n")