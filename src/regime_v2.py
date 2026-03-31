"""
================================================================================
Script: regime_v2.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script improves the regime analysis by comparing clustering stability across
discrete volatility regimes rather than relying only on simple correlations.

It evaluates both:
1. Baseline clustering stability
2. Enhanced PCA + K-Means clustering stability

The script answers:
- How does clustering stability differ in low-, medium-, and high-volatility
  periods?
- Does the enhanced method behave differently across regimes than the baseline?

This script supports:
- stronger regime interpretation
- better comparison of baseline vs enhanced methods
- clearer reporting and portfolio conclusions

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for data handling, summarization, and file I/O

1. Project Paths + Constants
   - Define input/output artifact paths
   - Define rolling volatility settings and regime labels

2. Load Project Artifacts
   - Load clean return data
   - Load baseline stability metrics
   - Load enhanced stability metrics
   - Parse date fields consistently

3. Build Market Stress Proxy
   - Compute equal-weighted market return
   - Compute rolling realized volatility
   - Annualize volatility for interpretability

4. Assign Volatility Regimes
   - Split realized volatility into low, medium, and high regimes
   - Use quantile thresholds for balanced regime grouping

5. Merge Regimes With Stability Outputs
   - Join regime labels to baseline stability metrics
   - Join regime labels to enhanced stability metrics
   - Use current window end date as the alignment key

6. Compute Regime Summaries
   - For each method and regime, compute:
     - count
     - mean / median ARI
     - mean / median NMI
     - mean / median turnover
     - mean / median entropy

7. Save Regime Comparison Artifacts
   - Save realized volatility time series
   - Save baseline overlay dataset
   - Save enhanced overlay dataset
   - Save combined regime summary tables
   - Save summary JSON

8. Execute (Optional)
   - Run the full regime comparison pipeline end-to-end
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

CLEAN_RETURNS_PATH = DATA_DIR / "clean_returns.parquet"

BASELINE_STABILITY_METRICS_PATH = DATA_DIR / "stability_metrics.csv"
ENHANCED_STABILITY_METRICS_PATH = DATA_DIR / "enhanced_stability_metrics.csv"

REALIZED_VOL_V2_PATH = DATA_DIR / "realized_volatility_v2.csv"
BASELINE_REGIME_OVERLAY_V2_PATH = DATA_DIR / "baseline_regime_overlay_v2.csv"
ENHANCED_REGIME_OVERLAY_V2_PATH = DATA_DIR / "enhanced_regime_overlay_v2.csv"

BASELINE_REGIME_SUMMARY_PATH = DATA_DIR / "baseline_regime_summary_v2.csv"
ENHANCED_REGIME_SUMMARY_PATH = DATA_DIR / "enhanced_regime_summary_v2.csv"

REGIME_V2_SUMMARY_PATH = DATA_DIR / "regime_v2_summary.json"

VOL_WINDOW = 21
ANNUALIZATION_FACTOR = 252
REGIME_LABELS = ["low_vol", "mid_vol", "high_vol"]


##### Step Two: Load Project Artifacts
def load_clean_returns(path: Path = CLEAN_RETURNS_PATH) -> pd.DataFrame:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()
    return returns


def load_stability_metrics(path: Path) -> pd.DataFrame:
    stability = pd.read_csv(path)
    stability["previous_window_end"] = pd.to_datetime(stability["previous_window_end"])
    stability["current_window_end"] = pd.to_datetime(stability["current_window_end"])
    return stability


##### Step Three: Build Market Stress Proxy
def compute_equal_weight_market_return(returns: pd.DataFrame) -> pd.Series:
    market_return = returns.mean(axis=1)
    market_return.name = "equal_weight_market_return"
    return market_return


def compute_realized_volatility(
    market_return: pd.Series,
    window: int = VOL_WINDOW,
    annualization_factor: int = ANNUALIZATION_FACTOR,
) -> pd.Series:
    realized_vol = market_return.rolling(window=window).std() * np.sqrt(annualization_factor)
    realized_vol.name = "realized_volatility"
    return realized_vol


##### Step Four: Assign Volatility Regimes
def assign_volatility_regimes(realized_vol: pd.Series) -> pd.DataFrame:
    vol_df = realized_vol.dropna().to_frame().reset_index()
    vol_df.columns = ["date", "realized_volatility"]

    quantile_edges = vol_df["realized_volatility"].quantile([0.0, 1/3, 2/3, 1.0]).to_numpy()

    # Guard against duplicate edges in unusual cases
    quantile_edges = np.unique(quantile_edges)
    if len(quantile_edges) < 4:
        # Fallback to rank-based qcut if edges collapse
        vol_df["vol_regime"] = pd.qcut(
            vol_df["realized_volatility"],
            q=3,
            labels=REGIME_LABELS,
            duplicates="drop",
        )
        vol_df["vol_regime"] = vol_df["vol_regime"].astype(str)
        return vol_df

    vol_df["vol_regime"] = pd.cut(
        vol_df["realized_volatility"],
        bins=quantile_edges,
        labels=REGIME_LABELS,
        include_lowest=True,
        duplicates="drop",
    )

    vol_df["vol_regime"] = vol_df["vol_regime"].astype(str)
    return vol_df


##### Step Five: Merge Regimes With Stability Outputs
def build_regime_overlay(
    stability: pd.DataFrame,
    regime_df: pd.DataFrame,
) -> pd.DataFrame:
    regime_merge = regime_df.rename(columns={"date": "current_window_end"})
    overlay = stability.merge(regime_merge, on="current_window_end", how="left")

    if overlay["realized_volatility"].isna().any():
        overlay["realized_volatility"] = overlay["realized_volatility"].ffill().bfill()

    if overlay["vol_regime"].isna().any():
        overlay["vol_regime"] = overlay["vol_regime"].ffill().bfill()

    return overlay


##### Step Six: Compute Regime Summaries
def summarize_by_regime(overlay: pd.DataFrame, method_name: str) -> pd.DataFrame:
    summary = (
        overlay.groupby("vol_regime", dropna=False)
        .agg(
            count=("vol_regime", "size"),
            mean_realized_volatility=("realized_volatility", "mean"),
            median_realized_volatility=("realized_volatility", "median"),
            mean_ari=("ari", "mean"),
            median_ari=("ari", "median"),
            mean_nmi=("nmi", "mean"),
            median_nmi=("nmi", "median"),
            mean_turnover_rate=("turnover_rate", "mean"),
            median_turnover_rate=("turnover_rate", "median"),
            mean_current_entropy=("current_window_entropy", "mean"),
            median_current_entropy=("current_window_entropy", "median"),
        )
        .reset_index()
    )

    summary["method"] = method_name
    cols = ["method", "vol_regime"] + [c for c in summary.columns if c not in {"method", "vol_regime"}]
    summary = summary[cols]

    return summary


def build_overall_summary(
    regime_df: pd.DataFrame,
    baseline_summary: pd.DataFrame,
    enhanced_summary: pd.DataFrame,
) -> Dict:
    summary = {
        "num_realized_vol_obs": int(len(regime_df)),
        "vol_window": int(VOL_WINDOW),
        "regime_counts": {
            regime: int(count)
            for regime, count in regime_df["vol_regime"].value_counts().sort_index().items()
        },
        "baseline": {
            row["vol_regime"]: {
                "count": int(row["count"]),
                "mean_ari": float(row["mean_ari"]),
                "mean_nmi": float(row["mean_nmi"]),
                "mean_turnover_rate": float(row["mean_turnover_rate"]),
                "mean_current_entropy": float(row["mean_current_entropy"]),
            }
            for _, row in baseline_summary.iterrows()
        },
        "enhanced": {
            row["vol_regime"]: {
                "count": int(row["count"]),
                "mean_ari": float(row["mean_ari"]),
                "mean_nmi": float(row["mean_nmi"]),
                "mean_turnover_rate": float(row["mean_turnover_rate"]),
                "mean_current_entropy": float(row["mean_current_entropy"]),
            }
            for _, row in enhanced_summary.iterrows()
        },
    }

    return summary


##### Step Seven: Save Regime Comparison Artifacts
def save_summary(summary: Dict, path: Path = REGIME_V2_SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_regime_v2_pipeline(
    returns_path: Path = CLEAN_RETURNS_PATH,
    baseline_stability_path: Path = BASELINE_STABILITY_METRICS_PATH,
    enhanced_stability_path: Path = ENHANCED_STABILITY_METRICS_PATH,
) -> Dict:
    returns = load_clean_returns(returns_path)

    baseline_stability = load_stability_metrics(baseline_stability_path)
    enhanced_stability = load_stability_metrics(enhanced_stability_path)

    market_return = compute_equal_weight_market_return(returns)
    realized_vol = compute_realized_volatility(market_return)

    regime_df = assign_volatility_regimes(realized_vol)

    baseline_overlay = build_regime_overlay(baseline_stability, regime_df)
    enhanced_overlay = build_regime_overlay(enhanced_stability, regime_df)

    regime_df.to_csv(REALIZED_VOL_V2_PATH, index=False)
    baseline_overlay.to_csv(BASELINE_REGIME_OVERLAY_V2_PATH, index=False)
    enhanced_overlay.to_csv(ENHANCED_REGIME_OVERLAY_V2_PATH, index=False)

    baseline_summary = summarize_by_regime(baseline_overlay, method_name="baseline")
    enhanced_summary = summarize_by_regime(enhanced_overlay, method_name="enhanced")

    baseline_summary.to_csv(BASELINE_REGIME_SUMMARY_PATH, index=False)
    enhanced_summary.to_csv(ENHANCED_REGIME_SUMMARY_PATH, index=False)

    summary = build_overall_summary(regime_df, baseline_summary, enhanced_summary)
    save_summary(summary, REGIME_V2_SUMMARY_PATH)

    return summary


################################################################################

##### Step Eight: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Regime V2 Script Starting")

    summary = run_regime_v2_pipeline(
        returns_path=CLEAN_RETURNS_PATH,
        baseline_stability_path=BASELINE_STABILITY_METRICS_PATH,
        enhanced_stability_path=ENHANCED_STABILITY_METRICS_PATH,
    )

    print("\nSummary:")
    for method_name, method_summary in summary.items():
        print(f"{method_name}: {method_summary}")

    print("\nRegime V2 Script Complete")
    print("-----------------------------------------------------------\n")