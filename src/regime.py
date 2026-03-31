"""
================================================================================
Script: regime.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script overlays a market stress proxy onto the rolling stability results in
order to test whether cluster stability changes during more volatile periods.

Rather than relying on an external data source, this script uses the project's
own clean return panel to construct an equal-weighted market proxy and compute
realized volatility. This keeps the analysis reproducible and self-contained.

The script supports the project's third analytical layer:
- regime sensitivity
- volatility vs structural stability
- interpretation of when market structure becomes less stable

--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for data handling and summary statistics

1. Project Paths + Constants
   - Define input/output artifact paths
   - Define the rolling volatility window used for the market stress proxy

2. Load Project Artifacts
   - Load the clean return panel
   - Load the rolling stability metrics
   - Ensure datetime fields are parsed consistently for joining

3. Build Market Stress Proxy
   - Compute an equal-weighted market return series across the fixed stock universe
   - Compute realized volatility using a rolling window
   - Annualize volatility for easier interpretation

4. Align Regime Proxy With Stability Metrics
   - Join the realized volatility series to each adjacent-window stability record
   - Use the current window end date as the alignment key
   - Preserve all stability metrics for later plotting and reporting

5. Compute Regime Relationship Metrics
   - Measure correlation between volatility and:
     - ARI
     - NMI
     - turnover rate
     - current window entropy
   - Summarize the regime relationship in interpretable numeric terms

6. Save Regime Artifacts
   - Save the realized volatility time series
   - Save the merged regime/stability dataset
   - Save a summary JSON with key statistics

7. Execute (Optional)
   - Run the full regime overlay pipeline end-to-end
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
STABILITY_METRICS_PATH = DATA_DIR / "stability_metrics.csv"

REALIZED_VOL_PATH = DATA_DIR / "realized_volatility.csv"
REGIME_OVERLAY_PATH = DATA_DIR / "regime_overlay.csv"
REGIME_SUMMARY_PATH = DATA_DIR / "regime_summary.json"

VOL_WINDOW = 21
ANNUALIZATION_FACTOR = 252


##### Step Two: Load Project Artifacts
def load_clean_returns(path: Path = CLEAN_RETURNS_PATH) -> pd.DataFrame:
    returns = pd.read_parquet(path)
    returns.index = pd.to_datetime(returns.index)
    returns = returns.sort_index()
    return returns


def load_stability_metrics(path: Path = STABILITY_METRICS_PATH) -> pd.DataFrame:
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


##### Step Four: Align Regime Proxy With Stability Metrics
def build_regime_overlay(
    stability: pd.DataFrame,
    realized_vol: pd.Series,
) -> pd.DataFrame:
    vol_df = realized_vol.to_frame().reset_index()
    vol_df.columns = ["current_window_end", "realized_volatility"]

    overlay = stability.merge(vol_df, on="current_window_end", how="left")

    if overlay["realized_volatility"].isna().any():
        overlay["realized_volatility"] = overlay["realized_volatility"].ffill().bfill()

    return overlay


##### Step Five: Compute Regime Relationship Metrics
def safe_corr(x: pd.Series, y: pd.Series) -> float:
    pair = pd.concat([x, y], axis=1).dropna()
    if len(pair) < 2:
        return float("nan")
    return float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))


def compute_regime_summary(
    market_return: pd.Series,
    realized_vol: pd.Series,
    overlay: pd.DataFrame,
) -> Dict:
    summary = {
        "market_return_start": market_return.index.min().date().isoformat(),
        "market_return_end": market_return.index.max().date().isoformat(),
        "num_market_return_obs": int(len(market_return)),
        "vol_window": int(VOL_WINDOW),
        "num_overlay_rows": int(len(overlay)),
        "mean_realized_volatility": float(overlay["realized_volatility"].mean()),
        "median_realized_volatility": float(overlay["realized_volatility"].median()),
        "min_realized_volatility": float(overlay["realized_volatility"].min()),
        "max_realized_volatility": float(overlay["realized_volatility"].max()),
        "corr_vol_vs_ari": safe_corr(overlay["realized_volatility"], overlay["ari"]),
        "corr_vol_vs_nmi": safe_corr(overlay["realized_volatility"], overlay["nmi"]),
        "corr_vol_vs_turnover": safe_corr(overlay["realized_volatility"], overlay["turnover_rate"]),
        "corr_vol_vs_current_entropy": safe_corr(
            overlay["realized_volatility"], overlay["current_window_entropy"]
        ),
    }

    return summary


##### Step Six: Save Regime Artifacts
def save_summary(summary: Dict, path: Path = REGIME_SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_regime_pipeline(
    returns_path: Path = CLEAN_RETURNS_PATH,
    stability_path: Path = STABILITY_METRICS_PATH,
) -> Dict:
    returns = load_clean_returns(returns_path)
    stability = load_stability_metrics(stability_path)

    market_return = compute_equal_weight_market_return(returns)
    realized_vol = compute_realized_volatility(market_return)

    realized_vol.to_frame().to_csv(REALIZED_VOL_PATH, index=True)

    overlay = build_regime_overlay(stability, realized_vol)
    overlay.to_csv(REGIME_OVERLAY_PATH, index=False)

    summary = compute_regime_summary(market_return, realized_vol, overlay)
    save_summary(summary, REGIME_SUMMARY_PATH)

    return summary


################################################################################

##### Step Seven: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Regime Script Starting")

    summary = run_regime_pipeline(
        returns_path=CLEAN_RETURNS_PATH,
        stability_path=STABILITY_METRICS_PATH,
    )

    print("\nSummary:")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\nRegime Script Complete")
    print("-----------------------------------------------------------\n")