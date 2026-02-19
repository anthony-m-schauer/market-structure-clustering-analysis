"""
================================================================================
Script: returns.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script transforms raw Adjusted Close price data into a clean, strictly
complete return panel suitable for correlation-based clustering and rolling
window stability analysis.

It loads the cached raw price panel created by load_data.py and produces:
- A strict-completeness price panel (no missing values from the start date)
- A strict-completeness log return panel (canonical dataset for the project)
- Lightweight metadata about the filtering outcome (counts, dropped tickers)

Downstream scripts depend on the outputs of this script:
- similarity.py: correlation / distance computation on returns
- clustering.py: hierarchical clustering on correlation-distance
- stability.py: rolling window clustering + ARI/NMI/turnover metrics
- sector_eval.py / regime.py: alignment and stress overlays
--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Load required libraries for data manipulation and file I/O

1. Project Paths + Constants
   - Define the data directory and input/output artifact paths
   - Define the project start date (2009-01-01) for strict completeness

2. Load Raw Price Data
   - Load data/raw_prices.parquet created by load_data.py
   - Ensure datetime index and sorted dates

3. Remove Invalid / Empty Tickers
   - Drop tickers that are entirely missing (all-NaN)
   - This catches tickers that failed download or are not supported by yfinance
   - Save a list of tickers actually used for transparency

4. Enforce Strict Completeness From Start Date (Option B)
   - Restrict to dates from the chosen start date onward
   - Keep only tickers with full daily coverage over the entire period
   - Drop any remaining rows with missing values (should be none after filtering)
   - Result: fixed-universe, fully observed panel for stable correlation matrices

5. Compute Daily Log Returns
   - Convert prices to log returns: log(P_t / P_{t-1})
   - Drop the first NaN row introduced by differencing

6. Save Clean Artifacts + Summary
   - Save strict prices to data/clean_prices.parquet
   - Save strict log returns to data/clean_returns.parquet
   - Save tickers used to data/tickers_used.csv
   - Save a small summary report to data/universe_summary.json

7. Execute (Optional)
   - Runs the full pipeline end-to-end for quick validation
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")

RAW_PRICES_PATH = DATA_DIR / "raw_prices.parquet"

CLEAN_PRICES_PATH = DATA_DIR / "clean_prices.parquet"
CLEAN_RETURNS_PATH = DATA_DIR / "clean_returns.parquet"

TICKERS_USED_PATH = DATA_DIR / "tickers_used.csv"
SUMMARY_PATH = DATA_DIR / "universe_summary.json"

PROJECT_START = "2009-01-01"


##### Step Two: Load Raw Price Data
def load_raw_prices(path: Path = RAW_PRICES_PATH) -> pd.DataFrame:
    prices = pd.read_parquet(path)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()
    return prices


##### Step Three: Remove Invalid / Empty Tickers
def drop_all_nan_tickers(prices: pd.DataFrame) -> tuple[pd.DataFrame, List[str]]:
    all_nan_cols = prices.columns[prices.isna().all(axis=0)].tolist()
    cleaned = prices.drop(columns=all_nan_cols, errors="ignore")
    return cleaned, all_nan_cols


##### Step Four: Enforce Strict Completeness From Start Date (Option B)
def enforce_strict_completeness(
    prices: pd.DataFrame,
    start: str = PROJECT_START,
) -> tuple[pd.DataFrame, List[str]]:
    prices = prices.loc[pd.to_datetime(start) :].copy()

    # Keep only tickers with NO missing values across the entire date range
    keep_cols = prices.columns[prices.notna().all(axis=0)]
    strict_prices = prices[keep_cols].copy()

    # Any remaining missing rows (should be none) are dropped for safety
    strict_prices = strict_prices.dropna(axis=0, how="any")

    dropped = sorted(set(prices.columns) - set(strict_prices.columns))
    return strict_prices, dropped


##### Step Five: Compute Daily Log Returns
def compute_log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    log_prices = np.log(prices)
    returns = log_prices.diff().dropna(axis=0, how="any")
    return returns


##### Step Six: Save Clean Artifacts + Summary
def save_tickers_used(tickers: List[str], path: Path = TICKERS_USED_PATH) -> None:
    pd.DataFrame({"ticker": tickers}).to_csv(path, index=False)


def save_summary(summary: Dict, path: Path = SUMMARY_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_returns_pipeline(
    start: str = PROJECT_START,
    raw_prices_path: Path = RAW_PRICES_PATH,
) -> Dict:
    prices_raw = load_raw_prices(raw_prices_path)

    prices_no_empty, empty_tickers = drop_all_nan_tickers(prices_raw)

    prices_strict, dropped_for_completeness = enforce_strict_completeness(prices_no_empty, start=start)

    returns_strict = compute_log_returns(prices_strict)

    # Save artifacts
    prices_strict.to_parquet(CLEAN_PRICES_PATH)
    returns_strict.to_parquet(CLEAN_RETURNS_PATH)
    save_tickers_used(prices_strict.columns.tolist(), TICKERS_USED_PATH)

    summary = {
        "start_date": start,
        "raw_panel_shape": [int(prices_raw.shape[0]), int(prices_raw.shape[1])],
        "raw_num_tickers": int(prices_raw.shape[1]),
        "empty_or_invalid_tickers_dropped_count": int(len(empty_tickers)),
        "empty_or_invalid_tickers_dropped": empty_tickers,
        "dropped_for_strict_completeness_count": int(len(dropped_for_completeness)),
        "strict_num_tickers": int(prices_strict.shape[1]),
        "strict_prices_shape": [int(prices_strict.shape[0]), int(prices_strict.shape[1])],
        "strict_returns_shape": [int(returns_strict.shape[0]), int(returns_strict.shape[1])],
    }
    save_summary(summary, SUMMARY_PATH)

    return summary


################################################################################

##### Step Seven: Execute (Optional)
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Returns Script Starting")

    summary = run_returns_pipeline(start=PROJECT_START)

    print("\nSummary:")
    for k, v in summary.items():
        if isinstance(v, list) and len(v) > 20:
            print(f"{k}: [list length={len(v)}]")
        else:
            print(f"{k}: {v}")

    print("\nReturns Script Complete")
    print("-----------------------------------------------------------\n")