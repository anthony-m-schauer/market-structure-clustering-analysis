"""
================================================================================
Script: load_data.py
Created by: Anthony M. Schauer
--------------------------------------------------------------------------------
Overview:
This script ingests raw market data for the project. It:
- Pulls the current S&P 500 constituent list from Wikipedia (cached locally)
- Downloads Adjusted Close prices from yfinance in batches (cached locally)
- Uses a cache-first approach for reproducibility and speed

This script is designed to support downstream steps:
- returns.py: strict completeness filtering + log returns
- similarity.py / clustering.py: correlation, distances, clustering
- stability.py / sector_eval.py / regime.py: metrics and overlays
--------------------------------------------------------------------------------
Pipeline Steps:
0. Imports
   - Required libraries for scraping, downloading, and storing data

1. Project Paths + Constants
   - Define the data directory used by this project
   - Define cache file paths (tickers + raw prices)
   - Define default start date for analysis window (2009-01-01)

2. Utility Helpers
   - Ensure the local data directory exists (data/)
   - Normalize ticker symbols for yfinance compatibility, Wikipedia uses dots (e.g., BRK.B) but yfinance uses dashes (BRK-B)
   - Keep ingestion reliable and reproducible across machines

3. Retrieve S&P 500 Universe
   - Uses the S&P tickers list from December 2025
   - Cache ticker list to data/sp500_tickers.csv for reproducibility

4. Download Adjusted Close Prices (yfinance)
   - Download daily Adjusted Close prices for all tickers
   - Download in batches to reduce failure risk and keep memory manageable
   - Return a single price panel: rows=dates, cols=tickers

5. Cache-First Loader
   - If cached prices exist and refresh_prices=False, load from disk
   - Otherwise download fresh prices and overwrite the cache
   - Save raw prices to data/raw_prices.parquet

6. Execute (Optional)
   - Run a quick end-to-end test for the ingestion layer
   - Verify cache creation and confirm panel shape
================================================================================
"""

##### Step Zero: Imports
from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import List, Optional

import pandas as pd
import yfinance as yf

from tickers_list import sp500_tickers


##### Step One: Project Paths + Constants
DATA_DIR = Path("data")
TICKERS_PATH = DATA_DIR / "sp500_tickers.csv"
RAW_PRICES_PATH = DATA_DIR / "raw_prices.parquet"
DEFAULT_START = "2009-01-01"


##### Step Two: Utility Helpers
def _ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)

def _normalize_yfinance_ticker(symbol: str) -> str:
    return str(symbol).strip().replace(".", "-")


##### Step Three: Retrieve S&P 500 Universe
def get_sp500_tickers(refresh: bool = False) -> List[str]:
    _ensure_data_dir()

    # Use the pinned ticker universe from src/tickers_list.py
    tickers = [_normalize_yfinance_ticker(t) for t in sp500_tickers]
    tickers = sorted(set(tickers))

    # Cache it too, so downstream steps can reference a saved artifact
    pd.DataFrame({"ticker": tickers}).to_csv(TICKERS_PATH, index=False)

    return tickers


##### Step Four: Download Adjusted Close Prices (yfinance)
def download_adj_close(
    tickers: List[str],
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    batch_size: int = 100,
) -> pd.DataFrame:

    print("\nStep Four: Downloading Adjusted Close prices...")

    if end is None:
        end = dt.date.today().isoformat()

    frames: List[pd.DataFrame] = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        print(f"  Batch {i//batch_size + 1}: {i+1}-{min(i+batch_size, len(tickers))} / {len(tickers)}")

        data = yf.download(
            tickers=batch,
            start=start,
            end=end,
            progress=False,
            auto_adjust=False,
            group_by="column",
            threads=True,
        )

        # Multi-ticker -> MultiIndex columns: data["Adj Close"] gives a DataFrame with columns=tickers
        if isinstance(data.columns, pd.MultiIndex):
            adj = data["Adj Close"].copy()
        else:
            # Single ticker -> regular columns; keep consistent output
            if "Adj Close" not in data.columns:
                raise ValueError("yfinance response missing 'Adj Close' column for single-ticker download.")
            adj = data[["Adj Close"]].copy()
            adj.columns = batch  # rename to the ticker symbol

        frames.append(adj)

    prices = pd.concat(frames, axis=1)
    prices.index = pd.to_datetime(prices.index)
    prices = prices.sort_index()

    # Ensure unique columns if yfinance repeats anything
    prices = prices.loc[:, ~prices.columns.duplicated()].copy()

    print("Step Four complete.\n")
    return prices


##### Step Five: Cache-First Loader
def load_or_download_prices(
    start: str = DEFAULT_START,
    end: Optional[str] = None,
    refresh_prices: bool = False,
    refresh_tickers: bool = False,
) -> pd.DataFrame:

    _ensure_data_dir()

    if RAW_PRICES_PATH.exists() and not refresh_prices:
        print(f"Step Five: Loading cached prices -> {RAW_PRICES_PATH}")
        return pd.read_parquet(RAW_PRICES_PATH)

    print("\nStep Three: Loading S&P 500 tickers...")
    tickers = get_sp500_tickers(refresh=refresh_tickers)
    print(f"Step Three complete. Tickers loaded: {len(tickers)}")

    prices = download_adj_close(tickers, start=start, end=end, batch_size=100)

    print(f"Step Five: Saving raw prices -> {RAW_PRICES_PATH}")
    print(f"  Price panel shape: {prices.shape} (rows=dates, cols=tickers)")
    prices.to_parquet(RAW_PRICES_PATH)

    print("Step Five complete.\n")
    return prices


################################################################################

##### Step Six: Execute
if __name__ == "__main__":
    print("\n-----------------------------------------------------------")
    print("Load Data Script Starting")

    prices = load_or_download_prices(
        start=DEFAULT_START,
        refresh_prices=False,
        refresh_tickers=False,
    )

    print(prices.head())
    print(prices.tail())

    print("Load Data Script Complete")
    print("-----------------------------------------------------------\n")