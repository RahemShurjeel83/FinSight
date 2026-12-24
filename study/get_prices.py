"""Take the 30 companies' and SPY's price files out of FNSPID's price archive.

FNSPID (Dong, Fan and Peng, 2024) is licensed CC BY-NC 4.0: non-commercial use
only. Prices stay in data/ and are never committed.
"""
import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import HfFileSystem

from companies import COMPANIES

DATA = Path(__file__).parents[1] / "data"
ARCHIVE = "datasets/Zihan1004/FNSPID/Stock_price/full_history.zip"
NEW_NAMES = {"WAG": "WBA"}  # Walgreens changed its ticker


def main():
    DATA.mkdir(exist_ok=True)
    tables = []
    with HfFileSystem().open(ARCHIVE, block_size=2**20) as f, zipfile.ZipFile(f) as z:
        files = {Path(n).stem.upper(): n for n in z.namelist()
                 if n.endswith(".csv") and "__MACOSX" not in n}
        for ticker in [*COMPANIES, "SPY"]:
            with z.open(files[NEW_NAMES.get(ticker, ticker)]) as file:
                tables.append(pd.read_csv(file, parse_dates=["date"]).assign(ticker=ticker))
    prices = pd.concat(tables)[["ticker", "date", "open", "high", "low", "close", "adj close"]]
    prices = prices[prices["date"].between("2013-12-01", "2023-12-31")]
    assert not prices.duplicated(["ticker", "date"]).any()
    prices.to_parquet(DATA / "prices.parquet", index=False)
    print(f"{prices['ticker'].nunique()} price files, {len(prices)} rows")


if __name__ == "__main__":
    main()
