"""Collect the 30 companies' headlines from FNSPID. Run get_prices.py first.

FNSPID (Dong, Fan and Peng, 2024) is licensed CC BY-NC 4.0: non-commercial use
only. Headlines stay in data/ and are never committed. We read a copy that is
split into small blocks, so only the blocks for our tickers are downloaded.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from companies import COMPANIES

DATA = Path(__file__).parents[1] / "data"
COPY = "datasets/sabareesh88/FNSPID_nasdaq@7551d1738dd42480f8b7284e29b94ca361394f46/data/*.parquet"
COLUMNS = ["Date", "Article_title", "Stock_symbol"]
TICKERS = {t: ticker for ticker, (_, tickers, _) in COMPANIES.items() for t in tickers}


def read_file(path):
    """Read only the blocks whose ticker range could contain one of ours."""
    with HfFileSystem().open(path, block_size=2**20) as f:
        file = pq.ParquetFile(f)
        column = file.schema_arrow.names.index("Stock_symbol")
        blocks = []
        for i in range(file.metadata.num_row_groups):
            span = file.metadata.row_group(i).column(column).statistics
            if any(span.min <= t <= span.max for t in TICKERS):
                blocks.append(i)
        table = file.read_row_groups(blocks, columns=COLUMNS).to_pandas()
    return table[table["Stock_symbol"].isin(TICKERS)]


def names_company(titles, ticker):
    """The title must use the company's name, or its ticker in brackets."""
    _, tickers, words = COMPANIES[ticker]
    in_brackets = r"\((?:[A-Z]+: ?)?(?:" + "|".join(tickers) + r")\)"
    titles = titles.str.replace(r"[Pp]rice [Tt]arget", "", regex=True)
    return titles.str.contains(words + "|" + in_brackets, regex=True)


def main():
    with ThreadPoolExecutor(6) as pool:
        news = pd.concat(pool.map(read_file, sorted(HfFileSystem().glob(COPY))))
    news = news.dropna(subset=["Article_title"])
    news["ticker"] = news["Stock_symbol"].map(TICKERS)
    news["title"] = news["Article_title"].str.strip()
    news["date"] = pd.to_datetime(news["Date"].astype(str).str[:10])

    prices = pd.read_parquet(DATA / "prices.parquet")
    prices = prices[prices["date"].between("2014-01-02", "2023-12-19")]
    trading_days = pd.DatetimeIndex(sorted(prices.loc[prices["ticker"] == "SPY", "date"]))
    news = news[news["date"].between("2014-01-01", trading_days[-1])]
    # The same title on the same day counts once.
    news = news[~news.assign(key=news["title"].str.lower()).duplicated(["ticker", "date", "key"])]
    # Weekend and holiday headlines move to the next trading day.
    news["trading_day"] = trading_days[trading_days.searchsorted(news["date"])]

    keep = []
    for ticker, group in news.groupby("ticker"):
        priced = prices.loc[prices["ticker"] == ticker, "date"]
        keep.append(group[names_company(group["title"], ticker) & group["trading_day"].isin(priced)])
    news = pd.concat(keep)[["ticker", "date", "trading_day", "title"]]
    news.to_parquet(DATA / "fnspid_headlines.parquet", index=False)
    print(f"{len(news)} headlines, {news['ticker'].nunique()} companies")


if __name__ == "__main__":
    main()
