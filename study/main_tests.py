"""The two main tests, exactly as fixed in TEST_PLAN.md, section 4."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

DATA = Path(__file__).parents[1] / "data"
RESULTS = Path(__file__).parents[1] / "results"
REPEATS = 2000
SEED = 2026
TOO_SMALL = 0.03


def open_to_close(prices):
    """Each stock's % move from open to close, minus SPY's on the same day.

    Example: the stock gains 3%, SPY gains 1%, so the result is +2%.
    """
    move = 100 * (prices["close"] / prices["open"] - 1)
    table = prices.assign(move=move).pivot(index="date", columns="ticker", values="move")
    table = table[table["SPY"].notna()]  # keep real trading days only
    return table.drop(columns="SPY").sub(table["SPY"], axis=0)


def build_days(news, returns, score):
    """One row per company and headline day: tone, and the returns either side.

    Days with no headlines are left out. They are not counted as neutral.
    """
    tone = news.groupby(["ticker", "trading_day"])[score].mean().rename("tone").reset_index()
    for name, shift in (("day_before", 1), ("day_after", -1)):
        moved = returns.shift(shift).rename_axis("trading_day").reset_index()
        moved = moved.melt("trading_day", var_name="ticker", value_name=name)
        tone = tone.merge(moved, on=["ticker", "trading_day"], how="left", validate="one_to_one")
    tone["month"] = tone["trading_day"].dt.to_period("M").astype(str)
    return tone


def rank_correlation(x, y):
    """+1: the two orders agree. 0: no link. -1: they are opposite."""
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]


def company_links(days, column, draws):
    """Rank correlation per company: first on the real data, then on each redraw."""
    links = {}
    for ticker, d in days.dropna(subset=[column]).groupby("ticker"):
        x, y = d["tone"].to_numpy(), d[column].to_numpy()
        rows = {m: np.flatnonzero(d["month"].to_numpy() == m) for m in d["month"].unique()}
        values = [rank_correlation(x, y)]
        for months in draws:
            i = np.concatenate([rows[m] for m in months if m in rows])
            values.append(rank_correlation(x[i], y[i]))
        links[ticker] = values
    return pd.DataFrame(links)


def summary(values, level):
    """The real answer (first value) and the range from the redraws."""
    edge = (100 - level) / 2
    low, high = np.percentile(values.iloc[1:], [edge, 100 - edge])
    return values.iloc[0], low, high


def run(news, returns, score="finbert"):
    days = build_days(news, returns, score)
    months = sorted(days["month"].unique())
    rng = np.random.default_rng(SEED)
    # All companies share the same redrawn months, because they move together.
    draws = [rng.choice(months, len(months)) for _ in range(REPEATS)]
    news_first = company_links(days, "day_after", draws)
    price_first = company_links(days, "day_before", draws)

    rows = []
    groups = {"all companies": list(news_first), "without GME": [t for t in news_first if t != "GME"]}
    for group, tickers in groups.items():
        a, b = news_first[tickers].mean(axis=1), price_first[tickers].mean(axis=1)
        for test, values, level in (("news first", a, 97.5), ("price first", b, 97.5),
                                    ("price first minus news first", b - a, 95)):
            rows.append([test, group, len(tickers), level, *summary(values, level)])
    result = pd.DataFrame(rows, columns=["test", "group", "companies", "range %", "link", "low", "high"])
    each = pd.DataFrame({"news_first": news_first.iloc[0], "price_first": price_first.iloc[0],
                         "days": days.groupby("ticker").size()})
    return result, each, days


def verdict(result, test):
    """A link must exclude 0 both with and without GME."""
    r = result[result["test"] == test]
    counts = (r["low"] > 0) | (r["high"] < 0)
    if counts.any() and not counts.all():
        return "depends on GME"
    if not counts.any():
        return "no clear link"
    if (r["link"].abs() < TOO_SMALL).any():
        return "too small to matter"
    return "link" if (r["link"] > 0).all() else "reversal"


def main():
    news = pd.read_parquet(DATA / "scored_headlines.parquet")
    prices = pd.read_parquet(DATA / "prices.parquet")
    result, each, days = run(news, open_to_close(prices))
    result.to_csv(RESULTS / "main_results.csv", index=False)
    each.to_csv(RESULTS / "main_by_company.csv")
    print(f"{len(days)} company-days; with a next day {days['day_after'].notna().sum()}, "
          f"with a day before {days['day_before'].notna().sum()}")
    print(result.round(4).to_string(index=False))
    for test in ("news first", "price first"):
        print(f"{test}: {verdict(result, test)}")
    print(each.round(3).to_string())


if __name__ == "__main__":
    main()
