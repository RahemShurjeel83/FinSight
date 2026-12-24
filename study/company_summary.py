"""Save each company's event study and yearly headline summary for the explorer.

Exploratory, like explore_summary.py. Only averages and counts are saved.
"""
import numpy as np
import pandas as pd

from companies import COMPANIES
from event_study import DATA, DAYS, PARTS, RESULTS, SEED, close_to_close, random_paths, strong_days, totals, windows


def company_events(news, returns):
    """Average daily move around each company's strong news days, as in the main event study.

    'without biggest' leaves out the single most extreme event, to show whether
    one event drives the average.
    """
    table = windows(returns)
    events = strong_days(news, returns)
    paths = np.array([table[e.ticker][e.at] for e in events.itertuples()])
    whole = ~np.isnan(paths).any(axis=1)
    events, paths = events[whole].reset_index(drop=True), paths[whole]
    daily, parts = [], []
    for (ticker, kind), group in events.groupby(["ticker", "kind"]):
        own = paths[group.index]
        chance = random_paths(group, table, returns.index, np.random.default_rng(SEED))
        low, high = np.percentile(chance, [2.5, 97.5], axis=0)
        for i, day in enumerate(DAYS):
            daily.append([ticker, kind, len(own), day, own[:, i].mean(), low[i], high[i]])
        low, high = np.percentile(totals(chance), [2.5, 97.5], axis=1)
        for i, part in enumerate(PARTS):
            each = totals(own)[i]
            rest = np.delete(each, np.abs(each).argmax())
            parts.append([ticker, kind, len(own), part, each.mean(), low[i], high[i], rest.mean()])
    start, ends = ["ticker", "news", "events"], ["average", "random_low", "random_high"]
    return (pd.DataFrame(daily, columns=[*start, "day", *ends]),
            pd.DataFrame(parts, columns=[*start, "part", *ends, "without_biggest"]))


def yearly(news):
    """Headlines and their average tone, per company and year. Missing years count 0."""
    table = news.groupby(["ticker", news["trading_day"].dt.year.rename("year")])["finbert"].agg(["size", "mean"])
    every = pd.MultiIndex.from_product([list(COMPANIES), range(2014, 2024)], names=["ticker", "year"])
    table = table.reindex(every).rename(columns={"size": "headlines", "mean": "tone"})
    table["headlines"] = table["headlines"].fillna(0).astype(int)
    table["tone"] = table["tone"].where(table["headlines"] >= 20)  # too few to average
    return table.reset_index()


def main():
    news = pd.read_parquet(DATA / "scored_headlines.parquet")
    returns = close_to_close(pd.read_parquet(DATA / "prices.parquet"))
    daily, parts = company_events(news, returns)
    daily.round(4).to_csv(RESULTS / "company_event_days.csv", index=False)
    parts.round(4).to_csv(RESULTS / "company_event_totals.csv", index=False)
    yearly(news).round(4).to_csv(RESULTS / "company_years.csv", index=False)


if __name__ == "__main__":
    main()
