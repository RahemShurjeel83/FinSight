"""Event study, as fixed in TEST_PLAN.md, section 5.

What did prices do from 5 days before to 5 days after strong news days?
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).parents[1] / "data"
RESULTS = Path(__file__).parents[1] / "results"
DAYS = np.arange(-5, 6)
GAP = 10          # skip a day this close to one already used
REPEATS = 2000    # month redraws, for the ranges
RANDOM_SETS = 1000
SEED = 2026
# FNSPID's price files are badly joined here, so returns into these days are dropped.
JOINS = pd.to_datetime(["2015-01-02", "2020-04-02", "2020-07-06"])
PARTS = {"before": DAYS < 0, "news day": DAYS == 0, "after": DAYS > 0}


def close_to_close(prices):
    """% move from the last close to this close, dividends included, minus SPY's."""
    close = prices.pivot(index="date", columns="ticker", values="adj close")
    close = close[close["SPY"].notna()]  # keep real trading days only
    move = 100 * (close / close.shift(1) - 1)
    move.loc[move.index.isin(JOINS)] = np.nan
    return move.drop(columns="SPY").sub(move["SPY"], axis=0)


def windows(returns):
    """For each company, a table of day -5 to +5 around every date. Gaps stay NaN."""
    return {t: pd.concat([returns[t].shift(-k) for k in DAYS], axis=1).to_numpy() for t in returns}


def strong_days(news, returns, score="finbert"):
    """The best and worst 10% of days with 2 or more headlines, with no overlaps."""
    position = {d: i for i, d in enumerate(returns.index)}
    daily = news.groupby(["ticker", "trading_day"])[score].agg(["mean", "size"]).reset_index()
    daily = daily[daily["size"] >= 2]
    events = []
    for ticker, d in daily.groupby("ticker"):
        n = int(len(d) * 0.10)
        worst = d.sort_values(["mean", "size", "trading_day"], ascending=[True, False, True]).head(n)
        best = d.sort_values(["mean", "size", "trading_day"], ascending=[False, False, True]).head(n)
        picked = pd.concat([best.assign(kind="good"), worst.assign(kind="bad")])
        last = -GAP - 1
        for r in picked.sort_values("trading_day").itertuples():
            at = position[r.trading_day]
            if at - last > GAP:
                events.append([ticker, r.trading_day, at, r.kind])
                last = at
    return pd.DataFrame(events, columns=["ticker", "date", "at", "kind"])


def totals(paths):
    """Add up the daily moves before, on and after the news day."""
    return np.array([paths[..., part].sum(axis=-1) for part in PARTS.values()])


def month_range(paths, months, rng):
    """95% range for the average path and totals, from redrawing whole months."""
    codes, names = pd.factorize(months)
    sums = np.zeros((len(names), len(DAYS)))
    np.add.at(sums, codes, paths)
    counts = np.bincount(codes)
    redrawn = []
    for _ in range(REPEATS):
        m = rng.integers(0, len(names), len(names))
        redrawn.append(sums[m].sum(axis=0) / counts[m].sum())
    redrawn = np.array(redrawn)
    return (np.percentile(redrawn, [2.5, 97.5], axis=0),
            np.percentile(totals(redrawn), [2.5, 97.5], axis=1))


def random_paths(events, table, dates, rng):
    """The average path for the same number of random dates, per company and year."""
    total = np.zeros((RANDOM_SETS, len(DAYS)))
    years = dates.year.to_numpy()
    for (ticker, year), group in events.groupby(["ticker", events["date"].dt.year]):
        usable = table[ticker][(years == year) & ~np.isnan(table[ticker]).any(axis=1)]
        for s in range(RANDOM_SETS):
            total[s] += usable[rng.choice(len(usable), len(group), replace=False)].sum(axis=0)
    return total / len(events)


def run(news, returns, score="finbert"):
    table = windows(returns)
    events = strong_days(news, returns, score)
    paths = np.array([table[e.ticker][e.at] for e in events.itertuples()])
    whole = ~np.isnan(paths).any(axis=1)
    dropped = int((~whole).sum())
    events, paths = events[whole].reset_index(drop=True), paths[whole]
    path_rows, total_rows = [], []
    for group in ("all companies", "without GME"):
        for kind in ("good", "bad"):
            use = ((events["kind"] == kind) & ((group == "all companies") | (events["ticker"] != "GME"))).to_numpy()
            rng = np.random.default_rng(SEED)
            mean = paths[use].mean(axis=0)
            path_range, total_range = month_range(paths[use], events.loc[use, "date"].dt.to_period("M"), rng)
            chance = random_paths(events[use], table, returns.index, rng)
            chance_path = np.percentile(chance, [2.5, 97.5], axis=0)
            chance_total = np.percentile(totals(chance), [2.5, 97.5], axis=1)
            for i, day in enumerate(DAYS):
                path_rows.append([group, kind, day, mean[i], *path_range[:, i], *chance_path[:, i]])
            for i, part in enumerate(PARTS):
                total_rows.append([group, kind, use.sum(), part, totals(mean)[i],
                                   *total_range[:, i], *chance_total[:, i]])
    ends = ["average %", "low", "high", "random low", "random high"]
    return (pd.DataFrame(path_rows, columns=["group", "news", "day", *ends]),
            pd.DataFrame(total_rows, columns=["group", "news", "events", "part", *ends]), events, dropped)


def main():
    news = pd.read_parquet(DATA / "scored_headlines.parquet")
    returns = close_to_close(pd.read_parquet(DATA / "prices.parquet"))
    path, total, events, dropped = run(news, returns)
    path.to_csv(RESULTS / "event_paths.csv", index=False)
    total.to_csv(RESULTS / "event_totals.csv", index=False)
    events.to_csv(DATA / "events.csv", index=False)
    print(f"{len(events)} events, {dropped} dropped because prices were missing or badly joined")
    print(total.round(3).to_string(index=False))
    print(path[path["group"] == "all companies"].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
