"""Save each company's and industry's two test results for the Explore tab.

These are exploratory. They were added after the main results were known, and
single companies are noisy. They never change the main answer.
"""
import numpy as np
import pandas as pd

from companies import COMPANIES, INDUSTRIES
from main_tests import DATA, REPEATS, RESULTS, SEED, build_days, company_links, open_to_close, summary

LEVEL = 95


def main():
    news = pd.read_parquet(DATA / "scored_headlines.parquet")
    returns = open_to_close(pd.read_parquet(DATA / "prices.parquet"))
    days = build_days(news, returns, "finbert")
    months = sorted(days["month"].unique())
    rng = np.random.default_rng(SEED)  # the same redraws as the main tests
    draws = [rng.choice(months, len(months)) for _ in range(REPEATS)]
    count = days.groupby("ticker").size()
    industry_of = {t: name for name, tickers in INDUSTRIES.items() for t in tickers}

    companies, industries = [], []
    for test, column in (("news first", "day_after"), ("price first", "day_before")):
        links = company_links(days, column, draws)
        for ticker in COMPANIES:
            companies.append([test, ticker, COMPANIES[ticker][0], industry_of[ticker],
                              count[ticker], *summary(links[ticker], LEVEL)])
        for name, tickers in INDUSTRIES.items():
            for gme in (True, False):
                use = [t for t in tickers if gme or t != "GME"]
                industries.append([test, name, gme, len(use), count[use].sum(),
                                   *summary(links[use].mean(axis=1), LEVEL)])
    ends = ["days", "link", "low", "high"]
    pd.DataFrame(companies, columns=["test", "ticker", "company", "industry", *ends]).to_csv(
        RESULTS / "explore_companies.csv", index=False)
    pd.DataFrame(industries, columns=["test", "industry", "gme", "companies", *ends]).to_csv(
        RESULTS / "explore_industries.csv", index=False)


if __name__ == "__main__":
    main()
