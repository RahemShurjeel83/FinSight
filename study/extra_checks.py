"""The four extra checks in TEST_PLAN.md, section 6. They never change the answer."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from event_study import close_to_close
from main_tests import open_to_close, run, verdict

DATA = Path(__file__).parents[1] / "data"
RESULTS = Path(__file__).parents[1] / "results"
# Headlines that only report a price move, such as "Shares fall after results".
PRICE_MOVE = (r"(?i)\b(?:shares?|stocks?)\b.*\b(?:ris\w+|rose|fall\w*|fell|drop\w*|jump\w*|surg\w+|"
              r"slump\w*|plung\w+|soar\w*|sink\w*|gain\w*|slid\w*|tumbl\w+|rall\w+|climb\w*|"
              r"higher|lower|up|down)\b")


def check(job):
    name, news, returns, score = job
    result, _, days = run(news, returns, score)
    result.insert(0, "check", name)
    return result, len(days), {t: verdict(result, t) for t in ("news first", "price first")}


def main():
    news = pd.read_parquet(DATA / "scored_headlines.parquet")
    prices = pd.read_parquet(DATA / "prices.parquet")
    vader = SentimentIntensityAnalyzer()
    news["vader"] = [vader.polarity_scores(t)["compound"] for t in news["title"]]
    usual, moves = open_to_close(prices), news["title"].str.contains(PRICE_MOVE)
    early = news["trading_day"] < "2019-01-01"
    print(f"{moves.sum()} headlines ({moves.mean():.1%}) only describe a price move")
    jobs = [("1. VADER", news, usual, "vader"),
            ("2. close to close", news, close_to_close(prices), "finbert"),
            ("3. no price-move headlines", news[~moves], usual, "finbert"),
            ("4a. 2014-2018", news[early], usual, "finbert"),
            ("4b. 2019-2023", news[~early], usual, "finbert")]
    with ProcessPoolExecutor(3) as pool:
        done = list(pool.map(check, jobs))
    table = pd.concat([d[0] for d in done])
    table.to_csv(RESULTS / "extra_results.csv", index=False)
    print(table.round(3).to_string(index=False))
    for (name, *_), (_, days, answers) in zip(jobs, done):
        print(name, f"({days} company-days)", answers)


if __name__ == "__main__":
    main()
