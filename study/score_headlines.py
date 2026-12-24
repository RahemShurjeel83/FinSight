"""Score every headline with FinBERT: chance of good minus chance of bad."""
from pathlib import Path

import pandas as pd
from transformers import pipeline

DATA = Path(__file__).parents[1] / "data"


def main():
    news = pd.read_parquet(DATA / "fnspid_headlines.parquet")
    titles = sorted(news["title"].unique(), key=len)  # similar lengths run faster together
    model = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
    results = model(titles, batch_size=64, truncation=True, max_length=512)
    scores = {}
    for title, result in zip(titles, results):
        chance = {r["label"].lower(): r["score"] for r in result}
        scores[title] = chance["positive"] - chance["negative"]
    news["finbert"] = news["title"].map(scores)
    assert news["finbert"].notna().all()
    news.to_parquet(DATA / "scored_headlines.parquet", index=False)
    print(f"{len(news)} headlines scored, {len(titles)} different titles")


if __name__ == "__main__":
    main()
