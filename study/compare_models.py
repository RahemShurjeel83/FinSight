"""Compare VADER and FinBERT with human labels (TEST_PLAN.md, section 3).

Test A: validation tweets from zeroshot/twitter-financial-news-sentiment.
Test B: 150 study headlines labelled by hand, with model scores hidden.
The model with the higher macro-F1 on Test B becomes the main scorer.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import pipeline
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = Path(__file__).parents[1] / "data"
RESULTS = Path(__file__).parents[1] / "results"
LABELS = ["good", "neutral", "bad"]
TWEETS = ("https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment/"
          "resolve/ccbe24de388e287beb92dd393a335c376b350ac3/sent_valid.csv")


def vader_labels(texts):
    model = SentimentIntensityAnalyzer()
    scores = [model.polarity_scores(t)["compound"] for t in texts]
    return ["good" if s > 0.05 else "bad" if s < -0.05 else "neutral" for s in scores]


def finbert_labels(texts):
    model = pipeline("text-classification", model="ProsusAI/finbert")
    names = {"positive": "good", "negative": "bad", "neutral": "neutral"}
    results = model(list(texts), batch_size=32, truncation=True, max_length=512)
    return [names[r["label"].lower()] for r in results]


def f1(truth, guess, label):
    """Balance of 'how many did it find' and 'how often was it right'.

    Example: it finds 8 of 10 bad headlines, and 8 of its 16 'bad' answers are
    right. F1 = 2 * 8 / (10 + 16) = 0.62.
    """
    truth, guess = np.asarray(truth) == label, np.asarray(guess) == label
    total = truth.sum() + guess.sum()
    return 2 * (truth & guess).sum() / total if total else 0.0


def macro_f1(truth, guess):
    return float(np.mean([f1(truth, guess, label) for label in LABELS]))


def ranges(table, repeats=2000):
    """95% ranges: redraw the rows at random many times and score again."""
    rng = np.random.default_rng(2026)
    truth, v, f = (table[c].to_numpy() for c in ("truth", "vader", "finbert"))
    results = []
    for _ in range(repeats):
        i = rng.integers(0, len(table), len(table))
        a, b = macro_f1(truth[i], v[i]), macro_f1(truth[i], f[i])
        results.append((a, b, b - a))
    return np.percentile(results, [2.5, 97.5], axis=0).T


def report(name, table):
    """Print the comparison and return its summary rows."""
    rows = []
    print(f"\n{name}: {len(table)} texts, {table['truth'].value_counts()[LABELS].to_dict()}")
    v, f, gap = ranges(table)
    for model, r in (("vader", v), ("finbert", f)):
        rows.append([name, len(table), model, macro_f1(table["truth"], table[model]), *r,
                     (table[model] == table["truth"]).mean()])
        print(f"  {model:8} macro-F1 {macro_f1(table['truth'], table[model]):.3f} "
              f"({r[0]:.3f} to {r[1]:.3f})  correct {(table[model] == table['truth']).mean():.1%}  "
              + "  ".join(f"{x} {f1(table['truth'], table[model], x):.2f}" for x in LABELS))
    correct = (table["finbert"] == table["truth"]).mean() - (table["vader"] == table["truth"]).mean()
    rows.append([name, len(table), "finbert minus vader", rows[1][3] - rows[0][3], *gap, correct])
    print(f"  FinBERT minus VADER: {macro_f1(table['truth'], table['finbert']) - macro_f1(table['truth'], table['vader']):+.3f} "
          f"({gap[0]:+.3f} to {gap[1]:+.3f})")
    for model in ("vader", "finbert"):
        print(pd.crosstab(table["truth"], table[model]).reindex(index=LABELS, columns=LABELS, fill_value=0))
    return rows


def main():
    sample = pd.read_csv(DATA / "label_sample.csv")
    mine = sample.merge(pd.read_csv(RESULTS / "my_labels.csv"), on="id", validate="one_to_one")
    assert len(mine) == 150 and mine["label"].isin(LABELS).all(), "labels are incomplete"
    mine = mine.rename(columns={"title": "text", "label": "truth"})

    tweets = pd.read_csv(TWEETS)
    tweets["truth"] = tweets["label"].map({0: "bad", 1: "good", 2: "neutral"})
    assert tweets["truth"].notna().all() and tweets["text"].notna().all()

    rows = []
    for name, file, table in (("Test B, my labels", "scored_mine.csv", mine),
                              ("Test A, tweets", "scored_tweets.csv", tweets)):
        table["vader"] = vader_labels(table["text"])
        table["finbert"] = finbert_labels(table["text"])
        table.to_csv(DATA / file, index=False)
        rows += report(name, table)
    pd.DataFrame(rows, columns=["test", "texts", "model", "macro_f1", "low", "high", "correct"]).to_csv(
        RESULTS / "model_comparison.csv", index=False)

    # Counts only: how often each label was called good, neutral or bad.
    counts = [[model, truth, guess, ((mine["truth"] == truth) & (mine[model] == guess)).sum()]
              for model in ("vader", "finbert") for truth in LABELS for guess in LABELS]
    pd.DataFrame(counts, columns=["model", "my_label", "model_said", "headlines"]).to_csv(
        RESULTS / "model_confusion.csv", index=False)


if __name__ == "__main__":
    main()
