"""Prove the main tests on made-up data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

import main_tests as m
from explore_summary import times_in_100

m.REPEATS = 200


def fake(kind, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2014-01-01", periods=600)
    news, prices = [], [pd.DataFrame({"ticker": "SPY", "date": dates, "open": 100.0, "close": 101.0})]
    for ticker in ("AAA", "BBB", "GME"):
        move, noise = rng.normal(size=600), rng.normal(size=600)
        tone = {"news first": np.roll(move, -1), "price first": np.roll(move, 1),
                "same day": move, "nothing": noise}[kind] + 0.5 * noise
        # +1 because SPY gains exactly 1% every day
        prices.append(pd.DataFrame({"ticker": ticker, "date": dates, "open": 100.0, "close": 101 + move}))
        news.append(pd.DataFrame({"ticker": ticker, "trading_day": dates, "finbert": tone})[::2])
    return pd.concat(news), pd.concat(prices)


@pytest.mark.parametrize("kind, news_first, price_first", [
    ("news first", "link", "no clear link"),
    ("price first", "no clear link", "link"),
    ("same day", "no clear link", "no clear link"),
    ("nothing", "no clear link", "no clear link"),
])
def test_known_answers(kind, news_first, price_first):
    news, prices = fake(kind)
    result, _, _ = m.run(news, m.open_to_close(prices))
    assert m.verdict(result, "news first") == news_first
    assert m.verdict(result, "price first") == price_first


def test_alignment_by_hand():
    dates = pd.to_datetime(["2024-03-01", "2024-03-04", "2024-03-05"])  # Fri, Mon, Tue
    prices = pd.concat([
        pd.DataFrame({"ticker": "AAA", "date": dates, "open": 100.0, "close": [103.0, 100.0, 96.0]}),
        pd.DataFrame({"ticker": "SPY", "date": dates, "open": 100.0, "close": [101.0, 100.0, 99.0]})])
    news = pd.DataFrame({"ticker": "AAA", "trading_day": dates[[1, 1]], "finbert": [0.8, 0.2]})
    day = m.build_days(news, m.open_to_close(prices), "finbert")
    assert len(day) == 1  # days with no headlines are left out, not set to 0
    assert day.loc[0, "tone"] == pytest.approx(0.5)
    assert day.loc[0, "day_before"] == pytest.approx(2)   # Friday: 3% - 1%
    assert day.loc[0, "day_after"] == pytest.approx(-3)   # Tuesday: -4% - -1%


def test_times_in_100():
    up = np.array([1, 2, 3])
    assert times_in_100(up, up) == 100
    assert times_in_100(up, -up) == 0
    assert times_in_100(up, np.array([1, 3, 2])) == pytest.approx(200 / 3)
    assert times_in_100(up, np.array([1, 1, 1])) == 50
