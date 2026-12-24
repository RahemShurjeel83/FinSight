"""Prove the event study on made-up data where the right answer is known."""
import numpy as np
import pandas as pd
import pytest

import event_study as e
from company_summary import company_events, yearly

e.REPEATS, e.RANDOM_SETS = 300, 200


def fake(shift):
    """Good news every 40 days. The stock gains 2% `shift` days from the news."""
    rng = np.random.default_rng(3)
    dates = pd.bdate_range("2016-01-04", periods=1000)
    returns, news = {}, []
    for ticker in ("AAA", "BBB", "GME"):
        good, bad = np.arange(20, 960, 40), np.arange(40, 960, 40)
        move = rng.normal(0, 0.3, 1000)
        move[good + shift] += 2
        returns[ticker] = move
        tone = np.zeros(1000)
        tone[good], tone[bad] = 0.9, -0.9
        days = np.repeat(np.sort(np.concatenate([good, bad, np.arange(3, 960, 5)])), 2)
        news.append(pd.DataFrame({"ticker": ticker, "trading_day": dates[days], "finbert": tone[days]}))
    return pd.concat(news), pd.DataFrame(returns, index=dates)


@pytest.mark.parametrize("shift, part", [(-2, "before"), (0, "news day"), (3, "after")])
def test_finds_the_move_in_the_right_place(shift, part):
    _, total, _, _ = e.run(*fake(shift))
    good = total[(total["group"] == "all companies") & (total["news"] == "good")].set_index("part")
    assert good.loc[part, "average %"] == pytest.approx(2, abs=0.25)
    assert good.loc[part, "average %"] > good.loc[part, "random high"]
    assert (good.drop(part)["average %"].abs() < 0.3).all()


def test_no_overlaps_and_two_headlines_needed():
    news, returns = fake(0)
    events = e.strong_days(news, returns)
    assert (events.groupby("ticker")["at"].diff().dropna() > 10).all()
    assert e.strong_days(news.drop_duplicates(["ticker", "trading_day"]), returns).empty


def test_false_trading_day_is_removed():
    dates = pd.to_datetime(["2018-12-04", "2018-12-05", "2018-12-06"])
    aaa = pd.DataFrame({"ticker": "AAA", "date": dates, "adj close": [100, np.nan, 110]})
    spy = pd.DataFrame({"ticker": "SPY", "date": dates[[0, 2]], "adj close": [100, 100]})
    moves = e.close_to_close(pd.concat([aaa, spy]))["AAA"]
    assert len(moves) == 2 and moves["2018-12-06"] == pytest.approx(10)


def test_bad_joins_are_dropped():
    dates = pd.bdate_range("2020-06-25", "2020-07-10")
    prices = pd.concat([pd.DataFrame({"ticker": t, "date": dates, "adj close": range(100, 100 + len(dates))})
                        for t in ("AAA", "SPY")])
    moves = e.close_to_close(prices)["AAA"]
    assert np.isnan(moves["2020-07-06"]) and moves["2020-07-07"] == pytest.approx(0)


def test_company_events_finds_each_companys_own_move():
    news, returns = fake(0)
    _, parts = company_events(news, returns)
    good = parts[(parts["news"] == "good") & (parts["part"] == "news day")]
    assert len(good) == 3 and good["average"].tolist() == pytest.approx([2, 2, 2], abs=0.3)
    assert (good["average"] > good["random_high"]).all()


def test_yearly_counts_and_hides_thin_years():
    dates = pd.to_datetime(["2015-03-02"] * 20 + ["2016-03-01"] * 5)
    news = pd.DataFrame({"ticker": "KO", "trading_day": dates, "finbert": [1.0, 0.0] * 10 + [1.0] * 5})
    table = yearly(news).set_index(["ticker", "year"])
    assert table.loc[("KO", 2015)].tolist() == [20, 0.5]
    assert table.loc[("KO", 2016), "headlines"] == 5 and np.isnan(table.loc[("KO", 2016), "tone"])
    assert table.loc[("KO", 2017), "headlines"] == 0
