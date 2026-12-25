"""The full study: overall findings, scorer check and method. Reads results/ only."""
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from chart import event_chart, load

TESTS = {"news first": "News first", "price first": "Price first"}
MEANING = {"news first": "today's news, next day's return",
           "price first": "yesterday's return, today's news"}
CHECKS = {"1. VADER": "VADER instead of FinBERT", "2. close to close": "Close-to-close returns",
          "3. no price-move headlines": "No headlines about price moves",
          "4a. 2014-2018": "2014 to 2018 only", "4b. 2019-2023": "2019 to 2023 only"}


def with_range(r):
    return f"{r.link:.3f} ({r.low:.3f} to {r.high:.3f})"


def answer():
    st.title("Does financial news move stock prices, or follow them?")
    st.markdown(
        "**In this study, news followed price moves slightly more than it came before them. "
        "The effect is very small, a second scoring method did not confirm it, and we cannot "
        "tell which came first within a single day.**"
    )
    st.caption("30 large US companies in 10 industries, 64,249 headlines, 2014 to 2023.")


def findings():
    found, care = st.columns(2, gap="medium")
    found.markdown(
        """
##### What we found
- **News first: no clear link.** Today's news said little about the next day's return.
- **Price first: a small link.** Take any two days with news for one company. The one that
  followed the better return also has the better news about 51 to 52 times in 100, on
  average. Pure chance would be 50.
- **Strong bad news partly disagrees.** Prices kept falling, compared with the market, after
  strong bad news. That is news coming before a price move, not after it.
"""
    )
    care.markdown(
        """
##### Read this with care
- **VADER does not confirm it.** With this second scorer, the price-first link is 0.010
  and could be chance.
- **Order within a day is unknown.** Headlines have dates but no reliable times.
- **Coming first is not causing.** One event can move both.
"""
    )


def main_tests():
    st.subheader("The two main tests")
    results = load("main_results")
    results["text"] = [with_range(r) for r in results.itertuples()]
    names = {t: f"{TESTS[t]}: {MEANING[t]}" for t in TESTS} | {"price first minus news first": "Difference"}
    table = results.pivot(index="test", columns="group", values="text").loc[list(names)]
    table.index = pd.Index(names.values(), name="Test")
    table.columns = ["All 30 companies", "Without GME"]
    table["Result"] = ["No clear link", "Small link", "Price first is stronger"]
    st.table(table)
    st.caption(
        "0 means no link and 1 a perfect match. Brackets show the range that fits the data; "
        "if it includes 0, chance could explain the result. GME is GameStop, the 2021 meme stock."
    )


def event_study():
    st.subheader("What prices did around strong news")
    for column, kind in zip(st.columns(2), ("good", "bad")):  # side by side, or stacked on a phone
        figure = event_chart([kind])
        column.pyplot(figure)
        plt.close(figure)
    st.caption(
        "Blue dots: all 30 companies, with a line for the 95% range. White diamonds: without GME. "
        "Grey band: what random dates usually give."
    )
    st.markdown(
        "Most of the move is on the news day itself. Prices had often risen before good news. "
        "**After strong bad news, falls continued:** 0.49% more over the next five days, or "
        "0.42% without GME. Random dates rarely showed falls that large, though without GME "
        "it was close."
    )


def extra_checks():
    st.subheader("The extra checks")
    st.markdown("The plan promised to report all of these, whatever they showed. They never change the main answer.")
    results = load("extra_results")
    results["text"] = [with_range(r) for r in results.itertuples()]
    table = results.pivot(index="check", columns=["test", "group"], values="text").loc[list(CHECKS)]
    table = table[[(test, group) for test in TESTS for group in ("all companies", "without GME")]]
    table.index = pd.Index(CHECKS.values(), name="Check")
    table.columns = [f"{name}, {group}" for name in TESTS.values() for group in ("all 30", "without GME")]
    st.table(table)
    close = results[(results["check"] == "2. close to close") & (results["test"] == "news first")].set_index("group")
    st.markdown(
        f"**One check does show a news-first link.** The main tests use the move from open to close. "
        f"Close-to-close returns also include the overnight move. With them, the news-first link is "
        f"{with_range(close.loc['all companies'])}, or {with_range(close.loc['without GME'])} without GME. "
        "Both ranges leave out 0, but both links are below 0.03, the size the plan calls "
        "\"too small to matter\"."
    )
    st.markdown(
        "Headlines published after the market closed could explain it: the price would react "
        "overnight, which counts as the next day's return. That is possible, not proven, because "
        "the headlines have no reliable times."
    )


def model_check():
    scores = load("model_comparison")
    scores = scores[scores["test"] == "Test B, my labels"].set_index("model")
    counts = load("model_confusion")
    st.markdown(
        "I labelled 150 headlines good, neutral or bad without seeing the model scores. "
        "These tables count how each model compared. No headlines are shown."
    )
    labels = ["good", "neutral", "bad"]
    for column, (model, name) in zip(st.columns(2, gap="medium"), {"finbert": "FinBERT", "vader": "VADER"}.items()):
        c = counts[counts["model"] == model].pivot(index="my_label", columns="model_said", values="headlines")
        c = c.loc[labels, labels]
        right, total = sum(c.loc[x, x] for x in labels), c.to_numpy().sum()
        table = c.astype(str)
        for x in labels:
            table.loc[x, x] = f"**{c.loc[x, x]} ✓**"
        table.index = pd.Index([f"{x.capitalize()} ({c.loc[x].sum()})" for x in labels], name="My label")
        table.columns = [f"Said {x}" for x in labels]
        column.markdown(f"##### {name}: {right} of {total} right")
        column.table(table)
        wrong = counts[(counts["model"] == model) & (counts["my_label"] != counts["model_said"])]
        worst = wrong.loc[wrong["headlines"].idxmax()]
        column.markdown(
            f"Biggest mix-up: it called {worst['headlines']} of my {c.loc[worst['my_label']].sum()} "
            f"{worst['my_label']} headlines {worst['model_said']}."
        )
    gap = scores.loc["finbert minus vader"]
    st.markdown(
        f"**FinBERT did better, so it became the main scorer.** Its balanced score was "
        f"{scores.loc['finbert', 'macro_f1']:.3f} against {scores.loc['vader', 'macro_f1']:.3f} for VADER, "
        f"where 1 is perfect. The lead of {gap['macro_f1']:.3f} has a range of {gap['low']:.3f} to "
        f"{gap['high']:.3f}. That includes 0, so on 150 headlines the lead could still be chance."
    )
    st.caption(
        "Read across: each row is one of my labels, and ✓ marks agreement. The balanced score "
        "(macro-F1) counts good, neutral and bad equally. One person made the labels, so they are "
        "a judgement, not a perfect answer."
    )


def method():
    st.markdown(
        """
1. **Collect.** Take FNSPID headlines that name one of 30 companies, chosen by headline
   coverage and never by returns.
2. **Match to a trading day.** A weekend or holiday headline moves to the next trading day.
3. **Score the tone.** FinBERT gives each headline -1 (bad) to +1 (good). Average them per
   company and day. Days with no headlines are left out, not counted as neutral.
4. **Measure the return.** Take the stock's move from open to close, minus the market's (SPY).
5. **Compare.** Set each day's tone beside the next day's return (news first) and the
   previous day's return (price first).
"""
    )
    st.markdown("##### A weekend headline, step by step")
    st.info("**Made-up example.** The company, headline and numbers below are not real.")
    st.table(pd.DataFrame(
        [["Friday", "Stock +1.5%, SPY +0.5%: return +1.0%", "Price first"],
         ["Saturday", "Headline: “Example Co wins a big order”. Tone +0.6", "Moves to Monday"],
         ["Monday", "First trading day after the headline. Tone +0.6 is counted here", "The news day"],
         ["Tuesday", "Stock +0.3%, SPY +0.5%: return -0.2%", "News first"]],
        columns=["Day", "What happens", "Used for"]).set_index("Day"))
    st.markdown(
        """
- **No future prices choose the day.** Saturday becomes Monday because the calendar says so.
  No price move is looked at.
- **Price first uses only the past.** It pairs Monday's tone with Friday's return, which was
  finished before the headline appeared.
- **News first looks ahead only to check.** It pairs Monday's tone with Tuesday's return,
  which starts after Monday has ended.
- **Monday's own move is in neither main test,** because we cannot tell whether it came before
  or after news from the same day.
"""
    )
    st.caption(
        "The event study is a look back, not a trading rule: it picks each company's strongest "
        "news days from the whole period. All rules are in TEST_PLAN.md."
    )


st.page_link("explorer.py", label="Back to the company explorer", icon="⬅️")
answer()
findings()
main_tests()
event_study()
extra_checks()

st.subheader("Look closer")
for tab, show in zip(st.tabs(["Model check", "Method"]), (model_check, method)):
    with tab:
        show()

st.divider()
st.caption(
    "Data: FNSPID (Dong, Fan and Peng, 2024), CC BY-NC 4.0, non-commercial use only. "
    "This page contains no raw headlines or prices. It is not investment advice."
)
