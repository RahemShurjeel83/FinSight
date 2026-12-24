"""One-page report. It only reads the saved summaries in results/."""
import pandas as pd
import streamlit as st

from chart import RESULTS, event_chart

st.set_page_config(page_title="FinSight", page_icon="📰")

st.title("Does financial news move stock prices, or follow them?")
st.markdown(
    "**In this study, news followed price moves slightly more than it came before them. "
    "The effect is very small, a second scoring method did not confirm it, and we cannot "
    "tell which came first within a single day.**"
)
st.caption("30 large US companies in 10 industries, 64,249 headlines, 2014 to 2023.")

st.subheader("What prices did around strong news")
st.pyplot(event_chart())
st.markdown(
    "Most of the move is on the news day itself. Prices had often risen before good news. "
    "**After strong bad news, falls continued:** 0.49% more over the next five days, or "
    "0.42% without GameStop (GME). Random dates rarely showed falls that large, though "
    "without GME it was close."
)

st.subheader("The two main tests")
results = pd.read_csv(RESULTS / "main_results.csv")
names = {
    "news first": "News first: today's news, next day's return",
    "price first": "Price first: yesterday's return, today's news",
    "price first minus news first": "Difference",
}
results["text"] = [f"{r.link:.3f} ({r.low:.3f} to {r.high:.3f})" for r in results.itertuples()]
table = results.pivot(index="test", columns="group", values="text").loc[list(names)]
table.index = pd.Index(names.values(), name="Test")
table.columns = ["All 30 companies", "Without GME"]
table["Result"] = ["No clear link", "Small link", "Price first is stronger"]
st.table(table)
st.caption(
    "0 means no link and 1 a perfect match. Brackets show the range that fits the data; "
    "if it includes 0, chance could explain the result."
)

st.subheader("Read this with care")
st.markdown(
    """
- **The effect is small.** Take any two days with news for one company. The one that
  followed the better return also has the better news about 51 to 52 times in 100, on
  average. Pure chance would be 50.
- **One result partly disagrees.** Prices kept falling, compared with the market, after
  strong bad news. That is news coming before a price move, not after it.
- **VADER does not confirm it.** The main scorer was FinBERT, which matched hand labels
  better. With VADER, the price-first link is 0.010 and could be chance.
- **Order within a day is unknown.** The headlines have dates but no reliable times.
- **Coming first is not causing.** One event can move both the price and the news.
"""
)

st.divider()
st.caption(
    "Data: FNSPID (Dong, Fan and Peng, 2024), CC BY-NC 4.0, non-commercial use only. "
    "This page contains no headlines or prices. It is not investment advice."
)
