"""Main screen: pick a company and see how its news and price line up."""
import pandas as pd
import streamlit as st

from chart import compare_bars, event_bars, load, year_bars

ENOUGH = 20  # fewer events than this is too few to read; fixed before counting

ABOUT = {
    "ABBV": "Makes medicines, best known for the arthritis drug Humira.",
    "CCI": "Owns mobile phone towers and rents space on them to phone companies.",
    "CLF": "Mines iron ore in North America and, since 2020, makes steel.",
    "CMCSA": "Sells cable TV and internet, and owns NBCUniversal.",
    "CMG": "Runs a chain of Mexican-style fast food restaurants.",
    "COST": "Runs members-only warehouse stores.",
    "CRM": "Sells online software that helps businesses manage their customers.",
    "CSX": "Runs a freight railway in the eastern United States.",
    "CTL": "Phone and internet company, renamed Lumen Technologies in 2020.",
    "CVX": "One of the largest US oil and gas companies.",
    "D": "Supplies electricity and gas, mainly in Virginia and nearby states.",
    "DUK": "Supplies electricity and gas, mainly in the Carolinas, Florida and the Midwest.",
    "EOG": "Finds and produces oil and gas, mostly in the United States.",
    "FDX": "Delivers parcels and freight around the world.",
    "GE": "Industrial group known for jet engines, power equipment and medical scanners.",
    "GILD": "Makes medicines, best known for HIV and hepatitis C treatments.",
    "GME": "Sells video games in shops and online. It became the 2021 “meme stock”.",
    "GS": "Global investment bank.",
    "INTC": "Designs and makes computer chips.",
    "KO": "Sells soft drinks around the world.",
    "MOS": "Mines and makes phosphate and potash fertilisers.",
    "MRK": "Makes medicines and vaccines, including the cancer drug Keytruda.",
    "MS": "Global investment bank and wealth manager.",
    "MU": "Makes memory chips for computers and phones.",
    "NEE": "Supplies electricity in Florida and builds wind and solar farms.",
    "NEM": "One of the world's largest gold miners.",
    "OXY": "Produces oil, gas and chemicals.",
    "T": "Sells mobile phone and internet services across the United States.",
    "WAG": "Runs pharmacies. Now trades as Walgreens Boots Alliance (WBA).",
    "WFC": "One of the largest US banks.",
}
QUESTIONS = {"price first": "Does its news react to the price?",
             "news first": "Does its news predict the price?"}


def is_sign(row):
    """The study's rule: a sign only if the 95% range leaves out 0."""
    return row["low"] > 0 or row["high"] < 0


def answer(test, row):
    if not is_sign(row):
        return "**No clear sign.** We cannot tell this from luck, but a small link could still be there."
    better = "better" if row["link"] > 0 else "worse"
    if test == "price first":
        return f"**Slight sign.** After a better price day, its news tended to be {better}."
    return f"**Slight sign.** After better news, the next day's price move tended to be {better}."


def headline(own):
    reacts, predicts = own.loc["price first"], own.loc["news first"]
    if is_sign(reacts) and is_sign(predicts):
        if (reacts["link"] > 0) != (predicts["link"] > 0):
            return "Slight signs of both: better news tends to follow better price days, but come before worse ones."
        return "Slight signs of both: its news follows the price, and also comes before price moves."
    if is_sign(reacts):
        return "Its news shows a slight sign of reacting to the price, but no clear sign of predicting it."
    if is_sign(predicts):
        return "Its news shows a slight sign of predicting the price, but no clear sign of reacting to it."
    return "No clear sign that its news reacts to the price or predicts it."


def meaning(text):
    st.markdown(f"**What this means:** {text}")


def signed(value):
    """Two decimals, without a confusing '-0.00'."""
    return "0.00" if round(value, 2) == 0 else f"{value:+.2f}"


def event_meaning(parts):
    """One line: the news day, then only what stands out from random dates."""
    p = parts.set_index("part")
    out = (p["average"] > p["random_high"]) | (p["average"] < p["random_low"])
    day = p.loc["news day", "average"]
    text = f"the stock {'beat' if day > 0 else 'lagged'} the market by {abs(day):.1f}% on the news day, "
    text += "more than usual" if out["news day"] else "which is not unusual"
    around = [f"{'gained' if p.loc[k, 'average'] > 0 else 'lost'} {abs(p.loc[k, 'average']):.1f}% against it in the 5 days {k}"
              for k in ("before", "after") if out[k]]
    text += f", and {' and '.join(around)}." if around else ". The 5 days before and after were within the usual range."
    if (out & (p["without_biggest"].abs() < p["average"].abs() / 2)).any():
        text += " One event drives much of this."
    return text[0].upper() + text[1:]


def events(ticker):
    st.subheader("Around its strongest news")
    st.caption(
        "Average daily move minus the market's, from 5 trading days before to 5 after. "
        "Strong means the best or worst 10% of its days with at least 2 headlines. "
        "Grey band: the usual range on random dates."
    )
    days, totals = load("company_event_days"), load("company_event_totals")
    days, totals = days[days["ticker"] == ticker], totals[totals["ticker"] == ticker]
    limit = days[["average", "random_low", "random_high"]].abs().to_numpy().max() * 1.1
    for column, kind in zip(st.columns(2, gap="medium"), ("good", "bad")):
        d, parts = days[days["news"] == kind], totals[totals["news"] == kind]
        count = int(d["events"].iloc[0])
        with column:
            st.markdown(f"##### Strong {kind} news: {count} events")
            st.altair_chart(event_bars(d, limit, count >= ENOUGH), width="stretch")
            if count < ENOUGH:
                st.warning(f"Only {count} events. That is too few to read, so ignore the pattern.", icon="⚠️")
            else:
                meaning(event_meaning(parts))
    if ticker == "GME":
        st.caption("GME's scale is much wider than other companies' because of its extreme moves in 2020 and 2021.")


def years(ticker):
    st.subheader("Its news by year")
    d = load("company_years")
    d = d[d["ticker"] == ticker]
    st.markdown("##### Number of headlines")
    st.altair_chart(year_bars(d, "headlines"), width="stretch")
    peak = d.loc[d["headlines"].idxmax()]
    text = f"{int(peak['year'])} had the most headlines, {peak['headlines']:,} of {d['headlines'].sum():,}."
    empty = d.loc[d["headlines"] == 0, "year"].astype(str).tolist()
    if empty:
        listed = empty[0] if len(empty) == 1 else ", ".join(empty[:-1]) + " and " + empty[-1]
        text += f" Our data has none for {listed}, which is a gap in the data, not proof of no news."
    meaning(text)
    st.markdown("##### Average tone, from -1 (bad) to +1 (good)")
    st.altair_chart(year_bars(d, "tone"), width="stretch")
    tone = d.dropna(subset=["tone"])
    best, worst = tone.loc[tone["tone"].idxmax()], tone.loc[tone["tone"].idxmin()]
    good = int((tone["tone"] > 0).sum())
    if good == len(tone):
        text = "its news was more good than bad, on average, in every year shown."
    elif good == 0:
        text = "its news was never more good than bad, on average, in any year shown."
    else:
        text = f"its news was more good than bad, on average, in {good} of {len(tone)} years."
    text += (f" The best was {int(best['year'])} ({signed(best['tone'])}) and the weakest "
             f"{int(worst['year'])} ({signed(worst['tone'])}).")
    meaning(text[0].upper() + text[1:])
    if (d["headlines"].between(1, 19)).any():
        st.caption("Tone is left out for years with fewer than 20 headlines.")


def compare(ticker, name, industry, own, everyone):
    st.subheader("How it compares")
    st.caption(
        "Take any two days with news for one company. How often does the day with the better news "
        "also have the better price move beside it? 50 in 100 is pure chance."
    )
    sectors = load("explore_industries")
    sectors = sectors[sectors["industry"] == industry]
    texts, unusual = [], []
    for column, (test, side) in zip(st.columns(2, gap="medium"),
                                    {"price first": "the day before", "news first": "the day after"}.items()):
        group = everyone[everyone["test"] == test]
        sector = sectors[(sectors["test"] == test) & sectors["gme"]]["times_in_100"].iloc[0]
        average = group["times_in_100"].mean()
        times = own.loc[test, "times_in_100"]
        with column:
            st.markdown(f"##### Price move {side}")
            st.altair_chart(compare_bars(pd.DataFrame(
                {"name": [name, "Industry average", "All 30 average"], "times": [times, sector, average]})), width="stretch")
        texts.append(f"{times:.0f} for {side}, against {average:.0f} for all 30")
        if not own.loc[test, "low"] <= group["link"].mean() <= own.loc[test, "high"]:
            unusual.append(side)
    text = f"{name} scores " + ", and ".join(texts) + ". "
    text += f"The gap for {unusual[0]} is bigger than luck usually gives." if len(unusual) == 1 else (
        "Both gaps are bigger than luck usually gives." if unusual else "Both gaps are small enough to be luck.")
    meaning(text)
    members = everyone[everyone["industry"] == industry].drop_duplicates("ticker")
    note = f"{industry} here means " + ", ".join(members["name"]) + "."
    if "GME" in members["ticker"].tolist():
        less = sectors[~sectors["gme"]].set_index("test")["times_in_100"]
        note += (f" Without GME, the industry averages are {less['price first']:.0f} for the day before "
                 f"and {less['news first']:.0f} for the day after.")
    st.caption(note)


def numbers(ticker, own, everyone):
    with st.expander("Show the numbers"):
        st.table(pd.DataFrame({
            QUESTIONS[t]: [f"{own.loc[t, 'link']:.3f}", f"{own.loc[t, 'low']:.3f} to {own.loc[t, 'high']:.3f}",
                           f"{own.loc[t, 'times_in_100']:.1f}",
                           f"{everyone.loc[everyone['test'] == t, 'link'].mean():.3f}"] for t in QUESTIONS},
            index=pd.Index(["Link", "95% range", "Times in 100", "Average link, all 30"], name="Measure")))
        st.caption(
            f"Based on {own['days'].iloc[0]:,} days with news. Link: 0 means none and 1 a perfect match. "
            "It counts as a slight sign only if the range leaves out 0."
        )
        totals = load("company_event_totals")
        totals = totals[totals["ticker"] == ticker].sort_values("news", ascending=False, kind="stable")
        labels = {"before": "5 days before", "news day": "News day", "after": "5 days after"}
        st.table(pd.DataFrame({
            "Strong news": [f"{r.news.capitalize()} ({r.events} events)" for r in totals.itertuples()],
            "When": [labels[r.part] for r in totals.itertuples()],
            "Average move": [f"{r.average:+.1f}%" for r in totals.itertuples()],
            "Usual range": [f"{r.random_low:+.1f}% to {r.random_high:+.1f}%" for r in totals.itertuples()],
        }).set_index("Strong news"))
        st.caption("Moves are against the market. The usual range is where 95% of random-date averages fall.")


everyone = load("explore_companies")
everyone["name"] = everyone["company"].str.replace(r" \(.*\)", "", regex=True)
names = everyone.drop_duplicates("ticker").set_index("ticker")["name"].sort_index()

with st.container(border=True):
    st.markdown(
        "**Does news move prices, or follow them?** Across all 30 companies, news followed prices slightly "
        "more than it came before them. The effect is very small, and a second scoring method did not confirm it."
    )
    st.page_link("full_study.py", label="Read the full study", icon="➡️")

ticker = st.selectbox("Pick a company", names.index, format_func=lambda t: f"{t} · {names[t]}")
own = everyone[everyone["ticker"] == ticker].set_index("test")
industry = own["industry"].iloc[0]

st.title(names[ticker])
st.markdown(f"**{industry}** · {ABOUT[ticker]}")

st.markdown(f"#### {headline(own)}")
if any(is_sign(own.loc[test]) for test in QUESTIONS):
    for test, question in QUESTIONS.items():
        st.markdown(f"{question} {answer(test, own.loc[test])}")
else:
    st.markdown("We cannot tell either from luck, but small links could still be there.")
st.caption(
    "⚠️ Noisy and exploratory: one company has little data, so some show a slight sign purely by luck. "
    "“Better price day” means against the market. This shows order, not cause, and is not a forecast."
)

events(ticker)
years(ticker)
compare(ticker, names[ticker], industry, own, everyone)
numbers(ticker, own, everyone)

st.divider()
st.caption(
    "Data: FNSPID (Dong, Fan and Peng, 2024), CC BY-NC 4.0, non-commercial use only. 2014 to 2023. "
    "This page contains no raw headlines or prices. It is not investment advice."
)
