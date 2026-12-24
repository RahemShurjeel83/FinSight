"""The charts, drawn from saved results. Run this file to save the README image."""
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"
PAGE, INK, GREY, LINE, BAND, BLUE = "#191919", "#efefef", "#9c9c9c", "#6a6a6a", "#353535", "#338ced"


def event_chart(kinds=("good", "bad")):
    """Average daily returns around strong news days, one panel per kind of news."""
    paths = pd.read_csv(RESULTS / "event_paths.csv")
    style = {"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, len(kinds), figsize=(4.6 * len(kinds), 4), sharey=True,
                                 squeeze=False, layout="constrained", facecolor=PAGE)
        for ax, kind in zip(axes[0], kinds):
            d = paths[(paths["news"] == kind) & (paths["group"] == "all companies")]
            no_gme = paths[(paths["news"] == kind) & (paths["group"] == "without GME")]
            ax.set_facecolor(PAGE)
            ax.axhline(0, color=LINE, lw=1, zorder=1)
            ax.fill_between(d["day"], d["random low"], d["random high"], color=BAND, lw=0, zorder=0)
            ax.vlines(d["day"], d["low"], d["high"], color=BLUE, lw=2, zorder=2)
            ax.plot(d["day"], d["average %"], "o", ms=8, color=BLUE, mec=PAGE, mew=1.2, zorder=3)
            ax.plot(no_gme["day"] + 0.28, no_gme["average %"], "D", ms=5, mfc=PAGE, mec=INK, mew=1.2, zorder=3)
            day0 = d.loc[d["day"] == 0, "average %"].iloc[0]
            ax.annotate(f"{day0:+.2f}%".replace("-", "\u2212"), (0, day0), xytext=(-9, 0),
                        textcoords="offset points", ha="right", va="center", color=INK, weight="bold")
            ax.set_title(f"Strong {kind} news", loc="left", color=INK, fontsize=12, weight="bold")
            ax.set_xticks(range(-5, 6))
            ax.set_ylim(paths["low"].min() - 0.1, paths["high"].max() + 0.1)  # same scale for both
            ax.set_xlabel("Trading days from the news", color=GREY)
            ax.tick_params(colors=GREY, length=0)
            ax.spines[:].set_visible(False)
        axes[0][0].set_ylabel("Average daily return minus SPY (%)", color=GREY)
    return fig


def place_chart(companies, chosen, average):
    """Every company as a thin mark, with the chosen one (or its industry) in blue."""
    low, high = -0.15, 0.20
    x = alt.X("link:Q", scale=alt.Scale(domain=[low, high]),
              axis=alt.Axis(title=None, values=[-0.1, 0, 0.1, 0.2], format=".1f", grid=False,
                            labelColor=GREY, domainColor=LINE, tickColor=LINE))
    picked = companies["ticker"].isin(chosen["tickers"])
    tip = [alt.Tooltip("company:N", title="Company"), alt.Tooltip("link:Q", title="Link", format="+.3f")]
    rule = alt.Chart(pd.DataFrame({"link": [0.0]})).mark_rule(color=LINE).encode(x=x)
    mean = alt.Chart(pd.DataFrame({"link": [average]})).mark_rule(
        color=INK, strokeDash=[5, 4], strokeWidth=1.5).encode(x=x)
    others = alt.Chart(companies[~picked]).mark_tick(thickness=2, size=22, color="#7a7a7a").encode(x=x, tooltip=tip)
    mine = alt.Chart(companies[picked]).mark_tick(thickness=4, size=30, color=BLUE).encode(x=x, tooltip=tip)
    point = pd.DataFrame([{k: chosen[k] for k in ("company", "link", "low", "high")}])
    span = alt.Chart(point).mark_rule(color=BLUE, strokeWidth=2, yOffset=24).encode(x=alt.X("low:Q"), x2="high:Q")
    dot = alt.Chart(point).mark_circle(color=BLUE, size=130, opacity=1, yOffset=24).encode(x=x, tooltip=tip)
    return (rule + mean + others + mine + span + dot).properties(height=105).configure_view(
        strokeWidth=0).configure(background=PAGE)


if __name__ == "__main__":
    event_chart().savefig(RESULTS / "event_study.png", dpi=160, facecolor=PAGE)
