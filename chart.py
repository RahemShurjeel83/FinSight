"""The charts, drawn from saved results. Run this file to save the README image."""
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"
PAGE, INK, GREY, LINE, BAND, BLUE = "#191919", "#efefef", "#9c9c9c", "#6a6a6a", "#353535", "#338ced"


def load(name):
    """Read one saved summary. Nothing here downloads or calculates anything."""
    return pd.read_csv(RESULTS / f"{name}.csv")


def event_chart(kinds=("good", "bad")):
    """Average daily returns around strong news days, one panel per kind of news."""
    paths = load("event_paths")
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


def finish(chart, height):
    return chart.properties(height=height).configure_view(strokeWidth=0).configure(background=PAGE)


def axis(**more):
    return alt.Axis(**({"title": None, "labelColor": GREY, "labelFontSize": 12, "domain": False,
                        "ticks": False, "gridColor": "#303030"} | more))


def zero_line(field, along):
    line = alt.Chart(pd.DataFrame({field: [0]})).mark_rule(color=INK, strokeWidth=1.2)
    return line.encode(**{along: f"{field}:Q"})


def event_bars(days, limit, enough):
    """One company's average move on each day around strong news, against random dates."""
    x = alt.X("day:Q", scale=alt.Scale(domain=[-5.6, 5.6], nice=False),
              axis=axis(values=list(range(-5, 6)), format="+d", grid=False,
                        labelExpr="datum.value == 0 ? 'News' : format(datum.value, '+d')", labelOverlap=False))
    scale = alt.Scale(domain=[-limit, limit], nice=False)
    y = alt.Y("average:Q", scale=scale, axis=axis(tickCount=5, labelExpr="datum.value == 0 ? '0%' : format(datum.value, '+') + '%'"))
    tip = [alt.Tooltip("day:Q", title="Day"), alt.Tooltip("average:Q", title="Average move %", format="+.2f")]
    base = alt.Chart(days)
    band = base.mark_area(color="#3d3d3d", opacity=1).encode(
        x=x, y=alt.Y("random_low:Q", scale=scale), y2="random_high:Q")
    bars = base.mark_bar(size=14, color=BLUE if enough else "#6a6a6a").encode(x=x, y=y, tooltip=tip)
    return finish(band + bars + zero_line("average", "y"), 230)


def year_bars(years, column):
    """Headlines, or average tone, for each year. The two never share an axis."""
    x = alt.X("year:O", axis=axis(labelAngle=0, labelFontSize=11, labelOverlap=False, grid=False))
    top = years[column].abs().max()
    low = 0 if column == "headlines" else min(years[column].min() * 1.35, 0)
    high = max(years[column].max() * 1.25, 0 if low < 0 else top * 0.1)
    y = alt.Y(f"{column}:Q", scale=alt.Scale(domain=[low, high], nice=False), axis=axis(tickCount=4))
    shown = years.dropna(subset=[column]).assign(
        text=lambda d: [f"{v:,.0f}" if column == "headlines" else "0.00" if round(v, 2) == 0 else f"{v:+.2f}" for v in d[column]])
    tip = [alt.Tooltip("year:O", title="Year"), alt.Tooltip("text:N", title=column.capitalize())]
    every = alt.Scale(domain=years["year"].tolist())
    bars = alt.Chart(shown).mark_bar(size=18, color=BLUE).encode(x=x.scale(every), y=y, tooltip=tip)
    ends = shown[shown[column].isin([shown[column].max()] + ([shown[column].min()] if column == "tone" else []))]
    style = {"color": INK, "fontWeight": "bold", "fontSize": 12}
    up = alt.Chart(ends[ends[column] >= 0]).mark_text(dy=-8, **style).encode(x=x.scale(every), y=y, text="text:N")
    down = alt.Chart(ends[ends[column] < 0]).mark_text(dy=9, **style).encode(x=x.scale(every), y=y, text="text:N")
    return finish(bars + zero_line(column, "y") + up + down, 170 if column == "headlines" else 150)


def compare_bars(rows):
    """The company, its industry and all 30: times in 100 above or below pure chance."""
    d = rows.assign(gap=rows["times"] - 50, text=[f"{t:.0f} in 100" for t in rows["times"]])
    names = d["name"].tolist()
    first = alt.datum.name == names[0]
    x = alt.X("gap:Q", scale=alt.Scale(domain=[-4, 7], nice=False), axis=axis(
        values=[-2, 0, 2, 4], labelExpr="datum.value == 0 ? 'chance' : format(datum.value, '+d')"))
    y = alt.Y("name:N", sort=names, axis=axis(
        labelLimit=140, labelFlush=False, grid=False,
        labelColor=alt.condition(f"datum.value == {names[0]!r}", alt.value(INK), alt.value(GREY)),
        labelFontWeight=alt.condition(f"datum.value == {names[0]!r}", alt.value("bold"), alt.value("normal"))))
    bars = alt.Chart(d).mark_bar(size=20, cornerRadiusEnd=3).encode(
        x=x, y=y, color=alt.condition(first, alt.value(BLUE), alt.value("#6a6a6a")),
        tooltip=[alt.Tooltip("name:N", title="Who"), alt.Tooltip("text:N", title="Times")])
    words = alt.Chart(d.assign(at=d["gap"].clip(lower=0))).mark_text(
        align="left", dx=6, color=INK, fontSize=12).encode(x=alt.X("at:Q"), y=y, text="text:N")
    return finish(bars + zero_line("gap", "x") + words, 130)


if __name__ == "__main__":
    event_chart().savefig(RESULTS / "event_study.png", dpi=160, facecolor=PAGE)
