"""The event-study chart, drawn from saved results. Run this file to save the image."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).parent / "results"
BLUE, INK, GREY, LINE, BAND = "#257de0", "#191919", "#666666", "#c2c2c2", "#e7e7e7"


def event_chart():
    paths = pd.read_csv(RESULTS / "event_paths.csv")
    with plt.rc_context({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "font.size": 11}):
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True, layout="constrained")
        for ax, kind in zip(axes, ("good", "bad")):
            d = paths[(paths["news"] == kind) & (paths["group"] == "all companies")]
            no_gme = paths[(paths["news"] == kind) & (paths["group"] == "without GME")]
            ax.axhline(0, color=LINE, lw=1, zorder=1)
            ax.fill_between(d["day"], d["random low"], d["random high"], color=BAND, lw=0,
                            zorder=0, label="Range for random dates")
            ax.vlines(d["day"], d["low"], d["high"], color=BLUE, lw=2, zorder=2)
            ax.plot(d["day"], d["average %"], "o", ms=8, color=BLUE, mec="white", mew=1.2,
                    zorder=3, label="All 30 companies, with 95% range")
            ax.plot(no_gme["day"] + 0.28, no_gme["average %"], "D", ms=5, mfc="white", mec=INK,
                    mew=1.2, zorder=3, label="Without GME")
            day0 = d.loc[d["day"] == 0, "average %"].iloc[0]
            ax.annotate(f"{day0:+.2f}%".replace("-", "\u2212"), (0, day0), xytext=(-9, 0),
                        textcoords="offset points", ha="right", va="center", color=INK, weight="bold")
            ax.set_title(f"Strong {kind} news", loc="left", color=INK, fontsize=12, weight="bold")
            ax.set_xticks(range(-5, 6))
            ax.set_xlabel("Trading days from the news", color=GREY)
            ax.tick_params(colors=GREY, length=0)
            ax.spines[:].set_visible(False)
        axes[0].set_ylabel("Average daily return minus SPY (%)", color=GREY)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False, labelcolor=GREY)
    return fig


if __name__ == "__main__":
    event_chart().savefig(RESULTS / "event_study.png", dpi=160, facecolor="white")
