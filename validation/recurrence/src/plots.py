"""Regenerate the additional supplement figures using the tabulated evidence."""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

root = Path(__file__).resolve().parents[1]
R = root / "results"
F = root / "supplement/figures" if (root / "supplement").is_dir() else root / "figures"
F.mkdir(exist_ok=True)
ink, teal, orange, grey, gold = "#142F41", "#06687A", "#AC4D21", "#556876", "#AA7623"
mpl.rcParams.update(
    {
        "font.size": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlesize": 10.4,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.labelcolor": ink,
        "text.color": ink,
        "legend.frameon": False,
        "axes.edgecolor": "#98ADB5",
        "svg.hashsalt": "EC061",
        "svg.fonttype": "path",
        "axes.axisbelow": True,
    }
)


def save(fig, name):
    for ax in fig.axes:
        ax.grid(axis="y", lw=0.6, c="#D5E1E6")
        ax.tick_params(length=3)
    fig.savefig(F / (name + ".svg"), metadata={"Date": None})
    fig.savefig(F / (name + ".png"), dpi=230)
    plt.close(fig)


def source():
    a = pd.read_csv(R / "dominica.csv")
    m = pd.read_csv(R / "sz2_points.csv").query(
        'model=="A_E" and source==2011 and dy_px==0'
    )
    t = pd.read_csv(root / "data/figure19.csv").query('curve=="Area"')
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.47))
    fig.subplots_adjust(left=0.095, right=0.98, top=0.87, bottom=0.29, wspace=0.28)
    for ax, kind, ref, title in zip(
        axes, ["sz2", "area"], [m, t], ["(a)  SZ2 alone", "(b)  All area sources"]
    ):
        ax.set_title(title, loc="left")
        ax.loglog(a.pga_g, a[kind + "_2011"], color=teal, lw=2, label="2011 table")
        ax.loglog(
            a.pga_g,
            a[kind + "_2010"],
            color=orange,
            ls="--",
            lw=1.65,
            label="2010 coefficients",
        )
        ax.plot(
            ref.pga_g,
            ref.read_rate,
            marker="o",
            ls="",
            ms=4.3,
            c=ink,
            mfc="white",
            mew=1.1,
            label="Figure 19a readings",
        )
        ax.set(xlabel="PGA (g)", xlim=(0.009, 0.57))
        ax.set_xticks(
            [0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
            ["0.01", "0.02", "0.05", "0.1", "0.2", "0.5"],
        )
        ax.xaxis.set_minor_locator(NullLocator())
    axes[0].set(
        xlim=(0.0095, 0.071), ylim=(0.004, 0.22), ylabel="Annual exceedance rate"
    )
    axes[0].set_xticks(
        [0.01, 0.02, 0.03, 0.04, 0.06], ["0.01", "0.02", "0.03", "0.04", "0.06"]
    )
    axes[1].set_ylim(0.0005, 2)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3)
    save(fig, "05_sz2")


def counts():
    a = pd.read_csv(R / "post_counts.csv").query(
        'end_exclusive=="2026-12-22" and window=="margins"'
    )
    data = a[a.measure == "preferred_MD16.26"]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.28))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.28, wspace=0.21)
    for j, ax in enumerate(axes):
        part = data.iloc[2 * j : 2 * j + 2]
        ax.set_title(
            ["(a)  Lower thresholds", "(b)  Larger earthquakes"][j], loc="left"
        )
        for n, (label, v, col) in enumerate(
            [
                ("Published", part.published, teal),
                ("Class edge", part.edge, orange),
                ("Preferred, converted", part.retained, ink),
                (
                    "Multiple estimates",
                    a[a.measure == "Lai"].retained.iloc[j * 2 : j * 2 + 2],
                    grey,
                ),
            ]
        ):
            bars = ax.bar(
                np.arange(2) + (n - 1.5) * 0.21, v, width=0.182, color=col, label=label
            )
            ax.bar_label(bars, fmt="%.0f", padding=2, fontsize=8.7)
        ax.set_xticks([0, 1], [r"$M_w\geq$ " + f"{v:.1f}" for v in part.threshold])
        ax.set_ylim(0, [450, 60][j])
    axes[0].set_ylabel("Number of earthquakes")
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        columnspacing=1,
        handlelength=1.3,
        fontsize=9.1,
    )
    save(fig, "06_counts")


def effects():
    e = pd.read_csv(R / "effects.csv").query('product=="UHS" and return_period==2475')
    fig, axs = plt.subplots(2, 3, figsize=(8.6, 5.12), sharex=True, sharey=True)
    fig.subplots_adjust(
        left=0.08, right=0.99, top=0.9, bottom=0.19, hspace=0.3, wspace=0.13
    )
    for j, site in enumerate([0, 3, 6]):
        for i, mod in enumerate(["A_E", "B_E"]):
            ax = axs[i, j]
            data = e[(e.site == site) & (e.model == mod)].sort_values("period")
            ax.set_title(
                f"{mod}   ·   " + ["Dominica", "Barbados", "Port of Spain"][j],
                loc="left",
                fontsize=9.5,
            )
            ax.axhline(0, lw=0.8, c=ink)
            for name, label, col, ls in [
                ("edge", "Class edge", orange, "--"),
                ("k760", "Kanno at 760m/s", teal, "-."),
                ("both", "Both changes", ink, "-"),
            ]:
                ax.plot(
                    np.sqrt(data.period),
                    data[name + "_change_pct"],
                    color=col,
                    ls=ls,
                    lw=1.7,
                    label=label,
                )
            ax.set_xticks(np.sqrt([0, 0.2, 1, 2, 3]), ["PGA", "0.2", "1", "2", "3"])
            ax.set_xlim(-0.05, 1.78)
            if not j:
                ax.set_ylabel("UHS change (%)")
            if i:
                ax.set_xlabel("Period (s)")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    save(fig, "07_effects")


if __name__ == "__main__":
    source()
    counts()
    if (R / "effects.csv").exists():
        effects()
