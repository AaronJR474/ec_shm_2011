"""Rebuild the Port of Spain example from the mapped intervals and Fig. 6.15.

Run from the repository root with python -m validation.port_of_spain.
No official TL or site classification is inferred for the city.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullFormatter

from tools.asce705_de import design_spectrum

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures" / "12_port_of_spain"
OUT = HERE / "results"


def select(name):
    data = pd.read_csv(HERE / "evidence" / name)
    return data.query("site == 6 and return_period == 2475").sort_values("period")


def main():
    """Keep map classes separate from spectral readings at the same location."""
    m = select("map_classes.csv")
    published = select("spectra_hybrid.csv")
    direct = (
        pd.read_csv(OUT / "B_E.csv").query("site == 6 and return_period == 2475").sort_values("period")
    )
    assert m.valid_interval.all() and m.period.tolist() == [0, 0.2, 1]
    np.testing.assert_allclose(m.class_mid_g, (m.class_low_g + m.class_high_g) / 2)
    _, ss, s1 = m.class_mid_g
    periods = np.unique(np.r_[np.linspace(0, 3, 1501), 0.2, 1.0])
    rows, curves = [], {}
    for k in "ABD":
        s = design_spectrum(ss, s1, k, periods, tl=3.0)
        curves[k] = s
        rows.append(
            {
                "site": 6,
                "site_class": k,
                "ss": ss,
                "s1": s1,
                "fa": s.fa,
                "fv": s.fv,
                "sms": s.sms,
                "sm1": s.sm1,
                "sds": s.sds,
                "sd1": s.sd1,
                "t0": s.t0,
                "ts": s.ts,
                "at_zero": s.design_g[0],
                "at_02": s.design_g[periods == 0.2][0],
                "at_1": s.design_g[periods == 1][0],
            }
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "port_of_spain_asce705.csv", index=False)
    print(table.round(6).to_string(index=False))
    navy, teal, rust, gray = "#152f47", "#007d79", "#b54c1a", "#557287"
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "text.color": navy,
            "axes.labelcolor": navy,
            "axes.edgecolor": "#688090",
            "xtick.color": navy,
            "ytick.color": navy,
            "svg.fonttype": "path",
        }
    )
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.1, 4.35), layout="constrained")
    for ax, title in zip(
        (a, b), ("(a)   Study spectrum and map readings", "(b)   Design spectra from the same map")
    ):
        ax.set_title(title, loc="left", fontsize=11.6, fontweight="bold", pad=10, color=navy)
        ax.set_xlabel("Oscillator period (s)")
        ax.set_xlim(-0.026, np.sqrt(3) + 0.015)
        ticks = [0, 0.1, 0.2, 0.5, 1, 2, 3]
        ax.set_xticks(np.sqrt(ticks), [f"{t:g}" for t in ticks])
        ax.set_yscale("log")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(0.06, 2.35)
        ticks = [0.08, 0.1, 0.2, 0.3, 0.5, 0.8, 1, 1.5, 2]
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.grid(alpha=0.22)
        ax.set_axisbelow(True)
        ax.set_ylabel("Acceleration (g)")
    t = np.sqrt(periods)
    a.plot(
        np.sqrt(published.period),
        published.trace_g,
        "o-",
        color=navy,
        ms=3.3,
        lw=1.8,
        label="Lai et al. (2011), Fig. 6.15",
    )
    a.plot(
        np.sqrt(direct.period),
        direct.B_E_rate_g,
        color="#7b5195",
        lw=1.85,
        ls="-.",
        label="B_E mean-rate UHS",
    )
    a.plot(t, curves["B"].mce_g, "--", color=teal, lw=2, label="Class B MCE spectrum")
    a.errorbar(
        np.sqrt(m.period),
        m.class_mid_g,
        yerr=[m.class_mid_g - m.class_low_g, m.class_high_g - m.class_mid_g],
        color=rust,
        capsize=4,
        marker="D",
        ms=5,
        lw=1.5,
        ls="none",
        label="Map midpoints and intervals",
        zorder=6,
        clip_on=False,
    )
    a.annotate("PGA", (0.005, 0.576), (0.11, 0.4), color=rust, fontsize=9.5)
    for k, color, ls, name in [
        ("A", gray, "-", "Class A   ·   hard rock"),
        ("D", rust, "-", "Class D   ·   stiff soil"),
        ("B", navy, "--", "Class B   ·   unity factors"),
    ]:
        b.plot(t, curves[k].design_g, ls, color=color, lw=2.2 if k != "B" else 1.6, label=name)
        v = rows["ABD".index(k)]["at_1"]
        b.scatter(1, v, color=color, s=17, zorder=6)
        b.annotate(
            f"{v:.3f}g",
            (1, v),
            xytext=(9, 6) if k == "D" else (-6, -14 if k == "A" else -5),
            ha="left" if k == "D" else "right",
            textcoords="offset points",
            fontsize=9.5,
            color=color,
            bbox={"facecolor": "white", "pad": 0.6, "edgecolor": "none", "alpha": 0.95},
        )
    for ax in (a, b):
        ax.legend(loc="lower left", fontsize=9.25, frameon=True, edgecolor="none", facecolor="white")
    fig.savefig(FIG.with_suffix(".svg"))
    fig.savefig(FIG.with_suffix(".png"), dpi=230)
    plt.close(fig)


if __name__ == "__main__":
    main()
