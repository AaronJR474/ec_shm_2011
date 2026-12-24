"""Build figures from the archived numerical results. No web tiles or external files."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, ticker
from matplotlib import patheffects as pe
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ec_psha_2011/data"
RESULTS = ROOT / "validation/results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
INK = "#132f42"
MUTED = "#486377"
A, B = "#2363a1", "#cb4e20"
CM = {"V": "#d89218", "I": "#247ba0", "S": "#7855a5", "CN": "#168568", "CS": "#bc5048"}
LAND, SEA = "#d8e0dc", "#f8fbfb"
GRID = "#dce4e9"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": "#a8bec9",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "axes.labelpad": 7,
        "savefig.facecolor": "white",
    }
)


def read(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def save(f, name):
    f.savefig(FIG / (name + ".png"), dpi=190, bbox_inches="tight", pad_inches=0.16)
    plt.close(f)


def header(f, title, sub, left=0.055):
    f.text(left, 0.98, title, fontsize=17, weight="bold", va="top")
    f.text(left, 0.925, sub, fontsize=10.5, color=MUTED, va="top")


def polygons(name):
    for f in json.loads((DATA / name).read_text())["features"]:
        g = f["geometry"]
        for p in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
            yield f["properties"], np.array(p[0])


def base(ax, extent, xticks, yticks):
    ax.set_facecolor(SEA)
    for _, poly in polygons("basemap/coastline.geojson"):
        ax.fill(*poly.T, facecolor=LAND, edgecolor="#67838b", lw=0.65, zorder=1)
    ax.set_xticks(xticks)
    ax.set_yticks(yticks)
    ax.set_xlim(*extent[:2])
    ax.set_ylim(*extent[2:])
    ax.set_aspect(1 / np.cos(np.radians(np.mean(extent[2:]))))
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda a, p: f"{abs(a):g}°W"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda a, p: f"{a:g}°N"))
    ax.tick_params(labelsize=9)
    ax.grid(color=GRID, linewidth=0.6)
    for sp in ax.spines.values():
        sp.set_visible(True)


def zones():
    f, axes = plt.subplots(1, 2, figsize=(11.8, 8.6))
    f.subplots_adjust(top=0.81, bottom=0.127, left=0.058, right=0.984, wspace=0.14)
    header(
        f,
        "Model A  |  Eastern Caribbean source zones",
        "The area-source calculation uses 15 zones. SZ9, SZ10 and SZ15 appear on both maps and enter the sum once.",
    )
    labels = {
        1: (-62.24, 16.69),
        2: (-60.95, 17.75),
        3: (-59.32, 12.97),
        4: (-61.84, 16.82),
        5: (-60.96, 13.14),
        6: (-66.15, 19.83),
        7: (-66.23, 18.20),
        8: (-66.16, 18.78),
        9: (-63.55, 19.56),
        10: (-59.86, 10.69),
        11: (-62.52, 11.09),
        12: (-61.48, 10.50),
        13: (-62.9, 10.52),
        14: (-65.54, 10.55),
        15: (-62.67, 8.83),
    }
    src = read("zones").set_index("zone")
    for i, (ax, title, keys) in enumerate(
        zip(
            axes,
            ["Shallow and all-depth zones", "Deep and all-depth zones"],
            [[1, 2, 3, 6, 7, 9, 10, 12, 13, 14, 15], [4, 5, 8, 9, 10, 11, 15]],
        )
    ):
        base(ax, [-68.95, -57.25, 7.0, 21.05], np.arange(-68, -57, 2), np.arange(8, 21, 2))
        ax.set_title(title, loc="left", pad=11, fontsize=12)
        for props, ring in polygons("source_zones/source_zones.geojson"):
            n = props["zone"]
            if n not in keys:
                continue
            col = CM[src.at[n, "gmpe_set"]]
            ax.fill(*ring.T, facecolor=colors.to_rgba(col, 0.17), edgecolor=col, lw=1.4, zorder=2)
            ax.text(
                *labels[n],
                str(n),
                color=INK,
                fontsize=11,
                va="center",
                ha="center",
                weight="bold",
                zorder=4,
                path_effects=[pe.withStroke(linewidth=3.3, foreground="white")],
            )
        ax.text(-66.3, 14.1, "Caribbean Sea", fontsize=10, color=MUTED, ha="center", style="italic")
        ax.text(-66.82, 8.72, "Venezuela", fontsize=9, color=MUTED, ha="center")
        if i:
            for x, y, txt, dx, dy in [
                (-61.35, 15.42, "Dominica", 1.85, 0.3),
                (-59.57, 13.12, "Barbados", 0.5, 0.35),
                (-61.45, 10.37, "Trinidad", -2.75, -0.75),
                (-61.67, 12.1, "Grenada", -3.40, 0.48),
            ]:
                ax.annotate(
                    txt,
                    (x, y),
                    (x + dx, y + dy),
                    fontsize=9,
                    color=INK,
                    arrowprops={"arrowstyle": "-", "lw": 0.7, "color": MUTED},
                    path_effects=[pe.withStroke(linewidth=2.1, foreground="white")],
                )
    handles = [
        Patch(facecolor=colors.to_rgba(CM[k], 0.23), edgecolor=CM[k], label=lab)
        for k, lab in zip(
            CM,
            [
                "Volcanic arc",
                "Interface",
                "Intraslab",
                "Crustal GMMs · normal",
                "Crustal GMMs · strike-slip",
            ],
        )
    ]
    f.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.52, 0.045),
        fontsize=9.6,
        columnspacing=1.3,
    )
    f.text(
        0.055,
        0.018,
        "Numbers identify zones. Colours indicate GMM sets. Outlines digitised from Lai et al. (2011), Figs 4.14–4.15.",
        fontsize=8.9,
        color=MUTED,
    )
    save(f, "02_source_zones")


def catalogue():
    df = pd.read_csv(DATA / "catalogue/ec_catalogue_1530_2009.csv").sort_values("mw")
    f, ax = plt.subplots(figsize=(8.9, 9.3))
    f.subplots_adjust(left=0.08, right=0.81, bottom=0.07, top=0.855)
    header(
        f,
        "Eastern Caribbean earthquake catalogue",
        "1,204 events from 1530 to 2009 with moment magnitude of at least 4.5",
        0.078,
    )
    base(ax, [-68.95, -55.5, 6.85, 22.8], np.arange(-68, -55, 2), np.arange(8, 23, 2))

    def size(m):
        return 7 * 2.65 ** (m - 4.5)

    pts = ax.scatter(
        df.lon,
        df.lat,
        s=size(df.mw),
        c=df.dep,
        cmap="magma_r",
        vmin=0,
        vmax=260,
        alpha=0.86,
        lw=0.44,
        edgecolors=INK,
        zorder=3,
    )
    cb = f.colorbar(pts, cax=f.add_axes([0.835, 0.478, 0.018, 0.35]), ticks=[0, 50, 100, 150, 200, 260])
    cb.ax.set_title("Depth\n(km)", fontsize=10, pad=10)
    cb.ax.invert_yaxis()
    handles = [
        ax.scatter([], [], s=size(m), facecolor="#e8eef1", edgecolor=INK, lw=0.75, label=f"{m:g}")
        for m in [4.5, 5.5, 6.5, 7.5, 8.0]
    ]
    ax.legend(
        handles=handles,
        bbox_to_anchor=(1.006, 0.43),
        loc="upper left",
        title="Magnitude\n($M_w$)",
        labelspacing=1.2,
        fontsize=9,
    )
    for x, y, txt in [
        (-66.6, 17.55, "Puerto Rico"),
        (-59.78, 16.40, "Guadeloupe"),
        (-59.27, 12.95, "Barbados"),
        (-60.7, 9.72, "Trinidad"),
        (-66.7, 8.0, "Venezuela"),
    ]:
        ax.text(
            x,
            y,
            txt,
            fontsize=9,
            ha="center",
            zorder=5,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")],
        )
    f.text(
        0.078,
        0.015,
        "Lai et al. (2011), Appendix A. Depths of 0km are shown as listed. Symbol area increases with moment magnitude.",
        fontsize=8.7,
        color=MUTED,
    )
    save(f, "03_catalogue")


SITES = {0: "Dominica", 3: "Barbados", 6: "Port of Spain, Trinidad"}
COL = {"A": "#235a9f", "A_E": "#009282", "B": "#9b3e18", "B_E": "#8642a0"}
ALTS = ["A", "A_E", "B", "B_E"]


def acceleration_axis(ax, include_475=False):
    """Use identical acceleration limits across sites, with a lower tick for the 475-year curves."""
    ax.set_yscale("log")
    ax.set_ylim(0.035 if include_475 else 0.079, 2.32)
    ticks = ([0.05] if include_475 else []) + [0.1, 0.2, 0.5, 1, 2]
    ax.set_yticks(ticks, [f"{y:g}" for y in ticks])
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(color=GRID, lw=0.65)


def spectrum_axis(ax, include_475):
    ticks = [0, 0.2, 0.5, 1, 2, 3]
    ax.set_xticks(np.sqrt(ticks), ["PGA", "0.2", "0.5", "1", "2", "3"])
    ax.set_xlim(-0.04, np.sqrt(3) + 0.03)
    acceleration_axis(ax, include_475)
    ax.tick_params(labelsize=10)


def plot_uhs(area_only):
    data = read("comparisons")
    n = 1 if area_only else 2
    f, axes = plt.subplots(n, 3, figsize=(11.6, 3 * n + 1), sharey=True, squeeze=False)
    f.subplots_adjust(
        top=1 - 0.69 / (3 * n + 1),
        bottom=0.67 / (3 * n + 1),
        left=0.068,
        right=0.99,
        wspace=0.10,
        hspace=0.32,
    )
    for i, name in enumerate(["A"] if area_only else ["A", "B"]):
        for j, (site, label) in enumerate(SITES.items()):
            ax = axes[i, j]
            spectrum_axis(ax, area_only)
            if i == 0:
                ax.set_title(label, loc="left", fontsize=12, pad=8)
            if j == 0:
                ax.set_ylabel(
                    "Acceleration (g)" if area_only else ("Area (g)" if i == 0 else "Hybrid (g)")
                )
            if i < n - 1:
                ax.tick_params(labelbottom=False)
            for rp in [475, 2475] if area_only else [2475]:
                d = data[(data.site == site) & (data.return_period == rp)]
                x = np.sqrt(d.period)
                color = COL[name] if rp == 2475 else "#6c839f"
                ax.plot(
                    x, d[name + "_g"], color=color, lw=2.2, label=f"A, {rp:,}yr" if area_only else name
                )
                if not area_only:
                    ax.plot(
                        x, d[name + "_E_g"], color=COL[name + "_E"], lw=2.2, ls="--", label=name + "_E"
                    )
                ax.plot(
                    x,
                    d["early_g" if i == 0 else "trace_g"],
                    marker="o",
                    mec=INK,
                    mfc="white",
                    mew=1.15,
                    ms=4.4,
                    ls="none",
                    label=("2010 area UHS" if i == 0 else "2011 hybrid spectrum")
                    if rp == 2475
                    else "_",
                )
    f.text(0.53, 0.025, "Oscillator period (s)", ha="center", fontsize=11)
    handles = []
    for ax in axes[:, 0]:
        handles += ax.get_legend_handles_labels()[0]
    f.legend(
        handles=handles,
        loc="upper center",
        ncol=len(handles),
        bbox_to_anchor=(0.51, 1.02),
        fontsize=11,
        columnspacing=1.5,
        handlelength=2.45,
    )
    save(f, "01_model_A" if area_only else "05_validation_2475")


def diagnostics():
    q = read("dominica_pga")
    f, axes = plt.subplots(1, 2, figsize=(11.4, 3.6))
    f.subplots_adjust(top=0.86, bottom=0.2, left=0.09, right=0.98, wspace=0.31)
    ax, bx = axes
    for name in ["A", "A_E"]:
        sel = q[(q.curve == "SZ1") & (q.model == name)]
        ax.loglog(
            sel.pga_g,
            sel.pred_rate,
            lw=2.1,
            ls="-" if name == "A" else "--",
            color=COL[name],
            label=name,
        )
    ax.scatter(
        sel.pga_g, sel.read_rate, facecolor="white", edgecolor=INK, s=30, label="Fig. 19a", zorder=5
    )
    ax.set_xlabel("PGA (g)")
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_ylabel("Annual exceedance rate")
    ax.set_title("Dominica  /  SZ1 contribution", loc="left")
    ax.legend(loc="lower left", fontsize=10)
    ax.grid(color=GRID)
    d = read("depth_check").query("site==3")
    y = np.arange(4)[::-1].astype(float)
    for key, shift, col, lab in [
        ("nearest_mae_km", 0.16, COL["B"], "Nearest"),
        ("regional_mae_km", -0.16, COL["B_E"], "Regional IDW"),
    ]:
        bx.barh(y + shift, d[key], height=0.29, color=col, label=lab)
        for pos, val in zip(y + shift, d[key]):
            bx.text(val + 0.55, pos, f"{val:.1f}", va="center", fontsize=9, color=col)
    bx.set_yticks(y, d.gmm + " • " + d.subset, fontsize=9)
    bx.set_title("Barbados  /  withheld event depths", loc="left")
    bx.set_xlim(0, 44)
    bx.set_xlabel("Mean absolute error (km)")
    bx.grid(axis="x", color=GRID)
    bx.legend(loc="upper right", fontsize=9)
    save(f, "04_source_checks")


def get_cube(name, site, rate):
    path = RESULTS / "deaggregation" / f"{name}_site{site}{'_rate' if rate else ''}.npz"
    with np.load(path) as q:
        return dict(q)


def deagg(rate):
    fig, axes = plt.subplots(4, 3, figsize=(11.6, 10.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.091, right=0.985, bottom=0.137, top=0.91, wspace=0.075, hspace=0.146)
    palette = colors.LinearSegmentedColormap.from_list(
        "rate_share",
        ["#f6fafb", "#b2dcdc", "#4cb2ab", "#177088", "#163967", "#763466", "#c14627", "#ffb42b"],
    )
    for i, name in enumerate(ALTS):
        for j, (site, title) in enumerate(SITES.items()):
            ax = axes[i, j]
            q = get_cube(name, site, rate)
            pct = 100 * q["rates"].sum(axis=-1) / q["total_rate"]
            assert pct.max() <= 1 and pct[:, 50:].sum() < 0.25
            mesh = ax.pcolormesh(
                q["distance_edges"],
                q["mag_edges"],
                pct,
                cmap=palette,
                norm=colors.PowerNorm(0.47, 0, 1),
            )
            ax.set_xlim(0, 250)
            ax.set_ylim(4.5, 8.5)
            ax.set_xticks([0, 50, 100, 150, 200, 250])
            ax.set_yticks([5, 6, 7, 8])
            ax.tick_params(labelsize=9)
            for sp in ax.spines.values():
                sp.set_visible(True)
            if j == 0:
                ax.set_ylabel(name + "    $M_w$", fontsize=12, weight="bold", labelpad=12)
            if i == 0:
                ax.set_title(title, loc="left", pad=9, fontsize=12)
            ax.text(
                0.97,
                0.915,
                f"{float(q['iml_g']):.3f}g",
                va="top",
                ha="right",
                transform=ax.transAxes,
                fontsize=10,
                weight="bold",
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 2, "alpha": 0.9},
            )
    cb = fig.colorbar(
        mesh,
        cax=fig.add_axes([0.282, 0.055, 0.49, 0.014]),
        orientation="horizontal",
        ticks=[0, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1],
    )
    cb.ax.tick_params(labelsize=9)
    cb.ax.set_xticklabels(["0", "0.01", "0.05", "0.1", "0.2", "0.4", "0.6", "0.8", "1"])
    fig.text(0.53, 0.09, r"Hypocentral distance, $r_{\mathrm{hyp}}$ (km)", ha="center", fontsize=11)
    fig.text(
        0.53,
        0.005,
        "Percentage of annual exceedance rate per 0.1 $M_w$ × 5km cell",
        ha="center",
        fontsize=10,
    )
    fig.text(
        0.091,
        0.974,
        "SA(0.2s)   /   "
        + ("Annual exceedance rate of 1/2,475" if rate else "At the 2,475-year weighted SA"),
        ha="left",
        fontsize=14,
        weight="bold",
    )
    save(fig, "06_deaggregation_rate" if rate else "07_deaggregation_weighted_sa")


def residuals():
    f, axes = plt.subplots(1, 3, sharey=True, figsize=(11.6, 3.65))
    f.subplots_adjust(left=0.066, right=0.99, bottom=0.18, top=0.8, wspace=0.10)
    for j, (ax, (site, title)) in enumerate(zip(axes, SITES.items())):
        for name in ALTS:
            d = get_cube(name, site, True)
            e = d["epsilon_edges"]
            p = d["rates"].sum((0, 1)) * 100 / d["total_rate"]
            ax.stairs(
                p[1:-1], e[1:-1], lw=1.9, color=COL[name], ls="--" if "_" in name else "-", label=name
            )
        ax.set_xlim(-2, 4)
        ax.set_ylim(bottom=0)
        ax.axvline(3, color=MUTED, ls=":", lw=1)
        ax.set_title(title, loc="left", fontsize=12)
        ax.grid(color=GRID)
        if j == 0:
            ax.set_ylabel("Rate share (%)")
    f.text(0.52, 0.025, "Standardised ground-motion residual, ε", ha="center", fontsize=11)
    f.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.51, 1.02),
        fontsize=11,
    )
    save(f, "08_epsilon")


def hybrid_comparison():
    """Show both aggregation conventions and contributions at the reference threshold."""
    data = read("comparisons")
    diag = read("branch_rates")
    f, axes = plt.subplots(2, 3, figsize=(11.8, 6.7), sharex="col")
    f.subplots_adjust(top=0.85, hspace=0.23, wspace=0.245, left=0.078, right=0.98, bottom=0.095)
    for i, (site, title) in enumerate(SITES.items()):
        ax, bx = axes[:, i]
        df = data.query("site==@site and return_period==2475").sort_values("period")
        d = diag.query("site==@site and return_period==2475 and model=='B_E'").sort_values("period")
        t = np.sqrt(df.period)
        ax.plot(t, df.B_E_g, c="#15677a", lw=2, label="Weighted ordinates")
        ax.plot(t, df.B_E_rate_g, c="#bf501c", lw=2, ls="--", label="Inverted mean rate")
        ax.scatter(
            t, df.trace_g, s=16, c="white", edgecolors=INK, label="2011 hybrid spectrum", zorder=4
        )
        ax.set_title(title)
        acceleration_axis(ax)
        bottom = np.zeros(len(d))
        for key, color, label in zip(
            ["area", "kanno", "zhao"],
            ["#296899", "#d77a46", "#6cb3a0"],
            ["Area", "Woo–Kanno", "Woo–Zhao"],
        ):
            y = d[key + "_Q"].to_numpy()
            bx.bar(np.sqrt(d.period), y, bottom=bottom, width=0.046, color=color, label=label)
            bottom += y
        bx.axhline(1, color=INK, lw=1.25, ls="--")
        bx.set_ylim(0, max(1.8, diag.query("model=='B_E' and return_period==2475").Q.max() * 1.08))
        ticks = [0, 0.2, 0.5, 1, 2, 3]
        bx.set_xticks(np.sqrt(ticks), ["PGA", "0.2", "0.5", "1", "2", "3"], fontsize=9)
        bx.set_xlabel("Period (s)")
        if i == 0:
            ax.set_ylabel("Acceleration (g)")
            bx.set_ylabel("Rate / target at 2011 SA")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    h, l = axes[1, 0].get_legend_handles_labels()
    f.legend(handles + h, labels + l, ncol=6, loc="upper center", fontsize=9, columnspacing=1.25)
    save(f, "09_hybrid_rates")


def port_bars():
    """Rate-consistent Port of Spain example, aggregated only for plotting."""
    from types import SimpleNamespace

    from ec_psha_2011.plotting import bars

    d = get_cube("B_E", 6, True)
    row = SimpleNamespace(
        **{k: d[k] for k in ("mag_edges", "distance_edges", "epsilon_edges")},
        fractions=d["rates"] / d["total_rate"],
        distance="r_hyp",
    )
    fig = bars(row, title="Port of Spain  ·  B_E  ·  SA(0.2s)  ·  2,475yr")
    fig.axes[0].set_xlabel(r"Magnitude, $M_w$", labelpad=9)
    fig.axes[0].set_ylabel(r"Hypocentral distance, $r_{\mathrm{hyp}}$ (km)", labelpad=9)
    fig.axes[0].set_zlabel("Annual rate share (%)", labelpad=6)
    fig.axes[0].set_title(
        "Port of Spain  ·  B_E  ·  SA(0.2s)  ·  2,475 years",
        color=INK,
        weight="bold",
        pad=2,
        fontsize=12,
    )
    fig.axes[0].tick_params(labelsize=9)
    save(fig, "10_port_deaggregation")


def source_shares():
    """Port of Spain at the mean annual rate of 1/2,475."""
    from ec_psha_2011 import Deaggregation
    from ec_psha_2011.plotting import source_bars

    with np.load(RESULTS / "deaggregation/B_E_site6_rate.npz") as data:
        fields = {
            k: data[k].item() if data[k].ndim == 0 else data[k]
            for k in data
            if k not in ("total_rate", "package_version", "openquake_version")
        }
    fields["zone_ids"] = tuple(fields["zone_ids"])
    row = Deaggregation(**fields, contributions=read("deaggregation/B_E_site6_rate"))
    save(source_bars(row), "11_source_contributions")


def land_points():
    """Draw the 150 m archive and the 450 m regional grid on the OpenStreetMap outlines."""
    from ec_psha_2011.grid import land_grid, outlines, read_grid
    from ec_psha_2011.plotting import grid_map, regional_grid_map

    coast = ROOT / "data/ec_coastlines.shp"
    shapes, _, _ = outlines(coast)
    sites, _ = read_grid(ROOT / "data/ec_shm_2011_grid_150m.h5")
    save(grid_map(sites, shapes), "13_land_grid")
    sites, _ = land_grid(coast, 450, fill_small=False)
    save(regional_grid_map(sites, shapes), "14_regional_grid")


if __name__ == "__main__":
    plot_uhs(True)
    zones()
    catalogue()
    diagnostics()
    plot_uhs(False)
    deagg(True)
    deagg(False)
    residuals()
    hybrid_comparison()
    port_bars()
    source_shares()
    land_points()
