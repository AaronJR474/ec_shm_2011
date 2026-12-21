"""Optional Matplotlib figures. Every function returns a Figure for further editing."""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors

from .models import DATA


def _label(period):
    return "PGA" if period == 0 else f"SA({period:g} s)"


def _index(values, key):
    hits = np.flatnonzero(np.isclose(values, key, rtol=1e-10, atol=0))
    if len(hits) != 1:
        raise ValueError(f"Choose one of {values}.")
    return hits[0]


def curves(results, *, site=0, period=0.2, return_period=2475, title="Rock hazard"):
    """Compare labelled Hazard objects at one site. Show both spectral definitions."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    for label, q in results.items():
        t = _index(q.periods_s, period)
        r = _index(q.return_periods_yr, return_period)
        (line,) = axes[0].loglog(
            q.iml_g, q.mean_rate[site, t], label=label, ls="--" if q.model.endswith("_E") else "-"
        )
        for ax, spectrum in zip(axes[1:], (q.uhs, q.rate_uhs)):
            idx = q.periods_s.argsort()
            ax.plot(
                q.periods_s[idx],
                spectrum[site, r, idx],
                marker=".",
                ls=line.get_linestyle(),
                color=line.get_color(),
            )
    axes[0].axhline(1 / return_period, color=".35", ls=":", lw=1)
    axes[0].set(
        title="Mean annual rate",
        xlabel=_label(period) + " (g)",
        ylabel="Exceedances / yr",
        ylim=(1e-6, 1),
    )
    axes[0].legend(fontsize=8)
    top = max(ax.get_ylim()[1] for ax in axes[1:])
    for ax, name in zip(axes[1:], ["Weighted ordinates", "Inverted mean rate"]):
        ax.set(
            title=name + f" · {return_period:g} yr",
            xlabel="Period (s)   ·   PGA at 0",
            ylabel="Acceleration (g)",
            ylim=(0, top),
        )
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title, weight="bold")
    return fig


def bars(row, *, title=None, min_percent=0.04, group=(2, 4, 4)):
    """Stack epsilon intervals at each Mw–distance bin. Merge adjacent bins for display.

    group gives positive integer strides along the three axes of row.rates.
    Bars below min_percent of total rate are omitted without renormalising.
    Edges in the returned calculation remain unchanged. Tail colours saturate at ±4.
    """
    if (
        not 0 <= min_percent < 100
        or len(group) != 3
        or any(not isinstance(h, int) or h < 1 for h in group)
    ):
        raise ValueError("Choose three positive integer strides and 0 <= min_percent < 100.")
    cube = 100 * row.fractions
    edges = []
    for i, (v, h) in enumerate(zip((row.mag_edges, row.distance_edges, row.epsilon_edges), group)):
        starts = np.arange(0, len(v) - 1, h)
        # Keep the two infinite residual intervals separate.
        if i == 2:
            starts = np.unique(np.r_[0, np.arange(1, len(v) - 2, h), len(v) - 2])
        cube = np.add.reduceat(cube, starts, axis=i)
        edges.append(np.r_[v[starts], v[-1]])
    m, d, e = edges
    # Infinite physical endpoints are allowed for user-defined catch-all bins.
    # Use the full source support when drawing them, leaving the cube untouched.
    for axis, lo, hi in ((m, 4.5, 8.5), (d, 0.0, 600.0)):
        if np.isneginf(axis[0]):
            axis[0] = min(lo, axis[1] - 0.01)
        if np.isposinf(axis[-1]):
            axis[-1] = max(hi, axis[-2] + 0.01)
    total = cube.sum(axis=-1)
    i, j = np.where((total >= min_percent) & (total > 0))
    if not len(i):
        raise ValueError("Lower min_percent to show at least one bin.")
    z = np.zeros(len(i))
    fig = plt.figure(figsize=(8, 5.7))
    ax = fig.add_axes([0.035, 0.06, 0.74, 0.84], projection="3d")
    norm = colors.Normalize(-4, 4, clip=True)
    cmap = plt.get_cmap("coolwarm")
    hues = (e[:-1] + e[1:]) / 2 if len(e) > 2 else np.array([0.0])
    for k, hue in enumerate(hues):
        height = cube[i, j, k]
        a = height > 1e-10
        if a.any():
            ax.bar3d(
                m[i[a]],
                d[j[a]],
                z[a],
                0.9 * np.diff(m)[i[a]],
                0.9 * np.diff(d)[j[a]],
                height[a],
                color=cmap(norm(hue)),
                shade=True,
                linewidth=0.08,
                edgecolor="white",
            )
        z += height
    ax.view_init(26, -55)
    ax.set(
        xlabel="Magnitude Mw",
        ylabel=row.distance + " (km)",
        zlabel="Annual rate share (%)",
        xlim=(m[0], m[-1]),
        ylim=(d[0], d[j.max() + 1]),
    )
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.84, 0.22, 0.025, 0.54]),
        label="Residual ε",
    )
    label = title or f"{row.model}  ·  {_label(row.period)}  ·  {row.iml_g:.3f} g"
    ax.set_title(
        label + f"\nBars ≥ {min_percent:g}% per bin cover {total[i, j].sum():.2f}% of the annual rate",
        fontsize=11,
    )
    return fig


def comparison(full, changed, base_rows, changed_rows, labels, *, case="Modified"):
    """Compare mean curves, rate UHS and absolute rate by Mw at a common site-specific SA.

    Each iterable of deaggregations must follow site order. Distances and epsilon
    are summed out. The two rows at each site must refer to the same level.
    """
    n = len(full.coords)
    if not len(labels) == len(base_rows) == len(changed_rows) == n:
        raise ValueError("Supply a label and two cubes for each site.")
    np.testing.assert_allclose(full.coords, changed.coords)
    fig, axes = plt.subplots(n, 3, squeeze=False, figsize=(11.8, 2.85 * n + 0.8), layout="constrained")
    for i, (aa, bb) in enumerate(zip(base_rows, changed_rows)):
        if aa.site != i or bb.site != i or aa.period != bb.period or not np.isclose(aa.iml_g, bb.iml_g):
            raise ValueError("Use matching sites, periods and thresholds.")
        for tag, q, b, color in zip(
            ("Rock · all zones", case), (full, changed), (aa, bb), ("#14657e", "#be481e")
        ):
            t = _index(q.periods_s, b.period)
            r = _index(q.return_periods_yr, aa.return_period)
            ax = axes[i]
            ax[0].loglog(q.iml_g, q.mean_rate[i, t], color=color, label=tag)
            order = q.periods_s.argsort()
            ax[1].plot(q.periods_s[order], q.rate_uhs[i, r, order], ".-", color=color)
            ax[2].stairs(1e5 * b.rates.sum((1, 2)), b.mag_edges, color=color, lw=1.5)
        ax[0].axvline(aa.iml_g, ls=":", lw=1, color=".3")
        ax[0].set(
            ylim=(1e-6, 1),
            xlabel=_label(aa.period) + " (g)",
            ylabel="Exceedances / yr",
            title=labels[i],
        )
        ax[1].set(
            xlabel="Period (s)  ·  PGA at 0",
            ylabel="Acceleration (g)",
            title=f"Rate UHS · {aa.return_period:g} yr",
            ylim=(0, None),
        )
        ax[2].set(
            xlabel="Magnitude Mw",
            ylabel="Rate per 100,000 yr",
            title=f"Deaggregation at {aa.iml_g:.3f} g",
            ylim=(0, None),
        )
        for a in ax:
            a.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(full.model + "   /   " + case, weight="bold")
    return fig


def spatial(results, *, periods=(0, 0.2, 1), return_period=2475):
    """Map rate-consistent SA at calculated sites with one colour scale per period."""
    fig, axes = plt.subplots(
        len(results),
        len(periods),
        figsize=(4 * len(periods), 3.2 * len(results) + 0.8),
        squeeze=False,
        layout="constrained",
    )
    coast = json.loads((DATA / "basemap/coastline.geojson").read_text(encoding="utf-8"))
    for j, p in enumerate(periods):
        vals = [
            q.rate_uhs[:, _index(q.return_periods_yr, return_period), _index(q.periods_s, p)]
            for q in results.values()
        ]
        norm = colors.Normalize(np.nanmin(np.concatenate(vals)), np.nanmax(np.concatenate(vals)))
        for i, ((key, q), v) in enumerate(zip(results.items(), vals)):
            ax = axes[i, j]
            for feature in coast["features"]:
                g = feature["geometry"]
                for polygon in g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]:
                    ax.fill(*np.array(polygon[0]).T, color="#d8e2e6", edgecolor="#798e95", lw=0.5)
            x, y = q.coords.T
            pts = ax.scatter(x, y, c=v, norm=norm, cmap="viridis", s=90, edgecolors="k", lw=0.5)
            for a, b, c in zip(x, y, v):
                ax.annotate(f"{c:.3f}", (a, b), xytext=(7, 0), textcoords="offset points", fontsize=8)
            ax.set(
                xlim=(x.min() - 0.8, x.max() + 1.9),
                ylim=(y.min() - 0.6, y.max() + 0.6),
                title=key + "   ·   " + _label(p),
                aspect=1 / np.cos(np.deg2rad(y.mean())),
            )
            ax.tick_params(labelsize=8)
            if i == len(results) - 1:
                ax.set_xlabel("Longitude (°)")
            if j == 0:
                ax.set_ylabel("Latitude (°)")
        fig.colorbar(pts, ax=axes[:, j], location="bottom", shrink=0.78, label="Acceleration (g)")
    fig.suptitle(f"Rate UHS · {return_period:g} yr   /   calculated sites only", weight="bold")
    return fig
