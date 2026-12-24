"""Optional Matplotlib figures. Every function returns a Figure for further editing."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, colors, ticker

from .models import DATA

SOURCE_NAMES = {
    "Upper crust (volcanic arc)": "Volcanic arc",
    "Intraplate (slab)": "Intraslab",
    "Transition/intraplate": "Transition / intraplate",
    "Crustal (deep)": "Deep crust",
    "Woo-Kanno": "Catalogue, Kanno",
    "Woo-Zhao": "Catalogue, Zhao",
}


def finish(fig, name, *, folder=None, show=True, dpi=200):
    """Save and show a figure, or do either one alone.

    Parameters
    ----------
    fig : Figure
        Any figure from this module.
    name : str
        File name without the extension.
    folder : path, optional
        Destination of the PNG. None saves nothing.
    show : bool
        Show the figure in the notebook. With False it is closed after saving, which keeps a
        notebook short.
    dpi : int
        Resolution of the saved file.

    Returns
    -------
    Path or None
        The saved file.

    Examples
    --------
    >>> finish(curves(view), "Barbados_curves", folder="figures", show=False)  # doctest: +SKIP
    """
    path = None
    if folder is not None:
        path = Path(folder) / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return path


def _label(period):
    return "PGA" if period == 0 else f"SA({period:g}s)"


def _index(values, key):
    hits = np.flatnonzero(np.isclose(values, key, rtol=1e-10, atol=0))
    if len(hits) != 1:
        raise ValueError(f"Choose one of {values}.")
    return hits[0]


def _log_acceleration(ax):
    """Use decimal tick labels on a logarithmic acceleration axis."""
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(ticker.LogLocator(base=10, subs=(1, 2, 5), numticks=10))
    ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:g}"))
    ax.yaxis.set_minor_formatter(ticker.NullFormatter())


def curves(results, *, site=0, period=0.2, return_period=2475, title="2011 study convention"):
    """Compare hazard curves and both spectra at one site.

    The left panel shows the mean annual rates. The other two show the weighted SA of the
    2011 method and the mean-rate UHS. The strip under each spectrum gives its true return
    period on the mean curve. For A and A_E, and for the UHS of every model, this is the
    return period you chose. The weighted SA of B and B_E usually has a different one.

    Parameters
    ----------
    results : dict
        Hazard results by legend label, or the dictionary from regional.read_site.
    site : int
        Row of the site in each result.
    period : float
        Oscillator period of the hazard curve in seconds, with 0 for PGA.
    return_period : float
        Return period of the spectra in years.
    title : str
        Heading of the figure.

    Returns
    -------
    Figure

    Examples
    --------
    >>> curves({"B_E": calculate((-61.5, 10.65), "B_E")}, period=0.2)  # doctest: +SKIP
    """
    fig = plt.figure(figsize=(12.6, 4.9), layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=(3.1, 1))
    rate = fig.add_subplot(grid[:, 0])
    spectra = [fig.add_subplot(grid[0, i]) for i in (1, 2)]
    years = [fig.add_subplot(grid[1, i], sharex=spectra[i - 1]) for i in (1, 2)]
    for label, q in results.items():
        t = _index(q.periods_s, period)
        r = _index(q.return_periods_yr, return_period)
        order = q.periods_s.argsort()
        (line,) = rate.loglog(
            q.iml_g, q.mean_rate[site, t], label=label, ls="--" if q.model.endswith("_E") else "-"
        )
        style = {"marker": ".", "ls": line.get_linestyle(), "color": line.get_color()}
        true = q.effective_return_period_yr
        pairs = ((q.weighted_sa, true), (q.rate_uhs, np.full_like(true, return_period)))
        for upper, lower, (values, actual) in zip(spectra, years, pairs):
            upper.plot(q.periods_s[order], values[site, r, order], **style)
            lower.plot(q.periods_s[order], actual[site, r, order], **style)
    rate.axhline(1 / return_period, color=".35", ls=":", lw=1)
    rate.set(
        title="Mean annual rate",
        xlabel=_label(period) + " (g)",
        ylabel="Exceedances / yr",
        ylim=(1e-6, 1),
    )
    rate.legend(fontsize=8)
    for ax in spectra:
        _log_acceleration(ax)
    for axes in (spectra, years):
        limits = np.array([ax.get_ylim() for ax in axes])
        for ax in axes:
            ax.set_ylim(limits[:, 0].min(), limits[:, 1].max())
    for upper, lower, name in zip(spectra, years, ("Weighted SA", "Mean-rate UHS")):
        upper.set(title=f"{name} · {return_period:g}yr", ylabel="Acceleration (g)")
        upper.tick_params(labelbottom=False)
        lower.axhline(return_period, color=".35", ls=":", lw=1)
        lower.set(xlabel="Period (s)   ·   PGA at 0", ylabel="True return\nperiod (yr)")
        lower.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
    for ax in fig.axes:
        ax.grid(alpha=0.2)
    fig.align_ylabels([*spectra, *years])
    fig.suptitle(title, weight="bold")
    return fig


def bars(row, *, title=None, min_percent=0.04, group=(2, 4, 4), ax=None):
    """Draw one deaggregation as 3D columns coloured by epsilon.

    Parameters
    ----------
    row : Deaggregation
        Result of deaggregate, or the deaggregation read by regional.read_site.
    title : str, optional
        Heading. The default gives the model, level and true return period.
    min_percent : float
        Columns below this share of the hazard are left out. The rest are not rescaled, and
        the heading states how much is shown.
    group : tuple of int
        Number of neighbouring magnitude, distance and epsilon bins to merge for display.
    ax : 3D Axes, optional
        Draw on an existing figure, without a colour bar.

    Returns
    -------
    Figure

    Examples
    --------
    >>> bars(deaggregate(result, period=0.2, return_period=2475))  # doctest: +SKIP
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
    standalone = ax is None
    if standalone:
        fig = plt.figure(figsize=(8, 5.7))
        ax = fig.add_axes([0.035, 0.06, 0.74, 0.84], projection="3d")
    else:
        fig = ax.figure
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
        xlabel=r"Magnitude, $M_w$",
        ylabel=(r"$r_{\mathrm{hyp}}$" if row.distance == "r_hyp" else r"$r_{\mathrm{epi}}$") + " (km)",
        zlabel="Annual rate share (%)",
        xlim=(m[0], m[-1]),
        ylim=(d[0], max(min(300.0, d[-1]), d[j.max() + 1])),
    )
    if not standalone:
        return fig
    fig.colorbar(
        cm.ScalarMappable(norm=norm, cmap=cmap),
        cax=fig.add_axes([0.84, 0.22, 0.025, 0.54]),
        label=r"Residual, $\epsilon$",
    )
    label = title or (
        f"{row.model}  ·  {_label(row.period)}  ·  {row.iml_g:.3f}g"
        f"  ·  true return period {1 / row.total_rate:,.0f}yr"
    )
    ax.set_title(
        label + f"\nBars ≥ {min_percent:g}% per bin cover {total[i, j].sum():.2f}% of the annual rate",
        fontsize=11,
    )
    return fig


def comparison(full, changed, base_rows, changed_rows, labels, *, case="Modified"):
    """Compare two calculations at each site: curves, UHS and rates by magnitude.

    Parameters
    ----------
    full, changed : Hazard
        Results at the same sites, for example with all zones and with one removed.
    base_rows, changed_rows : sequence of Deaggregation
        One per site and in site order, both at the same acceleration.
    labels : sequence of str
        Site names.
    case : str
        Legend entry of the changed calculation.

    Returns
    -------
    Figure

    Examples
    --------
    >>> names = ["Dominica", "Barbados"]  # doctest: +SKIP
    >>> comparison(full, changed, base, other, names, case="Without SZ11")  # doctest: +SKIP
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
            title=f"Rate UHS · {aa.return_period:g}yr",
        )
        _log_acceleration(ax[1])
        ax[2].set(
            xlabel=r"Magnitude, $M_w$",
            ylabel="Rate per 100,000yr",
            title=f"Deaggregation at {aa.iml_g:.3f}g",
            ylim=(0, None),
        )
        for a in ax:
            a.grid(alpha=0.22)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(full.model + "   /   " + case, weight="bold")
    return fig


def spatial(results, *, periods=(0, 0.2, 1), return_period=2475):
    """Map the mean-rate UHS at the calculated sites.

    Parameters
    ----------
    results : dict
        Hazard results by row heading.
    periods : sequence of float
        Oscillator periods in seconds, one column each. Every column has one colour scale.
    return_period : float
        Return period in years.

    Returns
    -------
    Figure

    Examples
    --------
    >>> spatial({"B_E": q, "A_E": q.area_only()}, return_period=475)  # doctest: +SKIP
    """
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
    fig.suptitle(f"Rate UHS · {return_period:g}yr   /   calculated sites only", weight="bold")
    return fig


def grid_map(sites, polygons, *, centre=(-59.607, 13.075), islet=None):
    """Show the grid coverage, a stretch of coast and a small islet.

    Parameters
    ----------
    sites : DataFrame
        Site table from land_grid with fill_small=True.
    polygons : dict
        Island polygons from grid.outlines.
    centre, islet : (float, float), optional
        Longitude and latitude of the two enlarged areas. By default the islet is the
        largest one that the regular grid misses. Diamonds mark such extra points.

    Returns
    -------
    Figure

    Examples
    --------
    >>> sites, islands = land_grid("data/ec_coastlines.shp", 150)  # doctest: +SKIP
    >>> grid_map(sites, outlines("data/ec_coastlines.shp")[0])  # doctest: +SKIP
    """
    from matplotlib import patheffects as pe
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    spacing = sites.attrs["spacing_m"]
    if islet is None:
        extra = sites[~sites.on_grid]
        best = extra.iloc[int(np.argmax([polygons[k].area for k in extra.objectid]))]
        islet = best.lon, best.lat
    ink, sea, land, coast = "#133852", "#f2f7fa", "#d2e6db", "#618797"
    fig = plt.figure(figsize=(10.6, 6.5))
    region = fig.add_axes([0.055, 0.105, 0.405, 0.795])
    upper = fig.add_axes([0.565, 0.57, 0.411, 0.334])
    lower = fig.add_axes([0.565, 0.105, 0.411, 0.334])
    for ax in (region, upper, lower):
        ax.set_facecolor(sea)
        for spine in ax.spines.values():
            spine.set_color("#aec1c9")
        ax.tick_params(labelsize=9, color=coast, labelcolor=ink, length=3)
        for p in polygons.values():
            ax.fill(*p.exterior.xy, facecolor=land, edgecolor=coast, linewidth=0.85)
    region.set(xlim=(-64.5, -57.6), ylim=(9.75, 18.72), aspect=1 / np.cos(np.deg2rad(14)))
    region.set_xticks([-64, -62, -60, -58])
    region.set_yticks([10, 12, 14, 16, 18])
    region.set_xlabel("Longitude (°)", color=ink)
    region.set_ylabel("Latitude (°)", color=ink)
    region.set_title(
        "(a)  Eastern Caribbean", loc="left", fontsize=13, weight="bold", color=ink, pad=10
    )
    for name, x, y, side in [
        ("Anguilla", -63.05, 18.22, 1),
        ("Antigua", -61.8, 17.07, 1),
        ("Guadeloupe", -61.22, 16.25, 1),
        ("Dominica", -61.25, 15.42, 1),
        ("Martinique", -60.84, 14.65, 1),
        ("St Lucia", -60.86, 13.9, 1),
        ("Barbados", -59.6, 13.47, 0),
        ("St Vincent", -61.3, 13.25, -1),
        ("Grenada", -61.86, 12.11, -1),
        ("Tobago", -60.49, 11.3, 1),
        ("Trinidad", -60.9, 10.45, 1),
    ]:
        region.annotate(
            name,
            (x, y),
            xytext=(6 * side, 0),
            textcoords="offset points",
            va="center",
            ha={1: "left", 0: "center", -1: "right"}[side],
            fontsize=9.2,
            color=ink,
        )
    for ax, (x, y), tag, title in [
        (upper, centre, "b", "Coastal grid"),
        (lower, islet, "c", "Small islet"),
    ]:
        region.plot(x, y, marker="o", ms=6, mec="white", mfc="#b54a29", zorder=5)
        region.annotate(
            tag,
            (x, y),
            xytext=(9, -7),
            textcoords="offset points",
            weight="bold",
            color="#aa4023",
            fontsize=10,
            path_effects=[pe.withStroke(linewidth=2, foreground="white")],
        )
        dx = 0.016
        dy = dx * np.cos(np.deg2rad(y)) * 0.5
        ax.set(xlim=(x - dx, x + dx), ylim=(y - dy, y + dy), aspect=1 / np.cos(np.deg2rad(y)))
        inside = (sites.lon - x).abs().lt(dx) & (sites.lat - y).abs().lt(dy)
        pts = sites.loc[inside & sites.on_grid]
        off = sites.loc[inside & ~sites.on_grid]
        ax.scatter(
            pts.lon,
            pts.lat,
            s=min(18, 12 * (spacing / 150) ** 2),
            color=ink,
            edgecolors="none",
            zorder=3,
        )
        ax.scatter(off.lon, off.lat, s=50, color="#bb4928", marker="D", edgecolors="white", zorder=4)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        for axis in [ax.xaxis, ax.yaxis]:
            axis.set_major_formatter(StrMethodFormatter("{x:.3f}°"))
        ax.set_title(f"({tag})  {title}", loc="left", fontsize=12, weight="bold", color=ink, pad=8)
    return fig


def regional_grid_map(sites, polygons):
    """Show the whole grid and three stretches of coast at the same scale.

    Parameters
    ----------
    sites : DataFrame
        Complete site table from land_grid. Each dot is a calculation site.
    polygons : dict
        Island polygons from grid.outlines.

    Returns
    -------
    Figure

    Examples
    --------
    >>> regional_grid_map(sites, polygons)  # doctest: +SKIP
    """
    from matplotlib.patches import Rectangle
    from shapely import Point
    from shapely.ops import nearest_points

    from .grid import FORWARD

    step = float(sites.attrs["spacing_m"])
    ink, water, land, edge = "#102f46", "#edf5fa", "#d9e9dc", "#628477"
    accent = "#ba4724"
    fig = plt.figure(figsize=(13.2, 8.75))
    ax = fig.add_axes([0.053, 0.089, 0.357, 0.815])

    def base(axis):
        axis.set_facecolor(water)
        axis.tick_params(labelsize=8.7, length=2.4, color="#8da5ac", labelcolor=ink)
        for spine in axis.spines.values():
            spine.set_color("#b7cbd4")

    def heading(axis, title):
        axis.set_title(title, loc="left", pad=8, color=ink, weight="bold", fontsize=12)

    base(ax)
    for p in polygons.values():
        ax.fill(*p.exterior.xy, facecolor=land, edgecolor=edge, lw=0.55)
    ax.scatter(sites.lon, sites.lat, color="#196276", s=0.24, linewidths=0, rasterized=True)
    ax.set(xlim=(-64.55, -58.42), ylim=(9.75, 18.75), aspect=1 / np.cos(np.deg2rad(14)))
    ax.set_xticks([-64, -63, -62, -61, -60, -59])
    ax.set_yticks([10, 12, 14, 16, 18])
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{-x:g}°W"))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g}°N"))
    ax.grid(lw=0.4, color="#c7d9df", alpha=0.7)
    ax.set_axisbelow(True)
    heading(ax, "(a)  Eastern Caribbean")
    for name, x, y, side in [
        ("Anguilla", -62.84, 18.24, 1),
        ("St Kitts", -62.93, 17.32, -1),
        ("Antigua", -61.67, 17.10, 1),
        ("Guadeloupe", -60.99, 16.25, 1),
        ("Dominica", -61.16, 15.41, 1),
        ("Martinique", -60.68, 14.67, 1),
        ("St Lucia", -60.79, 13.88, 1),
        ("Barbados", -59.57, 13.49, 0),
        ("St Vincent", -61.36, 13.26, -1),
        ("Grenada", -61.91, 12.12, -1),
        ("Tobago", -60.48, 11.32, 1),
        ("Trinidad", -61.95, 10.40, -1),
    ]:
        ax.annotate(
            name,
            (x, y),
            xytext=(4 * side, 0),
            textcoords="offset points",
            ha={-1: "right", 0: "center", 1: "left"}[side],
            va="center",
            fontsize=9.8,
            color=ink,
            weight="bold" if name in ("Trinidad", "Barbados", "Dominica") else "normal",
        )
    ax.text(
        0.963,
        0.959,
        f"{len(sites):,} sites\n{step:g}m spacing",
        ha="right",
        transform=ax.transAxes,
        va="top",
        fontsize=10.2,
        color=ink,
        weight="bold",
    )
    # Reference locations for choosing comparable stretches of coastline.
    coast = [
        ("b", "Trinidad", -61.51, 10.65),
        ("c", "Dominica", -61.39, 15.30),
        ("d", "Barbados", -59.61, 13.10),
    ]
    width = max(6.0, step * 0.012)
    height = width * 0.495
    for i, (letter, name, lon, lat) in enumerate(coast):
        pts = sites.loc[sites.island == name]
        key = pts.objectid.iloc[0]
        bottom = 0.693 - i * 0.302
        detail = fig.add_axes([0.438, bottom, 0.321, 0.22])
        whole = fig.add_axes([0.783, bottom, 0.189, 0.22])
        for panel in (detail, whole):
            base(panel)
        p = polygons[key]
        nearest = nearest_points(p.exterior, Point(lon, lat))[0]
        a, b = FORWARD.transform(nearest.x, nearest.y)
        x, y = FORWARD.transform(*p.exterior.xy)
        x, y = (np.asarray(x) - a) / 1000, (np.asarray(y) - b) / 1000
        xp = (pts.x_m.to_numpy() - a) / 1000
        yp = (pts.y_m.to_numpy() - b) / 1000
        for panel in (whole, detail):
            panel.fill(x, y, facecolor=land if panel is detail else "#99c5c5", edgecolor=edge, lw=0.85)
            panel.set_aspect("equal")
        close = (np.abs(xp) <= width / 2) & (np.abs(yp) <= height / 2)
        detail.scatter(xp[close], yp[close], s=np.clip(17 * (step / 300) ** 2, 1.5, 30), lw=0, c=ink)
        detail.set(xlim=(-width / 2, width / 2), ylim=(-height / 2, height / 2))
        detail.xaxis.set_major_locator(ticker.MaxNLocator(6, integer=True))
        detail.yaxis.set_major_locator(ticker.MaxNLocator(3, integer=True))
        heading(detail, f"({letter})  {name}")
        whole.add_patch(
            Rectangle(
                (-width / 2, -height / 2), width, height, fill=False, lw=1.6, color=accent, zorder=3
            )
        )
        whole.set_xticks([])
        whole.set_yticks([])
        whole.margins(0.09)
        whole.set_title(f"{len(pts):,} sites", fontsize=10, color=ink, pad=8)
    fig.text(
        0.431,
        0.022,
        "The red box locates each coastal window. Axes show offsets in km from its centre.",
        color=ink,
        fontsize=9,
    )
    return fig


def deaggregation_panels(results, *, title, min_percent=0.04):
    """Compare the 3D deaggregation of the four models at one site on the same axes.

    Each panel uses the acceleration of its own model at 1/return period.

    Parameters
    ----------
    results : dict
        Output of regional.read_site with a period, for A, A_E, B and B_E.
    title : str
        Heading, normally the place and coordinates.
    min_percent : float
        Columns below this share of the hazard are hidden. Each panel states its share.

    Returns
    -------
    Figure

    Examples
    --------
    >>> view = read_site(output, point, period=0.2, return_period=2475)  # doctest: +SKIP
    >>> deaggregation_panels(view, title="Barbados")  # doctest: +SKIP
    """
    order = ("A", "A_E", "B", "B_E")
    if not set(order) <= set(results):
        raise ValueError("Supply all four models. Use summary_plot for a selection.")
    rows = [results[m].deaggregation for m in order]
    first = rows[0]
    for name, d in zip(order, rows):
        if d is None or d.model != name or d.basis != "rate":
            raise ValueError("Supply one mean-rate deaggregation for each of A, A_E, B and B_E.")
        if any(
            getattr(d, k) != getattr(first, k)
            for k in ("period", "return_period", "lon", "lat", "distance")
        ) or any(
            not np.array_equal(getattr(d, k), getattr(first, k))
            for k in ("mag_edges", "distance_edges", "epsilon_edges")
        ):
            raise ValueError("All panels must use one site, period, return period and binning.")
    fig = plt.figure(figsize=(12, 10.1))
    axes = []
    for i, d in enumerate(rows):
        left = 0.034 + (i % 2) * 0.445
        bottom = 0.516 - (i // 2) * 0.449
        ax = fig.add_axes([left, bottom, 0.404, 0.379], projection="3d")
        bars(d, min_percent=min_percent, group=(1, 1, 1), ax=ax)
        ax.set_box_aspect((1.12, 1, 0.78), zoom=0.93)
        ax.tick_params(labelsize=8, pad=1.5)
        ax.set_zlabel("Rate share (%)", fontsize=9.5, labelpad=2)
        ax.set_title("")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((0.964, 0.978, 0.987, 1))
            axis.label.set_size(9.5)
        axes.append(ax)
    largest = max(float(np.max(100 * d.fractions.sum(axis=-1))) for d in rows)
    max_d = max(a.get_ylim()[1] for a in axes)
    for i, (ax, d) in enumerate(zip(axes, rows)):
        ax.set_ylim(0, max_d)
        ax.set_zlim(0, largest * 1.05)
        mass = 100 * d.fractions.sum(axis=-1)
        visible = mass[mass >= min_percent].sum()
        ax.set_title(
            f"({chr(97 + i)})  {d.model}   ·   {d.iml_g:.4f}g at {1 / d.total_rate:,.0f} yr"
            f"   ·   {visible:.2f}% shown",
            fontsize=11,
            weight="bold",
            color="#15394b",
            pad=0,
        )
    fig.suptitle(
        f"{title}     /     {_label(first.period)} at {first.return_period:,.0f} years",
        x=0.458,
        y=0.975,
        fontsize=15,
        weight="bold",
        color="#15394b",
    )
    fig.colorbar(
        cm.ScalarMappable(norm=colors.Normalize(-4, 4, clip=True), cmap="coolwarm"),
        cax=fig.add_axes([0.91, 0.27, 0.016, 0.46]),
        label=r"Residual, $\epsilon$",
    )
    fig.text(
        0.462,
        0.012,
        f"Columns contributing less than {min_percent:g}% are hidden. Shares refer to the full annual rate.",
        ha="center",
        color="#415967",
        fontsize=10,
    )
    return fig


def source_bars(d, ax=None):
    """Show how much each source contributes to the hazard.

    Area zones are grouped by tectonic type. The two catalogue bars are split by depth class
    and have no zone.

    Parameters
    ----------
    d : Deaggregation
        Result to draw. d.source_contributions() gives the same values as a table.
    ax : Axes, optional
        Draw on an existing figure.

    Returns
    -------
    Figure

    Examples
    --------
    >>> source_bars(deaggregate(q, period=0.2, return_period=2475))  # doctest: +SKIP
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    data = d.source_contributions()
    data = data[data.rate > 0]
    groups = list(dict.fromkeys(data.group))
    palette = ["#154666", "#247d87", "#be602c", "#694a86", "#69763d", "#2e6798"]
    names = []
    for i, group in enumerate(groups):
        parts = data[data.group == group].sort_values("fraction", ascending=False)
        parts_label = ", ".join(parts.source)
        names.append(f"{SOURCE_NAMES.get(group, group)}  ·  {parts_label}")
        left = 0.0
        for j, part in enumerate(parts.itertuples()):
            value = 100 * part.fraction
            color = (
                palette[j % len(palette)]
                if part.branch == "Area"
                else ("#a45619" if part.source == "shallow" else "#51427a")
            )
            ax.barh(i, value, left=left, height=0.66, color=color, edgecolor="white", linewidth=0.4)
            if value >= 12:
                ax.text(
                    left + value / 2,
                    i,
                    part.source,
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=8,
                )
            left += value
        ax.text(left + 0.8, i, f"{left:.1f}%" if left >= 0.1 else "<0.1%", va="center", fontsize=8.5)
    ax.set_yticks(range(len(groups)), names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(15, 115 * data.groupby("group").fraction.sum().max()))
    ax.set_xlabel("Contribution to total annual exceedance rate (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", alpha=0.18)
    ax.set_axisbelow(True)
    ax.set_title(
        f"{d.model}   ·   {_label(d.period)}   ·   {d.iml_g:.3f}g   ·   {1 / d.total_rate:,.0f}yr",
        loc="left",
    )
    return ax.figure


# Summary figure. Sizes are in inches for one model panel.
_INK, _SOFT, _HAIR, _AREA, _CATALOGUE = "#191919", "#666666", "#e2e2e2", "#1757ac", "#c2571a"
_WIDE, _HIGH, _HEAD, _FOOT, _SIDE = 7.2, 4.6, 0.82, 0.34, 0.42


def summary_plot(
    results,
    place="",
    *,
    weighted=None,
    min_percent=0.01,
    path=None,
    folder=None,
    show=True,
    dpi=120,
):
    """Summarise the deaggregation of one to four models in a single figure.

    Each model has its own panel, and the layout follows the number of models. A panel gives
    the acceleration with its true return period, the mean source, the two modes, the share
    of each source and the 3D deaggregation. All panels share axes and source order, so they
    can be compared directly.

    Parameters
    ----------
    results : dict or sequence of Deaggregation
        Output of regional.read_site with a period, or one Deaggregation per model for the
        same site, period and return period.
    place : str
        Name in the heading, which also gives the latitude and longitude.
    weighted : dict, optional
        For B and B_E, the 2011 weighted SA (g) and its true return period (years). It is
        taken from results when they come from read_site.
    min_percent : float
        Columns below this share of the hazard are hidden. The footer states the share shown.
        The distance axis covers at least 300 km and every column that is drawn.
    path : path, optional
        Save the figure to this file.
    folder : path, optional
        Save the figure here with a name built from the place, coordinates and target.
    show : bool
        Show the figure. With False it is closed after saving.
    dpi : int
        Resolution of the saved file.

    Returns
    -------
    Figure

    Examples
    --------
    A detailed calculation at one site:

    >>> hazard = calculate((-61.50, 10.65), "B_E", periods=[0.2])  # doctest: +SKIP
    >>> case = deaggregate(hazard, period=0.2, return_period=2475)  # doctest: +SKIP
    >>> summary_plot([case], "Trinidad and Tobago")  # doctest: +SKIP

    All models at a grid site, saved without showing:

    >>> view = read_site(output, point, period=0.2)  # doctest: +SKIP
    >>> summary_plot(view, "Dominica", folder="figures", show=False)  # doctest: +SKIP
    """
    rows, levels = _summary_input(results, weighted)
    first = rows[0]
    far, top, widest, order = 300.0, 0.0, 0.0, 0
    for d in rows:
        share = 100 * d.fractions.sum(axis=-1)
        visible = (share >= min_percent).any(axis=0)
        far = max(far, d.distance_edges[1:][visible].max()) if visible.any() else far
        top = max(top, share.max())
        by_type = d.source_contributions().groupby("group").fraction.sum()
        widest = max(widest, 100 * by_type.max())
        order = by_type.add(order, fill_value=0)
    limits = far, 1.04 * top, widest, list(order.sort_values(ascending=False).index)

    columns = 1 if len(rows) == 1 else 2
    lines = -(-len(rows) // columns)
    width = 0.3 + columns * _WIDE + _SIDE
    height = _HEAD + lines * _HIGH + _FOOT
    fig = plt.figure(figsize=(width, height), facecolor="white")

    def text(x, y, content, **style):
        fig.text(x / width, y / height, content, va="center", **style)

    name = f"{place}: " if place else ""
    heading = f"{name}{first.lat:.3f}, {first.lon:.3f}"
    text(0.3, height - 0.3, heading, fontsize=15, weight="bold", color=_INK)
    site = "study reference" if first.vs30 is None else f"{first.vs30:g} m/s"
    target = _measure(first.period)
    if first.return_period is None:
        target += f"    ·    {first.iml_g:.3f} g"
    else:
        chance = 100 * -np.expm1(-50 / first.return_period)
        target += f"    ·    {first.return_period:,.0f} years ({chance:.0f}% in 50 years)"
    text(0.3, height - 0.6, f"{target}    ·    Vs30: {site}", fontsize=10, color=_SOFT)
    if any(d.model.startswith("B") for d in rows):
        for x, label, color in ((2.35, "Area zones", _AREA), (1.3, "Catalogue", _CATALOGUE)):
            box = ((width - x) / width, (height - 0.37) / height)
            patch = plt.Rectangle(box, 0.12 / width, 0.12 / height, color=color)
            fig.add_artist(patch)
            text(width - x + 0.18, height - 0.31, label, fontsize=8.6, color=_SOFT)
    shown = []
    for i, d in enumerate(rows):
        corner = 0.3 + (i % columns) * _WIDE, _FOOT + (lines - 1 - i // columns) * _HIGH
        shown.append(_summary_panel(fig, corner, d, limits, min_percent, levels.get(d.model)))
    for k in range(1, lines):
        y = (_FOOT + k * _HIGH + 0.01) / height
        ends = [0.3 / width, 1 - (0.3 + _SIDE) / width]
        fig.add_artist(plt.Line2D(ends, [y, y], color="#bdbdbd", lw=1))
    _epsilon_bar(fig, width, height, _FOOT + lines * _HIGH / 2)
    m, r, e = (np.diff(v[np.isfinite(v)]) for v in (d.mag_edges, d.distance_edges, d.epsilon_edges))
    text(
        0.3,
        0.17,
        f"Bins {m[0]:.2g} Mw, {r[0]:g} km, {e[0] if len(e) else np.inf:g} ε.  Columns under "
        f"{min_percent:g}% are hidden. Those shown hold at least "
        f"{np.floor(10 * min(shown)) / 10:.1f}% of the hazard.",
        fontsize=7.6,
        color=_SOFT,
    )
    if folder is not None and path is None:
        from .regional import target_name

        level = f"{first.iml_g:.4g}g" if first.return_period is None else ""
        tag = target_name(first.period, first.return_period or 0) if not level else level
        stem = "_".join(
            filter(None, (place.replace(" ", "_"), f"{first.lat:.3f}_{first.lon:.3f}", tag))
        )
        path = Path(folder) / f"{stem}_{'-'.join(d.model for d in rows)}.png"
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    return fig


def _measure(period):
    return "PGA" if period == 0 else f"SA({period:g} s)"


def _summary_input(results, weighted):
    """Accept read_site output or deaggregations, and collect the weighted SA of each hybrid."""
    levels = dict(weighted or {})
    if isinstance(results, dict):
        rows = []
        for name, q in results.items():
            d = getattr(q, "deaggregation", q)
            if d is None:
                raise ValueError(f"{name} has no deaggregation. Pass a period to read_site.")
            rows.append(d)
            if hasattr(q, "weighted_sa") and name.startswith("B") and name not in levels:
                at = 0, _index(q.return_periods_yr, d.return_period), _index(q.periods_s, d.period)
                levels[name] = q.weighted_sa[at], q.effective_return_period_yr[at]
    else:
        rows = [results] if hasattr(results, "rates") else list(results)
    if not 1 <= len(rows) <= 4:
        raise ValueError("Supply one to four models.")
    first = rows[0]
    keys = ("lon", "lat", "period", "return_period", "distance", "vs30")
    if any(getattr(d, k) != getattr(first, k) for d in rows for k in keys):
        raise ValueError("Every model must use the same site, target and distance measure.")
    return rows, levels


def _epsilon_bar(fig, width, height, middle):
    steps = np.arange(-4, 4.1, 0.5)
    shades = plt.get_cmap("coolwarm")((np.arange(16) + 0.5) / 16)
    scale = cm.ScalarMappable(norm=colors.BoundaryNorm(steps, 16), cmap=colors.ListedColormap(shades))
    axis = fig.add_axes([(width - 0.5) / width, (middle - 0.9) / height, 0.1 / width, 1.8 / height])
    bar = fig.colorbar(scale, cax=axis)
    bar.outline.set_visible(False)
    bar.set_ticks([-4, -2, 0, 2, 4])
    bar.minorticks_off()
    bar.ax.tick_params(labelsize=7.4, colors=_SOFT, length=0)
    bar.ax.set_title("ε", fontsize=9, color=_SOFT, pad=4)


def _summary_panel(fig, corner, d, limits, min_percent, weighted):
    """Draw one model with its lower left corner at the given position in inches."""
    width, height = fig.get_size_inches()
    x0, y0 = corner
    far, top, widest, order = limits

    def put(x, y, content, **style):
        fig.text((x0 + x) / width, (y0 + y) / height, content, va="center", **style)

    table = d.summary().set_index("statistic")
    put(0, 4.39, f"Model {d.model}", fontsize=11.5, weight="bold", color=_INK)
    level = f"{_measure(d.period)} = {d.iml_g:.3f} g"
    put(1.22 if len(d.model) > 2 else 1.05, 4.39, level, fontsize=11, color=_INK)
    note = f"True return period: {1 / d.total_rate:,.0f} years"
    if weighted is not None and d.basis == "rate":
        note += (
            f"    ·    2011 weighted SA: {weighted[0]:.3f} g, "
            f"true return period {weighted[1]:,.0f} years"
        )
    put(0, 4.14, note, fontsize=8.8, color=_SOFT)
    pair, triple = table.loc["mode_mag_dist"], table.loc["mode_mag_dist_eps"]
    if np.isfinite(triple.epsilon):
        epsilon = f"{triple.epsilon:g}"
    elif np.isfinite(triple.epsilon_low):
        epsilon = f"> {triple.epsilon_low:g}"
    else:
        epsilon = f"< {triple.epsilon_high:g}"
    groups = [
        (
            2.62,
            "Mode, M–R",
            [
                (0, "Magnitude", f"{pair.mw:.1f}"),
                (0.72, "Distance", f"{pair.distance_km:.0f} km"),
                (1.32, "Share", f"{100 * pair.contribution:.1f}%"),
            ],
        ),
        (
            4.62,
            "Mode, M–R–ε",
            [
                (0, "Magnitude", f"{triple.mw:.1f}"),
                (0.72, "Distance", f"{triple.distance_km:.0f} km"),
                (1.32, "Epsilon", epsilon),
                (1.92, "Share", f"{100 * triple.contribution:.1f}%"),
            ],
        ),
    ]
    if "mean_source" in table.index:
        mean = table.loc["mean_source"]
        entries = [
            (0, "Magnitude", f"{mean.mw:.1f} ± {mean.mw_std:.1f}"),
            (0.78, "Distance", f"{mean.distance_km:.0f} ± {mean.distance_std_km:.0f} km"),
            (1.72, "Epsilon", f"{mean.epsilon:.1f} ± {mean.epsilon_std:.1f}"),
        ]
        groups.insert(0, (0, "Mean source", entries))
    for x, heading, entries in groups:
        put(x, 3.84, heading, fontsize=8.6, weight="bold", color=_INK)
        for dx, label, value in entries:
            put(x + dx, 3.64, label, fontsize=7.6, color=_SOFT)
            put(x + dx, 3.44, value, fontsize=9.6, color=_INK)
    ends = [x0 / width, (x0 + _WIDE - 0.25) / width]
    fig.add_artist(plt.Line2D(ends, [(y0 + 3.26) / height] * 2, color=_HAIR, lw=1))
    box = [(x0 + 1.18) / width, (y0 + 0.42) / height, 1.75 / width, 2.62 / height]
    _source_shares(fig.add_axes(box), d, widest, order)
    box = [(x0 + 3.08) / width, (y0 + 0.03) / height, 3.95 / width, 3.36 / height]
    ax = fig.add_axes(box, projection="3d", facecolor="none")
    return _columns(ax, d, far, top, min_percent)


def _source_shares(ax, d, widest, order):
    """Horizontal bars by tectonic type, split by zone or by catalogue depth class."""
    data = d.source_contributions()
    data = data[data.fraction > 0]
    share = data.groupby("group").fraction.sum()
    share = share.reindex([k for k in order if k in share.index])
    main, rest = share[share >= 0.005], share[share < 0.005].sum()
    count = max(len(main) + (rest >= 5e-4), 3)
    unit = count / 6
    label = {"fontsize": 8, "color": _INK, "va": "center"}
    for i, group in enumerate(main.index):
        parts = data[(data.group == group) & (data.fraction >= 5e-4)]
        parts = parts.sort_values("fraction", ascending=False)
        color = _AREA if parts.branch.iloc[0] == "Area" else _CATALOGUE
        left = 0.0
        for value in 100 * parts.fraction:
            gap = min(0.007 * widest, 0.4 * value) if len(parts) > 1 else 0
            ax.barh(i, value - gap, left=left, height=0.5 * unit, color=color, lw=0)
            left += value
        ax.text(100 * main[group] + 0.03 * widest, i, f"{100 * main[group]:.1f}%", **label)
        name = SOURCE_NAMES.get(group, group).replace("Transition / intraplate", "Transition")
        side = {"ha": "right", "va": "center"}
        ax.text(-0.05 * widest, i - 0.15 * unit, name, fontsize=8.2, color=_INK, **side)
        zones = ", ".join(parts.source)
        ax.text(-0.05 * widest, i + 0.22 * unit, zones, fontsize=6.8, color=_SOFT, **side)
    if rest >= 5e-4:
        i = len(main)
        ax.barh(i, 100 * rest, height=0.5 * unit, color=_AREA, lw=0)
        ax.text(100 * rest + 0.03 * widest, i, f"{100 * rest:.1f}%", **label)
        ax.text(-0.05 * widest, i, "Other zones", ha="right", va="center", fontsize=8.2, color=_INK)
    ax.set(ylim=(count - 0.4, -0.6), xlim=(0, 1.24 * widest), yticks=[])
    ax.tick_params(labelsize=7.4, colors=_SOFT, length=0, pad=2)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.spines["left"].set_color("#c2c2c2")
    ax.grid(axis="x", color=_HAIR, lw=0.7)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(4))
    ax.set_xlabel("Contribution (%)", fontsize=7.6, color=_SOFT, labelpad=2)


def _columns(ax, d, far, top, min_percent):
    """Draw the stacked columns from back to front with only the faces a viewer can see.

    Matplotlib sorts 3D bars by their centres, which misplaces neighbouring columns. Return
    the share of the hazard held by the columns that are drawn.
    """
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    cube = 100 * d.fractions
    total = cube.sum(axis=-1)
    m, r, e = (np.array(v, dtype=float) for v in (d.mag_edges, d.distance_edges, d.epsilon_edges))
    for edges, low, high in ((m, 4.5, 8.5), (r, 0.0, 600.0), (e, -4.5, 4.5)):
        edges[0] = max(edges[0], low) if np.isfinite(edges[0]) else min(low, edges[1] - 0.01)
        edges[-1] = edges[-1] if np.isfinite(edges[-1]) else max(high, edges[-2] + 0.01)
    shades = plt.get_cmap("coolwarm")(colors.Normalize(-4, 4, clip=True)((e[:-1] + e[1:]) / 2))
    azimuth = -52
    towards = np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth))
    ax.computed_zorder = False
    cells = np.argwhere(total >= min_percent)
    depth = [m[i] / 4 * towards[0] + r[j] / far * towards[1] for i, j in cells]
    for rank, (i, j) in enumerate(cells[np.argsort(depth, kind="stable")]):
        a, b = 0.1 * (m[i + 1] - m[i]), 0.1 * (r[j + 1] - r[j])
        x0, x1, y0, y1 = m[i] + a, m[i + 1] - a, r[j] + b, r[j + 1] - b
        base, faces, face_colors, cap = 0.0, [], [], None
        for value, shade in zip(cube[i, j], shades):
            if value <= 0:
                continue
            z = base + value
            if value >= min(0.004 * top, 0.1 * total[i, j]):
                cap = shade
            faces.append([(x1, y0, base), (x1, y1, base), (x1, y1, z), (x1, y0, z)])
            faces.append([(x0, y0, base), (x1, y0, base), (x1, y0, z), (x0, y0, z)])
            face_colors += [shade * (0.74, 0.74, 0.74, 1), shade * (0.93, 0.93, 0.93, 1)]
            base = z
        faces.append([(x0, y0, base), (x1, y0, base), (x1, y1, base), (x0, y1, base)])
        face_colors.append(cap)
        ax.add_collection3d(
            Poly3DCollection(
                faces,
                facecolors=face_colors,
                edgecolors=(1, 1, 1, 0.5),
                linewidths=0.15,
                zsort="min",
                zorder=10 + rank,
            )
        )
    ax.set(xlim=(m[0], max(8.5, m[0] + 1)), ylim=(0, far), zlim=(0, top))
    ax.view_init(27, azimuth)
    ax.set_box_aspect((1.12, 1.12, 0.74), zoom=1.02)
    small = {"fontsize": 7.8, "color": _SOFT}
    measure = "Hypocentral" if d.distance == "r_hyp" else "Epicentral"
    ax.set_xlabel("Magnitude", labelpad=-6, **small)
    ax.set_ylabel(f"{measure} distance (km)", labelpad=-4, **small)
    ax.zaxis.set_rotate_label(False)
    ax.set_zlabel("Contribution (%)", labelpad=-7 if top > 2 else -6, rotation=90, **small)
    ax.tick_params(labelsize=7.2, colors=_SOFT, pad=-3)
    ax.tick_params(axis="z", pad=-0.5)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    for axis in (ax.yaxis, ax.zaxis):
        axis.set_major_locator(ticker.MaxNLocator(4, steps=[1, 2, 5, 10]))
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis.line.set_color("#c2c2c2")
        axis._axinfo["grid"].update(color=_HAIR, linewidth=0.6)
    return total[total >= min_percent].sum()
