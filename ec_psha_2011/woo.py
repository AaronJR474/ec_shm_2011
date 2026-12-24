"""Catalogue seismicity in a 300 km window about each site.

Use 10 km cells. Each event contributes the density
(1 + r²/H²)^(-3/2) / (2πH²) per km², multiplied by 100 km², its magnitude
probability and the inverse observation duration in years. H² includes
epicentral variance. The finite grid does not redistribute the omitted tail.
Lai et al. (2011), Table 5.10, separates the deep groups at depth >30 km
for Kanno and >=50 km for Zhao. Both use the complete Appendix A catalogue.
"""

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr

from .models import catalogue

EDGES = np.arange(4.5, 8.51, 0.5)
YEARS = 2010 - np.array([1960, 1950, 1950, 1910, 1810, 1810, 1690, 1530])
_X, _Y = np.meshgrid(np.arange(-300, 301, 10), np.arange(-300, 301, 10))
NODES = np.column_stack([_X.ravel(), _Y.ravel()])
NODES = NODES[np.linalg.norm(NODES, axis=1) <= 300]
EPI = np.linalg.norm(NODES, axis=1)


def bandwidth(ev):
    """Fit ln H from within-group nearest-neighbour distances, using 0.5 Mw groups."""
    d = cdist(ev[["x", "y"]], ev[["x", "y"]])
    np.fill_diagonal(d, np.inf)
    obs = []
    for m in EDGES:
        k = np.flatnonzero((ev.mw >= m - 0.25) & (ev.mw < m + 0.25 + (1e-9 if m == 8.5 else 0)))
        if len(k) >= 2:
            v = d[np.ix_(k, k)].min(1).mean()
            if v > 0:
                obs.append((m, v))
    if len(obs) < 2:
        return 0.5773, 0.761  # Port of Spain example
    slope, intercept = np.polyfit(np.array(obs)[:, 0], np.log(np.array(obs)[:, 1]), 1)
    return np.exp(intercept), slope


def background(mw, peak):
    """Return (upper magnitude, annual rate) pairs above the local maximum.

    Fit cumulative annual counts to complete observations. Represent each
    0.25-wide band by its upper edge. The caller distributes the band rate
    over all nodes. Return no bands for fewer than five observations, fewer
    than two supported thresholds or a non-decreasing recurrence fit.
    """
    counts = np.histogram(mw, EDGES)[0] / YEARS
    cum = np.cumsum(counts[::-1])[::-1]
    use = cum > 0
    if use.sum() < 2 or len(mw) < 5:
        return []
    slope, a = np.polyfit(EDGES[:-1][use], np.log10(cum[use]), 1)
    if slope >= -1e-12:
        return []
    edges = peak + np.array([0, 0.25, 0.5])
    survival = 10 ** (slope * (edges - 4.5))
    rates = 10 ** (a + slope * 4.5) * (-np.diff(survival)) / (1 - survival[-1])
    return list(zip(edges[1:], rates))


def depth_grid(d, h, radius, fallback):
    """IDW depth at each node. Extend the search only at unsupported nodes."""
    w = 1 / np.maximum(d, 1.0)
    limited = np.where(d <= radius, w, 0.0)
    denom = limited.sum(axis=1)
    absent = denom == 0
    depth = (limited * h).sum(axis=1) / np.maximum(denom, 1e-12)
    if fallback == "regional":
        depth[absent] = (w[absent] @ h) / w[absent].sum(axis=1)
    elif fallback == "deep5":
        ids = np.argsort(d[absent], axis=1, kind="stable")[:, :5]
        wt = np.take_along_axis(w[absent], ids, axis=1)
        depth[absent] = (wt * h[ids]).sum(axis=1) / wt.sum(axis=1)
    elif fallback == "nearest":
        depth[absent] = h[d[absent].argmin(axis=1)]
    else:
        raise ValueError("Unknown Woo depth convention")
    return np.maximum(1.0, depth)


def node_rates(ev, d, include_background, screen=False):
    """Yield (magnitude, rate vector in yr⁻¹, background flag) without renormalising tails."""
    mw = ev.mw.to_numpy()
    year = ev.yr.to_numpy()
    depth = ev.dep.to_numpy()
    peak = mw.max()
    duration = YEARS[np.clip(np.searchsorted(EDGES, mw, side="right") - 1, 0, 7)]
    sm = np.select(
        [year < 1900, year < 1997, ev.src.str.contains("CMT", na=False)], [0.5, 0.25, 0.1], default=0.18
    )
    sx = np.select(
        [year < 1900, year < 1964, year < 1976],
        [np.where(depth >= 50, 40.0, 30.0), 20.0, 10.0],
        default=5.0,
    )
    c, slope = bandwidth(ev)
    h2 = (c * np.exp(slope * mw)) ** 2 + sx**2
    kernel = 100 * (0.5 / np.pi) / h2 * (1 + d**2 / h2) ** -1.5
    edges = np.linspace(4.5, 8.5, 41)
    mids = (edges[:-1] + edges[1:]) * 0.5
    q = np.diff(ndtr((np.minimum(peak, edges[:, None]) - mw) / sm), axis=0)
    q[np.abs(mids[:, None] - mw) > 0.5 + 1e-8] = 0.0
    if screen:
        # The event's reported magnitude determines its observation window.
        # Keep earlier records for bandwidth, depth, and the local maximum.
        q[:, year < 2010 - duration] = 0.0
    for m, row in zip(np.round(mids, 6), (q / duration) @ kernel.T):
        if row.any():
            yield m, row, False
    if include_background:
        # Both hybrids estimate background from complete observations.
        for m, rate in background(mw[year >= 2010 - duration], peak):
            yield round(float(m), 6), np.full(len(d), rate / len(d)), True


def scenarios(site, model):
    """Yield weighted node groups for Kanno/Zhao, shallow/deep and kernel/background."""
    lon, lat = site
    cat = catalogue()
    x = (cat.lon.to_numpy() - lon) * 111.32 * np.cos(np.radians(lat))
    y = (cat.lat.to_numpy() - lat) * 110.57
    local = cat.assign(x=x, y=y).loc[np.hypot(x, y) <= 300]
    if local.empty:
        raise ValueError(f"No catalogue events within 300 km of {site}.")
    for branch, deep, radius in [
        (0, local.dep > 30, (100.0, 50.0)),
        (1, local.dep >= 50, (75.0, 50.0)),
    ]:
        for j, flag in enumerate([~deep, deep]):
            ev = local[flag]
            if ev.empty:
                continue
            d = np.hypot(NODES[:, 0, None] - ev.x.to_numpy(), NODES[:, 1, None] - ev.y.to_numpy())
            fallback = model.empty_node_depth
            if fallback == "split":
                fallback = "deep5" if j else "regional"
            depth = depth_grid(d, ev.dep.to_numpy(), radius[j], fallback)
            all_nodes = np.ones(len(depth), bool)
            if branch == 0:
                groups = [("Kanno2006Deep" if j else "Kanno2006Shallow", all_nodes)]
            elif j:
                groups = [("ZhaoEtAl2006SSlab", all_nodes)]
            else:
                groups = [("ZhaoEtAl2006Asc", depth < 25), ("ZhaoEtAl2006SInter", depth >= 25)]
            for m, rates, bg in node_rates(ev, d, model.background_seismicity, model.screen_events):
                for name, k in groups:
                    if k.any():
                        yield branch, j, bg, name, m, EPI[k], depth[k], rates[k]
