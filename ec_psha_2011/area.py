"""Area-source quadrature. Distances are in km and the zone rates are annual."""

from functools import lru_cache

import numpy as np
from scipy.sparse import block_diag, csr_matrix
from shapely import contains_xy

from .constants import haversine_km
from .ground_motion import motion
from .models import arc_depths, edge_shift, zones

RADII = np.arange(501, dtype=float)


def recurrence(zone, upper):
    """Integrate bounded Gutenberg–Richter over 0.1 Mw cells, preserving N(Mw ≥ 4.5)."""
    edges = np.linspace(4.5, upper, round(10 * (upper - 4.5)) + 1)
    survival = 10 ** (-zone.b * (edges - 4.5))
    rates = 10 ** (zone.a - 4.5 * zone.b) * (-np.diff(survival)) / (1 - survival[-1])
    return np.round(edges[:-1] + 0.05, 2), rates


def radial_mass(zone, sites):
    """Interpolate each 2 km source cell to adjacent radial nodes before the GMM sum."""
    p = zone.polygon
    x0, y0, x1, y1 = p.bounds
    dy = 2 / 111.195
    dx = dy / np.cos(np.radians((y0 + y1) * 0.5))
    x, y = np.meshgrid(np.arange(x0 + dx / 2, x1, dx), np.arange(y0 + dy / 2, y1, dy))
    inside = contains_xy(p, x, y)
    lon, lat = x[inside], y[inside]
    mass = np.cos(np.radians(lat))
    mass /= mass.sum()
    rows = []
    for lo, la in sites:
        d = haversine_km(lo, la, lon, lat)
        keep = d < 500 - 1e-9
        k = d[keep].astype(int)
        f = d[keep] - k
        q = mass[keep]
        rows.append(
            np.bincount(k, weights=q * (1 - f), minlength=501)
            + np.bincount(k + 1, weights=q * f, minlength=501)
        )
    return np.array(rows)


@lru_cache(1)
def line_operator(mags):
    """P(Rjb node | Mw, epicentral node) averaged over 24 equally likely orientations.

    Wells & Coppersmith (1994), all-mechanism subsurface length. Each row is
    stochastic. The transpose sends the epicentral masses to effective radii.
    """
    theta = np.pi / 2 * (np.arange(24) + 0.5) / 24
    r = RADII[:, None]
    row = np.repeat(np.arange(len(r)), len(theta))
    matrices = []
    for m in mags:
        length = 10 ** (-2.44 + 0.59 * m)
        x = np.hypot(r * np.sin(theta), np.maximum(r * np.cos(theta) - 0.5 * length, 0)).ravel()
        k = x.astype(int)
        f = x - k
        matrices.append(
            csr_matrix(
                (np.r_[1 - f, f] / len(theta), (np.tile(row, 2), np.r_[k, np.minimum(k + 1, 500)])),
                shape=(501, 501),
            )
        )
    return block_diag(matrices, format="csr")


def depths(number, model):
    """Keep published zone labels fixed when integrating over alternative SZ1 depths."""
    if number == 1 and model.sz1 == "empirical_line":
        return arc_depths()
    return ((zones()[number].depth, 1.0),)


def geometry(number, sites, model):
    """Return magnitudes, epicentral nodes, occurrence rates and optional line transform."""
    z = zones()[number]
    _, low = recurrence(z, z.limits[0])
    m, rates = recurrence(z, z.limits[1])
    rates = np.stack([np.pad(low, (0, len(m) - len(low))), rates])
    # Moving the fitted abscissae from centres to lower edges changes only
    # the intercept. Apply the same factor to both bounded distributions.
    if model.recurrence == "class_edge":
        rates *= 10 ** (-z.b * edge_shift(number))
    mass = radial_mass(z, sites)
    line = number == 1 and model.sz1 == "empirical_line"
    keep = np.ones(501, bool) if line else mass.sum(axis=0) > 0
    r = RADII[keep]
    weights = (rates[:, None, :, None] * mass[None, :, None, keep]).reshape(2, len(sites), -1)
    operator = line_operator(tuple(m)) if line else None
    return np.repeat(m, len(r)), np.tile(r, len(m)), weights, operator


def ground_motions(number, model, periods, m, r, depth_group, vs30=None):
    """Yield one GMM/depth block at a time so spectra and deaggregation share inputs."""
    z = zones()[number]
    for h, prob in depth_group:
        for name, _ in z.branches:
            mu, sig = motion(name, periods, m, r, h, z.rake, model, vs30)
            yield name, h, prob, mu, sig
