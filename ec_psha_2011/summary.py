"""Conditional moments and modal cells of the annual exceedance rate."""

import numpy as np
from scipy.special import ndtr

NAMES = ("mean_source", "mode_mag_dist", "mode_mag_dist_eps")
COLUMNS = (
    "mw",
    "distance_km",
    "epsilon",
    "mw_std",
    "distance_std_km",
    "epsilon_std",
    "contribution",
    "mw_low",
    "mw_high",
    "distance_low_km",
    "distance_high_km",
    "epsilon_low",
    "epsilon_high",
)
MOMENTS = "mw,mw2,distance_km,distance_km2,epsilon,epsilon2"


def moments(z, truncated, weights, mag, distance, operator):
    """Integrate six raw moments before binning, weighted by the exceedance rate.

    The normal integrals of e and e² on [a,b] are φ(a)−φ(b) and
    P(a<e<b)+aφ(a)−bφ(b). For a line rupture project these integrals
    back to the centres before evaluating magnitude and distance.
    """
    a = z.clip(-3, 3) if truncated else z
    phi = np.exp(-0.5 * a**2) / np.sqrt(2 * np.pi)
    p = ndtr(-a)
    if truncated:
        tail = ndtr(-3.0)
        top = np.exp(-4.5) / np.sqrt(2 * np.pi)
        p = p - tail
        first, second = phi - top, p + a * phi - 3 * top
        weights = weights / (1 - 2 * tail)
    else:
        first, second = phi, p + a * phi
    if operator is not None:
        p, first, second = (operator @ np.column_stack((p, first, second))).T
    w = weights * p
    return np.array(
        [w @ mag, w @ (mag**2), w @ distance, w @ (distance**2), weights @ first, weights @ second]
    )


def statistics(cube, edges, raw):
    """Return the exact conditional moments and the highest-mass 2-D and 3-D bins.

    Ties use the first cell in magnitude, distance, epsilon order. An open
    interval has no finite midpoint. Its bounds and probability are retained.
    """
    total = cube.sum()
    rows = np.full((len(NAMES), len(COLUMNS)), np.nan)
    if raw is not None:
        mean, second = np.asarray(raw).reshape(3, 2).T / total
        rows[0, :3] = mean
        rows[0, 3:6] = np.sqrt(np.maximum(0, second - mean**2))
    for row, array in zip(rows[1:], (cube.sum(axis=-1), cube)):
        idx = np.unravel_index(array.argmax(), array.shape)
        row[6] = array[idx] / total
        for j, k in enumerate(idx):
            lo, hi = edges[j][k : k + 2]
            row[7 + 2 * j : 9 + 2 * j] = (lo, hi)
            if np.isfinite([lo, hi]).all():
                row[j] = (lo + hi) / 2
    return rows


def describe(dataset):
    """Label the last two dimensions for direct HDF5 readers."""
    dataset.attrs.update(
        statistics=",".join(NAMES),
        columns=",".join(COLUMNS),
        contribution="fraction of the total annual exceedance rate",
    )
