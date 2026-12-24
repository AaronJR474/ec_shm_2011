"""Epistemic rate quantiles at a common acceleration."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from . import area, integrate


def fractiles(q, site, period, iml_g, probabilities, samples, seed):
    """Sample independent zone choices, then mix with the two discrete Woo rates.

    This is an interpretation of the tree. The first two moments are evaluated
    analytically. Only the quantiles depend on the simulation and its seed.
    """
    p = np.atleast_1d(np.asarray(probabilities, dtype=float))
    if p.ndim != 1 or not len(p) or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Supply probabilities between zero and one.")
    if not isinstance(samples, (int, np.integer)) or samples < 1:
        raise ValueError("samples must be a positive integer.")
    if not isinstance(site, (int, np.integer)) or not 0 <= site < len(q.coords):
        raise ValueError("Choose a valid site index.")
    if period not in q.periods_s or not np.isfinite(iml_g) or iml_g <= 0:
        raise ValueError("Use a stored period and a positive, finite acceleration in g.")
    rng = np.random.default_rng(seed)
    rates = np.zeros(samples)
    mean = variance = 0.0
    args = (q.spec, [period], np.log([iml_g]), q.vs30[site])
    with threadpool_limits(limits=1, user_api="blas"):
        for n in q.zone_ids:
            task = n, area.depths(n, q.spec)
            _, values = integrate.area_block(task, q.coords[site : site + 1], *args)
            values = values.ravel()
            w = np.repeat([b / 2 for _, b in area.zones()[n].branches], 2)
            avg = w @ values
            variance += w @ (values - avg) ** 2
            mean += avg
            rates += rng.choice(values, size=samples, p=w)
        mass = np.full(samples, q.weights[0] / samples)
        if q.spec.hybrid:
            woo = integrate.woo_site(q.coords[site], *args).sum(axis=1).ravel()
            branches = np.r_[mean, woo]
            mean = q.weights @ branches
            variance = q.weights[0] * variance + q.weights @ (branches - mean) ** 2
            rates, mass = np.r_[rates, woo], np.r_[mass, q.weights[1:]]
    order = rates.argsort()
    cumulative = mass[order].cumsum()
    x = rates[order[np.searchsorted(cumulative / cumulative[-1], p)]]
    return pd.DataFrame(
        {
            "probability": p,
            "rate": x,
            "reciprocal_yr": np.divide(1.0, x, out=np.full_like(x, np.inf), where=x > 0),
            "mean_rate": mean,
            "total_rate_variance": variance,
            "iml_g": iml_g,
            "period": period,
            "site": site,
            "model": q.model,
            "samples": samples,
            "seed": seed,
        }
    )
