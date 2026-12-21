"""Integrate conditional ground motions over occurrence rates."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from . import area, woo
from .ground_motion import motion

TAIL = ndtr(-3.0)
NORM = 1 - 2 * TAIL


def accumulate(out, weights, mu, sig, log_levels, truncated):
    """Accumulate one block of annual rates, limiting memory to one period."""
    for j, (u, s) in enumerate(zip(mu, sig)):
        p = (u[:, None] - log_levels) / s[:, None]
        ndtr(p, out=p)
        if truncated:
            p -= TAIL
            p /= NORM
            np.clip(p, 0, 1, out=p)
        out[..., j, :] += weights @ p


def area_block(task, sites, model, periods, log_levels, vs30=None):
    """Evaluate one zone or a subset of its depth support."""
    number, group = task
    m, r, weights, operator = area.geometry(number, sites, model)
    branches = [name for name, _ in area.zones()[number].branches]
    out = np.zeros((len(branches), 2, len(sites), len(periods), len(log_levels)))
    if weights.any():
        if operator is not None:
            weights = np.stack([(operator.T @ w.T).T for w in weights])
            # Drop only zero-mass radial nodes after projecting the line rupture.
            # Geometry and the deaggregation operator retain the full 501-node grid.
            used = weights.any(axis=(0, 1))
            m, r, weights = m[used], r[used], weights[:, :, used]
        for name, _, w, mu, sig in area.ground_motions(number, model, periods, m, r, group, vs30):
            accumulate(out[branches.index(name)], weights * w, mu, sig, log_levels, True)
    return number, out


def woo_site(site, model, periods, log_levels, vs30=None):
    """Keep shallow and deep rates separate within each catalogue branch."""
    out = np.zeros((2, 2, len(periods), len(log_levels)))
    for b, j, _, name, m, r, h, rates in woo.scenarios(site, model):
        mu, sig = motion(name, periods, m, r, h, 0.0, model, vs30)
        accumulate(out[b, j], rates, mu, sig, log_levels, False)
    return out


def _limit_threads():
    threadpool_limits(limits=1, user_api="blas")


def integrate(sites, model, numbers, periods, levels, workers, vs30=None):
    """Parallelise by zone/depth and then site. Combine partial sums in input order."""
    tasks = []
    for n in numbers:
        hs = area.depths(n, model)
        groups = min(workers, len(hs))
        tasks.extend((n, hs[k::groups]) for k in range(groups))
    common = {"model": model, "periods": periods, "log_levels": np.log(levels), "vs30": vs30}
    run_area = partial(area_block, sites=sites, **common)
    run_woo = partial(woo_site, **common)
    result = np.zeros((len(numbers), len(sites), len(periods), len(levels)))
    variances = np.zeros_like(result)
    cat = None
    with threadpool_limits(limits=1, user_api="blas"):
        pool = ProcessPoolExecutor(workers, initializer=_limit_threads) if workers > 1 else None
        try:
            dispatch = pool.map if pool else map
            # Integrate depths inside each GMM/Mmax path before computing its variance.
            pieces = iter(dispatch(run_area, tasks))
            for i, n in enumerate(numbers):
                count = sum(task[0] == n for task in tasks)
                _, paths = next(pieces)
                for _ in range(count - 1):
                    paths += next(pieces)[1]
                w = np.array([p for _, p in area.zones()[n].branches])[:, None, None, None, None] / 2
                result[i] = (paths * w).sum((0, 1))
                variances[i] = ((paths - result[i]) ** 2 * w).sum((0, 1))
            if model.hybrid:
                cat = np.stack(list(dispatch(run_woo, sites)), axis=2)
        finally:
            if pool:
                pool.shutdown(cancel_futures=True)
    return result, cat, variances
