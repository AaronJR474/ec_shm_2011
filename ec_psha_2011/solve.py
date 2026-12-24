"""Direct inversion of scenario exceedance rates, independent of the IML grid spacing."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import erfc, exp, pi, sqrt

import numpy as np
from numba import njit
from scipy.optimize import brentq
from threadpoolctl import threadpool_limits

from . import area, woo
from .ground_motion import motion
from .integrate import NORM, TAIL


def scenarios(spec, site, zone_ids, vs30, *, centres=False):
    """Yield GMM inputs with annual occurrence rates before hybrid weighting.

    For inversion, project SZ1 occurrence rates onto closest line distances.
    For deaggregation, retain the source centres and project probabilities back.
    The latter preserves the association of epsilon with rupture distance.
    """
    for n in zone_ids:
        zone = area.zones()[n]
        m, r, w, op = area.geometry(n, [site], spec)
        w = w.mean(axis=0)[0]
        if not w.any():
            continue
        if not centres:
            if op is not None:
                w = op.T @ w
                op = None
            use = w > 0
            m, r, w = m[use], r[use], w[use]
        for h, p in area.depths(n, spec):
            for name, weight in zone.branches:
                label = ("Area", f"SZ{n}", name, "area")
                yield 0, label, m, r, h, zone.rake, w * (weight * p), op
    if spec.hybrid:
        for b, j, bg, name, m, r, h, rates in woo.scenarios(site, spec):
            label = (
                ("Woo-Kanno", "Woo-Zhao")[b],
                ("shallow", "deep")[j],
                name,
                "background" if bg else "kernel",
            )
            yield b + 1, label, np.full(len(r), m), r, h, 0.0, rates, None


@njit(cache=True)
def _rate_derivative(log_x, mu, sigma, weights, truncated):
    """Return the rate and derivative with respect to ln acceleration."""
    total = slope = 0.0
    for i in range(len(weights)):
        u = (mu[i] - log_x) / sigma[i]
        if truncated:
            if u <= -3.0:
                continue
            if u >= 3.0:
                total += weights[i]
                continue
        p = 0.5 * erfc(-u / sqrt(2.0))
        factor = weights[i]
        if truncated:
            p -= TAIL
            factor /= NORM
        total += factor * p
        slope -= factor * exp(-0.5 * u * u) / (sqrt(2 * pi) * sigma[i])
    return total, slope


def _root(components, curve, log_levels, target):
    """Safeguarded Newton solve in log space. A grid estimate only seeds the iteration."""

    def evaluate(x):
        """Evaluate the weighted rate and its derivative at log acceleration x."""
        value = deriv = 0.0
        for weight, args in components:
            if weight:
                v, d = _rate_derivative(x, *args)
                value += weight * v
                deriv += weight * d
        return value, deriv

    # The finite domain of a requested curve also bounds its tabulated solutions.
    if curve[0] < target * (1 - 1e-12) or curve[-1] > target * (1 + 1e-12):
        return np.nan
    i = min(max(np.count_nonzero(curve > target), 1), len(curve) - 1)
    a, b = log_levels[i - 1 : i + 1]
    x = (a + b) * 0.5
    if curve[i - 1] > curve[i] > 0:
        x = a + (b - a) * np.log(target / curve[i - 1]) / np.log(curve[i] / curve[i - 1])
    for _ in range(8):
        value, slope = evaluate(x)
        if abs(value / target - 1) <= 2.0e-11:
            return np.exp(x)
        if value > target:
            a = x
        else:
            b = x
        nxt = x - value * np.log(value / target) / slope if slope < 0 and value > 0 else np.nan
        x = nxt if a < nxt < b else 0.5 * (a + b)
    x = brentq(lambda v: evaluate(v)[0] - target, log_levels[0], log_levels[-1], xtol=1e-13)
    if abs(evaluate(x)[0] / target - 1) > 1.0e-9:
        raise ArithmeticError("Direct hazard inversion failed the target rate check.")
    return np.exp(x)


def _site(job, spec, zone_ids, periods, targets, levels):
    """Evaluate each GMM once per period block, then solve branches and rate sum."""
    coord, vel, curves = job
    nb = len(curves)
    weights = spec.weights[:nb]
    out = np.empty((nb + 1, len(targets), len(periods)))
    effective = np.full(out.shape[1:], np.nan)
    log_levels = np.log(levels)
    with threadpool_limits(limits=1, user_api="blas"):
        paths = list(scenarios(spec, coord, zone_ids, vel))
        # Cap temporary memory for the 46 distinct depths of the volcanic arc.
        for start in range(0, len(periods), 6):
            ts = periods[start : start + 6]
            pieces = [[] for _ in range(nb)]
            for j, label, m, r, h, rake, w, _ in paths:
                mu, sd = motion(label[2], ts, m, r, h, rake, spec, vel)
                pieces[j].append((mu, sd, w))
            blocks = []
            for items in pieces:
                if items:
                    mu, sd, w = zip(*items)
                    blocks.append((np.hstack(mu), np.hstack(sd), np.concatenate(w)))
                else:
                    empty = np.empty((len(ts), 0))
                    blocks.append((empty, empty, np.empty(0)))
            del pieces
            for k in range(len(ts)):
                pos = start + k
                args = [(u[k], s[k], w, j == 0) for j, (u, s, w) in enumerate(blocks)]
                mean = np.asarray(weights) @ curves[:, pos]
                for t, target in enumerate(targets):
                    for j in range(nb):
                        out[j, t, pos] = _root([(1.0, args[j])], curves[j, pos], log_levels, target)
                    out[-1, t, pos] = (
                        out[0, t, pos]
                        if nb == 1
                        else _root(list(zip(weights, args)), mean, log_levels, target)
                    )
                    if nb == 1:
                        if np.isfinite(out[0, t, pos]):
                            effective[t, pos] = 1 / target
                    elif np.isfinite(out[:-1, t, pos]).all():
                        xw = np.dot(weights, out[:-1, t, pos])
                        rate = sum(
                            w * _rate_derivative(np.log(xw), *arg)[0] for w, arg in zip(weights, args)
                        )
                        if rate > 0:
                            effective[t, pos] = 1 / rate
    return out, effective


def solve_spectra(result, *, progress=None):
    """Solve each branch and the weighted rate at every site, period and return period."""
    jobs = zip(result.coords, result.vs30, result.annual_rates.transpose(1, 0, 2, 3))
    solve = partial(
        _site,
        spec=result.spec,
        zone_ids=result.zone_ids,
        periods=result.periods_s,
        targets=1 / result.return_periods_yr,
        levels=result.iml_g,
    )

    def collect(solutions):
        # Report completed sites from the parent, including with process workers.
        rows = []
        for i, solved in enumerate(solutions, 1):
            rows.append(solved)
            if progress:
                progress(result.model, "spectra", i, len(result.coords))
        ordinates, effective = zip(*rows)
        result.__dict__["_effective"] = np.stack(effective)
        return np.stack(ordinates, axis=1)

    if result.workers > 1 and len(result.coords) > 1:
        with ProcessPoolExecutor(min(result.workers, len(result.coords))) as pool:
            return collect(pool.map(solve, jobs))
    return collect(map(solve, jobs))
