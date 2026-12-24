"""Mean curves and spectra for many sites from tables shared across the region.

run_grid uses this module. It evaluates the same sources, equations and weights as calculate, in a
different order of summation.

Area sources. Every site uses the same exceedance probabilities at the 501 radial nodes of a zone.
    We sum them once over magnitude, depth, rupture orientation and GMM. Each site then needs only
    its radial source mass.
Woo. The standard deviation of the Kanno and Zhao equations depends on period alone. We collect the
    scenario rates on a 0.01 grid of ln median using four-point weights, then multiply once by the
    normal exceedance probabilities at the 68 levels.
Spectra. The target rate is solved on a six-point polynomial of ln rate against ln acceleration.
    The direct solver evaluates every scenario again at each trial acceleration.

tests/test_regional_tables.py compares the results with calculate. Use calculate for site terms, zone
selections, zone curves, variances and deaggregation.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from math import erf, erfc, exp, hypot, log, sqrt

import numba
import numpy as np
from numba import njit, prange
from openquake.hazardlib.imt import PGA, SA
from scipy.constants import g as GRAVITY
from scipy.special import ndtr
from shapely import contains_xy
from threadpoolctl import threadpool_limits

from . import area, woo
from .constants import LEVELS
from .ground_motion import Z_STD, Z_T, instance, kanno_coefficients, sd
from .hazard import _vector
from .integrate import NORM, TAIL
from .models import Model, catalogue, edge_shift, load_model, zones

DU, U0, NU = 0.01, -24.0, 3000  # grid of ln medians, with acceleration in g
BLOCK = 64  # sites held in memory at a time
ROOT2 = sqrt(2.0)


# ------------------------------------------------------------------------------------------- area sources
@njit(parallel=True, cache=True)
def _truncated(out, w, mu, sigma, lx, tail, norm):
    for i in prange(len(mu)):
        for k in range(len(lx)):
            u = (mu[i] - lx[k]) / sigma[i]
            if u <= -3.0:
                break
            out[i, k] += w if u >= 3.0 else w * (0.5 * (1 + erf(u / ROOT2)) - tail) / norm


def area_table(n, spec, periods, lx):
    """Annual exceedance rate per unit source mass at each epicentral node (501, period, level)."""
    z = zones()[n]
    _, low = area.recurrence(z, z.limits[0])
    m, high = area.recurrence(z, z.limits[1])
    rates = 0.5 * (np.pad(low, (0, len(m) - len(low))) + high)
    if spec.recurrence == "class_edge":
        rates = rates * 10 ** (-z.b * edge_shift(n))
    line = n == 1 and spec.sz1 == "empirical_line"
    operator = area.line_operator(tuple(m)) if line else None
    mags, radii = np.repeat(m, 501), np.tile(area.RADII, len(m))
    branch = dict(z.branches)
    p = np.zeros((len(periods), len(mags), len(lx)))
    for name, _, prob, mu, sigma in area.ground_motions(
        n, spec, periods, mags, radii, area.depths(n, spec)
    ):
        for j in range(len(periods)):
            _truncated(p[j], branch[name] * prob, mu[j], sigma[j], lx, TAIL, NORM)
    out = np.empty((501, len(periods), len(lx)))
    for j in range(len(periods)):
        q = operator @ p[j] if line else p[j]
        out[:, j] = np.einsum("m,mrx->rx", rates, q.reshape(len(m), 501, -1))
    return out


def source_cells(n):
    """The 2 km cells of area.radial_mass, in radians, with normalised mass."""
    p = zones()[n].polygon
    x0, y0, x1, y1 = p.bounds
    dy = 2 / 111.195
    dx = dy / np.cos(np.radians((y0 + y1) * 0.5))
    x, y = np.meshgrid(np.arange(x0 + dx / 2, x1, dx), np.arange(y0 + dy / 2, y1, dy))
    inside = contains_xy(p, x, y)
    lon, lat = np.radians(x[inside]), np.radians(y[inside])
    return lon, lat, np.cos(lat) / np.cos(lat).sum()


@njit(parallel=True, cache=True)
def radial_mass(site_lon, site_lat, lon, lat, cos_lat, mass, start):
    """Split each source cell between adjacent 1 km nodes (site, zone, node)."""
    out = np.zeros((len(site_lon), len(start) - 1, 501))
    for i in prange(len(site_lon)):
        la, lo = np.radians(site_lat[i]), np.radians(site_lon[i])
        c = np.cos(la)
        for z in range(len(start) - 1):
            for k in range(start[z], start[z + 1]):
                a = np.sin((lat[k] - la) / 2) ** 2 + c * cos_lat[k] * np.sin((lon[k] - lo) / 2) ** 2
                d = 2 * 6371.0 * np.arcsin(np.sqrt(min(max(a, 0.0), 1.0)))
                if d < 500 - 1e-9:
                    j = int(d)
                    out[i, z, j] += mass[k] * (1 - (d - j))
                    out[i, z, j + 1] += mass[k] * (d - j)
    return out


# ------------------------------------------------------------------------------------------- Woo branches
def coefficients(spec, periods):
    """Kanno shallow/deep and Zhao coefficients in natural logs of g, with total sigma."""
    k = np.zeros((2, len(periods), 4))
    z = np.zeros((len(periods), 9))
    sigma = np.zeros((3, len(periods)))
    ln10, unit = np.log(10), np.log(100 * GRAVITY)
    asc, inter, slab = (instance("ZhaoEtAl2006" + s) for s in ("Asc", "SInter", "SSlab"))
    for i, t in enumerate(periods):
        for j, name in enumerate(("Kanno2006Shallow", "Kanno2006Deep")):
            a, b, c, d, s = kanno_coefficients(name, t, spec.kanno_coefficients)
            k[j, i] = a * ln10, b * ln10, c * ln10 - unit, d
            sigma[j, i] = s * ln10
        imt = SA(t) if t else PGA()
        c, s = asc.COEFFS_ASC[imt], slab.COEFFS_SSLAB[imt]
        z[i, :5] = c["a"], c["b"], c["c"], c["d"], c["e"]
        z[i, 5:] = c["C1"] - unit, inter.COEFFS_SINTER[imt]["SI"], s["SS"], s["SSL"]
        sigma[2, i] = sd(imt, Z_T, Z_STD)
    return k, z, sigma


def catalogue_arrays():
    """Event inputs of woo.node_rates. The last array flags events in the complete period."""
    c = catalogue()
    lon, lat, depth, mw = (c[k].to_numpy(float) for k in ("lon", "lat", "dep", "mw"))
    year = c.yr.to_numpy()
    duration = woo.YEARS[np.clip(np.searchsorted(woo.EDGES, mw, side="right") - 1, 0, 7)].astype(float)
    cmt = c.src.str.contains("CMT", na=False)
    sm = np.select([year < 1900, year < 1997, cmt], [0.5, 0.25, 0.1], default=0.18)
    early = np.where(depth >= 50, 40.0, 30.0)
    sx = np.select([year < 1900, year < 1964, year < 1976], [early, 20.0, 10.0], default=5.0)
    return lon, lat, depth, mw, duration, sm, sx**2, year >= 2010 - duration


@njit(cache=True)
def _phi(x):
    return 0.5 * erfc(-x / ROOT2)


@njit(cache=True)
def _group(x, y, dep, mw, dur, sm, sx2, complete, radius, nx, ny, years):
    """Depths, magnitudes and annual rates at the Woo nodes for one depth group.

    The first axis of depth is the fallback at unsupported nodes, nearest event then regional.
    The first axis of rate is the event screen, all events then complete events.
    """
    ne, nn = len(mw), len(nx)
    gm, gv, ng = np.zeros(9), np.zeros(9), 0
    for e in range(9):
        lower = 4.25 + 0.5 * e
        upper = lower + 0.5 + (1e-9 if e == 8 else 0.0)
        total, count = 0.0, 0
        for i in range(ne):
            if not lower <= mw[i] < upper:
                continue
            best = np.inf
            for j in range(ne):
                if j != i and lower <= mw[j] < upper:
                    best = min(best, (x[i] - x[j]) ** 2 + (y[i] - y[j]) ** 2)
            count += 1
            total += sqrt(best)
        if count >= 2 and total > 0:
            gm[ng], gv[ng] = 4.5 + 0.5 * e, log(total / count)
            ng += 1
    if ng < 2:
        band, slope = 0.5773, 0.761
    else:
        a, b = gm[:ng].mean(), gv[:ng].mean()
        slope = ((gm[:ng] - a) * (gv[:ng] - b)).sum() / ((gm[:ng] - a) ** 2).sum()
        band = exp(b - slope * a)

    peak = mw.max()
    q = np.zeros((40, ne))
    first, last = np.zeros(ne, np.int64), np.zeros(ne, np.int64)
    h2, scale = np.zeros(ne), np.zeros(ne)
    for i in range(ne):
        for k in range(40):
            if abs(4.55 + 0.1 * k - mw[i]) > 0.5 + 1e-8:
                continue
            high = _phi((min(peak, 4.6 + 0.1 * k) - mw[i]) / sm[i])
            q[k, i] = (high - _phi((min(peak, 4.5 + 0.1 * k) - mw[i]) / sm[i])) / dur[i]
        used = np.flatnonzero(q[:, i])
        if len(used):
            first[i], last[i] = used[0], used[-1] + 1
        h2[i] = (band * exp(slope * mw[i])) ** 2 + sx2[i]
        scale[i] = 100 * 0.15915494309189535 / h2[i]

    rate, depth = np.zeros((2, 42, nn)), np.zeros((2, nn))
    d2, col = np.zeros(ne), np.zeros((2, 40))
    for n in range(nn):
        sw = sh = tw = th = 0.0
        best, nearest = np.inf, 0
        for i in range(ne):
            d2[i] = (nx[n] - x[i]) ** 2 + (ny[n] - y[i]) ** 2
        for i in range(ne):
            d = sqrt(d2[i])
            w = 1 / max(d, 1.0)
            if d <= radius:
                sw += w
                sh += w * dep[i]
            tw += w
            th += w * dep[i]
            if d < best:
                best, nearest = d, i
        depth[0, n] = max(1.0, sh / sw if sw > 0 else dep[nearest])
        depth[1, n] = max(1.0, sh / sw if sw > 0 else th / tw)
        col[:] = 0.0
        for i in range(ne):
            if last[i] > first[i]:
                u = 1 + d2[i] / h2[i]
                v = scale[i] / (u * sqrt(u))
                j = 1 if complete[i] else 0
                for k in range(first[i], last[i]):
                    col[j, k] += q[k, i] * v
        for k in range(40):
            rate[0, k, n] = col[0, k] + col[1, k]
            rate[1, k, n] = col[1, k]

    mags = np.zeros(42)
    mags[:40] = 4.55 + 0.1 * np.arange(40)
    counts, enough = np.zeros(8), 0
    for i in range(ne):
        if complete[i]:  # Appendix A starts at Mw 4.5.
            enough += 1
            counts[min(int((mw[i] - 4.5) / 0.5 + 1e-12), 7)] += 1
    cum, total = np.zeros(8), 0.0
    for k in range(7, -1, -1):
        total += counts[k] / years[k]
        cum[k] = total
    ns = (cum > 0).sum()
    if ns >= 2 and enough >= 5:
        xs, ys = 4.5 + 0.5 * np.arange(ns), np.log10(cum[:ns])
        a, b = xs.mean(), ys.mean()
        sl = ((xs - a) * (ys - b)).sum() / ((xs - a) ** 2).sum()
        if sl < -1e-12:
            s0, s1, s2 = (
                10 ** (sl * (peak - 4.5)),
                10 ** (sl * (peak - 4.25)),
                10 ** (sl * (peak - 4.0)),
            )
            f = 10 ** (b - sl * a + sl * 4.5) / (1 - s2) / nn
            mags[40], mags[41] = peak + 0.25, peak + 0.5
            rate[:, 40], rate[:, 41] = f * (s0 - s1), f * (s1 - s2)
    return depth, mags, rate


@njit(cache=True)
def _collect(hist, rate, u):
    """Spread each rate over the four nearest nodes of the ln median grid (cubic Lagrange weights)."""
    for i in range(len(rate)):
        r = rate[i]
        if r == 0.0:
            continue
        v = (u[i] - U0) / DU
        k = int(v)
        f = v - k
        a, b, c = f + 1, f - 1, f - 2
        p, q = r * f / 6, r * a * c / 2
        hist[k - 1] -= p * b * c
        hist[k] += q * b
        hist[k + 1] -= q * f
        hist[k + 2] += p * a * b


@njit(parallel=True, cache=True)
def woo_histograms(
    site_lon,
    site_lat,
    lon,
    lat,
    dep,
    mw,
    dur,
    sm,
    sx2,
    complete,
    flags,
    kanno,
    zhao,
    nx,
    ny,
    epi,
    years,
):
    """Rates by ln median (site, model, Kanno shallow | Kanno deep | Zhao, period, node).

    Each row of flags holds the depth fallback, event screen and background switch of one model.
    """
    nt, nn, nm = len(zhao), len(nx), len(flags)
    out = np.zeros((len(site_lon), nm, 3, nt, NU))
    every, none = np.arange(nn), np.arange(0)
    for s in prange(len(site_lon)):
        x = (lon - site_lon[s]) * 111.32 * np.cos(np.radians(site_lat[s]))
        y = (lat - site_lat[s]) * 110.57
        near = np.sqrt(x * x + y * y) <= 300
        u = np.zeros(nn)
        rrup, lr, hh = np.zeros((2, nn)), np.zeros((2, nn)), np.zeros((2, nn))
        for group in range(4):
            deep = group % 2 == 1
            below = (dep > 30) if group < 2 else (dep >= 50)
            use = near & (below if deep else ~below)
            if not use.any():
                continue
            radius = 50.0 if deep else (100.0 if group < 2 else 75.0)
            depth, mags, rate = _group(
                x[use],
                y[use],
                dep[use],
                mw[use],
                dur[use],
                sm[use],
                sx2[use],
                complete[use],
                radius,
                nx,
                ny,
                years,
            )
            for m in range(2):
                for n in range(nn):
                    rrup[m, n] = hypot(epi[n], depth[m, n])
                    lr[m, n] = log(rrup[m, n])
                    hh[m, n] = min(max(depth[m, n] - 15.0, 0.0), 110.0)
            top = np.array([42 if flags[m, 2] else 40 for m in range(nm)])
            differ = np.flatnonzero(depth[0] != depth[1])
            for t in range(nt):
                if group < 2:
                    for m in range(nm):
                        r, lnr, screen = rrup[flags[m, 0]], lr[flags[m, 0]], flags[m, 1]
                        a, b, c, d = kanno[m, group, t]
                        for k in range(top[m]):
                            if not rate[screen, k].any():
                                continue
                            am = a * mags[k] + c
                            e = d * 10 ** (0.5 * mags[k])
                            for n in range(nn):
                                u[n] = am + b * r[n] - (lnr[n] if d == 0.0 else log(r[n] + e))
                            _collect(out[s, m, group, t], rate[screen, k], u)
                    continue
                a, b, c, d, e, c1, si, ss, ssl = zhao[t]
                for k in range(42):
                    am, cm = a * mags[k] + c1, c * exp(d * mags[k])
                    held = -1
                    for m in range(nm):
                        h, screen = flags[m, 0], flags[m, 1]
                        if k >= top[m] or not rate[screen, k].any():
                            continue
                        # The hybrids share Zhao medians except where the fallback depths differ.
                        for n in every if held < 0 else (none if held == h else differ):
                            v = am + b * rrup[h, n] - log(rrup[h, n] + cm) + e * hh[h, n]
                            u[n] = v + (
                                ss + ssl * lr[h, n] if deep else (si if depth[h, n] >= 25 else 0.0)
                            )
                        held = h
                        _collect(out[s, m, 2, t], rate[screen, k], u)
    return out


# ------------------------------------------------------------------------------------------------ inversion
@njit(cache=True)
def _lagrange(x, xs, ys):
    total = 0.0
    for i in range(len(xs)):
        term = ys[i]
        for j in range(len(xs)):
            if j != i:
                term *= (x - xs[j]) / (xs[i] - xs[j])
        total += term
    return total


@njit(cache=True)
def _window(k, n):
    s = min(max(k - 3, 0), max(n - 6, 0))
    return s, min(s + 6, n)


@njit(parallel=True, cache=True)
def _solve(ln_rate, lx, ln_target, out):
    for i in prange(len(ln_rate)):
        n = 0
        while n < len(lx) and np.isfinite(ln_rate[i, n]):
            n += 1
        for j in range(len(ln_target)):
            k = 0
            while k < n and ln_rate[i, k] > ln_target[j]:
                k += 1
            if k == 0 or k >= n:
                out[i, j] = np.nan
                continue
            s, e = _window(k, n)
            a, b = lx[k - 1], lx[k]
            for _ in range(60):
                c = 0.5 * (a + b)
                if _lagrange(c, lx[s:e], ln_rate[i, s:e]) > ln_target[j]:
                    a = c
                else:
                    b = c
            out[i, j] = np.exp(0.5 * (a + b))


@njit(parallel=True, cache=True)
def _evaluate(ln_rate, lx, ln_x):
    out = np.empty(ln_x.shape)
    for i in prange(len(ln_rate)):
        n = 0
        while n < len(lx) and np.isfinite(ln_rate[i, n]):
            n += 1
        for j in range(ln_x.shape[1]):
            s, e = _window(np.searchsorted(lx, ln_x[i, j]), n)
            out[i, j] = _lagrange(ln_x[i, j], lx[s:e], ln_rate[i, s:e])
    return out


def invert(curves, lx, return_periods):
    """Accelerations at 1/R for curves (..., period, level). Return (..., return period, period)."""
    flat = curves.reshape(-1, curves.shape[-1])
    out = np.empty((len(flat), len(return_periods)))
    with np.errstate(divide="ignore"):
        _solve(np.log(flat), lx, -np.log(return_periods), out)
    return np.swapaxes(out.reshape(*curves.shape[:-1], len(return_periods)), -1, -2)


@dataclass(frozen=True)
class MeanHazard:
    """Mean curves and spectra of one model, with the attribute names and axes of Hazard."""

    spec: Model
    coords: np.ndarray
    periods_s: np.ndarray
    return_periods_yr: np.ndarray
    iml_g: np.ndarray
    mean_rate: np.ndarray
    weighted_sa: np.ndarray
    rate_uhs: np.ndarray
    effective_return_period_yr: np.ndarray
    solver: str = "tables"

    @property
    def model(self):
        return self.spec.name

    @property
    def modified(self):
        return self.spec.modified


@contextmanager
def _limited(threads):
    """Limit numba and BLAS to a number of threads, then restore the previous setting."""
    before = numba.get_num_threads()
    numba.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads, user_api="blas"):
            yield
    finally:
        numba.set_num_threads(before)


class Region:
    """Build the tables once, then call solve for any number of sites under the study convention."""

    def __init__(self, models, periods, return_periods, *, zone_rates=None, threads=1):
        self.periods = _vector(periods, "periods")
        if not np.all((self.periods == 0) | ((self.periods >= 0.075) & (self.periods <= 3.0))):
            raise ValueError("Use 0 for PGA or SA periods from 0.075 to 3 s.")
        self.returns = _vector(return_periods, "return periods", True)
        self.lx = np.log(LEVELS)
        self.threads = min(int(threads), numba.config.NUMBA_NUM_THREADS)
        self.specs = {name: load_model(name, zone_rates=zone_rates) for name in models}
        self.hybrids = [name for name, spec in self.specs.items() if spec.hybrid]
        for name in self.hybrids:
            if self.specs[name].empty_node_depth not in ("nearest", "regional"):
                raise ValueError("The split depth fallback is available in calculate only.")
        self.numbers = tuple(zones())
        cells = [source_cells(n) for n in self.numbers]
        self.start = np.r_[0, np.cumsum([len(c[0]) for c in cells])]
        self.cells = [np.concatenate([c[i] for c in cells]) for i in range(3)]
        with _limited(self.threads):
            self._tables()

    def _key(self, spec):
        """Settings that determine an area table. A hybrid shares the table of its area model."""
        return spec.zone_ids, spec.sz1, spec.kanno_coefficients, spec.recurrence

    def _tables(self):
        self.area = {}
        for spec in self.specs.values():
            if self._key(spec) not in self.area:
                empty = np.zeros((501, len(self.periods), len(self.lx)))
                parts = [
                    area_table(n, spec, self.periods, self.lx) if n in spec.zone_ids else empty
                    for n in self.numbers
                ]
                self.area[self._key(spec)] = np.stack(parts).reshape(len(parts) * 501, -1)
        if not self.hybrids:
            return
        self.events = catalogue_arrays()
        self.nodes = [
            np.ascontiguousarray(v, float)
            for v in (woo.NODES[:, 0], woo.NODES[:, 1], woo.EPI, woo.YEARS)
        ]
        u = U0 + DU * np.arange(NU)
        self.exceed, kanno, flags = {}, [], []
        for name in self.hybrids:
            spec = self.specs[name]
            k, self.zhao, sigma = coefficients(spec, self.periods)
            kanno.append(k)
            flags.append(
                (spec.empty_node_depth == "regional", spec.screen_events, spec.background_seismicity)
            )
            self.exceed[name] = []
            for group in sigma:
                # Medians more than nine sigma below the lowest level contribute nothing.
                lows = [max(int((self.lx[0] - 9 * s - U0) / DU), 0) for s in group]
                self.exceed[name].append(
                    [(i, ndtr((u[i:, None] - self.lx) / s)) for i, s in zip(lows, group)]
                )
        self.kanno, self.flags = np.stack(kanno), np.array(flags, dtype=np.int64)

    def solve(self, coords, progress=None):
        """Return a MeanHazard per model at (longitude, latitude) rows in decimal degrees."""
        coords = np.asarray(coords, float)
        parts = []
        with _limited(self.threads):
            for i in range(0, len(coords), BLOCK):
                parts.append(self._block(coords[i : i + BLOCK]))
                if progress:
                    progress(min(i + BLOCK, len(coords)), len(coords))
        results = {}
        for name, spec in self.specs.items():
            fields = [np.concatenate([p[name][j] for p in parts]) for j in range(4)]
            curves, *spectra = fields
            if (
                not all(np.isfinite(f).all() for f in fields)
                or any((f <= 0).any() for f in spectra)
                or np.any(np.diff(curves, axis=-1) > 1e-12)
            ):
                raise ArithmeticError(f"Check the {name} curves and the intensity range.")
            results[name] = MeanHazard(spec, coords, self.periods, self.returns, LEVELS, *fields)
        return results

    def _block(self, coords):
        lon, lat = (np.ascontiguousarray(coords[:, i]) for i in (0, 1))
        shape = (len(lon), len(self.periods), len(self.lx))
        mass = radial_mass(
            lon, lat, self.cells[0], self.cells[1], np.cos(self.cells[1]), self.cells[2], self.start
        ).reshape(len(lon), -1)
        areas = {key: (mass @ table).reshape(shape) for key, table in self.area.items()}
        if self.hybrids:
            hist = woo_histograms(
                lon, lat, *self.events, self.flags, self.kanno, self.zhao, *self.nodes
            )
            if not hist.any(axis=(1, 2, 3, 4)).all():
                raise ValueError("No catalogue events within 300 km of a site.")
        out = {}
        for name, spec in self.specs.items():
            rates = areas[self._key(spec)]
            if not spec.hybrid:
                sa = invert(rates, self.lx, self.returns)
                years = np.where(np.isfinite(sa), self.returns[None, :, None], np.nan)
                out[name] = rates, sa, sa, years
                continue
            m = self.hybrids.index(name)
            branches = np.zeros((3, *shape))
            branches[0] = rates
            for group, branch in enumerate((1, 1, 2)):
                for t, (low, p) in enumerate(self.exceed[name][group]):
                    branches[branch, :, t] += hist[:, m, group, t, low:] @ p
            # The cubic weights can leave rounding noise where no scenario reaches a level.
            np.maximum(branches, 0.0, out=branches)
            weights = np.array(spec.weights)
            mean = np.einsum("b,b...->...", weights, branches)
            weighted = np.einsum("b,b...->...", weights, invert(branches, self.lx, self.returns))
            with np.errstate(divide="ignore"):
                x = np.swapaxes(np.log(weighted), 1, 2).reshape(-1, len(self.returns))
                years = np.exp(-_evaluate(np.log(mean).reshape(-1, shape[2]), self.lx, x))
            years = np.swapaxes(years.reshape(*shape[:2], -1), 1, 2)
            out[name] = mean, weighted, invert(mean, self.lx, self.returns), years
        return out
