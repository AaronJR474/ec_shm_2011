"""Exceedance-rate deaggregation at one common intensity across all active branches."""

from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from . import summary as stats
from .solve import scenarios


def _edges(values, defaults, minimum, maximum):
    """Extend incomplete custom bins so no magnitude, distance or residual mass is lost."""
    x = np.asarray(defaults if values is None else values, dtype=float)
    if x.ndim != 1 or len(x) < 2 or np.isnan(x).any() or not (x[1:] > x[:-1]).all():
        raise ValueError("Bin edges must be a strictly increasing 1-D sequence.")
    if x[0] > minimum:
        x = np.r_[minimum, x]
    if x[-1] < maximum:
        x = np.r_[x, maximum]
    return x


def _index(values, edges):
    # Half-open bins except at the last edge. Remove decimal roundoff at boundaries.
    v = np.round(values, 10)
    ix = np.searchsorted(np.round(edges, 10), v, side="right") - 1
    if np.any(v < edges[0] - 1e-9) or np.any(v > edges[-1] + 1e-9):
        raise ValueError("Bins do not span the active source distribution.")
    return np.minimum(ix, len(edges) - 2)


def epsilon_mass(z, edges, truncated):
    """Conditional mass above z in each epsilon bin for a unit normal residual.

    Intersect the exceedance tail with each interval. Only the area branch is
    conditioned on |epsilon| ≤ 3. Woo uses the full normal distribution.
    """
    limits = np.clip(edges, -3.0, 3.0) if truncated else edges
    q = np.minimum(ndtr(-z)[:, None], ndtr(-limits))
    prob = q[:, :-1] - q[:, 1:]
    if truncated:
        prob /= ndtr(3.0) - ndtr(-3.0)
    return prob


@dataclass
class _Block:
    label: tuple
    mag: np.ndarray
    epi: np.ndarray
    depth: np.ndarray | float
    weight: np.ndarray
    mu: np.ndarray
    sigma: np.ndarray
    operator: object = None

    @property
    def area(self):
        """Apply the truncated residual distribution only to area sources."""
        return self.label[0] == "Area"


def _scenarios(result, site, period):
    from .ground_motion import motion

    velocity = result.vs30[site]
    for j, label, m, r, h, rake, w, op in scenarios(
        result.spec, result.coords[site], result.zone_ids, velocity, centres=True
    ):
        mu, s = motion(label[2], [period], m, r, h, rake, result.spec, velocity)
        yield _Block(label, m, r, h, w * result.weights[j], mu[0], s[0], op)


def _solve(blocks, levels, target):
    """Invert the directly integrated rate, without interpolation on the stored IML grid."""
    mass = [b.weight if b.operator is None else b.operator.T @ b.weight for b in blocks]
    floor = ndtr(-3.0)

    def objective(log_x):
        """Return the difference between the annual exceedance rate and its target."""
        rate = 0.0
        for b, w in zip(blocks, mass):
            p = ndtr((b.mu - log_x) / b.sigma)
            if b.area:
                p = np.clip((p - floor) / (1 - 2 * floor), 0.0, 1.0)
            rate += w @ p
        return rate - target

    lo, hi = np.log(levels[[0, -1]])
    if objective(lo) < 0 or objective(hi) > 0:
        raise ValueError("Target rate is outside the intensity range for this selection.")
    return np.exp(brentq(objective, lo, hi, xtol=1e-12))


@dataclass(frozen=True)
class Deaggregation:
    """Deaggregation of one model at one site and acceleration.

    deaggregate and regional.read_site return this object.

    Attributes
    ----------
    rates : array
        Annual exceedance rate in 1/yr, with axes magnitude, distance and epsilon.
    fractions : array
        The same cube divided by its total.
    mag_edges, distance_edges, epsilon_edges : array
        Limits of the bins in Mw, km and standard deviations.
    contributions : DataFrame
        Rates by branch, source, ground-motion model and component.
    iml_g : float
        Acceleration in g.
    total_rate : float
        Annual exceedance rate at iml_g.
    return_period : float or None
        The return period that was requested, in years.
    basis : str
        "rate", "weighted_sa" or "fixed", as in deaggregate.

    Examples
    --------
    >>> d = deaggregate(q, period=0.2, return_period=2475)  # doctest: +SKIP
    >>> d.fractions.sum(axis=2)  # share by magnitude and distance  # doctest: +SKIP
    """

    model: str
    site: int
    lon: float
    lat: float
    zone_ids: tuple
    period: float
    basis: str
    return_period: float | None
    iml_g: float
    distance: str
    mag_edges: np.ndarray
    distance_edges: np.ndarray
    epsilon_edges: np.ndarray
    rates: np.ndarray
    contributions: pd.DataFrame
    vs30: float | None = None
    moments: np.ndarray | None = None
    modified: bool = False
    recurrence: str = "published"

    def __repr__(self):
        return (
            f"Deaggregation({self.model}, site={self.site}, T={self.period:g} s, "
            f"{self.basis}, {self.iml_g:.5g} g, {1 / self.total_rate:.6g} yr)"
        )

    def summary(self):
        """Tabulate the mean source and the modal cells.

        The means and standard deviations include every exceedance at the chosen acceleration.
        The modes are the midpoints of the bins with the highest rate.

        Returns
        -------
        DataFrame
            Rows for the mean source, the modal magnitude–distance cell and the modal
            magnitude–distance–epsilon cell. The columns include the bin limits and the share of
            the total rate. A blank midpoint marks an open bin. Files from before version 0.6
            have no mean row.

        Examples
        --------
        >>> d.summary()[["statistic", "mw", "distance_km", "contribution"]]  # doctest: +SKIP
        """
        edges = (self.mag_edges, self.distance_edges, self.epsilon_edges)
        data = stats.statistics(self.rates, edges, self.moments)
        frame = pd.DataFrame(data, columns=stats.COLUMNS)
        frame.insert(0, "statistic", stats.NAMES)
        if self.moments is None:
            frame = frame.iloc[1:].copy()
        return frame.assign(
            model=self.model,
            modified=self.modified,
            recurrence=self.recurrence,
            site=self.site,
            lon=self.lon,
            lat=self.lat,
            vs30=self.vs30,
            period=self.period,
            imt="PGA" if self.period == 0 else f"SA({self.period:g})",
            distance=self.distance,
            basis=self.basis,
            iml_g=self.iml_g,
            return_period=self.return_period,
            total_rate=self.total_rate,
            effective_return_period_yr=1 / self.total_rate,
            annual_poe=-np.expm1(-self.total_rate),
        )

    def source_contributions(self):
        """Sum the rates by area zone, or by depth class for the catalogue branches.

        Returns
        -------
        DataFrame
            One row per source with its rate, tectonic type and fraction of the total rate.
            Catalogue sources have no zone number.

        Examples
        --------
        >>> d.source_contributions().sort_values("fraction", ascending=False)  # doctest: +SKIP
        """
        from .models import zone_table

        labels = {"SZ" + str(row.zone): row.tectonic_type for row in zone_table().itertuples()}
        data = self.contributions.groupby(["branch", "source"], sort=False, as_index=False).rate.sum()
        data["tectonic_type"] = data.source.map(labels)
        data["group"] = data.tectonic_type.fillna(data.branch)
        data["fraction"] = data.rate / self.total_rate
        return data

    @property
    def total_rate(self):
        """Actual annual exceedance rate at iml_g."""
        return float(self.rates.sum())

    @property
    def fractions(self):
        """Fraction of total exceedance rate per bin. All cells sum to one."""
        return self.rates / self.total_rate

    def save(self, prefix):
        """Write the cube to PREFIX.npz and the tables to CSV files.

        Parameters
        ----------
        prefix : path
            Destination without an extension. The rates by ground-motion model go to PREFIX.csv,
            the sources to PREFIX_sources.csv and the statistics to PREFIX_summary.csv.

        Examples
        --------
        >>> d.save("results/port_of_spain_SA0.2_2475")  # doctest: +SKIP
        """
        dest = Path(prefix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        fields = {k: v for k, v in vars(self).items() if k != "contributions" and v is not None}
        from . import __version__
        from .storage import ENGINE

        np.savez_compressed(
            str(dest) + ".npz",
            **fields,
            total_rate=self.total_rate,
            openquake_version=ENGINE,
            package_version=__version__,
        )
        self.summary().to_csv(str(dest) + "_summary.csv", index=False)
        self.source_contributions().to_csv(str(dest) + "_sources.csv", index=False)
        self.contributions.assign(
            model=self.model,
            site=self.site,
            lon=self.lon,
            lat=self.lat,
            vs30=self.vs30,
            period=self.period,
            basis=self.basis,
            iml_g=self.iml_g,
            return_period=self.return_period,
            total_rate=self.total_rate,
        ).to_csv(str(dest) + ".csv", index=False)


def deaggregate(
    result,
    *,
    site=0,
    period=0.0,
    return_period=None,
    iml_g=None,
    basis=None,
    distance="r_hyp",
    mag_edges=None,
    distance_edges=None,
    epsilon_edges=None,
):
    """Deaggregate one site by magnitude, distance and epsilon.

    Only the active area zones of the result are used. For many sites on land use
    regional.run_grid.

    Parameters
    ----------
    result : Hazard
        Result from calculate or load_curves.
    site : int
        Row of the site, starting at 0.
    period : float
        Oscillator period in seconds, with 0 for PGA. It must be in the result.
    return_period : float, optional
        Return period in years. Give this or iml_g.
    iml_g : float, optional
        Acceleration in g. Use the same value to compare two calculations.
    basis : str, optional
        "rate" (default) solves for the acceleration at 1/return_period on the mean curve.
        "weighted_sa" uses the weighted ordinate of the 2011 method at a stored return
        period. The two usually differ for B and B_E.
    distance : str
        "r_hyp" (default) or "r_epi", in km to the source centre.
    mag_edges, distance_edges, epsilon_edges : sequence of float, optional
        Increasing bin limits. The defaults are 0.1 Mw, 5km and 0.25 standard deviations
        with open ends in epsilon. Extra bins are added if the limits miss part of the
        source range.

    Returns
    -------
    Deaggregation

    Raises
    ------
    ValueError
        For a site, period or return period outside the result, or if nothing exceeds the
        chosen acceleration.

    Examples
    --------
    >>> q = calculate((-61.5, 10.65), "B_E", periods=[0.2])  # doctest: +SKIP
    >>> d = deaggregate(q, period=0.2, return_period=2475)  # doctest: +SKIP
    >>> d.summary()  # doctest: +SKIP

    Compare another model at the same acceleration:

    >>> deaggregate(other, period=0.2, iml_g=d.iml_g)  # doctest: +SKIP
    """
    if not isinstance(site, Integral) or isinstance(site, bool) or not 0 <= site < len(result.coords):
        raise ValueError("Choose a valid zero-based site index.")
    if period not in result.periods_s:
        raise ValueError("Choose a period stored in the supplied hazard result.")
    if distance not in ["r_epi", "r_hyp"]:
        raise ValueError("distance must be 'r_epi' or 'r_hyp'.")
    if basis is None:
        basis = "rate" if iml_g is None else "fixed"
    if (return_period is None) == (iml_g is None) or basis not in ("weighted_sa", "rate", "fixed"):
        raise ValueError("Use iml_g alone or return_period with basis='weighted_sa' or 'rate'.")
    if iml_g is not None:
        if basis != "fixed":
            raise ValueError("For a specified intensity omit basis.")
        basis = "fixed"
    elif basis == "fixed":
        raise ValueError("A fixed threshold requires iml_g.")
    elif not np.isfinite(return_period) or return_period <= 0:
        raise ValueError("Return period must be positive and finite.")
    elif basis == "weighted_sa":
        if return_period not in result.return_periods_yr:
            raise ValueError('Use a stored return period or choose basis="rate".')
        (i,) = np.flatnonzero(result.periods_s == period)
        (j,) = np.flatnonzero(result.return_periods_yr == return_period)
        iml_g = result.weighted_sa[site, j, i]
    elif (
        result.solver == "direct"
        and "_solutions" in vars(result)
        and return_period in result.return_periods_yr
    ):
        i = np.flatnonzero(result.periods_s == period)[0]
        j = np.flatnonzero(result.return_periods_yr == return_period)[0]
        iml_g = result.rate_uhs[site, j, i]
    if iml_g is not None and (not np.isfinite(iml_g) or iml_g <= 0):
        raise ValueError(
            "Intensity must be positive and finite. Check the UHS range for the active zones."
        )
    m = _edges(mag_edges, np.linspace(4.5, 8.5, 41), 4.5, 8.5)
    r = _edges(distance_edges, np.arange(0.0, 601.0, 5.0), 0.0, 600.0)
    e = _edges(epsilon_edges, np.arange(-4.0, 4.01, 0.25), -np.inf, np.inf)
    cube = np.zeros(((len(m) - 1) * (len(r) - 1), len(e) - 1))
    totals = {}
    raw = np.zeros(6)
    with threadpool_limits(limits=1, user_api="blas"):
        blocks = _scenarios(result, site, period)
        if iml_g is None:
            blocks = list(blocks)
            iml_g = _solve(blocks, result.iml_g, 1 / return_period)
        for b in blocks:
            z = (np.log(iml_g) - b.mu) / b.sigma
            p = epsilon_mass(z, e, b.area)
            if b.operator is not None:
                # Return from shortest line distances to the original epicentral nodes.
                p = b.operator @ p
            d = b.epi if distance == "r_epi" else np.hypot(b.epi, b.depth)
            raw += stats.moments(z, b.area, b.weight, b.mag, d, b.operator)
            row = _index(b.mag, m) * (len(r) - 1) + _index(d, r)
            # Restrict the sparse product to occupied rows for fine custom grids.
            idx, inverse = np.unique(row, return_inverse=True)
            group = csr_matrix((b.weight, (inverse, np.arange(len(row)))), shape=(len(idx), len(row)))
            delta = group @ p
            cube[idx] += delta
            totals[b.label] = totals.get(b.label, 0.0) + delta.sum()
    rate = cube.sum()
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("No exceedance at this intensity. Choose a lower level or more sources.")
    if basis == "rate" and abs(return_period * rate - 1) > 1e-8:
        raise ArithmeticError("Rate cube failed to recover the requested return period.")
    table = pd.DataFrame(
        [(*k, v, v / rate) for k, v in totals.items()],
        columns=["branch", "source", "gmm", "component", "rate", "fraction"],
    )
    return Deaggregation(
        result.model,
        int(site),
        *result.coords[site],
        result.zone_ids,
        float(period),
        basis,
        return_period,
        float(iml_g),
        distance,
        m,
        r,
        e,
        cube.reshape(len(m) - 1, len(r) - 1, len(e) - 1),
        table,
        result.vs30[site],
        raw,
        result.modified,
        result.spec.recurrence,
    )
