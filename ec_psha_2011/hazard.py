"""Public hazard interface for sites given as (longitude, latitude) in degrees."""

import warnings
from dataclasses import dataclass, replace
from functools import cached_property
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DEFAULT_PERIODS, DEFAULT_RETURN_PERIODS, LEVELS
from .models import Model, load_model


def _vector(values, name, positive=False):
    x = np.atleast_1d(np.array(values, float))
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or len(np.unique(x)) != len(x):
        raise ValueError(f"Supply distinct, finite {name}.")
    if positive and min(x) <= 0:
        raise ValueError(f"Supply positive {name}.")
    return x


def _selection(available, include_zones=None, exclude_zones=None):
    """Resolve zone IDs without silently ignoring typing errors or unavailable zones."""
    if include_zones is not None and exclude_zones is not None:
        raise ValueError("Specify either include_zones or exclude_zones.")
    chosen = include_zones if include_zones is not None else exclude_zones
    if chosen is None:
        return available
    if isinstance(chosen, Integral):
        chosen = [chosen]
    ids = set(chosen)
    if any(isinstance(i, bool) or not isinstance(i, Integral) or i not in available for i in ids):
        raise ValueError(f"Zone numbers must be integers in {available}.")
    keep = tuple(i for i in available if (i in ids) == (include_zones is not None))
    if not keep:
        raise ValueError("Select at least one area source.")
    return keep


def invert(rates, levels, return_periods):
    """Invert decreasing annual rates in log–log space. Unbracketed levels give NaN."""
    y = np.asarray(rates)
    out = []
    for rp in return_periods:
        target = 1.0 / rp
        idx = np.clip((y > target).sum(axis=-1), 1, len(levels) - 1)
        lo, hi = (np.take_along_axis(y, j[..., None], -1)[..., 0] for j in (idx - 1, idx))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            f = np.log(target / lo) / np.log(hi / lo)
            x = levels[idx - 1] * (levels[idx] / levels[idx - 1]) ** f
        valid = (lo >= target) & (hi <= target) & (hi > 0) & (lo > hi)
        out.append(np.where(lo == target, levels[idx - 1], np.where(valid, x, np.nan)))
    return np.stack(out, axis=-2)


@dataclass(frozen=True)
class Hazard:
    """Hazard curves and spectra for one model at one or more sites.

    calculate and load_curves return this object. Use rate_uhs for the acceleration at 1/R
    on the mean annual rate curve. weighted_sa averages the branch ordinates and is intended
    for comparison with the 2011 plots.

    Attributes
    ----------
    mean_rate : array
        Annual exceedance rate in 1/yr, with axes site, period and level.
    rate_uhs, weighted_sa : array
        Spectral acceleration in g, with axes site, return period and oscillator period.
    effective_return_period_yr : array
        True return period of weighted_sa on the mean curve, on the same axes.
    annual_rates, branch_uhs : array
        Curves and spectra of each branch, with the branch on the first axis.
    coords, periods_s, return_periods_yr, iml_g : array
        Sites (lon, lat), oscillator periods (s), return periods (yr) and levels (g).
    zone_rates : array
        Curves of each area zone, with the zones of zone_ids on the first axis.
    woo_by_depth : array or None
        Curves of the catalogue branches with leading axes for the model (Kanno, Zhao) and
        depth class (shallow, deep). None for A and A_E.

    Examples
    --------
    >>> q = calculate((-61.5, 10.65), "B_E", periods=[0, 0.2, 1])  # doctest: +SKIP
    >>> q.rate_uhs[0, 3]  # spectrum at 2,475 years for the first site  # doctest: +SKIP
    """

    spec: Model
    vs30: tuple[float | None, ...]
    solver: str
    workers: int
    coords: np.ndarray
    periods_s: np.ndarray
    return_periods_yr: np.ndarray
    iml_g: np.ndarray
    zone_ids: tuple
    zone_rates: np.ndarray
    woo_by_depth: np.ndarray | None
    zone_rate_variance: np.ndarray

    def __repr__(self):
        flag = ", modified" if self.modified else ""
        return (
            f"Hazard({self.model}{flag}, sites={len(self.coords)}, periods={len(self.periods_s)}, "
            f"levels={len(self.iml_g)}, zones={len(self.zone_ids)}, solver={self.solver!r})"
        )

    @property
    def modified(self):
        """Whether the zone inputs, settings or active IDs differ from the release."""
        return self.spec.modified or self.zone_ids != self.spec.zone_ids

    @property
    def model(self):
        """Model family, including for an XML configuration supplied by path."""
        return self.spec.name

    @property
    def weights(self):
        """Weights in the same order as annual_rates."""
        return np.array(self.spec.weights[: 1 if self.woo_by_depth is None else 3])

    @property
    def annual_rates(self):
        """Branch curves in order area, Woo–Kanno, Woo–Zhao. Area models have one branch."""
        area = self.zone_rates.sum(0)[None]
        if self.woo_by_depth is None:
            return area
        return np.concatenate((area, self.woo_by_depth.sum(1)))

    @property
    def mean_rate(self):
        """Weighted annual exceedance rates with axes site, period, intensity."""
        return np.einsum("b,b...->...", self.weights, self.annual_rates)

    @property
    def area_rate_variance(self):
        """Sum of within-zone rate variances, in yr⁻², assuming independent zones."""
        return self.zone_rate_variance.sum(axis=0)

    @property
    def woo_rate_variance(self):
        """Weighted variance within the two catalogue branches, in yr⁻²."""
        if self.woo_by_depth is None:
            return np.zeros_like(self.zone_rates[0])
        k, z = self.woo_by_depth.sum(axis=1)
        u, v = self.weights[1:]
        return u * v / (u + v) ** 2 * (k - z) ** 2

    @property
    def propagated_rate_variance(self):
        """Propagate independent branch variances at fixed intensity, in yr⁻²."""
        a = self.weights[0]
        return a**2 * self.area_rate_variance + (1 - a) ** 2 * self.woo_rate_variance

    @property
    def total_rate_variance(self):
        """Variance in yr⁻² for mutually exclusive area, Woo–Kanno and Woo–Zhao alternatives.

        The area spread sums independent within-zone path variances. The
        variance of the three branch means is added at the same intensity.
        """
        if not self.spec.hybrid:
            return self.area_rate_variance
        between = np.einsum("b,b...->...", self.weights, (self.annual_rates - self.mean_rate) ** 2)
        return self.weights[0] * self.area_rate_variance + between

    def fractiles(
        self, *, site=0, period=0.2, iml_g, probabilities=(0.16, 0.5, 0.84), samples=100000, seed=2011
    ):
        """Estimate epistemic quantiles of the annual rate at a chosen acceleration.

        The ten paths of each zone are sampled independently. The area sum and the two catalogue
        alternatives are mixed with their logic-tree weights.

        Parameters
        ----------
        site : int
            Row of the site.
        period : float
            Oscillator period in seconds, with 0 for PGA.
        iml_g : float
            Acceleration in g.
        probabilities : sequence of float
            Quantiles between 0 and 1.
        samples, seed : int
            Number of random samples and seed of the generator.

        Returns
        -------
        DataFrame
            Rate at each quantile. The return column is the reciprocal of that rate and is not
            a quantile of time.

        Examples
        --------
        >>> q.fractiles(site=0, period=0.2, iml_g=0.5)  # doctest: +SKIP
        """
        from .uncertainty import fractiles

        return fractiles(self, site, period, iml_g, probabilities, samples, seed)

    @cached_property
    def _solutions(self):
        # Solve on first use. Reuse both conventions for plots, tables and exports.
        if self.solver == "direct":
            from .solve import solve_spectra

            return solve_spectra(self)
        return np.concatenate(
            (
                invert(self.annual_rates, self.iml_g, self.return_periods_yr),
                invert(self.mean_rate, self.iml_g, self.return_periods_yr)[None],
            )
        )

    @property
    def branch_uhs(self):
        """Branch SA in g, indexed by branch, site, return period and period."""
        return self._solutions[:-1]

    @property
    def uhs(self):
        """UHS of an area model, the same as rate_uhs. A hybrid has two spectra to choose from."""
        if self.spec.hybrid:
            raise AttributeError(
                "A hybrid has two spectra. Use rate_uhs for the UHS or weighted_sa for the 2011 comparison."
            )
        return self.rate_uhs

    @property
    def weighted_sa(self):
        """Weighted branch SA in g. For hybrids this need not have rate 1/R."""
        return np.einsum("b,b...->...", self.weights, self.branch_uhs)

    @property
    def rate_uhs(self):
        """SA in g from inversion of the mean annual rate (site, return period, period)."""
        return self._solutions[-1]

    @property
    def effective_return_period_yr(self):
        """Reciprocal mean rate at weighted_sa, using the selected solver."""
        values = self.weighted_sa
        if not self.spec.hybrid:
            return np.where(np.isfinite(values), self.return_periods_yr[None, :, None], np.nan)
        if "_effective" not in vars(self):
            # The direct solver has already stored these years with the spectra.
            years = np.full_like(values, np.nan)
            levels, curves = np.log(self.iml_g), self.mean_rate
            for i, j in np.ndindex(curves.shape[:2]):
                use = curves[i, j] > 0
                if use.sum() >= 2:
                    x, y = levels[use], np.log(curves[i, j, use])
                    at = np.log(values[i, :, j])
                    years[i, :, j] = np.exp(-np.interp(at, x, y, left=np.nan, right=np.nan))
            self.__dict__["_effective"] = years
        return self._effective

    def with_solver(self, solver):
        """Return the same curves with another method for the spectra.

        Parameters
        ----------
        solver : str
            "direct" evaluates the sources again at the solution. "interpolate" uses log-log
            interpolation of the stored curve.

        Returns
        -------
        Hazard

        Examples
        --------
        >>> q.with_solver("interpolate").rate_uhs  # doctest: +SKIP
        """
        if solver not in ("direct", "interpolate"):
            raise ValueError("Choose direct or interpolate.")
        return self if solver == self.solver else replace(self, solver=solver)

    def spectra(self):
        """Tabulate the spectra of every site.

        Returns
        -------
        DataFrame
            One row per site, return period and oscillator period with the branch spectra,
            weighted_sa_g, rate_uhs_g and effective_return_period_yr.

        Examples
        --------
        >>> q.spectra().query("return_period == 2475")  # doctest: +SKIP
        """
        q = self.branch_uhs
        s, r, t = np.indices(q.shape[1:]).reshape(3, -1)
        df = pd.DataFrame(
            {
                "site": s,
                "lon": self.coords[s, 0],
                "lat": self.coords[s, 1],
                "vs30": np.asarray(self.vs30, float)[s],
                "return_period": self.return_periods_yr[r],
                "period": self.periods_s[t],
            }
        )
        df[self.spec.area_name + "_g"] = q[0].ravel()
        if self.spec.hybrid:
            suffix = self.model[1:]
            df["K" + suffix + "_g"] = q[1].ravel()
            df["Z" + suffix + "_g"] = q[2].ravel()
        df["model"] = self.model
        df["modified"] = self.modified
        df["recurrence"] = self.spec.recurrence
        df["weighted_sa_g"] = self.weighted_sa.ravel()
        df["rate_uhs_g"] = self.rate_uhs.ravel()
        df["effective_return_period_yr"] = self.effective_return_period_yr.ravel()
        return df

    def select_zones(self, *, include_zones=None, exclude_zones=None):
        """Keep or remove area zones and solve the spectra again.

        The catalogue branches do not depend on the area zones and stay unchanged. Start from
        the original result to put a zone back.

        Parameters
        ----------
        include_zones, exclude_zones : int or sequence of int, optional
            Zone numbers from 1 to 15. Give one of the two.

        Returns
        -------
        Hazard
            New result. A target outside the stored acceleration range is NaN.

        Raises
        ------
        ValueError
            If both lists are given, a zone is unavailable or no zone remains.

        Examples
        --------
        >>> q.select_zones(exclude_zones=[12, 13]).rate_uhs  # doctest: +SKIP
        """
        keep = _selection(self.zone_ids, include_zones, exclude_zones)
        ix = [self.zone_ids.index(i) for i in keep]
        return replace(
            self,
            zone_ids=keep,
            zone_rates=self.zone_rates[ix],
            zone_rate_variance=self.zone_rate_variance[ix],
        )

    def area_only(self):
        """Return the area model of a hybrid result, A from B or A_E from B_E.

        The active zones and site settings are kept.

        Returns
        -------
        Hazard

        Examples
        --------
        >>> calculate((-61.5, 10.65), "B_E").area_only().model  # doctest: +SKIP
        'A_E'
        """
        if not self.spec.hybrid:
            return self
        spec = replace(
            self.spec,
            name=self.spec.area_name,
            weights=(1.0, 0.0, 0.0),
            description="Area component of " + self.model,
            background_seismicity=False,
            screen_events=False,
            empty_node_depth=None,
        )
        q = replace(self, spec=spec, woo_by_depth=None)
        if "_solutions" in vars(self):
            q.__dict__["_solutions"] = self._solutions[[0, 0]]
        return q

    def to_hdf5(self, path):
        """Write the curves, spectra, zone rates and settings to an HDF5 file.

        Parameters
        ----------
        path : path
            Destination. An existing file is replaced once the new one is complete.

        Returns
        -------
        Path
            The file, which load_curves can read.

        Examples
        --------
        >>> q.to_hdf5("results/port_of_spain.h5")  # doctest: +SKIP
        """
        from .storage import save_hazard

        return save_hazard(self, path)

    def save(self, prefix):
        """Write the spectra to PREFIX.csv and the complete result to PREFIX.npz.

        Parameters
        ----------
        prefix : path
            Destination without an extension. The folder is created if needed.

        Returns
        -------
        DataFrame
            The table from spectra.

        Examples
        --------
        >>> q.save("results/port_of_spain")  # doctest: +SKIP
        """
        from .storage import save_npz

        dest = Path(prefix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df = self.spectra()
        df.to_csv(str(dest) + ".csv", index=False, float_format="%.14g", na_rep="NaN")
        save_npz(self, str(dest) + ".npz")
        return df


def load_curves(path):
    """Read a hazard file written by Hazard.save or Hazard.to_hdf5.

    Parameters
    ----------
    path : path
        An HDF5 or NPZ file. For a regional run use regional.read_site.

    Returns
    -------
    Hazard
        The saved curves, spectra and settings.

    Raises
    ------
    ValueError
        If the file is of another type or was calculated from other model inputs.

    Examples
    --------
    >>> q = load_curves("results/port_of_spain.h5")  # doctest: +SKIP
    """
    from .storage import load_hazard

    return load_hazard(path)


def _velocity(v):
    if v is None or (isinstance(v, str) and v.strip().lower() == "rock"):
        return None
    if isinstance(v, (bool, np.bool_)) or not np.isfinite(float(v)) or float(v) <= 0:
        raise ValueError("Vs30 must be positive and finite in m/s, 'rock' or None.")
    return float(v)


def _sites(sites, vs30):
    if isinstance(sites, pd.DataFrame):
        columns = ["lon", "lat"] + (["vs30"] if "vs30" in sites else [])
        if not {"lon", "lat"} <= set(sites):
            raise ValueError("Site tables need lon and lat columns.")
        sites = sites[columns].astype(object).where(sites[columns].notna(), None).to_numpy()
    a = np.atleast_2d(np.asarray(sites, object))
    if a.ndim != 2 or a.shape[1] not in (2, 3) or len(a) == 0:
        raise ValueError("Supply (lon, lat) pairs or (lon, lat, Vs30) triples.")
    coords = np.asarray(a[:, :2], float)
    if not np.all(np.abs(coords) <= [180, 90]):
        raise ValueError("Supply valid (longitude, latitude) coordinates in decimal degrees.")
    if a.shape[1] == 3:
        if vs30 is not None:
            raise ValueError("Supply Vs30 in the site rows or by keyword, once.")
        vs30 = a[:, 2]
    values = np.asarray(vs30, object)
    if values.ndim == 0:
        values = np.repeat(values, len(a))
    if values.shape != (len(a),):
        raise ValueError("Give one Vs30 for all sites or one per row.")
    return coords, tuple(_velocity(v) for v in values)


def calculate(
    sites,
    model="B_E",
    *,
    vs30=None,
    periods=DEFAULT_PERIODS,
    return_periods=DEFAULT_RETURN_PERIODS,
    levels=LEVELS,
    solver="direct",
    include_zones=None,
    exclude_zones=None,
    zone_rates=None,
    workers=1,
):
    """Calculate hazard curves and spectra at one site or a list of sites.

    For many sites on land use regional.run_grid.

    Parameters
    ----------
    sites : tuple, sequence or DataFrame
        (lon, lat) in decimal degrees, rows of (lon, lat) or (lon, lat, vs30), or a table
        with lon, lat and optional vs30 columns. West longitudes are negative. The order of
        the sites is kept.
    model : str, path or Model
        "B_E" (default) reproduces the 2011 plots most closely. "B" is the original hybrid.
        "A" and "A_E" use the area sources alone. A path to a copied XML also works.
    vs30 : float, sequence or str, optional
        None or "rock" keeps the study reference. There Kanno has no site term, which is
        equivalent to about 253–330m/s depending on the period. A value in m/s for all
        sites, or one per site, applies the site terms of each ground-motion model. To see
        relative site effects, compare two runs that both have values.
    periods : sequence of float
        Oscillator periods in seconds, 0 for PGA or 0.075 to 3. The default adds 0.075s to
        the 22 study measures. Spectral accelerations have 5% damping.
    return_periods : sequence of float
        Return periods in years.
    levels : sequence of float
        Increasing accelerations in g for the hazard curves. Extend them for rarer events.
    solver : str
        "direct" evaluates the sources again to solve each spectrum. "interpolate" uses
        log-log interpolation of the curve.
    include_zones, exclude_zones : int or sequence of int, optional
        Area zones to keep or remove, from 1 to 15. Give one of the two. The catalogue
        branches of B and B_E are independent of this choice.
    zone_rates : str, optional
        "published" or "class_edge". None follows the model, which is "published" for all
        four. "class_edge" moves the fitted line of each area zone by half the original
        class width.
    workers : int
        Number of processes. In a script, place the call under if __name__ == "__main__".

    Returns
    -------
    Hazard
        Read mean_rate, rate_uhs or weighted_sa, or call spectra() for a table. A return
        period beyond the range of the curve gives NaN.

    Raises
    ------
    ValueError
        For invalid coordinates, periods, levels or options.

    Examples
    --------
    >>> q = calculate((-61.5, 10.65), "B_E", periods=[0, 0.2, 1])  # doctest: +SKIP
    >>> q.spectra()  # doctest: +SKIP

    Two sites with their own Vs30:

    >>> calculate([(-61.5, 10.65, 360), (-59.6, 13.1, 760)], "B_E")  # doctest: +SKIP
    """
    coords, velocity = _sites(sites, vs30)
    outside = ((coords < [-64, 10]) | (coords > [-59, 19])).any(axis=1)
    if outside.any():
        warnings.warn(
            f"{outside.sum()} site(s) outside the approximate study region (64–59°W, 10–19°N). Check longitude, latitude and the applicability of the model.",
            UserWarning,
            stacklevel=2,
        )
    if ((coords[:, 0] > 0) & (coords[:, 1] < 0)).any():
        raise ValueError("Eastern Caribbean sites require (longitude, latitude), e.g. (-61.5, 10.65).")
    if solver not in ("direct", "interpolate"):
        raise ValueError("Choose solver='direct' or solver='interpolate'.")
    if isinstance(workers, bool) or not isinstance(workers, Integral) or workers < 1:
        raise ValueError("workers must be a positive integer")
    ts = _vector(periods, "periods")
    if not np.all((ts == 0) | ((ts >= 0.075) & (ts <= 3.0))):
        raise ValueError("Use 0 for PGA or SA periods from 0.075 to 3 s.")
    rp = _vector(return_periods, "return periods", True)
    x = _vector(levels, "intensities", True)
    if len(x) < 2 or np.any(np.diff(x) <= 0):
        raise ValueError("Supply at least two increasing intensities.")
    spec = load_model(model, zone_rates=zone_rates)
    numbers = _selection(spec.zone_ids, include_zones, exclude_zones)
    from .integrate import integrate

    shape = (len(coords), len(ts), len(x))
    z = np.empty((len(numbers), *shape))
    var = np.empty_like(z)
    w = np.empty((2, 2, *shape)) if spec.hybrid else None
    # Sites of the same velocity share the GMM evaluation for area sources.
    for v in dict.fromkeys(velocity):
        ids = [i for i, a in enumerate(velocity) if a == v]
        parts, catalogue, variance = integrate(coords[ids], spec, numbers, ts, x, workers, v)
        z[:, ids] = parts
        var[:, ids] = variance
        if w is not None:
            w[:, :, ids] = catalogue
    for y in (z, w, var):
        if y is not None and (not np.isfinite(y).all() or (y < 0).any()):
            raise ArithmeticError("Non-finite or negative hazard contribution.")
    missing = z.sum(axis=(0, 2, 3)) == 0
    if w is not None:
        missing &= w.sum(axis=(0, 1, 3, 4)) == 0
    if missing.any():
        from .area import radial_mass, zones

        for i in np.flatnonzero(missing):
            if not any(radial_mass(zones()[n], coords[[i]]).any() for n in numbers):
                if outside[i]:
                    raise ValueError(
                        f"No selected source contributes at site {i}. Check the coordinates."
                    )
                warnings.warn(
                    f"Site {i} is beyond the cutoff of the selected zones. Its rates are zero.",
                    UserWarning,
                    stacklevel=2,
                )
    return Hazard(spec, velocity, solver, workers, coords, ts, rp, x, numbers, z, w, var)
