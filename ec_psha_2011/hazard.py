"""Public hazard interface for sites given as (longitude, latitude) in degrees."""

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
    """One model and site set. Curves are annual exceedance rates, accelerations in g.

    zone_rates axes are zone, site, period, intensity. woo_by_depth axes are GMM
    (Kanno, Zhao), depth (shallow, deep), site, period, intensity, or None for A/A_E.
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
    def combined_rate_variance(self):
        """Propagate independent branch variances at fixed intensity, in yr⁻²."""
        a = self.weights[0]
        return a**2 * self.area_rate_variance + (1 - a) ** 2 * self.woo_rate_variance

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
        """Weighted branch SA in g. For hybrids this need not have rate 1/R."""
        return np.einsum("b,b...->...", self.weights, self.branch_uhs)

    @property
    def rate_uhs(self):
        """SA in g from inversion of the mean annual rate (site, return period, period)."""
        return self._solutions[-1]

    def with_solver(self, solver):
        """Use 'direct' or 'interpolate' on this model and the same stored curves."""
        if solver not in ("direct", "interpolate"):
            raise ValueError("Choose direct or interpolate.")
        return self if solver == self.solver else replace(self, solver=solver)

    def spectra(self):
        """Tabulate the two spectra and all branches. A missing Vs30 means study rock."""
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
            df[self.model + "_g"] = self.uhs.ravel()
            df[self.model + "_rate_g"] = self.rate_uhs.ravel()
        return df

    def select_zones(self, *, include_zones=None, exclude_zones=None):
        """Subset the area sources and solve the new spectra, keeping Woo fixed.

        Use the original full result to re-enable a zone. A target outside
        the stored intensity range is reported as NaN.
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
        """Retrieve A from B or A_E from B_E, preserving active zones and site settings."""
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
        """Save curves, both spectra, zone rates and model settings to a new HDF5 file."""
        from .storage import save_hazard

        return save_hazard(self, path)

    def save(self, prefix):
        """Write PREFIX.csv and a reloadable PREFIX.npz. Return the spectral table."""
        from .storage import save_npz

        dest = Path(prefix)
        dest.parent.mkdir(parents=True, exist_ok=True)
        df = self.spectra()
        df.to_csv(str(dest) + ".csv", index=False, float_format="%.14g", na_rep="NaN")
        save_npz(self, str(dest) + ".npz")
        return df


def load_curves(path):
    """Load a pre-release HDF5 or NPZ archive. Earlier B_E files used a different model."""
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
    model="B",
    *,
    vs30=None,
    periods=DEFAULT_PERIODS,
    return_periods=DEFAULT_RETURN_PERIODS,
    levels=LEVELS,
    solver="direct",
    include_zones=None,
    exclude_zones=None,
    workers=1,
):
    """Compute horizontal hazard for one site or a sequence of sites.

    sites: (lon, lat) in decimal degrees, rows of pairs or triples (lon, lat,
        vs30), or a DataFrame with lon, lat and optional vs30. Site order is
        preserved. West longitudes are negative.
    model: A, A_E, B, B_E, a path to a model XML file, or a Model.
    vs30: None or "rock" uses study rock. Supply m/s as a scalar or one
        value per pair to explore GMM-specific site terms. An explicit
        velocity is a sensitivity outside the published rock comparison.
    periods: 0 for PGA, then SA periods in [0.075, 3] seconds. The default
        adds 0.075 s to the 22 study measures. SA is at 5% damping.
    return_periods: one or more positive intervals in years.
    levels: strictly increasing accelerations in g. Unbracketed UHS levels
        are NaN. Extend this array for rarer events.
    solver: "direct" reevaluates scenario rates to solve the UHS on demand.
        "interpolate" uses log-log interpolation of the stored grid.
    include_zones, exclude_zones: choose one list of area IDs (1–15).
        Woo rates are independent of the selected area polygons.
    workers: positive process count. For scripts with multiprocessing use
        an if __name__ == "__main__" guard. Use one worker in notebooks.

    Returns a Hazard. Read mean_rate, uhs or rate_uhs, or call spectra().
    Example: calculate((-61.5,10.65), "B_E", periods=[0,.2,1]).spectra()
    """
    coords, velocity = _sites(sites, vs30)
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
    spec = load_model(model)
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
    return Hazard(spec, velocity, solver, workers, coords, ts, rp, x, numbers, z, w, var)
