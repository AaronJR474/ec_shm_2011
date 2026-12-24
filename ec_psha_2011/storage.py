"""Portable curve and deaggregation archives. All numeric datasets use float64 or integers."""

import json
from contextlib import contextmanager
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
import pandas as pd

from . import __version__
from . import summary as stats
from .models import DATA, Model

FORMAT = "ec-psha-2011/2"
ENGINE = version("openquake.engine")
# The data files that the calculations read.
INPUTS = (
    "catalogue/ec_catalogue_1530_2009.csv",
    "kanno_deep.csv",
    "kanno_shallow.csv",
    "source_zones/gmpe_sets.xml",
    "source_zones/source_zones.geojson",
    "source_zones/zone_parameters.csv",
)
FIELDS = (
    "coords",
    "periods_s",
    "return_periods_yr",
    "iml_g",
    "zone_rates",
    "zone_rate_variance",
    "woo_by_depth",
    "mean_rate",
    "propagated_rate_variance",
    "total_rate_variance",
    "branch_uhs",
    "weighted_sa",
    "rate_uhs",
    "effective_return_period_yr",
)
AXES = {
    "coords": "site,lon_lat",
    "zone_rates": "zone,site,period,level",
    "zone_rate_variance": "zone,site,period,level",
    "woo_by_depth": "kanno_zhao,shallow_deep,site,period,level",
    "mean_rate": "site,period,level",
    "total_rate_variance": "site,period,level",
    "propagated_rate_variance": "site,period,level",
    "branch_uhs": "branch,site,return_period,period",
    "weighted_sa": "site,return_period,period",
    "effective_return_period_yr": "site,return_period,period",
    "rate_uhs": "site,return_period,period",
}


def _inputs():
    """Identify the model data. Line endings, other files and the install location have no effect."""
    digest = sha256()
    for name in INPUTS:
        digest.update(name.encode())
        digest.update((DATA / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def _fields(q):
    obj = {k: value for k in FIELDS if (value := getattr(q, k)) is not None}
    return dict(
        obj,
        model=q.model,
        modified=q.modified,
        recurrence=q.spec.recurrence,
        package_version=__version__,
        openquake_version=ENGINE,
        settings=json.dumps(asdict(q.spec)),
        solver=q.solver,
        schema=FORMAT,
        inputs=_inputs(),
        zone_ids=np.asarray(q.zone_ids, dtype=int),
        vs30=np.asarray(q.vs30, dtype=float),
        weights=q.weights,
    )


def save_npz(q, path):
    """Save numerical arrays and JSON model settings without pickled objects."""
    np.savez_compressed(path, **_fields(q))


def _dataset(group, key, data):
    group.create_dataset(key, data=data, shuffle=True, compression="gzip", compression_opts=4)
    if key in AXES:
        group[key].attrs["axes"] = AXES[key]


def save_hazard(q, path):
    """Write one model to HDF5. Existing files are replaced after a successful write."""
    path = Path(path)
    values = _fields(q)
    with _writer(path, "hazard") as f:
        f.attrs["units"] = (
            "g, s, yr, km, m/s. vs30 NaN = 2011 study convention. Rates per yr. Variances per yr squared."
        )
        f.attrs["branches"] = "area,kanno,zhao" if q.spec.hybrid else "area"
        for key, val in values.items():
            if isinstance(val, (str, bool)):
                f.attrs[key] = val
            else:
                _dataset(f, key, val)
    return path


def load_hazard(path):
    """Recover the exact settings used in an HDF5 or NPZ hazard archive."""
    from .hazard import Hazard

    if h5py.is_hdf5(str(path)):
        with h5py.File(path, "r") as f:
            if f.attrs.get("kind") != "hazard":
                raise ValueError("Expected a hazard archive.")
            data = dict(f.attrs)
            data.update({k: v[...] for k, v in f.items()})
    else:
        with np.load(path, allow_pickle=False) as f:
            data = dict(f)
    if str(data.get("schema")) != FORMAT:
        raise ValueError(f"{path} was saved by an earlier version. Calculate it again.")
    if str(data.get("inputs")) != _inputs():
        raise ValueError(f"{path} was calculated from other model data. Calculate it again.")
    settings = json.loads(str(data["settings"]))
    for k in ("weights", "zone_ids"):
        settings[k] = tuple(settings[k])
    spec = Model(**settings)
    if str(data.get("recurrence", spec.recurrence)) != spec.recurrence:
        raise ValueError("Inconsistent archived recurrence.")
    vel = tuple(None if np.isnan(v) else float(v) for v in data["vs30"])
    q = Hazard(
        spec,
        vel,
        str(data["solver"]),
        1,
        data["coords"],
        data["periods_s"],
        data["return_periods_yr"],
        data["iml_g"],
        tuple(map(int, data["zone_ids"])),
        data["zone_rates"],
        data.get("woo_by_depth"),
        data["zone_rate_variance"],
    )
    q.__dict__["_solutions"] = np.concatenate((data["branch_uhs"], data["rate_uhs"][None]))
    q.__dict__["_effective"] = data["effective_return_period_yr"]
    if q._effective.shape != q.rate_uhs.shape or bool(data["modified"]) != q.modified:
        raise ValueError("Inconsistent archived model settings.")
    if (
        not np.allclose(q.mean_rate, data["mean_rate"], atol=1e-15, rtol=1e-12)
        or not np.allclose(q.weighted_sa, data["weighted_sa"], equal_nan=True)
        or not np.array_equal(q.weights, data["weights"])
    ):
        raise ValueError("Stored curves and model settings disagree.")
    return q


def save_deaggregations(results, path):
    """Write several deaggregations of one model to an HDF5 file.

    Parameters
    ----------
    results : iterable of Deaggregation
        A list or a generator. A generator keeps one cube in memory at a time.
    path : path
        Destination. An existing file is replaced once the new one is complete.

    Returns
    -------
    Path

    Raises
    ------
    ValueError
        If the results are empty or mix models or area rates.

    Examples
    --------
    >>> save_deaggregations(  # doctest: +SKIP
    ...     (deaggregate(q, site=i, period=0.2, return_period=2475) for i in range(len(q.coords))),
    ...     "results/deaggregation_B_E.h5",
    ... )
    """
    path = Path(path)
    with _writer(path, "deaggregation") as f:
        f.attrs["units"] = "g, s, yr, km, m/s. Rates per yr. Missing vs30 = 2011 study convention."
        for i, row in enumerate(results):
            if i == 0:
                f.attrs["model"] = row.model
                f.attrs["recurrence"] = row.recurrence
            if row.recurrence != f.attrs["recurrence"]:
                raise ValueError("Store each recurrence convention in a separate file.")
            if row.model != f.attrs["model"]:
                raise ValueError("Store each model in a separate deaggregation file.")
            g = f.create_group(f"case_{i:07d}")
            for key, val in vars(row).items():
                if key == "contributions":
                    t = g.create_group(key)
                    for k, series in val.items():
                        if k in ("rate", "fraction"):
                            t[k] = series.to_numpy(float)
                        else:
                            t.create_dataset(k, data=series.tolist(), dtype=h5py.string_dtype())
                elif isinstance(val, (tuple, np.ndarray)):
                    _dataset(g, key, val)
                elif val is not None:
                    g.attrs[key] = val
            if row.moments is not None:
                g["moments"].attrs["columns"] = stats.MOMENTS
                g["summary"] = row.summary()[list(stats.COLUMNS)].to_numpy()
                stats.describe(g["summary"])
            g.attrs["total_rate"] = row.total_rate
            g["rates"].attrs["axes"] = "magnitude,distance,epsilon"
        if not len(f):
            raise ValueError("Supply at least one deaggregation.")
    return path


def load_deaggregations(path):
    """Read the deaggregations in a file one at a time.

    Parameters
    ----------
    path : path
        A file from save_deaggregations, or a file in the deagg folder of a regional run.

    Yields
    ------
    Deaggregation
        In the order of the file. For a regional run, site is the site_id of the land grid.

    Raises
    ------
    ValueError
        If the file is of another type or its totals disagree.

    Examples
    --------
    >>> for d in load_deaggregations("results/deaggregation_B_E.h5"):  # doctest: +SKIP
    ...     print(d.site, d.iml_g)
    """
    from .deaggregation import Deaggregation

    with h5py.File(path, "r") as f:
        if f.attrs.get("kind") == "regional_deaggregation":
            from .regional_deagg import read_case

            for i in range(len(f["site_id"])):
                yield read_case(f, i)
            return
        if f.attrs.get("kind") != "deaggregation" or f.attrs.get("schema") != FORMAT:
            raise ValueError("Expected a deaggregation file from save_deaggregations.")
        for name in sorted(f):
            g = f[name]
            obj = dict(g.attrs)
            total = obj.pop("total_rate")
            obj.setdefault("return_period", None)
            obj.setdefault("vs30", None)
            obj.update(
                {k: g[k][...] for k in ("rates", "mag_edges", "distance_edges", "epsilon_edges")}
            )
            if "moments" in g:
                obj["moments"] = g["moments"][:]
            obj["zone_ids"] = tuple(map(int, g["zone_ids"]))
            c = g["contributions"]
            obj["contributions"] = pd.DataFrame(
                {
                    k: c[k][...] if k in ("rate", "fraction") else c[k].asstr()[...]
                    for k in ("branch", "source", "gmm", "component", "rate", "fraction")
                }
            )
            row = Deaggregation(**obj)
            if not np.allclose(
                [row.total_rate, row.contributions.rate.sum()], total, rtol=1e-10, atol=0
            ):
                raise ValueError("Inconsistent deaggregation totals.")
            yield row


@contextmanager
def _writer(path, kind):
    """Replace the destination atomically, including on Windows."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        stage = Path(tmp.name)
    try:
        with h5py.File(stage, "w") as file:
            file.attrs.update(
                kind=kind, schema=FORMAT, package_version=__version__, openquake_version=ENGINE
            )
            yield file
        stage.replace(path)
    finally:
        stage.unlink(missing_ok=True)
