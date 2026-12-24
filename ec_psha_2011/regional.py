"""Hazard curves, uniform hazard spectra and deaggregation across the land grid.

run_grid goes from the grid to the finished results. It keeps everything in one run folder
and calculates only what is missing, so you can add islands, models or deaggregation later.
Use calculate and deaggregate for a detailed study of one site or a change of site
conditions. The regional results use the 2011 study site convention.

A run folder contains

    settings.json   settings that every result in the folder shares
    batches/        curves and spectra for each island, in restartable parts
    UHS/            exported spectra, from export_region
    haz_curves/     exported hazard curves, from export_region
    deagg/          one file per island, model, period and return period
"""

import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
from math import isclose
from numbers import Integral
from pathlib import Path
from shutil import rmtree
from time import monotonic
from types import SimpleNamespace

import h5py
import numpy as np

from . import __version__
from .constants import DEFAULT_PERIODS, DEFAULT_RETURN_PERIODS, LEVELS
from .models import MODELS, load_model
from .regional_deagg import bin_edges, join_cases, read_case, site_cubes, write_cases
from .storage import ENGINE, _dataset, _inputs, _writer

SCHEMA = "ec-shm-regional/3"
BATCH = 256  # Sites in one file of curves and spectra.
BLOCK = 16  # Sites deaggregated together by one worker.
FIELDS = ("mean_rate", "weighted_sa", "rate_uhs", "effective_return_period_yr")


def target_name(period, return_period):
    """Name a target in file names, for example SA0.2s_2475yr or PGA_475yr."""
    return f"{'PGA' if period == 0 else f'SA{period:g}s'}_{return_period:g}yr"


def _digest(sites):
    """Identify the ordered rows, including the grid IDs and outline assignments."""
    digest = sha256()
    for col in ("site_id", "objectid", "lon", "lat", "on_grid"):
        digest.update(sites[col].to_numpy().astype("<f8" if col in ("lon", "lat") else "<i8").tobytes())
    return digest.hexdigest()


def _same(a, b):
    """Compare two settings. The last digits of a level can change with the NumPy version."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float) and isinstance(b, float):
        return isclose(a, b, rel_tol=1e-12)
    return a == b


def _agree(path, wanted):
    """Store the shared settings on the first call. Later, stop and name any difference."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".partial")
        temp.write_text(json.dumps(wanted, sort_keys=True, indent=2, allow_nan=False), encoding="utf8")
        temp.replace(path)
    stored = json.loads(path.read_text(encoding="utf8"))
    keys = sorted(stored.keys() | wanted.keys())
    changed = [k for k in keys if not _same(stored.get(k), wanted.get(k))]
    if changed:

        def show(v):
            text = json.dumps(v)
            return text if len(text) < 60 else text[:57] + "..."

        detail = "; ".join(f"{k} is {show(stored.get(k))}, not {show(wanted.get(k))}" for k in changed)
        raise ValueError(
            f"{path.parent} already holds results with other settings ({detail}). "
            "Choose a new output folder or restore these settings."
        )
    return sha256(path.read_bytes()).hexdigest()


def _open_run(sites, output, periods, returns, zone_rates):
    """Bind a folder to one grid, one set of spectra and one version of the model inputs."""
    root = Path(output)
    run_id = _agree(
        root / "settings.json",
        {
            "schema": SCHEMA,
            "version": __version__,
            "inputs": _inputs(),
            "coastline_sha256": sites.attrs.get("coastline_sha256"),
            "spacing_m": sites.attrs.get("spacing_m"),
            "n_sites": len(sites),
            "sites_sha256": _digest(sites),
            "site_condition": "study convention",
            "zone_rates": zone_rates or "published",
            "periods_s": list(periods),
            "return_periods_yr": list(returns),
            "iml_g": LEVELS.tolist(),
        },
    )
    return root, run_id


def _stored(output):
    """Settings and identifier of an existing run."""
    path = Path(output) / "settings.json"
    if not path.is_file():
        raise FileNotFoundError(f"No results in {path.parent}. Use run_grid first.")
    return json.loads(path.read_text(encoding="utf8")), sha256(path.read_bytes()).hexdigest()


def _hazard_file(path, q, rows, run_id):
    """Store mean curves, both spectra and the return period of the weighted SA."""
    with _writer(path, "regional_mean") as f:
        f.attrs.update(
            schema=SCHEMA,
            model=q.model,
            modified=q.modified,
            recurrence=q.spec.recurrence,
            solver=q.solver,
            run_id=run_id,
            site_condition="study convention",
            units="g, s, yr, annual exceedance per year, WGS84 longitude and latitude",
        )
        for key in ("coords", "periods_s", "return_periods_yr", "iml_g", *FIELDS):
            _dataset(f, key, getattr(q, key))
        for key in ("site_id", "objectid", "on_grid"):
            _dataset(f, key, rows[key].to_numpy())


def _check(f, model, run_id, rows):
    """Reject a file from another run or for other sites."""
    if (
        f.attrs.get("model") != model
        or f.attrs.get("run_id") != run_id
        or not np.array_equal(f["site_id"][:], rows.site_id)
        or not np.array_equal(f["coords"][:], rows[["lon", "lat"]])
    ):
        raise ValueError(f"Inconsistent results in {f.filename}. Remove this file and run again.")


def _batches(root, label, rows):
    """Yield the file stem and rows of each part of one island or place."""
    from .grid import _slug

    for i, start in enumerate(range(0, len(rows), BATCH)):
        yield root / "batches" / _slug(label) / f"{i:04d}", rows.iloc[start : start + BATCH]


def _part(stem, model):
    return stem.parent / f"{model}_{stem.name}.h5"


def _home(root, sites, label, rows, models):
    """Find the stored place that already contains an island, if it is complete."""
    place = rows.place.iloc[0]
    whole = sites[sites.place == place]
    if label == place or all(
        _part(stem, m).is_file() for stem, _ in _batches(root, place, whole) for m in models
    ):
        return place, whole
    return label, rows


def _spectra(root, sites, label, rows, model, run_id, fields=("rate_uhs",)):
    """Read stored arrays for the rows of one island or place, in grid order."""
    home, whole = _home(root, sites, label, rows, (model,))
    found = {key: [] for key in fields}
    for stem, part in _batches(root, home, whole):
        with h5py.File(_part(stem, model), "r") as f:
            _check(f, model, run_id, part)
            for key in fields:
                found[key].append(f[key][:])
    use = np.isin(whole.site_id.to_numpy(), rows.site_id.to_numpy())
    return {key: np.concatenate(v)[use] for key, v in found.items()}


def _hazard(root, sites, units, models, periods, returns, zone_rates, run_id, workers, progress):
    """Calculate the missing curves and spectra of every requested island."""
    region = None
    for label, rows in units.items():
        home, whole = _home(root, sites, label, rows, models)
        parts = list(_batches(root, home, whole))
        for i, (stem, part) in enumerate(parts):
            start = monotonic()
            missing = [m for m in models if not _part(stem, m).is_file()]
            for model in set(models) - set(missing):
                with h5py.File(_part(stem, model), "r") as f:
                    _check(f, model, run_id, part)
            if missing:
                if region is None:
                    from .regional_tables import Region

                    if progress:
                        progress("shared tables", label, 0, 1)
                    region = Region(models, periods, returns, zone_rates=zone_rates, threads=workers)

                report = progress and partial(progress, "curves and spectra", label)
                solved = region.solve(part[["lon", "lat"]].to_numpy(), report)
                for model in missing:
                    _hazard_file(_part(stem, model), solved[model], part, run_id)
            yield {
                "stage": "hazard",
                "place": label,
                "part": i + 1,
                "parts": len(parts),
                "n_sites": int(part.site_id.isin(rows.site_id).sum()),
                "status": "calculated" if missing else "on disk",
                "seconds": monotonic() - start,
                "path": stem.parent,
            }


def _deagg_block(job):
    """Deaggregate a block of sites and write one file. Runs in a worker process."""
    models, targets, wanted, sites, levels, bins, zone_rates, attrs, path = job
    edges = bin_edges(bins)
    cases = {pair: [] for pair in wanted}
    for i, (lon, lat) in enumerate(sites[["lon", "lat"]].to_numpy()):
        found = site_cubes(
            (lon, lat),
            targets,
            {m: levels[m][i] for m in models},
            models,
            bins=bins,
            zone_rates=zone_rates,
        )
        for model, t in wanted:
            cube, sources, raw = found[model]
            rates = {k: v[t] for k, v in sources.items()}
            cases[model, t].append((levels[model][i][t], cube[t], rates, raw[t]))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    with h5py.File(temp, "w") as f:
        for (model, t), values in cases.items():
            spec = load_model(model, zone_rates=zone_rates)
            period, rp = targets[t]
            about = {
                "model": model,
                "modified": spec.modified,
                "recurrence": spec.recurrence,
                "distance": (bins or {}).get("distance", "r_hyp"),
                "period_s": period,
                "return_period_yr": rp,
                **attrs,
            }
            group = f.create_group(f"{model}/{target_name(period, rp)}")
            write_cases(group, about, sites, edges, spec.zone_ids, values)
    temp.replace(path)
    return path


def _case_file(root, label, model, target):
    from .grid import _slug

    return root / "deagg" / _slug(label) / f"deagg_{model}_{target_name(*target)}.h5"


def _missing_cases(root, label, rows, models, targets, run_id):
    """Pairs of model and target index that are not stored for an island or its place."""
    missing = []
    for model in models:
        for t, target in enumerate(targets):
            path = _case_file(root, label, model, target)
            if path.is_file():
                with h5py.File(path, "r") as f:
                    _check(f, model, run_id, rows)
            elif not _case_file(root, rows.place.iloc[0], model, target).is_file():
                missing.append((model, t))
    return missing


def _finished_blocks(folder, names, run_id):
    """Blocks left by an interrupted run are used again, whichever targets they hold."""
    ready = {}
    for path in sorted(folder.glob("*.h5")):
        with h5py.File(path, "r") as f:
            for pair, name in names.items():
                if name in f and f[name].attrs["run_id"] == run_id:
                    ready.setdefault(int(path.name[:5]), {})[pair] = path
    return ready


def _deaggregation(root, sites, label, rows, models, targets, bins, spec, run_id, workers, progress):
    """Calculate the missing deaggregation of one island from its mean-rate spectra."""
    begun = monotonic()
    folder = _case_file(root, label, models[0], targets[0]).parent
    missing = _missing_cases(root, label, rows, models, targets, run_id)
    starts = range(0, len(rows), BLOCK) if missing else [0]
    done = 0

    def finished(count, path, status):
        return {
            "stage": "deaggregation",
            "place": label,
            "part": done,
            "parts": len(starts),
            "n_sites": count,
            "status": status,
            "seconds": monotonic() - begun,
            "path": path,
        }

    if not missing:
        done = 1
        yield finished(len(rows), folder, "on disk")
        return
    names = {(m, t): f"{m}/{target_name(*targets[t])}" for m, t in missing}
    parts = folder / "parts"
    ready = _finished_blocks(parts, names, run_id)
    ri = [spec["return_periods_yr"].index(rp) for _, rp in targets]
    ti = [spec["periods_s"].index(t) for t, _ in targets]
    levels = {
        m: _spectra(root, sites, label, rows, m, run_id)["rate_uhs"][:, ri, ti] for m in dict(missing)
    }
    attrs = {
        "run_id": run_id,
        "site_condition": "study convention",
        "package_version": __version__,
        "openquake_version": ENGINE,
    }
    tag = sha256(json.dumps(sorted(names.values())).encode()).hexdigest()[:8]
    jobs = {}
    for i, start in enumerate(starts):
        block = rows.iloc[start : start + BLOCK]
        need = [pair for pair in missing if pair not in ready.get(i, {})]
        if not need:
            done += 1
            yield finished(len(block), parts, "on disk")
            continue
        used = tuple(m for m in models if m in dict(need))
        chosen = {m: levels[m][start : start + BLOCK] for m in used}
        path = parts / f"{i:05d}_{tag}.h5"
        jobs[i] = used, targets, need, block, chosen, bins, spec["zone_rates"], attrs, path
    if progress and jobs:
        progress("deaggregation", label, done, len(starts))
    pool = ProcessPoolExecutor(workers) if workers > 1 and len(jobs) > 1 else None
    try:
        if pool:
            futures = {pool.submit(_deagg_block, job): i for i, job in jobs.items()}
            results = ((futures[f], f.result()) for f in as_completed(futures))
        else:
            results = ((i, _deagg_block(job)) for i, job in jobs.items())
        for i, path in results:
            ready.setdefault(i, {}).update(dict.fromkeys(jobs[i][2], path))
            done += 1
            yield finished(len(jobs[i][3]), path, "calculated")
    finally:
        if pool:
            pool.shutdown(cancel_futures=True)
    for k, ((model, t), name) in enumerate(names.items()):
        if progress:
            progress("joining files", label, k + 1, len(names))
        blocks = [ready[i][model, t] for i in range(len(starts))]
        join_cases(_case_file(root, label, model, targets[t]), blocks, name, rows)
    rmtree(parts)


def _choices(models, periods, returns, targets, workers):
    """Validate the calculation options shared by both public functions."""
    models = (models,) if isinstance(models, str) else tuple(models)
    if not models or len(set(models)) != len(models) or not set(models) <= set(MODELS):
        raise ValueError(f"Select unique models from {MODELS}.")
    if not isinstance(workers, Integral) or isinstance(workers, bool) or workers < 1:
        raise ValueError("workers must be a positive integer.")
    periods, returns = tuple(map(float, periods)), tuple(map(float, returns))
    targets = tuple((float(t), float(rp)) for t, rp in targets)
    if len(set(targets)) != len(targets) or any(
        t not in periods or rp not in returns for t, rp in targets
    ):
        raise ValueError(
            "Give distinct targets whose periods and return periods are part of the stored spectra: "
            f"{periods} s and {returns} years."
        )
    return tuple(m for m in MODELS if m in models), periods, returns, targets


def _bins(bins):
    """Validate custom bins and return a form that can be stored as JSON."""
    bins = dict(bins or {})
    if not set(bins) <= {"mag_edges", "distance_edges", "epsilon_edges", "distance"}:
        raise ValueError("Supply only distance and bin edges in bins.")
    if bins.setdefault("distance", "r_hyp") not in ("r_hyp", "r_epi"):
        raise ValueError("Choose r_hyp or r_epi.")
    for key in bins.keys() - {"distance"}:
        edges = np.asarray(bins[key], dtype=float)
        if edges.ndim != 1 or len(edges) < 2 or not (edges[1:] > edges[:-1]).all():
            raise ValueError(f"Check the increasing edges in {key}.")
        bins[key] = edges.tolist()
    m, r, e = bin_edges(bins)
    shown = {"mag_edges": m, "distance_edges_km": r, "epsilon_edges": e}
    text = {k: [v if np.isfinite(v) else str(v) for v in edges.tolist()] for k, edges in shown.items()}
    return bins, {"distance": bins["distance"], **text}


def run_grid(
    sites,
    output,
    *,
    places=None,
    deagg_places=None,
    models=MODELS,
    zone_rates=None,
    periods=DEFAULT_PERIODS,
    return_periods=DEFAULT_RETURN_PERIODS,
    targets=(),
    bins=None,
    workers=1,
    progress=None,
):
    """Calculate hazard curves, spectra and optional deaggregation over the land grid.

    The function works through each island and stores every finished part. Results that are
    already in the output folder are checked and reused. You can therefore stop at any
    point and run the same call again, start with one island and add the rest later, or
    come back for deaggregation once the spectra are finished. A change to the grid,
    spectra or area rates needs a new output folder, and the error names the difference.

    Curves and spectra come from tables shared by all sites, which agree with calculate to
    within 1e-5 of the spectral acceleration at the tested sites. Deaggregation uses the
    stored mean-rate acceleration of each model at 1/return period.

    Parameters
    ----------
    sites : DataFrame
        The complete site table from land_grid or read_grid. Use places to choose islands.
    output : path
        Folder for this run. It is created if needed.
    places : str or sequence of str, optional
        Where to calculate curves and spectra, by place ("Trinidad and Tobago") or island
        ("Tobago"). None covers the whole region. See grid.select_sites.
    deagg_places : str or sequence of str, optional
        Where to deaggregate, which can differ from places. None uses places.
    models : sequence of str
        Any of "A", "A_E", "B" and "B_E".
    zone_rates : str, optional
        "published" (default) or "class_edge" for the area-rate sensitivity.
    periods : sequence of float
        Oscillator periods in seconds. Use 0 for PGA.
    return_periods : sequence of float
        Return periods in years.
    targets : sequence of (float, float)
        Pairs of period (s) and return period (years) to deaggregate. Empty for none.
    bins : dict, optional
        distance ("r_hyp" or "r_epi"), mag_edges, distance_edges and epsilon_edges, as in
        deaggregate.
    workers : int
        Threads for the curves and spectra, and processes for the deaggregation. In a
        script, place the call under if __name__ == "__main__".
    progress : callable, optional
        Called as progress(stage, place, done, count) within each part.

    Yields
    ------
    dict
        One entry per finished part: stage ("hazard" or "deaggregation"), place, part,
        parts, n_sites, status ("calculated" or "on disk"), seconds and path.

    Raises
    ------
    ValueError
        For an unknown place, an invalid option or a folder with other settings.

    Examples
    --------
    >>> sites, islands = land_grid("data/ec_coastlines.shp", 450)  # doctest: +SKIP
    >>> for part in run_grid(sites, "results/region", workers=8):  # doctest: +SKIP
    ...     print(part["place"], part["part"], "/", part["parts"], part["status"])

    Add the deaggregation of two islands to the same folder:

    >>> for part in run_grid(sites, "results/region", workers=8,  # doctest: +SKIP
    ...                      deagg_places=["Barbados", "Dominica"],
    ...                      targets=[(0.2, 2475), (0.0, 475)]):
    ...     print(part["stage"], part["place"], part["status"])
    """
    from .grid import _units

    if progress is not None and not callable(progress):
        raise TypeError("progress must be callable or None.")
    if "vs30" in sites.columns:
        raise ValueError("The regional calculation has no site terms. Use calculate for a Vs30.")
    models, periods, returns, targets = _choices(models, periods, return_periods, targets, workers)
    bins, shown = _bins(bins)
    units = _units(sites, places)
    if not np.array_equal(sites.site_id, np.arange(len(sites))):
        raise ValueError("Pass the complete grid. Choose islands with places.")
    cases = units if deagg_places is None else _units(sites, deagg_places)
    root, run_id = _open_run(sites, output, periods, returns, zone_rates)
    spec, _ = _stored(root)
    if targets:
        _agree(root / "deagg" / "settings.json", shown)
        # Deaggregation needs the spectra of its own islands as well.
        extra = {k: v for k, v in cases.items() if k not in units and v.place.iloc[0] not in units}
        units = {**units, **extra}
    yield from _hazard(
        root, sites, units, models, periods, returns, zone_rates, run_id, workers, progress
    )
    for label, rows in cases.items() if targets else ():
        yield from _deaggregation(
            root, sites, label, rows, models, targets, bins, spec, run_id, workers, progress
        )


def deaggregate_grid(
    sites, output, targets, *, places=None, models=MODELS, bins=None, workers=1, progress=None
):
    """Add deaggregation to a run folder.

    This is the last stage of run_grid under its own name. It takes the periods, return
    periods and area rates from the folder and reads the stored spectra. If the folder is
    empty or an island is missing, its curves and spectra are calculated first. Finished
    results are reused.

    Parameters
    ----------
    sites : DataFrame
        The complete site table from land_grid or read_grid.
    output : path
        Run folder, existing or new.
    targets : sequence of (float, float)
        Pairs of period in seconds (0 for PGA) and return period in years.
    places : str or sequence of str, optional
        Places or islands to deaggregate. None covers the whole region.
    models, bins, workers, progress : optional
        As in run_grid.

    Yields
    ------
    dict
        One entry per finished part, as in run_grid.

    Examples
    --------
    >>> for part in deaggregate_grid(sites, "results/region", [(0.2, 2475)],  # doctest: +SKIP
    ...                              places="Dominica", workers=8):
    ...     print(part["part"], "/", part["parts"])
    """
    options = {}
    if (Path(output) / "settings.json").is_file():
        spec, _ = _stored(output)
        options = {
            "periods": spec["periods_s"],
            "return_periods": spec["return_periods_yr"],
            "zone_rates": spec["zone_rates"],
        }
    if places is None:
        places = list(dict.fromkeys(sites.place))
    yield from run_grid(
        sites,
        output,
        places=places,
        models=models,
        targets=targets,
        bins=bins,
        workers=workers,
        progress=progress,
        **options,
    )


def nearest_site(sites, polygons, lon, lat):
    """Find the grid site closest to a location, on the same island.

    Parameters
    ----------
    sites : DataFrame
        Site table from land_grid or read_grid.
    polygons : dict
        Island polygons from grid.outlines.
    lon, lat : float
        Location in WGS84 degrees, with longitude negative west of Greenwich.

    Returns
    -------
    dict
        The matched site_id, objectid, island, place, lon and lat, and offset_m, the
        distance from the requested location in metres. Pass it to read_site.

    Raises
    ------
    ValueError
        If the location is offshore or its island has no grid site. A result is never
        borrowed from a neighbouring island.

    Examples
    --------
    >>> point = nearest_site(sites, polygons, -61.50, 10.65)  # doctest: +SKIP
    """
    from pyproj import Geod
    from shapely import Point

    if not np.isfinite([lon, lat]).all() or abs(lon) > 180 or abs(lat) > 90:
        raise ValueError("Supply longitude and latitude in decimal degrees.")
    point = Point(lon, lat)
    keys = [key for key, polygon in polygons.items() if polygon.covers(point)]
    if not keys:
        raise ValueError("The requested coordinate is outside the supplied land outlines.")
    block = sites[sites.objectid.isin(keys)]
    if not len(block):
        raise ValueError(
            "This outline has no grid centre. Use a finer grid or calculate the site directly."
        )
    n = len(block)
    metres = Geod(ellps="WGS84").inv(
        np.full(n, float(lon)), np.full(n, float(lat)), block.lon.to_numpy(), block.lat.to_numpy()
    )[2]
    row = block.iloc[int(np.argmin(metres))]
    return {
        "site_id": int(row.site_id),
        "objectid": int(row.objectid),
        "island": row.island,
        "place": row.place,
        "lon": float(row.lon),
        "lat": float(row.lat),
        "offset_m": float(np.min(metres)),
    }


def _locate(path, point, run_id, model):
    """Row of a site in one stored file, or None when the file does not hold it."""
    if not path.is_file():
        return None
    with h5py.File(path, "r") as f:
        ids = f["site_id"][:]
        row = int(np.searchsorted(ids, point["site_id"]))
        if row == len(ids) or ids[row] != point["site_id"]:
            return None
        if (
            f.attrs["run_id"] != run_id
            or f.attrs["model"] != model
            or not np.array_equal(f["coords"][row], [point["lon"], point["lat"]])
        ):
            raise ValueError(f"The site and {path.name} disagree. Check the grid and output folder.")
    return row


def read_site(output, point, *, period=None, return_period=2475):
    """Read the stored results of every model at one grid site.

    Parameters
    ----------
    output : path
        Run folder used by run_grid.
    point : dict
        Site from nearest_site.
    period : float, optional
        Oscillator period in seconds of the deaggregation to read, with 0 for PGA. None
        reads the curves and spectra alone.
    return_period : float
        Return period in years of the deaggregation.

    Returns
    -------
    dict
        For each model, an object with coords, periods_s, return_periods_yr, iml_g,
        mean_rate, weighted_sa, rate_uhs, effective_return_period_yr and deaggregation (a
        Deaggregation or None). It can be passed to plotting.curves, summary_plot and
        deaggregation_panels.

    Raises
    ------
    FileNotFoundError
        If the site or the requested deaggregation has not been calculated.

    Examples
    --------
    >>> view = read_site("results/region", point, period=0.2, return_period=2475)  # doctest: +SKIP
    >>> view["B_E"].deaggregation.summary()  # doctest: +SKIP
    """
    from .grid import _slug

    root = Path(output)
    _, run_id = _stored(root)
    slugs = [_slug(point[k]) for k in ("place", "island") if point[k]]
    result = {}
    for model in MODELS:
        pairs = [
            (root / "UHS" / f"UHS_{model}{s}.h5", root / "haz_curves" / f"haz_curves_{model}{s}.h5")
            for s in ("", *("_" + s for s in slugs))
        ]
        for slug in slugs:
            pairs += [(p, p) for p in sorted((root / "batches" / slug).glob(f"{model}_[0-9]*.h5"))]
        for spectra, curves in pairs:
            row = _locate(spectra, point, run_id, model) if curves.is_file() else None
            if row is not None:
                break
        else:
            continue
        q = SimpleNamespace(model=model, site_id=point["site_id"], deaggregation=None)
        with h5py.File(spectra, "r") as u, h5py.File(curves, "r") as c:
            q.recurrence, q.modified = u.attrs["recurrence"], bool(u.attrs["modified"])
            q.coords = u["coords"][row : row + 1]
            q.periods_s, q.return_periods_yr = u["periods_s"][:], u["return_periods_yr"][:]
            q.iml_g, q.mean_rate = c["iml_g"][:], c["mean_rate"][row : row + 1]
            for key in FIELDS[1:]:
                setattr(q, key, u[key][row : row + 1])
        result[model] = q
    if not result:
        raise FileNotFoundError(
            f"Site {point['site_id']} on {point['island'] or point['place']} is not calculated yet."
        )
    if period is not None:
        target = float(period), float(return_period)
        for model, q in result.items():
            for label in filter(None, (point["place"], point["island"])):
                path = _case_file(root, label, model, target)
                row = _locate(path, point, run_id, model)
                if row is not None:
                    with h5py.File(path, "r") as f:
                        q.deaggregation = read_case(f, row)
                    break
        if all(q.deaggregation is None for q in result.values()):
            raise FileNotFoundError(
                f"{target_name(*target)} is not deaggregated for {point['place']}. "
                "Add it with deaggregate_grid."
            )
    return result
