"""Portable HDF5 files, web files and figures from the results in a run folder."""

import json
import shutil
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from . import __version__
from .models import DATA, MODELS, catalogue, zone_table
from .regional import (
    FIELDS,
    SCHEMA,
    _batches,
    _case_file,
    _check,
    _home,
    _part,
    _spectra,
    _stored,
    target_name,
)
from .regional_deagg import read_case
from .storage import _writer

WEB = Path(__file__).parent / "web"
PAGE_BLOCK = 16  # Neighbouring sites that share one compressed block on the web page.
STATISTICS = ("iml", "m", "ms", "r", "rs", "e", "es", "m2", "r2", "c2", "m3", "r3", "e3", "c3")


def _finished(root, sites, units, models=MODELS):
    """Models whose curves and spectra are stored for every requested island."""
    found = []
    for model in models:
        complete = True
        for label, rows in units.items():
            home, whole = _home(root, sites, label, rows, (model,))
            complete &= all(_part(stem, model).is_file() for stem, _ in _batches(root, home, whole))
        if complete:
            found.append(model)
    if not found:
        raise FileNotFoundError(f"Finish run_grid for {', '.join(units)} before exporting.")
    return tuple(found)


def export_region(output, sites, *, places=None, progress=None):
    """Combine the stored parts into one spectra file and one curve file per model.

    The files go to the UHS and haz_curves folders of the run. Without places they cover
    the whole region, for example UHS/UHS_B_E.h5. With places there is one file for each
    name, for example UHS/UHS_B_E_dominica.h5. Existing files are checked and kept.
    Deaggregation is already stored in one file per island, model and target.

    Parameters
    ----------
    output : path
        Run folder used by run_grid.
    sites : DataFrame
        The complete site table of that run.
    places : str or sequence of str, optional
        Places or islands to export separately. None exports the region.
    progress : callable, optional
        Called as progress(filename, number of sites) while each file is written.

    Returns
    -------
    list of Path
        The exported files.

    Raises
    ------
    FileNotFoundError
        If part of the requested area has not been calculated.

    Examples
    --------
    >>> export_region("results/region", sites)  # doctest: +SKIP
    >>> export_region("results/region", sites, places="Dominica")  # doctest: +SKIP
    """
    from .grid import _slug, _units

    root = Path(output)
    spec, run_id = _stored(root)
    units = _units(sites, places)
    models = _finished(root, sites, units)
    groups = {"": units} if places is None else {f"_{_slug(k)}": {k: v} for k, v in units.items()}
    files = []
    for product in ("UHS", "haz_curves"):
        for suffix, chosen in groups.items():
            rows = sites[np.isin(sites.site_id, np.concatenate([r.site_id for r in chosen.values()]))]
            for model in models:
                path = root / product / f"{product}_{model}{suffix}.h5"
                files.append(path)
                if path.is_file():
                    with h5py.File(path, "r") as f:
                        _check(f, model, run_id, rows)
                    if progress:
                        progress(path.name, len(rows))
                    continue
                _export(path, product, model, root, sites, chosen, rows, spec, run_id, progress)
    return files


def _export(path, product, model, root, sites, units, rows, spec, run_id, progress):
    """Write one product for one model, reading an island at a time."""
    hybrid = model.startswith("B")
    fields = ("mean_rate",) if product == "haz_curves" else FIELDS[1:]
    axis = "iml_g" if product == "haz_curves" else "return_periods_yr"
    with _writer(path, f"regional_{'curves' if product == 'haz_curves' else 'uhs'}") as f:
        for key in ("site_id", "objectid", "on_grid"):
            f[key] = rows[key].to_numpy()
        f["coords"] = rows[["lon", "lat"]].to_numpy()
        f["coords"].attrs["columns"] = "longitude,latitude (WGS84 degrees)"
        f["periods_s"], f[axis] = spec["periods_s"], spec[axis]
        order = ("period", "level") if product == "haz_curves" else ("return_period", "period")
        shape = (len(spec["periods_s"]), len(spec[axis]))
        shape = shape if product == "haz_curves" else shape[::-1]
        for key in fields:
            if key == "rate_uhs" and not hybrid:
                f[key] = f["weighted_sa"]  # A hard link, because the area spectra coincide.
                continue
            data = f.create_dataset(
                key,
                (len(rows), *shape),
                dtype="f8",
                chunks=(min(256, len(rows)), *shape),
                compression="gzip",
                shuffle=True,
                fletcher32=True,
            )
            data.attrs["axes"] = ",".join(("site", *order))
        start = 0
        for label, part in units.items():
            found = _spectra(root, sites, label, part, model, run_id, fields)
            for key, values in found.items():
                if not np.isfinite(values).all() or (key != "mean_rate" and (values <= 0).any()):
                    raise ValueError(f"Invalid {key} for {model} on {label}.")
                if key != "rate_uhs" or hybrid:
                    f[key][start : start + len(part)] = values
                elif not np.array_equal(values, found["weighted_sa"]):
                    raise ValueError(f"The area spectra differ for {model} on {label}.")
            start += len(part)
            if progress:
                progress(path.name, len(part))
        f.attrs.update(
            schema=SCHEMA,
            model=model,
            run_id=run_id,
            solver="tables",
            recurrence=spec["zone_rates"],
            modified=spec["zone_rates"] != "published",
            spacing_m=spec["spacing_m"] or np.nan,
            site_condition=spec["site_condition"],
            version=__version__,
            units="g, seconds, years, annual exceedance rate (1/yr)",
            complete=True,
        )


def _targets(root, spec, run_id, label, models):
    """Targets stored for one island in every model."""
    found = [
        (t, rp)
        for t in spec["periods_s"]
        for rp in spec["return_periods_yr"]
        if all(_case_file(root, label, m, (t, rp)).is_file() for m in models)
    ]
    for target in found:
        for model in models:
            with h5py.File(_case_file(root, label, model, target), "r") as f:
                if f.attrs["run_id"] != run_id:
                    raise ValueError(f"{f.filename} belongs to another run.")
    return found


def _page_units(root, sites, spec, run_id):
    """Rows and deaggregation targets of each place on the page, with the models they share.

    An island appears under its own name if it was calculated or deaggregated alone.
    """
    from .grid import _key, _units

    units, stored, models = {}, {}, None
    for place, whole in _units(sites).items():
        islands = {
            name: rows
            for name, rows in whole[whole.island != ""].groupby("island", sort=True)
            if _key(name) != _key(place)
        }
        found = {}
        for label, rows in {place: whole, **islands}.items():
            try:
                found[label] = _finished(root, sites, {label: rows})
            except FileNotFoundError:
                continue
        if not found:
            continue
        cases = {label: _targets(root, spec, run_id, label, found[label]) for label in found}
        if place in found:
            # Keep the place together unless only some of its islands have deaggregation.
            alone = [] if cases[place] else [k for k in found if k != place and cases[k]]
            rest = whole[~whole.island.isin(alone)]
            found = {k: found[k] for k in ([place] if len(rest) else []) + alone}
            islands[place] = rest
        for label, names in found.items():
            units[label] = islands[label]
            stored[label] = cases[label]
            models = names if models is None else tuple(m for m in models if m in names)
    if not models:
        raise FileNotFoundError("Finish run_grid for at least one island before exporting the page.")
    stored = {label: _targets(root, spec, run_id, label, models) for label in units if stored[label]}
    return units, stored, models


def _statistics(level, summary):
    """Mean source and both modes in the order used by the page. An open epsilon bin is ±9."""
    mean, pair, triple = summary
    e = triple[2] if np.isfinite(triple[2]) else (9.0 if np.isfinite(triple[11]) else -9.0)
    return [
        level,
        *(mean[0], mean[3], mean[1], mean[4], mean[2], mean[5]),
        *(pair[0], pair[1], pair[6]),
        *(triple[0], triple[1], e, triple[6]),
    ]


SMALLEST, STEP = 5e-6, 0.055  # Smallest share kept for one bin, and the step in its logarithm.


def _quantise(cube):
    """Store each share of the total rate on a logarithmic 8-bit scale."""
    share = cube / cube.sum()
    code = 1 + np.round(np.log(np.maximum(share, SMALLEST) / SMALLEST) / STEP)
    return np.where(share < SMALLEST, 0, code).astype("u1")


def _bases(models):
    """Position of an earlier model of the same family, or -1. The page adds its bins."""
    return [next((i for i in range(j) if models[i][0] == m[0]), -1) for j, m in enumerate(models)]


def _pack(path, files, sources, bases):
    """Write the panels of one island and target as compressed blocks with an index."""
    handles = [h5py.File(p, "r") for p in files]
    try:
        n = len(handles[0]["site_id"])
        column = {k: i for i, k in enumerate(sources)}
        blocks = []
        for start in range(0, n, PAGE_BLOCK):
            part = slice(start, min(start + PAGE_BLOCK, n))
            stats, shares, cubes = [], [], []
            for f in handles:
                level, summary = f["iml_g"][part], f["summary"][part]
                stats.append([_statistics(a, b) for a, b in zip(level, summary)])
                rate = f["source_rate"][part]
                table = np.zeros((len(level), len(sources)))
                for j, label in enumerate(f["source_labels"].asstr()[:]):
                    table[:, column[tuple(label[:2])]] += rate[:, j]
                shares.append(table / table.sum(axis=1, keepdims=True))
                cubes.append(np.stack([_quantise(c).ravel() for c in f["rates"][part]]))
            # Site, model order for the numbers. Model, cell, site order for the bins, with
            # differences between related models and neighbouring sites to compress well.
            code = np.moveaxis(np.stack(cubes), 1, -1)
            code = np.stack([c - code[b] if b >= 0 else c for c, b in zip(code, bases)])
            raw = (
                np.swapaxes(stats, 0, 1).astype("<f4").tobytes()
                + np.round(65535 * np.swapaxes(shares, 0, 1)).astype("<u2").tobytes()
                + np.diff(code, axis=-1, prepend=np.uint8(0)).tobytes()
            )
            packer = zlib.compressobj(9, zlib.DEFLATED, -15)
            blocks.append(packer.compress(raw) + packer.flush())
    finally:
        for f in handles:
            f.close()
    offsets = np.cumsum([4 * (len(blocks) + 1), *map(len, blocks)]).astype("<u4")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(offsets.tobytes() + b"".join(blocks))


def _shapes(coast, islands):
    """Simplify the outlines for the page, with more detail where deaggregation is shown."""
    from .grid import _read

    polygons, names, _, _ = _read(coast)
    result = []
    for key, polygon in polygons.items():
        marked = names[key][1] in islands or names[key][0] in islands
        shape = polygon.simplify(0.0002 if marked else 0.001)
        ring = [[round(x, 4), round(y, 4)] for x, y in shape.exterior.coords]
        result.append({"d": int(marked), "p": [ring]})
    return result


# Short names of zones 1 to 15, as in Table 3 of the technical report.
ZONE_NAMES = (
    "Volcanic island arc",
    "Northern interface",
    "Southern interface",
    "Northern intraslab",
    "Southern intraslab",
    "Puerto Rico trench",
    "Puerto Rico–Virgin Is.",
    "Puerto Rico slab",
    "Northern transition",
    "Tobago–Trinidad",
    "Paria detached slab",
    "Trinidad faults",
    "Eastern El Pilar",
    "Western El Pilar",
    "Orinoco margin",
)


def _zones(zone_rates):
    """Outlines of the source zones with the parameters in Table 3 of the technical report."""
    table = zone_table(zone_rates=zone_rates).set_index("zone")
    data = json.loads((DATA / "source_zones/source_zones.geojson").read_text(encoding="utf-8"))
    result = []
    for feature in data["features"]:
        zone, shape = feature["properties"]["zone"], feature["geometry"]
        rings = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        row = table.loc[zone]
        result.append(
            {
                "id": f"SZ{zone}",
                "name": ZONE_NAMES[zone - 1],
                "type": row.tectonic_type,
                "set": row.gmpe_set,
                "h": row.hypocentre_depth_km,
                "a": round(row.a_value, 4),
                "b": row.b_value,
                "mmax": [row.mmax_1, row.mmax_2],
                "p": [[[round(x, 3), round(y, 3)] for x, y, *_ in ring[0]] for ring in rings],
            }
        )
    return result


def _earthquakes():
    """The full catalogue as longitude, latitude, depth, magnitude, year, month and day."""
    columns = ["lon", "lat", "dep", "mw", "yr", "mo", "dy"]
    return catalogue()[columns].astype(object).to_numpy().tolist()


PAGE = (
    "lib",  # First, because lib/leaflet.js identifies an earlier page.
    "uhs",
    "map",
    "deagg",
    "sites.bin",
    "coast.json",
    "zones.json",
    "catalogue.json",
    "index.json",
    "index.html",
)


def _install(stage, folder):
    """Copy the page into its folder and remove only the old page files it no longer needs.

    Files are overwritten in place, because a synchronised folder can refuse to be renamed
    or deleted. Returns the size in bytes.
    """
    new = [p.relative_to(stage) for p in stage.rglob("*") if p.is_file()]
    for path in sorted(new, key=lambda p: (PAGE.index(p.parts[0]), p)):
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(stage / path, folder / path)
    for path in [p for name in PAGE for p in (folder / name).rglob("*")]:
        if path.is_file() and path.relative_to(folder) not in new:
            path.unlink()
    size = sum((folder / path).stat().st_size for path in new)
    shutil.rmtree(stage, ignore_errors=True)
    return size


def export_web(output, sites, coast, folder, *, progress=None):
    """Write the static files of the site lookup page from a finished run.

    The folder can be served by GitHub Pages without any server code. The page reads
    only the bytes it needs for a site. It includes every place or island whose spectra are
    complete, and every deaggregation target stored for all of the models. The
    hazard curves stay in the run folder because of their size. An earlier page in the
    folder is replaced. Other files there are left alone.

    Parameters
    ----------
    output : path
        Run folder used by run_grid.
    sites : DataFrame
        The complete site table of that run.
    coast : path
        Coastline shapefile that produced the grid.
    folder : path
        Destination, normally examples/outputs/regional in the repository.
    progress : callable, optional
        Called as progress(filename, step, number of steps).

    Returns
    -------
    dict
        The number of sites, the deaggregation targets of each island and the total size
        in MB. GitHub Pages accepts up to 1 GB.

    Raises
    ------
    FileNotFoundError
        If no island has finished spectra.
    ValueError
        If the folder has files with the names of the page files that belong to something else.

    Examples
    --------
    >>> export_web("results/region", sites, "data/ec_coastlines.shp",  # doctest: +SKIP
    ...            "examples/outputs/regional")

    To view the page locally, run python -m http.server in that folder and open
    http://localhost:8000.
    """
    from .grid import _slug

    root, folder = Path(output), Path(folder)
    if not (folder / "lib/leaflet.js").is_file():
        taken = [name for name in PAGE if (folder / name).exists()]
        if taken:
            raise ValueError(
                f"{folder} already has {', '.join(taken)} from something else. "
                "Move these or choose another folder for the page."
            )
    spec, run_id = _stored(root)
    units, stored, models = _page_units(root, sites, spec, run_id)
    targets = [
        (t, rp)
        for t in spec["periods_s"]
        for rp in spec["return_periods_yr"]
        if any((t, rp) in v for v in stored.values())
    ]
    chosen = pd.concat(units.values())
    steps = 2 + len(models) + sum(map(len, stored.values()))
    done = 0

    def tell(name):
        nonlocal done
        done += 1
        if progress:
            progress(name, done, steps)

    # Build in the run folder, so that an interrupted export leaves the old page alone.
    stage = root / "lookup_page.partial"
    shutil.rmtree(stage, ignore_errors=True)
    shutil.copytree(WEB, stage)
    for name in ("uhs", "map"):
        (stage / name).mkdir()
    lonlat = np.round(chosen[["lon", "lat"]].to_numpy() * 1e5).astype("<i4")
    lonlat.tofile(stage / "sites.bin")
    tell("sites.bin")
    spectra = {}
    for model in models:
        parts = [_spectra(root, sites, k, v, model, run_id, FIELDS[1:]) for k, v in units.items()]
        spectra[model] = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS[1:]}
    pairs = [("rate_uhs",) if m.startswith("A") else ("rate_uhs", "weighted_sa") for m in models]
    layers = [spectra[m][k] for m, keys in zip(models, pairs) for k in keys]
    low, high = np.min([v.min(0) for v in layers], 0), np.max([v.max(0) for v in layers], 0)
    scale = float(high.max()) / 65535
    for model, keys in zip(models, pairs):
        q = spectra[model]
        # One record per site for the spectra, one record per map for the squares.
        q["rate_uhs"].astype("<f4").tofile(stage / f"uhs/{model}.bin")
        if len(keys) > 1:
            both = np.stack([q["weighted_sa"], q["effective_return_period_yr"]], axis=1)
            both.astype("<f4").tofile(stage / f"uhs/{model}_weighted.bin")
        maps = [np.moveaxis(np.round(q[k] / scale), 0, -1) for k in keys]
        np.stack(maps).astype("<u2").tofile(stage / f"map/{model}.bin")
        tell(f"{model} spectra and map")
    sources, places, start, bins = [], [], 0, None
    for label, rows in units.items():
        for target in stored.get(label, ()):
            for model in models:
                with h5py.File(_case_file(root, label, model, target), "r") as f:
                    keys = map(tuple, f["source_labels"].asstr()[:, :2])
                    sources += [k for k in dict.fromkeys(keys) if k not in sources]
                    edges = [f[k][:] for k in ("mag_edges", "distance_edges", "epsilon_edges")]
                    if bins is None:
                        bins = edges
                    widths = [np.diff(v[np.isfinite(v)]) for v in edges]
                    if any(not np.allclose(w, w[0]) for w in widths):
                        raise ValueError("The page needs equal bin widths. Keep the default bins.")
        box = [rows.lon.min(), rows.lat.min(), rows.lon.max(), rows.lat.max()]
        middle = rows.iloc[np.argmin(np.hypot(rows.lon - rows.lon.mean(), rows.lat - rows.lat.mean()))]
        places.append(
            {
                "name": label,
                "start": start,
                "count": len(rows),
                "box": [round(float(v), 3) for v in box],
                "at": [round(float(middle.lon), 3), round(float(middle.lat), 3)],
                "deagg": _slug(label) if label in stored else None,
                "targets": [target_name(*t) for t in stored.get(label, ())],
            }
        )
        start += len(rows)
    bases = _bases(models)
    for label, found in stored.items():
        for target in found:
            files = [_case_file(root, label, m, target) for m in models]
            _pack(stage / "deagg" / _slug(label) / f"{target_name(*target)}.bin", files, sources, bases)
            tell(f"{label} {target_name(*target)}")
    index = {
        "models": models,
        "bases": bases,
        "hybrid": [m for m in models if m.startswith("B")],
        "periods": spec["periods_s"],
        "returns": spec["return_periods_yr"],
        "sites": len(chosen),
        "spacing_m": spec["spacing_m"],
        "block": PAGE_BLOCK,
        "places": places,
        "targets": [{"period": t, "ret": rp, "name": target_name(t, rp)} for t, rp in targets],
        "stats": STATISTICS,
        "map": {"scale": scale, "range": np.stack([low, high], axis=-1).round(4).tolist()},
        "vs30": "Vs30: study reference",
        "note": _note(spec),
        **_look(sources, bins),
    }
    text = json.dumps(index, separators=(",", ":"), default=float)
    (stage / "index.json").write_text(text, encoding="utf8")
    shapes = json.dumps(_shapes(coast, stored), separators=(",", ":"))
    (stage / "coast.json").write_text(shapes, encoding="utf8")
    zones = json.dumps(_zones(spec["zone_rates"]), separators=(",", ":"), ensure_ascii=False)
    (stage / "zones.json").write_text(zones, encoding="utf8")
    events = json.dumps(_earthquakes(), separators=(",", ":"))
    (stage / "catalogue.json").write_text(events, encoding="utf8")
    size = _install(stage, folder) / 1e6
    tell("index.json")
    return {
        "sites": len(chosen),
        "targets": {k: [target_name(*t) for t in v] for k, v in stored.items()},
        "size_mb": size,
    }


def _note(spec):
    rates = "" if spec["zone_rates"] == "published" else " Area rates: class-edge sensitivity."
    return (
        f"Reconstruction of the 2011 Eastern Caribbean Seismic Hazard Model, version {__version__}, "
        f"on a {spec['spacing_m']:g} m grid.{rates} Coastline © OpenStreetMap contributors."
    )


def _look(sources, bins):
    """Colours, source names and bin sizes shared with the summary figure."""
    from matplotlib import colormaps

    from .plotting import SOURCE_NAMES

    ramp = [[round(255 * c) for c in colormaps["plasma"](v)[:3]] for v in np.linspace(0, 1, 17)]
    if bins is None:
        return {"ramp": ramp, "sources": [], "bins": None, "q": None, "colours": []}
    types = {f"SZ{r.zone}": r.tectonic_type for r in zone_table().itertuples()}
    m, r, e = bins
    middle = np.clip((e[:-1] + e[1:]) / 2, -4, 4)
    colours = [[round(255 * c) for c in colormaps["coolwarm"]((v + 4) / 8)[:3]] for v in middle]
    named = [
        {
            "group": SOURCE_NAMES.get(types.get(s, b), types.get(s, b)),
            "name": s,
            "woo": int(b != "Area"),
        }
        for b, s in sources
    ]
    sizes = {"m0": m[0], "dm": m[1] - m[0], "m": len(m) - 1, "dr": r[1] - r[0], "r": len(r) - 1}
    return {
        "ramp": ramp,
        "sources": named,
        "bins": {**sizes, "e": len(e) - 1},
        "q": {"lo": np.log(SMALLEST), "step": STEP},
        "colours": colours,
    }


def _figure(job):
    """Draw the summary figures of a few sites. Runs in a worker process."""
    import matplotlib

    matplotlib.use("Agg")
    from .plotting import summary_plot

    names, files, rows, weighted, folder, target = job
    opened = [h5py.File(p, "r") for p in files]
    written = 0
    try:
        for i, row, place in rows:
            path = folder / f"{row['lat']:.3f}_{row['lon']:.3f}_{target_name(*target)}.png"
            if path.is_file():
                continue
            cases = [read_case(f, i) for f in opened]
            levels = {m: weighted[m][i] for m in names if m in weighted}
            summary_plot(cases, place, weighted=levels, path=path, show=False)
            written += 1
    finally:
        for f in opened:
            f.close()
    return written


def export_figures(output, sites, folder, *, places, targets=None, workers=1, progress=None):
    """Save the summary figure of every site on the chosen islands.

    Each PNG shows all stored models for one site and target. A 450 m grid has thousands
    of sites on an island, and each figure takes about 0.13 MB and a few seconds, so start
    with a small island. Figures already in the folder are kept.

    Parameters
    ----------
    output : path
        Run folder used by run_grid.
    sites : DataFrame
        The complete site table of that run.
    folder : path
        Destination. Each island has its own folder, with files named by latitude,
        longitude and target.
    places : str or sequence of str
        Places or islands to draw.
    targets : sequence of (float, float), optional
        Pairs of period (s) and return period (years). None draws every stored target.
    workers : int
        Number of processes.
    progress : callable, optional
        Called as progress(place, done, count) after each group of sites.

    Returns
    -------
    int
        The number of new figures.

    Examples
    --------
    >>> export_figures("results/region", sites, "results/figures",  # doctest: +SKIP
    ...                places="Carriacou", targets=[(0.2, 2475)], workers=8)
    """
    from .grid import _slug, _units

    root = Path(output)
    spec, run_id = _stored(root)
    jobs = []
    for label, rows in _units(sites, places).items():
        models = _finished(root, sites, {label: rows})
        # An island may be part of a place that was deaggregated as a whole.
        place, whole = rows.place.iloc[0], rows
        home, stored = label, _targets(root, spec, run_id, label, models)
        if place != label and (found := _targets(root, spec, run_id, place, models)):
            home, stored, whole = place, found, sites[sites.place == place]
        wanted = stored if targets is None else [(float(t), float(rp)) for t, rp in targets]
        if not wanted or not set(wanted) <= set(stored):
            raise FileNotFoundError(f"Add the deaggregation of {label} with deaggregate_grid first.")
        levels = {
            m: _spectra(root, sites, home, whole, m, run_id, FIELDS[1:])
            for m in models
            if m.startswith("B")
        }
        folder_here = Path(folder) / _slug(label)
        folder_here.mkdir(parents=True, exist_ok=True)
        at_row = np.flatnonzero(np.isin(whole.site_id, rows.site_id))
        named = [(i, r, place) for i, r in zip(at_row, rows[["lon", "lat"]].to_dict("records"))]
        for t, rp in wanted:
            at = spec["return_periods_yr"].index(rp), spec["periods_s"].index(t)
            pair = {
                m: np.stack([q[k][:, at[0], at[1]] for k in ("weighted_sa", FIELDS[3])], axis=1)
                for m, q in levels.items()
            }
            files = [_case_file(root, home, m, (t, rp)) for m in models]
            for k in range(0, len(named), 24):
                jobs.append((models, files, named[k : k + 24], pair, folder_here, (t, rp)))
    count = 0
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            for i, n in enumerate(pool.map(_figure, jobs)):
                count += n
                if progress:
                    progress(jobs[i][2][0][2], i + 1, len(jobs))
    else:
        for i, job in enumerate(jobs):
            count += _figure(job)
            if progress:
                progress(job[2][0][2], i + 1, len(jobs))
    return count
