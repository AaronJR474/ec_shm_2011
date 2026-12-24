"""Deaggregation of several models, periods and return periods at one site in a single pass.

The bins, truncation and source geometry are those of deaggregate. Two steps make the
regional run faster. Each scenario is added to the one epsilon bin that holds its
threshold, and a running sum supplies the bins above it. An area model and its hybrid
share the same ground motions. Files hold one model and one target for a whole island.
"""

from functools import lru_cache
from math import erfc, exp, pi, sqrt

import h5py
import numpy as np
import pandas as pd
from numba import njit
from scipy.sparse import csr_matrix
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from . import summary as stats
from .deaggregation import Deaggregation, _edges, _index
from .integrate import NORM, TAIL
from .models import load_model
from .solve import scenarios

SCHEMA = "ec-shm-regional-deaggregation/3"
LABELS = ("branch", "source", "gmm", "component")
CLOSURE = 1e-4  # Allowance for the tabulated target level, as a fraction of the target rate.
EDGES = ("mag_edges", "distance_edges", "epsilon_edges")


def bin_edges(bins=None):
    """Complete a set of bin edges.

    Parameters
    ----------
    bins : dict, optional
        Any of mag_edges, distance_edges (km) and epsilon_edges, as in deaggregate.

    Returns
    -------
    tuple of ndarray
        Magnitude, distance and epsilon edges, including the open epsilon tails. The
        defaults are 0.1 in Mw, 5 km and 0.25 in epsilon.
    """
    bins = bins or {}
    return (
        _edges(bins.get("mag_edges"), np.linspace(4.5, 8.5, 41), 4.5, 8.5),
        _edges(bins.get("distance_edges"), np.arange(0.0, 601.0, 5.0), 0.0, 600.0),
        _edges(bins.get("epsilon_edges"), np.linspace(-4.0, 4.0, 33), -np.inf, np.inf),
    )


@njit(cache=True)
def _accumulate(mu, sigma, ip, log_x, ptr, rows, values, moments, edges, q, truncated, part, full, raw):
    """Add every scenario to the epsilon bin holding its threshold and flag the bins above.

    part receives the probability inside that bin. full receives the scenario rate, to be
    summed over the lower bins afterwards. raw holds the six conditional moments.
    """
    top = exp(-4.5) / sqrt(2 * pi)
    last = len(edges) - 2
    for k in range(len(ip)):
        for n in range(len(ptr) - 1):
            z = (log_x[k] - mu[ip[k], n]) / sigma[ip[k], n]
            if truncated and z >= 3.0:
                continue
            tail = 0.5 * erfc(z / sqrt(2.0))
            b = 0
            while b < last and z >= edges[b + 1]:
                b += 1
            inside = min(tail, q[b]) - min(tail, q[b + 1])
            a = max(z, -3.0) if truncated else z
            density = exp(-0.5 * a * a) / sqrt(2 * pi)
            if truncated:
                p = 0.5 * erfc(a / sqrt(2.0)) - TAIL
                first, second = density - top, p + a * density - 3 * top
            else:
                p, first, second = tail, density, tail + a * density
            for c in range(4):
                raw[k, c] += moments[c + 1, n] * p
            raw[k, 4] += moments[0, n] * first
            raw[k, 5] += moments[0, n] * second
            for i in range(ptr[n], ptr[n + 1]):
                part[k, rows[i], b] += values[i] * inside
                full[k, rows[i], b] += values[i]


def _branches(spec, site, zone_ids, periods, ip, log_x, edges, distance, wanted):
    """Return cube, source rates and raw moments for the wanted branches before weighting."""
    from .ground_motion import motion

    m, r, e = edges
    cells, nr, ne, nt = (len(m) - 1) * (len(r) - 1), len(r) - 1, len(e) - 1, len(ip)
    work = {}
    for j, label, mag, epi, depth, rake, annual, op in scenarios(
        spec, site, zone_ids, None, centres=True
    ):
        if j not in wanted:
            continue
        d = np.broadcast_to(epi if distance == "r_epi" else np.hypot(epi, depth), mag.shape)
        cell = _index(mag, m) * nr + _index(d, r)
        powers = [annual, annual * mag, annual * mag**2, annual * d, annual * d**2]
        if op is None:
            ptr, rows, values = np.arange(len(mag) + 1), cell, np.asarray(annual, dtype=float)
            moments = np.stack(powers)
        else:
            # (group @ operator) @ mass keeps the distance bins tied to the source centres
            # and epsilon tied to the rupture distance. Use only nodes with a positive rate.
            group = csr_matrix((annual, (cell, np.arange(len(cell)))), shape=(cells, len(cell)))
            linear = (group @ op).tocsc()
            active = np.flatnonzero(np.diff(linear.indptr))
            ptr, rows, values = np.r_[0, linear.indptr[active + 1]], linear.indices, linear.data
            moments = np.stack([op.T @ w for w in powers])[:, active]
            mag, epi = mag[active], epi[active]
        shape = (len(periods), len(mag))
        mu, sigma = (
            np.ascontiguousarray(np.broadcast_to(v, shape))
            for v in motion(label[2], periods, mag, epi, depth, rake, spec, None)
        )
        area = j == 0
        limits = np.clip(e, -3.0, 3.0) if area else e
        if (j, label) not in work:
            work[j, label] = (np.zeros((nt, cells, ne)), np.zeros((nt, cells, ne)), np.zeros((nt, 6)))
        _accumulate(
            mu,
            sigma,
            ip,
            log_x,
            ptr.astype(np.int64),
            rows.astype(np.int64),
            values,
            moments,
            e,
            ndtr(-limits),
            area,
            *work[j, label],
        )
    result = {}
    for (j, label), (part, full, raw) in work.items():
        limits = np.clip(e, -3.0, 3.0) if j == 0 else e
        width = -np.diff(ndtr(-limits))
        part[:, :, 1:] += np.cumsum(full, axis=2)[:, :, :-1] * width[1:]
        if j == 0:
            part /= NORM
            raw /= NORM
        cube, sources, total = result.setdefault(j, [np.zeros((nt, cells, ne)), {}, np.zeros((nt, 6))])
        cube += part
        total += raw
        sources[label] = part.sum(axis=(1, 2))
    return result


@lru_cache
def _specs(models, zone_rates):
    return {name: load_model(name, zone_rates=zone_rates) for name in models}


def site_cubes(site, targets, levels, models, *, bins=None, zone_rates=None):
    """Deaggregate every model and target at one site under the study convention.

    Parameters
    ----------
    site : sequence of float
        Longitude and latitude in WGS84 degrees.
    targets : sequence of (period, return period)
        Oscillator period in seconds (0 for PGA) and return period in years.
    levels : dict
        For each model, the mean-rate acceleration in g at every target.
    models : sequence of str
        Any of A, A_E, B and B_E.
    bins : dict, optional
        Bin edges and the distance measure, as in deaggregate.
    zone_rates : str, optional
        "published" or "class_edge".

    Returns
    -------
    dict
        For each model: the annual rates (target, Mw, distance, epsilon), the rate of
        every source and ground-motion model, and the six raw moments per target.
    """
    specs = _specs(tuple(models), zone_rates)
    edges = bin_edges(bins)
    distance = (bins or {}).get("distance", "r_hyp")
    periods, ip = np.unique([float(t) for t, _ in targets], return_inverse=True)
    returns = np.array([float(rp) for _, rp in targets])
    nt, xy = len(targets), np.asarray(site, dtype=float)
    pieces = {name: [] for name in specs}
    # Models with the same area settings differ only in their target levels.
    shared = {}
    for name, spec in specs.items():
        key = spec.zone_ids, spec.sz1, spec.kanno_coefficients, spec.recurrence
        shared.setdefault(key, []).append(name)
    with threadpool_limits(limits=1, user_api="blas"):
        for names in shared.values():
            log_x = np.log(np.concatenate([levels[name] for name in names]))
            found = _branches(
                specs[names[0]],
                xy,
                specs[names[0]].zone_ids,
                periods,
                np.tile(ip, len(names)),
                log_x,
                edges,
                distance,
                {0},
            )
            for i, name in enumerate(names):
                part = slice(i * nt, (i + 1) * nt)
                for cube, sources, raw in found.values():
                    pieces[name].append(
                        (0, cube[part], {k: v[part] for k, v in sources.items()}, raw[part])
                    )
        for name, spec in specs.items():
            if spec.hybrid:
                log_x = np.log(np.asarray(levels[name], dtype=float))
                found = _branches(spec, xy, (), periods, ip, log_x, edges, distance, {1, 2})
                pieces[name] += [(j, *found[j]) for j in sorted(found)]
    shape = tuple(len(v) - 1 for v in edges)
    result = {}
    for name, spec in specs.items():
        weights = spec.weights if spec.hybrid else (1.0,)
        cube = sum(weights[j] * c for j, c, _, _ in pieces[name]).reshape(nt, *shape)
        raw = sum(weights[j] * m for j, _, _, m in pieces[name])
        sources = {k: weights[j] * v for j, _, table, _ in pieces[name] for k, v in table.items()}
        total = cube.sum(axis=(1, 2, 3))
        if (
            not np.isfinite(cube).all()
            or cube.min() < 0
            or not np.allclose(total * returns, 1.0, rtol=0, atol=CLOSURE)
            or not np.allclose(sum(sources.values()), total, rtol=1e-10, atol=0)
        ):
            raise ArithmeticError(f"{name} does not recover the target rates at {xy}.")
        result[name] = cube, sources, raw
    return result


def read_case(f, row):
    """Load one site from an open regional deaggregation file as a Deaggregation."""
    if f.attrs.get("schema") != SCHEMA:
        raise ValueError("Expected a regional deaggregation file from this release.")
    rates = f["rates"][row]
    total = float(rates.sum())
    source = f["source_rate"][row]
    frame = pd.DataFrame(f["source_labels"].asstr()[:], columns=LABELS)
    frame["rate"] = source
    frame["fraction"] = source / total
    frame = frame[frame.rate > 0].reset_index(drop=True)
    period, rp = float(f.attrs["period_s"]), float(f.attrs["return_period_yr"])
    if (
        not np.isfinite(rates).all()
        or rates.min() < 0
        or abs(total * rp - 1.0) > CLOSURE
        or not np.isclose(source.sum(), total, rtol=1e-10, atol=0)
    ):
        raise ValueError("Inconsistent deaggregation cube, return period or source totals.")
    return Deaggregation(
        model=f.attrs["model"],
        site=int(f["site_id"][row]),
        lon=float(f["coords"][row, 0]),
        lat=float(f["coords"][row, 1]),
        zone_ids=tuple(map(int, f["zone_ids"][:])),
        period=period,
        basis="rate",
        return_period=rp,
        iml_g=float(f["iml_g"][row]),
        distance=f.attrs["distance"],
        **{key: f[key][:] for key in EDGES},
        rates=rates,
        contributions=frame,
        moments=f["moments"][row],
        modified=bool(f.attrs["modified"]),
        recurrence=f.attrs["recurrence"],
    )


def _identify(group, sites):
    for key in ("site_id", "objectid"):
        group[key] = sites[key].to_numpy()
    group["coords"] = sites[["lon", "lat"]].to_numpy()
    group["coords"].attrs["columns"] = "longitude,latitude (WGS84 degrees)"


def _label_order(label):
    """Area zones in numerical order, then the two Woo branches."""
    branch, source, *rest = label
    return branch != "Area", branch, int(source[2:]) if branch == "Area" else 0, source, *rest


def write_cases(group, attrs, sites, edges, zone_ids, cases):
    """Write one model and target for a block of sites into an HDF5 group.

    cases holds (level, cube, {source label: rate}, moments) for every row of sites. Rates
    stay in float64 with lossless compression, one chunk per site.
    """
    shape = tuple(len(v) - 1 for v in edges)
    options = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
    labels = sorted({k for _, _, table, _ in cases for k in table}, key=_label_order)
    group.attrs.update(kind="regional_deaggregation", schema=SCHEMA, basis="rate", **attrs)
    group.attrs["units"] = "g, s, yr, km, annual rates in 1/yr"
    for key, data in zip(EDGES, edges):
        group[key] = data
    group["zone_ids"] = np.asarray(zone_ids)
    group["source_labels"] = np.array(labels, dtype=h5py.string_dtype())
    group["source_labels"].attrs["columns"] = ",".join(LABELS)
    group["iml_g"] = np.array([level for level, *_ in cases])
    _identify(group, sites)
    rates = group.create_dataset(
        "rates", (len(sites), *shape), dtype="f8", chunks=(1, *shape), **options
    )
    rates.attrs["axes"] = "site,magnitude,distance,epsilon"
    for i, (_, cube, _, _) in enumerate(cases):
        rates[i] = cube
    group["source_rate"] = np.array([[row.get(k, 0.0) for k in labels] for _, _, row, _ in cases])
    group["source_rate"].attrs["axes"] = "site,source_label"
    group["moments"] = np.array([raw for *_, raw in cases])
    group["moments"].attrs["columns"] = stats.MOMENTS
    group["summary"] = np.array([stats.statistics(c, edges, raw) for _, c, _, raw in cases])
    stats.describe(group["summary"])


def join_cases(path, blocks, name, sites):
    """Combine one model and target from the finished block files of an island."""
    from .storage import _writer

    n = len(sites)
    with h5py.File(blocks[0], "r") as file, _writer(path, "regional_deaggregation") as f:
        first = file[name]
        f.attrs.update(first.attrs)
        for key in (*EDGES, "zone_ids"):
            first.copy(key, f)
        labels = set()
        for block in blocks:
            with h5py.File(block, "r") as src:
                labels.update(map(tuple, src[name]["source_labels"].asstr()[:]))
        labels = sorted(labels, key=_label_order)
        column = {k: i for i, k in enumerate(labels)}
        f["source_labels"] = np.array(labels, dtype=h5py.string_dtype())
        f["source_labels"].attrs["columns"] = ",".join(LABELS)
        _identify(f, sites)
        ids = f["site_id"][:]
        old = first["rates"]
        options = {"compression": "gzip", "compression_opts": 4, "shuffle": True}
        rates = f.create_dataset("rates", (n, *old.shape[1:]), dtype="f8", chunks=old.chunks, **options)
        rates.attrs["axes"] = old.attrs["axes"]
        level, moments = np.empty(n), np.empty((n, 6))
        summary = np.empty((n, *first["summary"].shape[1:]))
        table = np.zeros((n, len(labels)))
        start = 0
        for block in blocks:
            with h5py.File(block, "r") as file:
                src = file[name]
                stop = start + len(src["site_id"])
                if not np.array_equal(src["site_id"][:], ids[start:stop]):
                    raise ValueError(f"Unexpected sites in {block}.")
                level[start:stop] = src["iml_g"][:]
                moments[start:stop] = src["moments"][:]
                summary[start:stop] = src["summary"][:]
                cols = [column[tuple(k)] for k in src["source_labels"].asstr()[:]]
                table[np.ix_(range(start, stop), cols)] = src["source_rate"][:]
                # Each compressed chunk is one site, so it can be moved without decoding it.
                for i in range(stop - start):
                    mask, chunk = src["rates"].id.read_direct_chunk((i, 0, 0, 0))
                    rates.id.write_direct_chunk((start + i, 0, 0, 0), chunk, mask)
                start = stop
        if start != n:
            raise ValueError(f"{path.name} is missing sites.")
        f["iml_g"], f["moments"], f["summary"] = level, moments, summary
        f["moments"].attrs["columns"] = stats.MOMENTS
        stats.describe(f["summary"])
        f.create_dataset("source_rate", data=table, compression="gzip", shuffle=True)
        f["source_rate"].attrs["axes"] = "site,source_label"
        f.attrs["complete"] = True
