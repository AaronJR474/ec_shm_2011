"""Exported HDF5 files, the files of the lookup page and the saved figures."""

import json
import zlib
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import pytest

from ec_psha_2011.grid import land_grid, outlines, select_sites
from ec_psha_2011.regional import nearest_site, read_site, run_grid
from ec_psha_2011.regional_export import STATISTICS, export_figures, export_region, export_web

matplotlib.use("Agg")
COAST = Path(__file__).resolve().parents[1] / "data/ec_coastlines.shp"
MODELS = ("A", "A_E", "B_E")
SPECTRA = {"periods": (0.0, 0.2), "return_periods": (475, 2475)}
TARGET = (0.2, 2475)


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    """Two islands with spectra, one of them with deaggregation."""
    folder = tmp_path_factory.mktemp("run")
    sites, _ = land_grid(COAST, 6000, fill_small=False)
    bins = {"mag_edges": np.linspace(4.5, 8.5, 21), "distance_edges": np.arange(0, 601, 20)}
    bins["epsilon_edges"] = np.r_[-np.inf, np.linspace(-4, 4, 17), np.inf]
    list(
        run_grid(
            sites,
            folder,
            places=["Montserrat", "St Eustatius"],
            deagg_places="Montserrat",
            targets=[TARGET],
            models=MODELS,
            bins=bins,
            **SPECTRA,
        )
    )
    return sites, folder


def test_export_region(run):
    sites, folder = run
    with pytest.raises(FileNotFoundError, match="Finish run_grid"):
        export_region(folder, sites)
    point = nearest_site(sites, outlines(COAST)[0], -62.19, 16.74)
    before = read_site(folder, point)
    seen = []
    places = ["Montserrat", "St Eustatius"]
    paths = export_region(folder, sites, places=places, progress=lambda name, n: seen.append(n))
    assert len(paths) == 12 and sum(seen) == 6 * len(select_sites(sites, places))
    stamp = paths[0].stat().st_mtime_ns
    assert export_region(folder, sites, places=places) == paths
    assert paths[0].stat().st_mtime_ns == stamp
    rows = select_sites(sites, "Montserrat")
    for model in MODELS:
        with h5py.File(folder / f"UHS/UHS_{model}_montserrat.h5") as u:
            assert u["weighted_sa"].shape == (len(rows), 2, 2) and "mean_rate" not in u
            assert (u["weighted_sa"].id == u["rate_uhs"].id) == (model != "B_E")
            np.testing.assert_array_equal(u["site_id"][:], rows.site_id)
        with h5py.File(folder / f"haz_curves/haz_curves_{model}_montserrat.h5") as h:
            assert h["mean_rate"].shape == (len(rows), 2, 68) and "rate_uhs" not in h
    # The exported files alone are enough for a lookup.
    (folder / "batches").rename(folder / "moved")
    try:
        after = read_site(folder, point)
    finally:
        (folder / "moved").rename(folder / "batches")
    for model, q in after.items():
        for key in ("mean_rate", "weighted_sa", "rate_uhs", "effective_return_period_yr"):
            np.testing.assert_array_equal(getattr(q, key), getattr(before[model], key))


def test_web_files(run, tmp_path):
    """Decode the files as the page does and compare them with the stored results."""
    sites, folder = run
    web = tmp_path / "regional"
    web.mkdir()
    # Files of something else stay, and the page never overwrites them.
    (web / "sample/UHS").mkdir(parents=True)
    (web / "sample/UHS/UHS_A.h5").write_text("kept")
    (web / "uhs").mkdir()
    with pytest.raises(ValueError, match="already has uhs"):
        export_web(folder, sites, COAST, web)
    (web / "uhs").rename(web / "other")
    export_web(folder, sites, COAST, web)
    # A second export replaces the first page and drops what it no longer needs.
    (web / "deagg/old.bin").write_text("old page")
    (web / "index.json").write_text("old page")
    result = export_web(folder, sites, COAST, web)
    assert not (web / "deagg/old.bin").exists() and not (folder / "lookup_page.partial").exists()
    assert (web / "sample/UHS/UHS_A.h5").read_text() == "kept" and (web / "other").is_dir()
    assert result["targets"] == {"Montserrat": ["SA0.2s_2475yr"]} and not (web / "old.txt").exists()
    assert (web / "index.html").is_file() and (web / "lib/leaflet.js").is_file()
    index = json.loads((web / "index.json").read_text(encoding="utf8"))
    assert tuple(index["models"]) == MODELS and index["hybrid"] == ["B_E"]
    n, nr, np_ = index["sites"], len(index["returns"]), len(index["periods"])
    lonlat = np.fromfile(web / "sites.bin", "<i4").reshape(-1, 2) / 1e5
    chosen = select_sites(sites, ["Montserrat", "St Eustatius"])
    np.testing.assert_allclose(lonlat, chosen[["lon", "lat"]], atol=6e-6)
    assert result["sites"] == n == len(chosen)
    shapes = outlines(COAST)[0]
    place = index["places"][0]
    assert place["name"] == "Montserrat" and place["start"] == 0
    row = place["count"] - 1
    point = nearest_site(sites, shapes, *chosen[["lon", "lat"]].iloc[row])
    view = read_site(folder, point, period=TARGET[0], return_period=TARGET[1])
    for model in MODELS:
        q = view[model]
        uhs = np.fromfile(web / f"uhs/{model}.bin", "<f4").reshape(n, nr, np_)
        np.testing.assert_allclose(uhs[row], q.rate_uhs[0], rtol=1e-6)
        layers = np.fromfile(web / f"map/{model}.bin", "<u2").reshape(-1, nr, np_, n)
        assert len(layers) == (2 if model == "B_E" else 1)
        close = {"rtol": 0, "atol": index["map"]["scale"]}
        np.testing.assert_allclose(layers[0, ..., row] * index["map"]["scale"], q.rate_uhs[0], **close)
    both = np.fromfile(web / "uhs/B_E_weighted.bin", "<f4").reshape(n, 2, nr, np_)
    np.testing.assert_allclose(both[row, 0], view["B_E"].weighted_sa[0], rtol=1e-6)
    np.testing.assert_allclose(both[row, 1], view["B_E"].effective_return_period_yr[0], rtol=1e-6)

    raw = (web / "deagg/montserrat/SA0.2s_2475yr.bin").read_bytes()
    block, size = divmod(row, index["block"])[0], index["block"]
    offsets = np.frombuffer(raw[: 4 * (-(-place["count"] // size) + 1)], "<u4")
    data = zlib.decompress(raw[offsets[block] : offsets[block + 1]], -15)
    count = min(size, place["count"] - block * size)
    shape = count, len(MODELS), len(STATISTICS)
    stats = np.frombuffer(data, "<f4", np.prod(shape)).reshape(shape)
    start = stats.nbytes
    shape = count, len(MODELS), len(index["sources"])
    shares = np.frombuffer(data, "<u2", np.prod(shape), start).reshape(shape)
    codes = np.frombuffer(data, "u1", offset=start + shares.nbytes)
    codes = np.cumsum(codes.reshape(len(MODELS), -1, count), axis=-1, dtype="u1")
    for i, base in enumerate(index["bases"]):
        if base >= 0:
            codes[i] += codes[base]
    for i, model in enumerate(MODELS):
        d = view[model].deaggregation
        summary = d.summary().set_index("statistic")
        values = dict(zip(STATISTICS, stats[row - block * size, i]))
        assert values["iml"] == pytest.approx(d.iml_g) and values["m"] == pytest.approx(
            summary.mw["mean_source"]
        )
        assert values["c2"] == pytest.approx(summary.contribution["mode_mag_dist"])
        assert shares[row - block * size, i].sum() / 65535 == pytest.approx(1, abs=2e-4)
        code = codes[i, :, row - block * size].astype(float)
        share = np.where(code > 0, np.exp(index["q"]["lo"] + (code - 1) * index["q"]["step"]), 0)
        columns = share.reshape(d.rates.shape).sum(axis=-1)
        np.testing.assert_allclose(columns, d.fractions.sum(axis=-1), rtol=0.03, atol=3e-5)
    zones = json.loads((web / "zones.json").read_text(encoding="utf8"))
    assert len(zones) == 15 and zones[0]["id"] == "SZ1"
    slab = zones[10]
    assert [slab[k] for k in ("id", "set", "h", "a", "b", "mmax")] == [
        "SZ11",
        "S",
        99.5,
        3.643,
        0.783,
        [7.8, 8.3],
    ]
    events = json.loads((web / "catalogue.json").read_text(encoding="utf8"))
    assert len(events) == 1204 and events[0] == [-64.1, 10.7, 10.0, 8.0, 1530, 9, 1]


def test_summary_figures(run, tmp_path):
    sites, folder = run
    n = len(select_sites(sites, "Montserrat"))
    assert export_figures(folder, sites, tmp_path, places="Montserrat", targets=[TARGET]) == n
    assert len(list((tmp_path / "montserrat").glob("*_SA0.2s_2475yr.png"))) == n
    assert export_figures(folder, sites, tmp_path, places="Montserrat") == 0
    with pytest.raises(FileNotFoundError, match="deaggregate_grid"):
        export_figures(folder, sites, tmp_path, places="St Eustatius")


def test_single_island(run, tmp_path):
    """An island calculated alone or inside its place has its own entry and figures."""
    sites, _ = run
    options = {"models": ("A",), "targets": [TARGET], **SPECTRA}
    folder, web = tmp_path / "run", tmp_path / "web"
    kitts, nevis = (sites[sites.island == name] for name in ("St Kitts", "Nevis"))

    def entries():
        export_web(folder, sites, COAST, web)
        index = json.loads((web / "index.json").read_text(encoding="utf8"))
        lonlat = np.fromfile(web / "sites.bin", "<i4").reshape(-1, 2) / 1e5
        return [(p["name"], p["count"], p["deagg"]) for p in index["places"]], lonlat

    list(run_grid(sites, folder, places="Nevis", **options))
    found, _ = entries()
    assert found == [("Nevis", len(nevis), "nevis")]
    # The rest of the place has spectra alone.
    list(run_grid(sites, folder, places="St Kitts and Nevis", deagg_places="Nevis", **options))
    found, lonlat = entries()
    assert found == [("St Kitts and Nevis", len(kitts), None), ("Nevis", len(nevis), "nevis")]
    np.testing.assert_allclose(lonlat[-len(nevis) :], nevis[["lon", "lat"]], atol=6e-6)
    assert export_figures(folder, sites, tmp_path / "a", places="Nevis") == len(nevis)

    list(run_grid(sites, folder, places="St Kitts and Nevis", **options))
    found, _ = entries()
    assert found == [("St Kitts and Nevis", len(kitts) + len(nevis), "st-kitts-and-nevis")]
    assert export_figures(folder, sites, tmp_path / "b", places="Nevis") == len(nevis)
    first, second = (sorted((tmp_path / k / "nevis").iterdir()) for k in "ab")
    for one, two in zip(first, second, strict=True):
        assert one.name == two.name and one.read_bytes() == two.read_bytes()
