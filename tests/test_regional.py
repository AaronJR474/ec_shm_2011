"""Regional runs: every way of reusing a folder, and agreement with single-site calculations."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from ec_psha_2011 import MODELS, calculate, deaggregate, load_deaggregations, regional
from ec_psha_2011.grid import land_grid, outlines
from ec_psha_2011.regional import deaggregate_grid, nearest_site, read_site, run_grid

COAST = Path(__file__).resolve().parents[1] / "data/ec_coastlines.shp"
SPECTRA = {"periods": (0.0, 0.2), "return_periods": (475, 2475)}
BINS = {
    "mag_edges": np.linspace(4.5, 8.5, 21),
    "distance_edges": np.arange(0, 601, 20),
    "epsilon_edges": np.r_[-np.inf, np.linspace(-4, 4, 17), np.inf],
}


@pytest.fixture(scope="module")
def grid():
    """A coarse grid with a handful of sites on each of the smaller islands."""
    sites, islands = land_grid(COAST, 6000, fill_small=False)
    return sites, islands, outlines(COAST)[0]


def tally(parts):
    """Count sites by stage, place and status."""
    count = {}
    for p in parts:
        key = p["stage"], p["place"], p["status"]
        count[key] = count.get(key, 0) + p["n_sites"]
    return count


def test_lookup(grid):
    sites, islands, shapes = grid
    match = nearest_site(sites, shapes, -59.57, 13.12)
    assert match["place"] == match["island"] == "Barbados" and 0 < match["offset_m"] < 4300
    hit = nearest_site(sites, shapes, match["lon"], match["lat"])
    assert hit["site_id"] == match["site_id"] and hit["offset_m"] == 0
    with pytest.raises(ValueError, match="outside"):
        nearest_site(sites, shapes, -63, 14)
    tiny = shapes[islands.loc[islands.sites == 0, "objectid"].iloc[0]].representative_point()
    with pytest.raises(ValueError, match="no grid centre"):
        nearest_site(sites, shapes, tiny.x, tiny.y)


def test_reuse(tmp_path, grid):
    """Add islands, targets and models to one folder, and stop on a change of settings."""
    sites, _, shapes = grid
    n = sites.groupby("place").size()
    first = tally(run_grid(sites, tmp_path, places="Montserrat", models=("A",), **SPECTRA))
    assert first == {("hazard", "Montserrat", "calculated"): n["Montserrat"]}
    # Another island is added and the first one is kept.
    both = tally(
        run_grid(sites, tmp_path, places=["Montserrat", "St Eustatius"], models=("A",), **SPECTRA)
    )
    assert both == {
        ("hazard", "Montserrat", "on disk"): n["Montserrat"],
        ("hazard", "St Eustatius", "calculated"): n["St Eustatius"],
    }
    # Deaggregation reads the stored spectra, on islands that differ from places.
    options = {"models": ("A",), "bins": BINS, **SPECTRA}
    steps = run_grid(
        sites,
        tmp_path,
        places="Montserrat",
        deagg_places=["St Eustatius"],
        targets=[(0.2, 2475)],
        **options,
    )
    assert tally(steps) == {
        ("hazard", "Montserrat", "on disk"): n["Montserrat"],
        ("hazard", "St Eustatius", "on disk"): n["St Eustatius"],
        ("deaggregation", "St Eustatius", "calculated"): n["St Eustatius"],
    }
    path = tmp_path / "deagg/st-eustatius/deagg_A_SA0.2s_2475yr.h5"
    before = path.stat().st_mtime_ns
    # A second target through the explicit call adds one file and leaves the first alone.
    more = tally(
        deaggregate_grid(
            sites,
            tmp_path,
            [(0.2, 2475), (0.0, 475)],
            places="St Eustatius",
            models=("A",),
            bins=BINS,
        )
    )
    assert more["deaggregation", "St Eustatius", "calculated"] == n["St Eustatius"]
    assert path.stat().st_mtime_ns == before
    assert len(list(path.parent.iterdir())) == 2
    again = tally(
        deaggregate_grid(sites, tmp_path, [(0.0, 475)], places="St Eustatius", models=("A",), bins=BINS)
    )
    assert {k[2] for k in again} == {"on disk"}
    # A new model is calculated beside the stored one.
    model = tally(run_grid(sites, tmp_path, places="St Eustatius", models=("A", "A_E"), **SPECTRA))
    assert model == {("hazard", "St Eustatius", "calculated"): n["St Eustatius"]}
    # An empty island is calculated before it is deaggregated.
    empty = tally(
        deaggregate_grid(sites, tmp_path, [(0.2, 475)], places="Saba", models=("A",), bins=BINS)
    )
    assert ("hazard", "Saba", "calculated") in empty and (
        "deaggregation",
        "Saba",
        "calculated",
    ) in empty

    for change, name in [
        ({"return_periods": (475,)}, "return_periods_yr"),
        ({"zone_rates": "class_edge"}, "zone_rates"),
    ]:
        with pytest.raises(ValueError, match=name):
            next(run_grid(sites, tmp_path, places="Saba", models=("A",), **(SPECTRA | change)))
    other = land_grid(COAST, 5000, fill_small=False)[0]
    with pytest.raises(ValueError, match="spacing_m"):
        next(run_grid(other, tmp_path, places="Saba", models=("A",), **SPECTRA))
    with pytest.raises(ValueError, match="epsilon_edges"):
        next(run_grid(sites, tmp_path, places="Saba", targets=[(0.2, 475)], models=("A",), **SPECTRA))

    point = nearest_site(sites, shapes, -62.19, 16.74)
    with pytest.raises(FileNotFoundError, match="not deaggregated"):
        read_site(tmp_path, point, period=0.2)
    with pytest.raises(FileNotFoundError, match="not calculated"):
        read_site(tmp_path, nearest_site(sites, shapes, -59.57, 13.12))
    with h5py.File(path, "r+") as f:
        f["site_id"][0] = -5
    with pytest.raises(ValueError, match="Inconsistent"):
        list(
            deaggregate_grid(
                sites, tmp_path, [(0.2, 2475)], places="St Eustatius", models=("A",), bins=BINS
            )
        )


def test_other_numpy(tmp_path, grid, monkeypatch):
    """Another NumPy version may change the last digit of a level. The results stay valid."""
    sites = grid[0]
    options = {"places": "Saba", "models": ("A",), **SPECTRA}
    list(run_grid(sites, tmp_path, **options))
    levels = regional.LEVELS
    monkeypatch.setattr(regional, "LEVELS", np.nextafter(levels, 1))
    assert {p["status"] for p in run_grid(sites, tmp_path, **options)} == {"on disk"}
    monkeypatch.setattr(regional, "LEVELS", levels * 1.001)
    with pytest.raises(ValueError, match="iml_g"):
        list(run_grid(sites, tmp_path, **options))


def test_island_and_place(tmp_path, grid):
    """An island uses its finished place, and a place does not depend on a finished island."""
    sites, _, _ = grid
    options = {"models": ("A",), **SPECTRA}
    n = (sites.island == "Nevis").sum()
    assert tally(run_grid(sites, tmp_path, places="Nevis", **options)) == {
        ("hazard", "Nevis", "calculated"): n
    }
    list(run_grid(sites, tmp_path, places="St Kitts and Nevis", **options))
    again = tally(run_grid(sites, tmp_path, places="Nevis", **options))
    assert again == {("hazard", "Nevis", "on disk"): n}


def test_restart_after_interruption(tmp_path, grid, monkeypatch):
    """Finished blocks survive an interruption and are combined into the same file."""
    from ec_psha_2011 import regional

    monkeypatch.setattr(regional, "BLOCK", 2)
    sites, _, _ = grid
    options = {
        "places": "Montserrat",
        "models": ("A",),
        "targets": [(0.2, 475)],
        "bins": BINS,
        **SPECTRA,
    }
    whole = list(run_grid(sites, tmp_path / "whole", **options))
    run = run_grid(sites, tmp_path / "part", **options)
    for part in run:
        if part["stage"] == "deaggregation":
            break
    run.close()
    parts = tmp_path / "part/deagg/montserrat/parts"
    assert len(list(parts.glob("*.h5"))) == 1
    status = [p["status"] for p in run_grid(sites, tmp_path / "part", **options)]
    assert status.count("on disk") == 2 and len(status) == len(whole)
    assert not parts.exists()
    name = "deagg/montserrat/deagg_A_SA0.2s_475yr.h5"
    with h5py.File(tmp_path / "whole" / name) as a, h5py.File(tmp_path / "part" / name) as b:
        for key in a:
            np.testing.assert_array_equal(a[key][:], b[key][:])


def test_against_single_site(tmp_path, grid):
    """Compare every model, bin, source and statistic with calculate and deaggregate."""
    sites, _, shapes = grid
    targets = [(0.2, 2475), (0.0, 475)]
    bins = BINS | {"distance": "r_epi"}
    list(run_grid(sites, tmp_path, places="Saba", targets=targets, bins=bins, workers=2, **SPECTRA))
    point = nearest_site(sites, shapes, *sites.loc[sites.place == "Saba", ["lon", "lat"]].iloc[0])
    xy = point["lon"], point["lat"]
    for period, rp in targets:
        view = read_site(tmp_path, point, period=period, return_period=rp)
        assert tuple(view) == MODELS
        for model, q in view.items():
            single = calculate(xy, model, **SPECTRA)
            np.testing.assert_allclose(q.rate_uhs, single.rate_uhs, rtol=3e-5)
            np.testing.assert_allclose(
                q.effective_return_period_yr, single.effective_return_period_yr, rtol=3e-5
            )
            d = q.deaggregation
            assert d.total_rate * rp == pytest.approx(1, abs=1e-4) and d.distance == "r_epi"
            ref = deaggregate(single, period=period, iml_g=d.iml_g, **bins)
            np.testing.assert_allclose(d.rates, ref.rates, rtol=1e-9, atol=1e-15 * ref.total_rate)
            np.testing.assert_allclose(d.moments, ref.moments, rtol=1e-10)
            a = d.source_contributions().set_index(["branch", "source"]).rate
            b = ref.source_contributions().set_index(["branch", "source"]).rate
            np.testing.assert_allclose(a, b[b > 0].reindex(a.index), rtol=1e-9)
    cases = list(load_deaggregations(tmp_path / "deagg/saba/deagg_B_E_PGA_475yr.h5"))
    assert len(cases) == (sites.place == "Saba").sum() and cases[0].period == 0


def test_invalid_options(tmp_path, grid):
    sites = grid[0]
    for data, options in [
        (sites.iloc[1:], {}),
        (sites.assign(vs30=300), {}),
        (sites.drop(columns="place"), {}),
        (sites, {"models": "C"}),
        (sites, {"workers": 0}),
        (sites, {"targets": [(1.0, 475)]}),
        (sites, {"targets": [(0.2, 475)], "bins": {"mag_edges": [5, 4]}}),
        (sites, {"targets": [(0.2, 475)], "bins": {"distance": "horizontal"}}),
        (sites, {"places": "Atlantis"}),
        (sites, {"places": []}),
    ]:
        with pytest.raises(ValueError):
            next(run_grid(data, tmp_path, **(SPECTRA | options)))
