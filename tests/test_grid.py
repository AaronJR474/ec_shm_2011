"""Coastline topology, island names, grid geometry and HDF5 round trips."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyproj import Geod
from shapely import contains_xy, prepare

from ec_psha_2011.grid import INVERSE, land_grid, outlines, read_grid, save_grid, select_sites

DATA = Path(__file__).resolve().parents[1] / "data"
COAST = DATA / "ec_coastlines.shp"
GRID = DATA / "ec_shm_2011_grid_150m.h5"


@pytest.fixture(scope="module")
def grid():
    return land_grid(COAST, 450, fill_small=False)


def test_150m_archive_and_land():
    """Regenerate the distributed grid and check every point, including extra sites."""
    sites, islands = land_grid(COAST)
    saved, table = read_grid(GRID)
    pd.testing.assert_frame_equal(sites, saved, rtol=1e-12, atol=1e-10)
    pd.testing.assert_frame_equal(islands, table, rtol=1e-10, atol=1e-8)
    assert sites.attrs == saved.attrs
    polys, outside, zero = outlines(COAST)
    assert (len(polys), len(outside), len(zero)) == (232, 0, 0)
    assert (len(sites), sites.on_grid.sum()) == (507889, 507869)
    assert not sites.duplicated(["x_m", "y_m"]).any()
    assert sites.site_id.is_unique and set(sites.objectid) == set(polys)
    for row in islands.itertuples():
        block = sites.iloc[row.first_site : row.first_site + row.sites]
        assert block.objectid.eq(row.objectid).all() and block.place.eq(row.place).all()
        polygon = polys[row.objectid]
        prepare(polygon)
        assert contains_xy(polygon, block.lon.to_numpy(), block.lat.to_numpy()).all()
        assert block.on_grid.all() or (len(block) == 1 and row.regular == 0)
    regular = sites[sites.on_grid]
    pos = regular[["x_m", "y_m"]].to_numpy() / 150 - 0.5
    np.testing.assert_allclose(pos, np.rint(pos), rtol=0, atol=1e-8)
    # Sample projected steps on the ellipsoid, including the easternmost sites.
    geod = Geod(ellps="WGS84")
    sample = regular.iloc[::500]
    for dx, dy in [(150, 0), (0, 150)]:
        lon, lat = INVERSE.transform(sample.x_m + dx, sample.y_m + dy)
        lengths = geod.inv(sample.lon, sample.lat, lon, lat)[2]
        np.testing.assert_allclose(lengths, 150, rtol=0, atol=0.11)


def test_coastline_position():
    """Compare vertices with OpenStreetMap, read through the Overpass API in December 2026."""
    polygons, _, _ = outlines(COAST)
    table = land_grid(COAST, 1000)[1].set_index("island")
    for island, vertex in {
        "Petite Martinique": (-61.3946744, 12.5196579),
        "Petit St Vincent": (-61.3805666, 12.5325655),
        "Palm Island": (-61.3959012, 12.5829780),
        "Canouan": (-61.3417918, 12.6923250),
    }.items():
        ring = np.array(polygons[table.objectid[island]].exterior.coords)
        assert np.abs(ring - vertex).max(axis=1).min() < 1e-9, island


def test_places_and_names(grid):
    sites, islands = grid
    assert len(sites) == 56432 and (islands.sites > 0).sum() == 113
    counts = islands.groupby("place").sites.sum()
    assert len(counts) == 16 and not (islands.place == "").any()
    assert counts["Trinidad and Tobago"] == 25350 and counts["Grenada"] == 1747
    grenada = select_sites(sites, "grenada")
    assert {"Grenada", "Carriacou", "Petite Martinique"} <= set(grenada.island)
    assert "Petit St Vincent" not in set(grenada.island)
    for name, place in {
        "St. Vincent & the Grenadines": "St Vincent and the Grenadines",
        "Saint Barthelemy": "St Barthélemy",
        "Sint Maarten": "Saint Martin",
    }.items():
        assert set(select_sites(sites, name).place) == {place}
    tobago = select_sites(sites, "Tobago")
    assert (
        len(tobago)
        == counts["Trinidad and Tobago"]
        - len(select_sites(sites, "Trinidad"))
        - (~select_sites(sites, "Trinidad and Tobago").island.isin(["Trinidad", "Tobago"])).sum()
    )
    both = select_sites(sites, ["Carriacou", "Grenada"])
    pd.testing.assert_frame_equal(both, grenada)
    assert select_sites(sites) is sites
    with pytest.raises(ValueError, match="Choose a place"):
        select_sites(sites, "Atlantis")


def test_grid_options(tmp_path):
    s, t = land_grid(COAST, 1000, fill_small=False)
    assert s.on_grid.all() and t.sites.sum() == len(s)
    assert (t.sites == 0).any() and (t.loc[t.sites == 0, "first_site"] == -1).all()
    reread, summary = read_grid(save_grid(tmp_path / "land.h5", s, t))
    pd.testing.assert_frame_equal(reread, s)
    pd.testing.assert_frame_equal(summary, t)
    with pytest.raises(ValueError):
        save_grid(tmp_path / "land.h5", s.iloc[::-1], t)
    assert len(read_grid(tmp_path / "land.h5")[0]) == len(s)
    for bad in (0, -10, True, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            land_grid(COAST, bad)
