"""Checks on the direct solver, the adopted screen, site terms, XML and HDF5."""

import shutil

import numpy as np
import pandas as pd
import pytest
from openquake.hazardlib.imt import SA

from ec_psha_2011 import (
    DEFAULT_PERIODS,
    STUDY_PERIODS,
    calculate,
    deaggregate,
    load_curves,
    load_deaggregations,
    load_model,
    save_deaggregations,
    storage,
)
from ec_psha_2011.ground_motion import instance, motion, zhao_site
from ec_psha_2011.models import ROOT, catalogue, zones
from ec_psha_2011.woo import EDGES, YEARS, node_rates

POS = (-61.5, 10.65)
DOM = (-61.32, 15.42)


def test_model_data_identity(tmp_path, monkeypatch):
    """Saved files stay readable beside unrelated files and with Windows line endings."""
    before = storage._inputs()
    copy = tmp_path / "data"
    shutil.copytree(storage.DATA, copy)
    (copy / "source_zones/notes.txt").write_text("unrelated")
    table = copy / "source_zones/zone_parameters.csv"
    text = table.read_bytes().replace(b"\r\n", b"\n")
    table.write_bytes(text.replace(b"\n", b"\r\n"))
    monkeypatch.setattr(storage, "DATA", copy)
    assert storage._inputs() == before
    table.write_bytes(text + b" ")
    assert storage._inputs() != before


def test_site_corrections():
    q = load_model("A_E")

    def predict(name, v=None):
        return motion(name, [0.075, 0.2], np.array([6.0]), np.array([40.0]), 15.0, -90.0, q, v)

    for name in {g for z in zones().values() for g, w in z.branches}:
        mu, s = predict(name, 360.0)
        assert np.isfinite(mu).all() and np.isfinite(s).all() and (s > 0).all()
    name = "Kanno2006Shallow"
    c = instance(name).COEFFS_SITE[SA(0.2)]
    assert (predict(name, 360)[0] - predict(name)[0])[1, 0] == pytest.approx(
        np.log(10) * (c["p"] * np.log10(360) + c["q"])
    )
    assert [zhao_site(x) for x in (None, 200, 300, 600, 1100, 1101)] == [
        "C1",
        "C4",
        "C3",
        "C2",
        "C1",
        "CH",
    ]
    name = "ZhaoEtAl2006Asc"
    c = instance(name).COEFFS_ASC[SA(0.2)]
    assert (predict(name, 360)[0] - predict(name)[0])[1, 0] == pytest.approx(c["C2"] - c["C1"])
    name = "BooreAtkinson2008"
    np.testing.assert_allclose(predict(name, 760)[0], predict(name)[0], atol=1e-12)
    assert predict(name)[1][0, 0] == pytest.approx(0.606)
    assert DEFAULT_PERIODS == (0, 0.075, *STUDY_PERIODS[1:]) and len(DEFAULT_PERIODS) == 23


def test_completeness_applies_to_event_rates_only():
    df = catalogue()
    start = 2010 - YEARS[np.clip(np.searchsorted(EDGES, df.mw, side="right") - 1, 0, 7)]
    assert (df.yr < start).sum() == 33
    assert load_model("B_E").screen_events and not load_model("B").screen_events
    ev = df.assign(x=df.lon * 100, y=df.lat * 110)
    d = np.array([np.hypot(ev.x + 6100, ev.y - 1400)])

    def totals(screen):
        rows = list(node_rates(ev, d, True, screen))
        return [sum(w.sum() for _, w, b in rows if b == f) for f in [False, True]]

    all_events = totals(False)
    screened = totals(True)
    assert 0 < screened[0] < all_events[0]
    assert screened[1] == all_events[1] > 0


def test_config(tmp_path, monkeypatch):
    src = (ROOT / "models/model_B_E.xml").read_text(encoding="utf-8")
    copy = tmp_path / "test.xml"
    copy.write_text(
        src.replace("regional", "split").replace('screen_events="true"', 'screen_events="false"'),
        encoding="utf-8",
    )
    m = load_model(copy)
    assert m.empty_node_depth == "split" and not m.screen_events
    assert m.modified and not load_model("B_E").modified
    # A local edit of the installed XML must also be flagged.
    from ec_psha_2011 import models

    (tmp_path / "models").mkdir()
    (tmp_path / "models/model_B_E.xml").write_text(copy.read_text())
    with monkeypatch.context() as patch:
        patch.setattr(models, "ROOT", tmp_path)
        assert load_model("B_E").modified

    for part, value in [
        ("0.65", "0.7"),
        ("regional", "unknown"),
        ("screen_events", "typo"),
        ("1 2 3", "1 1 3"),
    ]:
        copy.write_text(src.replace(part, value), encoding="utf-8")
        with pytest.raises(ValueError):
            load_model(copy)


def test_mixed_sites_and_storage(tmp_path):
    df = pd.DataFrame([(*POS, None), (*POS, 360.0)], columns=["lon", "lat", "vs30"])
    options = {
        "model": "A",
        "include_zones": [11],
        "periods": [0.075, 0.2],
        "return_periods": [475],
        "levels": [0.002, 0.3, 4],
    }
    q = calculate(df, **options)
    assert q.vs30 == (None, 360.0) and not np.allclose(q.mean_rate[0], q.mean_rate[1])
    one = calculate(POS, vs30="rock", **options)
    np.testing.assert_allclose(one.mean_rate[0], q.mean_rate[0])
    assert np.isfinite(q.rate_uhs).all()
    assert np.max(np.abs(q.with_solver("interpolate").uhs - q.uhs)) > 0.001
    np.testing.assert_array_equal(q.uhs, q.rate_uhs)
    saved = load_curves(q.to_hdf5(tmp_path / "a.h5"))
    assert saved.spec == q.spec and saved.vs30 == q.vs30 and saved.zone_ids == (11,)
    np.testing.assert_array_equal(q.rate_uhs, saved.rate_uhs)
    rows = [deaggregate(saved, site=i, period=0.075, return_period=475) for i in (0, 1)]
    f = save_deaggregations(iter(rows), tmp_path / "deaggregation.h5")
    reread = list(load_deaggregations(f))
    for i, d in enumerate(reread):
        assert d.basis == "rate" and d.vs30 == q.vs30[i]
        np.testing.assert_array_equal(rows[i].rates, d.rates)
        assert d.total_rate * 475 == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(ValueError):
        save_deaggregations([], f)
    assert len(list(load_deaggregations(f))) == 2


def test_numeric_hybrid_consistency_and_mask(tmp_path):
    q = calculate(
        [(*DOM, 375.0)], "B_E", periods=[0.075], return_periods=[475], levels=[0.002, 0.2, 0.8, 4.0]
    )
    f = load_curves(q.to_hdf5(tmp_path / "hybrid.h5"))
    d = deaggregate(f, period=0.075, return_period=475)
    assert d.total_rate * 475 == pytest.approx(1.0, rel=1e-9)
    fixed = deaggregate(f, period=0.075, iml_g=0.8)
    assert fixed.total_rate == pytest.approx(q.mean_rate[0, 0, 2], rel=1e-10)
    reduced = f.select_zones(exclude_zones=[1])
    b = deaggregate(reduced, period=0.075, iml_g=0.8)
    lost = fixed.contributions.query("source=='SZ1'").rate.sum()
    assert fixed.total_rate - b.total_rate == pytest.approx(lost, rel=1e-10)
    np.testing.assert_array_equal(f.woo_by_depth, reduced.woo_by_depth)
    assert f.area_only().uhs[0, 0, 0] == f.branch_uhs[0, 0, 0, 0]


@pytest.mark.parametrize("vs", [0, -400, False, np.nan, np.inf, "unknown", [360.0, 450.0]])
def test_bad_vs30(vs):
    with pytest.raises(ValueError):
        calculate(DOM, vs30=vs)
