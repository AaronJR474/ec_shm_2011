"""Check area recurrence against the independent intercept-shift experiment."""

from pathlib import Path
from shutil import copytree

import h5py
import numpy as np
import pandas as pd
import pytest

from ec_psha_2011 import (
    calculate,
    deaggregate,
    load_curves,
    load_deaggregations,
    load_model,
    models,
    save_deaggregations,
    zone_table,
)
from ec_psha_2011.regional import read_site, run_grid
from ec_psha_2011.regional_export import export_region


def test_class_width_and_default():
    printed = zone_table()
    assert printed.equals(zone_table(zone_rates="published"))
    edge = zone_table(zone_rates="class_edge")
    shift = np.where(printed.zone == 1, 0.125, 0.25)
    np.testing.assert_allclose(edge.a_value, printed.a_value - printed.b_value * shift)
    assert round(printed.rate_per_year.sum(), 1) == 19.9
    assert round(edge.rate_per_year.sum(), 1) == 12.7
    for family in models.MODELS:
        assert load_model(family) == load_model(family, zone_rates="published")
        assert not load_model(family).modified
        assert load_model(family, zone_rates="class_edge").modified
    with pytest.raises(ValueError, match="zone_rates"):
        load_model("A", zone_rates="edge")


def test_changed_csv(tmp_path, monkeypatch):
    initial = load_model("A")
    source = copytree(models.SOURCE, tmp_path / "source")
    path = source / "zone_parameters.csv"
    path.write_text(path.read_text().replace("4.794,", "4.795,"))
    with monkeypatch.context() as m:
        m.setattr(models, "SOURCE", source)
        assert load_model("A").modified and models.zones()[1].a == 4.795
        with pytest.raises(ValueError, match="changed"):
            load_model(initial)
    assert load_model("A") == initial and models.zones()[1].a == 4.794


def test_port_of_spain_edge(tmp_path):
    ref = load_curves(Path(__file__).resolve().parents[1] / "validation/results/B_E.npz")
    q = calculate(
        [(-61.50, 10.65)], "B_E", periods=[0.2], return_periods=[2475], zone_rates="class_edge"
    )
    t = zone_table()
    k = 10 ** (-t.b_value.to_numpy() * np.where(t.zone == 1, 0.125, 0.25))[:, None]
    np.testing.assert_allclose(q.zone_rates[:, 0, 0], ref.zone_rates[:, 6, 4] * k, atol=2e-14)
    np.testing.assert_allclose(
        q.zone_rate_variance[:, 0, 0], ref.zone_rate_variance[:, 6, 4] * k**2, atol=2e-14
    )
    np.testing.assert_allclose(q.annual_rates[1:, 0, 0], ref.annual_rates[1:, 6, 4], atol=2e-14)
    assert q.rate_uhs.item() == pytest.approx(1.7031807573487, rel=1e-10)
    assert q.weighted_sa.item() == pytest.approx(1.42695592897901, rel=1e-10)
    assert q.area_only().rate_uhs.item() == pytest.approx(1.14054216268946, rel=1e-10)
    q.to_hdf5(tmp_path / "haz.h5")
    back = load_curves(tmp_path / "haz.h5")
    assert back.modified and back.spec.recurrence == "class_edge"
    d = deaggregate(back, period=0.2, return_period=2475)
    assert d.total_rate == pytest.approx(1 / 2475, rel=1e-9)
    save_deaggregations([d], tmp_path / "d.h5")
    (loaded,) = load_deaggregations(tmp_path / "d.h5")
    assert loaded.modified and loaded.recurrence == "class_edge"
    np.testing.assert_array_equal(d.rates, loaded.rates)


def test_regional_recurrence(tmp_path):
    row = {"site_id": 0, "objectid": 1, "lon": -61.5, "lat": 10.65, "on_grid": True}
    sites = pd.DataFrame([row | {"island": "Trinidad", "place": "Trinidad and Tobago"}])
    config = {
        "models": ("A",),
        "periods": (0.2,),
        "return_periods": (475,),
        "targets": ((0.2, 475),),
    }
    list(run_grid(sites, tmp_path, zone_rates="class_edge", **config))
    with pytest.raises(ValueError, match="zone_rates"):
        list(run_grid(sites, tmp_path, **config))
    paths = export_region(tmp_path, sites)
    paths += (tmp_path / "deagg").glob("*/*.h5")
    assert len(paths) == 3
    for path in paths:
        with h5py.File(path) as file:
            assert file.attrs["recurrence"] == "class_edge" and file.attrs["modified"]
    point = sites.iloc[0].to_dict()
    result = read_site(tmp_path, point, period=0.2, return_period=475)["A"]
    assert result.modified and result.recurrence == result.deaggregation.recurrence == "class_edge"


def test_xml_override_and_legacy_default(tmp_path):
    path = tmp_path / "model.xml"
    xml = (models.ROOT / "models/model_A.xml").read_text(encoding="utf-8")
    path.write_text(xml.replace('rates="published"', 'rates="class_edge"'), encoding="utf-8")
    assert load_model(path).recurrence == "class_edge"
    assert load_model(path, zone_rates="published") == load_model("A")
    path.write_text(xml.replace(' rates="published"', ""), encoding="utf-8")
    assert load_model(path) == load_model("A")
