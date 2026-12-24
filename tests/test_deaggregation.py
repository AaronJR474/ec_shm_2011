"""Test bin integration, source masks and hybrid intensity conventions."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, truncnorm

from ec_psha_2011 import calculate, deaggregate, load_curves
from ec_psha_2011.deaggregation import epsilon_mass

BASE = Path(__file__).resolve().parents[1] / "validation/results"


@pytest.mark.parametrize("truncated", [True, False])
def test_residual_integral(truncated):
    edges = np.array([-np.inf, -4.0, -2.1, 0.0, 0.7, 2.4, 4.0, np.inf])
    z = np.array([-5.0, -1.5, 0.0, 0.8, 3.0, 4.5])
    dist = truncnorm(-3.0, 3.0) if truncated else norm
    p = epsilon_mass(z, edges, truncated)
    np.testing.assert_allclose(p.sum(1), dist.sf(z), atol=1e-15)
    ref = np.maximum(0, dist.sf(np.maximum(edges[:-1], z[:, None])) - dist.sf(edges[1:]))
    np.testing.assert_allclose(p, ref, atol=1e-15)


@pytest.mark.parametrize("name", ["B", "B_E"])
def test_custom_bins_mask_and_mass(name, tmp_path):
    q = load_curves(BASE / (name + ".npz"))
    restricted = q.select_zones(include_zones=[1, 4])
    x = q.iml_g[48]
    d = deaggregate(
        restricted,
        period=0.2,
        iml_g=x,
        mag_edges=[5, 6, 7],
        distance_edges=[20, 80, 110],
        epsilon_edges=[-0.5, 0, 0.5],
        distance="r_epi",
    )
    assert d.total_rate == pytest.approx(restricted.mean_rate[0, 4, 48], rel=1e-11)
    assert d.fractions.sum() == pytest.approx(1.0)
    assert d.rates.min() >= 0
    assert d.rates.shape == (4, 4, 4)
    assert d.mag_edges[-1] == 8.5 and d.distance_edges[-1] == 600
    assert d.epsilon_edges[0] == -np.inf and d.epsilon_edges[-1] == np.inf
    c = d.contributions
    assert set(c.loc[c.branch == "Area", "source"]) == {"SZ1", "SZ4"}
    assert c.query('component=="background"').rate.sum() > 0
    for branch, expected in zip(
        ["Area", "Woo-Kanno", "Woo-Zhao"], restricted.annual_rates[:, 0, 4, 48] * q.weights
    ):
        assert c.loc[c.branch == branch, "rate"].sum() == pytest.approx(expected, rel=1e-10)
    other = deaggregate(restricted, period=0.2, iml_g=x, distance="r_hyp")
    assert other.total_rate == pytest.approx(d.total_rate, rel=1e-11)
    other.save(tmp_path / "bins")
    np.testing.assert_allclose(np.load(tmp_path / "bins.npz")["rates"], other.rates)
    assert pd.read_csv(tmp_path / "bins.csv").fraction.sum() == pytest.approx(1)


def test_direct_solution_and_fixed_threshold():
    q = load_curves(BASE / "B.npz")
    args = {"site": 6, "period": 0.2, "return_period": 2475}
    u = deaggregate(q, basis="weighted_sa", **args)
    d = deaggregate(q, basis="rate", **args)
    assert d.total_rate * 2475 == pytest.approx(1.0, abs=1e-10)
    assert d.iml_g > u.iml_g and u.total_rate > d.total_rate
    check = calculate(q.coords[6], "B", periods=0.2, levels=[d.iml_g, 2.1])
    assert check.mean_rate[0, 0, 0] == pytest.approx(d.total_rate, rel=1e-10)
    fixed = deaggregate(q.select_zones(exclude_zones=11), site=6, period=0.2, iml_g=u.iml_g)
    share = u.contributions.query("source=='SZ11'").rate.sum()
    assert u.total_rate - fixed.total_rate == pytest.approx(share, rel=1e-10)


def test_invalid_inputs():
    q = load_curves(BASE / "B.npz")
    for args in [
        {},
        {"iml_g": 0.1, "return_period": 95},
        {"return_period": 500, "basis": "weighted_sa"},
        {"iml_g": 0.0},
        {"iml_g": 0.5, "site": -1},
        {"iml_g": 1, "distance": "rrup"},
        {"iml_g": 0.5, "mag_edges": [6, 5]},
        {"iml_g": 0.1, "period": 6},
    ]:
        with pytest.raises(ValueError):
            deaggregate(q, **args)


def test_distance_bins_recover_the_same_magnitude_epsilon_marginal():
    """Changing distance metric must move cells without changing the residual distribution."""
    q = load_curves(BASE / "B_E.npz").area_only().select_zones(include_zones=[1])
    e = deaggregate(q, period=0.2, iml_g=0.9, distance="r_epi")
    h = deaggregate(q, period=0.2, iml_g=0.9, distance="r_hyp")
    np.testing.assert_allclose(e.rates.sum(1), h.rates.sum(1), atol=1e-15)
    assert np.abs(e.rates - h.rates).sum() > 1e-5
