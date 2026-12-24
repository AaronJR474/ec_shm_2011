"""Independent numerical and archive checks for version 0.6."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from ec_psha_2011 import deaggregate, load_curves, load_deaggregations, save_deaggregations
from ec_psha_2011.summary import moments, statistics

BASE = Path(__file__).resolve().parents[1] / "validation/results"


@pytest.mark.parametrize("trunc", [True, False])
@pytest.mark.parametrize("threshold", [-4.0, -0.5, 1.1, 3.0, 4.5])
def test_conditional_moments(trunc, threshold):
    raw = moments(
        np.array([threshold]), trunc, np.array([2.0]), np.array([6.0]), np.array([80.0]), None
    )
    a, b = (np.clip(threshold, -3, 3), 3) if trunc else (threshold, np.inf)
    norm = ndtr(3) - ndtr(-3) if trunc else 1
    p, u, v = [
        quad(
            lambda z, k=k: 2 * z**k * np.exp(-z * z / 2) / np.sqrt(2 * np.pi) / norm, a, b, epsabs=5e-14
        )[0]
        for k in range(3)
    ]
    np.testing.assert_allclose(raw, [6 * p, 36 * p, 80 * p, 6400 * p, u, v], atol=1e-12, rtol=1e-10)


def test_open_modal_cell():
    edges = [np.array([4, 6]), np.array([0, 10]), np.array([-np.inf, 4, np.inf])]
    rows = statistics(np.array([[[1.0, 3.0]]]), edges, None)
    assert rows[1, 6] == 1 and rows[2, 6] == 0.75 and np.isnan(rows[2, 2])
    assert rows[2, -2] == 4 and np.isposinf(rows[2, -1])


def test_port_summary_invariance(tmp_path):
    q = load_curves(BASE / "B_E.npz")
    with pytest.raises(AttributeError, match="weighted_sa"):
        _ = q.uhs
    assert not q.modified and q.select_zones(exclude_zones=[1]).modified
    assert not q.area_only().modified
    i = 6
    d = deaggregate(q, site=i, period=0.2, return_period=2475)
    c = deaggregate(
        q,
        site=i,
        period=0.2,
        iml_g=d.iml_g,
        mag_edges=[4.5, 6, 8.5],
        distance_edges=[0, 50, 120, 600],
        epsilon_edges=[-3, 0, 2, 3],
    )
    np.testing.assert_allclose(d.moments, c.moments, rtol=1.0e-12)
    np.testing.assert_allclose(
        d.summary().iloc[0, :4].to_numpy()[1:].astype(float),
        [6.368333526, 76.38699623, 2.45151669],
        rtol=1.0e-8,
    )
    f = d.source_contributions()
    assert np.isclose(f.fraction.sum(), 1)
    assert f[f.branch != "Area"].tectonic_type.isna().all()
    w = deaggregate(q, site=i, period=0.2, return_period=2475, basis="weighted_sa")
    assert q.effective_return_period_yr[i, 3, 4] == pytest.approx(1 / w.total_rate, rel=2.0e-10)
    assert q.effective_return_period_yr[i, 3, 4] == pytest.approx(1714.607249, rel=1.0e-8)
    assert d.total_rate * 2475 == pytest.approx(1.0)
    path = save_deaggregations([d, c, w], tmp_path / "d.h5")
    for original, copy in zip((d, c, w), load_deaggregations(path), strict=True):
        pd.testing.assert_frame_equal(original.summary(), copy.summary())
    with h5py.File(path) as f:
        assert f["case_0000000/summary"].shape == (3, 13)


def test_epistemic_variance():
    q = load_curves(BASE / "B.npz")
    j = 48
    args = {"site": 6, "period": 0.2, "iml_g": q.iml_g[j], "samples": 8000, "seed": 45}
    f = q.fractiles(**args)
    assert f.rate.is_monotonic_increasing
    assert f.mean_rate[0] == pytest.approx(q.mean_rate[6, 4, j], rel=1.0e-10)
    assert f.total_rate_variance[0] == pytest.approx(q.total_rate_variance[6, 4, j], rel=1.0e-10)
    pd.testing.assert_frame_equal(f, q.fractiles(**args))
    np.testing.assert_allclose(q.area_only().total_rate_variance, q.area_rate_variance)
    assert np.all(q.total_rate_variance + 1.0e-15 >= q.propagated_rate_variance)
