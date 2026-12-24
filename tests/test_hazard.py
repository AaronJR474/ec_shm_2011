"""Test the public API, including agreement with an independently assembled control run."""

from pathlib import Path

import numpy as np
import pytest

from ec_psha_2011 import MODELS, calculate, load_curves, load_model, zone_table
from ec_psha_2011.area import line_operator, recurrence
from ec_psha_2011.hazard import invert
from ec_psha_2011.models import arc_depths, zones
from ec_psha_2011.woo import background, depth_grid, scenarios

BASE = Path(__file__).resolve().parents[1] / "validation/results"
D = (-61.32, 15.42)
B = (-59.57, 13.12)


def test_inputs():
    assert len(zone_table()) == 15
    assert load_model("AE") == load_model("A_E")
    assert load_model("BE") == load_model("B_E")
    for name in MODELS:
        assert load_model(name).background_seismicity == name.startswith("B")
    h, p = zip(*arc_depths())
    assert len(h) == 46 and p[0] == pytest.approx(2 / 65)
    assert np.dot(h, p) == pytest.approx(19.0830769231)
    for z in zones().values():
        for limit in z.limits:
            m, w = recurrence(z, limit)
            assert np.isclose(w.sum(), 10 ** (z.a - 4.5 * z.b))
            np.testing.assert_allclose(np.diff(m), 0.1)
        assert len(z.branches) == 5 and sum(w for _, w in z.branches) == pytest.approx(1)
    op = line_operator(tuple(m))
    np.testing.assert_allclose(op.sum(axis=1), 1, atol=1e-13)
    row, col = op.nonzero()
    assert (col % 501 <= row % 501).all()


@pytest.mark.parametrize("name", MODELS)
def test_direct_run(name, tmp_path):
    q = calculate([D, B], name, periods=[0.2], return_periods=[2475])
    ref = load_curves(BASE / (name.replace("A", "B") + ".npz"))
    if name.startswith("A"):
        ref = ref.area_only()
    np.testing.assert_allclose(
        q.annual_rates[:, :, 0], ref.annual_rates[:, [0, 3], 4], atol=2e-13, rtol=1e-11
    )
    np.testing.assert_allclose(q.weighted_sa[:, 0, 0], ref.weighted_sa[[0, 3], 3, 4], rtol=1e-11)
    df = q.save(tmp_path / "case")
    back = load_curves(tmp_path / "case.npz")
    np.testing.assert_array_equal(back.weighted_sa, q.weighted_sa)
    assert df.equals(back.spectra())
    if name.startswith("B"):
        assert not np.allclose(df["weighted_sa_g"], df["rate_uhs_g"])
    assert (np.diff(q.mean_rate, axis=-1) <= 1e-12).all()


def test_country_and_masks():
    a = load_curves(BASE / "B_E.npz")
    b = a.select_zones(exclude_zones=[1, 2, 4])
    c = a.select_zones(include_zones=[1, 2, 4])
    assert b.woo_by_depth is a.woo_by_depth
    np.testing.assert_allclose(b.mean_rate + 0.65 * c.area_only().mean_rate, a.mean_rate, atol=1e-14)
    assert a.zone_ids == tuple(range(1, 16))
    q = calculate([D, B], "A_E", periods=[0.0, 0.2], include_zones=[3, 5])
    np.testing.assert_allclose(
        q.mean_rate,
        a.select_zones(include_zones=[3, 5]).area_only().mean_rate[[0, 3]][:, [0, 4]],
        atol=1e-13,
    )
    for bad in [
        {"include_zones": []},
        {"include_zones": [1.5]},
        {"exclude_zones": 16},
        {"include_zones": [2], "exclude_zones": [3]},
    ]:
        with pytest.raises(ValueError):
            a.select_zones(**bad)


def test_subsets_and_background():
    d = np.array([[1.0, 5.0], [4.0, 8.0]])
    h = np.array([12.0, 24.0])
    np.testing.assert_allclose(depth_grid(d, h, 2, "regional"), [12, 16])
    np.testing.assert_allclose(depth_grid(d, h, 2, "nearest"), [12, 12])
    assert not background([4.5, 5.5], 5.5)
    for name in ("B", "B_E"):
        bg = [
            (b, j, m, row.sum())
            for b, j, flag, _, m, _, _, row in scenarios(B, load_model(name))
            if flag
        ]
        for b in (0, 1):
            for j in (0, 1):
                levels = sorted({m for bb, jj, m, r in bg if (bb, jj) == (b, j) and r > 0})
                assert len(levels) == 2 and levels[1] - levels[0] == pytest.approx(0.25)


def test_bad_inputs_and_unreachable_target():
    for bad in (
        {"periods": [4]},
        {"levels": [1, 1]},
        {"return_periods": -1},
        {"model": "C"},
        {"workers": 0},
        {"periods": [0.0, 0.0]},
    ):
        with pytest.raises(ValueError):
            calculate(D, **bad)
    for bad in ([], [1, np.nan], [181, 10], [10, 91]):
        with pytest.raises(ValueError):
            calculate(bad)
    assert np.isnan(invert(np.array([[0.1, 0.01, 0.0]]), np.array([1.0, 2.0, 3.0]), [1000])).all()
    with pytest.warns(UserWarning, match="cutoff"):
        q = calculate(D, "A", periods=0, include_zones=[14], levels=[1.0, 2.0])
    assert q.mean_rate.max() == 0 and np.isnan(q.weighted_sa).all()


def test_rate_variance():
    q = load_curves(BASE / "B.npz")
    diff = q.annual_rates[1] - q.annual_rates[2]
    np.testing.assert_allclose(
        q.propagated_rate_variance, 0.65**2 * q.area_rate_variance + 0.15 * 0.20 * diff**2
    )
    a = q.select_zones(include_zones=1).area_only()
    np.testing.assert_array_equal(a.propagated_rate_variance, q.zone_rate_variance[0])
    assert a.woo_rate_variance.max() == 0
