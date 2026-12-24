"""Compare the shared-table solver with calculate."""

import numpy as np
import pytest

from ec_psha_2011 import calculate
from ec_psha_2011.models import MODELS
from ec_psha_2011.regional_tables import Region

PERIODS, RETURNS = (0.0, 0.2, 1.0), (95.0, 475.0, 2475.0)
SITES = np.array([(-61.32, 15.42), (-61.50, 10.65), (-63.42, 18.60)])  # The last site is on Sombrero.


def compare(new, ref):
    """Compare rates down to 1e-7 per year and every spectral ordinate."""
    use = ref.mean_rate > 1e-7
    np.testing.assert_allclose(new.mean_rate[use], ref.mean_rate[use], rtol=2e-7)
    for key in ("weighted_sa", "rate_uhs", "effective_return_period_yr"):
        np.testing.assert_allclose(getattr(new, key), getattr(ref, key), rtol=3e-5, err_msg=key)
    assert (new.model, new.modified, new.spec.recurrence) == (
        ref.model,
        ref.modified,
        ref.spec.recurrence,
    )


def test_tables_match_direct_solver():
    region = Region(MODELS, PERIODS, RETURNS, threads=2)
    results = region.solve(SITES)
    for name in ("B", "B_E"):
        q = calculate(SITES, name, periods=PERIODS, return_periods=RETURNS)
        compare(results[name], q)
        area = results[q.spec.area_name]
        # Area curves follow the same quadrature and agree to rounding.
        np.testing.assert_allclose(area.mean_rate, q.area_only().mean_rate, rtol=1e-12, atol=1e-18)
        compare(area, q.area_only())
        np.testing.assert_array_equal(area.weighted_sa, area.rate_uhs)


def test_class_edge_and_single_hybrid():
    region = Region(("B_E",), (0.2,), (475, 2475), zone_rates="class_edge")
    q = calculate(SITES[1], "B_E", periods=[0.2], return_periods=[475, 2475], zone_rates="class_edge")
    result = region.solve(SITES[1:2])["B_E"]
    compare(result, q)
    assert result.modified
    with pytest.raises(ValueError, match="periods"):
        Region(("A",), (0.05,), (475,))
    with pytest.raises(ArithmeticError, match="intensity range"):
        Region(("A",), (3.0,), (2,)).solve(SITES)
