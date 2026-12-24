"""Check the eight HDF5 exports from the unmodified three-site notebook example."""

from pathlib import Path

import numpy as np

from ec_psha_2011 import MODELS, load_curves, load_deaggregations

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE.parent / "examples" / "outputs"
RESULTS = HERE / "results"


def indices(all_values, selected):
    """Locate each requested period or return period in the reference grid."""
    return [list(all_values).index(x) for x in selected]


def verify(name):
    """Check both spectra, all mean curves and each raw deaggregation cell."""
    q = load_curves(EXAMPLES / f"hazard_{name}.h5")
    ref = load_curves(RESULTS / (name.replace("A", "B") + ".npz"))
    if name.startswith("A"):
        ref = ref.area_only()
    sites = [0, 3, 6]
    np.testing.assert_array_equal(q.coords, ref.coords[sites])
    np.testing.assert_array_equal(q.iml_g, ref.iml_g)
    np.testing.assert_array_equal(q.periods_s, [0, 0.2, 1.0])
    np.testing.assert_array_equal(q.return_periods_yr, [475, 2475])
    ts = indices(ref.periods_s, q.periods_s)
    rp = indices(ref.return_periods_yr, q.return_periods_yr)
    np.testing.assert_allclose(q.mean_rate, ref.mean_rate[sites][:, ts], atol=2e-14, rtol=1e-10)
    for key in ["weighted_sa", "rate_uhs", "effective_return_period_yr"]:
        other = getattr(ref, key)[np.ix_(sites, rp, ts)]
        np.testing.assert_allclose(getattr(q, key), other, rtol=1e-9)
    rows = load_deaggregations(EXAMPLES / f"deaggregation_{name}.h5")
    for i, (row, site) in enumerate(zip(rows, sites, strict=True)):
        assert row.site == i and row.basis == "rate" and row.model == name
        path = RESULTS / "deaggregation" / f"{name}_site{site}_rate.npz"
        with np.load(path, allow_pickle=False) as cube:
            for key in ("mag_edges", "distance_edges", "epsilon_edges"):
                np.testing.assert_array_equal(getattr(row, key), cube[key])
            np.testing.assert_allclose(row.moments, cube["moments"], rtol=1e-9)
            np.testing.assert_allclose(row.iml_g, cube["iml_g"], rtol=1e-9)
            np.testing.assert_allclose(row.rates, cube["rates"], atol=1e-17, rtol=1e-10)
    print(name, "curves, both spectra and all three rate cubes agree")


if __name__ == "__main__":
    for model in MODELS:
        verify(model)
