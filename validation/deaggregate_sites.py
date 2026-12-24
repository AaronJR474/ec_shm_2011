"""Rebuild the twelve SA(0.2 s) examples and compare with the stored rate grid."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ec_psha_2011 import MODELS, deaggregate, load_curves

BASE = Path(__file__).resolve().parent / "results"
OUT = BASE / "deaggregation"


def analyse(pair):
    """Independently check closure at a node of the hazard intensity grid."""
    name, site = pair
    result = load_curves(BASE / (name.replace("A", "B") + ".npz"))
    if name.startswith("A"):
        result = result.area_only()
    (t,) = np.flatnonzero(result.periods_s == 0.2)
    uhs = result.weighted_sa[site, -1, t]
    k = np.abs(result.iml_g - uhs).argmin()
    deagg = deaggregate(result, site=site, period=0.2, return_period=2475, basis="weighted_sa")
    deagg.save(OUT / f"{name}_site{site}")
    at_node = deaggregate(result, site=site, period=0.2, iml_g=result.iml_g[k], distance="r_epi")
    direct = result.mean_rate[site, t, k]
    np.testing.assert_allclose(at_node.total_rate, direct, rtol=1e-10, atol=0)
    np.testing.assert_allclose(deagg.contributions.rate.sum(), deagg.total_rate, rtol=1e-12)
    solved = deaggregate(result, site=site, period=0.2, return_period=2475, basis="rate")
    np.testing.assert_allclose(solved.total_rate * 2475, 1.0, rtol=1e-10)
    solved.save(OUT / f"{name}_site{site}_rate")
    at_rate = solved.contributions
    rshare = at_rate.groupby("branch").fraction.sum()
    tail = solved.fractions[:, :, solved.epsilon_edges[:-1] >= 3.0].sum()
    f = deagg.contributions
    a = f[f.branch == "Area"].groupby("source").fraction.sum()
    branches = f.groupby("branch").fraction.sum()
    return {
        "model": name,
        "site": site,
        "period": 0.2,
        "return_period": 2475,
        "iml_g": uhs,
        "rate": deagg.total_rate,
        "effective_years": 1 / deagg.total_rate,
        "largest_zone": a.idxmax(),
        "zone_fraction": a.max(),
        "area": branches["Area"],
        "kanno": branches.get("Woo-Kanno", 0.0),
        "zhao": branches.get("Woo-Zhao", 0.0),
        "background": f.loc[f.component == "background", "fraction"].sum(),
        "node_g": result.iml_g[k],
        "curve_rate": direct,
        "bin_sum": at_node.total_rate,
        "closure_error": abs(at_node.total_rate / direct - 1),
        "rate_level_g": solved.iml_g,
        "rate_area": rshare["Area"],
        "rate_kanno": rshare.get("Woo-Kanno", 0.0),
        "rate_zhao": rshare.get("Woo-Zhao", 0.0),
        "rate_above_3sigma": tail,
        "rate_sz1": at_rate.loc[at_rate.source == "SZ1", "fraction"].sum(),
        "rate_error": abs(solved.total_rate * 2475 - 1),
    }


def main(workers):
    pairs = [(name, i) for name in MODELS for i in [0, 3, 6]]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            rows = list(pool.map(analyse, pairs))
    else:
        rows = list(map(analyse, pairs))
    s = pd.DataFrame(rows)
    s.to_csv(BASE / "deaggregation.csv", index=False)
    print(s.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    main(parser.parse_args().workers)
