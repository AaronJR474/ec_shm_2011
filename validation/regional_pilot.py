"""Compare the regional calculation with separate single-site runs at three grid centres.

Run python -m validation.regional_pilot from the repository root. The three sites are the
450 m grid centres nearest the report locations in Dominica, Barbados and Port of Spain. Each
of the four models has twelve deaggregation targets, giving 144 cases.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from ec_psha_2011 import MODELS, calculate, deaggregate
from ec_psha_2011.grid import land_grid, outlines
from ec_psha_2011.regional import nearest_site
from ec_psha_2011.regional_deagg import site_cubes
from ec_psha_2011.regional_tables import Region

ROOT = Path(__file__).resolve().parents[1]
LOCATIONS = {
    "Dominica": (-61.32, 15.42),
    "Barbados": (-59.57, 13.12),
    "Port of Spain": (-61.50, 10.65),
}
PERIODS, RETURNS = (0.0, 0.2, 1.0), (95.0, 475.0, 975.0, 2475.0)
TARGETS = [(t, rp) for t in PERIODS for rp in RETURNS]
BINS = {
    "distance": "r_hyp",
    "mag_edges": np.linspace(4.5, 8.5, 21),
    "distance_edges": np.arange(0.0, 601.0, 20.0),
    "epsilon_edges": np.r_[-np.inf, np.linspace(-4.0, 4.0, 17), np.inf],
}


def main():
    """Write one row per site, model and target with the regional result and the differences."""
    coast = ROOT / "data/ec_coastlines.shp"
    sites, _ = land_grid(coast, 450, fill_small=False)
    polygons, _, _ = outlines(coast)
    points = {k: nearest_site(sites, polygons, *xy) for k, xy in LOCATIONS.items()}
    coords = np.array([(p["lon"], p["lat"]) for p in points.values()])
    spectra = Region(MODELS, PERIODS, RETURNS, threads=2).solve(coords)
    rows = []
    for i, (name, point) in enumerate(points.items()):
        at = [(i, RETURNS.index(rp), PERIODS.index(t)) for t, rp in TARGETS]
        levels = {m: np.array([spectra[m].rate_uhs[k] for k in at]) for m in MODELS}
        found = site_cubes(coords[i], TARGETS, levels, MODELS, bins=BINS)
        for model in MODELS:
            single = calculate(coords[i], model, periods=PERIODS, return_periods=RETURNS)
            cubes, _, raw = found[model]
            for j, (t, rp) in enumerate(TARGETS):
                d = deaggregate(single, period=t, return_period=rp, **BINS)
                total = cubes[j].sum()
                rows.append(
                    {
                        "location": name,
                        "site_id": point["site_id"],
                        "lon": point["lon"],
                        "lat": point["lat"],
                        "offset_m": point["offset_m"],
                        "model": model,
                        "period_s": t,
                        "return_period_yr": rp,
                        "sa_g": levels[model][j],
                        "single_site_sa_g": d.iml_g,
                        "total_rate": total,
                        "rate_closure": abs(total * rp - 1),
                        "largest_bin_difference": np.abs(cubes[j] - d.rates).max() / total,
                        "mean_mw": raw[j, 0] / total,
                        "mean_distance_km": raw[j, 2] / total,
                        "mean_epsilon": raw[j, 4] / total,
                    }
                )
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "validation/results/regional_pilot.csv", index=False, float_format="%.10g")
    relative = (table.sa_g / table.single_site_sa_g - 1).abs().max()
    print(f"{len(table)} cases. Largest relative difference in SA {relative:.2g}")
    print(f"Largest difference in one bin {table.largest_bin_difference.max():.2g} of the total rate")
    print(f"Largest value of |R x rate - 1| {table.rate_closure.max():.2g}")


if __name__ == "__main__":
    main()
