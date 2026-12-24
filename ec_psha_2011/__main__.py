"""Compute Eastern Caribbean spectra, curves and optional deaggregation."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    DEFAULT_PERIODS,
    DEFAULT_RETURN_PERIODS,
    calculate,
    deaggregate,
    load_model,
    save_deaggregations,
)


def main():
    """Parse the command line and write the selected site calculations."""
    parser = ArgumentParser(description=__doc__)
    loc = parser.add_mutually_exclusive_group(required=True)
    loc.add_argument("--site", metavar=("LON", "LAT"), nargs=2, type=float)
    loc.add_argument("--sites", help="CSV with lon, lat and optional vs30 in m/s, row order preserved")
    parser.add_argument("--model", default="B_E", help="A, A_E, B, B_E (default) or XML path")
    parser.add_argument("--out", type=Path, required=True, help="Output prefix without extension")
    parser.add_argument(
        "--vs30", type=float, help="Vs30 in m/s for every site (default 2011 study convention)"
    )
    parser.add_argument(
        "--zone-rates", choices=("published", "class_edge"), help="Area recurrence (default from XML)"
    )
    parser.add_argument("--solver", choices=("direct", "interpolate"), default="direct")
    parser.add_argument("--hdf5", action="store_true", help="Also write an HDF5 file")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--periods", type=float, nargs="+", default=DEFAULT_PERIODS, help="Seconds, 0 for PGA"
    )
    parser.add_argument(
        "--return-periods", type=float, nargs="+", default=DEFAULT_RETURN_PERIODS, help="Years"
    )
    zone = parser.add_mutually_exclusive_group()
    zone.add_argument("--include-zones", type=int, nargs="+", help="Retain only these area sources")
    zone.add_argument("--exclude-zones", type=int, nargs="+", help="Omit these area sources")
    group = parser.add_argument_group("Optional deaggregation for each input row")
    group.add_argument("--deaggregate", metavar="PERIOD", type=float, help="Period in s, 0 for PGA")
    target = group.add_mutually_exclusive_group()
    target.add_argument("--rp", type=float, help="Years, default 2475")
    target.add_argument("--iml", type=float, help="Fixed acceleration in g")
    group.add_argument("--basis", choices=["weighted_sa", "rate"], default=None)
    group.add_argument("--distance", choices=["r_epi", "r_hyp"], default="r_hyp")
    for key in ("mag", "distance", "epsilon"):
        group.add_argument(
            "--" + key + "-edges", type=float, nargs="+", help="Increasing bin boundaries"
        )
    a = parser.parse_args()
    try:
        load_model(a.model)
        coords = a.site if a.site else pd.read_csv(a.sites)
        rp = a.rp if a.rp is not None else (2475 if a.iml is None else None)
        if a.deaggregate is not None:
            if a.deaggregate not in a.periods:
                parser.error("Include the deaggregation period in --periods.")
            if a.iml is not None and a.basis is not None:
                parser.error("Omit --basis for a fixed intensity.")
            if a.basis == "weighted_sa" and rp is not None and rp not in a.return_periods:
                parser.error("Include --rp in --return-periods for the weighted SA basis.")
        result = calculate(
            coords,
            a.model,
            periods=a.periods,
            return_periods=a.return_periods,
            workers=a.workers,
            vs30=a.vs30,
            solver=a.solver,
            zone_rates=a.zone_rates,
            include_zones=a.include_zones,
            exclude_zones=a.exclude_zones,
        )
        df = result.save(a.out)
        if a.hdf5:
            result.to_hdf5(str(a.out) + ".h5")
        print(f"{result.model}  |  {len(df)} rows in {a.out}.csv  |  curves in {a.out}.npz")
        if not np.isfinite(result.weighted_sa).all():
            print(
                "Some spectral targets are outside the available curve range. Those cells contain NaN."
            )

        def rows():
            """Yield the requested deaggregation for each site in input order."""
            for site in range(len(result.coords)):
                d = deaggregate(
                    result,
                    site=site,
                    period=a.deaggregate,
                    return_period=rp,
                    iml_g=a.iml,
                    basis=a.basis,
                    distance=a.distance,
                    mag_edges=a.mag_edges,
                    distance_edges=a.distance_edges,
                    epsilon_edges=a.epsilon_edges,
                )
                prefix = f"{a.out}_deagg_{site}"
                d.save(prefix)
                print(f"{prefix}  |  {d.iml_g:.6g} g  |  {d.total_rate:.7g} per year")
                yield d

        if a.deaggregate is not None:
            if a.hdf5:
                save_deaggregations(rows(), str(a.out) + "_deaggregation.h5")
            else:
                for _ in rows():
                    pass
    except (KeyError, ValueError, OSError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
