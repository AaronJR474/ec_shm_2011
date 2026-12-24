"""Reproduce the published-ordinate comparisons and check all retained annual curves."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from ec_psha_2011 import MODELS, calculate, load_curves

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
DATA = HERE / "evidence"
KEY = ["site", "return_period", "period"]
PAIRS = [("A", 2010), ("A", 2011), ("B", 2011), ("A_E", 2010), ("A_E", 2011), ("B_E", 2011)]
EXPECTED = [0.0570, 0.0813, 0.0637, 0.0507, 0.0765, 0.0544, 0.0771, 0.0659]


def reference_frame(q):
    """Keep historical comparison columns compatible with the digitisation and plot scripts."""
    frame = q.spectra()
    if q.spec.hybrid:
        frame[q.model + "_g"] = frame.weighted_sa_g
        frame[q.model + "_rate_g"] = frame.rate_uhs_g
    return frame.drop(
        columns=[
            "model",
            "modified",
            "recurrence",
            "weighted_sa_g",
            "rate_uhs_g",
            "effective_return_period_yr",
        ]
    )


def table(model, sites, recompute, workers):
    """Load a hybrid and its area component. Optionally recalculate every ordinate."""
    saved = load_curves(OUT / (model + ".npz"))
    np.testing.assert_allclose(sites, saved.coords)
    fresh = calculate(sites, model, workers=workers) if recompute else saved
    for field in ["zone_rates", "woo_by_depth", "mean_rate", "annual_rates"]:
        rates = getattr(fresh, field)
        assert np.isfinite(rates).all() and rates.min() >= 0
        assert np.diff(rates, axis=-1).max() < 1e-12
        np.testing.assert_allclose(rates, getattr(saved, field), rtol=1e-10, atol=1e-13)
    for field in ["zone_rate_variance", "propagated_rate_variance", "total_rate_variance"]:
        value = getattr(fresh, field)
        assert np.isfinite(value).all() and value.min() >= 0
        np.testing.assert_allclose(value, getattr(saved, field), rtol=1e-10, atol=1e-13)
    assert np.isfinite(fresh.weighted_sa).all()
    frame = reference_frame(fresh)
    pd.testing.assert_frame_equal(
        frame,
        pd.read_csv(OUT / (model + ".csv")),
        check_dtype=False,
        check_exact=False,
        rtol=2e-10,
        atol=1e-13,
    )
    print(model, "all stored rates and spectra agree", flush=True)
    return frame, fresh


def scores(data):
    """Unweighted log residuals at the common period and return-period keys."""
    rows = []
    for name, year in PAIRS + [("B_rate", 2011), ("B_E_rate", 2011)]:
        key = "early_g" if year == 2010 else "trace_g"
        x = data.dropna(subset=[key])
        assert len(x) == (211 if year == 2010 else 207)
        for i in [None, 0, 3, 6]:
            a = x if i is None else x.loc[x.site == i]
            pred = a[name + "_g"].to_numpy()
            ref = a[key].to_numpy()
            assert np.isfinite(pred).all() and (pred > 0).all()
            e = np.log(pred / ref)
            rows.append(
                {
                    "model": name,
                    "benchmark": year,
                    "site": "all" if i is None else str(i),
                    "n": len(e),
                    "rms_ln": np.sqrt(np.mean(e**2)),
                    "mean_ln": e.mean(),
                    "within_001g": int(np.sum(np.abs(pred - ref) <= 0.01)),
                    "max_abs_g": np.abs(pred - ref).max(),
                    "rms_g": np.sqrt(np.mean((pred - ref) ** 2)),
                    "rms_ln_above_0p1g": np.sqrt(np.mean(e[ref >= 0.1] ** 2)),
                    "share_squared_ln_below_0p1g": np.sum(e[ref < 0.1] ** 2) / np.sum(e**2),
                }
            )
    df = pd.DataFrame(rows)
    pooled = df[df.site == "all"]

    np.testing.assert_array_equal(pooled.rms_ln.round(4), EXPECTED)
    print(pooled.to_string(index=False))
    df.to_csv(OUT / "scores.csv", index=False)


def check_maps(data):
    """Treat colour classes as intervals. No fitting to raster or contour values."""
    x = (
        pd.read_csv(DATA / "map_classes.csv")
        .query("valid_interval")
        .merge(data, on=KEY, validate="1:1")
    )
    assert len(x) == 241
    for name in ["B", "B_E", "B_rate", "B_E_rate"]:
        v = x[name + "_g"]
        x[name + "_inside"] = v.between(x.class_low_g, x.class_high_g)
        print(name, "map intervals", x[name + "_inside"].sum(), "/", len(x))
        x[name + "_outside_ln"] = np.abs(np.log(v / v.clip(x.class_low_g, x.class_high_g)))
    x.to_csv(OUT / "map_check.csv", index=False)


def zone_effects(models):
    """Screen each zone using the same log-log interpolation on both grids. Report changes at the three UHS sites."""
    frames = []
    for model in MODELS:
        q = models[model].with_solver("interpolate")
        sub = reference_frame(q).query("period==0.2 and return_period==2475 and site in (0,3,6)")
        for n in q.zone_ids:
            masked = q.select_zones(exclude_zones=n)
            alt = reference_frame(masked).loc[sub.index, model + "_g"]
            full = sub[model + "_g"]
            frames.append(
                sub[KEY].assign(
                    model=model,
                    solver="interpolate",
                    removed=n,
                    full_g=full,
                    without_g=alt,
                    change_pct=100 * (alt / full - 1),
                )
            )
    pd.concat(frames).to_csv(OUT / "zone_effects.csv", index=False)


def weight_check(models):
    """Weight changes in Lai et al. (2011), Fig. 6.17, using the common interpolated rate grids."""
    from ec_psha_2011.hazard import invert

    d = pd.read_csv(DATA / "alternative_weights.csv")
    assert len(d) == 197
    for name in ("B", "B_E"):
        q = models[name]
        idx = d.site.to_numpy()
        j = np.searchsorted(q.periods_s, d.period.to_numpy())
        weights = d[["area", "kanno", "zhao"]].to_numpy()
        sub = q.annual_rates[:, idx, j]
        values = invert(sub, q.iml_g, [475]).reshape(3, -1).T
        change_uhs = ((weights - q.weights) * values).sum(1)
        curve = np.einsum("ib,bij->ij", weights, sub)[:, None, :]
        change_rate = (
            invert(curve, q.iml_g, [475]).ravel()
            - invert(q.mean_rate[idx, j, None, :], q.iml_g, [475]).ravel()
        )
        for label, change in [("uhs", change_uhs), ("rate", change_rate)]:
            error = change - (d.trace_g - d.trace_g_ref)
            print(name, label, "alternative-weight RMSE (g)", np.sqrt(np.mean(error**2)))
            d[name + "_" + label + "_error_g"] = error
    d.to_csv(OUT / "weight_check.csv", index=False)


def main(recompute=False, workers=1):
    sites = pd.read_csv(HERE / "known_points.csv")[["lon", "lat"]].to_numpy()
    left, b = table("B", sites, recompute, workers)
    right, be = table("B_E", sites, recompute, workers)
    data = left.merge(right, on=KEY + ["lon", "lat", "vs30"], validate="1:1")
    for src, col in [("spectra_2010", "early_g"), ("spectra_hybrid", "trace_g")]:
        ref = pd.read_csv(DATA / (src + ".csv"))
        data = data.merge(ref[KEY + [col]], how="left", on=KEY, validate="1:1")
    data.to_csv(OUT / "comparisons.csv", index=False)
    # Reconcile the selected implementation with earlier scenario-level diagnostics.
    diag = pd.read_csv(DATA / "selected_branch_rates.csv")
    diag["site"] = diag.site.map({"Dominica": 0, "Barbados": 3, "Port of Spain": 6})
    diag = diag.rename(columns={"period_s": "period", "return_period_yr": "return_period"})
    v = data.merge(diag, on=KEY, validate="1:1")
    assert len(v) == 207
    for a, c in [("trace_g", "published_g"), ("B_E_g", "weighted_g"), ("B_E_rate_g", "rate_g")]:
        np.testing.assert_allclose(v[a], v[c], rtol=2e-8, atol=2e-11)
    np.testing.assert_allclose(
        v.Q, v.Area_Q_contribution + v.WooK_Q_contribution + v.WooZ_Q_contribution, rtol=1e-10
    )
    assert v.relative_rate_closure_error.abs().max() < 1e-8
    scores(data)
    check_maps(data)
    weight_check({"B": b, "B_E": be})
    zone_effects({"A": b.area_only(), "B": b, "A_E": be.area_only(), "B_E": be})


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--recompute", action="store_true", help="Also rebuild all 21 sites with the public API"
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    main(a.recompute, a.workers)
