"""Run inexpensive checks on the saved evidence without recalculating PSHA."""

from pathlib import Path

import numpy as np
import pandas as pd

base = Path(__file__).resolve().parents[1]


def table(name):
    return pd.read_csv(base / "results" / f"{name}.csv")


def main():
    reg = table("regressions")
    assert reg.match.sum() == 11
    assert reg.loc[~reg.match, "zone"].tolist() == [6, 7, 11, 14]
    cols = ["a", "b", "se_a", "se_b"]
    np.testing.assert_array_equal(reg[cols], table("assignment_example")[cols].round(3))
    check = table("counts")
    assert len(check[check.change != 0]) == 6 and check.change.sum() == 0
    assert sum(reg.complete) == 653 and sum(reg.assigned) == 712
    np.testing.assert_allclose(
        reg[["annual_published", "annual_edge"]].sum(),
        [19.908181297, 12.712169905],
        atol=1e-8,
    )
    sz = table("sz2_points")
    assert len(sz) == 108
    sc = sz.groupby(["model", "source", "dy_px"]).ln_ratio.apply(
        lambda s: np.sqrt((s**2).mean())
    )
    assert sc.xs(2011, level=1).max() < sc.xs(2010, level=1).min()
    events = table("event_check")
    ev = events[(events.time > "2009-07-01") & (events.zone > 0)]
    counts = table("post_counts")
    for method, values, mag in [
        ("Lai", [399, 119, 27, 13], "mw_proxy"),
        ("preferred_MD16.26", [370, 120, 32, 13], "pref_proxy"),
    ]:
        ct = counts[
            (counts.window == "margins")
            & (counts.measure == method)
            & (counts.end_exclusive == "2026-12-22")
        ]
        assert ct.retained.tolist() == values
        for t, n in zip(ct.threshold, values):
            assert (ev[method + "_kept"] & (ev[mag] >= t)).sum() == n
    assert len(table("difference_55")) == 7
    df = table("factorial")
    assert len(df) == 2208 and len(table("effects")) == 1656
    key = ["family", "site", "period", "return_period", "kanno"]
    for col in ["K_g", "Z_g"]:
        w = df.pivot(index=key, columns="recurrence", values=col)
        np.testing.assert_allclose(w.edge, w.published, rtol=1e-9)
    np.testing.assert_allclose(
        df.weighted_sa_g,
        df[["A_g", "K_g", "Z_g"]].values @ [0.65, 0.15, 0.2],
        rtol=1e-12,
    )
    ctrl = pd.read_csv(base / "data/release_control.csv")
    for fam in ["B", "B_E"]:
        q = df.query("family==@fam and recurrence=='published' and kanno=='study'")
        q = q.merge(
            ctrl,
            on=["site", "period", "return_period"],
            validate="one_to_one",
            suffixes=("", "_archive"),
        )
        assert len(q) == 276
        np.testing.assert_allclose(q.uhs_g, q[fam + "_rate_g"], rtol=1.0e-9)
        np.testing.assert_allclose(q.weighted_sa_g, q[fam + "_g"], rtol=1.0e-9)
    errs = table("closure")
    assert len(errs) == 288 and errs.iloc[:, -5:].abs().max().max() < 2e-11
    score = (
        table("scores")
        .query("site=='all'")
        .pivot(index=["reference", "model", "product"], columns="case", values="rms_ln")
    )
    assert (score.idxmin(axis=1) == "historical").all()
    print(
        "Regressions, SZ2 readings, earthquake counts, published solutions, weights, Woo invariance and closure verified."
    )


if __name__ == "__main__":
    main()
