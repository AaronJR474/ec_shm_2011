"""Compare counts within the 15 footprints to the bounded area model.

Inputs are frozen ComCat preferred solutions and a table of magnitude products
from the same event identifiers. Only preferred events >=3.9 are queried.
The geographic and time margins are for cluster identification, not exposure.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2
from shapely import contains_xy
from shapely.geometry import shape

ROOT = Path(__file__).resolve().parents[1]
data = ROOT / "data"
out = ROOT / "results"
c = pd.read_csv(data / "comcat.csv")
c["time"] = pd.to_datetime(c.time, utc=True)
c = c.sort_values(["time", "id"]).reset_index(drop=True)
maglist = pd.read_csv(data / "magnitudes.csv")
assert c.id.is_unique and set(maglist.id) == set(c.id)
pref = maglist[maglist.preferred == 1].set_index("id").loc[c.id]
np.testing.assert_allclose(pref.mag, c.mag, atol=0.0051)
start = pd.Timestamp("2009-07-01", tz="UTC")
end = pd.Timestamp("2026-12-22", tz="UTC")
assert c.time.max() < end
g = {
    f["properties"]["zone"]: shape(f["geometry"])
    for f in json.loads((data / "source_zones.geojson").read_text())["features"]
}
zones = pd.read_csv(data / "zones.csv")


def assign(c):
    """Use the same approximate masks as the reconstruction of the historic catalogue."""
    z = np.zeros(len(c), int)
    for i, p in g.items():
        active = contains_xy(p, c.longitude.to_numpy(), c.latitude.to_numpy())
        if i == 1:
            active &= c.depth.to_numpy() <= 35
        if i in [2, 3, 6, 7, 12, 13, 14]:
            active &= c.depth.to_numpy() <= 50
        if i in [4, 5, 8, 11]:
            active &= c.depth.to_numpy() > 50
        assert not (z[active] > 0).any()
        z[active] = i
    return z


def select(allmags=True, md=16.14):
    """Lai et al. (2011), §§3.1.4–3.1.5, using the preferred Mw when available.

    Use the median when several secondary Mw estimates exist. No Ms occurred.
    The two MD intercepts bracket the unspecified equation selection.
    """
    d = maglist if allmags else maglist[maglist.preferred == 1]
    t = d.magType.str.lower()
    assert not t.str.startswith("ms").any()

    def get(mask, method):
        return d[mask].groupby("id").mag.agg(method).reindex(c.id).to_numpy()

    mw = get(t.str.startswith("mw"), "median")
    mp = get(t.str.startswith("mw") & (d.preferred == 1), "max")
    mw = np.where(np.isfinite(mp), mp, mw)
    mb = get(t.eq("mb") & d.mag.between(4, 6.2), "max")
    ml = get(t.eq("ml"), "max")
    dur = get(t.eq("md"), "max")
    choices = [mw, mb * 1.1302 - 0.3383, ml, (1.51 * dur + md) * 2 / 3 - 10.73]
    valid = [np.isfinite(v) for v in choices]
    return np.select(valid, choices, default=np.nan), np.select(
        valid, ["Mw", "mb", "ML", "MD"], default="none"
    )


def screen(m, mode):
    """Apply pairwise time-distance windows. Mode 'sequential' skips removed centres."""
    z = c.zone.to_numpy()
    active = m >= 4.5
    if mode in ["in_domain", "sequential", "GK"]:
        active &= (z > 0) & (c.time >= start).to_numpy()
    if mode == "time_only":
        active &= (c.time >= start).to_numpy()
    arc = (z == 1) & active
    if mode not in ["all_filtered", "GK"]:
        active &= ~arc
    day = (c.time - start).dt.total_seconds().values / 86400
    index = np.where(active)[0]
    order = index[np.argsort(-m[index], kind="stable")]
    la, lo = np.radians(c.latitude.to_numpy()), np.radians(c.longitude.to_numpy())
    parent = np.full(len(c), -1, int)
    for k, i in enumerate(order):
        if mode in ["sequential", "GK"] and parent[i] >= 0:
            continue
        duration = 10 ** (-0.061 * m[i] ** 2 + 1.0741 * m[i] - 1.616)
        if mode == "GK":
            duration = 10 ** (
                0.5409 * m[i] - 0.547 if m[i] < 6.5 else 0.032 * m[i] + 2.7389
            )
        ids = order[k + 1 :]
        ids = ids[(parent[ids] < 0) & (np.abs(day[ids] - day[i]) <= duration)]
        dist = (
            2
            * 6371
            * np.arcsin(
                np.sqrt(
                    np.sin((la[ids] - la[i]) / 2) ** 2
                    + np.cos(la[i])
                    * np.cos(la[ids])
                    * np.sin((lo[ids] - lo[i]) / 2) ** 2
                )
            )
        )
        parent[ids[dist <= 10 ** (0.1238 * m[i] + 0.983)]] = i
    keep = active & (parent < 0)
    if mode not in ["all_filtered", "GK"]:
        keep |= arc
    return keep, parent


def expected(m, span):
    b = zones.b
    n = 10 ** (zones.a - b * 4.5)
    edge = 10 ** (-b * np.where(zones.zone == 1, 0.125, 0.25))

    def surv(u):
        a = 10 ** (-b * (u - 4.5))
        return np.maximum((10 ** (-b * (m - 4.5)) - a) / (1 - a), 0.0)

    pub = n * span * (surv(zones.mmax_1) + surv(zones.mmax_2)) / 2
    return pub.to_numpy(), (pub * edge).to_numpy()


def main():
    c["zone"] = assign(c)
    assert (
        assign(
            pd.read_csv(data / "event_decisions.csv").rename(
                columns={"lon": "longitude", "lat": "latitude", "dep": "depth"}
            )
        )
        == pd.read_csv(data / "event_decisions.csv").zone_candidates.fillna(0)
    ).all()
    sub = (c.time >= start) & (c.time < end) & (c.zone > 0)
    rows = []
    zone_rows = []
    cat = c[
        ["id", "time", "latitude", "longitude", "depth", "mag", "magType", "zone"]
    ].copy()
    main_m, src = select()
    cat["source"] = src
    cat["pref_proxy"], cat["pref_source"] = select(False, 16.26)
    cat["mw_proxy"] = main_m
    for rule, m in [
        ("preferred", c.mag.values),
        ("Lai", main_m),
        ("Lai_MD16.26", select(md=16.26)[0]),
        ("preferred_converted", select(False)[0]),
        ("preferred_MD16.26", select(False, 16.26)[0]),
        ("Lai_rounded", np.floor(main_m * 10 + 0.5) / 10),
    ]:
        for md in [
            "margins",
            "in_domain",
            "sequential",
            "GK",
            "all_filtered",
            "time_only",
        ]:
            keep, par = screen(m, md)
            if md == "margins":
                cat[rule + "_kept"] = keep
                cat[rule + "_parent"] = np.where(par >= 0, c.id.values[par], "")
            for stop in [
                end,
                pd.Timestamp("2026-06-24", tz="UTC"),
                pd.Timestamp("2025-01-01", tz="UTC"),
            ]:
                # Truncate both counting and declustering at each earlier snapshot.
                if stop != end:
                    if md != "margins" or rule not in ["Lai", "preferred"]:
                        continue
                    m0 = np.where(c.time < stop, m, np.nan)
                    kept, _ = screen(m0, md)
                else:
                    kept = keep
                obs = sub & (c.time < stop)
                span = (stop - start).days / 365.2425
                for th in [4.5, 5.0, 5.5, 6.0]:
                    ok = obs & (m >= th)
                    n = int((ok & kept).sum())
                    pub, edge = expected(th, span)
                    rows.append(
                        [
                            rule,
                            md,
                            stop.date(),
                            span,
                            th,
                            ok.sum(),
                            n,
                            pub.sum(),
                            edge.sum(),
                            chi2.ppf(0.025, 2 * n) / 2 if n else 0,
                            chi2.ppf(0.975, 2 * n + 2) / 2,
                        ]
                    )
                    if stop == end and md == "margins":
                        for i in range(1, 16):
                            zone_rows.append(
                                [
                                    rule,
                                    i,
                                    th,
                                    (ok & (c.zone == i)).sum(),
                                    (ok & kept & (c.zone == i)).sum(),
                                    pub[i - 1],
                                    edge[i - 1],
                                ]
                            )
    cat.to_csv(out / "event_check.csv", index=False)
    # Identify individual changes in the retained set at the higher threshold.
    a = sub & cat["preferred_MD16.26_kept"] & (cat.pref_proxy >= 5.5)
    b = sub & cat.Lai_kept & (cat.mw_proxy >= 5.5)
    cat[a != b].to_csv(out / "difference_55.csv", index=False)
    assert (int(a.sum()), int(b.sum()), int((a & ~b).sum()), int((b & ~a).sum())) == (
        32,
        27,
        6,
        1,
    )
    counts = pd.DataFrame(
        rows,
        columns=[
            "measure",
            "window",
            "end_exclusive",
            "years",
            "threshold",
            "all",
            "retained",
            "published",
            "edge",
            "poisson_low",
            "poisson_high",
        ],
    )
    counts.to_csv(out / "post_counts.csv", index=False, float_format="%.12g")
    pd.DataFrame(
        zone_rows,
        columns=[
            "measure",
            "zone",
            "threshold",
            "all",
            "retained",
            "published",
            "edge",
        ],
    ).to_csv(out / "post_zones.csv", index=False)
    print(
        counts[(counts.end_exclusive == end.date()) & counts.threshold.isin([4.5, 5.5])]
        .pivot(index="window", columns=["measure", "threshold"], values="retained")
        .to_string()
    )
    print(
        counts[
            (counts.window == "margins")
            & counts.threshold.isin([4.5, 5.5])
            & counts.measure.isin(["preferred", "Lai"])
        ]
        .round(2)
        .to_string(index=False)
    )
    print(cat[sub & (main_m >= 4.5)].groupby("source").Lai_kept.agg(["sum", "size"]))
    print(cat[sub & (main_m >= 5.5)].groupby("source").Lai_kept.agg(["sum", "size"]))
    print(cat[sub & (main_m >= 6) & ~cat.Lai_kept].id.tolist())


if __name__ == "__main__":
    main()
