"""Refit the zone regressions using declustering decisions and Table 5.5."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
data = ROOT / "data"
events = pd.read_csv(data / "event_decisions.csv")
cat = events[events.keep_modified].copy()
assert set(cat.code) == set(
    pd.read_csv(data / "ec_catalogue_1530_2009_declustered.csv").code
)
z = pd.read_csv(data / "zones.csv").set_index("zone")
marks = pd.read_csv(data / "fig59.csv")
# Table 5.5, in ascending 0.5 magnitude classes from Mw 4.5
years = [
    [1960, 1950, 1950, 1910, 1897],
    [1960, 1950, 1950, 1919, 1889, 1810],
    [1960, 1960, 1960, 1910, 1900, 1900],
    [1970, 1970, 1970, 1930, 1830, 1830, 1690, 1530],
    [1960, 1958, 1950, 1910, 1830, 1830, 1690],
    [1960, 1960, 1960, 1910, 1810, 1810, 1690],
    [1963, 1963, 1963, 1910, 1843, 1843, 1690],
    [1960, 1950, 1950, 1938, 1938, 1908],
    [1960, 1960, 1960, 1930],
    [1970, 1970, 1970, 1970, 1970],
    [1969, 1959, 1959, 1910, 1819, 1819, 1690],
    [1960, 1950, 1950, 1910],
    [1960, 1960, 1960, 1910, 1910],
    [1960, 1950, 1950, 1910, 1810, 1810, 1690, 1530],
    [1967, 1967, 1967, 1937, 1937],
]


def inputs(i, df=cat, exclude_first=False):
    yr = np.repeat(years[i - 1], 2 if i == 1 else 1)
    sub = df[df.zone_candidates == i]
    dx = 0.25 if i == 1 else 0.5
    m = 4.5 + np.arange(len(yr)) * dx
    c = np.array(
        [
            (
                (sub.mw >= a) & (sub.mw < a + dx) & (sub.yr >= t + int(exclude_first))
            ).sum()
            for a, t in zip(m, yr)
        ]
    )
    return c, 2009 - yr, m + dx / 2


def fit(c, t, x, skip=False):
    cum = np.cumsum((c / t)[::-1])[::-1]
    idx = c > 0 if skip else cum > 0
    u = linregress(x[idx], np.log10(cum[idx]))
    return np.array([u.intercept, -u.slope, u.intercept_stderr, u.stderr]), cum


def target(i):
    return z.loc[i, ["a", "b", "se_a", "se_b"]].values.astype(float)


def main():
    """Test class positions, start dates and minimum integer count changes."""
    import itertools
    import json

    import shapely
    from shapely.geometry import Point, shape

    g = {
        s["properties"]["zone"]: shape(s["geometry"])
        for s in json.loads((data / "source_zones.geojson").read_text())["features"]
    }
    lines = []
    counts = []
    check = []
    candidates = []
    for i in range(1, 16):
        c, t, x = inputs(i)
        goal = target(i)
        base, r = fit(c, t, x)
        n = (r > 0).sum()
        mm = marks[marks.zone == i]
        np.testing.assert_allclose(mm.class_centre, x[:n])
        delta = 0.125 if i == 1 else 0.25
        a, b = goal[:2]
        assert np.isclose(fit(c, t, x - delta)[0][0], base[0] - delta * base[1])

        def matched(f, goal=goal):
            return np.array_equal(np.round(f, 3), goal)

        options = []
        for dist in range(3):
            for changes in itertools.combinations_with_replacement(range(len(x)), dist):
                for signs in itertools.product([-1, 1], repeat=dist):
                    y = c.copy()
                    for k, s in zip(changes, signs):
                        y[k] += s
                    if (
                        y.min() < 0
                        or sum(abs(c - y)) != dist
                        or sum(np.cumsum(y[::-1]) > 0) != n
                    ):
                        continue
                    if matched(fit(y, t, x)[0]) and tuple(y) not in options:
                        options.append(tuple(y))
            if options:
                break
        assert len(options) == 1
        revised = np.array(options[0])
        fit2, new = fit(revised, t, x)
        # Test alternative conventions separately from the integer reconciliation.
        methods = {
            "base": base,
            "omit_zero": fit(c, t, x, True)[0],
            "inclusive_exposure": fit(c, t + 1, x)[0],
            "first_year_excluded": fit(inputs(i, exclude_first=True)[0], t, x)[0],
            "polygon_first": fit(inputs(i, events[events.keep_area])[0], t, x)[0],
            "minimum_count_changes": fit2,
        }
        for name, f in methods.items():
            check.append([i, name, *f, matched(f)])
        lines.append(
            [
                i,
                int((cat.zone_candidates == i).sum()),
                sum(c),
                *goal,
                *base,
                matched(base),
                *fit2,
                dist,
                10 ** (a - b * 4.5),
                10 ** (a - b * (4.5 + delta)),
            ]
        )
        for j, m in enumerate(x):
            counts.append(
                [
                    i,
                    m - delta,
                    m,
                    2009 - t[j],
                    t[j],
                    c[j],
                    revised[j],
                    revised[j] - c[j],
                    r[j],
                    new[j],
                    10 ** mm.iloc[j].marker_log if j < n else np.nan,
                ]
            )
            if c[j] == revised[j]:
                continue
            # Distances are local approximations on a sphere. No event is moved.
            for ev in cat[
                (cat.yr >= 2009 - t[j]) & (cat.mw >= m - delta) & (cat.mw < m + delta)
            ].itertuples():
                if (i == 11) != (ev.dep > 50):
                    continue
                if (revised[j] < c[j]) != (ev.zone_candidates == i):
                    continue
                scale = 111.195 * np.cos(np.deg2rad(ev.lat))
                poly = shapely.affinity.scale(
                    g[i].boundary, scale, 111.195, origin=(ev.lon, ev.lat)
                )
                dist_km = poly.distance(Point(ev.lon, ev.lat))
                if dist_km <= 6 or ev.yr == 2009 - t[j] and dist_km < 100:
                    candidates.append(
                        [
                            i,
                            revised[j] - c[j],
                            ev.code,
                            ev.yr,
                            ev.lon,
                            ev.lat,
                            ev.dep,
                            ev.mw,
                            ev.zone_candidates,
                            dist_km,
                        ]
                    )
    for name, rows, cols in [
        (
            "regressions",
            lines,
            "zone assigned complete a b se_a se_b a_fit b_fit se_a_fit se_b_fit match a_test b_test se_a_test se_b_test count_edits annual_published annual_edge",
        ),
        (
            "counts",
            counts,
            "zone lower centre start exposure n n_test change cumulative_rate cumulative_test marker_rate",
        ),
        ("fit_checks", check, "zone case a b se_a se_b match"),
        (
            "boundary_candidates",
            candidates,
            "zone change code year lon lat depth mw initial_zone boundary_km",
        ),
    ]:
        frame = pd.DataFrame(rows, columns=cols.split())
        frame.to_csv(OUT / (name + ".csv"), index=False, float_format="%.12g")
        if name == "fit_checks":
            print(frame.groupby("case").match.sum())
        if name == "boundary_candidates":
            print(frame.to_string(index=False))
    s = pd.read_csv(OUT / "regressions.csv")
    assert (s.assigned.sum(), s.complete.sum(), s.match.sum(), s.count_edits.sum()) == (
        712,
        653,
        11,
        6,
    )


def event_test():
    """Test one reversible assignment example without altering the source catalogue."""
    test = cat.copy()
    for event, old, new in [(565, 6, 7), (956, 6, 7), (390, None, 11), (654, 14, None)]:
        prev = test.loc[test.code == event, "zone_candidates"].item()
        assert old == prev if old is not None else np.isnan(prev)
        test.loc[test.code == event, "zone_candidates"] = np.nan if new is None else new
    rows = []
    for i in range(1, 16):
        c, t, x = inputs(i, test)
        coef, _ = fit(c, t, x)
        assert np.all(coef.round(3) == target(i))
        rows.append([i, c.sum(), *coef])
    pd.DataFrame(rows, columns=["zone", "count", "a", "b", "se_a", "se_b"]).to_csv(
        OUT / "assignment_example.csv", index=False
    )
    assert sum(r[1] for r in rows) == 653


if __name__ == "__main__":
    main()
    event_test()
