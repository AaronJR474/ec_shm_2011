"""Check source geometry, recurrence, path weights, catalogue and plotted GMMs."""

from pathlib import Path

import numpy as np
import pandas as pd
import shapefile
from pyproj import Transformer
from scipy.spatial.distance import cdist
from shapely import transform, union_all
from shapely.geometry import shape

from ec_psha_2011 import load_model, zone_table
from ec_psha_2011.area import recurrence
from ec_psha_2011.ground_motion import motion
from ec_psha_2011.models import arc_depths, catalogue, zones

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data"
OBS = HERE / "evidence"
OUT = HERE / "results"


def source_check():
    """Compare supplied shapefile and printed source table with all active paths."""
    ref = pd.read_csv(OBS / "published_zones.csv").set_index("zone")
    parts = {}
    with shapefile.Reader(str(RAW / "EUCENTRE_EASTERCARIBBEAN_SZ_WGS84.shp")) as reader:
        assert len(reader) == 16
        for obj in reader.iterShapeRecords():
            key = int(obj.record.Zone_ID.split()[-1].rstrip("AB"))
            assert obj.record.Depth_km == ref.at[key, "depth_km"]
            parts.setdefault(key, []).append(shape(obj.shape.__geo_interface__))
    assert len(parts) == 15 and len(parts[10]) == 2
    project = Transformer.from_crs("EPSG:4326", "EPSG:6933", always_xy=True).transform
    rows = []
    paths = []
    for row in zone_table().itertuples():
        n = row.zone
        z = zones()[n]
        q = ref.loc[n]
        assert (z.depth, z.a, z.b, *z.limits, row.gmpe_set) == (
            q.depth_km,
            q.a,
            q.b,
            q.mmax_1,
            q.mmax_2,
            q.gmpe_set,
        )
        assert z.rake == {"N": -90, "Th": 90, "SS": 0}[q.mechanisms.split("+")[0]]
        orig = union_all(parts[n])
        assert set(map(tuple, np.round(orig.exterior.coords, 5))) == set(z.polygon.exterior.coords)
        a, b = [transform(g, project, interleaved=False) for g in [orig, z.polygon]]
        pct = 100 * a.symmetric_difference(b).area / a.area
        assert pct < 0.002
        assert abs(row.rate_per_year / q.reported_rate - 1) < 0.007
        rows.append(
            dict(
                zone=n,
                name=row.name,
                **q.to_dict(),
                calculated_rate=row.rate_per_year,
                geometry_difference_pct=pct,
            )
        )
        for limit in z.limits:
            _, rates = recurrence(z, limit)
            np.testing.assert_allclose(rates.sum(), row.rate_per_year, rtol=1.0e-12)
            for name, w in z.branches:
                paths.append(
                    {
                        "zone": n,
                        "Mmax": limit,
                        "equation": name,
                        "weight": 0.5 * w,
                        "rake_deg": z.rake,
                        "depth_km": z.depth,
                        "experimental_depth": "empirical" if n == 1 else "fixed",
                    }
                )
    frame = pd.DataFrame(paths)
    check = pd.read_csv(OBS / "path_check.csv")
    check["equation"] = check.equation.str.replace("Bedrock", "", regex=False)
    cols = ["zone", "Mmax", "equation", "weight", "rake_deg", "depth_km"]
    pd.testing.assert_frame_equal(frame[cols], check[cols], check_dtype=False)
    assert len(frame) == 150
    np.testing.assert_allclose(frame.groupby("zone").weight.sum(), 1.0)
    frame.to_csv(OUT / "branches.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "zones.csv", index=False)


def events():
    """Match the original transcription, the two subset splits and the SZ1 sample."""
    raw = pd.read_csv(RAW / "2010_Earthquake_Catalogue_Eastern_Caribbean.csv", encoding="latin1")
    raw = raw.dropna(how="all").iloc[:, :11]
    cat = catalogue()
    raw.columns = cat.columns[:11]
    pd.testing.assert_frame_equal(raw, cat.iloc[:, :11], check_dtype=False, check_exact=True)
    assert cat.code.tolist() == list(range(1, 1205))
    assert (cat.dep <= 30).sum() == 452 and (cat.dep < 50).sum() == 776 and cat.depflag.sum() == 6
    sample = pd.read_csv(OBS / "arc_sample.csv").query("dep<35")
    h, p = zip(*arc_depths())
    np.testing.assert_allclose(np.sort(sample.dep), np.repeat(h, np.rint(np.array(p) * 65).astype(int)))
    assert len(sample) == 65 and len(h) == 46


def gmm():
    """Test bedrock Kanno and C1 Zhao against the plotted rock medians."""
    rows = []
    obs = pd.read_csv(OBS / "curves.csv", dtype={"figure": str})
    for r in obs.itertuples():
        h = 37.0 if r.figure == "5.19" else r.depth
        epi = np.array([np.sqrt(r.rhyp**2 - h**2)])
        if r.eq == "Kanno":
            deep = r.tectonic == "slab" or (r.tectonic == "crust" and h > 30)
            choices = [("Kanno2006Deep" if deep else "Kanno2006Shallow", v) for v in ["A", "A_E"]]
        elif r.eq == "Zhao" and r.tectonic == "slab":
            choices = [("ZhaoEtAl2006SSlab", "A")]
        else:
            continue
        for name, model in choices:
            mu, sd = motion(name, [r.period], r.mw, epi, h, 0.0, load_model(model))
            rows.append(
                {
                    "equation": name,
                    "model": model,
                    "figure": r.figure,
                    "mw": r.mw,
                    "h": h,
                    "period": r.period,
                    "rhyp": r.rhyp,
                    "trace_g": r.trace_g,
                    "median_g": np.exp(mu.item()),
                    "sigma_ln": sd.item(),
                    "residual_ln": mu.item() - np.log(r.trace_g),
                }
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "event_checks.csv", index=False)
    for family, model, n, expected in [
        ("Kanno", "A", 115, 0.0320),
        ("Kanno", "A_E", 115, 0.0109),
        ("Zhao", "A", 63, 0.0119),
    ]:
        d = df[(df.model == model) & df.equation.str.startswith(family)]
        value = np.sqrt(np.mean(d.residual_ln**2))
        print(family, model, len(d), value)
        assert len(d) == n and round(value, 4) == expected


def depth_check():
    """Withhold each event and all neighbours inside its own search radius."""
    rows = []
    cat = catalogue()
    for i, s in pd.read_csv(HERE / "known_points.csv").loc[[0, 3, 6]].iterrows():
        x = (cat.lon - s.lon) * 111.32 * np.cos(np.radians(s.lat))
        y = (cat.lat - s.lat) * 110.57
        local = cat.assign(x=x, y=y).loc[np.hypot(x, y) <= 300]
        for name, deep, radii in [
            ("Kanno", local.dep > 30, [100, 50]),
            ("Zhao", local.dep >= 50, [75, 50]),
        ]:
            for label, flag, rad in zip(["shallow", "deep"], [~deep, deep], radii):
                ev = local[flag]
                xy = ev[["x", "y"]].values
                h = ev.dep.to_numpy()
                d = cdist(xy, xy)
                d[d <= rad] = np.inf
                w = 1 / d
                keep = w.sum(1) > 0
                near = h[d.argmin(1)]
                avg = (w @ h) / np.maximum(w.sum(1), 1e-15)
                rows.append(
                    {
                        "site": i,
                        "gmm": name,
                        "subset": label,
                        "n": keep.sum(),
                        "nearest_mae_km": abs(h - near)[keep].mean(),
                        "regional_mae_km": abs(h - avg)[keep].mean(),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "depth_check.csv", index=False)


if __name__ == "__main__":
    source_check()
    events()
    gmm()
    depth_check()
    print("Source, path, catalogue and event checks passed.")
