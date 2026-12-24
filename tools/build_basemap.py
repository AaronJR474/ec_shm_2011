"""Build the two small basemap files used for plotting only, from Natural Earth 10m land (public domain).
python tools/build_basemap.py ne_10m_land.geojson"""

import json
import sys
from pathlib import Path

import pyproj
from shapely.geometry import box, mapping, shape

land = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
win = box(-69.5, 6.5, -55.0, 23.0)
geod = pyproj.Geod(ellps="WGS84")
coast, islands = [], []
for f in land["features"]:
    g = shape(f["geometry"])
    for p in g.geoms if hasattr(g, "geoms") else [g]:
        if not p.intersects(win):
            continue
        coast.append(p.intersection(win).simplify(0.01))
        area = abs(geod.geometry_area_perimeter(p)[0]) / 1e6
        c = p.representative_point()
        in_study_box = (
            -64.4 <= c.x <= -58.9 and 9.9 <= c.y <= 19.1
        )  # islands of the study region (Anguilla ... Trinidad & Tobago)
        venezuelan = (
            (c.x < -62.5 and 11.0 < c.y < 12.2)
            or (c.x < -63.7 and c.y < 11.5)
            or (c.x < -62.1 and c.y < 11.0)
            or (-63.7 < c.x < -63.5 and 15.5 < c.y < 15.8)
        )
        if area > 20000 or not in_study_box or venezuelan:
            continue  # continental mainland / Guyana coast, Venezuelan offshore islands (Margarita, Testigos, Aves ...)
        islands.append(p.simplify(0.0003))


def dump(geoms, path):
    text = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "properties": {}, "geometry": mapping(g)}
                for g in geoms
                if not g.is_empty
            ],
        },
        separators=(",", ":"),
    )
    Path(path).write_text(text, encoding="utf-8")
    print(path, len(geoms))


dump(coast, "ec_psha_2011/data/basemap/coastline.geojson")
dump(islands, "ec_psha_2011/data/basemap/islands.geojson")
