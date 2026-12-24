"""Create a projected grid of land sites from the Eastern Caribbean coastlines.

The outlines are in data/ec_coastlines.shp. They come from OpenStreetMap and carry
the island and place names used to select sites. The simplified plotting basemap is
separate. Coordinates passed to the hazard calculation are always WGS84 longitude and
latitude, in that order. The optional grid dependencies are pyshp and pyproj.
"""

import re
import unicodedata
from hashlib import sha256
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import shapefile
from pyproj import CRS, Geod, Transformer
from shapely import Polygon, STRtree, box, contains_xy, prepare

from .storage import _writer

# Lai et al. (2011), abstract. These are the map bounds, not the catalogue bounds.
REGION = (-64.0, 10.0, -59.0, 19.0)
LOCAL = CRS.from_proj4(
    "+proj=tmerc +lon_0=-61.5 +lat_0=0 +k=1 +x_0=500000 +y_0=0 +ellps=WGS84 +units=m"
)
FORWARD = Transformer.from_crs(4326, LOCAL, always_xy=True)
INVERSE = Transformer.from_crs(LOCAL, 4326, always_xy=True)
SCHEMA = "ec-shm-land/2"


def _read(coast):
    """Return the polygons and names inside the region, then the records left out."""
    coast = Path(coast)
    crs = CRS.from_wkt(coast.with_suffix(".prj").read_text(encoding="utf-8"))
    if not crs.equals(CRS.from_epsg(4326), ignore_axis_order=True):
        raise ValueError("Expected WGS84 geographic coordinates.")
    bounds = box(*REGION)
    polygons, names, excluded, collapsed = {}, {}, [], []
    with shapefile.Reader(str(coast)) as reader:
        for feature in reader.iterShapeRecords():
            record = feature.record.as_dict()
            key = int(record["objectid"])
            line = feature.shape
            if key in polygons or key in excluded or key in collapsed:
                raise ValueError(f"Duplicate objectid {key}.")
            if (
                line.shapeType != shapefile.POLYLINE
                or len(line.parts) != 1
                or len(line.points) < 3
                or line.points[0] != line.points[-1]
            ):
                raise ValueError(f"Expected a single closed line at objectid {key}.")
            if len(set(map(tuple, line.points))) < 3:
                collapsed.append(key)
                continue
            polygon = Polygon(line.points)
            if not polygon.is_valid or polygon.area <= 0:
                raise ValueError(f"Review invalid coastline {key} before sampling.")
            if polygon.disjoint(bounds):
                excluded.append(key)
            elif bounds.covers(polygon):
                polygons[key] = polygon
                names[key] = tuple(str(record.get(k) or "").strip() for k in ("island", "place"))
            else:
                raise ValueError(f"Outline {key} straddles the mapped region. Check its extent.")
    if not polygons:
        raise ValueError("No land outlines in the study region.")
    shapes = list(polygons.values())
    pairs = STRtree(shapes).query(shapes, predicate="intersects")
    if pairs.shape[1] != len(shapes):
        raise ValueError("Two outlines overlap. Separate or merge them before sampling.")
    return polygons, names, sorted(excluded), sorted(collapsed)


def outlines(coast):
    """Read the closed island outlines.

    Open paths, overlapping islands and unexpected topology raise an error. Gaps
    are never closed across water.

    Parameters
    ----------
    coast : path
        Shapefile of closed WGS84 lines, one per island, with an objectid field.

    Returns
    -------
    polygons : dict
        Shapely polygon for each objectid inside 10–19° N and 59–64° W.
    outside : list of int
        Outlines beyond that region.
    collapsed : list of int
        Lines that enclose no area.

    Examples
    --------
    >>> polygons, _, _ = outlines("data/ec_coastlines.shp")  # doctest: +SKIP
    """
    polygons, _, excluded, collapsed = _read(coast)
    return polygons, excluded, collapsed


def _centres(polygon, step):
    """Test regular cell centres against the original geographic ring in short strips."""
    x, y = FORWARD.transform(*polygon.exterior.xy)
    # The extra cells allow for curvature between projected vertices.
    ix = np.arange(np.floor(min(x) / step) - 1, np.ceil(max(x) / step) + 1)
    iy = np.arange(np.floor(min(y) / step) - 1, np.ceil(max(y) / step) + 1)
    prepare(polygon)
    for j in range(0, len(iy), 96):
        xx, yy = np.meshgrid((ix + 0.5) * step, (iy[j : j + 96] + 0.5) * step)
        lon, lat = INVERSE.transform(xx, yy)
        keep = contains_xy(polygon, lon, lat)
        if keep.any():
            yield np.column_stack([a[keep] for a in (xx, yy, lon, lat)])


def land_grid(coast, spacing_m=150, *, fill_small=True):
    """Place regular grid centres on land at the spacing you choose.

    The grid is square in a Transverse Mercator projection centred on 61.5° W. A
    centre is kept if it lies strictly inside an island outline. Sites are ordered by
    place, then by island from the largest to the smallest. Within an island,
    neighbouring sites stay close together in the table.

    Parameters
    ----------
    coast : path
        Coastline shapefile, normally data/ec_coastlines.shp.
    spacing_m : float
        Distance between adjacent centres in metres.
    fill_small : bool
        Give an island without a centre one interior point, flagged on_grid=False.
        Use False for a purely regular grid.

    Returns
    -------
    sites : DataFrame
        One row per site: site_id, projected x_m and y_m, lon, lat, objectid, on_grid,
        island and place. site_id counts from zero and belongs to this grid only.
    islands : DataFrame
        One row per outline: names, area, centroid, the number of sites and the
        first site_id (−1 when the outline has no site).

    Examples
    --------
    >>> sites, islands = land_grid("data/ec_coastlines.shp", 450)  # doctest: +SKIP
    >>> islands.groupby("place").sites.sum()  # doctest: +SKIP
    """
    if isinstance(spacing_m, (bool, np.bool_)) or not np.isfinite(spacing_m) or spacing_m <= 0:
        raise ValueError("Supply a positive, finite spacing in metres.")
    polygons, names, outside, collapsed = _read(coast)
    geod = Geod(ellps="WGS84")
    areas = {k: abs(geod.geometry_area_perimeter(p)[0]) / 1e6 for k, p in polygons.items()}
    frames, rows = [], []
    for key in sorted(polygons, key=lambda k: (names[k][1], -areas[k], k)):
        p = polygons[key]
        island, place = names[key]
        chunks = list(_centres(p, spacing_m))
        values = np.vstack(chunks) if chunks else np.empty((0, 4))
        regular = len(values)
        if regular:
            # Walk through 4 x 4 tiles, so that consecutive sites are neighbours.
            col, row = np.floor(values[:, :2] / spacing_m).astype(int).T
            values = values[np.lexsort((col, row, col // 4, row // 4))]
        elif fill_small:
            pt = p.representative_point()
            values = np.array([[*FORWARD.transform(pt.x, pt.y), pt.x, pt.y]])
        rows.append((key, island, place, areas[key], p.centroid.x, p.centroid.y, len(values), regular))
        if len(values):
            frame = pd.DataFrame(values, columns=["x_m", "y_m", "lon", "lat"])
            frame["objectid"] = key
            frame["on_grid"] = bool(regular)
            frame["island"] = island
            frame["place"] = place
            frames.append(frame)
    if not frames:
        raise ValueError("No centres on land. Reduce the spacing or enable fill_small.")
    sites = pd.concat(frames, ignore_index=True)
    sites.insert(0, "site_id", np.arange(len(sites), dtype=np.int64))
    if sites.duplicated(["lon", "lat"]).any():
        raise ArithmeticError("The grid contains duplicate coordinates.")
    islands = pd.DataFrame(
        rows,
        columns=[
            "objectid",
            "island",
            "place",
            "area_km2",
            "centroid_lon",
            "centroid_lat",
            "sites",
            "regular",
        ],
    )
    islands["first_site"] = islands.sites.cumsum() - islands.sites
    islands.loc[islands.sites == 0, "first_site"] = -1
    digest = sha256()
    for ext in [".shp", ".shx", ".dbf", ".prj"]:
        digest.update(Path(coast).with_suffix(ext).read_bytes())
    sites.attrs = {
        "spacing_m": float(spacing_m),
        "fill_small": bool(fill_small),
        "coastline_sha256": digest.hexdigest(),
        "outside": outside,
        "zero_area": collapsed,
    }
    return sites, islands


def _key(name):
    """Compare names without case, accents, punctuation or the spelling of Saint."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().casefold()
    words = re.sub(r"[^a-z0-9]+", " ", text.replace("&", " and ")).split()
    words = ["st" if w in ("saint", "sint") else w for w in words]
    return " ".join(words).replace("st maarten", "st martin")


def _slug(name):
    """Name used for folders and file names."""
    return _key(name).replace(" ", "-")


def select_sites(sites, places=None):
    """Choose grid sites by the name of a place or an island.

    A place includes all of its islands, so "Grenada" brings Carriacou and Petite
    Martinique, and "Trinidad and Tobago" is one place. An island name such as
    "Tobago" or "Carriacou" selects that island alone. Where a place and an island
    share a name, the place is used. Capitals, accents and "St" or "Saint" make no
    difference.

    Parameters
    ----------
    sites : DataFrame
        Sites from land_grid or read_grid.
    places : str or sequence of str, optional
        Names to keep. None returns the whole grid.

    Returns
    -------
    DataFrame
        The chosen rows in grid order, with their original site_id.

    Examples
    --------
    >>> select_sites(sites, "Dominica")  # doctest: +SKIP
    >>> select_sites(sites, ["Barbados", "Carriacou"])  # doctest: +SKIP
    """
    if places is None:
        return sites
    parts = _units(sites, places)
    keep = np.zeros(len(sites), dtype=bool)
    for rows in parts.values():
        keep |= sites.site_id.isin(rows.site_id).to_numpy()
    return sites[keep]


def _units(sites, places=None):
    """Map each requested name to its contiguous rows. Without names, use every place."""
    if not {"site_id", "objectid", "lon", "lat", "on_grid", "island", "place"} <= set(sites.columns):
        raise ValueError("Pass the site table from land_grid or read_grid.")
    by_place = {_key(k): (k, g) for k, g in sites.groupby("place", sort=True)}
    if places is None:
        return {name: rows for name, rows in by_place.values()}
    wanted = [places] if isinstance(places, str) else list(places)
    by_island = {_key(k): (k, g) for k, g in sites[sites.island != ""].groupby("island", sort=True)}
    result = {}
    for name in wanted:
        found = by_place.get(_key(name)) or by_island.get(_key(name))
        if found is None:
            known = ", ".join(k for k, _ in by_place.values())
            raise ValueError(
                f"No grid site matches {name!r}. Choose a place ({known}) or an island name "
                "from the island table. A small island may need a closer spacing."
            )
        label, rows = found
        if rows.place.nunique() > 1:
            raise ValueError(f"{label} occurs in {', '.join(rows.place.unique())}. Choose a place.")
        result[label] = rows
    if not result:
        raise ValueError("Name at least one place, or use None for the whole region.")
    whole = {rows.place.iloc[0] for label, rows in result.items() if label == rows.place.iloc[0]}
    # An island named beside its own place adds nothing.
    return {k: v for k, v in result.items() if k in whole or v.place.iloc[0] not in whole}


def save_grid(path, sites, islands):
    """Save the complete tables from land_grid to one compressed HDF5 file.

    The file holds one dataset per column in the groups sites and islands. The
    projection, spacing and coastline digest are file attributes. An existing file
    is replaced only after a successful write.

    Parameters
    ----------
    path : path
        Destination, for example results/sites.h5.
    sites, islands : DataFrame
        The two unmodified tables from land_grid.

    Returns
    -------
    Path
        The file that was written.

    Examples
    --------
    >>> save_grid("results/sites.h5", *land_grid("data/ec_coastlines.shp", 450))  # doctest: +SKIP
    """
    path = Path(path)
    if not np.array_equal(sites.site_id, np.arange(len(sites))) or not np.array_equal(
        np.repeat(islands.objectid.to_numpy(), islands.sites), sites.objectid
    ):
        raise ValueError("Supply the complete grid and outline table in their original order.")
    with _writer(path, "land_grid") as f:
        f.attrs.update(
            schema=SCHEMA,
            geographic_crs="EPSG:4326",
            projected_wkt=LOCAL.to_wkt(),
            bounds_wsen=REGION,
            origin_xy_m=(0.0, 0.0),
            **sites.attrs,
        )
        # Names are stored once per outline and joined again by read_grid.
        for name, table in (("sites", sites.drop(columns=["island", "place"])), ("islands", islands)):
            group = f.create_group(name, track_order=True)
            for key, col in table.items():
                data = col.to_numpy()
                if key in ("island", "place"):
                    group.create_dataset(key, data=data.astype(object), dtype=h5py.string_dtype())
                else:
                    group.create_dataset(
                        key, data=data, compression="gzip", shuffle=True, fletcher32=True
                    )
    return path


def read_grid(path):
    """Recover the two tables written by save_grid.

    Parameters
    ----------
    path : path
        Land-grid file, such as sites.h5 in a run folder.

    Returns
    -------
    sites, islands : DataFrame
        The same tables that land_grid returned.

    Examples
    --------
    >>> sites, islands = read_grid("results/sites.h5")  # doctest: +SKIP
    """
    with h5py.File(path, "r") as f:
        if f.attrs.get("schema") != SCHEMA:
            raise ValueError("Expected a land grid from this release. Create it again with land_grid.")
        sites = pd.DataFrame({k: v[:] for k, v in f["sites"].items()})
        islands = pd.DataFrame(
            {k: (v.asstr()[:] if k in ("island", "place") else v[:]) for k, v in f["islands"].items()}
        )
        for key in ("island", "place"):
            sites[key] = np.repeat(islands[key].to_numpy(), islands.sites)
        sites.attrs = {k: f.attrs[k] for k in ("spacing_m", "fill_small", "coastline_sha256")}
        sites.attrs.update({k: f.attrs[k].tolist() for k in ("outside", "zero_area")})
    return sites, islands
