"""Input data shared by hazard integration and deaggregation."""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import Polygon, contains_xy

from .constants import ZONES

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SOURCE = DATA / "source_zones"
# Reference hash of zone_parameters.csv, normalised to LF on all platforms.
PUBLISHED_TABLE = "722497fd9c028c38825e61b4001f4380a3ab061579df04a77cd46356cd069299"
RECURRENCE = ("published", "class_edge")
MODELS = ("A", "A_E", "B", "B_E")
DEEP_KANNO = {4, 5, 8, 10, 11, 15}  # Lai et al. (2011), Figure B.4


@dataclass(frozen=True)
class Model:
    """One named reconstruction. Weights follow area, Woo–Kanno and Woo–Zhao."""

    name: str
    description: str
    weights: tuple
    background_seismicity: bool
    kanno_coefficients: str
    sz1: str
    empty_node_depth: str | None
    screen_events: bool
    zone_ids: tuple[int, ...]
    recurrence: str = "published"
    zone_table_sha256: str = PUBLISHED_TABLE

    def __post_init__(self):
        if self.recurrence not in RECURRENCE:
            raise ValueError("zone_rates must be 'published' or 'class_edge'.")

    @property
    def modified(self):
        """True for altered model settings, the class-edge test or a changed zone table."""
        experimental = self.name.endswith("_E")
        hybrid = self.name.startswith("B")
        fallback = "regional" if experimental else "nearest"
        return (
            self.recurrence != "published"
            or self.zone_table_sha256 != PUBLISHED_TABLE
            or self.zone_ids != ZONES
            or self.weights != ((0.65, 0.15, 0.20) if hybrid else (1.0, 0.0, 0.0))
            or self.background_seismicity != hybrid
            or self.kanno_coefficients != ("printed" if experimental else "hazardlib")
            or self.sz1 != ("empirical_line" if experimental else "point")
            or self.empty_node_depth != (fallback if hybrid else None)
            or self.screen_events != (hybrid and experimental)
        )

    @property
    def hybrid(self):
        """Whether the two catalogue branches contribute alongside the area model."""
        return self.weights[0] < 1

    @property
    def area_name(self):
        """Return the corresponding area model ID, A or A_E."""
        return self.name.replace("B", "A")


def _flag(value):
    if value not in ("true", "false"):
        raise ValueError("XML flags must be true or false.")
    return value == "true"


def table_digest():
    """Identify the actual input table. Ignore CRLF differences on Windows."""
    raw = (SOURCE / "zone_parameters.csv").read_bytes().replace(b"\r\n", b"\n")
    return sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def _activate_table(digest):
    """Invalidate derived geometry on the first load after a local CSV change."""
    zones.cache_clear()
    arc_depths.cache_clear()
    return digest


def load_model(name="B_E", *, zone_rates=None):
    """Read a model by name or from a copied XML file.

    B_E is the calibrated hybrid and B the original reconstruction. A and A_E contain the
    area sources of each alone. A copied XML may shorten the list of area zones or change
    the hybrid weights. The complete settings are stored with each result.

    Parameters
    ----------
    name : str, path or Model
        "A", "A_E", "B", "B_E", an XML path or a model that is already loaded.
    zone_rates : str, optional
        "published" or "class_edge" area rates. None follows the XML.

    Returns
    -------
    Model
        Settings for calculate and run_grid.

    Raises
    ------
    ValueError
        For an unknown name, invalid XML settings or a zone table that has changed since
        the model was loaded.

    Examples
    --------
    >>> load_model("B").weights
    (0.65, 0.15, 0.2)
    """
    digest = _activate_table(table_digest())
    if isinstance(name, Model):
        if name.zone_table_sha256 != digest:
            raise ValueError("Zone table changed since model loading. Reload the model first.")
        return name if zone_rates is None else replace(name, recurrence=zone_rates)
    code = str(name).strip().upper()
    code = {"AE": "A_E", "BE": "B_E"}.get(code, code)
    if code in MODELS:
        path = ROOT / "models" / f"model_{code}.xml"
    elif code.endswith(".XML"):
        path = Path(name)
    else:
        raise ValueError(f"Use one of {MODELS} or a model XML path.")
    try:
        root = ET.parse(path).getroot()
        family = root.attrib["name"]
        area = root.find("area").attrib
        coeff = root.find("kanno").attrib["coefficients"]
        w = root.find("weights").attrib
        weights = tuple(float(w[k]) for k in ("area", "woo_kanno", "woo_zhao"))
        ids = tuple(map(int, area["zones"].split()))
        cat = root.find("woo")
        hybrid = family.startswith("B")
        if (cat is not None) != hybrid:
            raise ValueError("Only hybrid models require a woo element.")
        woo = cat.attrib if hybrid else {}
        if hybrid and set(woo) != {"fallback", "background", "screen_events"}:
            raise ValueError("Woo requires fallback, background and screen_events.")
        if (
            set(area) - {"rates"} != {"sz1", "zones"}
            or area.get("rates", "published") not in RECURRENCE
            or set(w) != {"area", "woo_kanno", "woo_zhao"}
            or set(root.find("kanno").attrib) != {"coefficients"}
            or sorted(c.tag for c in root)
            != sorted(["area", "kanno", "weights", "description"] + ["woo"] * hybrid)
        ):
            raise ValueError("Unknown or duplicate XML settings.")
        spec = Model(
            family,
            root.findtext("description", "").strip(),
            weights,
            _flag(woo.get("background", "false")),
            coeff,
            area["sz1"],
            woo.get("fallback"),
            _flag(woo.get("screen_events", "false")),
            ids,
            area.get("rates", "published") if zone_rates is None else zone_rates,
            digest,
        )
    except (KeyError, AttributeError, ET.ParseError) as exc:
        raise ValueError(f"Invalid model XML in {path}: {exc}") from exc
    if (
        root.tag != "model"
        or family not in MODELS
        or (code in MODELS and family != code)
        or not ids
        or len(set(ids)) != len(ids)
        or not set(ids) <= set(ZONES)
        or not np.isfinite(weights).all()
        or abs(sum(weights) - 1) > 1e-12
        or (hybrid and min(weights) <= 0)
        or (not hybrid and weights != (1.0, 0.0, 0.0))
        or coeff not in ("printed", "hazardlib")
        or spec.sz1 not in ("point", "empirical_line")
        or (hybrid and spec.empty_node_depth not in ("nearest", "regional", "split"))
    ):
        raise ValueError(f"Inconsistent model settings in {path}.")
    return spec


@dataclass(frozen=True)
class Zone:
    """Whole-zone G–R intercept and slope, upper magnitudes, geometry and GMM branches."""

    number: int
    polygon: Polygon
    depth: float
    rake: float
    a: float
    b: float
    limits: tuple
    branches: tuple


def edge_shift(zone_id):
    """Half the original fitting class width in magnitude units (Lai et al., 2011, §5.3.3)."""
    return 0.125 if zone_id == 1 else 0.25


def zone_table(*, zone_rates="published"):
    """Return the recurrence parameters of the 15 area zones.

    Parameters
    ----------
    zone_rates : str
        "published" for the coefficients of the study, or "class_edge" to move the fitted
        line by half the original class width.

    Returns
    -------
    DataFrame
        One row per zone with a, b, the magnitude limits, depth, rake, tectonic type and
        rate_per_year, the annual rate for Mw ≥ 4.5.

    Examples
    --------
    >>> len(zone_table())
    15
    """
    if zone_rates not in RECURRENCE:
        raise ValueError("zone_rates must be 'published' or 'class_edge'.")
    df = pd.read_csv(SOURCE / "zone_parameters.csv")
    if zone_rates == "class_edge":
        df["a_value"] -= df.b_value * df.zone.map(edge_shift)
    df["rate_per_year"] = 10 ** (df.a_value - 4.5 * df.b_value)
    return df


@lru_cache(None)
def zones():
    """Resolve the mechanism and GMM choices for each polygon once."""
    geo = json.loads((SOURCE / "source_zones.geojson").read_text(encoding="utf-8"))
    groups = {s.attrib["id"]: s for s in ET.parse(SOURCE / "gmpe_sets.xml").getroot()}
    polys = {f["properties"]["zone"]: Polygon(f["geometry"]["coordinates"][0]) for f in geo["features"]}
    result = {}
    for row in zone_table().itertuples():
        n = row.zone
        branches = []
        for b in groups[row.gmpe_set]:
            name = b.attrib["name"]
            if name.startswith("Kanno"):
                name = "Kanno2006Deep" if n in DEEP_KANNO else "Kanno2006Shallow"
            branches.append((name, float(b.attrib["weight"])))
        if (
            len(branches) != 5
            or len(dict(branches)) != 5
            or not all(w > 0 for _, w in branches)
            or abs(sum(w for _, w in branches) - 1) > 1e-12
            or not polys[n].is_valid
        ):
            raise ValueError(f"Check polygon or ground-motion weights for SZ{n}")
        result[n] = Zone(
            n,
            polys[n],
            row.hypocentre_depth_km,
            row.rake_deg,
            row.a_value,
            row.b_value,
            (row.mmax_1, row.mmax_2),
            tuple(branches),
        )
    if sorted(result) != list(ZONES):
        raise ValueError("Expected zones 1 through 15")
    return result


@lru_cache(None)
def catalogue():
    """Full 1,204-event Appendix A catalogue, including foreshocks and aftershocks."""
    return pd.read_csv(DATA / "catalogue/ec_catalogue_1530_2009.csv")


@lru_cache(None)
def arc_depths():
    """Return (depth in km, fraction) pairs for SZ1 at 0 ≤ h < 35 km."""
    cat = catalogue()
    inside = contains_xy(zones()[1].polygon, cat.lon.to_numpy(), cat.lat.to_numpy())
    h = cat.loc[inside & (cat.dep >= 0) & (cat.dep < 35), "dep"]
    depths, counts = np.unique(h, return_counts=True)
    return tuple(zip(depths, counts / len(h)))
