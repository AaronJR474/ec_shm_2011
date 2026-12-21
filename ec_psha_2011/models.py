"""Input data shared by hazard integration and deaggregation."""

import json
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import Polygon, contains_xy

from .constants import ZONES

ROOT = Path(__file__).parent
DATA = ROOT / "data"
SOURCE = DATA / "source_zones"
MODELS = ("A", "A_E", "B", "B_E")
DEEP_KANNO = {4, 5, 8, 10, 11, 15}  # Lai et al., Appendix B.4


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

    @property
    def hybrid(self):
        return self.weights[0] < 1

    @property
    def area_name(self):
        return self.name.replace("B", "A")


def _flag(value):
    if value not in ("true", "false"):
        raise ValueError("XML flags must be true or false.")
    return value == "true"


def load_model(name="B"):
    """Read a model ID, an XML file path, or a previously parsed Model.

    A copied XML may reduce the area zone list or change the hybrid weights.
    IDs describe the model family. The full settings are stored with each result.
    """
    if isinstance(name, Model):
        return name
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
            set(area) != {"sz1", "zones"}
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


def zone_table():
    """Return a fresh copy of the source table with annual rates for Mw ≥ 4.5."""
    df = pd.read_csv(SOURCE / "zone_parameters.csv")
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
    """Appendix A events. The cached frame is read-only by convention."""
    return pd.read_csv(DATA / "catalogue/ec_catalogue_1530_2009.csv")


@lru_cache(None)
def arc_depths():
    """Return (depth in km, fraction) pairs for SZ1 at 0 ≤ h < 35 km."""
    cat = catalogue()
    inside = contains_xy(zones()[1].polygon, cat.lon.to_numpy(), cat.lat.to_numpy())
    h = cat.loc[inside & (cat.dep >= 0) & (cat.dep < 35), "dep"]
    depths, counts = np.unique(h, return_counts=True)
    return tuple(zip(depths, counts / len(h)))
