"""Study reference and site-specific ground motions in ln(g). See the technical report for GMM-specific conventions."""

from functools import lru_cache

import numpy as np
from openquake.hazardlib.gsim.base import registry
from openquake.hazardlib.imt import PGA, SA
from scipy.constants import g

from .models import DATA

# Published total sigma, natural log units. Off-table SA interpolated in log period.
# Boore & Atkinson (2008), Table 8, unclassified style (U).
BA_T = [0, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 1.5, 2, 3]
BA_U = [
    0.566,
    0.606,
    0.608,
    0.592,
    0.596,
    0.592,
    0.608,
    0.603,
    0.615,
    0.649,
    0.654,
    0.684,
    0.702,
    0.700,
]
# Zhao et al. (2006), Table 5, prior to the magnitude-dependent residual correction.
Z_T = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30, 0.40, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.25, 1.5, 2, 2.5, 3]
Z_STD = [
    0.723,
    0.779,
    0.849,
    0.839,
    0.811,
    0.786,
    0.770,
    0.766,
    0.760,
    0.766,
    0.769,
    0.770,
    0.771,
    0.775,
    0.773,
    0.779,
    0.787,
    0.786,
    0.776,
]


def sd(imt, x, y):
    """Interpolate total sigma in log period, with a distinct PGA ordinate."""
    if not imt.period:
        return y[0]
    return np.interp(np.log(imt.period), np.log(x[1:]), y[1:])


@lru_cache(None)
def instance(name):
    """Return the hazardlib equation or coefficient source."""
    return registry[name]()


@lru_cache(None)
def kanno_coefficients(name, period, source):
    """Kanno Tables 3–4 or hazardlib's higher-precision coefficients. PGA is separate."""
    if source == "hazardlib":
        c = instance(name).COEFFS_BASE[SA(period) if period else PGA()]
        return c["a"], c["b"], c["c"], c["d"] if "d" in c.dtype.names else 0.0, c["epsilon"]
    group = "deep" if name.endswith("Deep") else "shallow"
    table = np.loadtxt(DATA / f"kanno_{group}.csv", delimiter=",", skiprows=1)
    if period == 0:
        return table[0, 1:]
    x = table[1:, 0]
    if not x[0] <= period <= x[-1]:
        raise ValueError("Period outside Kanno coefficient range")
    return tuple(np.interp(np.log(period), np.log(x), v) for v in table[1:, 1:].T)


def zhao_site(vs30):
    """Return the Zhao class used in the base equation (Vs30 in m/s)."""
    if vs30 is None:
        return "C1"
    return ("C4", "C3", "C2", "C1", "CH")[np.searchsorted([200, 300, 600, 1100], vs30)]


def motion(name, periods, mag, rjb, depth, rake, model, vs30=None):
    """Evaluate paired Mw, horizontal distance and depth (km).

    Return arrays of ln median and total log standard deviation, (period, scenario).
    None selects the reference conditions used by the study. A positive scalar in m/s
    activates the GMM site terms for an exploratory site calculation.
    For Kanno the omitted log10 site term is zero at a period-dependent
    253–330 m/s. A numeric velocity activates Eq. 8. Zhao classes C4, C3,
    C2 and C1 have inclusive upper limits 200, 300, 600 and 1100 m/s. CH
    is above 1100. Atkinson–Boore 2003 uses cutoffs of 180, 360 and 760.
    Lin–Lee and Youngs use rock from 360 and 760 m/s respectively. Sadigh
    uses rock above 750. The NGA equations have continuous site terms.
    For a horizontal line rjb is the shortest projected distance to the segment.
    """
    rjb = np.asarray(rjb, float)
    rrup = np.hypot(rjb, depth)
    imts = [SA(t) if t else PGA() for t in periods]
    mu, sig, tau, phi = np.zeros((4, len(imts), len(rjb)))
    if name.startswith("Kanno"):
        for i, t in enumerate(periods):
            a, b, c, d, s = kanno_coefficients(name, t, model.kanno_coefficients)
            log10_y = a * mag + b * rrup + c - np.log10(rrup + d * 10 ** (0.5 * mag))
            mu[i] = np.log(10) * log10_y - np.log(100 * g)
            if vs30 is not None:
                # Kanno et al. (2006), Eq. 8. No anomalous path correction.
                site = instance(name).COEFFS_SITE[imts[i]]
                mu[i] += np.log(10) * (site["p"] * np.log10(vs30) + site["q"])
            sig[i] = s * np.log(10)
        return mu, sig

    gmm = instance(name)
    if name.startswith("Zhao"):
        # Lai et al. (2011), Eq. 5.15, and original total sigma, without the later residual adjustment.
        for i, t in enumerate(imts):
            c = gmm.COEFFS_ASC[t]
            mu[i] = (
                c["a"] * mag
                + c["b"] * rrup
                - np.log(rrup + c["c"] * np.exp(c["d"] * mag))
                + c["e"] * np.clip(np.asarray(depth) - 15.0, 0, 110)
                + c[zhao_site(vs30)]
                - np.log(100 * g)
            )
            if name.endswith("SInter"):
                mu[i] += gmm.COEFFS_SINTER[t]["SI"]
            elif name.endswith("SSlab"):
                s = gmm.COEFFS_SSLAB[t]
                mu[i] += s["SS"] + s["SSL"] * np.log(rrup)
            elif 45 < rake < 135:
                mu[i] += c["FR"]
            sig[i] = sd(t, Z_T, Z_STD)
    elif name == "BooreAtkinson2008":
        for i, t in enumerate(imts):
            c = gmm.COEFFS[t]
            dm = mag - c["Mh"]
            fm = c["e1"] + np.where(dm <= 0, c["e5"] * dm + c["e6"] * dm**2, c["e7"] * dm)
            r = np.hypot(rjb, c["h"])
            mu[i] = fm + (c["c1"] + c["c2"] * (mag - 4.5)) * np.log(r) + c["c3"] * (r - 1)
            sig[i] = sd(t, BA_T, BA_U)
        if vs30 is not None:
            # Preserve the unspecified mechanism in both the rock PGA driver
            # and the target motion. The soil response uses PGA in g.
            from openquake.hazardlib.gsim.atkinson_boore_2006 import (
                _get_site_amplification_linear,
                _get_site_amplification_non_linear,
            )

            pga = np.exp(motion(name, [0.0], mag, rjb, depth, rake, model)[0][0])
            velocity = np.full(len(rjb), vs30, dtype=float)
            for i, t in enumerate(imts):
                soil = gmm.COEFFS_SOIL_RESPONSE[t]
                mu[i] += _get_site_amplification_linear(velocity, soil)
                mu[i] += _get_site_amplification_non_linear(velocity, pga, soil)
    else:
        vs = vs30 if vs30 is not None else (1130.0 if name == "ChiouYoungs2008" else 1100.0)
        z1 = 40.0 if name == "ChiouYoungs2008" else np.exp(28.5 - 3.82 / 8 * np.log(vs**8 + 378.7**8))
        fields = {
            "mag": mag,
            "rake": rake,
            "dip": 90.0,
            "ztor": depth,
            "width": 0.01,
            "hypo_depth": depth,
            "rrup": rrup,
            "rjb": rjb,
            "rx": rjb,
            "ry0": 0.0,
            "rhypo": rrup,
            "repi": rjb,
            "vs30": vs,
            "vs30measured": True,
            "backarc": False,
            "z1pt0": z1,
            "z2pt5": 2.0 if name == "CampbellBozorgnia2008" else 0.6,
        }
        ctx = np.recarray(
            len(rjb), dtype=[(k, bool if isinstance(v, bool) else float) for k, v in fields.items()]
        )
        for k, v in fields.items():
            ctx[k] = v
        gmm.compute(ctx, imts, mu, sig, tau, phi)
        if name == "AbrahamsonSilva2008" and vs30 is None:
            # Inferred Vs30 dispersion at reference rock.
            m = np.clip((np.asarray(mag) - 5.0) / 2.0, 0.0, 1.0)
            for i, t in enumerate(imts):
                c = gmm.COEFFS[t]
                sig[i] = np.hypot(
                    c["s1est"] * (1 - m) + c["s2est"] * m, c["s3"] * (1 - m) + c["s4"] * m
                )
    return mu, sig
