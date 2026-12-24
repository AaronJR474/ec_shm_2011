"""ASCE/SEI 7-05, Sections 11.4.3–11.4.6, for a 5% damped horizontal spectrum.

Use mapped short-period and 1 s MCE parameters in g, a separately determined
site class and the applicable long-period transition in seconds. Neither the
study convention nor a single Vs30 establishes those inputs. This research
utility does not classify sites, select maps or check code applicability.

Example for the conditional comparison in the electronic supplement
    s = design_spectrum(1.5055, 0.423, "D", [0, 0.2, 1, 3], tl=3)
    print(s.fa, s.fv, s.design_g, s.mce_g)

The example covers T <= 3 s under the assumption TL >= 3 s. No value of TL
is assigned to Trinidad. Adapted from Aaron Rampersad's MATLAB calculation.
"""

from dataclasses import dataclass

import numpy as np

# Tables 11.4-1 and 11.4-2. Interpolate between columns and hold the end values.
_SS = (0.25, 0.50, 0.75, 1.00, 1.25)
_S1 = (0.10, 0.20, 0.30, 0.40, 0.50)
_FA = {
    "A": (0.8,) * 5,
    "B": (1.0,) * 5,
    "C": (1.2, 1.2, 1.1, 1.0, 1.0),
    "D": (1.6, 1.4, 1.2, 1.1, 1.0),
    "E": (2.5, 1.7, 1.2, 0.9, 0.9),
}
_FV = {
    "A": (0.8,) * 5,
    "B": (1.0,) * 5,
    "C": (1.7, 1.6, 1.5, 1.4, 1.3),
    "D": (2.4, 2.0, 1.8, 1.6, 1.5),
    "E": (3.5, 3.2, 2.8, 2.4, 2.4),
}


@dataclass(frozen=True)
class Spectrum:
    """Site coefficients, spectral parameters (g), times (s) and ordinates (g)."""

    fa: float
    fv: float
    sms: float
    sm1: float
    sds: float
    sd1: float
    t0: float
    ts: float
    tl: float
    periods_s: np.ndarray
    design_g: np.ndarray
    mce_g: np.ndarray


def design_spectrum(ss, s1, site_class, periods, *, tl):
    """Evaluate the ASCE 7-05 design and MCE spectra at the requested periods.

    ss and s1 are positive mapped parameters in g, before site factors.
    site_class is A through E. For Class F refer to the site-specific
    provisions. Supply one period or a vector in seconds and TL in seconds.
    A period of zero gives 0.4 SDS for the design curve. Mapped PGA is a
    separate hazard observation and does not enter these equations.
    """
    key = str(site_class).strip().upper()
    if key not in _FA:
        raise ValueError("Use A–E. Class F requires site-specific evaluation under §11.4.7.")
    ss, s1, tl = float(ss), float(s1), float(tl)
    if not np.isfinite([ss, s1, tl]).all() or min(ss, s1, tl) <= 0:
        raise ValueError("SS, S1 and TL must be finite and positive.")
    t = np.atleast_1d(np.asarray(periods, dtype=float))
    if t.ndim != 1 or not len(t) or not np.isfinite(t).all() or (t < 0).any():
        raise ValueError("Supply one or more finite, nonnegative periods in seconds.")
    fa = float(np.interp(ss, _SS, _FA[key]))
    fv = float(np.interp(s1, _S1, _FV[key]))
    sms, sm1 = ss * fa, s1 * fv
    sds, sd1 = (2 / 3) * sms, (2 / 3) * sm1
    ts = sd1 / sds
    t0 = 0.2 * ts
    if tl < ts:
        raise ValueError("TL must be at least Ts for the four ordered spectrum segments.")
    # Equations 11.4-5 to 11.4-7 and the constant-acceleration plateau.
    sa = np.full_like(t, sds)
    rise = t < t0
    sa[rise] *= 0.4 + 0.6 * t[rise] / t0
    fall = (t > ts) & (t <= tl)
    sa[fall] = sd1 / t[fall]
    long = t > tl
    sa[long] = sd1 * tl / t[long] ** 2
    return Spectrum(fa, fv, sms, sm1, sds, sd1, t0, ts, tl, t.copy(), sa, 1.5 * sa)
