"""Constants and small conversion helpers shared by the package."""

import numpy as np

#: Return periods (years) used throughout the original study.
DEFAULT_RETURN_PERIODS = (95, 475, 975, 2475)

#: Spectral periods (s) of the original study; 0.0 means PGA.  (22 values, 0 - 3 s.)
STUDY_PERIODS = (
    0.0,
    0.1,
    0.15,
    0.2,
    0.25,
    0.3,
    0.35,
    0.4,
    0.45,
    0.5,
    0.6,
    0.75,
    0.9,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.0,
)

# Additional common SA period. Reference comparisons use STUDY_PERIODS.
DEFAULT_PERIODS = (0.0, 0.075, *STUDY_PERIODS[1:])

# The 60 study levels are extended by eight log-spaced levels in LEVELS for rare events.
DEFAULT_IML = np.logspace(np.log10(0.002), np.log10(4.0), 60)

EARTH_RADIUS_KM = 6371.0


def poe_to_return_period(poe, years=50.0):
    """Convert a Poisson exceedance probability to a return period.

    Parameters
    ----------
    poe : float or array
        Probability of at least one exceedance, between 0 and 1.
    years : float
        Exposure time in years.

    Returns
    -------
    float or array
        Return period in years.

    Examples
    --------
    >>> round(float(poe_to_return_period(0.10)))
    475
    """
    p = np.asarray(poe, dtype=float)
    if not np.all((p > 0) & (p < 1)) or not np.isfinite(years) or years <= 0:
        raise ValueError("Use 0 < probability < 1 and positive years")
    return -years / np.log1p(-p)


def return_period_to_poe(return_period, years=50.0):
    """Convert a return period to a Poisson exceedance probability.

    Parameters
    ----------
    return_period : float or array
        Return period in years.
    years : float
        Exposure time in years.

    Returns
    -------
    float or array
        Probability of at least one exceedance.

    Examples
    --------
    >>> round(float(return_period_to_poe(2475)), 3)
    0.02
    """
    rp = np.asarray(return_period, dtype=float)
    if not np.isfinite(rp).all() or (rp <= 0).any() or not np.isfinite(years) or years <= 0:
        raise ValueError("Return periods and years must be positive and finite")
    return -np.expm1(-years / rp)


def haversine_km(lon1, lat1, lon2, lat2):
    """Great-circle distance in km for broadcastable degree coordinates."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


LEVELS = np.r_[DEFAULT_IML, DEFAULT_IML[-1] * (DEFAULT_IML[1] / DEFAULT_IML[0]) ** np.arange(1, 9)]
ZONES = tuple(range(1, 16))
