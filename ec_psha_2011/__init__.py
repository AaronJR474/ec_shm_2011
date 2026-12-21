"""Eastern Caribbean seismic hazard and deaggregation."""

from .constants import (
    DEFAULT_PERIODS,
    DEFAULT_RETURN_PERIODS,
    STUDY_PERIODS,
    poe_to_return_period,
    return_period_to_poe,
)
from .deaggregation import Deaggregation, deaggregate
from .hazard import Hazard, calculate, load_curves
from .models import MODELS, load_model, zone_table
from .storage import load_deaggregations, save_deaggregations

__all__ = [
    "DEFAULT_PERIODS",
    "DEFAULT_RETURN_PERIODS",
    "MODELS",
    "STUDY_PERIODS",
    "Deaggregation",
    "Hazard",
    "calculate",
    "deaggregate",
    "load_curves",
    "load_deaggregations",
    "load_model",
    "poe_to_return_period",
    "return_period_to_poe",
    "save_deaggregations",
    "zone_table",
]

__version__ = "0.5.0rc1"
