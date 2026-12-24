"""Check that the user-facing functions explain their inputs and that the examples run."""

import doctest
import inspect

import pytest

import ec_psha_2011 as ec
from ec_psha_2011 import (
    constants,
    deaggregation,
    grid,
    hazard,
    models,
    plotting,
    regional,
    regional_export,
    storage,
)

FUNCTIONS = [
    *(getattr(ec, name) for name in ec.__all__ if inspect.isfunction(getattr(ec, name))),
    grid.land_grid,
    grid.outlines,
    grid.read_grid,
    grid.save_grid,
    grid.select_sites,
    regional.deaggregate_grid,
    regional.nearest_site,
    regional.read_site,
    regional.run_grid,
    regional_export.export_figures,
    regional_export.export_region,
    regional_export.export_web,
    *(
        f
        for _, f in inspect.getmembers(plotting, inspect.isfunction)
        if f.__module__ == plotting.__name__
    ),
]


@pytest.mark.parametrize(
    "function", [f for f in FUNCTIONS if not f.__name__.startswith("_")], ids=lambda f: f.__name__
)
def test_inputs_are_documented(function):
    doc = inspect.getdoc(function)
    body = doc.split("Parameters\n----------\n")[1].split("\n\n")[0]
    listed = {
        name.strip(" *")
        for line in body.splitlines()
        if line[:1].strip() and " : " in line
        for name in line.split(" : ")[0].split(",")
    }
    assert listed == set(inspect.signature(function).parameters)
    assert "Returns\n-------" in doc or "Yields\n------" in doc
    assert "Examples\n--------" in doc


@pytest.mark.parametrize(
    "module",
    [constants, deaggregation, grid, hazard, models, plotting, regional, regional_export, storage],
    ids=lambda m: m.__name__.split(".")[-1],
)
def test_examples(module):
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.failed == 0
