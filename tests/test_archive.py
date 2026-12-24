"""Cross-check every archived example and the six study comparisons and two rate comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ec_psha_2011 import load_curves

OUT = Path(__file__).resolve().parents[1] / "validation/results"


def test_published_scores():
    from validation.validate import reference_frame

    left = reference_frame(load_curves(OUT / "B.npz"))
    right = reference_frame(load_curves(OUT / "B_E.npz"))
    keys = ["site", "period", "return_period"]
    data = left.merge(right, on=keys, validate="1:1")
    scores = pd.read_csv(OUT / "scores.csv").query("site=='all'")
    assert scores.rms_ln.round(4).tolist() == [
        0.0570,
        0.0813,
        0.0637,
        0.0507,
        0.0765,
        0.0544,
        0.0771,
        0.0659,
    ]
    for row in scores.itertuples():
        source, column = ("2010", "early_g") if row.benchmark == 2010 else ("hybrid", "trace_g")
        ref = pd.read_csv(OUT.parent / "evidence" / f"spectra_{source}.csv")
        x = ref.merge(data, how="left", on=keys, validate="1:1")
        assert len(x) == row.n and x[row.model + "_g"].notna().all()
        assert np.sqrt(np.mean(np.log(x[row.model + "_g"] / x[column]) ** 2)) == pytest.approx(
            row.rms_ln
        )


@pytest.mark.parametrize("suffix", ["", "_rate"])
def test_example_outputs(suffix):
    s = pd.read_csv(OUT / "deaggregation.csv")
    assert len(s) == 12
    for row in s.itertuples():
        file = OUT / "deaggregation" / f"{row.model}_site{row.site}{suffix}"
        with np.load(file.with_suffix(".npz"), allow_pickle=False) as d:
            x = d["rates"]
            assert (x >= 0).all() and x.shape == (40, 120, 34)
            assert x.sum() == pytest.approx(d["total_rate"], rel=1e-12)
            assert x.sum() == pytest.approx(1 / 2475 if suffix else row.rate, rel=1e-10)
            assert str(d["basis"]) == ("rate" if suffix else "weighted_sa")
            df = pd.read_csv(file.with_suffix(".csv"))
            assert df.rate.sum() == pytest.approx(x.sum(), abs=1e-13)
            assert df.fraction.sum() == pytest.approx(1.0)
            if row.model.startswith("A"):
                assert x[:, :, d["epsilon_edges"][:-1] >= 3].sum() == 0.0


def test_consistent_model_metadata():
    """Catch stale XML descriptions, zone labels, and missing input files in installed wheels."""
    import json

    from ec_psha_2011 import MODELS, load_model, zone_table
    from ec_psha_2011.models import SOURCE

    labels = zone_table().set_index("zone").name.to_dict()
    geo = json.loads((SOURCE / "source_zones.geojson").read_text(encoding="utf-8"))
    assert {f["properties"]["zone"]: f["properties"]["name"] for f in geo["features"]} == labels
    for name in MODELS:
        spec = load_model(name)
        if spec.hybrid:
            assert spec.background_seismicity
            assert "including background seismicity" in spec.description
            area = load_model(spec.area_name)
            assert (area.kanno_coefficients, area.sz1) == (spec.kanno_coefficients, spec.sz1)
