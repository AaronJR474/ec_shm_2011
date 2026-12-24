"""Tabulated coefficients and independent shape checks for ASCE/SEI 7-05."""

import numpy as np
import pytest

from tools.asce705_de import design_spectrum


@pytest.mark.parametrize(
    "site,fa,fv",
    [
        ("A", [0.8] * 5, [0.8] * 5),
        ("B", [1.0] * 5, [1.0] * 5),
        ("C", [1.2, 1.2, 1.1, 1, 1], [1.7, 1.6, 1.5, 1.4, 1.3]),
        ("D", [1.6, 1.4, 1.2, 1.1, 1], [2.4, 2, 1.8, 1.6, 1.5]),
        ("E", [2.5, 1.7, 1.2, 0.9, 0.9], [3.5, 3.2, 2.8, 2.4, 2.4]),
    ],
)
def test_tables(site, fa, fv):
    for i in range(1, 10):
        k = (i - 1) // 2
        s = design_spectrum((i + 1) / 8, (i + 1) / 20, site, 0, tl=5)
        n = k + 1 if i % 2 else k + 2
        np.testing.assert_allclose([s.fa, s.fv], [np.mean(fa[k:n]), np.mean(fv[k:n])])
    for x, j in [(0.05, 0), (2.0, -1)]:
        s = design_spectrum(x, x, site.lower(), 0, tl=5)
        np.testing.assert_allclose([s.fa, s.fv], [fa[j], fv[j]])


def test_shape():
    s = design_spectrum(1.5, 0.75, "B", [0, 0.05, 0.1, 0.2, 0.5, 1, 3, 6], tl=3)
    np.testing.assert_allclose([s.t0, s.ts, s.sds, s.sd1], [0.1, 0.5, 1, 0.5])
    np.testing.assert_allclose(s.design_g, [0.4, 0.7, 1, 1, 1, 0.5, 1 / 6, 1 / 24])
    np.testing.assert_allclose(s.mce_g, 1.5 * s.design_g)


def test_port_and_matlab_example():
    d = design_spectrum(1.5055, 0.423, "D", [0, 0.2, 1], tl=3)
    np.testing.assert_allclose([d.fa, d.fv, d.sms, d.sm1], [1, 1.577, 1.5055, 0.667071])
    np.testing.assert_allclose(d.design_g, [0.4 * 1.5055 * 2 / 3, 1.5055 * 2 / 3, 0.444714])
    e = design_spectrum(1.369, 0.914, "E", [0, 0.2, 1], tl=3)
    np.testing.assert_allclose([e.fa, e.fv, e.sms, e.sm1], [0.9, 2.4, 1.2321, 2.1936])
    assert e.design_g[1] < e.sds and e.design_g[2] == e.sds


@pytest.mark.parametrize(
    "ss,s1,k,t,tl",
    [
        (0, 1, "B", 1, 4),
        (1, -1, "B", 1, 4),
        (1, 1, "F", 1, 4),
        (1, 1, "D", 1, 0.1),
        (1, 1, "C", [-0.1], 4),
        (1, 1, "D", [], 4),
        (np.nan, 1, "A", 0, 4),
        (1, 1, "B", np.inf, 4),
    ],
)
def test_invalid(ss, s1, k, t, tl):
    with pytest.raises(ValueError):
        design_spectrum(ss, s1, k, t, tl=tl)
