"""Compare published and class-edge recurrence with and without Kanno's site term.

Run in one process with the default ec_psha_2011 0.6.1 inputs. Changes are
temporary in-memory substitutions local to the context manager. The A branches
of B and B_E are the respective A and A_E solutions, before hybrid weighting.
"""

from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from ec_psha_2011 import area, calculate, ground_motion, integrate, load_model, solve
from scipy.special import ndtr

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"
SITES = {0: (-61.32, 15.42), 3: (-59.57, 13.12), 6: (-61.50, 10.65)}
KEY = ["site", "return_period", "period"]
CTRL = pd.read_csv(ROOT / "data/direct_control.csv")
Z = area.zones()
RATIOS = {i: 10 ** (-s.b * (0.125 if i == 1 else 0.25)) for i, s in Z.items()}
EDGE = {i: replace(s, a=s.a + np.log10(RATIOS[i])) for i, s in Z.items()}


def k760(name, periods, mag, rjb, depth, rake, model, vs30=None):
    """Change Kanno only, in the area, Woo kernel and Woo background."""
    assert vs30 is None
    v = 760.0 if name.startswith("Kanno") else None
    return ground_motion.motion(name, periods, mag, rjb, depth, rake, model, v)


def check_closure(frame, family, use_k, site):
    """Independently integrate PGA, 0.2s and 1s at all four return periods.

    Apply the recurrence adjustment to unmodified scenario weights. This
    avoids using the shifted zone intercept or the Newton solver for this check.
    """
    spec = load_model(family)
    ts = [0.0, 0.2, 1.0]
    cols = ["A_g", "K_g", "Z_g", "uhs_g", "weighted_sa_g"]
    sub = frame.loc[(frame.site == site) & frame.period.isin(ts)].sort_values(
        ["period", "return_period"]
    )
    x = np.log(sub[cols].values).reshape(3, 4, 5)
    targets = np.array([95, 475, 975, 2475])[None, :]
    assert np.array_equal(
        sub.return_period.values.reshape(3, 4), np.tile(targets, (3, 1))
    )
    accum = np.zeros((2, 3, 3, 4, 5))
    tail = ndtr(-3.0)
    for j, label, m, r, h, rake, w, _ in solve.scenarios(
        spec, SITES[site], spec.zone_ids, None
    ):
        u, sd = ground_motion.motion(label[2], ts, m, r, h, rake, spec, None)
        if use_k and label[2].startswith("Kanno"):
            co = (
                pd.read_csv(ROOT / "data/kanno_reference.csv")
                .set_index("period")
                .loc[ts]
            )
            u += np.log(co.factor_760.to_numpy())[:, None]
        ratio = RATIOS[int(label[1][2:])] if j == 0 else 1.0
        for k in range(3):
            for col in (j, 3, 4):
                prob = ndtr((u[k, :, None] - x[k, :, col]) / sd[k, :, None])
                if j == 0:
                    prob = np.clip((prob - tail) / (1 - 2 * tail), 0, 1)
                v = w @ prob
                accum[0, j, k, :, col] += v
                accum[1, j, k, :, col] += v * ratio
    a = accum[int(frame.recurrence.iloc[0] == "edge")]
    mu = np.einsum("b,btij->tij", spec.weights, a)
    rows = []
    for k, t in enumerate(ts):
        for i, rp in enumerate(targets[0]):
            vals = [a[b, k, i, b] * rp - 1 for b in range(3)]
            vals += [
                mu[k, i, 3] * rp - 1,
                mu[k, i, 4] * sub.effective_years.iloc[k * 4 + i] - 1,
            ]
            rows.append([family, site, frame.recurrence.iloc[0], use_k, t, rp, *vals])
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    for fam in ["B_E", "B"]:
        for use_k in [False, True]:
            case = f"{fam}-full-{int(fam == 'B_E')}-0-{'K760' if use_k else 'study'}"
            base = CTRL.loc[
                CTRL.case == case,
                KEY
                + ["A_g", "K_g", "Z_g", "weighted_sa_g", "uhs_g", "effective_years"],
            ].copy()
            base = base.sort_values(KEY).reset_index(drop=True)
            assert len(base) == 276
            print("Direct inversion", case, flush=True)
            with ExitStack() as stack:
                stack.enter_context(patch.object(area, "zones", return_value=EDGE))
                if use_k:
                    for mod in (area, integrate, solve):
                        stack.enter_context(patch.object(mod, "motion", k760))
                q = calculate(list(SITES.values()), fam, workers=1)
                a, k, z = q.branch_uhs
                site, r, t = np.indices(a.shape).reshape(3, -1)
                change = (
                    pd.DataFrame(
                        {
                            "site": np.array(list(SITES))[site],
                            "return_period": q.return_periods_yr[r],
                            "period": q.periods_s[t],
                            "A_g": a.ravel(),
                            "K_g": k.ravel(),
                            "Z_g": z.ravel(),
                            "weighted_sa_g": q.weighted_sa.ravel(),
                            "uhs_g": q.rate_uhs.ravel(),
                            "effective_years": q.effective_return_period_yr.ravel(),
                        }
                    )
                    .sort_values(KEY)
                    .reset_index(drop=True)
                )
            np.testing.assert_allclose(base[KEY], change[KEY])
            np.testing.assert_allclose(
                base[["K_g", "Z_g"]], change[["K_g", "Z_g"]], rtol=1e-9
            )
            assert (change.A_g < base.A_g).all() and (change.uhs_g < base.uhs_g).all()
            for group, frame in (("published", base), ("edge", change)):
                frame["family"] = fam
                frame["recurrence"] = group
                frame["kanno"] = "K760" if use_k else "study"
                np.testing.assert_allclose(
                    frame.weighted_sa_g,
                    frame[["A_g", "K_g", "Z_g"]].values @ [0.65, 0.15, 0.20],
                    rtol=1e-12,
                )
            rows.extend([base, change])
            pd.concat(rows).to_csv(
                OUT / "factorial.csv", index=False, float_format="%.15g"
            )
            print("Checked Woo branches", abs(base.K_g - change.K_g).max(), flush=True)
    checks = []
    for df in rows:
        for site in SITES:
            checks.extend(
                check_closure(df, df.family.iloc[0], df.kanno.iloc[0] == "K760", site)
            )
    checks = pd.DataFrame(
        checks,
        columns=[
            "family",
            "site",
            "recurrence",
            "K760",
            "period",
            "return_period",
            "area",
            "K",
            "Z",
            "mean",
            "effective",
        ],
    )
    checks.to_csv(OUT / "closure.csv", index=False)
    print(checks.iloc[:, -5:].abs().max())
    assert checks.iloc[:, -5:].abs().max().max() < 1e-8


if __name__ == "__main__":
    main()
