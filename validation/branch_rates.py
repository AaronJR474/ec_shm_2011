"""Evaluate branch rates and exact local log slopes at each 2011 reference SA.

The reference level is held fixed for all three branches. Separate evaluations at
the solved branch levels and the mean-rate level check each direct inversion.
This script uses SciPy's Gaussian survival probabilities independently of the
compiled inversion and checks the stored B_E diagnostic from the selection study.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

from ec_psha_2011 import load_curves
from ec_psha_2011.ground_motion import motion
from ec_psha_2011.solve import scenarios

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
KEY = ["site", "period", "return_period"]
LABELS = ["area", "kanno", "zhao"]


def compute(name):
    q = load_curves(OUT / (name + ".npz"))
    data = pd.read_csv(HERE / "evidence/spectra_hybrid.csv")
    out = []
    for site, sel in data.groupby("site"):
        print(name, site, flush=True)
        paths = list(scenarios(q.spec, q.coords[site], q.zone_ids, q.vs30[site]))
        for period, x in sel.groupby("period"):
            j = list(q.periods_s).index(period)
            idx = [list(q.return_periods_yr).index(r) for r in x.return_period]
            interval = x.return_period.to_numpy()
            W = q.weighted_sa[site, idx, j]
            R = q.rate_uhs[site, idx, j]
            X = x.trace_g.to_numpy()
            rates = np.zeros((3, 4, len(idx)))
            slope = np.zeros((3, len(idx)))
            for b, label, m, r, h, rake, w, _ in paths:
                mu, sd = motion(label[2], [period], m, r, h, rake, q.spec)
                branch = q.branch_uhs[b, site, idx, j]
                levels = np.stack((X, W, R, branch))
                z = (mu[0] - np.log(levels[..., None])) / sd[0]
                deriv = -np.exp(-0.5 * z[0] ** 2) / (np.sqrt(2 * np.pi) * sd[0])
                p = ndtr(z)
                if b == 0:
                    norm = ndtr(3) - ndtr(-3)
                    deriv *= (abs(z[0]) < 3) / norm
                    p = np.clip((p - ndtr(-3)) / norm, 0, 1)
                rates[b] += p @ w
                slope[b] += deriv @ w
            mean = np.einsum("i,ijk->jk", q.weights, rates)
            errors = abs(np.vstack((mean[2], rates[:, 3])) * interval - 1)
            assert errors.max() < 1e-9
            frame = x.copy()
            frame["model"] = name
            frame["weighted_g"] = W
            frame["rate_g"] = R
            frame["target_rate"] = 1 / interval
            frame["rate_at_trace"] = mean[0]
            frame["Q"] = mean[0] * interval
            frame["slope"] = (q.weights @ slope) / mean[0]
            frame["effective_yr_at_weighted"] = 1 / mean[1]
            frame["max_closure_error"] = errors.max(0)
            for b, key in enumerate(LABELS):
                y = rates[b, 0]
                frame[key + "_rate"] = y
                frame[key + "_weighted_rate"] = q.weights[b] * y
                frame[key + "_Q"] = q.weights[b] * y * interval
                frame[key + "_slope"] = np.divide(slope[b], y, out=np.full_like(y, np.nan), where=y > 0)
            out.append(frame)
    return pd.concat(out)


def main():
    with threadpool_limits(limits=1, user_api="blas"):
        full = pd.concat([compute(m) for m in ("B", "B_E")], ignore_index=True)
    assert len(full) == 414
    np.testing.assert_allclose(full.Q, full.area_Q + full.kanno_Q + full.zhao_Q, rtol=1e-12)
    reference = pd.read_csv(HERE / "evidence/selected_branch_rates.csv")
    reference["site"] = reference.site.map({"Dominica": 0, "Barbados": 3, "Port of Spain": 6})
    reference = reference.rename(columns={"period_s": "period", "return_period_yr": "return_period"})
    check = full[full.model == "B_E"].merge(reference, on=KEY, validate="1:1", suffixes=("", "_old"))
    assert len(check) == 207
    for field, old in [
        ("Q", "Q_old"),
        ("area_rate", "Area_per_yr_at_pub"),
        ("kanno_rate", "WooK_per_yr_at_pub"),
        ("zhao_rate", "WooZ_per_yr_at_pub"),
    ]:
        np.testing.assert_allclose(check[field], check[old], rtol=1e-8, atol=2e-13)
    full.to_csv(OUT / "branch_rates.csv", index=False)
    print("Maximum relative closure error", full.max_closure_error.max())


if __name__ == "__main__":
    main()
