"""Summarise the four direct calculations without mixing rates and ordinates."""

from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
out = root / "results"
data = root / "data"
keys = ["site", "return_period", "period"]


def main():
    df = pd.read_csv(out / "factorial.csv")
    assert (
        len(df) == 2208
        and not df.duplicated(["family", "recurrence", "kanno", *keys]).any()
    )
    df["case"] = np.where(df.kanno == "K760", 2, 0) + (df.recurrence == "edge") * 1
    assert np.allclose(
        df.groupby(["family", *keys]).Z_g.agg(lambda x: x.max() - x.min()), 0, atol=1e-9
    )
    rows = []
    for fam, sub in df.groupby("family"):
        for model, cols in [
            ("A" + fam[1:], {"UHS": "A_g"}),
            (fam, {"UHS": "uhs_g", "weighted": "weighted_sa_g"}),
        ]:
            for prod, col in cols.items():
                frame = sub.pivot(index=keys, columns="case", values=col).reset_index()
                frame.columns = keys + ["historical", "edge", "k760", "both"]
                frame["model"] = model
                frame["product"] = prod
                frame["edge_change_pct"] = 100 * (frame.edge / frame.historical - 1)
                frame["k760_change_pct"] = 100 * (frame.k760 / frame.historical - 1)
                frame["both_change_pct"] = 100 * (frame.both / frame.historical - 1)
                frame["interaction_ln"] = np.log(
                    frame.both * frame.historical / (frame.edge * frame.k760)
                )
                frame["interaction_g"] = (
                    frame.both - frame.edge - frame.k760 + frame.historical
                )
                rows.append(frame)
    scores = []
    results = pd.concat(rows)
    results.to_csv(out / "effects.csv", index=False, float_format="%.12g")
    for name, ref, col in [
        ("2010", "spectra_2010", "early_g"),
        ("2011", "spectra_hybrid", "trace_g"),
    ]:
        obs = pd.read_csv(data / (ref + ".csv"))
        for (label, prod), a in results.groupby(["model", "product"]):
            if name == "2010" and label.startswith("B"):
                continue
            v = obs.merge(a, on=keys, validate="one_to_one")
            assert len(v) == len(obs)
            for site, f in [("all", v), *v.groupby("site")]:
                for n in ["historical", "edge", "k760", "both"]:
                    d = f[n] - f[col]
                    l = np.log(f[n] / f[col])
                    scores.append(
                        [
                            label,
                            prod,
                            name,
                            site,
                            n,
                            len(f),
                            np.sqrt(np.mean(l**2)),
                            l.mean(),
                            np.abs(d).max(),
                            (np.abs(d) <= 0.01).sum(),
                        ]
                    )
    sc = pd.DataFrame(
        scores,
        columns=[
            "model",
            "product",
            "reference",
            "site",
            "case",
            "n",
            "rms_ln",
            "bias_ln",
            "max_abs_g",
            "within_001g",
        ],
    )
    sc.to_csv(out / "scores.csv", index=False, float_format="%.12g")
    print(
        sc[sc.site == "all"]
        .pivot(index=["reference", "model", "product"], columns="case", values="rms_ln")
        .round(5)
    )
    print(
        results.query('period==0.2 and return_period==2475 and product=="UHS"')
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
