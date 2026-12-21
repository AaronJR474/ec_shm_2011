"""Evaluate Figure 19 in Bozzoni et al. (2011) at the actual traced PGA values."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ec_psha_2011 import calculate, load_model

HERE = Path(__file__).resolve().parent


def main():
    refs = pd.read_csv(HERE / "evidence/figure19.csv")
    levels = np.unique(refs.pga_g.to_numpy())
    rows = []
    for label, model in [
        ("B", load_model("B")),
        ("B_E", load_model("B_E")),
        ("B_E no event screen", replace(load_model("B_E"), screen_events=False)),
    ]:
        q = calculate((-61.32, 15.42), model, periods=[0], levels=levels)
        data = {"Zhao": q.woo_by_depth[1, :, 0, 0].sum(0), "Zhao shallow": q.woo_by_depth[1, 0, 0, 0]}
        if label != "B_E no event screen":
            data.update(
                {
                    "Area": q.annual_rates[0, 0, 0],
                    **{f"SZ{n}": q.zone_rates[q.zone_ids.index(n), 0, 0] for n in (1, 4, 5)},
                }
            )
        for group, values in data.items():
            pts = refs.loc[refs.curve == group].copy()
            pts["model"] = model.area_name if group.startswith(("SZ", "Area")) else label
            pts["pred_rate"] = values[np.searchsorted(levels, pts.pga_g)]
            pts["ln_ratio"] = np.log(pts.pred_rate / pts.read_rate)
            rows.append(pts)
    frame = pd.concat(rows)
    assert np.isfinite(frame.ln_ratio).all()
    frame.to_csv(HERE / "results/dominica_pga.csv", index=False)
    print(frame.groupby(["model", "curve"]).ln_ratio.apply(lambda x: np.sqrt((x**2).mean())))


if __name__ == "__main__":
    main()
