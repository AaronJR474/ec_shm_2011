"""Nine readings of the dotted SZ02 curve in Bozzoni et al. (2011), Fig. 19a.
Rows refer to the embedded 500 x 560 raster, top left at (0,0). Retain the
v0.6.0 transformation for comparison to the other digitised zone curves.
"""

from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from ec_psha_2011 import area, calculate

root = Path(__file__).resolve().parents[1]
f = pd.read_csv(root / "data/figure19.csv").query("panel=='a'")
px = np.array([120, 130, 149, 159, 169, 179, 189, 199, 217])
py = np.array([73, 76, 81, 84, 87, 91, 95, 98, 105])
x = np.polyfit(f.x_px, np.log(f.pga_g), 1)
y = np.polyfit(f.y_px, np.log(f.read_rate), 1)
g = np.exp(np.polyval(x, px))
ref = np.polyval(y, py)
np.testing.assert_allclose(np.exp(np.polyval(y, f.y_px)), f.read_rate, rtol=2e-10)
d = area.zones()
rows = []
for fam in ["A", "A_E"]:
    for tag, z in [("2011", d[2]), ("2010", replace(d[2], a=3.651, b=0.755))]:
        with patch.object(area, "zones", return_value={**d, 2: z}):
            q = calculate(
                (-61.32, 15.42), fam, periods=[0], levels=g, include_zones=[2]
            )
            pred = q.zone_rates[0, 0, 0]
        for dy in [-1, 0, 1]:
            obs = ref + dy * y[0]
            rows.extend(
                zip(
                    [fam] * len(g),
                    [tag] * len(g),
                    [dy] * len(g),
                    px,
                    py + dy,
                    g,
                    np.exp(obs),
                    pred,
                    np.log(pred) - obs,
                )
            )
df = pd.DataFrame(
    rows,
    columns=[
        "model",
        "source",
        "dy_px",
        "x_px",
        "y_px",
        "pga_g",
        "read_rate",
        "calculated_rate",
        "ln_ratio",
    ],
)
df.to_csv(root / "results/sz2_points.csv", index=False)
rms = (
    df.groupby(["model", "source", "dy_px"])
    .ln_ratio.apply(lambda a: np.sqrt(np.mean(a * a)))
    .unstack()
)
print(rms)
rms.to_csv(root / "results/sz2_rms.csv")
assert rms.xs("2011", level=1).values.max() < rms.xs("2010", level=1).values.min()
# Re-evaluate the full area curve as a control. The other fourteen zones
# cancel exactly when the two totals are differenced at a common PGA.
other = f.query('curve=="Area"')
grid = np.unique(np.r_[np.geomspace(0.01, 0.51, 70), g, other.pga_g])
q = calculate((-61.32, 15.42), "A_E", periods=[0], levels=grid)
later = q.zone_rates[q.zone_ids.index(2), 0, 0]
with patch.object(
    area, "zones", return_value={**d, 2: replace(d[2], a=3.651, b=0.755)}
):
    earlier = calculate(
        (-61.32, 15.42), "A_E", periods=[0], levels=grid, include_zones=[2]
    ).zone_rates[0, 0, 0]
total = q.annual_rates[0, 0, 0]
pd.DataFrame(
    {
        "pga_g": grid,
        "sz2_2011": later,
        "sz2_2010": earlier,
        "area_2011": total,
        "area_2010": total - later + earlier,
    }
).to_csv(root / "results/dominica.csv", index=False)
for name, array in [("later", total), ("earlier", total - later + earlier)]:
    print(
        name,
        "total area RMS ln",
        np.sqrt(
            np.mean(
                np.log(array[np.searchsorted(grid, other.pga_g)] / other.read_rate) ** 2
            )
        ),
    )
