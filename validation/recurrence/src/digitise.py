"""Optionally re-extract the Fig. 5.9 vector markers from Lai et al. (2011).

Use PyMuPDF and supply the path to Lai et al. (2011) as the sole argument.
The distributed marker table allows the analysis without that file.
"""

import csv
import sys
from pathlib import Path

import fitz

f = fitz.open(sys.argv[1])
with (Path(__file__).resolve().parents[1] / "data/fig59.csv").open(
    "w", newline=""
) as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "zone",
            "class_centre",
            "x_pt",
            "y_pt",
            "top_pt",
            "bottom_pt",
            "high_log",
            "marker_log",
        ]
    )
    for page, ids in [
        (108, [1, 2, 3, 4, 6, 5]),
        (109, list(range(7, 13))),
        (110, [13, 15, 14]),
    ]:
        drawings = f[page].get_drawings()
        frames = [
            v["rect"]
            for v in drawings
            if v["rect"].width > 102 and 58 < v["rect"].height < 95
        ]
        assert len(frames) == len(ids)
        for i, frame in zip(ids, frames):
            high = 0.5 if i in [1, 2, 4, 6] else 0.0
            data = [
                k["rect"]
                for k in drawings
                if k["fill"]
                and 2 < k["rect"].width < 5
                and k["fill"][0] == 0
                and k["rect"].intersects(frame)
            ]
            dx = 0.25 if i == 1 else 0.5
            for j, mark in enumerate(sorted(data, key=lambda a: a.x0)):
                x, y = (mark.x0 + mark.x1) / 2, (mark.y0 + mark.y1) / 2
                v = high - (high + 4) * (y - frame.y0) / frame.height
                writer.writerow(
                    [i, 4.5 + (j + 0.5) * dx, x, y, frame.y0, frame.y1, high, v]
                )
