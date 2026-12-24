"""Read the optional original QuakeML response into a compact magnitude list."""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import parse_qs, urlparse

root = Path(__file__).resolve().parents[1]
with (root / "data/magnitudes.csv").open("w", newline="") as out:
    writer = csv.writer(out)
    writer.writerow(["id", "magType", "mag", "agency", "preferred"])
    for ev in ET.parse(sys.argv[1]).findall(".//{*}event"):
        eid = parse_qs(urlparse(ev.get("publicID")).query)["eventid"][0]
        pref = ev.findtext("{*}preferredMagnitudeID")
        for mag in ev.findall("{*}magnitude"):
            writer.writerow(
                [
                    eid,
                    mag.findtext("{*}type"),
                    mag.findtext("{*}mag/{*}value"),
                    mag.findtext("{*}creationInfo/{*}agencyID"),
                    int(mag.get("publicID") == pref),
                ]
            )
