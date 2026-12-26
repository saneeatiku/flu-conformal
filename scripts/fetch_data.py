#!/usr/bin/env python
"""Download the as-released ILINet snapshots used by backfill.py (pinned commit).

The source repository (craigjmcgowan/Influenza-Backfill) is GPL-3.0, so its files are
fetched on demand and are not redistributed here.
"""
from pathlib import Path
from urllib.request import urlretrieve

COMMIT = "1842403ea3f33796ed3461fc4a978ec630cd5e3f"
BASE = f"https://raw.githubusercontent.com/craigjmcgowan/Influenza-Backfill/{COMMIT}/Data"
OUT = Path(__file__).resolve().parents[1] / "data/external"

OUT.mkdir(parents=True, exist_ok=True)
for y in range(2009, 2015):
    name = f"ILI_{y}_{y + 1}.csv"
    urlretrieve(f"{BASE}/{name}", OUT / name)
    print("fetched", name)
