# Data

## raw/ILINet_regions.csv
CDC FluView ILINet export for the 10 HHS regions, 1997 week 40 to 2026 week 45.
Taken from a public mirror, not downloaded directly from CDC:
https://github.com/andrewhash/ads506-flu-forecasting (commit d43565efe856e321730e242be145f7540afe682f)

SHA-256: 1d2063fede703162e7f330f94ff37ad8eef8c8314b17afac3fa50b72ddc36e68

Check: compared with an independent snapshot archive (2009-2015, latest release of each week),
median absolute difference 0.008 ILI points, correlation 0.997.
Before publishing results, re-download from CDC FluView Interactive and confirm they agree.

## external/ (not committed)
As-released snapshots: run `python scripts/fetch_data.py`.
Source: https://github.com/craigjmcgowan/Influenza-Backfill (GPL-3.0).
