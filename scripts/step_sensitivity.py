#!/usr/bin/env python
"""POST HOC: hybrid-ODE coverage by regime for every adaptation step size."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from evaluate import GRID, load_panel  # noqa: E402
from flucp import conformal, metrics  # noqa: E402
from flucp.config import CALIB, REGIMES, VALID  # noqa: E402
from flucp.data import from_log  # noqa: E402

panel, _ = load_panel(ROOT / "results/forecasts/hybrid_ode.npz")
_, init = conformal.split(panel, VALID)
rows = []
for method in ("aci", "tracker"):
    for g in GRID:
        q, _ = conformal.online(panel, method, CALIB[0], step=g, init_Q=init)
        for regime, seasons in REGIMES.items():
            k = np.isin(panel.season, seasons)
            nq, ny = from_log(q[k]), from_log(panel.z[k])
            rows.append(("hybrid_ode", method, g, regime, metrics.wis(nq, ny).mean(),
                         metrics.coverage(nq, ny, 0.5).mean(), metrics.coverage(nq, ny, 0.9).mean()))
pd.DataFrame(rows, columns=["model", "method", "step", "regime", "wis", "cov50", "cov90"]
             ).round(4).to_csv(ROOT / "results/tables/step_sensitivity_by_regime.csv", index=False)
