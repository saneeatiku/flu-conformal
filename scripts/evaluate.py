#!/usr/bin/env python
"""Apply conformal wrappers to every saved forecast and write result tables."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from flucp import conformal, metrics  # noqa: E402
from flucp.config import CALIB, REGIMES, TEST  # noqa: E402
from flucp.data import from_log  # noqa: E402

FC, TAB = ROOT / "results/forecasts", ROOT / "results/tables"
GRID = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
LEVELS = [0.5, 0.8, 0.9, 0.95]


def load_panel(path):
    d = np.load(path)
    order = np.lexsort((d["region"], d["t"]))
    R = len(np.unique(d["region"]))
    n = len(order) // R
    take = lambda a: a[order].reshape((n, R) + a.shape[1:])
    return conformal.Panel(take(d["q"]).astype(float), take(d["z"]), take(d["t"])[:, 0],
                           take(d["season"])[:, 0]), take(d["sw"])[:, 0]


def wis_on(panel, q, mask):
    return metrics.wis(from_log(q[mask]), from_log(panel.z[mask])).mean()


def wrap(panel):
    """All conformal variants. Step sizes are chosen on calibration seasons only."""
    cal = np.isin(panel.season, CALIB)
    out, info = {"raw": panel.q}, {}
    out["split"], _ = conformal.split(panel, CALIB)
    out["rolling"], _ = conformal.online(panel, "rolling", CALIB[0])
    warm = panel.season < CALIB[0]
    _, init = conformal.split(panel, np.unique(panel.season[warm]))
    for method in ("aci", "tracker"):
        runs = {g: conformal.online(panel, method, CALIB[0], step=g, init_Q=init)
                for g in GRID}
        best = min(GRID, key=lambda g: wis_on(panel, runs[g][0], cal))
        out[method] = runs[best][0]
        info[method] = {"step": best, "saturated": runs[best][1]["saturated"],
                        "sensitivity": {g: runs[g][0] for g in GRID}}
    return out, info


def long_frame(panel, sw, q, model, method):
    test = np.isin(panel.season, TEST)
    nq, ny = from_log(q[test]), from_log(panel.z[test])
    n, R, H = ny.shape
    idx = pd.MultiIndex.from_product([range(n), range(R), range(1, H + 1)],
                                     names=["origin", "region", "horizon"]).to_frame(index=False)
    idx["season"] = panel.season[test][idx.origin]
    idx["sw"] = sw[test][idx.origin]
    idx["model"], idx["method"] = model, method
    idx["wis"] = metrics.wis(nq, ny).ravel()
    idx["ae"] = np.abs(nq[..., metrics.MEDIAN] - ny).ravel()
    for lv in LEVELS:
        idx[f"cov{int(lv * 100)}"] = metrics.coverage(nq, ny, lv).ravel()
        idx[f"width{int(lv * 100)}"] = metrics.width(nq, lv).ravel()
    return idx


def main():
    TAB.mkdir(parents=True, exist_ok=True)
    frames, meta, sens = [], [], []
    for path in sorted(FC.glob("*.npz")):
        name = path.stem
        panel, sw = load_panel(path)
        if name.startswith("seed"):   # per-seed spread: raw forecasts only
            frames.append(long_frame(panel, sw, panel.q, name, "raw"))
            continue
        variants, info = wrap(panel)
        for method, q in variants.items():
            frames.append(long_frame(panel, sw, q, name, method))
        for method, m in info.items():
            meta.append({"model": name, "method": method, "step": m["step"],
                         "saturated": m["saturated"]})
            for g, q in m["sensitivity"].items():
                f = long_frame(panel, sw, q, name, method)
                sens.append({"model": name, "method": method, "step": g, "wis": f.wis.mean(),
                             "cov50": f.cov50.mean(), "cov90": f.cov90.mean()})
        print("evaluated", name, flush=True)

    d = pd.concat(frames, ignore_index=True)
    d["regime"] = d.season.map({s: k for k, v in REGIMES.items() for s in v})
    cols = ["wis", "ae"] + [f"{p}{int(l * 100)}" for l in LEVELS for p in ("cov", "width")]
    seeds = d[d.model.str.startswith("seed")]
    d = d[~d.model.str.startswith("seed")]
    for keys, fname in [(["model", "method"], "overall"),
                        (["model", "method", "regime"], "by_regime"),
                        (["model", "method", "horizon"], "by_horizon"),
                        (["model", "method", "regime", "horizon"], "by_regime_horizon"),
                        (["model", "method", "season"], "by_season")]:
        d.groupby(keys)[cols].mean().round(4).to_csv(TAB / f"{fname}.csv")
    seeds.groupby(["model", "regime"])[["wis", "cov50", "cov90"]].mean().round(4).to_csv(
        TAB / "seed_variability.csv")
    pd.DataFrame(meta).to_csv(TAB / "online_settings.csv", index=False)
    pd.DataFrame(sens).round(4).to_csv(TAB / "step_sensitivity.csv", index=False)

    # Uncertainty: blocks of 6 consecutive origins within a season, all regions together.
    d["block"] = d.season * 100 + (d.sw - 1) // 6
    rows = []
    for (model, method, regime), g in d.groupby(["model", "method", "regime"]):
        for col in ("wis", "cov50", "cov90"):
            m, lo, hi = metrics.block_bootstrap(g[col], g.block)
            rows.append((model, method, regime, col, m, lo, hi))
    pd.DataFrame(rows, columns=["model", "method", "regime", "metric", "mean", "lo", "hi"]
                 ).round(4).to_csv(TAB / "bootstrap_ci.csv", index=False)

    # Paired WIS differences (negative = first is better).
    pairs = [(("hybrid_ode", "raw"), ("latent_ode", "raw")),
             (("hybrid_ode", "raw"), ("seasonal_ar", "raw")),
             (("hybrid_ode", "raw"), ("persistence", "raw")),
             (("hybrid_ode", "raw"), ("seir_ar", "raw")),
             (("hybrid_ode", "split"), ("hybrid_ode", "raw")),
             (("hybrid_ode", "aci"), ("hybrid_ode", "raw")),
             (("hybrid_ode", "tracker"), ("hybrid_ode", "raw")),
             (("hybrid_ode_retrained", "raw"), ("hybrid_ode", "raw"))]
    key = ["season", "sw", "region", "horizon"]
    rows = []
    for a, b in pairs:
        fa = d[(d.model == a[0]) & (d.method == a[1])].set_index(key)
        fb = d[(d.model == b[0]) & (d.method == b[1])].set_index(key)
        diff = (fa.wis - fb.wis).rename("diff").to_frame().join(fa[["block", "regime"]])
        for regime, g in list(diff.groupby("regime")) + [("all test", diff)]:
            m, lo, hi = metrics.block_bootstrap(g["diff"], g.block)
            rows.append(("/".join(a), "/".join(b), regime, m, lo, hi))
    pd.DataFrame(rows, columns=["a", "b", "regime", "wis_diff", "lo", "hi"]
                 ).round(4).to_csv(TAB / "paired_wis.csv", index=False)


if __name__ == "__main__":
    main()
