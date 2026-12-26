#!/usr/bin/env python
"""How much do reporting revisions matter?

A. Size of revisions by lag (as-released vs final values).
B. 2014/15 forecasts from the real as-released data vs from final data.
   (2014/15 was used for early stopping, so it is not fully held out.)
C. Stress test on the test seasons: add revision errors resampled from 2009-2015
   to the recent weeks of each input history. Outcomes stay final.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from flucp import baselines, metrics, neural  # noqa: E402
from flucp.config import CALIB, TEST, TRAIN, VALID  # noqa: E402
from flucp.data import from_log, load_ilinet, make_examples, to_log  # noqa: E402
from evaluate import load_panel, wrap  # noqa: E402

LAGS = 8


def load_vintages(cal, values):
    """{(origin t, region): log-revision vector for lags 0..LAGS-1 (preliminary - final)}."""
    files = sorted((ROOT / "data/external").glob("ILI_*.csv"))
    if not files:
        sys.exit("run scripts/fetch_data.py first")
    index = {(y, w): t for t, (y, w) in enumerate(zip(cal.year, cal.week))}
    out = {}
    for f in files:
        d = pd.read_csv(f)
        d = d[d.Region.str.startswith("Region")]
        for (_, region), g in d.groupby(["Release_Week", "Region"]):
            r = int(region.split()[1]) - 1
            latest = int(g.Week.max())
            t = index[(latest // 100, latest % 100)]
            rev = np.zeros(LAGS)
            for week, val in zip(g.Week, g.Perc_Weighted_ILI):
                lag = t - index[(week // 100, week % 100)]
                if 0 <= lag < LAGS:
                    rev[lag] = to_log(val) - to_log(values[t - lag, r])
            out[(t, r)] = rev
    return out


def perturb(ex, revs):
    hist = ex.hist.copy()
    hist[:, -LAGS:] += revs[:, ::-1]
    hist = np.maximum(hist, to_log(0.0))
    return type(ex)(**{**ex.__dict__, "hist": hist})


def score(q, z):
    nq, ny = from_log(q), from_log(z)
    return {"wis": metrics.wis(nq, ny).mean(), "cov50": metrics.coverage(nq, ny, 0.5).mean(),
            "cov90": metrics.coverage(nq, ny, 0.9).mean()}


def main():
    cal, v = load_ilinet()
    vint = load_vintages(cal, v)
    tab = ROOT / "results/tables"
    R = np.stack(list(vint.values()))
    pd.DataFrame({"lag": range(LAGS), "median_abs_log_revision": np.median(np.abs(R), 0),
                  "p95_abs_log_revision": np.quantile(np.abs(R), 0.95, 0),
                  "mean_log_revision": R.mean(0)}).round(4).to_csv(
        tab / "backfill_revision_size.csv", index=False)

    train = make_examples(cal, v, TRAIN, max_sw=53, purge=True)
    valid = make_examples(cal, v, VALID)
    hybrid = [neural.train("hybrid", train, valid, s)[0] for s in range(5)]
    fns = {"persistence": baselines.Persistence().fit(cal, v).predict,
           "seasonal_ar": baselines.SeasonalAR().fit(cal, v).predict,
           "hybrid_ode": lambda e: neural.predict(hybrid, "hybrid", e)}

    # B: real vintages
    ex = make_examples(cal, v, [2014])
    have = np.array([(int(t), int(r)) in vint for t, r in zip(ex.t, ex.region)])
    ex = ex.take(have)
    revs = np.stack([vint[(int(t), int(r))] for t, r in zip(ex.t, ex.region)])
    rows = []
    for name, fn in fns.items():
        for data, e in [("final", ex), ("as_released", perturb(ex, revs))]:
            rows.append({"model": name, "inputs": data, "n": len(ex), **score(fn(e), ex.y)})
    pd.DataFrame(rows).round(4).to_csv(tab / "backfill_2014.csv", index=False)

    # C: injected revisions, forecasts for validation + calibration + test
    ex = make_examples(cal, v, VALID + CALIB + TEST)
    rng = np.random.default_rng(0)
    keys = list(vint)
    revs = np.zeros((len(ex), LAGS))
    for r in range(v.shape[1]):
        pool = np.stack([vint[k] for k in keys if k[1] == r])
        m = ex.region == r
        revs[m] = pool[rng.integers(0, len(pool), m.sum())]
    revs[np.isin(ex.season, VALID + CALIB)] = 0      # calibration uses settled data
    rows = []
    tmp = ROOT / "results/cache"
    tmp.mkdir(exist_ok=True)
    for name, fn in fns.items():
        for data, e in [("final", ex), ("revised_noise", perturb(ex, revs))]:
            path = tmp / f"bf_{name}_{data}.npz"
            np.savez(path, q=fn(e), z=ex.y, t=ex.t, region=ex.region, season=ex.season, sw=ex.sw)
            panel, _ = load_panel(path)
            variants, _ = wrap(panel)
            test = np.isin(panel.season, TEST)
            for method in ("raw", "split", "aci"):
                rows.append({"model": name, "inputs": data, "method": method,
                             **score(variants[method][test], panel.z[test])})
    pd.DataFrame(rows).round(4).to_csv(tab / "backfill_stress.csv", index=False)


if __name__ == "__main__":
    main()
