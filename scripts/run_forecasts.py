#!/usr/bin/env python
"""Fit every model on the training seasons and save raw quantile forecasts.

Output: results/forecasts/<model>.npz  (q: [n, 4, 23] log scale, plus index arrays)
To add your own model, save an npz with the same keys; evaluate.py picks it up.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flucp import baselines, neural, seir  # noqa: E402
from flucp.config import CALIB, TEST, TRAIN, VALID  # noqa: E402
from flucp.data import load_ilinet, make_examples  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results/forecasts"


def save(name, q, ex):
    np.savez_compressed(OUT / f"{name}.npz", q=q.astype(np.float32), z=ex.y, t=ex.t,
                        region=ex.region, season=ex.season, sw=ex.sw)
    print("saved", name, q.shape, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--only", default="stats,seir,neural,retrain")
    ap.add_argument("--kinds", default="latent,hybrid")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cal, v = load_ilinet()
    ex = make_examples(cal, v, VALID + CALIB + TEST)
    train = make_examples(cal, v, TRAIN, max_sw=53, purge=True)
    valid = make_examples(cal, v, VALID)
    parts = args.only.split(",")
    t0 = time.time()

    if "stats" in parts:
        for name, cls in [("persistence", baselines.Persistence),
                          ("climatology", baselines.Climatology),
                          ("seasonal_ar", baselines.SeasonalAR)]:
            save(name, cls().fit(cal, v).predict(ex), ex)

    if "seir" in parts:
        plain, anchored = seir.SEIR().fit(cal, v).predict(ex)
        save("seir", plain, ex)
        save("seir_ar", anchored, ex)
        print(f"SEIR done {time.time() - t0:.0f}s", flush=True)

    if "neural" in parts:
        for kind in args.kinds.split(","):
            models = []
            for s in range(args.seeds):
                p, log = neural.train(kind, train, valid, s)
                models.append(p)
                print(f"{kind} seed {s}: valid NLL {log[:, 2].min():.4f}, "
                      f"{len(log)} epochs, {time.time() - t0:.0f}s", flush=True)
                q1 = neural.predict([p], kind, ex)
                save(f"seed{s}_{kind}ode", q1, ex)
            save(f"{kind}_ode", neural.predict(models, kind, ex), ex)

    if "retrain" in parts:
        # Rolling origin: before test season S, train on <= S-2 and early-stop on S-1.
        # Each season is cached, so an interrupted run resumes where it stopped.
        cache = OUT.parent / "cache"
        cache.mkdir(exist_ok=True)
        chunks, order = [], []
        for season in TEST:
            mask = ex.season == season
            path = cache / f"retrained_{season}.npy"
            if not path.exists():
                tr = make_examples(cal, v, range(2003, season - 1), max_sw=53, purge=True)
                va = make_examples(cal, v, [season - 1])
                models = [neural.train("hybrid", tr, va, s)[0] for s in range(3)]
                np.save(path, neural.predict(models, "hybrid", ex.take(mask)))
                print(f"retrained for {season}: {time.time() - t0:.0f}s", flush=True)
            chunks.append(np.load(path))
            order.append(np.flatnonzero(mask))
        # Warm-up and calibration seasons keep the frozen model's forecasts.
        frozen = np.load(OUT / "hybrid_ode.npz")["q"].copy()
        frozen[np.concatenate(order)] = np.concatenate(chunks)
        save("hybrid_ode_retrained", frozen, ex)


if __name__ == "__main__":
    main()
