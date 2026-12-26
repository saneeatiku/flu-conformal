"""Load ILINet and build leakage-free forecasting examples."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EPS, HIST, HORIZONS, MAX_ORIGIN_WEEK

ROOT = Path(__file__).resolve().parents[2]


def to_log(y):
    return np.log(np.asarray(y, float) + EPS)


def from_log(z):
    return np.clip(np.exp(z) - EPS, 0.0, None)


def load_ilinet(path=ROOT / "data/raw/ILINet_regions.csv"):
    """Return (frame, matrix[T, regions]) with one row per MMWR week."""
    d = pd.read_csv(path, skiprows=1)
    d["region"] = d["REGION"].str.replace("Region ", "").astype(int)
    d = d.rename(columns={"YEAR": "year", "WEEK": "week", "% WEIGHTED ILI": "ili"})
    wide = d.pivot(index=["year", "week"], columns="region", values="ili").sort_index()
    cal = wide.index.to_frame(index=False)
    cal["season"] = np.where(cal.week >= 40, cal.year, cal.year - 1)
    cal["sw"] = cal.groupby("season").cumcount() + 1
    # The first season in the file is complete from week 40, so sw is correct throughout.
    return cal, wide.to_numpy(float)


@dataclass
class Examples:
    hist: np.ndarray    # [n, HIST] log ILI ending at the origin (inclusive)
    y: np.ndarray       # [n, H]   log ILI at origin + h (NaN if unobserved)
    region: np.ndarray  # 0..9
    t: np.ndarray       # time index of origin
    season: np.ndarray  # season of origin
    sw: np.ndarray      # season week of origin
    week: np.ndarray    # MMWR week of origin

    def __len__(self):
        return len(self.t)

    def take(self, mask):
        return Examples(**{k: v[mask] for k, v in self.__dict__.items()})


def make_examples(cal, values, seasons, max_sw=MAX_ORIGIN_WEEK, purge=False):
    """Examples whose origin lies in `seasons`.

    purge=True also requires every target to stay inside `seasons` (used for training,
    so that no training target leaks into validation or later).
    """
    seasons = set(seasons)
    z = to_log(values)
    T, R = z.shape
    H = max(HORIZONS)
    rows = []
    for t in range(HIST - 1, T):
        if cal.season[t] not in seasons or cal.sw[t] > max_sw or t + H >= T:
            continue
        if purge and cal.season[t + H] not in seasons:
            continue
        for r in range(R):
            rows.append((t, r))
    t = np.array([a for a, _ in rows])
    r = np.array([b for _, b in rows])
    hist = np.stack([z[a - HIST + 1:a + 1, b] for a, b in rows])
    y = np.stack([z[t + h, r] for h in HORIZONS], axis=1)
    return Examples(hist, y, r, t, cal.season.to_numpy()[t], cal.sw.to_numpy()[t],
                    cal.week.to_numpy()[t])
