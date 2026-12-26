"""Conformal wrappers for quantile forecasts, applied on the log(ILI + eps) scale.

All methods adjust each central interval [lo, hi] to [lo - Q, hi + Q] using the CQR
score max(lo - z, z - hi) (Romano et al., 2019).

split    Q fixed, from the calibration seasons.
rolling  Q from the most recently *observed* scores.
aci      rolling scores with an adaptive miscoverage level (Gibbs & Candes, 2021),
         one level per region, horizon and interval.
tracker  online quantile tracking of Q (Angelopoulos et al., 2023).

Feedback is delayed: the error of an h-week forecast is used only once week t+h has
been observed. Nothing here gives a coverage guarantee under arbitrary shift at finite
sample size; see the paper.
"""
from dataclasses import dataclass

import numpy as np

from .config import ALPHAS
from .metrics import qi

LO = np.array([qi(a / 2) for a in ALPHAS])
HI = np.array([qi(1 - a / 2) for a in ALPHAS])


@dataclass
class Panel:
    """Forecasts arranged by origin and region, in time order."""
    q: np.ndarray       # [origins, regions, H, 23] log scale
    z: np.ndarray       # [origins, regions, H] log observations
    t: np.ndarray       # [origins] time index
    season: np.ndarray  # [origins]


def scores(panel):
    """[origins, regions, H, levels]"""
    z = panel.z[..., None]
    return np.maximum(panel.q[..., LO] - z, z - panel.q[..., HI])


def conformal_quantile(s, alpha):
    """Finite-sample corrected (1 - alpha) quantile of the scores."""
    s = np.sort(s)
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return s[min(max(k, 1), n) - 1]


def apply(q, Q):
    """Widen (or shrink) every interval by Q [..., levels] and keep quantiles monotone."""
    out = q.copy()
    lo, hi = q[..., LO] - Q, q[..., HI] + Q
    mid = 0.5 * (lo + hi)
    out[..., LO] = np.where(lo > hi, mid, lo)
    out[..., HI] = np.where(lo > hi, mid, hi)
    return np.sort(out, axis=-1)


def split(panel, calib_seasons):
    s = scores(panel)[np.isin(panel.season, calib_seasons)]
    H, L = s.shape[2], s.shape[3]
    Q = np.array([[conformal_quantile(s[:, :, h, l].ravel(), ALPHAS[l]) for l in range(L)]
                  for h in range(H)])
    return apply(panel.q, Q[None, None]), Q


def online(panel, method, start_season, step=0.01, window=99, init_Q=None):
    """Sequential calibration. Origins before `start_season` only seed the score buffer.

    Returns (adjusted quantiles, info). info["saturated"] is the share of ACI updates whose
    level left (0, 1); the interval is then capped at the largest/smallest recent score
    rather than made infinite.
    """
    S = scores(panel)
    n, R, H, L = S.shape
    Qused = np.zeros_like(S)
    level = np.tile(ALPHAS, (R, H, 1))
    track = np.zeros((R, H, L)) if init_Q is None else np.tile(init_Q, (R, 1, 1))
    seen = [[] for _ in range(H)]          # origin indices whose outcome is known
    nxt = [0] * H
    live = panel.season >= start_season
    saturated = total = 0
    for k in range(n):
        for h in range(H):
            while nxt[h] < k and panel.t[nxt[h]] + h + 1 <= panel.t[k]:
                j = nxt[h]
                seen[h].append(j)
                if live[j]:
                    err = (S[j, :, h] > Qused[j, :, h]).astype(float)
                    level[:, h] += step * (ALPHAS - err)
                    track[:, h] += step * (err - ALPHAS)
                nxt[h] += 1
        if not live[k]:
            continue
        if method == "tracker":
            Qused[k] = track
            continue
        for h in range(H):
            buf = np.sort(S[seen[h][-window:], :, h].reshape(-1, L), axis=0)
            m = len(buf)
            if m == 0:
                raise ValueError("no observed scores: include a warm-up season")
            a = level[:, h] if method == "aci" else np.tile(ALPHAS, (R, 1))
            saturated += int(((a <= 0) | (a >= 1)).sum())
            total += a.size
            idx = np.clip(np.ceil((m + 1) * (1 - a)).astype(int), 1, m) - 1
            Qused[k, :, h] = buf[idx, np.arange(L)]
    out = panel.q.copy()
    out[live] = apply(panel.q[live], Qused[live])
    return out, {"saturated": saturated / max(total, 1), "Q": Qused}
