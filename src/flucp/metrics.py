"""Interval metrics (Bracher et al., 2021) and dependence-aware bootstrap."""
import numpy as np

from .config import ALPHAS, QUANTILES


def qi(p):
    return int(np.argmin(np.abs(QUANTILES - p)))


MEDIAN = qi(0.5)


def wis(q, y):
    """Weighted interval score. q [..., 23] quantiles, y [...] observations."""
    total = 0.5 * np.abs(y - q[..., MEDIAN])
    for a in ALPHAS:
        lo, hi = q[..., qi(a / 2)], q[..., qi(1 - a / 2)]
        score = (hi - lo) + 2 / a * np.maximum(lo - y, 0) + 2 / a * np.maximum(y - hi, 0)
        total = total + a / 2 * score
    return total / (len(ALPHAS) + 0.5)


def coverage(q, y, level):
    a = 1 - level
    return ((y >= q[..., qi(a / 2)]) & (y <= q[..., qi(1 - a / 2)])).astype(float)


def width(q, level):
    a = 1 - level
    return q[..., qi(1 - a / 2)] - q[..., qi(a / 2)]


def block_bootstrap(values, blocks, n_boot=2000, seed=0, level=0.95):
    """Percentile CI of the mean, resampling whole blocks (all regions and horizons)."""
    values, blocks = np.asarray(values, float), np.asarray(blocks)
    ids, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=values)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(ids), (n_boot, len(ids)))
    means = sums[draw].sum(1) / counts[draw].sum(1)
    tail = (1 - level) / 2
    return float(values.mean()), float(np.quantile(means, tail)), float(np.quantile(means, 1 - tail))
