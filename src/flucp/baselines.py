"""Statistical baselines. Fit on training seasons only."""
import numpy as np

from .config import HORIZONS, QUANTILES, TRAIN
from .data import make_examples, to_log


def _wk(week):
    return np.minimum(week, 52)


class Persistence:
    """Random walk with symmetrised empirical h-week changes (FluSight-baseline style)."""

    def fit(self, cal, values):
        ex = make_examples(cal, values, TRAIN, max_sw=53, purge=True)
        self.q = []
        for i in range(len(HORIZONS)):
            d = ex.y[:, i] - ex.hist[:, -1]
            self.q.append(np.quantile(np.r_[d, -d], QUANTILES))
        return self

    def predict(self, ex):
        return ex.hist[:, -1][:, None, None] + np.stack(self.q)[None]


class Climatology:
    """Quantiles of training values within +/-2 weeks of the target week, per region."""

    def fit(self, cal, values):
        z = to_log(values)
        mask = cal.season.isin(TRAIN).to_numpy()
        wk = _wk(cal.week.to_numpy())
        self.table = np.zeros((53, z.shape[1], len(QUANTILES)))
        for w in range(1, 53):
            dist = np.abs(wk - w)
            near = mask & (np.minimum(dist, 52 - dist) <= 2)
            for r in range(z.shape[1]):
                self.table[w, r] = np.quantile(z[near, r], QUANTILES)
        return self

    def predict(self, ex):
        out = [self.table[(ex.week - 1 + h) % 52 + 1, ex.region] for h in HORIZONS]
        return np.stack(out, axis=1)


class SeasonalAR:
    """Harmonic seasonal mean plus a direct autoregression on the anomalies."""

    def fit(self, cal, values, ridge=1.0):
        z = to_log(values)
        mask = cal.season.isin(TRAIN).to_numpy()
        X = self._harmonics(_wk(cal.week.to_numpy()))
        self.coef = np.linalg.lstsq(X[mask], z[mask], rcond=None)[0]  # [p, regions]
        ex = make_examples(cal, values, TRAIN, max_sw=53, purge=True)
        self.beta, self.q = [], []
        for h in HORIZONS:
            A = self._design(ex, h)
            target = ex.y[:, h - 1] - self._mean(ex.week + h, ex.region)
            b = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ target)
            self.beta.append(b)
            self.q.append(np.quantile(target - A @ b, QUANTILES))
        return self

    @staticmethod
    def _harmonics(week, K=3):
        a = 2 * np.pi * np.asarray(week) / 52.0
        cols = [np.ones_like(a)]
        for k in range(1, K + 1):
            cols += [np.sin(k * a), np.cos(k * a)]
        return np.stack(cols, axis=-1)

    def _mean(self, week, region):
        return np.sum(self._harmonics((np.asarray(week) - 1) % 52 + 1) * self.coef.T[region], axis=1)

    def _design(self, ex, h):
        lags = [ex.hist[:, -1 - k] - self._mean(ex.week - k, ex.region) for k in range(3)]
        slope = self._mean(ex.week + h, ex.region) - self._mean(ex.week, ex.region)
        return np.stack([np.ones(len(ex)), *lags, slope], axis=1)

    def predict(self, ex):
        out = []
        for i, h in enumerate(HORIZONS):
            mu = self._mean(ex.week + h, ex.region) + self._design(ex, h) @ self.beta[i]
            out.append(mu[:, None] + self.q[i][None])
        return np.stack(out, axis=1)
