"""Season-by-season SEIR fitted at every forecast origin (MAP + Laplace).

Parameters theta = log(R, I0, rho, background). Latent and infectious periods are fixed.
ILI% = background + rho * weekly incidence fraction * 100. Priors come from fits to
complete training seasons (empirical Bayes).
"""
import numpy as np

from .config import EPS, HORIZONS, QUANTILES, TRAIN
from .data import to_log

SIGMA, GAMMA, SUB = 7 / 2.0, 7 / 3.0, 7   # per week; daily Euler steps
NAMES = ("log_R", "log_I0", "log_rho", "log_background")


def simulate(theta, n_weeks):
    """theta [K, 4] -> log(ILI + EPS) [K, n_weeks]."""
    R, i0, rho, bg = np.exp(np.atleast_2d(theta)).T
    beta = R * GAMMA
    i = i0.copy()
    e = i0.copy()
    s = 1.0 - i - e
    out = np.empty((len(R), n_weeks))
    dt = 1.0 / SUB
    for w in range(n_weeks):
        inc = 0.0
        for _ in range(SUB):
            new = np.minimum(beta * s * i * dt, s)
            onset = SIGMA * e * dt
            s = s - new
            e = e + new - onset
            i = i + onset - GAMMA * i * dt
            inc = inc + onset
        out[:, w] = np.log(bg + 100 * rho * inc + EPS)
    return out


def fit(z, prior_mean, prior_sd, theta0, obs_sd, iters=25):
    """Levenberg-Marquardt on the negative log posterior. Returns (theta, cov)."""
    n = len(z)
    theta = theta0.copy()
    lam = 1e-2

    def resid(sim, th):
        return np.concatenate([(sim - z[None]) / obs_sd, (th - prior_mean) / prior_sd], axis=1)

    h = 1e-4
    for _ in range(iters):
        batch = np.vstack([theta, theta + h * np.eye(4)])
        r = resid(simulate(batch, n), batch)
        r0, J = r[0], (r[1:] - r[0]).T / h
        JtJ, g = J.T @ J, J.T @ r0
        step = -np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ) + 1e-9), g)
        cand = np.clip(theta + np.clip(step, -1, 1), prior_mean - 5 * prior_sd,
                       prior_mean + 5 * prior_sd)
        rc = resid(simulate(cand[None], n), cand[None])[0]
        if rc @ rc < r0 @ r0:
            done = r0 @ r0 - rc @ rc < 1e-4
            theta, lam = cand, lam / 3
            if done:
                break
        else:
            lam *= 5
    batch = np.vstack([theta, theta + h * np.eye(4)])
    r = resid(simulate(batch, n), batch)
    J = (r[1:] - r[0]).T / h
    return theta, np.linalg.inv(J.T @ J + 1e-6 * np.eye(4))


class SEIR:
    def fit(self, cal, values):
        z = to_log(values)
        broad_m = np.log([1.4, 1e-4, 0.3, 1.0])
        broad_s = np.array([0.4, 2.0, 1.5, 1.0])
        self.prior_m, self.prior_s, sds, phis = [], [], [], []
        for r in range(z.shape[1]):
            thetas = []
            for season in TRAIN:
                zz = z[(cal.season == season).to_numpy() & (cal.sw <= 37).to_numpy(), r]
                best = None
                for R0 in (1.2, 1.5, 2.0):      # multi-start
                    th0 = broad_m.copy()
                    th0[0] = np.log(R0)
                    th, _ = fit(zz, broad_m, broad_s, th0, 0.2, iters=40)
                    loss = np.sum((simulate(th, len(zz))[0] - zz) ** 2)
                    if best is None or loss < best[0]:
                        best = (loss, th, zz)
                thetas.append(best[1])
                res = best[2] - simulate(best[1], len(best[2]))[0]
                sds.append(res.std())
                phis.append((res[1:], res[:-1]))
            thetas = np.array(thetas)
            self.prior_m.append(np.median(thetas, axis=0))
            self.prior_s.append(np.maximum(thetas.std(axis=0), [0.1, 0.5, 0.3, 0.2]))
        self.obs_sd = float(np.median(sds))
        a = np.concatenate([p[0] for p in phis])
        b = np.concatenate([p[1] for p in phis])
        self.phi = float(np.clip(a @ b / (b @ b), 0, 0.99))
        return self

    def predict(self, ex, n_samples=200, seed=0):
        """Return (plain, anchored) log-quantiles, each [n, H, Q].

        "anchored" adds the last residual, decayed by phi**h (an AR(1) error model).
        """
        rng = np.random.default_rng(seed)
        H = len(HORIZONS)
        plain = np.empty((len(ex), H, len(QUANTILES)))
        anch = np.empty_like(plain)
        warm = {}
        for k in np.lexsort((ex.t, ex.region)):
            r, sw = int(ex.region[k]), int(ex.sw[k])
            zz = ex.hist[k, -sw:]                      # season to date only
            key = (r, int(ex.season[k]))
            theta0 = warm.get(key, self.prior_m[r])
            theta, cov = fit(zz, self.prior_m[r], self.prior_s[r], theta0, self.obs_sd)
            warm[key] = theta
            cov = (cov + cov.T) / 2
            draws = rng.multivariate_normal(theta, cov, n_samples, check_valid="ignore")
            draws = np.clip(draws, self.prior_m[r] - 5 * self.prior_s[r],
                            self.prior_m[r] + 5 * self.prior_s[r])
            path = simulate(draws, sw + H)[:, sw:]
            noise = rng.standard_normal((n_samples, H))
            plain[k] = np.quantile(path + self.obs_sd * noise, QUANTILES, axis=0).T
            last = zz[-1] - simulate(theta, sw)[0, -1]
            decay = self.phi ** np.arange(1, H + 1)
            sd = self.obs_sd * np.sqrt(1 - self.phi ** (2 * np.arange(1, H + 1)))
            anch[k] = np.quantile(path + last * decay + sd * noise, QUANTILES, axis=0).T
        return plain, anch
