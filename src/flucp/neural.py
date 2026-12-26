"""Latent neural ODE forecasters in JAX.

kind="latent": unconstrained latent ODE.
kind="hybrid": SEIR compartments whose transmission rate beta(t) is a neural network of
               the latent state, compartments and calendar phase.

Both encode the last CONTEXT weeks with a GRU into q(z0), integrate 4 weeks with RK4 and
predict *changes* relative to the last observation with a Student-t likelihood.
"""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from .config import QUANTILES

CONTEXT, HID, LATENT, SUB, NU = 16, 32, 6, 4, 4.0
SIGMA, GAMMA = 3.5, 7 / 3.0


def _layer(key, n_in, n_out, scale=1.0):
    return {"w": scale * jax.random.normal(key, (n_in, n_out)) / np.sqrt(n_in),
            "b": jnp.zeros(n_out)}


def _lin(p, x):
    return x @ p["w"] + p["b"]


def init_params(key, kind):
    k = iter(jax.random.split(key, 16))
    n_in = 5  # value, weekly change, level, sin, cos
    p = {"gru_x": _layer(next(k), n_in, 3 * HID), "gru_h": _layer(next(k), HID, 3 * HID),
         "enc": _layer(next(k), HID, 2 * LATENT, 0.5),
         "f1": _layer(next(k), LATENT + 4, HID), "f2": _layer(next(k), HID, LATENT, 0.3),
         "s1": _layer(next(k), LATENT + 1, HID), "s2": _layer(next(k), HID, 1, 0.1)}
    if kind == "hybrid":
        p["init"] = _layer(next(k), LATENT + HID, 4, 0.1)
        p["b1"] = _layer(next(k), LATENT + 4, HID)
        p["b2"] = _layer(next(k), HID, 1, 0.3)
    else:
        p["g1"] = _layer(next(k), LATENT, HID)
        p["g2"] = _layer(next(k), HID, 1, 0.3)
    return p


def _features(hist, week):
    z = hist[:, -CONTEXT:]
    dz = z - hist[:, -CONTEXT - 1:-1]
    wk = week[:, None] - jnp.arange(CONTEXT - 1, -1, -1)[None]
    a = 2 * jnp.pi * wk / 52.0
    level = jnp.repeat(z[:, -1:], CONTEXT, axis=1)
    return jnp.stack([z - level, 3 * dz, level, jnp.sin(a), jnp.cos(a)], axis=-1)


def _encode(p, hist, week):
    x = jnp.swapaxes(_features(hist, week), 0, 1)

    def step(h, xt):
        gx, gh = _lin(p["gru_x"], xt), _lin(p["gru_h"], h)
        r = jax.nn.sigmoid(gx[:, :HID] + gh[:, :HID])
        u = jax.nn.sigmoid(gx[:, HID:2 * HID] + gh[:, HID:2 * HID] + 1.0)
        c = jnp.tanh(gx[:, 2 * HID:] + r * gh[:, 2 * HID:])
        return u * h + (1 - u) * c, None

    h, _ = jax.lax.scan(step, jnp.zeros((hist.shape[0], HID)), x)
    mu, logsd = jnp.split(_lin(p["enc"], h), 2, axis=-1)
    return h, mu, jnp.clip(logsd - 1.0, -5, 1)


def _decode(p, kind, z0, h_enc, week):
    """Return (mean change in log ILI [n, 4], scale [n, 4])."""
    n = z0.shape[0]

    def phase(t):
        a = 2 * jnp.pi * (week + t) / 52.0
        return jnp.stack([jnp.sin(a), jnp.cos(a)], axis=-1)

    def latent_f(z, ph, extra):
        return _lin(p["f2"], jnp.tanh(_lin(p["f1"], jnp.concatenate([z, ph, extra], -1))))

    if kind == "hybrid":
        raw = _lin(p["init"], jnp.concatenate([z0, h_enc], -1))
        s0 = 0.3 + 0.69 * jax.nn.sigmoid(raw[:, 0])
        i0 = jnp.exp(jnp.clip(raw[:, 1] - 6.0, -10, -2.5))
        e0 = i0 * jnp.exp(jnp.clip(raw[:, 2] - 0.4, -2, 2))
        kappa = jax.nn.softplus(raw[:, 3])            # background / epidemic ILI at origin
        state = (z0, s0, e0, i0)

        def f(st, t):
            z, s, e, i = st
            ph = phase(t)
            comp = jnp.stack([s, 100 * i], -1)
            inp = jnp.concatenate([z, ph, comp], -1)
            beta = 4.0 * jax.nn.sigmoid(_lin(p["b2"], jnp.tanh(_lin(p["b1"], inp)))[:, 0])
            inf = beta * s * i
            return (latent_f(z, ph, comp), -inf, inf - SIGMA * e, SIGMA * e - GAMMA * i)
    else:
        state = (z0,)

        def f(st, t):
            return (latent_f(st[0], phase(t), jnp.zeros((n, 2))),)

    def observe(st):
        if kind == "hybrid":
            return jnp.log((kappa + st[2] / e0) / (kappa + 1.0) + 1e-6)
        return _lin(p["g2"], jnp.tanh(_lin(p["g1"], st[0])))[:, 0]

    dt = 1.0 / SUB
    tm = jax.tree_util.tree_map

    def add(st, k, c):
        return tm(lambda x, y: x + c * y, st, k)

    def rk4(st, j):
        t = j * dt
        k1 = f(st, t)
        k2 = f(add(st, k1, dt / 2), t + dt / 2)
        k3 = f(add(st, k2, dt / 2), t + dt / 2)
        k4 = f(add(st, k3, dt), t + dt)
        nxt = tm(lambda x, a, b, c, d: x + dt / 6 * (a + 2 * b + 2 * c + d), st, k1, k2, k3, k4)
        return nxt, (observe(nxt), nxt[0])

    _, (obs, zs) = jax.lax.scan(rk4, state, jnp.arange(4 * SUB))
    mus = (obs[SUB - 1::SUB] - observe(state)[None]).T          # [n, 4]
    sds = []
    for h in range(1, 5):
        z = zs[h * SUB - 1]
        inp = jnp.concatenate([z, jnp.full((n, 1), h / 4.0)], -1)
        raw = _lin(p["s2"], jnp.tanh(_lin(p["s1"], inp)))[:, 0]
        sds.append(0.01 + jax.nn.softplus(raw - 2.0) * np.sqrt(h))
    return mus, jnp.stack(sds, 1)


def _t_logpdf(x, sd):
    c = (jax.scipy.special.gammaln((NU + 1) / 2) - jax.scipy.special.gammaln(NU / 2)
         - 0.5 * np.log(NU * np.pi))
    return c - jnp.log(sd) - (NU + 1) / 2 * jnp.log1p((x / sd) ** 2 / NU)


def _loss(p, kind, key, hist, week, y, kl_weight):
    h, mu, logsd = _encode(p, hist, week)
    z0 = mu + jnp.exp(logsd) * jax.random.normal(key, mu.shape)
    m, sd = _decode(p, kind, z0, h, week)
    nll = -_t_logpdf(y - hist[:, -1:] - m, sd).mean(axis=1)
    kl = 0.5 * jnp.sum(mu ** 2 + jnp.exp(2 * logsd) - 1 - 2 * logsd, axis=1)
    return jnp.mean(nll + kl_weight * kl / 4), jnp.mean(nll)


@partial(jax.jit, static_argnames=("kind",))
def _train_step(p, m, v, i, kind, key, hist, week, y, lr, kl_weight):
    (_, nll), g = jax.value_and_grad(_loss, has_aux=True)(p, kind, key, hist, week, y, kl_weight)
    norm = jnp.sqrt(sum(jnp.sum(x ** 2) for x in jax.tree_util.tree_leaves(g)))
    g = jax.tree_util.tree_map(lambda x: x * jnp.minimum(1.0, 5.0 / (norm + 1e-9)), g)
    tm = jax.tree_util.tree_map
    m = tm(lambda a, b: 0.9 * a + 0.1 * b, m, g)
    v = tm(lambda a, b: 0.999 * a + 0.001 * b * b, v, g)
    p = tm(lambda q, a, b: q - lr * ((a / (1 - 0.9 ** i)) /
                                     (jnp.sqrt(b / (1 - 0.999 ** i)) + 1e-8) + 1e-3 * q), p, m, v)
    return p, m, v, nll


@partial(jax.jit, static_argnames=("kind",))
def _valid_nll(p, kind, key, hist, week, y):
    return _loss(p, kind, key, hist, week, y, 0.0)[1]


def train(kind, train_ex, valid_ex, seed, epochs=60, batch=256, lr=4e-3,
          kl_weight=0.05, patience=12, verbose=False):
    """Adam with cosine decay; keeps the parameters with the best validation NLL."""
    key = jax.random.PRNGKey(seed)
    key, sub = jax.random.split(key)
    p = init_params(sub, kind)
    m = jax.tree_util.tree_map(jnp.zeros_like, p)
    v = jax.tree_util.tree_map(jnp.zeros_like, p)
    rng = np.random.default_rng(seed)
    n = len(train_ex)
    steps = n // batch
    hist, week, y = (jnp.asarray(a, jnp.float32) for a in (train_ex.hist, train_ex.week, train_ex.y))
    va = tuple(jnp.asarray(a, jnp.float32) for a in (valid_ex.hist, valid_ex.week, valid_ex.y))
    vkey = jax.random.PRNGKey(123)
    best, best_p, bad, i, log = np.inf, p, 0, 0, []
    for epoch in range(epochs):
        order = rng.permutation(n)
        tr = 0.0
        for s in range(steps):
            idx = order[s * batch:(s + 1) * batch]
            key, sub = jax.random.split(key)
            i += 1
            rate = lr * 0.5 * (1 + np.cos(np.pi * i / (epochs * steps)))
            p, m, v, nll = _train_step(p, m, v, i, kind, sub, hist[idx], week[idx], y[idx],
                                       rate, kl_weight)
            tr += float(nll)
        val = float(_valid_nll(p, kind, vkey, *va))
        log.append((epoch, tr / steps, val))
        if verbose:
            print(f"  epoch {epoch:3d} train {tr / steps:.4f} valid {val:.4f}", flush=True)
        if val < best - 1e-4:
            best, best_p, bad = val, p, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return jax.tree_util.tree_map(np.asarray, best_p), np.array(log)


@partial(jax.jit, static_argnames=("kind", "n_z", "n_eps"))
def _sample(p, key, hist, week, kind, n_z=100, n_eps=8):
    h, mu, logsd = _encode(p, hist, week)
    k1, k2 = jax.random.split(key)

    def one(k):
        z0 = mu + jnp.exp(logsd) * jax.random.normal(k, mu.shape)
        return _decode(p, kind, z0, h, week)

    m, sd = jax.lax.map(one, jax.random.split(k1, n_z))            # [n_z, n, 4]
    eps = jax.random.t(k2, NU, (n_eps,) + m.shape)
    return hist[None, :, -1:] + (m + sd * eps).reshape((-1,) + m.shape[1:])


def predict(models, kind, ex, seed=0, chunk=330):
    """Linear pool over seeds. Returns log-quantiles [n, H, Q]."""
    out = []
    key = jax.random.PRNGKey(seed)
    for a in range(0, len(ex), chunk):
        hist = np.asarray(ex.hist[a:a + chunk], np.float32)
        week = np.asarray(ex.week[a:a + chunk], np.float32)
        real = len(hist)
        if real < chunk:  # pad so jit compiles once
            hist = np.pad(hist, ((0, chunk - real), (0, 0)), mode="edge")
            week = np.pad(week, (0, chunk - real), mode="edge")
        draws = [np.asarray(_sample(p, jax.random.fold_in(key, j), hist, week, kind=kind))
                 for j, p in enumerate(models)]
        q = np.quantile(np.concatenate(draws)[:, :real], QUANTILES, axis=0)
        out.append(np.moveaxis(q, 0, -1))
    return np.concatenate(out)
