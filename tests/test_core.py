import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from flucp import conformal, metrics, seir  # noqa: E402
from flucp.config import ALPHAS, CALIB, HIST, QUANTILES, TEST, TRAIN, VALID  # noqa: E402
from flucp.data import load_ilinet, make_examples, to_log  # noqa: E402


def test_splits_are_ordered_and_disjoint():
    assert max(TRAIN) < min(VALID) <= max(VALID) < min(CALIB) <= max(CALIB) < min(TEST)


def test_history_never_contains_the_future():
    cal, v = load_ilinet()
    ex = make_examples(cal, v, [2019])
    changed = v.copy()
    t0 = int(ex.t[100])
    changed[t0 + 1:] += 50.0
    ex2 = make_examples(cal, changed, [2019])
    np.testing.assert_allclose(ex.hist[ex.t <= t0], ex2.hist[ex2.t <= t0])
    assert ex.hist.shape[1] == HIST
    np.testing.assert_allclose(ex.hist[:, -1], to_log(v)[ex.t, ex.region])


def test_training_targets_are_purged():
    cal, v = load_ilinet()
    ex = make_examples(cal, v, TRAIN, max_sw=53, purge=True)
    assert cal.season.to_numpy()[ex.t + 4].max() <= max(TRAIN)


def test_wis_equals_mean_pinball():
    rng = np.random.default_rng(0)
    q = np.sort(rng.normal(size=(50, len(QUANTILES))), axis=1)
    y = rng.normal(size=50)
    d = y[:, None] - q
    pinball = np.maximum(QUANTILES * d, (QUANTILES - 1) * d)
    np.testing.assert_allclose(metrics.wis(q, y), 2 * pinball.mean(axis=1), rtol=1e-10)


def _panel(n=600, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = np.quantile(rng.standard_normal(200000), QUANTILES) * 0.5   # deliberately narrow
    q = np.tile(base, (n, 3, 4, 1))
    z = rng.standard_normal((n, 3, 4))
    season = 2000 + np.arange(n) // 100
    z[season >= 2004] *= 1 + shift
    return conformal.Panel(q, z, np.arange(n), season)


def _cov(q, z, mask, level=0.9):
    return metrics.coverage(q[mask], z[mask], level).mean()


def test_split_conformal_repairs_exchangeable_data():
    p = _panel()
    q, _ = conformal.split(p, [2000, 2001])
    assert _cov(p.q, p.z, p.season >= 2002) < 0.7
    assert abs(_cov(q, p.z, p.season >= 2002) - 0.9) < 0.03


def test_online_methods_adapt_to_shift():
    p = _panel(shift=1.0)
    split, _ = conformal.split(p, [2000, 2001])
    late = p.season >= 2004
    assert _cov(split, p.z, late) < 0.75
    for method, step in [("aci", 0.02), ("tracker", 0.3), ("rolling", 0.0)]:
        q, _ = conformal.online(p, method, 2001, step=step)
        assert abs(_cov(q, p.z, late) - 0.9) < 0.06, method


def test_online_uses_only_observed_outcomes():
    p = _panel()
    _, a = conformal.online(p, "aci", 2001, step=0.05)
    p2 = _panel()
    p2.z[300:] += 10          # outcomes of origins >= 300 change
    _, b = conformal.online(p2, "aci", 2001, step=0.05)
    # z[300, h] is observed at time 300 + h + 1, so Q up to origin 300 cannot change
    np.testing.assert_allclose(a["Q"][:301], b["Q"][:301])


def test_adjusted_quantiles_stay_monotone():
    p = _panel(n=20)
    Q = np.full(len(ALPHAS), -0.4)
    assert (np.diff(conformal.apply(p.q, Q), axis=-1) >= 0).all()


def test_seir_is_finite_and_flat_without_transmission():
    theta = np.log([1e-6, 1e-8, 0.3, 1.0])
    out = seir.simulate(theta, 30)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(np.exp(out) - 0.1, 1.0, rtol=1e-3)
