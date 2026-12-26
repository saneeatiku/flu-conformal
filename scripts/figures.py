#!/usr/bin/env python
"""Figures for the paper, built from results/."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from evaluate import load_panel, wrap  # noqa: E402
from flucp import metrics  # noqa: E402
from flucp.config import TEST  # noqa: E402
from flucp.data import from_log, load_ilinet  # noqa: E402

FIG, TAB = ROOT / "results/figures", ROOT / "results/tables"
MODELS = {"persistence": "Persistence", "seasonal_ar": "Seasonal AR", "seir_ar": "SEIR + AR(1)",
          "latent_ode": "Latent ODE", "hybrid_ode": "Hybrid ODE",
          "hybrid_ode_retrained": "Hybrid, retrained yearly"}
METHODS = ["raw", "split", "rolling", "tracker", "aci"]
COL = {"raw": "#555555", "split": "#d55e00", "rolling": "#cc79a7", "tracker": "#009e73",
       "aci": "#0072b2"}
REG = ["pre-COVID", "COVID-disrupted", "post-COVID"]


def save(fig, name):
    fig.savefig(FIG / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def coverage_by_regime():
    d = pd.read_csv(TAB / "bootstrap_ci.csv")
    d = d[d.metric == "cov90"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, reg in zip(axes, REG):
        for j, m in enumerate(METHODS):
            g = d[(d.regime == reg) & (d.method == m)].set_index("model").loc[list(MODELS)]
            x = np.arange(len(MODELS)) + 0.15 * (j - 2)
            ax.errorbar(x, g["mean"], [g["mean"] - g.lo, g.hi - g["mean"]], fmt="o", ms=4,
                        color=COL[m], label=m, lw=1)
        ax.axhline(0.9, color="k", ls=":", lw=1)
        ax.set_title(reg)
        ax.set_xticks(range(len(MODELS)), MODELS.values(), rotation=40, ha="right")
    axes[0].set_ylabel("empirical coverage of 90% interval")
    axes[2].legend(fontsize=8)
    save(fig, "coverage_by_regime.png")


def rolling_coverage_and_fans():
    cal, v = load_ilinet()
    panel, sw = load_panel(ROOT / "results/forecasts/hybrid_ode.npz")
    q, _ = wrap(panel)
    test = np.isin(panel.season, TEST)
    dates = panel.season[test] + (sw[test] - 1) / 52
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    for ax, h in zip(axes, (1, 4)):
        for m in ("raw", "split", "aci"):
            c = metrics.coverage(from_log(q[m][test]), from_log(panel.z[test]), 0.9)
            s = pd.Series(c[:, :, h - 1].mean(1)).rolling(8, min_periods=4).mean()
            for season in TEST:                      # no line across the off-season
                k = panel.season[test] == season
                ax.plot(dates[k], s[k], color=COL[m], label=m if season == TEST[0] else None)
        ax.axhline(0.9, color="k", ls=":", lw=1)
        ax.set_ylabel(f"90% coverage, h={h}")
        ax.set_ylim(0, 1.03)
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_xlabel("season (8-origin rolling mean over 10 regions)")
    save(fig, "rolling_coverage_hybrid.png")

    fig, axes = plt.subplots(2, 3, figsize=(14, 6), sharex=True)
    region, h = 3, 4                                  # HHS region 4, four weeks ahead
    for col, season in enumerate((2018, 2019, 2021)):
        k = panel.season == season
        for row, m in enumerate(("raw", "aci")):
            ax = axes[row, col]
            nq = from_log(q[m][k][:, region, h - 1])
            x = sw[k] + h
            ax.fill_between(x, nq[:, metrics.qi(0.05)], nq[:, metrics.qi(0.95)],
                            color=COL[m], alpha=0.2)
            ax.fill_between(x, nq[:, metrics.qi(0.25)], nq[:, metrics.qi(0.75)],
                            color=COL[m], alpha=0.35)
            ax.plot(x, nq[:, metrics.MEDIAN], color=COL[m])
            ax.plot(x, from_log(panel.z[k][:, region, h - 1]), "k.", ms=4)
            ax.set_title(f"{season}/{str(season + 1)[2:]}, {m}")
        axes[1, col].set_xlabel("target season week")
    for ax in axes[:, 0]:
        ax.set_ylabel("weighted ILI %")
    fig.suptitle("Hybrid ODE, HHS region 4, 4 weeks ahead")
    save(fig, "fan_region4.png")


def horizon_and_season():
    d = pd.read_csv(TAB / "by_regime_horizon.csv")
    d = d[d.regime == "COVID-disrupted"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for name in ("persistence", "seasonal_ar", "latent_ode", "hybrid_ode",
                 "hybrid_ode_retrained"):
        g = d[(d.model == name) & (d.method == "raw")]
        for ax, c in zip(axes, ("cov90", "width90", "wis")):
            ax.plot(g.horizon, g[c], "o-", label=MODELS[name])
    for ax, t in zip(axes, ("90% coverage", "90% width (ILI points)", "WIS")):
        ax.set_title(f"COVID-disrupted, raw: {t}")
        ax.set_xlabel("horizon (weeks)")
        ax.set_xticks([1, 2, 3, 4])
    axes[0].axhline(0.9, color="k", ls=":", lw=1)
    axes[0].legend(fontsize=8)
    save(fig, "covid_by_horizon.png")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    coverage_by_regime()
    rolling_coverage_and_fans()
    horizon_and_season()
