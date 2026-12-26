# Do epidemic forecast intervals survive real distribution shift?
### Physics-informed latent ODEs and conformal calibration on U.S. influenza-like illness, 2018–2026

## Summary
We trained forecasters on 2003/04–2013/14 ILINet data for the 10 HHS regions and tested them on 2018/19–2025/26, using the COVID-19 period as a natural shift.

1. **Raw neural intervals failed under shift.** The hybrid SEIR–neural ODE's 90% intervals covered 0.73 in 2019/20–2021/22, falling from 0.89 at 1 week to 0.60 at 4 weeks. Outside that period coverage was 0.93–0.95.
2. **Split conformal made this worse.** Calibrated on the calm 2015/16–2017/18 seasons, it narrowed the intervals and coverage fell to 0.67.
3. **Adaptive conformal inference (ACI) repaired most, not all, of the 90% gap** (0.86), by widening intervals. 50% intervals stayed under-covered (0.40).
4. **The physics constraint did not help under shift.** The hybrid had higher WIS than the unconstrained latent ODE in the COVID period (difference 0.018, 95% CI 0.004 to 0.036).
5. **Retraining every year improved COVID-period accuracy far more than any wrapper:** WIS 0.450 → 0.385 (the best wrapper on the frozen model reached 0.438). It raised raw 90% coverage from 0.73 to 0.84, slightly below ACI alone (0.86).
6. **A random walk was hard to beat during COVID.** Persistence had WIS 0.396 and near-nominal coverage there, though it was clearly worse before and after.

## 1. Question
Does a hybrid physics-informed model keep valid prediction intervals across real epidemic waves, and does conformal calibration repair coverage when it does not? The splits, metrics and four hypotheses were fixed in `PROTOCOL.md` before test forecasts were generated.

## 2. Data
CDC ILINet weighted %ILI for HHS regions 1–10, weekly, 1997 week 40 to 2026 week 45 (see `data/README.md`). Weeks before 2003/04 are not used. The incomplete 2026/27 season is excluded.

Two changes affect the test period: the COVID-19 pandemic (care-seeking and co-circulating pathogens), and CDC's removal of "without a known cause other than influenza" from the ILI definition on 3 October 2021.

| Role | Seasons |
|---|---|
| Train | 2003/04–2013/14 |
| Validation (early stopping) | 2014/15 |
| Calibration | 2015/16–2017/18 |
| Test | 2018/19 (pre-COVID), 2019/20–2021/22 (COVID-disrupted), 2022/23–2025/26 (post-COVID) |

The task is 1–4 week ahead forecasting from origins in season weeks 1–33, with 23 quantiles.

## 3. Models
- **Persistence:** random walk with symmetrised empirical changes.
- **Climatology:** training quantiles within ±2 weeks of the target week.
- **Seasonal AR:** harmonic seasonal mean plus direct ridge autoregression on anomalies.
- **SEIR:** refitted at each origin to the season so far (MAP with priors from training seasons, Laplace uncertainty). *SEIR + AR(1)* adds a decaying last residual.
- **Latent ODE:** GRU encoder of the last 16 weeks, 6-dimensional latent state, RK4 integration, Student-t likelihood, 5-seed linear pool.
- **Hybrid ODE:** the same, with S, E, I compartments and a neural transmission rate β(t). Predicted change comes from modelled incidence plus a background term held constant over the horizon.

- **Hybrid, retrained yearly:** before test season S, trained on seasons up to S−2 with early stopping on S−1, 3 seeds (the frozen models use 5).

Architectures and hyperparameters were not searched.

## 4. Conformal wrappers
All use the conformalized quantile regression score max(lo − y, y − hi) on log(ILI + 0.1).
- **Split:** fixed correction from calibration seasons.
- **Rolling:** correction from the last 99 observed origins.
- **ACI:** rolling scores with the miscoverage level updated online (Gibbs & Candès, 2021).
- **Tracker:** online quantile tracking (Angelopoulos et al., 2023).

An h-week error is used only once week t+h is observed. Step sizes were chosen by WIS on calibration seasons. When ACI's level left (0, 1), the interval was capped at the most extreme recent score instead of made infinite; this departs from the original method (0.8% of updates for the hybrid, 24% for climatology, so read climatology + ACI with caution).

## 5. Metrics
Weighted interval score (WIS; Bracher et al., 2021) on the %ILI scale, lower is better; coverage and width by horizon. Confidence intervals resample (season, 6-week block) units with all regions and horizons together.

## 6. Results

### 6.1 All test seasons pooled
| Model | Intervals | WIS | 50% cov. | 90% cov. | 90% width |
|---|---|---|---|---|---|
| Climatology | raw | 0.995 | 0.23 | 0.68 | 3.33 |
| Climatology | aci | 0.834 | 0.50 | 0.94 | 6.86 |
| Persistence | raw | 0.482 | 0.58 | 0.95 | 3.93 |
| Persistence | aci | 0.481 | 0.51 | 0.90 | 3.12 |
| Seasonal AR | raw | 0.456 | 0.43 | 0.92 | 2.76 |
| Seasonal AR | aci | 0.451 | 0.51 | 0.90 | 2.65 |
| SEIR | raw | 0.507 | 0.48 | 0.84 | 3.19 |
| SEIR | aci | 0.508 | 0.50 | 0.89 | 3.64 |
| SEIR + AR(1) | raw | 0.477 | 0.52 | 0.87 | 3.11 |
| SEIR + AR(1) | aci | 0.476 | 0.50 | 0.90 | 3.37 |
| Latent ODE | raw | 0.389 | 0.48 | 0.88 | 2.45 |
| Latent ODE | aci | 0.393 | 0.52 | 0.90 | 2.70 |
| Hybrid ODE | raw | 0.395 | 0.45 | 0.86 | 2.24 |
| Hybrid ODE | aci | 0.396 | 0.52 | 0.91 | 2.74 |
| Hybrid, retrained yearly | raw | 0.373 | 0.49 | 0.90 | 2.43 |
| Hybrid, retrained yearly | aci | 0.376 | 0.50 | 0.90 | 2.54 |

Pooled numbers hide the failure: raw hybrid coverage is 0.86 overall, which looks tolerable.

### 6.2 Accuracy by regime (WIS)
| Model (raw) | pre-COVID | COVID-disrupted | post-COVID |
|---|---|---|---|
| Climatology | 0.732 | 0.904 | 1.130 |
| Persistence | 0.408 | 0.396 | 0.566 |
| Seasonal AR | 0.352 | 0.412 | 0.515 |
| SEIR | 0.449 | 0.488 | 0.536 |
| SEIR + AR(1) | 0.425 | 0.449 | 0.510 |
| Latent ODE | 0.283 | 0.432 | 0.384 |
| Hybrid ODE | 0.286 | 0.450 | 0.380 |
| Hybrid, retrained yearly | 0.276 | 0.386 | 0.387 |

### 6.3 Coverage repair in the COVID-disrupted seasons
90% coverage, with mean width in ILI points in brackets.

| Model | raw | split | rolling | tracker | ACI |
|---|---|---|---|---|---|
| Climatology | 0.66 (3.33) | 0.69 (3.50) | 0.85 (5.22) | 0.90 (6.05) | 0.92 (7.42) |
| Persistence | 0.95 (3.23) | 0.89 (2.54) | 0.90 (2.68) | 0.91 (2.78) | 0.90 (2.75) |
| Seasonal AR | 0.89 (2.35) | 0.77 (1.73) | 0.84 (2.05) | 0.83 (1.99) | 0.86 (2.14) |
| SEIR | 0.77 (2.73) | 0.75 (2.70) | 0.85 (3.16) | 0.83 (3.11) | 0.86 (3.27) |
| SEIR + AR(1) | 0.80 (2.67) | 0.78 (2.58) | 0.86 (2.96) | 0.85 (2.92) | 0.87 (3.05) |
| Latent ODE | 0.79 (2.11) | 0.71 (1.83) | 0.82 (2.19) | 0.76 (2.00) | 0.85 (2.32) |
| Hybrid ODE | 0.73 (1.92) | 0.67 (1.76) | 0.81 (2.15) | 0.74 (1.93) | 0.86 (2.40) |
| Hybrid, retrained yearly | 0.84 (2.13) | 0.81 (1.97) | 0.87 (2.21) | 0.84 (2.08) | 0.89 (2.37) |

![coverage](../results/figures/coverage_by_regime.png)
![rolling](../results/figures/rolling_coverage_hybrid.png)
![horizons](../results/figures/covid_by_horizon.png)
![fans](../results/figures/fan_region4.png)

In 2021/22 the model predicted a normal seasonal decline while a second, spring rise occurred. Wider intervals reduce misses but do not move the median.

### 6.4 Step size is the weak point
Calibration seasons contained no large shift, so selecting by WIS there favoured slow adaptation (tracker step 0.005). The following is **post hoc** and must not be read as a tuned result. For the hybrid in the COVID period, raising the tracker step to 0.2 moves 90% coverage from 0.74 to 0.91, and ACI at 0.2 reaches 0.90 while WIS worsens from 0.438 to 0.470 (`results/tables/step_sensitivity_by_regime.csv`).

### 6.5 Reporting revisions
First-released values differed from final values by a median 0.08 log units (about 8%), with a 95th percentile of 0.50, and were on average about 5% low (2009/10–2014/15 snapshots).

- **Real snapshots, 2014/15:** hybrid WIS 0.421 with final inputs and 0.422 as released; persistence 0.634 and 0.672. This season was also used for early stopping.
- **Injected revisions, test seasons:** hybrid raw WIS 0.395 → 0.472 and 90% coverage 0.86 → 0.78. ACI held 0.91.

The injection draws revisions at random from 2009–2015, including pandemic weeks, so it is probably pessimistic. ACI there also receives final values as feedback, which is optimistic. Real-time performance should be expected to be worse than the headline tables.

## 7. Hypotheses
| | Statement | Verdict |
|---|---|---|
| H1 | Raw neural intervals under-cover under shift | **Supported** (hybrid 0.73, latent 0.79) |
| H2 | Split conformal does not restore coverage | **Supported for the neural, SEIR and seasonal AR models**, and it made the neural ones worse. Persistence with split reached 0.89 |
| H3 | Adaptive methods reach pooled coverage within 5 points | **Met as written, but the test was too weak**: raw hybrid already met it pooled over all test seasons. Within the COVID period ACI met it at 90% for the hybrid (0.86), narrowly missed for the latent ODE (0.85), and failed at 50% |
| H4 | Hybrid beats unconstrained latent ODE under shift | **Rejected** for this design |

## 8. Limitations
- One country, one signal, and effectively one shift event. Three COVID seasons make the bootstrap intervals optimistic, and they do not include training-seed variance (see `seed_variability.csv`).
- Regions are strongly correlated; 10 regions are not 10 independent replications.
- Final revised data in all headline results.
- H4 tests one hybrid design. A time-varying background or a reporting-rate term might behave differently.
- No conformal method here gives a finite-sample guarantee under this kind of shift. ACI's guarantee concerns long-run average coverage.
- Hyperparameters were not tuned, so model rankings should be read as indicative.

## 9. Deviations from the protocol
Added after the protocol was written: the SEIR + AR(1) variant, the rolling wrapper, yearly retraining, the revision injection test, and the 0.2 step size (added before test evaluation, after a synthetic unit test showed small steps adapt slowly). The regime-level step analysis in 6.4 was done after seeing test results.

## 10. Next steps
1. Choose adaptation steps online (for example DtACI, Gibbs & Candès, 2024) so that calm calibration data does not lock in a slow step.
2. Add a scorecasting term or lab positivity (NREVSS) so the correction can move the median, not only the width.
3. Ensemble persistence with the neural ODE, weighted by recent WIS.
4. Repeat on UKHSA or ECDC data, and with real-time vintages for the test seasons.

## References
- Angelopoulos, Candès, Tibshirani (2023). Conformal PID control for time series prediction. NeurIPS. arXiv:2307.16895
- Bracher, Ray, Gneiting, Reich (2021). Evaluating epidemic forecasts in an interval format. PLoS Comput Biol 17(2): e1008618
- Chen, Rubanova, Bettencourt, Duvenaud (2018). Neural ordinary differential equations. NeurIPS
- Gibbs, Candès (2021). Adaptive conformal inference under distribution shift. arXiv:2106.00170
- Gibbs, Candès (2024). Conformal inference for online prediction with arbitrary distribution shifts. JMLR 25
- Romano, Patterson, Candès (2019). Conformalized quantile regression. NeurIPS
- Rubanova, Chen, Duvenaud (2019). Latent ODEs for irregularly-sampled time series. NeurIPS
- Related: Neural Conformal Control for time series forecasting (arXiv:2412.18144), which includes flu and COVID-19 experiments
