# Analysis protocol (written before any test-season forecast was generated)

## Question
Does a hybrid physics-informed latent ODE keep valid prediction intervals across real
influenza-like-illness (ILI) epidemic seasons, and does conformal calibration repair
coverage when it does not?

## Data
CDC ILINet weighted %ILI, 10 HHS regions, weekly. Seasons run MMWR week 40 to week 39.

## Splits (chronological, by season start year)
| Role | Seasons | Use |
|---|---|---|
| Train | 2003/04 - 2013/14 | model parameters, climatology, SEIR priors |
| Validation | 2014/15 | early stopping of neural models |
| Calibration | 2015/16 - 2017/18 | conformal scores, choice of adaptation step size |
| Test | 2018/19 - 2025/26 | reporting only |

Test regimes: pre-COVID (2018/19), COVID-disrupted (2019/20 - 2021/22),
post-COVID (2022/23 - 2025/26). Note the ILI case definition changed on 2021-10-03.

## Forecast task
Origins: weeks 1-33 of each season (MMWR week 40 to about week 20). Horizons 1-4 weeks.
23 quantiles (FluSight set). Only data up to the origin week is used.

## Hypotheses
- H1: Raw neural-ODE intervals are under-covered on COVID-disrupted seasons.
- H2: Split conformal calibrated on 2015-18 does not restore nominal coverage under shift.
- H3: Adaptive conformal methods get pooled coverage within 5 points of nominal, at a width cost.
- H4: The hybrid (SEIR-constrained) model has lower WIS under shift than the unconstrained latent ODE.

## Primary metrics
WIS (natural %ILI scale), 50% and 90% coverage and width, by horizon.
Uncertainty: bootstrap over (season, 6-week block), keeping all regions together.

## Known limitation fixed in advance
Primary analysis uses final (revised) data, which flatters real-time performance.
A separate backfill analysis uses as-released data from 2009-2015.
