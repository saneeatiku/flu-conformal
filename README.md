# flu-conformal: do epidemic forecast intervals survive real distribution shift?

Physics-informed latent neural ODEs, SEIR and statistical baselines on CDC ILINet data, wrapped in split and adaptive conformal prediction. Trained on 2003–2014, tested on 2018–2026 with COVID-19 as a natural shift.

**Full write-up: [paper/report.md](paper/report.md)** · Pre-specified analysis: [PROTOCOL.md](PROTOCOL.md)

![coverage by regime](results/figures/coverage_by_regime.png)

## Headline results (hybrid SEIR–neural ODE, 90% intervals, COVID-disrupted seasons)

| Intervals | raw | split conformal | adaptive conformal | yearly retraining (raw) |
|---|---|---|---|---|
| Coverage | 0.73 | 0.67 | 0.86 | 0.84 |

The physics constraint did not improve accuracy under shift, and a random walk was competitive during COVID. These negative results are part of the finding.

## Reproduce
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test
make all      # CPU only, roughly 20 minutes on one core; the backfill step needs network access
```
Saved forecasts are included, so `make evaluate figures` rebuilds the tables and figures without training.

## Layout
| Path | Content |
|---|---|
| `src/flucp/` | data, baselines, SEIR, neural ODEs, conformal methods, metrics |
| `scripts/` | forecasting, evaluation, backfill analysis, figures |
| `tests/` | leakage, delayed-feedback, scoring and coverage tests |
| `results/` | saved quantile forecasts, tables, figures |
| `data/` | ILINet file and provenance |

## Plug in your own model
Save `results/forecasts/my_model.npz` and run `make evaluate`:

Run your script with `PYTHONPATH=src`.

```python
import numpy as np
from flucp.config import CALIB, QUANTILES, TEST, VALID
from flucp.data import load_ilinet, make_examples
cal, values = load_ilinet()
ex = make_examples(cal, values, VALID + CALIB + TEST)
# ex.hist: [n, 40] log(ILI + 0.1) up to each origin; ex.week, ex.region
q = my_model(ex.hist, ex.week)            # [n, 4 horizons, 23 QUANTILES], same log scale
np.savez_compressed("results/forecasts/my_model.npz", q=q, z=ex.y, t=ex.t,
                    region=ex.region, season=ex.season, sw=ex.sw)
```
A PyTorch model works as well; only the array is needed. Train it on `TRAIN` seasons only.

## Licence
Code: MIT. ILINet data: U.S. CDC. Vintage snapshots are downloaded from a GPL-3.0 repository and are not redistributed.
