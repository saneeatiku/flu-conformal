"""Splits and constants. Mirrors PROTOCOL.md; change both together."""
import numpy as np

TRAIN = list(range(2003, 2014))
VALID = [2014]
CALIB = [2015, 2016, 2017]
TEST = list(range(2018, 2026))
REGIMES = {"pre-COVID": [2018], "COVID-disrupted": [2019, 2020, 2021],
           "post-COVID": [2022, 2023, 2024, 2025]}
HORIZONS = (1, 2, 3, 4)
MAX_ORIGIN_WEEK = 33      # season week (week 1 = MMWR week 40)
HIST = 40                 # weeks of history handed to every forecaster
EPS = 0.1                 # log(y + EPS) transform
QUANTILES = np.array([0.01, 0.025] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.975, 0.99])
ALPHAS = np.array([0.02, 0.05] + [round(0.1 * i, 1) for i in range(1, 10)])  # central intervals
