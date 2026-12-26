PY ?= python

all: test forecasts evaluate backfill figures
test:
	$(PY) -m pytest -q tests
forecasts:
	$(PY) scripts/run_forecasts.py
evaluate:
	$(PY) scripts/evaluate.py
	$(PY) scripts/step_sensitivity.py
backfill:
	$(PY) scripts/fetch_data.py
	$(PY) scripts/backfill.py
figures:
	$(PY) scripts/figures.py
.PHONY: all test forecasts evaluate backfill figures
