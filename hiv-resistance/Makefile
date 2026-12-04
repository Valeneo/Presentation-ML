.PHONY: setup check data test run clean
PY ?= python3

setup:            ## create the environment and verify the GPU
	bash scripts/setup.sh

check:            ## environment + dataset sanity, no training
	$(PY) -m hivdr --check

data:             ## download the Stanford HIVdb dataset only
	$(PY) -c "from pathlib import Path; from hivdr import data; data.download('PI', Path('data/raw'))"

test:
	$(PY) -m pytest tests -q

run:              ## the full comparison
	$(PY) -m hivdr --config config.yaml

clean:
	rm -rf results data/cache __pycache__ hivdr/__pycache__ .pytest_cache
