# Convenience targets. Override the grid, e.g.  make all GRID=case30
GRID ?= case14

.PHONY: install data train eval figures all test clean transfer transfer-quick

install:
	pip install -r requirements.txt

data:
	python scripts/01_generate_data.py --grid $(GRID)

train:
	python scripts/02_train.py --grid $(GRID)

eval:
	python scripts/03_evaluate.py --grid $(GRID)

figures:
	python scripts/04_make_figures.py --grid $(GRID)

all: data train eval figures

# Out-of-scale transfer / source-selection study (the TMLR paper). CPU-only.
# Full run ~1-3 h on a laptop; generates wide-band OPF data on first run.
transfer:
	python scripts/12_source_selection.py --seeds 5 --n-train 180 --epochs 150

transfer-quick:
	python scripts/12_source_selection.py --quick

test:
	python tests/test_smoke.py

clean:
	rm -rf data artifacts artifacts_test **/__pycache__
