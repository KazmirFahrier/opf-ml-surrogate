# Convenience targets. Override the grid, e.g.  make all GRID=case30
GRID ?= case14
WORKERS ?= 4

.PHONY: install data train eval figures all test clean security transfer transfer-quick

install:
	pip install -r requirements.txt

data:
	python scripts/01_generate_data.py --grid $(GRID) --workers $(WORKERS)

train:
	python scripts/02_train.py --grid $(GRID)

eval:
	python scripts/03_evaluate.py --grid $(GRID)
	python scripts/13_dispatch_baselines.py --grid $(GRID)
	python scripts/06_n1_security.py --grid $(GRID) --k 0

figures:
	python scripts/04_make_figures.py --grid $(GRID)
	python scripts/05_paper_figures.py

all: data train eval figures

# Security study on case39, and the case30 question.
security:
	python scripts/14_security_ladder.py --grid case39 --n 24 --workers $(WORKERS)
	python scripts/08_learn_secure_dispatch.py --grid case39 --workers $(WORKERS)
	python scripts/16_case30_feasibility.py

# Out-of-scale transfer / source-selection study (the transfer paper). CPU-only,
# hours. Generates wide-band OPF data on the first run, continues after a stop.
transfer:
	python scripts/12_source_selection.py --seeds 5 --n-train 180 --epochs 150 --workers $(WORKERS)
	python scripts/15_transfer_statistics.py

transfer-quick:
	python scripts/12_source_selection.py --quick

test:
	python tests/test_smoke.py

clean:
	rm -rf data data_wideband artifacts artifacts_test **/__pycache__
