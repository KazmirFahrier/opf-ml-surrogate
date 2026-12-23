# Convenience targets. Override the grid, e.g.  make all GRID=case30
GRID ?= case14
WORKERS ?= 4

# Settings of the published runs: scenarios drawn, and operating points of the N-1
# screening. A grid that is not listed uses the defaults of config/default.yaml and
# of script 06. Override them with N_SAMPLES=... and N1_POINTS=...
N_SAMPLES_case14 := 6000
N_SAMPLES_case30 := 5500
N_SAMPLES_case39 := 5500
N_SAMPLES_case118 := 3000
N1_POINTS_case14 := 40
N1_POINTS_case30 := 40
N1_POINTS_case39 := 40
N1_POINTS_case118 := 25
N_SAMPLES ?= $(N_SAMPLES_$(GRID))
N1_POINTS ?= $(N1_POINTS_$(GRID))

.PHONY: install data train eval figures all test clean security transfer transfer-quick

install:
	pip install -r requirements.txt

data:
	python scripts/01_generate_data.py --grid $(GRID) $(if $(N_SAMPLES),--n_samples $(N_SAMPLES)) --workers $(WORKERS)

train:
	python scripts/02_train.py --grid $(GRID)

eval:
	python scripts/03_evaluate.py --grid $(GRID)
	python scripts/13_dispatch_baselines.py --grid $(GRID)
	python scripts/06_n1_security.py --grid $(GRID) $(if $(N1_POINTS),--m_samples $(N1_POINTS)) --k 0

figures:
	python scripts/04_make_figures.py --grid $(GRID)
	python scripts/05_paper_figures.py

all: data train eval figures

# Security study on case39 and case118, and the case30 question. Script 08 needs the
# data of case39 (make data GRID=case39).
security:
	python scripts/14_security_ladder.py --grid case39 --n 24 --workers $(WORKERS)
	python scripts/14_security_ladder.py --grid case118 --n 8 --workers $(WORKERS)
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
