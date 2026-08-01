# Convenience targets. Override the grid, e.g.  make all GRID=case30
GRID ?= case14

.PHONY: install data train eval figures all test clean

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

test:
	python tests/test_smoke.py

clean:
	rm -rf data artifacts artifacts_test **/__pycache__
