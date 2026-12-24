PYTHON ?= python

.PHONY: download download-all prepare pretrain specialize train-small train-medium train-large generate evaluate baselines benchmark figures test lint

download:
	$(PYTHON) data/download.py

download-all:
	$(PYTHON) data/download.py --all

prepare:
	$(PYTHON) data/prepare.py

pretrain:
	$(PYTHON) train.py --config configs/pretrain.yaml

specialize:
	$(PYTHON) train.py --config configs/early_modern.yaml

train-small:
	$(PYTHON) train.py --config configs/small.yaml

train-medium:
	$(PYTHON) train.py --config configs/medium.yaml

train-large:
	$(PYTHON) train.py --config configs/large.yaml

generate:
	$(PYTHON) generate.py --model checkpoints/early_modern_best.pt --prompt "PROSPERO:" --max_tokens 200

evaluate:
	$(PYTHON) evaluate.py --model checkpoints/early_modern_best.pt checkpoints/pretrain_best.pt --split test

baselines:
	$(PYTHON) baseline_hf.py --split test

benchmark:
	$(PYTHON) scripts/benchmark.py

figures:
	$(PYTHON) scripts/charts.py
	$(PYTHON) scripts/attention_heatmap.py

test:
	$(PYTHON) -m pytest

lint:
	ruff check .
