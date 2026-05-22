PYTHON ?= python

.PHONY: download train-small train-medium train-large generate evaluate test

download:
	$(PYTHON) data/download.py

train-small:
	$(PYTHON) train.py --config configs/small.yaml

train-medium:
	$(PYTHON) train.py --config configs/medium.yaml

train-large:
	$(PYTHON) train.py --config configs/large.yaml

generate:
	$(PYTHON) generate.py --model checkpoints/small_best.pt --prompt "To be or not to" --strategy top_k --k 40 --temperature 0.8 --max_tokens 200

evaluate:
	$(PYTHON) evaluate.py --model checkpoints/small_best.pt

test:
	$(PYTHON) -m pytest
