.PHONY: install lint test test-all datagen train eval reproduce-report docker-build docker-test docker-demo

PYTHON ?= python

install:
	uv sync --extra dev

lint:
	ruff check src scripts tests

test:
	pytest -m "not integration"

test-all:
	pytest

datagen:
	$(PYTHON) scripts/datagen.py --config configs/datagen.yaml

train:
	$(PYTHON) scripts/train.py --config configs/train_baseline.yaml
	$(PYTHON) scripts/train.py --config configs/train_surrogate.yaml

eval:
	$(PYTHON) scripts/eval.py --config configs/eval.yaml

reproduce-report:
	$(PYTHON) scripts/reproduce_demo.py --config configs/smoke.yaml

docker-build:
	docker build -t airfoil-ml .

docker-test:
	docker run --rm airfoil-ml pytest

docker-demo:
	docker build -t airfoil-ml .
	docker run --rm -v "$(CURDIR)/artifacts:/app/artifacts" airfoil-ml python scripts/reproduce_demo.py --config configs/smoke.yaml
