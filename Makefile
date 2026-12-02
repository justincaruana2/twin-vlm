PKG := twinvlm

.PHONY: help install dev lint format type test docker clean

help:
	@echo "install  install the package"
	@echo "dev      install with dev and optional extras"
	@echo "lint     ruff check"
	@echo "format   black + isort"
	@echo "type     mypy"
	@echo "test     pytest"
	@echo "docker   build the container image"
	@echo "clean    remove caches and build artefacts"

install:
	pip install -e .

dev:
	pip install -e ".[dev,nifti,text]"

lint:
	ruff check .

format:
	isort .
	black .

type:
	python -m mypy $(PKG)

test:
	pytest

docker:
	docker build -t $(PKG):0.1.0 .

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
