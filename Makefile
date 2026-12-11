SEED ?= 1234

.PHONY: install test lint fmt data

install:
	uv sync

test:
	uv run pytest -q

lint:
	uv run ruff check .
	uv run ruff format --check .

fmt:
	uv run ruff format .
	uv run ruff check --fix .

data:
	uv run python -m precedence.splits.build --config configs/data.yaml --seed $(SEED)
