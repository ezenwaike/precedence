SEED ?= 1234
SPLIT ?= val
SHOTS ?= 0

.PHONY: install test lint fmt data eval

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

# make eval MODEL=Qwen/Qwen2.5-1.5B-Instruct SPLIT=val [SHOTS=3] [ADAPTER=runs/x] [RUN=name]
#           [LIMIT=20] [RESCORE=1] [FINAL=1]
eval:
	uv run python -m eval.run_eval --config configs/eval.yaml --split $(SPLIT) \
		--few-shot $(SHOTS) $(if $(MODEL),--model $(MODEL)) $(if $(ADAPTER),--adapter $(ADAPTER)) \
		$(if $(RUN),--run $(RUN)) $(if $(LIMIT),--limit $(LIMIT)) $(if $(RESCORE),--rescore) \
		$(if $(FINAL),--final)
