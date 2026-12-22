SEED ?= 1234
SPLIT ?= val
SHOTS ?= 0
TRAIN_SEED ?= 1

.PHONY: install test lint fmt data eval sft grpo select compare plots lenient failures failure-table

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

# make sft|grpo [TRAIN_SEED=1] [CONFIG=configs/grpo_smoke.yaml] [NAME=run] [SET="k=v ..."]
TRAIN_ARGS = --seed $(TRAIN_SEED) $(if $(CONFIG),--config $(CONFIG)) $(if $(NAME),--name $(NAME)) \
	$(foreach kv,$(SET),--set $(kv))

sft:
	uv run python -m train.sft $(TRAIN_ARGS)

grpo:
	uv run python -m train.grpo $(TRAIN_ARGS)

# make select RUN_DIR=runs/grpo-seed1 [LIMIT=200]: score every checkpoint on val, pick one
select:
	uv run python -m eval.select_checkpoint --run-dir $(RUN_DIR) $(if $(LIMIT),--limit $(LIMIT))

# make compare: final table, OOD gaps and paired tests from configs/compare.yaml
compare:
	uv run python -m eval.compare --config configs/compare.yaml

# make plots: the four figures (PNG + CSV of the plotted numbers), after make compare
plots:
	uv run python -m eval.plots --config configs/compare.yaml

# make lenient: second, labeled reading of the zero-shot answers (JSON without tags)
lenient:
	uv run python -m eval.lenient --config configs/compare.yaml

# make failures: sample OOD errors w/ a first-pass label (review.csv); check every label by
# hand, then make failure-table counts them
failures:
	uv run python -m eval.failures --config configs/compare.yaml $(if $(FORCE),--force)

failure-table:
	uv run python -m eval.failures --config configs/compare.yaml --table
