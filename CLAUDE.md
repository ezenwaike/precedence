# Precedence

Synthetic RL environment: a small LLM decides transactions under a generated policy;
reward is checked by a deterministic rules engine. Trained with TRL GRPO. See SPEC.md.

## Hard rules
- All data is synthetic. Never add real datasets, real company names, or real country data.
- The engine and generator must be deterministic given a seed. No global random state.
- Do not change reward weights, split definitions, or held-out families without asking me.
- Never edit or delete a test to make it pass. If a test looks wrong, stop and explain why.
- Never read files under data/test_* or results/test_* unless I say "final eval".

## Conventions
- Python 3.11, uv, type hints everywhere, pydantic models for Policy/Rule/Transaction.
- ruff for lint and format. pytest for tests. Small, focused commits.
- Configs in configs/*.yaml; scripts read config paths, never hardcoded values.

## Commands
- make test  -> pytest -q
- make data SEED=1234 -> builds data/ and DATASET_CARD.md
- make eval MODEL=... SPLIT=... -> writes results/<run>/<split>.jsonl and metrics.json
