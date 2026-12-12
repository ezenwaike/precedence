# Precedence — Technical Spec

## Overview

Precedence is a synthetic reinforcement-learning environment in which a small open-weight LLM learns to decide transactions under an explicit, randomly generated fraud policy, trained with GRPO against a reward a rules engine can check exactly. The goal is one public repo and one write-up with a headline generalization result.

| Deliverable | What it is | Done when |
| --- | --- | --- |
| `precedence` package | Rule DSL, deterministic rules engine, case generator, prompt renderer, reward functions | `pytest` passes; engine has property tests |
| Datasets | Train, validation, in-distribution test, three out-of-distribution tests | Built from one command with a fixed seed; dataset card written |
| Baselines | Zero-shot, 3-shot, supervised fine-tuning (SFT) | Scored on every test split with confidence intervals |
| GRPO runs | Main model, at least 2 seeds | Training curves logged; best checkpoint chosen on validation only |
| Results | 4 figures, 1 results table, failure analysis | Reproduced from a clean clone |
| Write-up | About 1,500 words plus README | Published on GitHub |

## Research question and hypotheses

**Question:** when a model is trained on rule-following with a verifiable reward, does GRPO teach it to apply rules it has never seen combined, better than SFT on the same prompts?

The test is built into the splits: some rule-family pairs, one whole rule family, and longer policies never appear in training. A model that only memorized patterns will drop on those splits; a model that learned to read and apply rules will not.

| ID | Hypothesis | Supported if | Rejected if |
| --- | --- | --- | --- |
| H1 | GRPO beats the base model in distribution | GRPO decision accuracy on test-ID is above base, with non-overlapping 95% CIs | Gain is inside the CI |
| H2 | GRPO generalizes better than SFT | SFT and GRPO are close on test-ID, but GRPO's drop to the OOD splits is smaller | SFT's drop is equal or smaller |
| H3 | Accuracy falls as policies get longer; GRPO falls more slowly | GRPO's accuracy-vs-rule-count slope is flatter, including past the trained range | Slopes match |
| H4 | Without guards, the model games the rule-citation reward | Cited rules that do not actually match, or class collapse, appear during training | No hacking found after checking |

Every hypothesis gets reported whichever way it lands. A clean negative result with a clear explanation is a valid outcome.

Related work: "SFT Memorizes, RL Generalizes" (Chu et al., 2025) makes a similar claim on other tasks; Precedence tests it in a new domain.

## Ground rules

These rules are not negotiable, because breaking any of them can cost more than the project gains.

- **Synthetic only.** No real datasets. Every rule family and field in this spec is generic and written from scratch.
- **No real-world demographic or country signals.** Regions are synthetic codes (`REGION_A` to `REGION_F`), so the policies encode no stereotypes.
- **Honest reporting.** Report every seed, every split and every negative result. Pick checkpoints on validation data, never on test data. Keep the real commit history.
- **Scope rule:** when time runs short, cut features before rigor. Drop the model-size sweep and the third OOD split before you drop confidence intervals or seeds.

## System architecture

Precedence is a straight pipeline with the rules engine at the centre: it produces every gold label, so data, rewards and evaluation all agree on what counts as correct.

The eval harness uses the same parser as the reward functions, so a training reward and a test score always mean the same thing.

### Repo layout

```text
precedence/
├── CLAUDE.md  SPEC.md  DECISIONS.md  COSTS.md  README.md  REPORT.md
├── pyproject.toml  uv.lock  Makefile  LICENSE
├── configs/        sft.yaml  grpo.yaml  grpo_smoke.yaml  eval.yaml
├── precedence/
│   ├── dsl/schema.py        Transaction, Condition, Rule, Policy (pydantic)
│   ├── engine/evaluate.py   evaluate(policy, txn) -> Result
│   ├── gen/families.py      F1-F10 rule templates
│   ├── gen/cases.py         policy + transaction sampling, balancing
│   ├── render/prompt.py     prompt text, field shuffling
│   ├── reward/parse.py      <answer> JSON parser (shared with eval)
│   ├── reward/reward.py     format_reward, decision_reward, rule_reward
│   └── splits/build.py      split construction, leakage checks
├── train/          sft.py  grpo.py
├── eval/           run_eval.py  compare.py  plots.py  failures.py
├── scripts/        gpu_session.sh  inspect_samples.py  reproduce.sh
├── tests/          test_engine.py  test_properties.py  test_reward.py  test_splits.py
├── data/           (gitignored) JSONL splits + DATASET_CARD.md
└── runs/ results/  (gitignored) adapters, metrics, figures
```

## Environment spec

Each episode is a single turn: the model receives a policy (a list of rules) and one transaction, and must return a decision plus the ID of the rule that decided it. A deterministic engine computes the correct answer.

### Transaction schema

| Field | Type | Range or values | Sampling |
| --- | --- | --- | --- |
| `amount_usd` | float | 1 to 20,000 | Log-uniform, 2 decimals |
| `merchant_category` | enum | grocery, restaurants, fuel, pharmacy, electronics, travel, gaming, jewelry, gift\_cards, crypto\_exchange | Uniform |
| `channel` | enum | in\_store, online, phone | 50 / 40 / 10 % |
| `region` | enum | REGION\_A to REGION\_F; REGION\_A is home | 60 % home |
| `ip_distance_km` | int | 0 to 10,000 | Exponential, capped |
| `account_age_days` | int | 0 to 3,650 | Log-uniform |
| `txn_count_24h` | int | 0 to 30 | Poisson-like, skewed low |
| `amount_24h_usd` | float | 0 to 50,000 | Correlated with `txn_count_24h` |
| `device_new` | bool | true, false | 20 % true |
| `prior_disputes_90d` | int | 0 to 5 | Skewed low |
| `customer_tier` | enum | standard, plus, premium | 70 / 20 / 10 % |
| `hour_of_day` | int | 0 to 23 | Uniform |

The generator also adds 0 to 4 distractor fields (for example `loyalty_points`, `card_last_used_days`) that no rule references. They test whether the model reads only what the policy asks for.

### Rule DSL

A rule is a conjunction of conditions, a priority, and an action. OR logic is written as separate rules.

```yaml
id: R03
family: F2_category_block
priority: 9          # higher number wins
action: DENY         # APPROVE | DENY | ESCALATE
when:
  - {field: merchant_category, op: in, value: [gift_cards, crypto_exchange]}
  - {field: amount_usd, op: gt, value: 250}
text: "If the merchant category is gift_cards or crypto_exchange and the amount is over $250, DENY."
```

Supported operators: `lt`, `le`, `gt`, `ge`, `eq`, `ne`, `in`, `not_in`, `between` (inclusive). One derived operand is allowed: `amount_usd + amount_24h_usd` (used by family F10).

### Rule families

| Family | Pattern | Typical action |
| --- | --- | --- |
| F1 Threshold | amount over X | ESCALATE or DENY |
| F2 Category block | category in set S, optionally amount over X | DENY |
| F3 Velocity | transactions in 24h at least N | ESCALATE |
| F4 Geo mismatch | region not home and IP distance over D | ESCALATE |
| F5 New account | account age under A days and amount over X | DENY |
| F6 New device | new device, online channel, amount over X | ESCALATE |
| F7 Dispute history | disputes in 90 days at least K | DENY |
| F8 Night window | hour between 0 and 5 and category in S | ESCALATE |
| F9 Trusted override | tier is premium and amount under Y | APPROVE (high priority) |
| F10 Cumulative | amount plus 24h amount over L | ESCALATE |

Each family is a template with sampled parameters. A rule takes its family's typical action 70% of the time and the other blocking action (DENY or ESCALATE) otherwise; F1 splits DENY and ESCALATE evenly, and F9 always approves. A policy samples k rules (k from 2 to 8 in training), assigns distinct priorities, and numbers the rules R01 to Rk in random order, so the ID carries no information.

A family may appear up to 3 times in one policy, but no two rules may have identical conditions. Repeats are required: with F8 and one family of each held-out pair excluded, a training policy can draw on at most 6 families, but k goes up to 8. Family choice is weighted so every family appears about equally often in training.

F9's "high priority" means it outranks each other rule with probability 0.75, at every policy length, never always. Where an F9 rule matches, a higher-priority rule decides in at least 25% of examples, so "F9 matched, so APPROVE" is not a reliable shortcut.

### Engine semantics

1. Evaluate every rule's conditions against the transaction. The rules that pass are the matched set.
2. If the matched set is empty, the decision is APPROVE and the deciding rule is `DEFAULT`.
3. Otherwise the matched rule with the highest priority decides. Priorities are distinct, so there are no ties.
4. The engine returns `decision`, `rule_id`, `matched_ids`, and a step-by-step `trace` (each rule, each condition, true or false).

The engine is a pure function with no randomness. It is tested with hand-written cases and with property tests (Hypothesis), for example: adding a non-matching rule never changes the result, and raising the deciding rule's priority never changes the decision.

### Prompt and response format

```text
SYSTEM: You are a transaction review agent. Apply the policy exactly as written.

USER:
POLICY
Check every rule. Among the rules whose conditions are ALL true, the one with the
highest priority decides. If no rule matches, the decision is APPROVE with rule DEFAULT.

[R01 | priority 4] If the account is less than 30 days old and the amount is over $900, DENY.
[R02 | priority 9] If the customer tier is premium and the amount is under $5,000, APPROVE.
[R03 | priority 7] If there were at least 6 transactions in the last 24 hours, ESCALATE.

TRANSACTION
amount_usd: 1240.50
account_age_days: 12
customer_tier: standard
txn_count_24h: 3
... (all fields, shuffled order)

Think step by step inside <reasoning> tags, then answer inside <answer> tags as JSON:
<answer>{"decision": "APPROVE|DENY|ESCALATE", "rule": "R01|...|DEFAULT"}</answer>
```

The field order in the transaction is shuffled per example, so the model cannot rely on position.

## Data generation and splits

All data comes from one command, `make data SEED=1234`, and the same seed must produce byte-identical files. The splits are the experiment: three held-out sets each test a different kind of generalization.

### Generator rules

- **Near-threshold sampling:** for 50% of examples, set at least one numeric field within ±10% of a threshold that an active rule uses. Without this, most decisions are trivially far from any boundary.
- **Label balance:** use rejection sampling to target about 35% APPROVE, 35% DENY and 30% ESCALATE, with `DEFAULT` deciding about 15% of cases. This makes "always answer X" score poorly.
- **Conflict control:** record `n_matched` (0, 1, 2, 3 or more) and keep at least 30% of examples at 2 or more matched rules, so priority resolution is actually tested.
- **Dedup:** hash every (policy, transaction) pair and assert there are no duplicates across splits.
- **Boundaries:** a quarter of near-threshold values land exactly on the threshold or one unit (a cent, a day, an hour) away, where "over" and "at least" differ.
- **Distractors:** each distractor field has a plausible range (for example `statement_cycle_day` 1 to 28), so it cannot be spotted by an odd value.

Every number above lives in `configs/data.yaml`; `DATASET_CARD.md` reports the realized shares per split.

### Splits

| Split | Size | What is held out | What it tests |
| --- | --- | --- | --- |
| train-SFT | 20,000 | Nothing beyond the held-out sets below | SFT data, with gold reasoning built from the engine trace |
| train-GRPO | 8,000 prompts | Same as train-SFT | Prompts only; the reward supplies the signal |
| val | 500 | Same distribution as train | Checkpoint selection and early stopping |
| test-ID | 1,000 | Same distribution as train | In-distribution accuracy |
| test-OOD-combo | 1,000 | Family pairs (F2, F9), (F3, F6) and (F5, F10) never appear together in train | Composing familiar rules in new combinations |
| test-OOD-family | 1,000 | Family F8 never appears in train | Applying a rule type never seen in training |
| test-OOD-length | 1,000 | Policies with 9 to 12 rules (train uses 2 to 8) | Scaling to longer policies |

Each held-out test differs from training in exactly one way, so a drop in accuracy has one cause:

| Split | Rules (k) | Contains F8 | Contains a held-out pair |
| --- | --- | --- | --- |
| train-SFT, train-GRPO, val, test-ID | 2 to 8 | no | no |
| test-OOD-combo | 2 to 8 | no | exactly one |
| test-OOD-family | 2 to 8 | yes | no |
| test-OOD-length | 9 to 12 | no | no |

For the OOD-combo split, both families in a held-out pair must also be in the matched set in at least half of the examples, so the model actually has to resolve them against each other. Likewise, in the OOD-family split an F8 rule matches in at least half of the examples, so the unseen rule actually matters.

Two things cannot be held fixed, and the analysis accounts for them. F8 brings a new field (`hour_of_day`) and a new operator (`between`) along with the new family. Longer policies and the combo split have more matched rules than training, so their accuracy is compared with test-ID at the same `n_matched`.

### Record format (JSONL)

```json
{"id": "oodc-000123", "split": "test_ood_combo",
 "policy": [{"id": "R01", "family": "F5_new_account", "priority": 4, "action": "DENY", "when": [...], "text": "..."}],
 "transaction": {"amount_usd": 1240.5, "account_age_days": 12, ...},
 "prompt": "...rendered text...",
 "gold": {"decision": "DENY", "rule": "R01", "matched": ["R01"]},
 "meta": {"k": 3, "n_matched": 1, "families": ["F5", "F9", "F3"], "near_threshold": true, "n_distractors": 2}}
```

train-SFT records also carry `completion`: the gold reasoning and answer.

SFT targets use a fixed template generated from the engine trace, for example: "R01: account\_age\_days 12 < 30 true; amount 1240.50 > 900 true → matches. R02: customer\_tier standard ≠ premium → no match. … Highest-priority match: R01 → DENY."

Write a short `DATASET_CARD.md` covering field distributions, label balance per split, the held-out definitions, and the seed.

## Reward function

The reward is three separate functions, so each is logged on its own: a correct decision earns 1.0, the correct deciding rule adds 0.5 only when the decision is also correct, and a valid format adds 0.1. The maximum is 1.6; an unparseable answer scores 0.

```latex
R = \mathbb{1}[\text{parse ok}] \cdot \left( 0.1 + 1.0 \cdot \mathbb{1}[d = d^{*}] + 0.5 \cdot \mathbb{1}[d = d^{*}] \cdot \mathbb{1}[r = r^{*}] \right)
```

Here d is the predicted decision, r the cited rule, and d\* and r\* the engine's answer.

### Parsing rules

- Exactly one `<answer>...</answer>` block, containing a JSON object with exactly the keys `decision` and `rule`. Zero blocks or more than one scores 0, which blocks hedging across several answers.
- `decision` must be one of APPROVE, DENY or ESCALATE.
- `rule` must be an ID that exists in this policy, or `DEFAULT`. Citing a made-up rule scores 0.
- A completion cut off at the token limit without a closing tag scores 0.
- Capital letters and surrounding spaces in `decision` and `rule` are forgiven ("deny" counts as DENY, "r01" as R01), and every scored answer records whether this happened, so its rate can be reported. Nothing else is normalized: "Denied" or "R1" scores 0. Strict casing would lower the untrained baselines for a reason unrelated to rule-following, and forgiving case cannot turn a wrong answer into a right one.

### Hacking guards and monitors

| Failure | Guard in the reward | Monitor during training |
| --- | --- | --- |
| Always answering one class | Balanced labels cap it near 35% accuracy | Alert if any class is over 60% of a batch's predictions |
| Citing a rule without checking it | Rule credit only when the decision is correct | Log how often the cited rule is actually in the engine's matched set |
| Very long or looping reasoning | Hard cap of 512 completion tokens | Log mean and max completion length; add a length penalty only if it keeps growing |
| Reasoning that contradicts the answer | Not rewarded directly | Spot-check 20 samples every 100 steps |

### Implementation (TRL style)

Each reward function takes `completions` plus dataset columns passed as keyword arguments, and returns one float per completion. Pass all three in `reward_funcs`, with `reward_weights` of \[0.1, 1.0, 0.5\].

```python
def format_reward(completions, policy_ids, **kw) -> list[float]: ...
def decision_reward(completions, gold_decision, **kw) -> list[float]: ...
def rule_reward(completions, gold_decision, gold_rule, **kw) -> list[float]: ...
```

Required unit tests, at least 15 cases: a perfect answer, a wrong decision with the right rule (0.1), the right decision with the wrong rule (1.1), two answer blocks, invalid JSON, a made-up rule ID, lowercase decision text (decide: normalize or reject, and write down which), extra whitespace, a truncated answer, and DEFAULT handled correctly.

## Models, baselines and training config

The main model is a 1.5B-parameter instruct model trained with LoRA. Every comparison uses the same model, prompts and evaluation settings. The 0.5B model is for smoke tests; 3B is an optional size point if time allows.

### Models

- **Main:** Qwen2.5-1.5B-Instruct, or the current Qwen generation at a similar size. Use whichever model TRL's GRPO examples use, so tooling issues stay rare.
- **Smoke tests:** the 0.5B version of the same family.
- **Optional size point:** the 3B version, one seed, only if the main runs finish early.

If the model has a built-in "thinking" mode, turn it off and use the `<reasoning>` format from the prompt, so every condition is the same.

### Conditions compared

| ID | Condition | Training data | Notes |
| --- | --- | --- | --- |
| B0 | Zero-shot | None | Format instructions only |
| B1 | 3-shot | None | 3 solved examples from train in the prompt (in-distribution only) |
| B2 | SFT | train-SFT, gold reasoning plus answer | LoRA; same token budget as GRPO where possible |
| B3 | GRPO | train-GRPO prompts plus reward | The main condition |
| B4 (optional) | SFT then GRPO | Both | Only if B3 struggles to learn the format |

### SFT config (TRL `SFTTrainer`)

| Setting | Value |
| --- | --- |
| LoRA | r 16, alpha 32, dropout 0.05, all linear layers |
| Learning rate | 2e-4, cosine schedule, 3% warmup |
| Epochs | 1 (use 2 only if val is still rising) |
| Effective batch | 32 sequences |
| Max sequence length | 1,536 tokens |
| Loss | On completion tokens only |

### GRPO config (TRL `GRPOTrainer`), starting point

| Setting | Value | Why |
| --- | --- | --- |
| LoRA | r 32, alpha 64, all linear layers | Bigger rank than SFT gives RL more room |
| Learning rate | 1e-5, constant after 10 warmup steps | Raise to 2e-5 if reward is flat after 100 steps |
| Generations per prompt | 8 | GRPO needs mixed outcomes inside each group |
| Prompts per step | 16, so 128 completions per optimizer step | Set batch size and gradient accumulation so the global batch divides by 8 |
| Max prompt / completion length | 1,024 / 512 tokens | Policies of 8 rules fit in about 700 tokens |
| Sampling temperature | 1.0 | Exploration |
| KL coefficient (beta) | Start at TRL's default; try 0.04 if the output drifts or degenerates | Write down which one you used |
| Steps | 400 (stop early if val plateaus for 100 steps) | About 51,000 completions |
| Generation | vLLM, colocate mode | Rollout generation is the main cost |
| Precision | bf16, gradient checkpointing on | Memory |
| Logging and eval | Log every 5 steps; val on 200 examples every 50 steps |  |

TRL defaults change between versions (the loss type and beta especially). Record the exact TRL version and the full resolved config in every run's output folder.

### Seeds and selection

- Final runs: 2 seeds each for SFT and GRPO on the main model, 3 if the budget allows.
- Pick the checkpoint by val decision accuracy. Never look at test splits until the final eval.
- Data seed fixed at 1234; training seeds 1, 2 and 3.

## Evaluation

The headline number is decision accuracy on each test split, reported with a 95% bootstrap confidence interval. Every condition is run through one script, with greedy decoding (temperature 0) and a 512-token limit.

### Metrics

| Metric | Definition |
| --- | --- |
| Decision accuracy | Share of examples where the decision matches the engine's |
| Rule accuracy | Share where the cited rule matches the engine's deciding rule |
| Exact match | Decision and rule both correct |
| Format-valid rate | Share that parse under the reward's rules |
| Macro-F1 | Average F1 over APPROVE, DENY and ESCALATE; an unparsed answer counts as a miss, and a class that is neither gold nor predicted is left out |
| Grounded-citation rate | Share of parsed answers whose cited rule is actually in the engine's matched set (DEFAULT counts when no rule matches) |
| OOD gap | test-ID accuracy minus OOD-split accuracy, per condition |
| Mean completion length | Tokens, to spot degenerate or rambling output |
| Truncation rate | Share cut off at the 512-token limit |
| Normalization rate | Share of parsed answers whose case or spaces had to be fixed |

Break every metric down by `k` (rule count), `n_matched` (0, 1, 2, 3 or more), near-threshold vs not, and rule family of the deciding rule.

### Statistical rigor

- **Confidence intervals:** 1,000 bootstrap resamples per metric per split.
- **Across seeds:** report mean and standard deviation; the headline uses the mean.
- **Head-to-head (SFT vs GRPO):** paired bootstrap on the same test items, plus McNemar's test on decision correctness.
- **No test peeking:** test splits are scored once, after all checkpoints are frozen. The eval script refuses a test split without `--final`.

### Eval harness

- `make eval MODEL=... SPLIT=...` runs `eval/run_eval.py` with `configs/eval.yaml`. It writes `results/<run>/<split>.jsonl`, one scored row per example with the raw completion, and adds the split to `results/<run>/metrics.json` along with the model, adapter, settings, git commit and package versions.
- **3-shot (B1):** 3 solved train-SFT examples, one per decision, given as earlier chat turns before the question. The same 3 are used for every example in a run, chosen by the seed in `configs/eval.yaml`.
- Only generation needs the GPU. `--rescore` recomputes every score and metric from saved completions on a laptop.

### Figures

1. **Headline:** grouped bars of decision accuracy, conditions (B0 to B3) by split (ID, OOD-combo, OOD-family, OOD-length), with CI whiskers.
2. **Length scaling:** accuracy against rule count k from 2 to 12, one line per condition, with the trained range (2 to 8) shaded.
3. **Training dynamics:** GRPO reward components and val accuracy by step, mean across seeds with a band.
4. **Hacking monitor:** completion length and the share of each predicted class over training steps.

Optional fifth figure: GRPO gain against model size (0.5B, 1.5B, 3B).

### Failure analysis

Sample 50 errors per condition from the OOD splits and label each with one category. Report the counts as a table and pick 5 to 10 clear examples for the write-up.

| Category | Example |
| --- | --- |
| Priority error | Picked a matching rule but not the highest-priority one |
| Boundary error | Misjudged 899.99 vs a "> 900" threshold |
| Arithmetic error | Got the F10 sum wrong |
| Missed condition | Treated a two-condition rule as matched when one condition was false |
| Hallucinated fact | Reasoned from a field value that is not in the transaction |
| Reasoning-answer mismatch | Reasoning reaches one decision, answer states another |
| Format | Unparseable or truncated |

The classification can be done with an automatic first pass (compare the reasoning against the engine trace), but you check every label by hand.

## Compute and infrastructure

Everything except training and model evaluation runs on your laptop on CPU. GPU work runs on one rented 80 GB GPU (H100 or A100), in short sessions you start and stop yourself.

### Where each step runs

| Step | Where | Rough GPU hours |
| --- | --- | --- |
| Engine, generator, tests, data build | Laptop (CPU) | 0 |
| Zero-shot and 3-shot evals (0.5B, 1.5B) | GPU, vLLM | 2 |
| SFT, 2 to 3 seeds | GPU | 3 to 5 |
| GRPO smoke test (0.5B, 20 steps) | GPU | 1 |
| GRPO main runs, 2 to 3 seeds of 400 steps | GPU | 20 to 40 |
| Final evals on all splits | GPU, vLLM | 3 |
| Debugging margin | GPU | 10 |

The hour estimates are rough guesses: time a 20-step run first and redo them before committing to the full runs.

### Environment

- Python 3.11, managed with `uv`; a `pyproject.toml` with a committed lockfile.
- Core packages: `torch`, `transformers`, `trl`, `peft`, `vllm`, `datasets`, `accelerate`, `pydantic`, `pyyaml`, `numpy`, `pandas`, `matplotlib`.
- Dev: `pytest`, `hypothesis`, `ruff`.
- Tracking: Weights & Biases (free tier) or Trackio; every run logs its config, git commit and TRL version.
- **Pin versions after a working smoke test.** Mismatched TRL and vLLM versions are the most common way these setups break. Use the versions TRL's own GRPO docs recommend at the time.

### Storage and cost control

- Push LoRA adapters (tens of MB) to a private Hugging Face repo after each run. Keep base models off your own storage.
- Every training script writes its outputs and metrics to disk before it exits, then uploads them.
- Run `scripts/gpu_session.sh` with an auto-shutdown timer, so the pod stops itself after the run plus 15 minutes.
- Never start a long run until the 20-step version of it has finished cleanly.
- Log spend in `COSTS.md` after every session.

## Risks and fallbacks

The biggest risk is GRPO not learning. A go/no-go gate catches that early: if GRPO's val decision accuracy is not at least 5 points above B0 after at most 2 runs, switch to the fallback below, and keep everything built up to that point as part of the write-up.

| Risk | Early signal | Response |
| --- | --- | --- |
| TRL and vLLM versions conflict | Install errors, CUDA errors, or out-of-memory errors at startup | Use the versions from TRL's GRPO docs; for the 0.5B smoke test, turn vLLM off if needed |
| Task too easy | Base val accuracy over 85% | Raise k, use more near-threshold cases, weight toward F10 and multi-match conflicts |
| Task too hard | Base val accuracy under 20%, or mostly format failures | Add the 3-shot format to the prompt, or run B4 (SFT then GRPO) |
| No GRPO learning | Reward flat for 100 steps; most groups all right or all wrong | Drop prompts with zero reward variance across the group, use a curriculum on k, raise the learning rate to 2e-5 |
| Reward hacking | Class share over 60%, length growing, cited rules not in the matched set | Fix the reward, rerun, and report it. It counts as a finding |

### Fallback: inference-efficiency study

Use this only if the gate fails. Precedence's data and eval harness carry over. Serve the 1.5B and 3B models with vLLM at bf16, FP8 and 4-bit (AWQ or GPTQ) precision, and measure tokens per second, time to first token, p50 and p95 latency at batch sizes 1, 8 and 32, plus Precedence decision accuracy at each setting. The finding is the cost-accuracy curve: how much accuracy each precision gives up for how much throughput. It needs about 2 days.

## Definition of done

The project is done when every box below is ticked; anything not on this list is optional.

- [ ] `make test` passes, with engine property tests and at least 15 reward tests
- [ ] `make data SEED=1234` is reproducible, and the dataset card shows no leakage of held-out sets into train
- [ ] B0, B1, B2 and B3 scored on all test splits, with 95% CIs
- [ ] At least 2 seeds for SFT and GRPO
- [ ] Paired SFT-vs-GRPO tests reported per split
- [ ] 4 figures generated by script, not by hand
- [ ] Failure table with every label checked by hand
- [ ] H1 to H4 verdicts written, including negative ones
- [ ] `REPORT.md`, README with disclosure line, license, CI passing
- [ ] `scripts/reproduce.sh` works from a fresh clone
- [ ] `DECISIONS.md` and `COSTS.md` complete
