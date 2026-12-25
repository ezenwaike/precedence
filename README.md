# Precedence

Precedence is a synthetic reinforcement-learning environment for following written rules. A
small model (Qwen2.5-1.5B-Instruct) reads a randomly generated fraud policy and one transaction,
decides APPROVE, DENY or ESCALATE, and cites the rule that decided it. A deterministic rules
engine computes every correct answer, so the reward is exact. Held-out test splits (rule pairs
never seen together, a rule type never seen, and longer policies) test whether GRPO generalizes
better than SFT on the same prompts. It didn't: SFT scored about 97–100% on every split and GRPO
55–61%, though GRPO beat the untrained model shown three examples by 12 to 17 points. The full
write-up is in [REPORT.md](REPORT.md). All data is synthetic.

![Decision accuracy on each test split](results/figures/fig1_headline.png)

| Condition | test_id | test_ood_combo | test_ood_family | test_ood_length |
| --- | --- | --- | --- | --- |
| B0 zero-shot | 0.000 | 0.000 | 0.000 | 0.000 |
| B1 3-shot | 0.481 [0.452, 0.510] | 0.467 [0.438, 0.498] | 0.454 [0.424, 0.485] | 0.376 [0.346, 0.405] |
| B2 SFT | 0.998 ± 0.002 | 0.997 ± 0.003 | 0.969 ± 0.011 | 0.988 ± 0.001 |
| B3 GRPO | 0.608 ± 0.057 | 0.590 ± 0.044 | 0.601 ± 0.022 | 0.550 ± 0.015 |

*Decision accuracy. SFT and GRPO: mean ± sd over two seeds. Baselines: one run, with 95% CIs.
Zero-shot never used the required answer format; read leniently, it scores about 36%.*

## Quickstart

Needs [uv](https://docs.astral.sh/uv/). Everything below runs on a laptop, without a GPU.

```bash
git clone https://github.com/ezenwaike/precedence.git
cd precedence
make test              # engine, property, reward and split tests
make data SEED=1234    # builds data/ and data/DATASET_CARD.md (about 1 minute)
scripts/reproduce.sh   # lint, tests, and a check that the data matches the committed card
```

To rebuild the reported numbers from the saved model outputs, still without a GPU:

```bash
curl -LO https://github.com/ezenwaike/precedence/releases/download/v1.0/final_bundle.tar.gz
scripts/reproduce.sh --from-bundle final_bundle.tar.gz
```

This rescores every test answer, rebuilds the tables and figures, and fails if any figure's
numbers differ from the committed ones. To retrain everything instead, run
`scripts/reproduce.sh --gpu` on Linux with one 80 GB GPU (about 6 hours, about $14).

## Repo map

```text
precedence/        the environment
  dsl/             Transaction, Rule and Policy models (pydantic)
  engine/          the rules engine: the matched rules and the deciding rule
  gen/             rule families F1–F10, policy and transaction sampling
  render/          prompt text and SFT reasoning targets
  reward/          the answer parser and the three reward functions
  splits/          split building and leakage checks
train/             SFT and GRPO training, reward-hacking monitors
eval/              scoring, checkpoint selection, comparison, figures, failure analysis
configs/           every setting, as YAML
scripts/           reproduce.sh, GPU setup, the unattended training and final-eval runs
tests/             pytest and Hypothesis tests
results/figures/   the four figures and the data behind them
```

| Document | What it holds |
| --- | --- |
| [REPORT.md](REPORT.md) | The write-up: results, the four hypotheses, failure analysis, limitations |
| [SPEC.md](SPEC.md) | The technical spec: environment, splits, reward, training and evaluation |
| [DECISIONS.md](DECISIONS.md) | Design decisions, with the options considered |
| [COSTS.md](COSTS.md) | GPU spend, per session |
| [data/DATASET_CARD.md](data/DATASET_CARD.md) | What each split holds out, label balance, the seed |

## How this was built

I designed and directed this project: the research question, the hypotheses, the environment  
and its held-out splits, and every design decision in DECISIONS.md. I built it with Claude Code  
as a coding and writing assistant. With my direction, tt wrote most of the code, which I independently
reviewed, and it helped run the jobs and compute the analyses I asked for. I rented and ran the GPU  
sessions, hand-checked all 200 failure labels, and reached the verdict on each hypothesis  
myself. In the report, I drafted the verdicts, the summary, limitations and next steps; Claude  
helped refine it, and I reviewed every section.

## License

MIT. See [LICENSE](LICENSE).
