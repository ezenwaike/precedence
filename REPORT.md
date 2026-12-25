# Precedence report

## TL;DR

I tested whether reinforcement learning (GRPO) can teach a small open-weight model (Qwen2.5-1.5B) to apply written rules in situations it never saw in training better than SFT on the same prompts. It underperformed: on rule combinations never seen together in training, GRPO scored 59.0% against SFT's 99.7% (paired difference −40.7 points [−43.5, −38.2]), though it did beat the same untrained model shown three examples by 12 to 17 points on every split. The failures were the most interesting outcome: SFT, near-perfect elsewhere, misread the one rule type it never practiced (calling an hour outside a time window "inside" 29–49% of the time), and one GRPO seed stopped reasoning, a shortcut none of the guards was built to catch.

## Why this environment

Following a written policy exactly is a skill with a right answer you can check. Given a list of rules and a transaction, a rules engine computes the correct decision and the rule that decided it, so the reward needs no human labels and no judge model. The skill is also compositional, meaning each rule is simple, but rules combine, overlap and override each other by priority. That makes it possible to hold out specific things (two rule types that never appear together, a whole rule type, longer policies) and see whether a model learned the procedure or memorized patterns. Because the engine knows which rules actually matched, it can also tell when a model cites a rule it never checked, so reward hacking is visible rather than guessed at. Transaction review fits this well: real review teams work from written rule sets, where priorities settle conflicts and each decision should name the rule behind it.

## Environment

Each episode is one turn. The model sees a policy of k rules and one transaction, and must answer with a decision (APPROVE, DENY or ESCALATE) and the ID of the rule that decided it.

- **Transactions** have 12 fields (amount, merchant category, channel, region, IP distance, account age, 24-hour count and total, new device, disputes, customer tier, hour of day) plus 0–4 distractor fields that no rule mentions. Field order is shuffled for every example. All values are synthetic, and regions are codes (REGION_A to REGION_F).
- **Rules** come from 10 families (F1 amount threshold through F10 cumulative amount), each a template with sampled thresholds. A rule is an AND of conditions, a priority and an action. Rule IDs are shuffled, so they give no hint about priority.
- **Engine:** every rule whose conditions are all true matches. The matched rule with the highest priority decides. If nothing matches, the answer is APPROVE with rule DEFAULT.
- **Generator:** half the examples put a value near a threshold, the three answers are balanced (35/35/30), at least 30% of examples have two or more matching rules, and the "trusted customer" rule (F9) loses at least a quarter of the time it matches, so no single shortcut works.

A real training prompt, shortened:

```text
[R01 | priority 7] If there were at least 3 transactions in the last 24 hours, ESCALATE.
[R02 | priority 16] If the amount plus the amount spent in the last 24 hours is over $4,400, ESCALATE.
[R03 | priority 11] If there were at least 9 transactions in the last 24 hours, DENY.

TRANSACTION
amount_24h_usd: 4707.15
txn_count_24h: 4
amount_usd: 1148.75
... (12 fields in all, shuffled)
```

R01 matches (4 ≥ 3) and R02 matches (1,148.75 + 4,707.15 > 4,400). R03 doesn't (4 < 9). R02 has the higher priority, so the answer is ESCALATE, R02.

Each test split changes exactly one thing from training, so a drop has one cause:

| Split | What's new | Size |
| --- | --- | --- |
| train (SFT / GRPO), val | nothing | 20,000 / 8,000, 500 |
| test_id | nothing | 1,000 |
| test_ood_combo | a rule pair never seen together: (F2, F9), (F3, F6) or (F5, F10) | 1,000 |
| test_ood_family | F8, the night-window rule ("hour between A and B"), never seen | 1,000 |
| test_ood_length | 9–12 rules (training has 2–8) | 1,000 |

## Setup

- **Model:** Qwen2.5-1.5B-Instruct, trained with LoRA.
- **Conditions:** B0 zero-shot. B1 3-shot (three solved training examples, one per answer). B2 SFT on 20,000 prompts, with step-by-step reasoning written from the engine's trace. B3 GRPO on 8,000 prompts, with the reward below.
- **Reward:** 0.1 for a valid answer format, 1.0 for the right decision, and 0.5 more for the right deciding rule, but only when the decision is also right (1.6 at most). An answer that doesn't parse scores 0. Guards: balanced answers, rule credit only with a right decision, and a 512-token cap.
- **GRPO:** LoRA rank 32, learning rate 1e-5, 8 answers per prompt, 16 prompts per step, 400 steps, temperature 1.0. Everything else is TRL 1.20.0's default, including a KL coefficient of 0 and the "dapo" loss.
- **SFT:** LoRA rank 16, learning rate 2e-4 with a cosine schedule, batch 32, one epoch.
- **Seeds and selection:** two training seeds per method. I picked checkpoints on validation accuracy only: GRPO seed 1 at step 400, seed 2 at step 350, and both SFT seeds at step 400.
- **Evaluation:** greedy decoding, 1,000 items per test split, 95% bootstrap CIs (1,000 resamples), paired comparisons on the same items, and McNemar's test. I scored the test splits once, after every checkpoint was frozen.
- **Compute:** one rented NVIDIA A100 SXM (80 GB). Training took about 4.5 hours and the final evaluation about 0.8 hours. Total cost: $13.90 for 6.3 billed GPU hours at $2.19/hour, plus about $1.50 for storage.

## Results

![Decision accuracy on each test split](results/figures/fig1_headline.png)

| Condition | test_id | test_ood_combo | test_ood_family | test_ood_length |
| --- | --- | --- | --- | --- |
| B0 zero-shot | 0.000 | 0.000 | 0.000 | 0.000 |
| B1 3-shot | 0.481 [0.452, 0.510] | 0.467 [0.438, 0.498] | 0.454 [0.424, 0.485] | 0.376 [0.346, 0.405] |
| B2 SFT | 0.998 ± 0.002 | 0.997 ± 0.003 | 0.969 ± 0.011 | 0.988 ± 0.001 |
| B3 GRPO | 0.608 ± 0.057 | 0.590 ± 0.044 | 0.601 ± 0.022 | 0.550 ± 0.015 |

*Decision accuracy. SFT and GRPO: mean ± sd over two seeds. Baselines: one run, with 95% CIs.*

SFT is near-perfect on every split. GRPO beats both baselines everywhere but sits about 40 points below SFT. Zero-shot scores 0 on format alone: read leniently (taking its JSON answer even without the tags), it would score about 36%.

### H1: GRPO beats the base model in distribution

**H1: supported.** The zero-shot model scored 0 because none of its answers used the required `<answer>` format, so that score says nothing about its decisions. I therefore compare GRPO against 3-shot: the same untrained model, shown three worked examples. On test_id, 3-shot scores 0.481 and GRPO 0.608 (seeds 0.648 and 0.568). Answer by answer, that's a gain of 0.127 [0.086, 0.168]. This is evidence that GRPO training improved in-distribution accuracy. The two seeds differ by 8 points, so the size of the gain is uncertain, but both seeds beat 3-shot on their own.

### H2: GRPO generalizes better than SFT

**H2: not supported.** I expected GRPO to generalize better than SFT, but the evidence does not show it. A fair test needs both models to start at similar accuracy on test_id, and they don't: SFT scores 0.998 and GRPO 0.608. With a 39-point difference, their drops to the OOD splits can't be fairly compared. Where the drops can be compared, GRPO never drops reliably less than SFT, and on longer policies it drops more (5.8 points vs 0.9). SFT generalized well except on the one rule type that used a check it never practiced: when the hour was outside the window, it called it inside 29% and 49% of the time (two seeds). Both methods were run with two seeds at a single model size (1.5B).

### H3: Accuracy falls as policies get longer; GRPO falls more slowly

![Accuracy as policies get longer](results/figures/fig2_length_scaling.png)

*Each point covers 117–268 test items, so single points wobble by a few points. Read the trend, not individual points. For example, GRPO's bump at 7 rules is likely noise.*

**H3: partly supported.** Accuracy falls as policies get longer for every model: all three slopes are below 0, with CIs that exclude 0. GRPO falls more slowly than 3-shot, losing 1.1 points per extra rule against 3-shot's 2.4 (a difference of 1.3 [0.4, 2.2]), and the two start level at 2 rules. But GRPO falls faster than SFT, which loses only 0.2 points per rule (GRPO is steeper by 0.9 [0.3, 1.5]). Past the trained range (9–12 rules), all three lose more: SFT 1.0 points, GRPO 5.8, 3-shot 10.5. GRPO slips with length in two ways: more rules means more chances to misjudge one, and longer policies more often have several matching rules, where GRPO tends to pick one without comparing priorities.

### H4: Without guards, the model games the rule-citation reward

![Hacking monitor during GRPO](results/figures/fig4_hacking_monitor.png)

*Seed 2 (bottom row) shrinks to about 22 tokens per answer by step 75 and stays there, while seed 1 keeps writing reasoning. No answer stays above the 60% alert for long in either seed.*

**H4: not tested as specified.** Testing H4 requires a training run without the guards, and I didn't run one, so I can't say whether GRPO would game the citation reward without them. The run plan included only guarded runs, with monitors to catch hacking during training; it didn't include the unguarded run that H4's wording requires. That run is the next experiment in this ongoing project. With the guards on, the exploits they targeted did not appear: seed 2 briefly passed the 60% alert (peaking at 78% DENY) but ended balanced, and GRPO's citations were more grounded than the untrained model's (74% and 65%, against 3-shot's 53%). But an unplanned shortcut did appear: seed 2 dropped its reasoning (about 22 tokens per answer from step 75 on), never answered DEFAULT, and scores 8 points below seed 1. A guard blocks the exploit it was designed for, not every shortcut.

## Training dynamics and reward hacking

![GRPO training curves](results/figures/fig3_training_dynamics.png)

GRPO learned the format first. At step 5, only 13–15% of answers parsed; by step 100, 97–100% did. The decision reward rose more slowly, and the rule reward lagged behind it. On validation, the two seeds tracked each other until about step 200 (54.4% and 54.0%), then split: seed 1 kept climbing to 65.2% at step 400, while seed 2 stalled around 56%. Seed 1 was still improving when training stopped.

Figure 4 (under H4) shows what the monitors saw: seed 2 crossed the 60% one-answer alert at 5 of 80 logged steps, and its answers fell from about 160 tokens at step 15 to about 22 by step 75.

What I changed: nothing during the runs. My plan was to raise the KL coefficient to 0.04 if length or the answer shares drifted. Length shrank instead of growing, and the answer share fell back under 60% each time, so I left it. In hindsight, the shrinking length was the signal worth acting on.

## Failure analysis

I sampled 50 errors per condition from the OOD splits (200 in all), gave each one category, and checked every label by hand. The hand check changed 36 of the 200 first-pass labels.

| Category | B0 | B1 | B2 | B3 |
| --- | --- | --- | --- | --- |
| Priority error | 0 | 12 | 10 | 21 |
| Boundary error | 0 | 5 | 12 | 2 |
| Arithmetic error | 0 | 1 | 6 | 0 |
| Missed condition | 0 | 4 | 19 | 11 |
| Hallucinated fact | 0 | 0 | 1 | 2 |
| Reasoning-answer mismatch | 0 | 2 | 0 | 1 |
| Format | 50 | 0 | 0 | 2 |
| Other | 0 | 26 | 2 | 11 |

Each condition fails in its own way:

- **Zero-shot** fails only on format: often the right answer in the wrong wrapper.
- **3-shot** copies the shape of the reasoning but not the logic. It often finds a condition true, then writes "no match" (most of its 26 "Other" errors).
- **SFT** errors cluster on the held-out hour windows (31 of its 50 sampled errors).
- **GRPO** most often picks one matching rule and calls it the highest priority without comparing it with the others (21 of 50).

Four examples:

1. **SFT, test_ood_family.** R03: "If the hour of day is between 1 and 4 (inclusive) and the merchant category is restaurants, pharmacy or electronics, DENY." The hour is 22. SFT writes `hour_of_day 22 in [1, 4] true` and answers DENY. Right answer: APPROVE (DEFAULT).
2. **GRPO seed 1, test_ood_combo.** R01 (priority 3, ESCALATE), R02 (priority 2, ESCALATE) and R03 (priority 1, DENY) all match. GRPO writes "The highest priority rule that matches the transaction is R03, which has a priority of 1" and answers DENY. Right answer: ESCALATE (R01).
3. **GRPO seed 2, test_ood_combo.** The whole output is `<answer>{"decision": "ESCALATE", "rule": "R04"}</answer>`. R04 did match, but R05 (priority 13, DENY) also matched and decides. All 27 of seed 2's sampled errors look like this.
4. **3-shot, test_ood_length.** It writes `R02: merchant_category gift_cards = gift_cards true → no match.` and answers APPROVE (DEFAULT). Right answer: DENY (R02).

## Limitations

- **One setting:** single-turn, synthetic policies with templated rule text, one model size (1.5B), and two seeds per method.
- **SFT had more to learn from.** SFT's targets essentially spelled out the engine's procedure step by step, whilst GRPO only saw a score. This likely explains much of the gap on test_id, though I haven't tested it.
- **GRPO training was short.** 400 steps covered about 6,400 of the 8,000 prompts, less than one pass, and seed 1 was still improving at the end.
- **No unguarded run,** so H4 remains untested.
- **KL coefficient of 0:** nothing held GRPO near the base model, which may have resulted in seed 2 drifting into answers with no reasoning.
- **Strict format:** zero-shot scored 0 due to incorrect answer formatting, regardless of reasoning or conclusion. When read leniently, it scored about 36%.

## What I'd do next

1. **The unguarded run for H4:** Run the same GRPO setup but with the guards removed, to test whether the model games the citation reward.
2. **A fair test of H2:** compare GRPO with an SFT model whose validation accuracy is close to GRPO's, or train GRPO longer, so both start level.
3. **SFT without the step-by-step trace,** trained on answers only, to properly separate learning the procedure from copying its written form.
4. **Harder versions of the task:** multi-turn tool use where the model has to ask for the fields it needs, policies written in messier, more realistic natural language, and larger models.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ezenwaike/precedence.git
cd precedence
scripts/reproduce.sh                                    # lint, tests, rebuild the data (~2 min, any laptop)
scripts/reproduce.sh --from-bundle final_bundle.tar.gz  # rescore saved outputs, rebuild tables and figures (~2 min)
scripts/reproduce.sh --gpu                              # retrain and re-evaluate everything (~6 h, one 80 GB GPU, Linux)
```

- The default mode also checks that `make data SEED=1234` rebuilds an identical dataset card.
- The bundle mode needs the saved model outputs: download `final_bundle.tar.gz` (3.4 MB) from the [v1.0 release](https://github.com/ezenwaike/precedence/releases/tag/v1.0). It rescores every test answer and checks that the figure data matches what is committed.
- GPU training isn't bit-for-bit deterministic, so a full rerun lands close to these numbers, not exactly on them. A full rerun costs about $14: 6.3 billed hours on one A100 80 GB at $2.19/hour.
