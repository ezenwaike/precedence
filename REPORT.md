# Precedence report

## Results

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
