# Decisions

One entry per decision, in your own words: what you chose, what else you considered, and why.
Newest at the bottom.

### 2026-12-08 — Retaining monetary fractional accuracy
- **Decision:** Rather than expressing cents as a decimal, I have chosen to express them as a whole number (ex: 1.50 dollars -> 150 cents) in the engine. This is relevant to the arithmetic done in F10.
- **Options considered:** I considered simply rounding the number after adding, but this adds an extra layer of careful arithmetic whereas comparing whole cents is correct by design. Another option was to simply leave it as is, but this would result in the model being rewarded for incorrect answers.
- **Why:** Given that computers store numbers in binary, certain decimals can't be written exactly in binary and will always be very slightly off. For example, a computer calculates 6203.64 + 36491.59 = 42695.229999999996 which would cause a ≥ 42695.23 check to fail.

### 2026-12-10 — Repeated families within a policy
- **Decision:** I have chosen to allow repeated families within a policy. Up to 3 rules per family in every split, no identical conditions, weighted family choices, and reporting of each family count per split.
- **Options considered:** I considered allowing repeats, capping training at 6 rules (capping at 6 rules changes the spec and weakens the length test), or dropping the held-out pairs (dropping the pairs loses the OOD-combo test).
- **Why:** Without repeats, 7 and 8 rule policies are impossible, because F8 is held out, and only one family from each held-out pair is allowed, so a policy can use at most 6 different families. An initial concern of mine was whether allowing repeats would introduce bias in the data, however banning repeats was more likely to introduce this bias in the data. Allowing repeats can actually balance the families. It keeps the OOD-length test clean and consistent, such as a 12 rule OOD-length policy that features repeat families. Without repeats, this test would differ from training in two ways: length and repeat. Repeats can also provide better test cases; nested rules like "over $500" and "over $5,000" check that the model follows priority rather than preferring the more specific rule.

### 2026-12-10 — One change per held-out test
- **Decision:** I have chosen to restrict each test change to exactly one thing (OOD-combo: only the held out pair is new, OOD-family: only F8 is new, OOD-length: only the length (9-12 rules) is new) whilst everything else matches training.
- **Options considered:** I could either allow for testing of multiple changes in a single test, or limit each test to a single change.
- **Why:** I chose to limit each test to exactly one change because in the event that the model scored badly, it would be difficult to pinpoint which change was the driving factor for the low score. For example: if OOD-length policies could also include F8, a low score could come from the length or from the unseen family. With this decision, each result would mean one thing. While a test where several things change at once may more closely mirror real life, explaining the results would be extremely difficult. Two limits remain: F8 also brings a new field and operator, and longer or combo policies have more matching rules, so I'll compare against test-ID at the same number of matches.

### 2026-12-10 — How to handle F9's priority
- **Decision:** I have chosen to have F9's priority come from the top half, allowing some higher priority rules the opportunity to match and beat it as F9 outranks each other rule about 3 times in 4, at every policy length
- **Options considered:** I could always give F9 top priority, have it come from the top half, or give it a random priority like every other rule.
- **Why:** This choice cuts shortcuts; whenever F9 meets another matching rule, the model has to compare priorities. For example: premium and under the limit means APPROVE. It keeps some held out tests such as (F2, F9) meaningful as sometimes the block wins and sometimes the override does. It keeps my spec's intent, allowing F9 to still act like an override most of the time. The label balance also stays reachable, given that F9 still wins often.

### 2026-12-16 — Rules usually take their family's typical action
- **Decision:** I have chosen to have each rule take its family's typical action 70% of the time, and the other of DENY or ESCALATE otherwise. F1 has no typical action, so it splits 50/50, and F9 always approves.
- **Options considered:** I could give every family a fixed action, or let the action vary.
- **Why:** With fixed actions, the model could guess the decision from the shape of a rule without reading what it says. Varying the action forces the model to read each rule's action. My spec's family table says "typical", not "always", so this keeps the intent.

### 2026-12-16 — Random rule numbering
- **Decision:** I have chosen to shuffle rule IDs R01 to Rk when a policy is built, and the prompt shows them exactly as stored.
- **Options considered:** I could number rules in priority order, in the order they were generated, or have the renderer renumber them.
- **Why:** If IDs followed priority, the model could pick the winning rule from its number alone. Shuffled IDs carry no hint. Because the renderer never renames rules, the prompt and the gold label always agree about which rule is which.

### 2026-12-18 — F9 loses in at least a quarter of its matches
- **Decision:** I have chosen to have a higher-priority rule decides at least 25% of the time in examples where an F9 rule matches.
- **Options considered:** I could leave it to chance or set a minimum.
- **Why:** Left to chance, F9 decided 96% of the time it matched, because the APPROVE target filled the data with F9 wins. That is the "F9 means APPROVE" shortcut my F9 priority decision is meant to prevent. With the minimum, F9 decides about 72% of the time it matches, close to the 75% I chose.

### 2026-12-18 — F8 matches in at least half of the OOD-family test
- **Decision:** I chose to have an F8 rule match in at least 50% of the OOD-family test's examples.
- **Options considered:** I could leave it to chance or require it.
- **Why:** By chance, F8 would match only about 4% of the time, so a model could mostly ignore the new family and still score well, and the test wouldn't measure what it is meant to. The OOD-combo test already has the same 50% rule for its held-out pairs.

### 2026-12-18 — Accepting F9's lower win rate in the OOD-combo test
- **Decision:** I have chosen to keep and report this difference rather than fixing it.
- **Options considered:** I could accept it, or change the generator to tie the held-out pairs to answer types and even it out.
- **Why:** F9 decides about 60% of the time in the OOD-combo test, against 72% in training. It is a side effect of requiring the held-out pair to match while keeping the 35/35/30 answer mix. The difference is measured and shown in the dataset card, so it can be reported, and fixing it would mean rebuilding and rechecking every split.

### 2026-12-18 — Accepting "deny" as DENY
- **Decision:** I have chosen to have the answer parser forgive capital letters and surrounding spaces in the decision and rule ("deny" counts as DENY, "r01" as R01). Anything else, such as "Denied" or "R1", scores 0.
- **Options considered:** I could match strictly, or forgive case and spaces.
- **Why:** Strict casing would lower the untrained baselines for a reason that has nothing to do with following rules, which would make the gain from training look bigger than it is. Forgiving case can't turn a wrong answer into a right one. Every scored answer records whether it was normalized, so I can report how often it happened.

### 2026-12-18 — How two metrics treat unparsed answers
- **Decision:** I have chosen to hav ethe the grounded-citation rate count only answers that parsed, and cite DEFAULT counts as grounded when no rule matches. For macro-F1, an unparsed answer counts as a miss for its true class, and a class that never appears in a group is left out of that group's average.
- **Options considered:** I could count unparsed answers as ungrounded or leave them out, and count absent classes as zero or leave them out.
- **Why:** Format failures already have their own metric, the format-valid rate. Mixing them into the grounded rate would hide whether the model cites rules that really match. Leaving absent classes out stops a group like "F9 decided", where every correct answer is APPROVE, from being capped at a misleading 33% macro-F1.

### 2026-12-18 — The 3-shot examples
- **Decision:** I chose to have B1 uss three solved train-SFT examples, one APPROVE, one DENY and one ESCALATE, given as earlier chat turns before the question. The same three are used for every question in a run.
- **Options considered:** I could draw new examples for each question or use a fixed set, and pick any three or one per decision.
- **Why:** A fixed set makes runs reproducible, and every model sees identical demonstrations. One per decision means the examples don't push the model toward any one answer.

### 2026-12-18 — Test splits locked behind --final
- **Decision:** I chose to have the eval script refuses to score a test split unless I pass --final.
- **Options considered:** I could rely on discipline alone, or add a guard to the script.
- **Why:** My spec says test splits are scored once, after every checkpoint is frozen. The guard makes it impossible to see test results by accident, for example by typing the wrong split name while choosing a checkpoint.

### 2026-12-19 — GRPO settings my spec leaves to TRL
- **Decision:** I have chosen to keep TRL's defaults (version 1.20.0): the KL coefficient (beta) is 0, so no reference model is loaded, and the loss type is "dapo". Every run records the resolved values in its run.json.
- **Options considered:** For the KL coefficient, TRL's default or 0.04, the fallback my spec lists if the output drifts or degenerates.
- **Why:** My spec says to start at TRL's default and write down which one I used. With beta at 0, nothing pulls the model back toward the base model, so I will watch completion length and the class shares, and switch to 0.04 if they drift.
