"""Render a policy and a transaction as the prompt in SPEC.md ("Prompt and response format").

The rules are listed in ID order (IDs are already random with respect to priority; see
`gen.cases.number_rules`). The transaction's fields, distractors included, are shuffled with
the `rng` passed in, so the model cannot rely on a field's position.

Values are printed the way the record stores them: money with exactly 2 decimals and no
thousands separator (1240.50), integers as-is, booleans as true/false, enums by value.
"""

from __future__ import annotations

import random

from precedence.dsl.schema import FIELD_KIND, FieldKind, FieldName, Policy, Transaction, to_cents

SYSTEM_PROMPT = "You are a transaction review agent. Apply the policy exactly as written."

POLICY_HEADER = (
    "POLICY\n"
    "Check every rule. Among the rules whose conditions are ALL true, the one with the\n"
    "highest priority decides. If no rule matches, the decision is APPROVE with rule DEFAULT."
)

ANSWER_INSTRUCTIONS = (
    "Think step by step inside <reasoning> tags, then answer inside <answer> tags as JSON:\n"
    '<answer>{"decision": "APPROVE|DENY|ESCALATE", "rule": "R01|...|DEFAULT"}</answer>'
)


_MONEY_FIELDS = frozenset(f.value for f in FieldName if FIELD_KIND[f] is FieldKind.MONEY)


def format_value(name: str, value: bool | int | float | str) -> str:
    """One transaction value as it appears in the prompt."""
    if name in _MONEY_FIELDS:
        cents = to_cents(value)  # exact, so 0.29 prints as 0.29, never 0.28
        return f"{cents // 100}.{cents % 100:02d}"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def render_rules(policy: Policy) -> str:
    rules = sorted(policy.rules, key=lambda r: r.id)
    return "\n".join(f"[{r.id} | priority {r.priority}] {r.text}" for r in rules)


def render_transaction(txn: Transaction, rng: random.Random) -> str:
    """'name: value' lines for every field and distractor, in an order drawn from `rng`."""
    values = txn.model_dump(mode="json")  # includes distractors; enums become their values
    # Fixed order before the shuffle (schema fields, then distractors by name), so the output
    # depends only on the transaction's contents and the rng, not on how it was built.
    names = [*Transaction.model_fields, *sorted(txn.distractors)]
    lines = [f"{name}: {format_value(name, values[name])}" for name in names]
    rng.shuffle(lines)
    return "TRANSACTION\n" + "\n".join(lines)


def render(policy: Policy, txn: Transaction, rng: random.Random) -> str:
    """The user message: policy, transaction, and the answer instructions."""
    return "\n\n".join(
        [
            POLICY_HEADER,
            render_rules(policy),
            render_transaction(txn, rng),
            ANSWER_INSTRUCTIONS,
        ]
    )


def as_messages(prompt: str) -> list[dict[str, str]]:
    """The chat form used for training and evaluation: system message plus the prompt."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]
