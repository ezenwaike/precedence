"""Tests for the prompt renderer, including snapshot tests with a fixed seed."""

from __future__ import annotations

import os
import random
import re
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from precedence.dsl.schema import (
    FIELD_KIND,
    Family,
    FieldKind,
    FieldName,
    Policy,
    Transaction,
)
from precedence.gen.cases import number_rules
from precedence.gen.families import rule_text, sample_rule
from precedence.render.prompt import (
    ANSWER_INSTRUCTIONS,
    POLICY_HEADER,
    SYSTEM_PROMPT,
    as_messages,
    format_value,
    render,
)
from tests.helpers import cond, policy, rule, txn
from tests.strategies import transactions

SNAPSHOTS = Path(__file__).parent / "snapshots"


def spec_example() -> tuple[Policy, Transaction]:
    """The policy and transaction from SPEC.md's prompt example, plus two distractors."""
    when_1 = (cond("account_age_days", "lt", 30), cond("amount_usd", "gt", 900))
    when_2 = (cond("customer_tier", "eq", "premium"), cond("amount_usd", "lt", 5000))
    when_3 = (cond("txn_count_24h", "ge", 6),)
    p = policy(
        rule("R01", 4, "DENY", *when_1, family="F5_new_account", text=rule_text(when_1, "DENY")),
        rule(
            "R02",
            9,
            "APPROVE",
            *when_2,
            family="F9_trusted_override",
            text=rule_text(when_2, "APPROVE"),
        ),
        rule(
            "R03", 7, "ESCALATE", *when_3, family="F3_velocity", text=rule_text(when_3, "ESCALATE")
        ),
    )
    t = txn(amount_usd=1240.50, account_age_days=12, loyalty_points=820, cart_item_count=3)
    return p, t


def sampled_example(seed: int) -> tuple[Policy, Transaction, random.Random]:
    """Six sampled rules with random priorities, numbered by `number_rules`."""
    rng = random.Random(seed)
    families = [
        Family.F1_THRESHOLD,
        Family.F2_CATEGORY_BLOCK,
        Family.F4_GEO_MISMATCH,
        Family.F6_NEW_DEVICE,
        Family.F9_TRUSTED_OVERRIDE,
        Family.F10_CUMULATIVE,
    ]
    drafts = [sample_rule(f, rng) for f in families]
    p = number_rules(drafts, rng.sample(range(1, 21), len(drafts)), rng)
    t = txn(
        amount_usd=87.25,
        merchant_category="gift_cards",
        channel="phone",
        region="REGION_D",
        ip_distance_km=2350,
        account_age_days=5,
        txn_count_24h=11,
        amount_24h_usd=0.0,
        device_new=True,
        customer_tier="premium",
        hour_of_day=3,
        saved_payees=4,
        session_duration_s=310,
        statement_cycle_day=17,
    )
    return p, t, rng


def sections(prompt: str) -> list[str]:
    return prompt.split("\n\n")


def read_transaction(prompt: str) -> dict[str, str]:
    lines = sections(prompt)[2].split("\n")
    assert lines[0] == "TRANSACTION"
    pairs = [line.split(": ", 1) for line in lines[1:]]
    names = [name for name, _ in pairs]
    assert len(names) == len(set(names)), "a field appears twice"
    return dict(pairs)


# --------------------------------------------------------------------------------------
# Matches the spec
# --------------------------------------------------------------------------------------


def test_spec_example_rules_render_word_for_word() -> None:
    p, t = spec_example()
    assert sections(render(p, t, random.Random(0)))[1] == (
        "[R01 | priority 4] If the account is less than 30 days old and the amount is over "
        "$900, DENY.\n"
        "[R02 | priority 9] If the customer tier is premium and the amount is under $5,000, "
        "APPROVE.\n"
        "[R03 | priority 7] If there were at least 6 transactions in the last 24 hours, ESCALATE."
    )


def test_prompt_has_the_spec_layout() -> None:
    p, t = spec_example()
    parts = sections(render(p, t, random.Random(0)))
    assert len(parts) == 4
    assert parts[0] == (
        "POLICY\n"
        "Check every rule. Among the rules whose conditions are ALL true, the one with the\n"
        "highest priority decides. If no rule matches, the decision is APPROVE with rule DEFAULT."
    )
    assert parts[0] == POLICY_HEADER
    assert parts[2].startswith("TRANSACTION\n")
    assert parts[3] == ANSWER_INSTRUCTIONS
    assert parts[3] == (
        "Think step by step inside <reasoning> tags, then answer inside <answer> tags as JSON:\n"
        '<answer>{"decision": "APPROVE|DENY|ESCALATE", "rule": "R01|...|DEFAULT"}</answer>'
    )


def test_chat_messages() -> None:
    assert SYSTEM_PROMPT == (
        "You are a transaction review agent. Apply the policy exactly as written."
    )
    assert as_messages("PROMPT") == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "PROMPT"},
    ]


# --------------------------------------------------------------------------------------
# Rules section
# --------------------------------------------------------------------------------------


def test_rules_are_listed_in_id_order() -> None:
    p, t = spec_example()
    reversed_policy = Policy(rules=tuple(reversed(p.rules)))
    lines = sections(render(reversed_policy, t, random.Random(0)))[1].split("\n")
    assert [line[1:4] for line in lines] == ["R01", "R02", "R03"]


def test_rule_section_does_not_depend_on_the_seed() -> None:
    p, t, _ = sampled_example(5)
    rule_sections = {sections(render(p, t, random.Random(s)))[1] for s in range(20)}
    assert len(rule_sections) == 1


# --------------------------------------------------------------------------------------
# Transaction section
# --------------------------------------------------------------------------------------


def test_value_formats() -> None:
    assert format_value("amount_usd", 1240.5) == "1240.50"
    assert format_value("amount_usd", 0.29) == "0.29"
    assert format_value("amount_usd", 20000.0) == "20000.00"
    assert format_value("amount_24h_usd", 0.0) == "0.00"
    assert format_value("amount_24h_usd", 36491.59) == "36491.59"
    assert format_value("device_new", True) == "true"
    assert format_value("device_new", False) == "false"
    assert format_value("ip_distance_km", 2350) == "2350"
    assert format_value("region", "REGION_D") == "REGION_D"
    assert format_value("loyalty_points", 820) == "820"


def _parse(name: str, text: str) -> bool | int | float | str:
    """Turn one rendered value back into a Python value (distractors are ints in tests)."""
    if name not in {f.value for f in FieldName}:
        return int(text)
    kind = FIELD_KIND[FieldName(name)]
    if kind is FieldKind.MONEY:
        assert re.fullmatch(r"\d+\.\d\d", text), text
        return float(text)
    if kind is FieldKind.INT:
        return int(text)
    if kind is FieldKind.BOOL:
        return {"true": True, "false": False}[text]
    return text


@given(transactions(), st.integers(0, 2**32))
def test_transaction_section_reads_back_to_the_transaction(t: Transaction, seed: int) -> None:
    p, _ = spec_example()
    shown = read_transaction(render(p, t, random.Random(seed)))
    assert Transaction(**{name: _parse(name, text) for name, text in shown.items()}) == t


def test_same_seed_same_prompt() -> None:
    p, t, _ = sampled_example(5)
    assert render(p, t, random.Random(42)) == render(p, t, random.Random(42))


def test_field_order_is_shuffled() -> None:
    p, t = spec_example()
    orders = [tuple(read_transaction(render(p, t, random.Random(s)))) for s in range(50)]
    assert len(set(orders)) == 50
    assert len({order[0] for order in orders}) > 5  # no field is always first


def test_order_depends_only_on_contents_and_seed() -> None:
    # The same transaction built with distractors in a different order renders the same.
    a = txn(loyalty_points=1, saved_payees=2)
    b = txn(saved_payees=2, loyalty_points=1)
    p, _ = spec_example()
    assert render(p, a, random.Random(3)) == render(p, b, random.Random(3))


def test_rendering_leaves_the_global_random_state_alone() -> None:
    p, t, _ = sampled_example(5)
    random.seed(7)
    state = random.getstate()
    render(p, t, random.Random(1))
    assert random.getstate() == state


# --------------------------------------------------------------------------------------
# Snapshots: the exact prompt text for a fixed seed. If one fails, the prompt changed. Only
# regenerate (UPDATE_SNAPSHOTS=1 make test) when the change is intended, and say so in the
# commit: a prompt change makes earlier datasets and results incomparable.
# --------------------------------------------------------------------------------------


def check_snapshot(name: str, text: str) -> None:
    path = SNAPSHOTS / name
    if os.environ.get("UPDATE_SNAPSHOTS"):
        path.parent.mkdir(exist_ok=True)
        path.write_text(text + "\n")
    assert path.exists(), f"missing snapshot {path.name}; run UPDATE_SNAPSHOTS=1 make test"
    assert text + "\n" == path.read_text()


def test_snapshot_spec_example() -> None:
    p, t = spec_example()
    check_snapshot("spec_example_seed_0.txt", render(p, t, random.Random(0)))


def test_snapshot_sampled_policy() -> None:
    p, t, rng = sampled_example(1234)
    check_snapshot("sampled_seed_1234.txt", render(p, t, rng))
