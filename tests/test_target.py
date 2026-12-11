"""Tests for the SFT target: reasoning built from the engine trace, then the answer."""

from __future__ import annotations

import json
import random
import re

from precedence.dsl.schema import Family
from precedence.engine.evaluate import evaluate
from precedence.gen.cases import number_rules
from precedence.gen.families import sample_rule
from precedence.render.target import completion, format_answer, reasoning
from tests.helpers import cond, policy, rule, txn


def test_spec_example() -> None:
    p = policy(
        rule("R01", 4, "DENY", cond("account_age_days", "lt", 30), cond("amount_usd", "gt", 900)),
        rule(
            "R02",
            9,
            "APPROVE",
            cond("customer_tier", "eq", "premium"),
            cond("amount_usd", "lt", 5000),
        ),
        rule("R03", 7, "ESCALATE", cond("txn_count_24h", "ge", 6)),
    )
    t = txn(amount_usd=1240.50, account_age_days=12)
    assert reasoning(p, t, evaluate(p, t)) == (
        "R01: account_age_days 12 < 30 true; amount_usd 1240.50 > 900 true → matches.\n"
        "R02: customer_tier standard = premium false → no match.\n"
        "R03: txn_count_24h 3 ≥ 6 false → no match.\n"
        "Matched: R01 (priority 4). Highest priority: R01 → DENY."
    )


def test_no_match_goes_to_default() -> None:
    p = policy(rule("R01", 1, "DENY", cond("amount_usd", "gt", 5000)))
    t = txn()
    assert reasoning(p, t, evaluate(p, t)) == (
        "R01: amount_usd 1240.50 > 5000 false → no match.\nNo rule matches → DEFAULT → APPROVE."
    )


def test_conflict_names_every_match_and_the_winner() -> None:
    p = policy(
        rule("R01", 3, "ESCALATE", cond("amount_usd", "gt", 500)),
        rule("R02", 9, "DENY", cond("amount_usd", "gt", 1000)),
    )
    t = txn()
    assert reasoning(p, t, evaluate(p, t)).splitlines()[-1] == (
        "Matched: R01 (priority 3), R02 (priority 9). Highest priority: R02 → DENY."
    )


def test_sum_sets_windows_bools_and_cents() -> None:
    p = policy(
        rule("R01", 2, "ESCALATE", cond("amount_usd + amount_24h_usd", "gt", 3000)),
        rule(
            "R02",
            5,
            "DENY",
            cond("merchant_category", "in", ["electronics", "gaming"]),
            cond("hour_of_day", "between", [0, 5]),
        ),
        rule("R03", 6, "DENY", cond("device_new", "eq", True)),
        rule("R04", 7, "DENY", cond("region", "ne", "REGION_A")),
        rule("R05", 8, "DENY", cond("amount_usd", "gt", 1240.5)),
    )
    t = txn()  # amount 1240.50, 24h 2100.00, electronics, hour 14, old device, REGION_A
    assert reasoning(p, t, evaluate(p, t)).splitlines() == [
        "R01: amount_usd + amount_24h_usd 1240.50 + 2100.00 = 3340.50 > 3000 true → matches.",
        "R02: merchant_category electronics in [electronics, gaming] true; "
        "hour_of_day 14 in [0, 5] false → no match.",
        "R03: device_new false = true false → no match.",
        "R04: region REGION_A ≠ REGION_A false → no match.",
        "R05: amount_usd 1240.50 > 1240.50 false → no match.",
        "Matched: R01 (priority 2). Highest priority: R01 → ESCALATE.",
    ]


def test_conditions_stop_at_the_first_false_one() -> None:
    p = policy(
        rule("R01", 1, "DENY", cond("account_age_days", "lt", 30), cond("amount_usd", "gt", 900))
    )
    t = txn()  # account 400 days old: the first condition already fails
    assert reasoning(p, t, evaluate(p, t)).splitlines()[0] == (
        "R01: account_age_days 400 < 30 false → no match."
    )


def test_rules_are_explained_in_id_order() -> None:
    p = policy(
        rule("R02", 2, "DENY", cond("amount_usd", "gt", 5000)),
        rule("R01", 1, "DENY", cond("amount_usd", "gt", 6000)),
    )
    t = txn()
    lines = reasoning(p, t, evaluate(p, t)).splitlines()
    assert [line[:3] for line in lines[:2]] == ["R01", "R02"]


def test_answer_block_matches_the_prompt_format() -> None:
    assert format_answer("DENY", "R01") == '<answer>{"decision": "DENY", "rule": "R01"}</answer>'


def test_completion_answer_agrees_with_the_engine() -> None:
    families = [f for f in Family if f is not Family.F8_NIGHT_WINDOW]
    for seed in range(200):
        rng = random.Random(seed)
        drafts = [sample_rule(rng.choice(families), rng) for _ in range(rng.randint(2, 8))]
        p = number_rules(drafts, rng.sample(range(1, 21), len(drafts)), rng)
        t = txn(amount_usd=rng.randint(100, 2_000_000) / 100, hour_of_day=rng.randint(0, 23))
        result = evaluate(p, t)
        text = completion(p, t, result)
        assert text.startswith("<reasoning>\n") and "\n</reasoning>\n<answer>" in text
        answer = json.loads(re.fullmatch(r"(?s).*<answer>(.*)</answer>", text).group(1))
        assert answer == {"decision": result.decision.value, "rule": result.rule_id}
        assert len(text.split("\n</reasoning>")[0].splitlines()) == len(p.rules) + 2
