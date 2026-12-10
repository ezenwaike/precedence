"""Tests for the rule-family templates F1-F10."""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any

import pytest

from precedence.dsl.schema import (
    Action,
    Condition,
    Family,
    FieldName,
    MerchantCategory,
    Op,
    Rule,
)
from precedence.engine.evaluate import evaluate
from precedence.gen.families import (
    FAMILIES,
    TYPICAL_ACTION,
    RuleDraft,
    describe,
    rule_text,
    sample_rule,
)
from tests.helpers import cond, policy, txn

SEEDS = range(300)
F = FieldName


def drafts(family: Family) -> list[RuleDraft]:
    return [sample_rule(family, random.Random(seed)) for seed in SEEDS]


def shape(draft: RuleDraft) -> tuple[tuple[FieldName, Op], ...]:
    return tuple((c.field, c.op) for c in draft.when)


# --------------------------------------------------------------------------------------
# Registry and determinism
# --------------------------------------------------------------------------------------


def test_every_family_has_a_sampler() -> None:
    assert set(FAMILIES) == set(Family)


@pytest.mark.parametrize("family", list(Family))
def test_same_seed_gives_the_same_rule(family: Family) -> None:
    for seed in range(50):
        assert sample_rule(family, random.Random(seed)) == sample_rule(family, random.Random(seed))


@pytest.mark.parametrize("family", list(Family))
def test_different_seeds_give_different_rules(family: Family) -> None:
    # F7 has only 6 possible rules (K = 1, 2 or 3, each DENY or ESCALATE); all should occur.
    expected = 6 if family is Family.F7_DISPUTE_HISTORY else 20
    assert len({d.text for d in drafts(family)}) >= expected


def test_sampling_leaves_the_global_random_state_alone() -> None:
    random.seed(12345)
    state = random.getstate()
    for family in Family:
        for seed in range(20):
            sample_rule(family, random.Random(seed))
    assert random.getstate() == state


@pytest.mark.parametrize("family", list(Family))
def test_draft_becomes_a_valid_rule(family: Family) -> None:
    for draft in drafts(family)[:50]:
        rule = draft.to_rule("R07", 12)
        assert isinstance(rule, Rule)
        assert (rule.id, rule.priority, rule.family) == ("R07", 12, family)
        assert (rule.action, rule.when, rule.text) == (draft.action, draft.when, draft.text)


# --------------------------------------------------------------------------------------
# Each family's pattern (SPEC.md, "Rule families")
# --------------------------------------------------------------------------------------

SHAPES: dict[Family, set[tuple[tuple[FieldName, Op], ...]]] = {
    Family.F1_THRESHOLD: {((F.AMOUNT_USD, Op.GT),)},
    Family.F2_CATEGORY_BLOCK: {
        ((F.MERCHANT_CATEGORY, Op.IN),),
        ((F.MERCHANT_CATEGORY, Op.IN), (F.AMOUNT_USD, Op.GT)),
    },
    Family.F3_VELOCITY: {((F.TXN_COUNT_24H, Op.GE),)},
    Family.F4_GEO_MISMATCH: {((F.REGION, Op.NE), (F.IP_DISTANCE_KM, Op.GT))},
    Family.F5_NEW_ACCOUNT: {((F.ACCOUNT_AGE_DAYS, Op.LT), (F.AMOUNT_USD, Op.GT))},
    Family.F6_NEW_DEVICE: {((F.DEVICE_NEW, Op.EQ), (F.CHANNEL, Op.EQ), (F.AMOUNT_USD, Op.GT))},
    Family.F7_DISPUTE_HISTORY: {((F.PRIOR_DISPUTES_90D, Op.GE),)},
    Family.F8_NIGHT_WINDOW: {((F.HOUR_OF_DAY, Op.BETWEEN), (F.MERCHANT_CATEGORY, Op.IN))},
    Family.F9_TRUSTED_OVERRIDE: {((F.CUSTOMER_TIER, Op.EQ), (F.AMOUNT_USD, Op.LT))},
    Family.F10_CUMULATIVE: {((F.AMOUNT_PLUS_24H, Op.GT),)},
}


@pytest.mark.parametrize("family", list(Family))
def test_family_has_its_pattern(family: Family) -> None:
    seen = {shape(d) for d in drafts(family)}
    assert all(d.family is family for d in drafts(family))
    assert seen == SHAPES[family]  # every allowed shape occurs, and nothing else


def test_fixed_operands() -> None:
    assert {d.when[0].value for d in drafts(Family.F4_GEO_MISMATCH)} == {"REGION_A"}
    assert {(d.when[0].value, d.when[1].value) for d in drafts(Family.F6_NEW_DEVICE)} == {
        (True, "online")
    }
    assert {d.when[0].value for d in drafts(Family.F9_TRUSTED_OVERRIDE)} == {"premium"}


# Every threshold must sit inside its field's range, so a rule can both match and not match.
RANGES: dict[tuple[Family, FieldName], tuple[int, int]] = {
    (Family.F1_THRESHOLD, F.AMOUNT_USD): (100, 10_000),
    (Family.F2_CATEGORY_BLOCK, F.AMOUNT_USD): (50, 2_000),
    (Family.F3_VELOCITY, F.TXN_COUNT_24H): (3, 15),
    (Family.F4_GEO_MISMATCH, F.IP_DISTANCE_KM): (50, 5_000),
    (Family.F5_NEW_ACCOUNT, F.ACCOUNT_AGE_DAYS): (7, 365),
    (Family.F5_NEW_ACCOUNT, F.AMOUNT_USD): (100, 5_000),
    (Family.F6_NEW_DEVICE, F.AMOUNT_USD): (50, 2_000),
    (Family.F7_DISPUTE_HISTORY, F.PRIOR_DISPUTES_90D): (1, 3),
    (Family.F9_TRUSTED_OVERRIDE, F.AMOUNT_USD): (500, 10_000),
    (Family.F10_CUMULATIVE, F.AMOUNT_PLUS_24H): (1_000, 40_000),
}


@pytest.mark.parametrize(("family", "field"), list(RANGES))
def test_threshold_in_range(family: Family, field: FieldName) -> None:
    lo, hi = RANGES[(family, field)]
    values = [c.value for d in drafts(family) for c in d.when if c.field is field]
    assert values
    assert all(isinstance(v, int) and lo <= v <= hi for v in values)
    assert len(set(values)) > 2


def test_money_and_distance_thresholds_are_round_numbers() -> None:
    # At most 2 significant figures: $85, $1,200, 4,700 km (never $1,237).
    round_fields = {F.AMOUNT_USD, F.IP_DISTANCE_KM, F.AMOUNT_PLUS_24H}
    for family in Family:
        for d in drafts(family):
            for c in d.when:
                if c.field in round_fields:
                    assert len(str(c.value).rstrip("0")) <= 2, (family, c)


def test_night_window_is_inclusive_and_at_night() -> None:
    windows = {d.when[0].value for d in drafts(Family.F8_NIGHT_WINDOW)}
    assert all(0 <= lo <= 2 and 4 <= hi <= 6 for lo, hi in windows)
    assert len(windows) == 9  # every (lo, hi) combination occurs


@pytest.mark.parametrize("family", [Family.F2_CATEGORY_BLOCK, Family.F8_NIGHT_WINDOW])
def test_category_sets(family: Family) -> None:
    order = [m.value for m in MerchantCategory]
    sizes = Counter()
    used = set()
    for d in drafts(family):
        (categories,) = [c.value for c in d.when if c.field is F.MERCHANT_CATEGORY]
        assert len(set(categories)) == len(categories)
        assert list(categories) == sorted(categories, key=order.index)
        sizes[len(categories)] += 1
        used |= set(categories)
    assert set(sizes) == {1, 2, 3}
    assert used == set(order)


# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------


def test_trusted_override_always_approves() -> None:
    assert {d.action for d in drafts(Family.F9_TRUSTED_OVERRIDE)} == {Action.APPROVE}


@pytest.mark.parametrize("family", [f for f in Family if f is not Family.F9_TRUSTED_OVERRIDE])
def test_other_families_deny_or_escalate(family: Family) -> None:
    assert {d.action for d in drafts(family)} == {Action.DENY, Action.ESCALATE}


@pytest.mark.parametrize("family", list(TYPICAL_ACTION))
def test_typical_action_is_most_common(family: Family) -> None:
    share = sum(d.action is TYPICAL_ACTION[family] for d in drafts(family)) / len(SEEDS)
    assert 0.6 < share < 0.8  # TYPICAL_ACTION_SHARE is 0.7


def test_threshold_family_splits_its_two_actions() -> None:
    share = sum(d.action is Action.DENY for d in drafts(Family.F1_THRESHOLD)) / len(SEEDS)
    assert 0.4 < share < 0.6


# --------------------------------------------------------------------------------------
# Rule text
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("conditions", "action", "expected"),
    [
        # The spec's own examples, word for word.
        (
            [
                cond("merchant_category", "in", ["gift_cards", "crypto_exchange"]),
                cond("amount_usd", "gt", 250),
            ],
            "DENY",
            "If the merchant category is gift_cards or crypto_exchange and the amount is "
            "over $250, DENY.",
        ),
        (
            [cond("account_age_days", "lt", 30), cond("amount_usd", "gt", 900)],
            "DENY",
            "If the account is less than 30 days old and the amount is over $900, DENY.",
        ),
        (
            [cond("customer_tier", "eq", "premium"), cond("amount_usd", "lt", 5000)],
            "APPROVE",
            "If the customer tier is premium and the amount is under $5,000, APPROVE.",
        ),
        (
            [cond("txn_count_24h", "ge", 6)],
            "ESCALATE",
            "If there were at least 6 transactions in the last 24 hours, ESCALATE.",
        ),
        # One of each remaining clause.
        (
            [cond("region", "ne", "REGION_A"), cond("ip_distance_km", "gt", 1200)],
            "ESCALATE",
            "If the region is not REGION_A and the IP distance is over 1,200 km, ESCALATE.",
        ),
        (
            [
                cond("device_new", "eq", True),
                cond("channel", "eq", "online"),
                cond("amount_usd", "gt", 75),
            ],
            "ESCALATE",
            "If the device is new and the channel is online and the amount is over $75, ESCALATE.",
        ),
        (
            [cond("prior_disputes_90d", "ge", 1)],
            "DENY",
            "If there were at least 1 dispute in the last 90 days, DENY.",
        ),
        (
            [cond("prior_disputes_90d", "ge", 2)],
            "DENY",
            "If there were at least 2 disputes in the last 90 days, DENY.",
        ),
        (
            [
                cond("hour_of_day", "between", [0, 5]),
                cond("merchant_category", "in", ["electronics", "gaming", "jewelry"]),
            ],
            "ESCALATE",
            "If the hour of day is between 0 and 5 (inclusive) and the merchant category is "
            "electronics, gaming or jewelry, ESCALATE.",
        ),
        (
            [cond("amount_usd + amount_24h_usd", "gt", 12000)],
            "ESCALATE",
            "If the amount plus the amount spent in the last 24 hours is over $12,000, ESCALATE.",
        ),
        (
            [cond("amount_usd", "gt", 1240.5)],
            "DENY",
            "If the amount is over $1,240.50, DENY.",
        ),
    ],
)
def test_rule_text(conditions: list[Condition], action: str, expected: str) -> None:
    assert rule_text(tuple(conditions), Action(action)) == expected


def test_describe_refuses_a_pair_no_family_uses() -> None:
    with pytest.raises(ValueError, match="no wording"):
        describe(cond("hour_of_day", "lt", 5))


# A reader for rule text, written separately from `describe`: it turns each clause back into
# a condition. If a sampled rule's text reads back to its own conditions, the text says
# exactly what the engine checks (the hand-written cases above pin what the words mean).
_N = r"(\d[\d,]*)"
_MONEY = r"\$(\d[\d,]*(?:\.\d\d)?)"
_CATS = r"([a-z_]+(?:, [a-z_]+)*(?: or [a-z_]+)?)"


def _num(s: str) -> int:
    return int(s.replace(",", ""))


def _usd(s: str) -> float:
    return float(s.replace(",", ""))


def _cats(s: str) -> list[str]:
    return re.split(r", | or ", s)


CLAUSES: list[tuple[str, str, str, Any]] = [
    (rf"the amount is over {_MONEY}", "amount_usd", "gt", _usd),
    (rf"the amount is under {_MONEY}", "amount_usd", "lt", _usd),
    (rf"the merchant category is {_CATS}", "merchant_category", "in", _cats),
    (rf"there were at least {_N} transactions? in the last 24 hours", "txn_count_24h", "ge", _num),
    (r"the region is not (REGION_[A-F])", "region", "ne", str),
    (rf"the IP distance is over {_N} km", "ip_distance_km", "gt", _num),
    (rf"the account is less than {_N} days? old", "account_age_days", "lt", _num),
    (r"the device is (new)", "device_new", "eq", lambda _: True),
    (r"the channel is (online|in_store|phone)", "channel", "eq", str),
    (rf"there were at least {_N} disputes? in the last 90 days", "prior_disputes_90d", "ge", _num),
    (r"the hour of day is between (\d+ and \d+) \(inclusive\)", "hour_of_day", "between",
     lambda s: [int(x) for x in s.split(" and ")]),
    (r"the customer tier is (standard|plus|premium)", "customer_tier", "eq", str),
    (rf"the amount plus the amount spent in the last 24 hours is over {_MONEY}",
     "amount_usd + amount_24h_usd", "gt", _usd),
]  # fmt: skip


def read_text(text: str) -> tuple[Action, tuple[Condition, ...]]:
    head = re.fullmatch(r"If (.+), (APPROVE|DENY|ESCALATE)\.", text)
    assert head, text
    body, conditions, pos = head.group(1), [], 0
    while pos < len(body):
        for pattern, field, op, convert in CLAUSES:
            m = re.compile(pattern).match(body, pos)
            if m and (m.end() == len(body) or body.startswith(" and ", m.end())):
                conditions.append(cond(field, op, convert(m.group(1))))
                pos = m.end() + len(" and ")
                break
        else:
            raise AssertionError(f"unreadable clause at {body[pos:]!r}")
    return Action(head.group(2)), tuple(conditions)


@pytest.mark.parametrize("family", list(Family))
def test_text_reads_back_to_the_rules_conditions(family: Family) -> None:
    for draft in drafts(family):
        assert read_text(draft.text) == (draft.action, draft.when), draft.text


def test_text_agrees_with_the_engine_at_the_boundary() -> None:
    # "over $900" must not match exactly $900.00, and must match $900.01.
    draft = RuleDraft(
        family=Family.F1_THRESHOLD,
        action=Action.DENY,
        when=(cond("amount_usd", "gt", 900),),
        text=rule_text((cond("amount_usd", "gt", 900),), Action.DENY),
    )
    rule = draft.to_rule("R01", 1)
    assert "over $900" in rule.text
    assert evaluate(policy(rule), txn(amount_usd=900.00)).rule_id == "DEFAULT"
    assert evaluate(policy(rule), txn(amount_usd=900.01)).rule_id == "R01"
