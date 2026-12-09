"""Hand-written tests for the rules engine: every operator at its boundary, plus semantics."""

from __future__ import annotations

from itertools import permutations

import pytest

from precedence.dsl.schema import Action
from precedence.engine.evaluate import DEFAULT_RULE_ID, evaluate
from tests.helpers import cond, policy, rule, txn


def matches(condition_args: tuple[str, str, object], **txn_overrides: object) -> bool:
    """Does a one-condition rule match a transaction with these overrides?"""
    p = policy(rule("R01", 1, "DENY", cond(*condition_args)))
    return evaluate(p, txn(**txn_overrides)).rule_id == "R01"


# --------------------------------------------------------------------------------------
# Operators at their boundaries
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("op", "amount", "expected"),
    [
        ("gt", 899.99, False),
        ("gt", 900.00, False),  # equal is not greater
        ("gt", 900.01, True),
        ("ge", 899.99, False),
        ("ge", 900.00, True),  # equal counts
        ("lt", 899.99, True),
        ("lt", 900.00, False),  # equal is not less
        ("le", 900.00, True),  # equal counts
        ("le", 900.01, False),
        ("eq", 900.00, True),
        ("eq", 900.01, False),
        ("ne", 900.00, False),
        ("ne", 899.99, True),
    ],
)
def test_money_operators_at_threshold(op: str, amount: float, expected: bool) -> None:
    assert matches(("amount_usd", op, 900), amount_usd=amount) is expected


@pytest.mark.parametrize(
    ("field", "op", "threshold", "actual", "expected"),
    [
        ("txn_count_24h", "ge", 6, 5, False),
        ("txn_count_24h", "ge", 6, 6, True),
        ("txn_count_24h", "gt", 6, 6, False),
        ("txn_count_24h", "gt", 6, 7, True),
        ("account_age_days", "lt", 30, 29, True),
        ("account_age_days", "lt", 30, 30, False),
        ("account_age_days", "le", 30, 30, True),
        ("account_age_days", "le", 30, 31, False),
    ],
)
def test_int_operators_at_threshold(
    field: str, op: str, threshold: int, actual: int, expected: bool
) -> None:
    assert matches((field, op, threshold), **{field: actual}) is expected


@pytest.mark.parametrize(
    ("hour", "expected"),
    [(0, True), (5, True), (3, True), (6, False), (23, False)],
)
def test_between_is_inclusive_on_int(hour: int, expected: bool) -> None:
    assert matches(("hour_of_day", "between", [0, 5]), hour_of_day=hour) is expected


@pytest.mark.parametrize(
    ("amount", "expected"),
    [(99.99, False), (100.00, True), (150.25, True), (200.00, True), (200.01, False)],
)
def test_between_is_inclusive_on_money(amount: float, expected: bool) -> None:
    assert matches(("amount_usd", "between", [100, 200]), amount_usd=amount) is expected


@pytest.mark.parametrize(
    ("op", "category", "expected"),
    [
        ("in", "gift_cards", True),
        ("in", "crypto_exchange", True),
        ("in", "grocery", False),
        ("not_in", "gift_cards", False),
        ("not_in", "grocery", True),
    ],
)
def test_membership_on_enum(op: str, category: str, expected: bool) -> None:
    condition = ("merchant_category", op, ["gift_cards", "crypto_exchange"])
    assert matches(condition, merchant_category=category) is expected


@pytest.mark.parametrize(("hour", "expected"), [(1, True), (4, False)])
def test_membership_on_int(hour: int, expected: bool) -> None:
    assert matches(("hour_of_day", "in", [0, 1, 2]), hour_of_day=hour) is expected


@pytest.mark.parametrize(
    ("condition", "overrides", "expected"),
    [
        (("customer_tier", "eq", "premium"), {"customer_tier": "premium"}, True),
        (("customer_tier", "eq", "premium"), {"customer_tier": "plus"}, False),
        (("region", "ne", "REGION_A"), {"region": "REGION_A"}, False),
        (("region", "ne", "REGION_A"), {"region": "REGION_D"}, True),
        (("device_new", "eq", True), {"device_new": True}, True),
        (("device_new", "eq", True), {"device_new": False}, False),
        (("device_new", "ne", True), {"device_new": False}, True),
    ],
)
def test_equality_on_enum_and_bool(
    condition: tuple[str, str, object], overrides: dict[str, object], expected: bool
) -> None:
    assert matches(condition, **overrides) is expected


# --------------------------------------------------------------------------------------
# Derived operand: amount_usd + amount_24h_usd
# --------------------------------------------------------------------------------------

SUM = "amount_usd + amount_24h_usd"


@pytest.mark.parametrize(
    ("op", "expected"),
    [("gt", False), ("ge", True), ("le", True), ("lt", False), ("eq", True)],
)
def test_derived_sum_at_threshold(op: str, expected: bool) -> None:
    # 1240.50 + 3759.50 = 5000.00 exactly
    assert matches((SUM, op, 5000), amount_usd=1240.50, amount_24h_usd=3759.50) is expected


def test_derived_sum_is_exact_where_floats_are_not() -> None:
    # In plain floats this sum is 42695.229999999996, which would make `ge 42695.23` false.
    assert 6203.64 + 36491.59 < 42695.23
    overrides = {"amount_usd": 6203.64, "amount_24h_usd": 36491.59}
    assert matches((SUM, "ge", 42695.23), **overrides) is True
    assert matches((SUM, "eq", 42695.23), **overrides) is True
    assert matches((SUM, "gt", 42695.23), **overrides) is False

    p = policy(rule("R01", 1, "ESCALATE", cond(SUM, "ge", 42695.23), family="F10_cumulative"))
    condition_trace = evaluate(p, txn(**overrides)).trace[0].conditions[0]
    assert condition_trace.actual == 42695.23


# --------------------------------------------------------------------------------------
# Engine semantics
# --------------------------------------------------------------------------------------


def test_no_match_is_approve_default() -> None:
    p = policy(
        rule("R01", 4, "DENY", cond("amount_usd", "gt", 5000)),
        rule("R02", 7, "ESCALATE", cond("txn_count_24h", "ge", 6)),
    )
    result = evaluate(p, txn(amount_usd=100.00, txn_count_24h=2))
    assert result.decision is Action.APPROVE
    assert result.rule_id == DEFAULT_RULE_ID
    assert result.matched_ids == ()
    assert [rt.matched for rt in result.trace] == [False, False]


def test_single_match_decides() -> None:
    p = policy(
        rule("R01", 4, "DENY", cond("amount_usd", "gt", 5000)),
        rule("R02", 7, "ESCALATE", cond("txn_count_24h", "ge", 6)),
    )
    result = evaluate(p, txn(amount_usd=100.00, txn_count_24h=9))
    assert (result.decision, result.rule_id, result.matched_ids) == (
        Action.ESCALATE,
        "R02",
        ("R02",),
    )


def test_all_conditions_must_hold() -> None:
    p = policy(
        rule(
            "R01",
            4,
            "DENY",
            cond("account_age_days", "lt", 30),
            cond("amount_usd", "gt", 900),
            family="F5_new_account",
        )
    )
    assert evaluate(p, txn(account_age_days=12, amount_usd=1240.50)).rule_id == "R01"
    assert evaluate(p, txn(account_age_days=12, amount_usd=500.00)).rule_id == DEFAULT_RULE_ID
    assert evaluate(p, txn(account_age_days=90, amount_usd=1240.50)).rule_id == DEFAULT_RULE_ID


def test_three_way_conflict_highest_priority_wins() -> None:
    # The winner is in the middle of the list and has neither the lowest ID nor the
    # lowest or first priority.
    p = policy(
        rule("R01", 3, "DENY", cond("amount_usd", "gt", 900)),
        rule("R02", 9, "ESCALATE", cond("txn_count_24h", "ge", 6)),
        rule("R03", 5, "APPROVE", cond("customer_tier", "eq", "premium")),
    )
    result = evaluate(p, txn(amount_usd=1240.50, txn_count_24h=8, customer_tier="premium"))
    assert result.decision is Action.ESCALATE
    assert result.rule_id == "R02"
    assert result.matched_ids == ("R01", "R02", "R03")


def test_winner_does_not_depend_on_rule_order() -> None:
    rules = [
        rule("R01", 3, "DENY", cond("amount_usd", "gt", 900)),
        rule("R02", 9, "ESCALATE", cond("txn_count_24h", "ge", 6)),
        rule("R03", 5, "APPROVE", cond("customer_tier", "eq", "premium")),
    ]
    t = txn(amount_usd=1240.50, txn_count_24h=8, customer_tier="premium")
    outcomes = {
        (r.decision, r.rule_id) for r in (evaluate(policy(*o), t) for o in permutations(rules))
    }
    assert outcomes == {(Action.ESCALATE, "R02")}


def test_higher_priority_rule_that_does_not_match_is_ignored() -> None:
    p = policy(
        rule("R01", 10, "DENY", cond("prior_disputes_90d", "ge", 2), family="F7_dispute_history"),
        rule("R02", 2, "ESCALATE", cond("txn_count_24h", "ge", 6), family="F3_velocity"),
    )
    result = evaluate(p, txn(prior_disputes_90d=1, txn_count_24h=7))
    assert (result.decision, result.rule_id, result.matched_ids) == (
        Action.ESCALATE,
        "R02",
        ("R02",),
    )


def test_approve_rule_is_distinguished_from_default() -> None:
    p = policy(
        rule(
            "R01",
            9,
            "APPROVE",
            cond("customer_tier", "eq", "premium"),
            cond("amount_usd", "lt", 5000),
            family="F9_trusted_override",
        ),
        rule("R02", 4, "DENY", cond("account_age_days", "lt", 30), family="F5_new_account"),
    )
    result = evaluate(p, txn(customer_tier="premium", amount_usd=1240.50, account_age_days=12))
    assert (result.decision, result.rule_id, result.matched_ids) == (
        Action.APPROVE,
        "R01",
        ("R01", "R02"),
    )


# --------------------------------------------------------------------------------------
# Trace, purity, distractors
# --------------------------------------------------------------------------------------


def test_trace_covers_every_rule_and_condition_without_short_circuit() -> None:
    p = policy(
        rule(
            "R01",
            4,
            "DENY",
            cond("account_age_days", "lt", 30),  # false
            cond("amount_usd", "gt", 900),  # true; still recorded after the false one
            family="F5_new_account",
        ),
        rule("R02", 7, "ESCALATE", cond("merchant_category", "in", ["gaming", "electronics"])),
    )
    result = evaluate(p, txn(account_age_days=400, amount_usd=1240.50))

    r01, r02 = result.trace
    assert (r01.rule_id, r01.priority, r01.action, r01.matched) == ("R01", 4, Action.DENY, False)
    assert [c.result for c in r01.conditions] == [False, True]
    assert [c.actual for c in r01.conditions] == [400, 1240.50]
    assert r01.conditions[0].value == 30

    assert r02.matched is True
    assert r02.conditions[0].actual == "electronics"
    assert r02.conditions[0].value == ("gaming", "electronics")


def test_evaluate_is_deterministic() -> None:
    p = policy(
        rule("R01", 3, "DENY", cond("amount_usd", "gt", 900)),
        rule("R02", 9, "ESCALATE", cond("txn_count_24h", "ge", 6)),
    )
    t = txn(txn_count_24h=8)
    first = evaluate(p, t)
    assert all(evaluate(p, t) == first for _ in range(5))


def test_distractor_fields_do_not_change_the_result() -> None:
    p = policy(
        rule("R01", 3, "DENY", cond("amount_usd", "gt", 900)),
        rule("R02", 9, "ESCALATE", cond("txn_count_24h", "ge", 6)),
    )
    plain = evaluate(p, txn())
    noisy = evaluate(p, txn(loyalty_points=50_000, cart_item_count=7, saved_payees=2))
    assert plain == noisy
