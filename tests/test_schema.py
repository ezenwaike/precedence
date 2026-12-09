"""Validation tests for the DSL models: bad input must fail loudly at construction time."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from precedence.dsl.schema import (
    FIELD_KIND,
    FieldName,
    Policy,
    Transaction,
    to_cents,
)
from tests.helpers import BASE_TXN, cond, policy, rule, txn

# --------------------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("amount", "cents"),
    [(0.29, 29), (1240.5, 124050), (900, 90000), (0.01, 1), (19999.99, 1999999)],
)
def test_to_cents_is_exact(amount: float, cents: int) -> None:
    assert to_cents(amount) == cents


@pytest.mark.parametrize("amount", [0.001, 12.345, float("nan"), float("inf"), True, "12.00"])
def test_to_cents_rejects_bad_amounts(amount: object) -> None:
    with pytest.raises(ValueError):
        to_cents(amount)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------
# Transaction
# --------------------------------------------------------------------------------------


def test_every_plain_field_name_is_a_transaction_field() -> None:
    plain = {f.value for f in FieldName if f is not FieldName.AMOUNT_PLUS_24H}
    assert plain == set(Transaction.model_fields)
    assert set(FIELD_KIND) == set(FieldName)


@pytest.mark.parametrize(
    "overrides",
    [
        {"amount_usd": 0.99},  # below the 1.00 minimum
        {"amount_usd": 20_000.01},
        {"amount_usd": 12.345},  # 3 decimals
        {"amount_24h_usd": -1.0},
        {"hour_of_day": 24},
        {"prior_disputes_90d": 6},
        {"txn_count_24h": 31},
        {"account_age_days": 3651},
        {"ip_distance_km": 10_001},
        {"region": "REGION_G"},
        {"merchant_category": "casino"},
        {"customer_tier": "gold"},
        {"device_new": 1},  # must be a real bool
        {"txn_count_24h": 3.0},  # must be a real int
        {"txn_count_24h": True},
        {"amount_usd": "1240.50"},  # no numeric strings
    ],
)
def test_transaction_rejects_bad_values(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        txn(**overrides)


def test_transaction_requires_every_field() -> None:
    fields = {k: v for k, v in BASE_TXN.items() if k != "hour_of_day"}
    with pytest.raises(ValidationError):
        Transaction(**fields)


def test_transaction_accepts_known_distractors_only() -> None:
    t = txn(loyalty_points=1200, card_last_used_days=3)
    assert t.distractors == {"loyalty_points": 1200, "card_last_used_days": 3}
    with pytest.raises(ValidationError, match="unknown transaction field"):
        txn(amout_usd=5.0)  # a typo must not silently become a distractor


# --------------------------------------------------------------------------------------
# Condition
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("field", "op", "value"),
    [
        # operator not allowed on this kind of field
        ("merchant_category", "gt", "gift_cards"),
        ("merchant_category", "between", ["gaming", "jewelry"]),
        ("device_new", "lt", True),
        ("device_new", "in", [True]),
        ("amount_usd", "in", [100, 200]),
        # wrong value shape for the operator
        ("merchant_category", "in", "gift_cards"),
        ("merchant_category", "in", []),
        ("merchant_category", "in", ["gift_cards", "gift_cards"]),
        ("amount_usd", "gt", [900]),
        ("hour_of_day", "between", [5, 0]),  # lo > hi
        ("hour_of_day", "between", [0, 3, 5]),
        ("hour_of_day", "between", 5),
        # wrong value type for the field
        ("merchant_category", "eq", "casino"),
        ("merchant_category", "in", ["gift_cards", "casino"]),
        ("region", "eq", "region_a"),  # codes are case-sensitive
        ("txn_count_24h", "ge", 5.5),
        ("txn_count_24h", "ge", True),
        ("amount_usd", "gt", 900.001),
        ("amount_usd", "gt", "900"),
        ("device_new", "eq", 1),
        ("not_a_field", "eq", 1),
        ("amount_usd", "approx", 900),
    ],
)
def test_condition_rejects_invalid(field: str, op: str, value: object) -> None:
    with pytest.raises(ValidationError):
        cond(field, op, value)


@pytest.mark.parametrize(
    ("field", "op", "value"),
    [
        ("amount_usd", "gt", 900),
        ("amount_usd", "between", [100, 250.5]),
        ("amount_usd", "le", 0.29),
        ("amount_usd + amount_24h_usd", "gt", 5000),
        ("hour_of_day", "between", [0, 5]),
        ("hour_of_day", "in", [0, 1, 2]),
        ("merchant_category", "not_in", ["grocery", "fuel"]),
        ("region", "ne", "REGION_A"),
        ("device_new", "eq", True),
        ("customer_tier", "eq", "premium"),
    ],
)
def test_condition_accepts_valid(field: str, op: str, value: object) -> None:
    c = cond(field, op, value)
    assert c.field == field


# --------------------------------------------------------------------------------------
# Rule and Policy
# --------------------------------------------------------------------------------------

_GT_900 = cond("amount_usd", "gt", 900)


@pytest.mark.parametrize("rule_id", ["DEFAULT", "R00", "R1", "R001", "r01", "R100"])
def test_rule_rejects_bad_ids(rule_id: str) -> None:
    with pytest.raises(ValidationError):
        rule(rule_id, 1, "DENY", _GT_900)


def test_rule_needs_at_least_one_condition() -> None:
    with pytest.raises(ValidationError):
        rule("R01", 1, "DENY")


@pytest.mark.parametrize(
    "overrides",
    [{"priority": 0}, {"priority": 2.0}, {"action": "BLOCK"}, {"family": "F11_unknown"}],
)
def test_rule_rejects_bad_fields(overrides: dict[str, object]) -> None:
    fields = {"rule_id": "R01", "priority": 1, "action": "DENY", "family": "F1_threshold"}
    fields.update(overrides)
    with pytest.raises(ValidationError):
        rule(
            fields["rule_id"],
            fields["priority"],
            fields["action"],
            _GT_900,
            family=fields["family"],
        )


def test_policy_rejects_duplicate_priorities() -> None:
    with pytest.raises(ValidationError, match="duplicate priorities"):
        policy(rule("R01", 5, "DENY", _GT_900), rule("R02", 5, "ESCALATE", _GT_900))


def test_policy_rejects_duplicate_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate rule IDs"):
        policy(rule("R01", 5, "DENY", _GT_900), rule("R01", 6, "ESCALATE", _GT_900))


def test_policy_rejects_empty() -> None:
    with pytest.raises(ValidationError):
        Policy(rules=())


def test_policy_round_trips_through_json() -> None:
    p = policy(
        rule(
            "R01",
            9,
            "DENY",
            cond("merchant_category", "in", ["gift_cards", "crypto_exchange"]),
            cond("amount_usd", "gt", 250),
            family="F2_category_block",
        ),
        rule("R02", 4, "ESCALATE", cond("hour_of_day", "between", [0, 5])),
    )
    assert Policy.model_validate_json(p.model_dump_json()) == p
    assert Policy.model_validate(p.model_dump(mode="json")) == p
    assert p.rule_ids == ("R01", "R02")


def test_models_are_immutable() -> None:
    t = txn()
    with pytest.raises(ValidationError):
        t.amount_usd = 5.0  # type: ignore[misc]
