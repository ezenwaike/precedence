"""Hypothesis strategies that generate valid transactions and policies.

Conditions are built around the transaction's own values (often exactly at, or a step away
from, the actual value), so a good share of rules match and boundaries get exercised.
"""

from __future__ import annotations

from typing import Any

from hypothesis import strategies as st

from precedence.dsl.schema import (
    ALLOWED_OPS,
    DISTRACTOR_FIELDS,
    ENUM_TYPE,
    FIELD_KIND,
    Action,
    Channel,
    Condition,
    CustomerTier,
    Family,
    FieldKind,
    FieldName,
    MerchantCategory,
    Op,
    Policy,
    Region,
    Rule,
    Transaction,
)

# Field ranges from the spec. Money is in cents so every generated amount has 2 decimals.
INT_RANGE: dict[FieldName, tuple[int, int]] = {
    FieldName.IP_DISTANCE_KM: (0, 10_000),
    FieldName.ACCOUNT_AGE_DAYS: (0, 3_650),
    FieldName.TXN_COUNT_24H: (0, 30),
    FieldName.PRIOR_DISPUTES_90D: (0, 5),
    FieldName.HOUR_OF_DAY: (0, 23),
}
CENTS_RANGE: dict[FieldName, tuple[int, int]] = {
    FieldName.AMOUNT_USD: (100, 2_000_000),
    FieldName.AMOUNT_24H_USD: (0, 5_000_000),
    FieldName.AMOUNT_PLUS_24H: (100, 7_000_000),
}


def cents_to_dollars(cents: int) -> float:
    return cents / 100


def money(lo_cents: int, hi_cents: int) -> st.SearchStrategy[float]:
    return st.integers(lo_cents, hi_cents).map(cents_to_dollars)


def _enum_values(enum: type) -> list[str]:
    return [member.value for member in enum]


@st.composite
def transactions(draw: st.DrawFn) -> Transaction:
    fields: dict[str, Any] = {
        "amount_usd": draw(money(*CENTS_RANGE[FieldName.AMOUNT_USD])),
        "merchant_category": draw(st.sampled_from(_enum_values(MerchantCategory))),
        "channel": draw(st.sampled_from(_enum_values(Channel))),
        "region": draw(st.sampled_from(_enum_values(Region))),
        "amount_24h_usd": draw(money(*CENTS_RANGE[FieldName.AMOUNT_24H_USD])),
        "device_new": draw(st.booleans()),
        "customer_tier": draw(st.sampled_from(_enum_values(CustomerTier))),
    }
    for field, (lo, hi) in INT_RANGE.items():
        fields[field.value] = draw(st.integers(lo, hi))
    distractors = draw(
        st.dictionaries(
            st.sampled_from(sorted(DISTRACTOR_FIELDS)), st.integers(0, 10_000), max_size=4
        )
    )
    return Transaction(**fields, **distractors)


def actual_value(field: FieldName, txn: Transaction) -> Any:
    """The transaction's value for `field`: cents for money, the plain value otherwise.

    Computed independently of the engine, so tests don't check the engine against itself.
    """
    if field is FieldName.AMOUNT_PLUS_24H:
        return round(txn.amount_usd * 100) + round(txn.amount_24h_usd * 100)
    value = getattr(txn, field.value)
    if FIELD_KIND[field] is FieldKind.MONEY:
        return round(value * 100)
    if FIELD_KIND[field] is FieldKind.ENUM:
        return str(value)
    return value


def _number_near(field: FieldName, anchor: int) -> st.SearchStrategy[int]:
    """An int (cents for money) at, next to, or anywhere around `anchor`."""
    lo, hi = INT_RANGE.get(field) or CENTS_RANGE[field]
    return st.one_of(
        st.just(anchor),
        st.integers(anchor - 2, anchor + 2),
        st.integers(lo, hi),
    )


@st.composite
def conditions_for(draw: st.DrawFn, txn: Transaction) -> Condition:
    """A valid condition on a random field, with its operand drawn near the txn's value."""
    field = draw(st.sampled_from(list(FieldName)))
    kind = FIELD_KIND[field]
    op = draw(st.sampled_from(sorted(ALLOWED_OPS[kind])))
    anchor = actual_value(field, txn)

    if kind is FieldKind.BOOL:
        value: Any = draw(st.booleans())
    elif kind is FieldKind.ENUM:
        options = _enum_values(ENUM_TYPE[field])
        if op in (Op.IN, Op.NOT_IN):
            value = draw(st.lists(st.sampled_from(options), min_size=1, unique=True))
        else:
            value = draw(st.sampled_from(options))
    else:
        to_operand = cents_to_dollars if kind is FieldKind.MONEY else (lambda n: n)
        if op is Op.BETWEEN:
            a, b = draw(_number_near(field, anchor)), draw(_number_near(field, anchor))
            value = [to_operand(min(a, b)), to_operand(max(a, b))]
        elif op in (Op.IN, Op.NOT_IN):
            value = draw(st.lists(_number_near(field, anchor), min_size=1, max_size=4, unique=True))
        else:
            value = to_operand(draw(_number_near(field, anchor)))
    return Condition(field=field, op=op, value=value)


@st.composite
def policy_and_txn(
    draw: st.DrawFn, min_rules: int = 1, max_rules: int = 12
) -> tuple[Policy, Transaction]:
    """A transaction plus a policy of `min_rules`..`max_rules` rules written around it."""
    txn = draw(transactions())
    k = draw(st.integers(min_rules, max_rules))
    priorities = draw(st.lists(st.integers(1, 100), min_size=k, max_size=k, unique=True))
    rules = tuple(
        Rule(
            id=f"R{i + 1:02d}",
            family=draw(st.sampled_from(list(Family))),
            priority=priorities[i],
            action=draw(st.sampled_from(list(Action))),
            when=tuple(draw(st.lists(conditions_for(txn), min_size=1, max_size=3))),
            text="generated rule",
        )
        for i in range(k)
    )
    return Policy(rules=rules), txn


def false_condition_for(field: FieldName, txn: Transaction) -> Condition:
    """A condition that is false for `txn`: `field ne <its actual value>`."""
    value = actual_value(field, txn)
    if FIELD_KIND[field] is FieldKind.MONEY:
        value = cents_to_dollars(value)
    return Condition(field=field, op=Op.NE, value=value)
