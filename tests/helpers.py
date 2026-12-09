"""Small builders for hand-written test cases."""

from __future__ import annotations

from typing import Any

from precedence.dsl.schema import Condition, Policy, Rule, Transaction

# A plain transaction that matches none of the rules the tests build unless overridden.
BASE_TXN: dict[str, Any] = {
    "amount_usd": 1240.50,
    "merchant_category": "electronics",
    "channel": "online",
    "region": "REGION_A",
    "ip_distance_km": 12,
    "account_age_days": 400,
    "txn_count_24h": 3,
    "amount_24h_usd": 2100.00,
    "device_new": False,
    "prior_disputes_90d": 0,
    "customer_tier": "standard",
    "hour_of_day": 14,
}


def txn(**overrides: Any) -> Transaction:
    return Transaction(**{**BASE_TXN, **overrides})


def cond(field: str, op: str, value: Any) -> Condition:
    return Condition(field=field, op=op, value=value)


def rule(
    rule_id: str,
    priority: int,
    action: str,
    *conditions: Condition,
    family: str = "F1_threshold",
    text: str = "test rule",
) -> Rule:
    return Rule(
        id=rule_id,
        family=family,
        priority=priority,
        action=action,
        when=conditions,
        text=text,
    )


def policy(*rules: Rule) -> Policy:
    return Policy(rules=rules)
