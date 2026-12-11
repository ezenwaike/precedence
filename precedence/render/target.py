"""The gold completion for SFT: step-by-step reasoning from the engine trace, then the answer.

Template (SPEC.md, "Record format"), one line per rule in ID order, then the resolution:

    R01: account_age_days 12 < 30 true; amount_usd 1240.50 > 900 true → matches.
    R02: customer_tier standard = premium false → no match.
    Matched: R01 (priority 4). Highest priority: R01 → DENY.

A rule's conditions are listed up to its first false one: that one already rules it out, and
it keeps long policies within the completion budget.
"""

from __future__ import annotations

import json

from precedence.dsl.schema import (
    FIELD_KIND,
    FieldKind,
    FieldName,
    Op,
    Policy,
    Transaction,
    to_cents,
)
from precedence.engine.evaluate import DEFAULT_RULE_ID, ConditionTrace, Result

SYMBOL = {
    Op.LT: "<",
    Op.LE: "≤",
    Op.GT: ">",
    Op.GE: "≥",
    Op.EQ: "=",
    Op.NE: "≠",
    Op.IN: "in",
    Op.NOT_IN: "not in",
    Op.BETWEEN: "in",
}


def _money(value: float | int) -> str:
    cents = to_cents(value)
    return f"{cents // 100}.{cents % 100:02d}"


def _scalar(field: FieldName, value: bool | int | float | str) -> str:
    if FIELD_KIND[field] is FieldKind.MONEY:
        cents = to_cents(value)  # type: ignore[arg-type]
        return str(cents // 100) if cents % 100 == 0 else f"{cents // 100}.{cents % 100:02d}"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _operand(ct: ConditionTrace) -> str:
    if isinstance(ct.value, tuple):
        return "[" + ", ".join(_scalar(ct.field, v) for v in ct.value) + "]"
    return _scalar(ct.field, ct.value)


def _actual(ct: ConditionTrace, txn: Transaction) -> str:
    if ct.field is FieldName.AMOUNT_PLUS_24H:
        return f"{_money(txn.amount_usd)} + {_money(txn.amount_24h_usd)} = {_money(ct.actual)}"
    if FIELD_KIND[ct.field] is FieldKind.MONEY:
        return _money(ct.actual)  # type: ignore[arg-type]
    return _scalar(ct.field, ct.actual)


def _check(ct: ConditionTrace, txn: Transaction) -> str:
    verdict = "true" if ct.result else "false"
    return f"{ct.field} {_actual(ct, txn)} {SYMBOL[ct.op]} {_operand(ct)} {verdict}"


def reasoning(policy: Policy, txn: Transaction, result: Result) -> str:
    """The worked reasoning for `result`, which must be evaluate(policy, txn)."""
    lines = []
    for rt in sorted(result.trace, key=lambda rt: rt.rule_id):
        shown = []
        for ct in rt.conditions:
            shown.append(_check(ct, txn))
            if not ct.result:
                break
        outcome = "matches" if rt.matched else "no match"
        lines.append(f"{rt.rule_id}: {'; '.join(shown)} → {outcome}.")
    matched = sorted((rt for rt in result.trace if rt.matched), key=lambda rt: rt.rule_id)
    if not matched:
        lines.append(f"No rule matches → {DEFAULT_RULE_ID} → {result.decision}.")
    else:
        listed = ", ".join(f"{rt.rule_id} (priority {rt.priority})" for rt in matched)
        lines.append(f"Matched: {listed}. Highest priority: {result.rule_id} → {result.decision}.")
    return "\n".join(lines)


def format_answer(decision: str, rule: str) -> str:
    """The answer block exactly as the prompt asks for it."""
    return "<answer>" + json.dumps({"decision": decision, "rule": rule}) + "</answer>"


def completion(policy: Policy, txn: Transaction, result: Result) -> str:
    """Reasoning plus answer: the SFT target for one example."""
    return f"<reasoning>\n{reasoning(policy, txn, result)}\n</reasoning>\n" + format_answer(
        result.decision.value, result.rule_id
    )
