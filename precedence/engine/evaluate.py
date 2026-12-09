"""Deterministic rules engine: evaluate(policy, txn) -> Result.

Semantics (SPEC.md, "Engine semantics"):
1. Evaluate every rule's conditions against the transaction. A rule matches when ALL of its
   conditions are true. The matching rules form the matched set.
2. If the matched set is empty, the decision is APPROVE and the deciding rule is DEFAULT.
3. Otherwise the matched rule with the highest priority decides (priorities are unique,
   which Policy validates, so there are no ties).
4. The result carries the decision, the deciding rule ID, the matched IDs (in policy order)
   and a full trace: every rule and every condition, with no short-circuiting, so the trace
   can be turned into step-by-step reasoning.

The engine is a pure function: no randomness, no I/O, no mutation of its inputs. Money is
compared in integer cents, so a sum such as 6203.64 + 36491.59 equals 42695.23 exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from precedence.dsl.schema import (
    FIELD_KIND,
    Action,
    Condition,
    ConditionValue,
    FieldKind,
    FieldName,
    Op,
    Policy,
    Rule,
    Scalar,
    Transaction,
    to_cents,
)

DEFAULT_RULE_ID = "DEFAULT"
DEFAULT_ACTION = Action.APPROVE


@dataclass(frozen=True, slots=True)
class ConditionTrace:
    field: FieldName
    op: Op
    value: ConditionValue  # the rule's threshold, set or [lo, hi], as written in the rule
    actual: bool | int | float | str  # the transaction's value (the sum, for the derived field)
    result: bool


@dataclass(frozen=True, slots=True)
class RuleTrace:
    rule_id: str
    priority: int
    action: Action
    conditions: tuple[ConditionTrace, ...]
    matched: bool


@dataclass(frozen=True, slots=True)
class Result:
    decision: Action
    rule_id: str  # a rule ID from the policy, or DEFAULT
    matched_ids: tuple[str, ...]  # in policy order
    trace: tuple[RuleTrace, ...]  # one entry per rule, in policy order


def _comparable(field: FieldName, value: Scalar) -> bool | int | str:
    """Map a value to the exact form used for comparison: cents for money, str for enums."""
    kind = FIELD_KIND[field]
    if kind is FieldKind.MONEY:
        return to_cents(value)
    if kind is FieldKind.ENUM:
        return str(value)
    return value


def _actual_cents_or_value(field: FieldName, txn: Transaction) -> bool | int | str:
    """The transaction's value for `field`, in comparable form."""
    if field is FieldName.AMOUNT_PLUS_24H:
        return to_cents(txn.amount_usd) + to_cents(txn.amount_24h_usd)
    return _comparable(field, getattr(txn, field.value))


def _display(field: FieldName, comparable: bool | int | str) -> bool | int | float | str:
    """Turn a comparable value back into the form a person reads (dollars for money)."""
    if FIELD_KIND[field] is FieldKind.MONEY:
        return comparable / 100  # exact cents / 100 gives the closest float, e.g. 42695.23
    return comparable


def _holds(op: Op, actual: bool | int | str, operand: object) -> bool:
    match op:
        case Op.LT:
            return actual < operand
        case Op.LE:
            return actual <= operand
        case Op.GT:
            return actual > operand
        case Op.GE:
            return actual >= operand
        case Op.EQ:
            return actual == operand
        case Op.NE:
            return actual != operand
        case Op.IN:
            return actual in operand
        case Op.NOT_IN:
            return actual not in operand
        case Op.BETWEEN:
            lo, hi = operand
            return lo <= actual <= hi
    raise AssertionError(f"unhandled operator {op!r}")  # pragma: no cover


def evaluate_condition(condition: Condition, txn: Transaction) -> ConditionTrace:
    field = condition.field
    actual = _actual_cents_or_value(field, txn)
    if isinstance(condition.value, tuple):
        operand: object = tuple(_comparable(field, v) for v in condition.value)
    else:
        operand = _comparable(field, condition.value)
    return ConditionTrace(
        field=field,
        op=condition.op,
        value=condition.value,
        actual=_display(field, actual),
        result=_holds(condition.op, actual, operand),
    )


def evaluate_rule(rule: Rule, txn: Transaction) -> RuleTrace:
    conditions = tuple(evaluate_condition(c, txn) for c in rule.when)
    return RuleTrace(
        rule_id=rule.id,
        priority=rule.priority,
        action=rule.action,
        conditions=conditions,
        matched=all(c.result for c in conditions),
    )


def evaluate(policy: Policy, txn: Transaction) -> Result:
    """Apply `policy` to `txn` and return the decision, deciding rule, matches and trace."""
    trace = tuple(evaluate_rule(rule, txn) for rule in policy.rules)
    matched = [rt for rt in trace if rt.matched]
    matched_ids = tuple(rt.rule_id for rt in matched)
    if not matched:
        return Result(DEFAULT_ACTION, DEFAULT_RULE_ID, matched_ids, trace)
    winner = max(matched, key=lambda rt: rt.priority)
    return Result(winner.action, winner.rule_id, matched_ids, trace)
