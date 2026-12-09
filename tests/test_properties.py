"""Property tests for the rules engine (Hypothesis).

Each test states a rule that must hold for every valid policy and transaction; Hypothesis
generates hundreds of random cases and shrinks any failure to a minimal example.
"""

from __future__ import annotations

from hypothesis import assume, event, given
from hypothesis import strategies as st

from precedence.dsl.schema import Action, Condition, FieldName, Op, Policy, Rule, Transaction
from precedence.engine.evaluate import DEFAULT_RULE_ID, Result, evaluate
from tests.strategies import CENTS_RANGE, false_condition_for, policy_and_txn, transactions


def outcome(result: Result) -> tuple[Action, str, tuple[str, ...]]:
    """The parts of a result that must stay fixed (the trace grows when rules are added)."""
    return result.decision, result.rule_id, result.matched_ids


# --------------------------------------------------------------------------------------
# The three properties from the spec
# --------------------------------------------------------------------------------------


@given(policy_and_txn(max_rules=11), st.data())
def test_adding_a_rule_that_cannot_match_changes_nothing(
    pt: tuple[Policy, Transaction], data: st.DataObject
) -> None:
    policy, txn = pt
    before = evaluate(policy, txn)

    # Any priority not already taken, including one above every existing rule.
    used = {r.priority for r in policy.rules}
    free = sorted(set(range(1, 201)) - used)
    priority = data.draw(st.sampled_from(free), label="priority")
    blocker_field = data.draw(st.sampled_from(list(FieldName)), label="blocker field")
    other_conditions = data.draw(st.lists(st.sampled_from(policy.rules), max_size=1))
    extra = tuple(c for r in other_conditions for c in r.when)
    new_rule = Rule(
        id=f"R{len(policy.rules) + 1:02d}",
        family="F1_threshold",
        priority=priority,
        action=data.draw(st.sampled_from(list(Action))),
        when=(*extra, false_condition_for(blocker_field, txn)),
        text="never matches",
    )
    position = data.draw(st.integers(0, len(policy.rules)), label="position")
    rules = list(policy.rules)
    rules.insert(position, new_rule)
    after = evaluate(Policy(rules=tuple(rules)), txn)

    assert not after.trace[position].matched
    assert outcome(after) == outcome(before)


@given(policy_and_txn(), st.data())
def test_raising_the_deciding_rule_priority_keeps_the_decision(
    pt: tuple[Policy, Transaction], data: st.DataObject
) -> None:
    policy, txn = pt
    before = evaluate(policy, txn)
    assume(before.rule_id != DEFAULT_RULE_ID)

    winner = next(r for r in policy.rules if r.id == before.rule_id)
    used = {r.priority for r in policy.rules}
    higher_free = sorted(set(range(winner.priority + 1, winner.priority + 101)) - used)
    new_priority = data.draw(st.sampled_from(higher_free), label="new priority")
    raised = Policy(
        rules=tuple(
            r.model_copy(update={"priority": new_priority}) if r.id == winner.id else r
            for r in policy.rules
        )
    )
    after = evaluate(raised, txn)

    assert (after.decision, after.rule_id) == (before.decision, before.rule_id)


@given(policy_and_txn())
def test_evaluate_is_deterministic_and_does_not_change_its_inputs(
    pt: tuple[Policy, Transaction],
) -> None:
    policy, txn = pt
    snapshot = (policy.model_dump_json(), txn.model_dump_json())
    first = evaluate(policy, txn)
    for _ in range(3):
        assert evaluate(policy, txn) == first
    assert (policy.model_dump_json(), txn.model_dump_json()) == snapshot


# --------------------------------------------------------------------------------------
# Further invariants
# --------------------------------------------------------------------------------------


@given(policy_and_txn())
def test_result_agrees_with_its_trace(pt: tuple[Policy, Transaction]) -> None:
    policy, txn = pt
    result = evaluate(policy, txn)
    # Shown by `pytest --hypothesis-show-statistics`: how often 0, 1, 2 or 3+ rules match.
    n_matched = len(result.matched_ids)
    event(f"rules matched: {n_matched if n_matched < 3 else '3+'}")

    assert [rt.rule_id for rt in result.trace] == [r.id for r in policy.rules]
    for rule, rt in zip(policy.rules, result.trace, strict=True):
        assert len(rt.conditions) == len(rule.when)
        assert rt.matched == all(c.result for c in rt.conditions)
    assert result.matched_ids == tuple(rt.rule_id for rt in result.trace if rt.matched)

    matched = [r for r in policy.rules if r.id in result.matched_ids]
    if not matched:
        assert (result.decision, result.rule_id) == (Action.APPROVE, DEFAULT_RULE_ID)
    else:
        top = max(matched, key=lambda r: r.priority)
        assert (result.decision, result.rule_id) == (top.action, top.id)


@given(policy_and_txn(), st.data())
def test_rule_order_does_not_change_the_outcome(
    pt: tuple[Policy, Transaction], data: st.DataObject
) -> None:
    policy, txn = pt
    shuffled = Policy(rules=tuple(data.draw(st.permutations(policy.rules), label="order")))
    before, after = evaluate(policy, txn), evaluate(shuffled, txn)

    assert (after.decision, after.rule_id) == (before.decision, before.rule_id)
    assert set(after.matched_ids) == set(before.matched_ids)


@given(policy_and_txn())
def test_result_survives_a_json_round_trip(pt: tuple[Policy, Transaction]) -> None:
    # Datasets are written to JSONL and read back; the gold label must not change on the way.
    policy, txn = pt
    policy_again = Policy.model_validate_json(policy.model_dump_json())
    txn_again = Transaction.model_validate_json(txn.model_dump_json())
    assert evaluate(policy_again, txn_again) == evaluate(policy, txn)


@given(
    st.integers(*CENTS_RANGE[FieldName.AMOUNT_USD]),
    st.integers(*CENTS_RANGE[FieldName.AMOUNT_24H_USD]),
    transactions(),
)
def test_derived_sum_is_exact_at_its_own_total(
    amount_cents: int, amount_24h_cents: int, base: Transaction
) -> None:
    # The F10 sum compared against its exact total: `ge` and `le` must hold, `gt` must not.
    txn = base.model_copy(
        update={"amount_usd": amount_cents / 100, "amount_24h_usd": amount_24h_cents / 100}
    )
    total = (amount_cents + amount_24h_cents) / 100

    def holds(op: Op) -> bool:
        condition = Condition(field=FieldName.AMOUNT_PLUS_24H, op=op, value=total)
        rule = Rule(
            id="R01",
            family="F10_cumulative",
            priority=1,
            action="ESCALATE",
            when=(condition,),
            text="cumulative",
        )
        return evaluate(Policy(rules=(rule,)), txn).rule_id == "R01"

    assert holds(Op.GE)
    assert holds(Op.LE)
    assert holds(Op.EQ)
    assert not holds(Op.GT)
    assert not holds(Op.LT)
