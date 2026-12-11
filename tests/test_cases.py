"""Tests for policy and transaction sampling (precedence.gen.cases)."""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

import pytest
from pydantic import ValidationError

from precedence.dsl.schema import (
    DISTRACTOR_FIELDS,
    Condition,
    Family,
    FieldName,
    Op,
    Policy,
    to_cents,
)
from precedence.engine.evaluate import evaluate
from precedence.gen.cases import (
    DISTRACTOR_RANGES,
    PolicySpec,
    assign_priorities,
    f9_draws,
    is_numeric,
    number_rules,
    place_near,
    sample_distractors,
    sample_fields,
    sample_policy,
    satisfy,
    to_transaction,
)
from precedence.gen.families import RuleDraft, sample_rule

F_AMOUNT = FieldName.AMOUNT_USD
F_SUM = FieldName.AMOUNT_PLUS_24H

FAMILIES = [
    Family.F1_THRESHOLD,
    Family.F3_VELOCITY,
    Family.F5_NEW_ACCOUNT,
    Family.F7_DISPUTE_HISTORY,
]


def make_drafts(seed: int = 0) -> list[RuleDraft]:
    rng = random.Random(seed)
    return [sample_rule(family, rng) for family in FAMILIES]


def test_ids_run_r01_to_rk_in_order() -> None:
    policy = number_rules(make_drafts(), [10, 20, 30, 40], random.Random(1))
    assert policy.rule_ids == ("R01", "R02", "R03", "R04")


def test_each_draft_keeps_its_own_priority() -> None:
    drafts = make_drafts()
    priorities = [10, 20, 30, 40]
    policy = number_rules(drafts, priorities, random.Random(1))
    by_text = {r.text: r for r in policy.rules}
    assert len(by_text) == len(drafts)
    for draft, priority in zip(drafts, priorities, strict=True):
        rule = by_text[draft.text]
        assert (rule.family, rule.action, rule.when, rule.priority) == (
            draft.family,
            draft.action,
            draft.when,
            priority,
        )


def test_same_seed_same_numbering() -> None:
    drafts, priorities = make_drafts(), [10, 20, 30, 40]
    assert number_rules(drafts, priorities, random.Random(7)) == number_rules(
        drafts, priorities, random.Random(7)
    )


def test_id_carries_no_information_about_priority() -> None:
    # Over many seeds, the top-priority rule is equally likely to get any of the 4 IDs.
    drafts, priorities = make_drafts(), [10, 20, 30, 40]
    top_ids = Counter()
    for seed in range(400):
        policy = number_rules(drafts, priorities, random.Random(seed))
        top_ids[max(policy.rules, key=lambda r: r.priority).id] += 1
    assert set(top_ids) == {"R01", "R02", "R03", "R04"}
    assert all(0.15 < n / 400 < 0.35 for n in top_ids.values())


def test_numbering_leaves_the_global_random_state_alone() -> None:
    random.seed(99)
    state = random.getstate()
    number_rules(make_drafts(), [10, 20, 30, 40], random.Random(3))
    assert random.getstate() == state


def test_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="4 drafts but 3 priorities"):
        number_rules(make_drafts(), [1, 2, 3], random.Random(0))


def test_rejects_empty_and_oversized_policies() -> None:
    with pytest.raises(ValueError, match="1 to 99 rules"):
        number_rules([], [], random.Random(0))
    draft = make_drafts()[0]
    with pytest.raises(ValueError, match="1 to 99 rules"):
        number_rules([draft] * 100, list(range(1, 101)), random.Random(0))


def test_rejects_duplicate_priorities() -> None:
    with pytest.raises(ValidationError, match="duplicate priorities"):
        number_rules(make_drafts(), [5, 5, 6, 7], random.Random(0))


# --------------------------------------------------------------------------------------
# Transactions
# --------------------------------------------------------------------------------------


def test_sampled_fields_make_valid_transactions() -> None:
    rng = random.Random(0)
    for _ in range(500):
        fields = sample_fields(rng)
        txn = to_transaction(fields, sample_distractors(rng, 4))
        assert to_cents(txn.amount_usd) == fields[FieldName.AMOUNT_USD]  # exact cents
        assert to_cents(txn.amount_24h_usd) == fields[FieldName.AMOUNT_24H_USD]
        assert len(txn.distractors) <= 4
        if txn.txn_count_24h == 0:
            assert txn.amount_24h_usd == 0  # no earlier transactions, no earlier spending


def test_field_shapes_follow_the_spec() -> None:
    rng = random.Random(1)
    rows = [sample_fields(rng) for _ in range(4_000)]

    def share(test: Any) -> float:
        return sum(test(r) for r in rows) / len(rows)

    assert 0.55 < share(lambda r: r[FieldName.REGION] == "REGION_A") < 0.65
    assert 0.17 < share(lambda r: r[FieldName.DEVICE_NEW]) < 0.23
    assert 0.08 < share(lambda r: r[FieldName.CUSTOMER_TIER] == "premium") < 0.12
    assert 0.47 < share(lambda r: r[FieldName.CHANNEL] == "in_store") < 0.53
    # Log-uniform $1-$20,000: about a quarter below $10, a quarter in each next decade.
    assert 0.20 < share(lambda r: r[FieldName.AMOUNT_USD] < 1_000) < 0.27
    assert 0.03 < share(lambda r: r[FieldName.AMOUNT_USD] >= 1_000_000) < 0.10
    assert share(lambda r: r[FieldName.TXN_COUNT_24H] <= 5) > 0.6  # skewed low
    assert share(lambda r: r[FieldName.PRIOR_DISPUTES_90D] == 0) > 0.6


def test_every_distractor_has_a_plausible_range() -> None:
    assert set(DISTRACTOR_RANGES) == set(DISTRACTOR_FIELDS)
    assert DISTRACTOR_RANGES["statement_cycle_day"] == (1, 28)


# --------------------------------------------------------------------------------------
# Planting matches and near-threshold values
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("family", list(Family))
def test_satisfy_makes_every_rule_match(family: Family) -> None:
    for seed in range(200):
        rng = random.Random(seed)
        rule = sample_rule(family, rng).to_rule("R01", 1)
        fields = sample_fields(rng)
        for condition in rule.when:
            satisfy(condition, fields, rng)
        assert evaluate(Policy(rules=(rule,)), to_transaction(fields)).matched_ids == ("R01",)


def test_satisfy_keeps_a_value_that_already_holds() -> None:
    rng = random.Random(0)
    fields = sample_fields(rng)
    fields[FieldName.AMOUNT_USD] = 150_000  # $1,500
    satisfy(Condition(field="amount_usd", op="gt", value=900), fields, rng)
    assert fields[FieldName.AMOUNT_USD] == 150_000


def _value(field: FieldName, fields: dict) -> int:
    if field is FieldName.AMOUNT_PLUS_24H:
        return fields[FieldName.AMOUNT_USD] + fields[FieldName.AMOUNT_24H_USD]
    return fields[field]


@pytest.mark.parametrize("family", list(Family))
def test_place_near_lands_within_ten_percent(family: Family) -> None:
    for seed in range(200):
        rng = random.Random(seed)
        for condition in sample_rule(family, rng).when:
            if not is_numeric(condition):
                continue
            fields = sample_fields(rng)
            place_near(condition, fields, rng, boundary_share=0.25)
            value = _value(condition.field, fields)
            if condition.op is Op.BETWEEN:
                assert min(abs(value - t) for t in condition.value) <= 1
            else:
                unit = 100 if condition.field in (F_AMOUNT, F_SUM) else 1
                threshold = round(condition.value * unit)
                assert abs(value - threshold) <= max(1, threshold // 10)


def test_boundary_values_sit_on_the_threshold_or_one_unit_away() -> None:
    condition = Condition(field="amount_usd", op="gt", value=900)
    seen = set()
    for seed in range(100):
        rng = random.Random(seed)
        fields = sample_fields(rng)
        place_near(condition, fields, rng, boundary_share=1.0)
        seen.add(fields[FieldName.AMOUNT_USD])
    assert seen == {89_999, 90_000, 90_001}  # $899.99, $900.00, $900.01


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------

PAIRS = (
    (Family.F2_CATEGORY_BLOCK, Family.F9_TRUSTED_OVERRIDE),
    (Family.F3_VELOCITY, Family.F6_NEW_DEVICE),
    (Family.F5_NEW_ACCOUNT, Family.F10_CUMULATIVE),
)


def spec(**overrides: Any) -> PolicySpec:
    values: dict[str, Any] = {
        "k": (2, 8),
        "allowed": frozenset(Family) - {Family.F8_NIGHT_WINDOW},
        "forbidden_pairs": PAIRS,
        "max_per_family": 3,
        "priorities": (1, 20),
        "family_weights": dict.fromkeys(Family, 1.0),
        "f9_draws": 3,
    }
    return PolicySpec(**{**values, **overrides})


def test_policies_respect_bans_caps_and_requirements() -> None:
    rng = random.Random(0)
    for _ in range(300):
        k = rng.randint(2, 12)
        policy = sample_policy(spec(), k, [Family.F9_TRUSTED_OVERRIDE], rng)
        families = Counter(r.family for r in policy.rules)
        assert len(policy.rules) == k
        assert Family.F9_TRUSTED_OVERRIDE in families
        assert Family.F8_NIGHT_WINDOW not in families
        assert max(families.values()) <= 3
        assert not any(a in families and b in families for a, b in PAIRS)
        conditions = [r.when for r in policy.rules]
        assert len(set(conditions)) == len(conditions)  # no two identical rules


def test_twelve_rules_need_repeats() -> None:
    # 6 families at most once F8 and one of each pair are out, so 12 rules must repeat.
    policy = sample_policy(spec(), 12, [], random.Random(3))
    assert max(Counter(r.family for r in policy.rules).values()) >= 2


def test_cannot_exceed_what_the_caps_allow() -> None:
    with pytest.raises(ValueError, match="no family can be added"):
        sample_policy(spec(max_per_family=1), 7, [], random.Random(0))


def test_f9_outranks_other_rules_three_times_in_four() -> None:
    wins = total = 0
    for seed in range(2_000):
        rng = random.Random(seed)
        drafts = [
            sample_rule(Family.F9_TRUSTED_OVERRIDE, rng),
            *(sample_rule(Family.F1_THRESHOLD, rng) for _ in range(rng.randint(1, 5))),
        ]
        priorities = assign_priorities(drafts, spec(), rng)
        assert len(set(priorities)) == len(priorities)
        wins += sum(priorities[0] > p for p in priorities[1:])
        total += len(priorities) - 1
    assert 0.72 < wins / total < 0.78


def test_f9_draws_maps_shares_to_whole_numbers() -> None:
    assert f9_draws(0.75) == 3
    assert f9_draws(0.5) == 1
    with pytest.raises(ValueError, match="n/\\(n\\+1\\)"):
        f9_draws(0.7)


def test_sampling_leaves_the_global_random_state_alone() -> None:
    random.seed(5)
    state = random.getstate()
    rng = random.Random(0)
    sample_policy(spec(), 6, [], rng)
    fields = sample_fields(rng)
    place_near(Condition(field="amount_usd", op="gt", value=900), fields, rng, 0.5)
    assert random.getstate() == state
