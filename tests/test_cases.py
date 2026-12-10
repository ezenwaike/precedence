"""Tests for policy assembly: numbering rules R01..Rk in random order."""

from __future__ import annotations

import random
from collections import Counter

import pytest
from pydantic import ValidationError

from precedence.dsl.schema import Family
from precedence.gen.cases import number_rules
from precedence.gen.families import RuleDraft, sample_rule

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
