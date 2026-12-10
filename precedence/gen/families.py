"""Rule-family templates F1-F10 (see SPEC.md, "Rule families").

Each family is a function `(rng) -> RuleDraft`. It samples the family's parameters
(thresholds, category sets, action) from the `random.Random` it is given and writes the
rule's plain-English text from the rule's own conditions, so the text cannot drift from what
the engine checks. A draft has no ID or priority: those depend on the rest of the policy, so
the policy sampler assigns them with `RuleDraft.to_rule`.

All randomness comes from the `rng` argument; nothing here touches the global `random` state.
Thresholds come from fixed lists of round numbers rather than from float math such as `exp`,
so the same seed gives the same rules on every machine.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

from precedence.dsl.schema import (
    HOME_REGION,
    Action,
    Channel,
    Condition,
    CustomerTier,
    Family,
    FieldName,
    MerchantCategory,
    Op,
    Rule,
    to_cents,
)

# --------------------------------------------------------------------------------------
# Actions
# --------------------------------------------------------------------------------------

# The spec gives each family a *typical* action. A rule takes it with this probability and
# the other blocking action (DENY <-> ESCALATE) otherwise, so the action has to be read from
# the rule text rather than guessed from the family's pattern. F1 has two typical actions
# (picked 50/50) and F9 always approves.
TYPICAL_ACTION_SHARE = 0.7

TYPICAL_ACTION: dict[Family, Action] = {
    Family.F2_CATEGORY_BLOCK: Action.DENY,
    Family.F3_VELOCITY: Action.ESCALATE,
    Family.F4_GEO_MISMATCH: Action.ESCALATE,
    Family.F5_NEW_ACCOUNT: Action.DENY,
    Family.F6_NEW_DEVICE: Action.ESCALATE,
    Family.F7_DISPUTE_HISTORY: Action.DENY,
    Family.F8_NIGHT_WINDOW: Action.ESCALATE,
    Family.F10_CUMULATIVE: Action.ESCALATE,
}


def _blocking_action(rng: random.Random, typical: Action) -> Action:
    if rng.random() < TYPICAL_ACTION_SHARE:
        return typical
    return Action.ESCALATE if typical is Action.DENY else Action.DENY


# --------------------------------------------------------------------------------------
# Parameters
# --------------------------------------------------------------------------------------

ACCOUNT_AGE_LIMITS = (7, 14, 21, 30, 45, 60, 90, 120, 180, 365)
MAX_CATEGORIES = 3


@cache
def _round_numbers(lo: int, hi: int) -> tuple[int, ...]:
    """Every number in [lo, hi] with at most 2 significant figures (85, 1200, 47000...).

    Each power of ten holds 90 of them, so a uniform pick spreads evenly on a log scale:
    a threshold is as likely to be in the hundreds as in the thousands.
    """
    numbers = {m * 10**e for e in range(6) for m in range(10, 100)}
    numbers |= set(range(1, 10))
    return tuple(sorted(n for n in numbers if lo <= n <= hi))


def _round_number(rng: random.Random, lo: int, hi: int) -> int:
    return rng.choice(_round_numbers(lo, hi))


def _categories(rng: random.Random) -> tuple[str, ...]:
    """1 to 3 distinct merchant categories, listed in the enum's order."""
    members = list(MerchantCategory)
    picked = rng.sample(members, rng.randint(1, MAX_CATEGORIES))
    return tuple(m.value for m in sorted(picked, key=members.index))


# --------------------------------------------------------------------------------------
# Rule text
# --------------------------------------------------------------------------------------


def _money(value: float | int) -> str:
    cents = to_cents(value)
    if cents % 100 == 0:
        return f"${cents // 100:,}"
    return f"${cents / 100:,.2f}"


def _one_of(values: tuple[str, ...]) -> str:
    """("a",) -> "a"; ("a", "b") -> "a or b"; ("a", "b", "c") -> "a, b or c"."""
    if len(values) == 1:
        return values[0]
    return f"{', '.join(values[:-1])} or {values[-1]}"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}" if n == 1 else f"{n:,} {word}s"


def describe(condition: Condition) -> str:
    """The English clause for one condition, e.g. "the amount is over $900".

    Covers exactly the (field, operator) pairs the families use. Wording is strict:
    "over"/"under"/"less than" are strict comparisons, "at least" and "between ...
    (inclusive)" include the boundary.
    """
    field, op, value = condition.field, condition.op, condition.value
    match (field, op):
        case (FieldName.AMOUNT_USD, Op.GT):
            return f"the amount is over {_money(value)}"
        case (FieldName.AMOUNT_USD, Op.LT):
            return f"the amount is under {_money(value)}"
        case (FieldName.MERCHANT_CATEGORY, Op.IN):
            return f"the merchant category is {_one_of(value)}"
        case (FieldName.TXN_COUNT_24H, Op.GE):
            return f"there were at least {_plural(value, 'transaction')} in the last 24 hours"
        case (FieldName.REGION, Op.NE):
            return f"the region is not {value}"
        case (FieldName.IP_DISTANCE_KM, Op.GT):
            return f"the IP distance is over {value:,} km"
        case (FieldName.ACCOUNT_AGE_DAYS, Op.LT):
            return f"the account is less than {_plural(value, 'day')} old"
        case (FieldName.DEVICE_NEW, Op.EQ):
            return "the device is new" if value else "the device is not new"
        case (FieldName.CHANNEL, Op.EQ):
            return f"the channel is {value}"
        case (FieldName.PRIOR_DISPUTES_90D, Op.GE):
            return f"there were at least {_plural(value, 'dispute')} in the last 90 days"
        case (FieldName.HOUR_OF_DAY, Op.BETWEEN):
            lo, hi = value
            return f"the hour of day is between {lo} and {hi} (inclusive)"
        case (FieldName.CUSTOMER_TIER, Op.EQ):
            return f"the customer tier is {value}"
        case (FieldName.AMOUNT_PLUS_24H, Op.GT):
            return f"the amount plus the amount spent in the last 24 hours is over {_money(value)}"
    raise ValueError(f"no wording for {field} {op}")


def rule_text(when: tuple[Condition, ...], action: Action) -> str:
    """'If <clause> and <clause>, ACTION.' Every condition appears, in order."""
    return f"If {' and '.join(describe(c) for c in when)}, {action}."


# --------------------------------------------------------------------------------------
# Drafts
# --------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RuleDraft:
    """A sampled rule without its ID and priority."""

    family: Family
    action: Action
    when: tuple[Condition, ...]
    text: str

    def to_rule(self, rule_id: str, priority: int) -> Rule:
        return Rule(
            id=rule_id,
            family=self.family,
            priority=priority,
            action=self.action,
            when=self.when,
            text=self.text,
        )


def _draft(family: Family, action: Action, *when: Condition) -> RuleDraft:
    return RuleDraft(family=family, action=action, when=when, text=rule_text(when, action))


def _c(field: FieldName, op: Op, value: object) -> Condition:
    return Condition(field=field, op=op, value=value)


# --------------------------------------------------------------------------------------
# Families
# --------------------------------------------------------------------------------------


def f1_threshold(rng: random.Random) -> RuleDraft:
    """Amount over X."""
    action = rng.choice([Action.ESCALATE, Action.DENY])
    x = _round_number(rng, 100, 10_000)
    return _draft(Family.F1_THRESHOLD, action, _c(FieldName.AMOUNT_USD, Op.GT, x))


def f2_category_block(rng: random.Random) -> RuleDraft:
    """Category in set S, and (half the time) amount over X."""
    family = Family.F2_CATEGORY_BLOCK
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    when = [_c(FieldName.MERCHANT_CATEGORY, Op.IN, _categories(rng))]
    if rng.random() < 0.5:
        when.append(_c(FieldName.AMOUNT_USD, Op.GT, _round_number(rng, 50, 2_000)))
    return _draft(family, action, *when)


def f3_velocity(rng: random.Random) -> RuleDraft:
    """At least N transactions in the last 24 hours."""
    family = Family.F3_VELOCITY
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    n = rng.randint(3, 15)
    return _draft(family, action, _c(FieldName.TXN_COUNT_24H, Op.GE, n))


def f4_geo_mismatch(rng: random.Random) -> RuleDraft:
    """Region is not the home region, and IP distance over D km."""
    family = Family.F4_GEO_MISMATCH
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    d = _round_number(rng, 50, 5_000)
    return _draft(
        family,
        action,
        _c(FieldName.REGION, Op.NE, HOME_REGION.value),
        _c(FieldName.IP_DISTANCE_KM, Op.GT, d),
    )


def f5_new_account(rng: random.Random) -> RuleDraft:
    """Account younger than A days, and amount over X."""
    family = Family.F5_NEW_ACCOUNT
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    a = rng.choice(ACCOUNT_AGE_LIMITS)
    x = _round_number(rng, 100, 5_000)
    return _draft(
        family,
        action,
        _c(FieldName.ACCOUNT_AGE_DAYS, Op.LT, a),
        _c(FieldName.AMOUNT_USD, Op.GT, x),
    )


def f6_new_device(rng: random.Random) -> RuleDraft:
    """New device, online channel, and amount over X."""
    family = Family.F6_NEW_DEVICE
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    x = _round_number(rng, 50, 2_000)
    return _draft(
        family,
        action,
        _c(FieldName.DEVICE_NEW, Op.EQ, True),
        _c(FieldName.CHANNEL, Op.EQ, Channel.ONLINE.value),
        _c(FieldName.AMOUNT_USD, Op.GT, x),
    )


def f7_dispute_history(rng: random.Random) -> RuleDraft:
    """At least K disputes in the last 90 days."""
    family = Family.F7_DISPUTE_HISTORY
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    k = rng.randint(1, 3)
    return _draft(family, action, _c(FieldName.PRIOR_DISPUTES_90D, Op.GE, k))


def f8_night_window(rng: random.Random) -> RuleDraft:
    """Hour of day in a night window [lo, hi], and category in set S."""
    family = Family.F8_NIGHT_WINDOW
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    lo, hi = rng.randint(0, 2), rng.randint(4, 6)
    return _draft(
        family,
        action,
        _c(FieldName.HOUR_OF_DAY, Op.BETWEEN, (lo, hi)),
        _c(FieldName.MERCHANT_CATEGORY, Op.IN, _categories(rng)),
    )


def f9_trusted_override(rng: random.Random) -> RuleDraft:
    """Premium tier and amount under Y: always APPROVE."""
    y = _round_number(rng, 500, 10_000)
    return _draft(
        Family.F9_TRUSTED_OVERRIDE,
        Action.APPROVE,
        _c(FieldName.CUSTOMER_TIER, Op.EQ, CustomerTier.PREMIUM.value),
        _c(FieldName.AMOUNT_USD, Op.LT, y),
    )


def f10_cumulative(rng: random.Random) -> RuleDraft:
    """Amount plus the last 24 hours' spending over L."""
    family = Family.F10_CUMULATIVE
    action = _blocking_action(rng, TYPICAL_ACTION[family])
    limit = _round_number(rng, 1_000, 40_000)
    return _draft(family, action, _c(FieldName.AMOUNT_PLUS_24H, Op.GT, limit))


FamilySampler = Callable[[random.Random], RuleDraft]

FAMILIES: dict[Family, FamilySampler] = {
    Family.F1_THRESHOLD: f1_threshold,
    Family.F2_CATEGORY_BLOCK: f2_category_block,
    Family.F3_VELOCITY: f3_velocity,
    Family.F4_GEO_MISMATCH: f4_geo_mismatch,
    Family.F5_NEW_ACCOUNT: f5_new_account,
    Family.F6_NEW_DEVICE: f6_new_device,
    Family.F7_DISPUTE_HISTORY: f7_dispute_history,
    Family.F8_NIGHT_WINDOW: f8_night_window,
    Family.F9_TRUSTED_OVERRIDE: f9_trusted_override,
    Family.F10_CUMULATIVE: f10_cumulative,
}


def sample_rule(family: Family, rng: random.Random) -> RuleDraft:
    """A rule of `family` with freshly sampled parameters."""
    return FAMILIES[family](rng)
