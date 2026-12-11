"""Policy and transaction sampling (see SPEC.md, "Data generation and splits").

Every function takes a `random.Random` and never touches the global random state. Sampling
uses only the generator's integer and uniform draws plus fixed tables (no exp or log), so a
seed gives byte-identical data on every machine.

While a transaction is being built it is a plain dict with money in integer cents, so
adjusting a value is exact arithmetic. `to_transaction` turns it into a validated
Transaction at the end.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from precedence.dsl.schema import (
    ENUM_TYPE,
    FIELD_KIND,
    HOME_REGION,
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
    to_cents,
)
from precedence.gen.families import RuleDraft, sample_rule

MAX_RULES = 99  # IDs run R01..R99

Fields = dict[str, Any]  # a transaction under construction; money in cents

# --------------------------------------------------------------------------------------
# Transaction fields
# --------------------------------------------------------------------------------------

# A band is (lo, hi, weight): pick a band by weight, then a value uniformly inside it
# (both ends included). Bands stand in for the spec's continuous shapes without float math.
Bands = tuple[tuple[int, int, int], ...]

# Log-uniform $1 to $20,000: one band per power of ten, the last one is log10(2) = 0.3 wide.
AMOUNT_CENTS: Bands = (
    (100, 999, 10),
    (1_000, 9_999, 10),
    (10_000, 99_999, 10),
    (100_000, 999_999, 10),
    (1_000_000, 2_000_000, 3),
)
# Exponential-like, capped at 10,000 km: each band twice as wide and rarer than the last.
IP_DISTANCE_KM: Bands = (
    (0, 49, 30),
    (50, 99, 15),
    (100, 199, 15),
    (200, 399, 12),
    (400, 799, 10),
    (800, 1_599, 8),
    (1_600, 3_199, 5),
    (3_200, 6_399, 3),
    (6_400, 10_000, 2),
)
# Log-uniform 0 to 3,650 days: the last band is log10(3.65) = 0.56 wide.
ACCOUNT_AGE_DAYS: Bands = ((0, 9, 10), (10, 99, 10), (100, 999, 10), (1_000, 3_650, 6))

# Skewed-low counts (weight per value 0, 1, 2, ...).
TXN_COUNT_WEIGHTS = (20, 32, 36, 32, 24, 18, 12, 9, 7, 5, 4, *[3] * 3, *[2] * 4, *[1] * 13)
DISPUTE_WEIGHTS = (70, 15, 7, 4, 2, 2)

CHANNEL_WEIGHTS = {Channel.IN_STORE: 50, Channel.ONLINE: 40, Channel.PHONE: 10}
TIER_WEIGHTS = {CustomerTier.STANDARD: 70, CustomerTier.PLUS: 20, CustomerTier.PREMIUM: 10}
HOME_SHARE_PERCENT = 60
DEVICE_NEW_PERCENT = 20

# Plausible ranges for the noise fields, so a distractor can't be spotted by an odd value.
DISTRACTOR_RANGES: dict[str, tuple[int, int]] = {
    "loyalty_points": (0, 50_000),
    "card_last_used_days": (0, 365),
    "cart_item_count": (1, 20),
    "session_duration_s": (5, 3_600),
    "statement_cycle_day": (1, 28),
    "linked_accounts": (0, 5),
    "saved_payees": (0, 40),
    "app_session_count_7d": (0, 60),
}

# Valid range of every numeric field, in the units used while building (cents for money).
LIMITS: dict[FieldName, tuple[int, int]] = {
    FieldName.AMOUNT_USD: (100, 2_000_000),
    FieldName.AMOUNT_24H_USD: (0, 5_000_000),
    FieldName.IP_DISTANCE_KM: (0, 10_000),
    FieldName.ACCOUNT_AGE_DAYS: (0, 3_650),
    FieldName.TXN_COUNT_24H: (0, len(TXN_COUNT_WEIGHTS) - 1),
    FieldName.PRIOR_DISPUTES_90D: (0, len(DISPUTE_WEIGHTS) - 1),
    FieldName.HOUR_OF_DAY: (0, 23),
}


def _band(rng: random.Random, bands: Bands) -> int:
    lo, hi, _ = rng.choices(bands, weights=[w for _, _, w in bands])[0]
    return rng.randint(lo, hi)


def _weighted(rng: random.Random, weights: Mapping[Any, int]) -> Any:
    return rng.choices(list(weights), weights=list(weights.values()))[0]


def _amount_24h_cents(rng: random.Random, count: int) -> int:
    """Total of `count` earlier transactions, each drawn like `amount_usd`, capped."""
    total = sum(_band(rng, AMOUNT_CENTS) for _ in range(count))
    return min(total, LIMITS[FieldName.AMOUNT_24H_USD][1])


def _draw(field: FieldName, rng: random.Random, fields: Fields) -> int:
    """A fresh value of a numeric field from its usual distribution."""
    match field:
        case FieldName.AMOUNT_USD:
            return _band(rng, AMOUNT_CENTS)
        case FieldName.AMOUNT_24H_USD:
            return _amount_24h_cents(rng, fields[FieldName.TXN_COUNT_24H])
        case FieldName.IP_DISTANCE_KM:
            return _band(rng, IP_DISTANCE_KM)
        case FieldName.ACCOUNT_AGE_DAYS:
            return _band(rng, ACCOUNT_AGE_DAYS)
        case FieldName.TXN_COUNT_24H:
            return rng.choices(range(len(TXN_COUNT_WEIGHTS)), weights=TXN_COUNT_WEIGHTS)[0]
        case FieldName.PRIOR_DISPUTES_90D:
            return rng.choices(range(len(DISPUTE_WEIGHTS)), weights=DISPUTE_WEIGHTS)[0]
        case FieldName.HOUR_OF_DAY:
            return rng.randint(0, 23)
    raise ValueError(f"{field} is not a numeric field")


def sample_fields(rng: random.Random) -> Fields:
    """A transaction's 12 fields from the spec's distributions (money in cents)."""
    others = [r for r in Region if r is not HOME_REGION]
    home = rng.randrange(100) < HOME_SHARE_PERCENT
    fields: Fields = {
        FieldName.MERCHANT_CATEGORY: rng.choice(list(MerchantCategory)).value,
        FieldName.CHANNEL: _weighted(rng, CHANNEL_WEIGHTS).value,
        FieldName.REGION: (HOME_REGION if home else rng.choice(others)).value,
        FieldName.DEVICE_NEW: rng.randrange(100) < DEVICE_NEW_PERCENT,
        FieldName.CUSTOMER_TIER: _weighted(rng, TIER_WEIGHTS).value,
    }
    for field in (
        FieldName.AMOUNT_USD,
        FieldName.IP_DISTANCE_KM,
        FieldName.ACCOUNT_AGE_DAYS,
        FieldName.TXN_COUNT_24H,
        FieldName.AMOUNT_24H_USD,  # after the count: the total depends on it
        FieldName.PRIOR_DISPUTES_90D,
        FieldName.HOUR_OF_DAY,
    ):
        fields[field] = _draw(field, rng, fields)
    return fields


def sample_distractors(rng: random.Random, max_count: int) -> dict[str, int]:
    names = rng.sample(sorted(DISTRACTOR_RANGES), rng.randint(0, max_count))
    return {name: rng.randint(*DISTRACTOR_RANGES[name]) for name in sorted(names)}


def to_transaction(fields: Fields, distractors: Mapping[str, int] | None = None) -> Transaction:
    values = {str(k): v for k, v in fields.items()}
    for money in (FieldName.AMOUNT_USD, FieldName.AMOUNT_24H_USD):
        values[money.value] = fields[money] / 100  # exact cents -> nearest float, e.g. 1240.5
    return Transaction(**values, **(distractors or {}))


# --------------------------------------------------------------------------------------
# Making a condition true, or putting a value next to its threshold
# --------------------------------------------------------------------------------------


def _units(field: FieldName, value: Any) -> int:
    """A condition operand in building units: cents for money, the int otherwise."""
    return to_cents(value) if FIELD_KIND[field] is FieldKind.MONEY else int(value)


def _interval(op: Op, field: FieldName, value: Any) -> tuple[int, int]:
    """The values of `field` (building units) for which `field op value` is true."""
    lo, hi = LIMITS.get(field, (0, 10_000_000))
    if op is Op.BETWEEN:
        a, b = value
        return max(lo, _units(field, a)), min(hi, _units(field, b))
    v = _units(field, value)
    match op:
        case Op.GT:
            return v + 1, hi
        case Op.GE:
            return v, hi
        case Op.LT:
            return lo, v - 1
        case Op.LE:
            return lo, v
        case Op.EQ:
            return v, v
    raise ValueError(f"no interval for {op}")


def _set_sum(fields: Fields, total: int, rng: random.Random) -> None:
    """Make amount_usd + amount_24h_usd equal `total` cents, staying inside both ranges."""
    a_lo, a_hi = LIMITS[FieldName.AMOUNT_USD]
    h_lo, h_hi = LIMITS[FieldName.AMOUNT_24H_USD]
    total = max(a_lo + h_lo, min(total, a_hi + h_hi))
    needed_24h = total - fields[FieldName.AMOUNT_USD]
    if h_lo <= needed_24h <= h_hi and rng.randrange(4):  # usually: keep the amount
        fields[FieldName.AMOUNT_24H_USD] = needed_24h
    else:  # move both: split the total at a random point that keeps each in range
        amount = rng.randint(max(a_lo, total - h_hi), min(a_hi, total - h_lo))
        fields[FieldName.AMOUNT_USD] = amount
        fields[FieldName.AMOUNT_24H_USD] = total - amount
    if fields[FieldName.AMOUNT_24H_USD] > 0 and fields[FieldName.TXN_COUNT_24H] == 0:
        fields[FieldName.TXN_COUNT_24H] = 1  # spending in the last 24h means a transaction


def satisfy(condition: Condition, fields: Fields, rng: random.Random) -> None:
    """Change `fields` as little as needed so that `condition` holds.

    A value that already satisfies the condition is kept. Otherwise a new value is drawn
    from the field's usual distribution (falling back to uniform over the valid range), so
    planted matches look like ordinary transactions.
    """
    field, op, value = condition.field, condition.op, condition.value
    kind = FIELD_KIND[field]
    if field is FieldName.AMOUNT_PLUS_24H:
        lo, _ = _interval(op, field, value)
        current = fields[FieldName.AMOUNT_USD] + fields[FieldName.AMOUNT_24H_USD]
        if current < lo:
            _set_sum(fields, lo + rng.randint(0, max(1, lo // 2)), rng)
        return
    if kind is FieldKind.BOOL:
        fields[field] = value if op is Op.EQ else not value
        return
    if kind is FieldKind.ENUM:
        options = [m.value for m in ENUM_TYPE[field]]
        match op:
            case Op.EQ:
                allowed = [value]
            case Op.NE:
                allowed = [o for o in options if o != value]
            case Op.IN:
                allowed = list(value)
            case _:
                allowed = [o for o in options if o not in value]
        if fields[field] not in allowed:
            fields[field] = rng.choice(allowed)
        return
    lo, hi = _interval(op, field, value)
    if lo > hi:
        raise ValueError(f"{condition} cannot be satisfied")
    if lo <= fields[field] <= hi:
        return
    for _ in range(20):
        candidate = _draw(field, rng, fields)
        if lo <= candidate <= hi:
            fields[field] = candidate
            return
    fields[field] = rng.randint(lo, hi)


def is_numeric(condition: Condition) -> bool:
    return FIELD_KIND[condition.field] in (FieldKind.MONEY, FieldKind.INT)


def place_near(
    condition: Condition, fields: Fields, rng: random.Random, boundary_share: float
) -> None:
    """Put the condition's field within 10% of its threshold (either side).

    With probability `boundary_share` the value lands exactly on the threshold or one unit
    (a cent, a day, an hour) away, which is where "over" and "at least" differ.
    """
    field, op, value = condition.field, condition.op, condition.value
    if op is Op.BETWEEN:
        threshold = _units(field, rng.choice(value))
        target = threshold + rng.choice((-1, 0, 1))
    else:
        threshold = _units(field, value)
        if rng.random() < boundary_share:
            target = threshold + rng.choice((-1, 0, 1))
        else:
            spread = max(1, threshold // 10)
            target = threshold + rng.randint(-spread, spread)
    if field is FieldName.AMOUNT_PLUS_24H:
        _set_sum(fields, target, rng)
        return
    lo, hi = LIMITS[field]
    fields[field] = max(lo, min(hi, target))


# --------------------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicySpec:
    """What a policy in one split may contain."""

    k: tuple[int, int]
    allowed: frozenset[Family]
    forbidden_pairs: tuple[tuple[Family, Family], ...]
    max_per_family: int
    priorities: tuple[int, int]
    family_weights: Mapping[Family, float]
    f9_draws: int  # F9 outranks another rule with probability f9_draws / (f9_draws + 1)


def f9_draws(outranks: float) -> int:
    """The n for which max-of-n uniform draws beats one draw with probability `outranks`."""
    n = round(outranks / (1 - outranks))
    if abs(n / (n + 1) - outranks) > 1e-3:
        raise ValueError(f"f9_outranks must be n/(n+1), got {outranks}")
    return n


def _blocked(family: Family, present: set[Family], pairs: Sequence[tuple[Family, Family]]) -> bool:
    """True if adding `family` would put both members of a banned pair in the policy."""
    return any((family is a and b in present) or (family is b and a in present) for a, b in pairs)


def sample_families(
    spec: PolicySpec, k: int, required: Sequence[Family], rng: random.Random
) -> list[Family]:
    """`required` plus weighted picks up to k, within the per-family cap and pair bans."""
    families = list(required)
    while len(families) < k:
        counts, present = Counter(families), set(families)
        options = [
            f
            for f in sorted(spec.allowed, key=list(Family).index)
            if counts[f] < spec.max_per_family and not _blocked(f, present, spec.forbidden_pairs)
        ]
        if not options:
            raise ValueError(f"no family can be added to {families}")
        families.append(rng.choices(options, weights=[spec.family_weights[f] for f in options])[0])
    return families


def assign_priorities(
    drafts: Sequence[RuleDraft], spec: PolicySpec, rng: random.Random
) -> list[int]:
    """Distinct priorities from the spec's range; F9 rules tend to get the higher ones.

    Each rule draws a random key (F9: the largest of `f9_draws` keys), and the rules are
    ranked by key. So F9 outranks any other rule with probability n/(n+1) whatever the
    policy length, and two rules of other families are equally likely in either order.
    """
    lo, hi = spec.priorities
    values = sorted(rng.sample(range(lo, hi + 1), len(drafts)), reverse=True)

    def key(draft: RuleDraft) -> float:
        draws = spec.f9_draws if draft.family is Family.F9_TRUSTED_OVERRIDE else 1
        return max(rng.random() for _ in range(draws))

    keys = [key(d) for d in drafts]
    order = sorted(range(len(drafts)), key=lambda i: keys[i], reverse=True)
    priorities = [0] * len(drafts)
    for rank, i in enumerate(order):
        priorities[i] = values[rank]
    return priorities


def number_rules(
    drafts: Sequence[RuleDraft], priorities: Sequence[int], rng: random.Random
) -> Policy:
    """Pair each draft with its priority, shuffle the pairs, and number them R01..Rk.

    The returned policy lists its rules in ID order, and an ID says nothing about a rule's
    priority, family or position in the sampling.
    """
    if len(drafts) != len(priorities):
        raise ValueError(f"{len(drafts)} drafts but {len(priorities)} priorities")
    if not 1 <= len(drafts) <= MAX_RULES:
        raise ValueError(f"a policy needs 1 to {MAX_RULES} rules, got {len(drafts)}")
    pairs = list(zip(drafts, priorities, strict=True))
    rng.shuffle(pairs)
    return Policy(
        rules=tuple(
            draft.to_rule(f"R{i:02d}", priority) for i, (draft, priority) in enumerate(pairs, 1)
        )
    )


def sample_policy(
    spec: PolicySpec, k: int, required: Sequence[Family], rng: random.Random
) -> Policy:
    """k rules: families per `sample_families`, no two rules with identical conditions."""
    drafts: list[RuleDraft] = []
    for family in sample_families(spec, k, required, rng):
        for _ in range(50):
            draft = sample_rule(family, rng)
            if all(draft.when != d.when for d in drafts):
                break
        else:
            raise ValueError(f"could not draw a distinct {family} rule")
        drafts.append(draft)
    return number_rules(drafts, assign_priorities(drafts, spec, rng), rng)


def rules_of(policy: Policy, family: Family) -> list[Rule]:
    return [r for r in policy.rules if r.family is family]
