"""Pydantic models for the Precedence rule DSL: Transaction, Condition, Rule, Policy.

Everything here is synthetic and written from scratch for this project (see SPEC.md).

Money values are floats with at most 2 decimals at the boundary (JSON, prompts), but every
comparison goes through `to_cents`, so the engine never compares or adds raw floats.
"""

from __future__ import annotations

import math
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

# --------------------------------------------------------------------------------------
# Enums
# --------------------------------------------------------------------------------------


class MerchantCategory(StrEnum):
    GROCERY = "grocery"
    RESTAURANTS = "restaurants"
    FUEL = "fuel"
    PHARMACY = "pharmacy"
    ELECTRONICS = "electronics"
    TRAVEL = "travel"
    GAMING = "gaming"
    JEWELRY = "jewelry"
    GIFT_CARDS = "gift_cards"
    CRYPTO_EXCHANGE = "crypto_exchange"


class Channel(StrEnum):
    IN_STORE = "in_store"
    ONLINE = "online"
    PHONE = "phone"


class Region(StrEnum):
    """Synthetic region codes. They carry no real-world geography."""

    REGION_A = "REGION_A"
    REGION_B = "REGION_B"
    REGION_C = "REGION_C"
    REGION_D = "REGION_D"
    REGION_E = "REGION_E"
    REGION_F = "REGION_F"


HOME_REGION = Region.REGION_A


class CustomerTier(StrEnum):
    STANDARD = "standard"
    PLUS = "plus"
    PREMIUM = "premium"


class Action(StrEnum):
    APPROVE = "APPROVE"
    DENY = "DENY"
    ESCALATE = "ESCALATE"


class Op(StrEnum):
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    EQ = "eq"
    NE = "ne"
    IN = "in"
    NOT_IN = "not_in"
    BETWEEN = "between"  # inclusive at both ends


class Family(StrEnum):
    F1_THRESHOLD = "F1_threshold"
    F2_CATEGORY_BLOCK = "F2_category_block"
    F3_VELOCITY = "F3_velocity"
    F4_GEO_MISMATCH = "F4_geo_mismatch"
    F5_NEW_ACCOUNT = "F5_new_account"
    F6_NEW_DEVICE = "F6_new_device"
    F7_DISPUTE_HISTORY = "F7_dispute_history"
    F8_NIGHT_WINDOW = "F8_night_window"
    F9_TRUSTED_OVERRIDE = "F9_trusted_override"
    F10_CUMULATIVE = "F10_cumulative"


class FieldName(StrEnum):
    """Fields a rule may reference. Each name except the derived one is a Transaction field."""

    AMOUNT_USD = "amount_usd"
    MERCHANT_CATEGORY = "merchant_category"
    CHANNEL = "channel"
    REGION = "region"
    IP_DISTANCE_KM = "ip_distance_km"
    ACCOUNT_AGE_DAYS = "account_age_days"
    TXN_COUNT_24H = "txn_count_24h"
    AMOUNT_24H_USD = "amount_24h_usd"
    DEVICE_NEW = "device_new"
    PRIOR_DISPUTES_90D = "prior_disputes_90d"
    CUSTOMER_TIER = "customer_tier"
    HOUR_OF_DAY = "hour_of_day"
    # The one derived operand (used by F10): amount_usd + amount_24h_usd.
    AMOUNT_PLUS_24H = "amount_usd + amount_24h_usd"


class FieldKind(StrEnum):
    MONEY = "money"
    INT = "int"
    BOOL = "bool"
    ENUM = "enum"


FIELD_KIND: dict[FieldName, FieldKind] = {
    FieldName.AMOUNT_USD: FieldKind.MONEY,
    FieldName.MERCHANT_CATEGORY: FieldKind.ENUM,
    FieldName.CHANNEL: FieldKind.ENUM,
    FieldName.REGION: FieldKind.ENUM,
    FieldName.IP_DISTANCE_KM: FieldKind.INT,
    FieldName.ACCOUNT_AGE_DAYS: FieldKind.INT,
    FieldName.TXN_COUNT_24H: FieldKind.INT,
    FieldName.AMOUNT_24H_USD: FieldKind.MONEY,
    FieldName.DEVICE_NEW: FieldKind.BOOL,
    FieldName.PRIOR_DISPUTES_90D: FieldKind.INT,
    FieldName.CUSTOMER_TIER: FieldKind.ENUM,
    FieldName.HOUR_OF_DAY: FieldKind.INT,
    FieldName.AMOUNT_PLUS_24H: FieldKind.MONEY,
}

ENUM_TYPE: dict[FieldName, type[StrEnum]] = {
    FieldName.MERCHANT_CATEGORY: MerchantCategory,
    FieldName.CHANNEL: Channel,
    FieldName.REGION: Region,
    FieldName.CUSTOMER_TIER: CustomerTier,
}

_ORDERED = {Op.LT, Op.LE, Op.GT, Op.GE}
_EQUALITY = {Op.EQ, Op.NE}
_MEMBERSHIP = {Op.IN, Op.NOT_IN}

ALLOWED_OPS: dict[FieldKind, frozenset[Op]] = {
    FieldKind.MONEY: frozenset(_ORDERED | _EQUALITY | {Op.BETWEEN}),
    FieldKind.INT: frozenset(_ORDERED | _EQUALITY | _MEMBERSHIP | {Op.BETWEEN}),
    FieldKind.BOOL: frozenset(_EQUALITY),
    FieldKind.ENUM: frozenset(_EQUALITY | _MEMBERSHIP),
}

# Fields the generator may add as noise. No rule can reference them (they are not in
# FieldName); the allowlist only exists so a typo in a real field name fails loudly.
DISTRACTOR_FIELDS: frozenset[str] = frozenset(
    {
        "loyalty_points",
        "card_last_used_days",
        "cart_item_count",
        "session_duration_s",
        "statement_cycle_day",
        "linked_accounts",
        "saved_payees",
        "app_session_count_7d",
    }
)

# --------------------------------------------------------------------------------------
# Money
# --------------------------------------------------------------------------------------


def to_cents(value: float | int) -> int:
    """Convert a dollar amount with at most 2 decimals to exact integer cents.

    Uses the float's shortest repr, so 0.29 becomes 29 (not 28.999...). Raises ValueError
    for bools, non-finite values, or more than 2 decimals.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"money must be a number, got {value!r}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"money must be finite, got {value!r}")
    try:
        cents = Decimal(repr(value)) * 100
    except InvalidOperation as exc:  # pragma: no cover - repr of a finite number parses
        raise ValueError(f"not a valid amount: {value!r}") from exc
    if cents != cents.to_integral_value():
        raise ValueError(f"money must have at most 2 decimals, got {value!r}")
    return int(cents)


def _check_money(value: float) -> float:
    to_cents(value)
    return value


Money = Annotated[float, Field(strict=True), AfterValidator(_check_money)]
StrictInt = Annotated[int, Field(strict=True)]
StrictBool = Annotated[bool, Field(strict=True)]

# --------------------------------------------------------------------------------------
# Transaction
# --------------------------------------------------------------------------------------


class Transaction(BaseModel):
    """One transaction. Extra keys are allowed only if they are known distractor fields."""

    model_config = ConfigDict(extra="allow", frozen=True)

    amount_usd: Annotated[Money, Field(ge=1, le=20_000)]
    merchant_category: MerchantCategory
    channel: Channel
    region: Region
    ip_distance_km: Annotated[StrictInt, Field(ge=0, le=10_000)]
    account_age_days: Annotated[StrictInt, Field(ge=0, le=3_650)]
    txn_count_24h: Annotated[StrictInt, Field(ge=0, le=30)]
    amount_24h_usd: Annotated[Money, Field(ge=0, le=50_000)]
    device_new: StrictBool
    prior_disputes_90d: Annotated[StrictInt, Field(ge=0, le=5)]
    customer_tier: CustomerTier
    hour_of_day: Annotated[StrictInt, Field(ge=0, le=23)]

    @model_validator(mode="after")
    def _check_distractors(self) -> Transaction:
        for name, value in (self.model_extra or {}).items():
            if name not in DISTRACTOR_FIELDS:
                raise ValueError(f"unknown transaction field {name!r}")
            if not isinstance(value, bool | int | float | str):
                raise ValueError(f"distractor {name!r} must be a scalar, got {value!r}")
        return self

    @property
    def distractors(self) -> dict[str, bool | int | float | str]:
        return dict(self.model_extra or {})


# --------------------------------------------------------------------------------------
# Condition, Rule, Policy
# --------------------------------------------------------------------------------------

Scalar = bool | int | float | str
ConditionValue = Scalar | tuple[Scalar, ...]


def _check_scalar(field: FieldName, value: Scalar) -> None:
    """Raise ValueError if `value` is not a valid operand for `field`."""
    kind = FIELD_KIND[field]
    if kind is FieldKind.MONEY:
        to_cents(value)  # rejects bools, strings, >2 decimals
    elif kind is FieldKind.INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{field} needs an integer value, got {value!r}")
    elif kind is FieldKind.BOOL:
        if not isinstance(value, bool):
            raise ValueError(f"{field} needs true or false, got {value!r}")
    else:
        allowed = {member.value for member in ENUM_TYPE[field]}
        if not isinstance(value, str) or value not in allowed:
            raise ValueError(f"{field} needs one of {sorted(allowed)}, got {value!r}")


class Condition(BaseModel):
    """`field op value`. `in`/`not_in` take a list; `between` takes [lo, hi], inclusive."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    field: FieldName
    op: Op
    value: ConditionValue

    @model_validator(mode="after")
    def _check_operand(self) -> Condition:
        kind = FIELD_KIND[self.field]
        if self.op not in ALLOWED_OPS[kind]:
            raise ValueError(f"operator {self.op!s} is not allowed on {kind!s} field {self.field}")

        if self.op in _MEMBERSHIP:
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError(f"{self.op!s} needs a non-empty list, got {self.value!r}")
            for item in self.value:
                _check_scalar(self.field, item)
            if len(set(self.value)) != len(self.value):
                raise ValueError(f"{self.op!s} list has duplicates: {self.value!r}")
        elif self.op is Op.BETWEEN:
            if not isinstance(self.value, tuple) or len(self.value) != 2:
                raise ValueError(f"between needs [lo, hi], got {self.value!r}")
            lo, hi = self.value
            _check_scalar(self.field, lo)
            _check_scalar(self.field, hi)
            if lo > hi:
                raise ValueError(f"between needs lo <= hi, got {self.value!r}")
        else:
            if isinstance(self.value, tuple):
                raise ValueError(f"{self.op!s} needs a single value, got {self.value!r}")
            _check_scalar(self.field, self.value)
        return self


class Rule(BaseModel):
    """A conjunction of conditions with a priority (higher wins) and an action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^R(0[1-9]|[1-9][0-9])$")  # R01..R99; never "DEFAULT"
    family: Family
    priority: Annotated[StrictInt, Field(ge=1)]
    action: Action
    when: tuple[Condition, ...] = Field(min_length=1)
    text: str = Field(min_length=1)


class Policy(BaseModel):
    """An ordered list of rules with unique IDs and unique priorities."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rules: tuple[Rule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _check_unique(self) -> Policy:
        ids = [rule.id for rule in self.rules]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate rule IDs: {ids}")
        priorities = [rule.priority for rule in self.rules]
        if len(set(priorities)) != len(priorities):
            raise ValueError(f"duplicate priorities: {priorities}")
        return self

    @property
    def rule_ids(self) -> tuple[str, ...]:
        return tuple(rule.id for rule in self.rules)
