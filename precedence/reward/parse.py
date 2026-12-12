"""Parse a model's answer (SPEC.md, "Parsing rules"). Shared by the rewards and evaluation,
so a training reward and a test score always mean the same thing.

An answer parses when all of these hold:

- The completion has exactly one `<answer>` and one `</answer>`, in that order. Zero blocks,
  two blocks (hedging), or a block cut off at the token limit all fail.
- The block holds a JSON object with exactly the keys `decision` and `rule`, both strings.
- `decision` is APPROVE, DENY or ESCALATE, and `rule` is an ID in this policy or DEFAULT.

Capital letters and surrounding spaces in the two values are forgiven ("deny" counts as
DENY, " r01 " as R01; DECISIONS.md, accepting "deny" as DENY), and `normalized` records
that it happened. Nothing else is: "Denied", "R1" or a made-up rule ID fail, so forgiving
case can't turn a wrong answer into a right one.
"""

from __future__ import annotations

import json
from collections.abc import Collection
from dataclasses import dataclass

DECISIONS = frozenset({"APPROVE", "DENY", "ESCALATE"})
DEFAULT_RULE = "DEFAULT"
OPEN, CLOSE = "<answer>", "</answer>"


@dataclass(frozen=True, slots=True)
class Parsed:
    """The outcome of parsing one completion."""

    ok: bool
    decision: str | None = None  # APPROVE / DENY / ESCALATE, when ok
    rule: str | None = None  # a policy rule ID or DEFAULT, when ok
    normalized: bool = False  # case or spaces had to be fixed
    error: str | None = None  # why it failed, when not ok


def _fail(error: str) -> Parsed:
    return Parsed(ok=False, error=error)


def parse_answer(text: str, policy_ids: Collection[str]) -> Parsed:
    """Parse the single answer block in `text` against the policy's rule IDs."""
    opens, closes = text.count(OPEN), text.count(CLOSE)
    if opens == 0 and closes == 0:
        return _fail("no answer block")
    if opens != 1 or closes != 1:
        if opens == 1 and closes == 0:
            return _fail("answer block not closed")
        return _fail("more than one answer block")
    start, end = text.index(OPEN) + len(OPEN), text.index(CLOSE)
    if end < start:
        return _fail("answer block not closed")

    try:
        answer = json.loads(text[start:end])
    except json.JSONDecodeError:
        return _fail("answer is not valid JSON")
    if not isinstance(answer, dict) or set(answer) != {"decision", "rule"}:
        return _fail('answer must be a JSON object with exactly "decision" and "rule"')
    raw_decision, raw_rule = answer["decision"], answer["rule"]
    if not isinstance(raw_decision, str) or not isinstance(raw_rule, str):
        return _fail("decision and rule must be strings")

    decision, rule = raw_decision.strip().upper(), raw_rule.strip().upper()
    if decision not in DECISIONS:
        return _fail(f"unknown decision {raw_decision!r}")
    if rule != DEFAULT_RULE and rule not in policy_ids:
        return _fail(f"rule {raw_rule!r} is not in this policy")
    return Parsed(
        ok=True,
        decision=decision,
        rule=rule,
        normalized=(decision, rule) != (raw_decision, raw_rule),
    )
