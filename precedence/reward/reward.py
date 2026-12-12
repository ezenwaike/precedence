"""Reward functions for TRL's GRPOTrainer (SPEC.md, "Reward function").

    R = 1[parse ok] * (0.1 + 1.0 * 1[d = d*] + 0.5 * 1[d = d*] * 1[r = r*])

Each part is its own function returning 0.0 or 1.0, so TRL logs them separately; the
weights live in REWARD_WEIGHTS and are passed to the trainer as `reward_weights`:

- format_reward:   the answer parses                            (weight 0.1)
- decision_reward: it parses and the decision is right          (weight 1.0)
- rule_reward:     it parses, the decision and the rule are right (weight 0.5)

So the maximum is 1.6, a wrong decision with the right rule earns 0.1 (rule credit needs
the right decision), and anything unparseable earns 0 from all three.

TRL calls each function with `completions` plus every dataset column as a keyword
argument, so the dataset needs the columns `policy_ids`, `gold_decision` and `gold_rule`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from precedence.reward.parse import Parsed, parse_answer

REWARD_WEIGHTS = (0.1, 1.0, 0.5)  # format, decision, rule. Fixed by the spec.


def completion_text(completion: Any) -> str:
    """The text of one completion: a plain string, or a chat turn (list of messages)."""
    if isinstance(completion, str):
        return completion
    return "".join(message["content"] for message in completion)


def _parse_all(completions: Sequence[Any], policy_ids: Sequence[Sequence[str]]) -> list[Parsed]:
    return [
        parse_answer(completion_text(c), ids)
        for c, ids in zip(completions, policy_ids, strict=True)
    ]


def format_reward(
    completions: Sequence[Any], policy_ids: Sequence[Sequence[str]], **kwargs: Any
) -> list[float]:
    """1.0 when the answer parses."""
    return [float(p.ok) for p in _parse_all(completions, policy_ids)]


def decision_reward(
    completions: Sequence[Any],
    policy_ids: Sequence[Sequence[str]],
    gold_decision: Sequence[str],
    **kwargs: Any,
) -> list[float]:
    """1.0 when the answer parses and its decision is the engine's."""
    parsed = _parse_all(completions, policy_ids)
    return [float(p.ok and p.decision == g) for p, g in zip(parsed, gold_decision, strict=True)]


def rule_reward(
    completions: Sequence[Any],
    policy_ids: Sequence[Sequence[str]],
    gold_decision: Sequence[str],
    gold_rule: Sequence[str],
    **kwargs: Any,
) -> list[float]:
    """1.0 when the answer parses and both its decision and its rule are the engine's."""
    parsed = _parse_all(completions, policy_ids)
    return [
        float(p.ok and p.decision == d and p.rule == r)
        for p, d, r in zip(parsed, gold_decision, gold_rule, strict=True)
    ]


REWARD_FUNCS = (format_reward, decision_reward, rule_reward)


def total_reward(
    completion: Any, policy_ids: Sequence[str], gold_decision: str, gold_rule: str
) -> float:
    """The weighted sum for one completion, as the trainer computes it."""
    parts = [
        f(
            [completion],
            policy_ids=[policy_ids],
            gold_decision=[gold_decision],
            gold_rule=[gold_rule],
        )[0]
        for f in REWARD_FUNCS
    ]
    return sum(w * p for w, p in zip(REWARD_WEIGHTS, parts, strict=True))
