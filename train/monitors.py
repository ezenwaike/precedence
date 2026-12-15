"""Hacking monitors logged during GRPO (SPEC.md, "Hacking guards and monitors").

TRL already logs each reward component and the completion lengths. This adds what it
can't know: the share of each predicted decision (class collapse) and how often the cited
rule really matches (citing a rule without checking it). The monitors ride along with
format_reward, so the reward functions and their weights stay exactly as specified.
"""

from __future__ import annotations

import functools
import sys
from collections.abc import Callable, Sequence
from typing import Any

from precedence.reward.parse import DEFAULT_RULE, parse_answer
from precedence.reward.reward import completion_text

CLASSES = ("APPROVE", "DENY", "ESCALATE")
CLASS_ALERT = 0.6  # warn when one decision is over 60% of a batch's predictions


def monitor_stats(
    completions: Sequence[Any],
    policy_ids: Sequence[Sequence[str]],
    gold_matched: Sequence[Sequence[str]],
) -> dict[str, float]:
    """Decision shares and grounded-citation rate for one batch of completions."""
    parsed = [
        parse_answer(completion_text(c), ids)
        for c, ids in zip(completions, policy_ids, strict=True)
    ]
    n = len(parsed)
    stats = {f"pred_share/{d}": sum(p.decision == d for p in parsed) / n for d in CLASSES}
    stats["pred_share/INVALID"] = sum(not p.ok for p in parsed) / n
    stats["max_class_share"] = max(stats[f"pred_share/{d}"] for d in CLASSES)
    valid = [(p, m) for p, m in zip(parsed, gold_matched, strict=True) if p.ok]
    if valid:  # same definition as evaluation: DEFAULT is grounded when nothing matched
        grounded = sum((not m) if p.rule == DEFAULT_RULE else (p.rule in m) for p, m in valid)
        stats["grounded_citation_rate"] = grounded / len(valid)
    return stats


def monitored(reward_fn: Callable[..., list[float]]) -> Callable[..., list[float]]:
    """`reward_fn` unchanged, plus the monitors logged through TRL's `log_metric`."""

    @functools.wraps(reward_fn)  # keeps the name TRL logs it under
    def wrapper(
        completions: Sequence[Any],
        policy_ids: Sequence[Sequence[str]],
        gold_matched: Sequence[Sequence[str]],
        log_metric: Callable[[str, float], None] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        stats = monitor_stats(completions, policy_ids, gold_matched)
        if log_metric is not None:
            for key, value in stats.items():
                log_metric(f"monitor/{key}", value)
        if stats["max_class_share"] > CLASS_ALERT:
            shares = {d: round(stats[f"pred_share/{d}"], 2) for d in CLASSES}
            print(f"[monitor] one decision is over {CLASS_ALERT:.0%}: {shares}", file=sys.stderr)
        return reward_fn(completions, policy_ids=policy_ids, gold_matched=gold_matched, **kwargs)

    return wrapper
