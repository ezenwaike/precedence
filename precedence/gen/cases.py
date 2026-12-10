"""Policy and transaction sampling (see SPEC.md, "Data generation and splits").

So far: numbering a policy's rules. Rule IDs are handed out in random order, so an ID says
nothing about a rule's priority, family or position in the sampling.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

from precedence.dsl.schema import Policy
from precedence.gen.families import RuleDraft

MAX_RULES = 99  # IDs run R01..R99


def number_rules(
    drafts: Sequence[RuleDraft], priorities: Sequence[int], rng: random.Random
) -> Policy:
    """Pair each draft with its priority, shuffle the pairs, and number them R01..Rk.

    The returned policy lists its rules in ID order.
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
