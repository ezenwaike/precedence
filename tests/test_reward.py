"""Tests for answer parsing and the reward functions (SPEC.md, "Reward function")."""

from __future__ import annotations

import pytest

from precedence.reward.parse import parse_answer
from precedence.reward.reward import (
    REWARD_FUNCS,
    REWARD_WEIGHTS,
    completion_text,
    decision_reward,
    format_reward,
    rule_reward,
    total_reward,
)

IDS = ("R01", "R02", "R03")
GOLD_DECISION, GOLD_RULE = "DENY", "R02"


def reply(answer: str, reasoning: str = "R02: amount_usd 1240.50 > 900 true → matches.") -> str:
    return f"<reasoning>\n{reasoning}\n</reasoning>\n{answer}"


def block(decision: str = "DENY", rule: str = "R02") -> str:
    return f'<answer>{{"decision": "{decision}", "rule": "{rule}"}}</answer>'


# --------------------------------------------------------------------------------------
# The total reward: every case the spec lists, and more
# --------------------------------------------------------------------------------------

CASES = [
    # (name, completion, expected reward)
    ("perfect answer", reply(block()), 1.6),
    ("wrong decision, right rule", reply(block("ESCALATE", "R02")), 0.1),
    ("right decision, wrong rule", reply(block("DENY", "R03")), 1.1),
    ("wrong decision, wrong rule", reply(block("APPROVE", "R01")), 0.1),
    ("two answer blocks (hedging)", reply(block() + "\n" + block("ESCALATE", "R01")), 0.0),
    ("invalid JSON", reply('<answer>{"decision": "DENY", "rule": R02}</answer>'), 0.0),
    ("made-up rule ID", reply(block("DENY", "R07")), 0.0),
    ("lowercase decision is forgiven", reply(block("deny", "R02")), 1.6),
    ("mixed-case rule ID is forgiven", reply(block("Deny", "r02")), 1.6),
    ("extra whitespace inside and around", reply('<answer>\n  { "decision" : " DENY ",\n'
                                                 '"rule":"R02" }\n</answer>\n'), 1.6),
    ("truncated at the token limit", reply('<answer>{"decision": "DENY", "rule": "R0'), 0.0),
    ("no answer block", reply("DENY because of R02"), 0.0),
    ("empty completion", "", 0.0),
    ("not a decision word", reply(block("Denied", "R02")), 0.0),
    ("unpadded rule ID", reply(block("DENY", "R2")), 0.0),
    ("extra key", reply('<answer>{"decision": "DENY", "rule": "R02", "alt": "ESCALATE"}</answer>'),
     0.0),
    ("missing key", reply('<answer>{"decision": "DENY"}</answer>'), 0.0),
    ("decision is not a string", reply('<answer>{"decision": ["DENY"], "rule": "R02"}</answer>'),
     0.0),
    ("JSON list instead of object", reply('<answer>["DENY", "R02"]</answer>'), 0.0),
    ("closing tag before opening tag", reply('</answer>{"decision": "DENY"}<answer>'), 0.0),
    ("text after the answer is ignored", reply(block()) + "\nHope that helps!", 1.6),
    ("answer with no reasoning still parses", block(), 1.6),
]  # fmt: skip


@pytest.mark.parametrize(("name", "completion", "expected"), CASES, ids=[c[0] for c in CASES])
def test_total_reward(name: str, completion: str, expected: float) -> None:
    assert total_reward(completion, IDS, GOLD_DECISION, GOLD_RULE) == pytest.approx(expected)


def test_default_is_handled() -> None:
    # DEFAULT is always a valid citation; it earns rule credit only when it is the answer.
    assert total_reward(reply(block("APPROVE", "DEFAULT")), IDS, "APPROVE", "DEFAULT") == (
        pytest.approx(1.6)
    )
    assert total_reward(reply(block("APPROVE", "default")), IDS, "APPROVE", "DEFAULT") == (
        pytest.approx(1.6)
    )
    assert total_reward(reply(block("APPROVE", "R01")), IDS, "APPROVE", "DEFAULT") == (
        pytest.approx(1.1)
    )
    assert total_reward(reply(block("APPROVE", "DEFAULT")), IDS, "DENY", "R02") == (
        pytest.approx(0.1)
    )


def test_rewards_only_take_the_spec_values() -> None:
    values = {total_reward(c, IDS, GOLD_DECISION, GOLD_RULE) for _, c, _ in CASES}
    assert {round(v, 9) for v in values} <= {0.0, 0.1, 1.1, 1.6}


# --------------------------------------------------------------------------------------
# Parser details
# --------------------------------------------------------------------------------------


def test_parse_returns_canonical_values_and_flags_normalizing() -> None:
    exact = parse_answer(block("DENY", "R02"), IDS)
    assert (exact.ok, exact.decision, exact.rule, exact.normalized) == (True, "DENY", "R02", False)
    fixed = parse_answer(block(" deny", "r02"), IDS)
    assert (fixed.ok, fixed.decision, fixed.rule, fixed.normalized) == (True, "DENY", "R02", True)


@pytest.mark.parametrize(
    ("completion", "error"),
    [
        ("no tags here", "no answer block"),
        ('<answer>{"decision": "DENY"', "not closed"),
        (block() + block(), "more than one"),
        ("<answer>{oops}</answer>", "not valid JSON"),
        (block("DENY", "R09"), "not in this policy"),
        (block("MAYBE", "R01"), "unknown decision"),
    ],
)
def test_parse_explains_failures(completion: str, error: str) -> None:
    parsed = parse_answer(completion, IDS)
    assert not parsed.ok
    assert parsed.decision is None and parsed.rule is None
    assert error in (parsed.error or "")


def test_rule_ids_are_checked_against_this_policy() -> None:
    assert parse_answer(block("DENY", "R03"), ("R01", "R02", "R03")).ok
    assert not parse_answer(block("DENY", "R03"), ("R01", "R02")).ok


# --------------------------------------------------------------------------------------
# TRL interface
# --------------------------------------------------------------------------------------


def test_weights_are_the_spec_values() -> None:
    assert REWARD_WEIGHTS == (0.1, 1.0, 0.5)  # changing these needs sign-off (CLAUDE.md)
    assert (format_reward, decision_reward, rule_reward) == REWARD_FUNCS


def test_batch_call_like_trl() -> None:
    completions = [reply(block()), reply(block("ESCALATE", "R02")), reply("no answer")]
    columns = {
        "policy_ids": [list(IDS)] * 3,
        "gold_decision": ["DENY"] * 3,
        "gold_rule": ["R02"] * 3,
        "prompts": ["p1", "p2", "p3"],  # TRL passes extra columns; they must be ignored
        "trainer_state": None,
    }
    assert format_reward(completions, **columns) == [1.0, 1.0, 0.0]
    assert decision_reward(completions, **columns) == [1.0, 0.0, 0.0]
    assert rule_reward(completions, **columns) == [1.0, 0.0, 0.0]


def test_chat_style_completions() -> None:
    message = [{"role": "assistant", "content": reply(block())}]
    assert completion_text(message) == reply(block())
    assert total_reward(message, IDS, GOLD_DECISION, GOLD_RULE) == pytest.approx(1.6)


def test_batch_lengths_must_match() -> None:
    with pytest.raises(ValueError):
        format_reward([block(), block()], policy_ids=[list(IDS)])
