"""Tests for evaluation: scoring, metrics, bootstrap CIs, few-shot prompts and the run script.

Model generation is replaced by fake generators, so everything except the vLLM call is
tested here on CPU. The end-to-end tests run on a small build of the real data config.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from eval.metrics import (
    CLASSES,
    Columns,
    deciding_family,
    matched_bucket,
    rates,
    score,
    summarize,
)
from eval.run_eval import (
    EvalConfig,
    Generation,
    build_messages,
    load_config,
    pick_shots,
    run,
    run_name,
)
from precedence.render.prompt import as_messages
from precedence.reward.reward import REWARD_FUNCS
from precedence.splits.build import build
from precedence.splits.build import load_config as load_data_config

ROOT = Path(__file__).parent.parent
FAMILIES = ("F1_threshold", "F9_trusted_override", "F10_cumulative", "F3_velocity")


def record(
    decision: str = "DENY",
    rule: str = "R01",
    matched: tuple[str, ...] = ("R01",),
    k: int = 3,
    near: bool = False,
    rid: str = "val-000000",
) -> dict[str, Any]:
    """A minimal record in the data format, with rules R01..Rk."""
    policy = [
        {"id": f"R{j:02d}", "family": FAMILIES[(j - 1) % len(FAMILIES)], "priority": j}
        for j in range(1, k + 1)
    ]
    return {
        "id": rid,
        "split": "val",
        "policy": policy,
        "prompt": f"prompt {rid}",
        "gold": {"decision": decision, "rule": rule, "matched": list(matched)},
        "meta": {"k": k, "n_matched": len(matched), "near_threshold": near},
    }


def answer(decision: str, rule: str) -> str:
    body = json.dumps({"decision": decision, "rule": rule})
    return f"<reasoning>...</reasoning>\n<answer>{body}</answer>"


def row(rec: dict[str, Any], text: str, n_tokens: int = 50, finish: str = "stop") -> dict:
    return score(rec, text, n_tokens, finish)


# --- scoring -------------------------------------------------------------------------------


def test_perfect_answer_scores_everything():
    r = row(record(), answer("DENY", "R01"))
    assert r["format_valid"] and r["decision_correct"] and r["rule_correct"] and r["exact"]
    assert r["grounded"]
    assert r["reward"] == pytest.approx(1.6)


@pytest.mark.parametrize(
    "text",
    [
        answer("DENY", "R01"),
        answer("DENY", "R02"),
        answer("APPROVE", "R01"),
        answer("deny", "r01"),
        answer("DENY", "R09"),
        answer("Denied", "R01"),
        "no answer at all",
        answer("DENY", "R01") + answer("APPROVE", "R02"),
        '<answer>{"decision": "DENY", "rule": "R01"',
    ],
)
def test_eval_scores_agree_with_training_rewards(text):
    """A test score and a training reward must always mean the same thing."""
    rec = record()
    r = row(rec, text)
    kw = {
        "policy_ids": [[p["id"] for p in rec["policy"]]],
        "gold_decision": [rec["gold"]["decision"]],
        "gold_rule": [rec["gold"]["rule"]],
    }
    fmt, dec, rul = (f([text], **kw)[0] for f in REWARD_FUNCS)
    assert r["format_valid"] == (fmt == 1.0)
    assert r["decision_correct"] == (dec == 1.0)
    assert r["exact"] == (rul == 1.0)  # rule credit needs the right decision too


def test_rule_accuracy_does_not_need_the_right_decision():
    r = row(record(decision="DENY", rule="R01"), answer("ESCALATE", "R01"))
    assert r["rule_correct"] and not r["decision_correct"] and not r["exact"]


@pytest.mark.parametrize(
    ("gold_rule", "matched", "cited", "grounded"),
    [
        ("R03", ("R01", "R03"), "R01", True),  # matches but loses on priority: still grounded
        ("R03", ("R03",), "R02", False),  # cited a rule that doesn't match
        ("DEFAULT", (), "DEFAULT", True),  # nothing matched, DEFAULT is grounded
        ("R01", ("R01",), "DEFAULT", False),  # something matched, DEFAULT isn't
    ],
)
def test_grounded_citation(gold_rule, matched, cited, grounded):
    decision = "APPROVE" if gold_rule == "DEFAULT" else "DENY"
    r = row(record(decision=decision, rule=gold_rule, matched=matched), answer(decision, cited))
    assert r["grounded"] is grounded


def test_unparsed_answer_is_not_grounded():
    assert row(record(), "nothing")["grounded"] is False


def test_deciding_family_and_matched_bucket():
    assert deciding_family(record(rule="DEFAULT", decision="APPROVE", matched=())) == "DEFAULT"
    assert deciding_family(record(rule="R03")) == "F10"  # not "F1": split on the underscore
    with pytest.raises(ValueError, match="not in the policy"):
        deciding_family(record(rule="R09"))
    assert [matched_bucket(n) for n in (0, 1, 2, 3, 7)] == ["0", "1", "2", "3+", "3+"]


def test_row_keeps_the_raw_completion_and_breakdown_keys():
    r = row(record(k=4, near=True), "text", n_tokens=512, finish="length")
    assert r["completion"] == "text" and r["n_tokens"] == 512 and r["finish_reason"] == "length"
    assert r["meta"] == {"k": 4, "n_matched": 1, "near_threshold": True, "deciding_family": "F1"}


# --- metrics -------------------------------------------------------------------------------


def hand_rows() -> list[dict[str, Any]]:
    """Four examples whose metrics are worked out by hand below."""
    return [
        row(record(rid="a"), answer("DENY", "R01"), n_tokens=10),  # right
        row(  # right, after forgiving case
            record("APPROVE", "DEFAULT", (), rid="b"), answer("approve", "default"), n_tokens=20
        ),
        row(  # wrong decision, right (grounded) rule
            record("ESCALATE", "R02", ("R02",), rid="c"), answer("DENY", "R02"), n_tokens=30
        ),
        row(record(rid="d"), "<reasoning>cut off", n_tokens=512, finish="length"),  # unparsed
    ]


def value(summary: dict[str, Any], name: str) -> float:
    return summary["overall"][name]["value"]


def test_metrics_match_hand_computation():
    s = summarize(hand_rows(), resamples=200, ci=0.95, seed=0)
    assert value(s, "decision_accuracy") == 0.5
    assert value(s, "rule_accuracy") == 0.75
    assert value(s, "exact_match") == 0.5
    assert value(s, "format_valid_rate") == 0.75
    assert value(s, "grounded_citation_rate") == 1.0  # all 3 parsed answers cite a matched rule
    assert value(s, "normalization_rate") == pytest.approx(1 / 3, abs=1e-4)  # of parsed answers
    assert value(s, "truncation_rate") == 0.25
    assert value(s, "mean_completion_tokens") == pytest.approx(143.0)
    # F1: APPROVE 1 (1 TP), DENY 0.5 (1 TP, 1 FP from c, 1 FN from the unparsed d),
    # ESCALATE 0 (its one example was missed).
    assert value(s, "macro_f1") == 0.5
    overall = s["overall"]
    assert overall["n"] == 4 and overall["n_valid"] == 3
    assert overall["max_completion_tokens"] == 512
    assert overall["pred_share"] == {"APPROVE": 0.25, "DENY": 0.5, "ESCALATE": 0.0, "INVALID": 0.25}


def test_macro_f1_skips_classes_that_never_appear():
    rows = [row(record("APPROVE", "DEFAULT", ()), answer("APPROVE", "DEFAULT"))] * 5
    s = summarize(rows, resamples=50, ci=0.95, seed=0)
    assert value(s, "macro_f1") == 1.0  # not 1/3 from DENY and ESCALATE counting as 0


def random_rows(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        gold = rng.choice(CLASSES)
        rec = record(gold, "R01", ("R01", "R02"), k=rng.randint(2, 8), rid=f"r{i}")
        text = rng.choice(
            [
                answer(gold, "R01"),
                answer(rng.choice(CLASSES), "R02"),
                answer(gold.lower(), "r03"),
                "unparsed",
            ]
        )
        rows.append(row(rec, text, n_tokens=rng.randint(20, 512)))
    return rows


def test_weighted_metrics_equal_metrics_on_an_explicit_resample():
    """The bootstrap's weight trick must give exactly what resampling the rows gives."""
    rows = random_rows(60, seed=1)
    idx = np.random.default_rng(7).integers(0, len(rows), size=len(rows))
    weights = np.bincount(idx, minlength=len(rows)).astype(float)[None, :]
    weighted = rates(Columns.of(rows), weights)
    explicit = rates(Columns.of([rows[i] for i in idx]), np.ones((1, len(rows))))
    for name in weighted:
        assert weighted[name][0] == pytest.approx(explicit[name][0], nan_ok=True), name


def test_ci_width_matches_theory_for_a_coin_flip():
    rows = [
        row(record(rid=f"{i}"), answer("DENY" if i % 2 else "ESCALATE", "R01")) for i in range(400)
    ]
    m = summarize(rows, resamples=1000, ci=0.95, seed=0)["overall"]["decision_accuracy"]
    lo, hi = m["ci"]
    assert m["value"] == 0.5 and lo < 0.5 < hi
    expected = 2 * 1.96 * math.sqrt(0.25 / 400)  # about 0.098
    assert hi - lo == pytest.approx(expected, rel=0.2)


def test_all_correct_gives_a_zero_width_ci():
    rows = [row(record(rid=f"{i}"), answer("DENY", "R01")) for i in range(30)]
    m = summarize(rows, resamples=100, ci=0.95, seed=0)["overall"]["exact_match"]
    assert m == {"value": 1.0, "ci": [1.0, 1.0]}


def test_summaries_are_reproducible_and_seeded():
    rows = random_rows(80, seed=2)
    a = summarize(rows, resamples=300, ci=0.95, seed=0)
    assert a == summarize(rows, resamples=300, ci=0.95, seed=0)
    assert a != summarize(rows, resamples=300, ci=0.95, seed=1)


def test_nothing_parsed_gives_null_rates_and_valid_json():
    rows = [row(record(rid=f"{i}"), "no answer") for i in range(10)]
    s = summarize(rows, resamples=50, ci=0.95, seed=0)
    assert s["overall"]["grounded_citation_rate"] == {"value": None, "ci": [None, None]}
    assert s["overall"]["decision_accuracy"]["value"] == 0.0
    json.dumps(s, allow_nan=False)  # NaN would make metrics.json invalid JSON


def test_breakdowns_cover_every_row_in_order():
    rows = [
        row(record(k=10, rid="a"), answer("DENY", "R01")),
        row(record(k=2, rid="b"), answer("DENY", "R01")),
        row(
            record("APPROVE", "DEFAULT", (), k=3, near=True, rid="c"), answer("APPROVE", "DEFAULT")
        ),
        row(record(rule="R03", matched=("R01", "R02", "R03"), rid="d"), answer("DENY", "R03")),
        row(record(rule="R02", matched=("R01", "R02"), k=4, rid="e"), answer("DENY", "R02")),
    ]
    s = summarize(rows, resamples=20, ci=0.95, seed=0)
    assert list(s["by_k"]) == ["2", "3", "4", "10"]  # numeric order, not "10" < "2"
    assert list(s["by_n_matched"]) == ["0", "1", "2", "3+"]
    assert set(s["by_near_threshold"]) == {"true", "false"}
    assert list(s["by_deciding_family"]) == ["DEFAULT", "F1", "F9", "F10"]
    for name in ("by_k", "by_n_matched", "by_near_threshold", "by_deciding_family"):
        assert sum(g["n"] for g in s[name].values()) == len(rows)


def test_summarize_needs_rows():
    with pytest.raises(ValueError, match="no rows"):
        summarize([], resamples=10, ci=0.95, seed=0)


# --- prompts -------------------------------------------------------------------------------


def shot(rid: str, decision: str) -> dict[str, Any]:
    return record(decision, rid=rid) | {"completion": f"solved {rid}"}


def test_zero_shot_messages_are_the_training_prompt():
    rec = record()
    assert build_messages(rec, []) == as_messages(rec["prompt"])


def test_few_shot_messages_put_solved_examples_before_the_question():
    shots = [shot("s1", "DENY"), shot("s2", "APPROVE"), shot("s3", "ESCALATE")]
    msgs = build_messages(record(), shots)
    assert [m["role"] for m in msgs] == ["system", *["user", "assistant"] * 3, "user"]
    assert msgs[0] == as_messages("")[0]
    assert msgs[1]["content"] == "prompt s1" and msgs[2]["content"] == "solved s1"
    assert msgs[-1]["content"] == record()["prompt"]


def train_pool() -> list[dict[str, Any]]:
    return [shot(f"t{i}", CLASSES[i % 3]) for i in range(30)]


def test_pick_shots_takes_one_of_each_decision_reproducibly():
    picked = pick_shots(train_pool(), 3, seed=0)
    assert sorted(s["gold"]["decision"] for s in picked) == sorted(CLASSES)
    assert picked == pick_shots(train_pool(), 3, seed=0)
    assert [s["id"] for s in picked] != [s["id"] for s in pick_shots(train_pool(), 3, seed=5)]
    assert pick_shots(train_pool(), 0, seed=0) == []


def test_pick_shots_cycles_decisions_without_repeats():
    picked = pick_shots(train_pool(), 5, seed=0)
    assert len({s["id"] for s in picked}) == 5
    assert sorted(s["gold"]["decision"] for s in picked) == sorted(
        ["APPROVE", "APPROVE", "DENY", "DENY", "ESCALATE"]
    )


def test_pick_shots_needs_solved_examples():
    with pytest.raises(ValueError, match="completion"):
        pick_shots([record()], 3, seed=0)


# --- config and run ------------------------------------------------------------------------


def test_eval_config_has_the_spec_settings():
    c = load_config(ROOT / "configs" / "eval.yaml")
    assert c.temperature == 0.0  # greedy
    assert c.max_new_tokens == 512
    assert (c.resamples, c.ci) == (1000, 0.95)
    assert c.few_shot_source == "train_sft"


def test_few_shot_examples_must_come_from_training(tmp_path):
    raw = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    raw["few_shot"]["source"] = "val"
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="training split"):
        load_config(path)


def test_run_name():
    assert run_name("Qwen/Qwen2.5-1.5B-Instruct", None, 0) == "Qwen2.5-1.5B-Instruct-0shot"
    assert run_name("Qwen/Qwen2.5-1.5B-Instruct", "runs/sft-seed1/", 3) == "sft-seed1-3shot"


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory) -> Path:
    """val and train_sft from a small build of the real data config."""
    config = load_data_config(ROOT / "configs" / "data.yaml")
    config = dataclasses.replace(
        config, splits=tuple(dataclasses.replace(s, size=40) for s in config.splits)
    )
    splits = build(config, seed=1234)
    out = tmp_path_factory.mktemp("data")
    for name in ("val", "train_sft", "train_grpo"):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in splits[name]))
    return out


@pytest.fixture
def config_path(tmp_path, data_dir) -> Path:
    raw = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    raw |= {"data_dir": str(data_dir), "results_dir": str(tmp_path / "results")}
    raw["bootstrap"]["resamples"] = 100
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


class FakeModel:
    """Answers from the gold label on every other example, and records what it was sent."""

    def __init__(self, data_dir: Path, split: str = "val"):
        records = [json.loads(line) for line in (data_dir / f"{split}.jsonl").open()]
        self.gold = {r["prompt"]: r["gold"] for r in records}
        self.calls: list[tuple[list, str, str | None, EvalConfig]] = []

    def __call__(self, conversations, model, adapter, config):
        self.calls.append((conversations, model, adapter, config))
        out = []
        for i, conv in enumerate(conversations):
            gold = self.gold[conv[-1]["content"]]
            text = answer(gold["decision"], gold["rule"]) if i % 2 == 0 else "I am not sure."
            out.append(Generation(text, 40 + i, "stop"))
        return out


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open()]


def test_run_writes_rows_and_metrics(config_path, data_dir, tmp_path):
    fake = FakeModel(data_dir)
    entry = run(["--config", str(config_path), "--split", "val", "--model", "org/m"], fake)
    out = tmp_path / "results" / "m-0shot"
    rows = read_rows(out / "val.jsonl")
    assert len(rows) == 40
    assert sum(r["decision_correct"] for r in rows) == 20  # every other answer is right
    metrics = json.loads((out / "metrics.json").read_text())
    assert metrics["val"] == entry
    assert entry["overall"]["decision_accuracy"]["value"] == 0.5
    assert entry["run"]["model"] == "org/m" and entry["run"]["few_shot_ids"] == []
    assert entry["run"]["config"]["generation"]["max_new_tokens"] == 512
    convs = fake.calls[0][0]
    assert all(len(c) == 2 for c in convs)  # system + prompt


def test_run_with_few_shot_sends_solved_examples(config_path, data_dir):
    fake = FakeModel(data_dir)
    args = ["--config", str(config_path), "--split", "val", "--model", "m", "--few-shot", "3"]
    entry = run(args, fake)
    assert len(entry["run"]["few_shot_ids"]) == 3
    assert all(i.startswith("sft-") for i in entry["run"]["few_shot_ids"])
    assert all(len(c) == 8 for c in fake.calls[0][0])  # system + 3 x (user, assistant) + prompt


def test_metrics_json_keeps_earlier_splits(config_path, data_dir, tmp_path):
    base = ["--config", str(config_path), "--model", "m", "--run", "r"]
    run([*base, "--split", "val"], FakeModel(data_dir))
    run([*base, "--split", "train_grpo"], FakeModel(data_dir, "train_grpo"))
    metrics = json.loads((tmp_path / "results" / "r" / "metrics.json").read_text())
    assert set(metrics) == {"val", "train_grpo"}


def test_rescore_reproduces_the_metrics(config_path, data_dir):
    base = ["--config", str(config_path), "--split", "val", "--run", "r"]
    first = run([*base, "--model", "m"], FakeModel(data_dir))
    again = run([*base, "--rescore"], lambda *a: pytest.fail("rescore must not generate"))
    assert {k: v for k, v in again.items() if k != "run"} == {
        k: v for k, v in first.items() if k != "run"
    }
    assert again["run"]["model"] == "m" and "rescored_at" in again["run"]


def test_limit_scores_the_first_n(config_path, data_dir, tmp_path):
    run(
        ["--config", str(config_path), "--split", "val", "--model", "m", "--limit", "5"],
        FakeModel(data_dir),
    )
    assert len(read_rows(tmp_path / "results" / "m-0shot" / "val.jsonl")) == 5


def test_test_splits_need_final(tmp_path):
    # Refused before anything is read: this config's data folder doesn't even exist.
    path = tmp_path / "eval.yaml"
    path.write_text("data_dir: nowhere\n")
    with pytest.raises(SystemExit, match="--final"):
        run(["--config", str(path), "--split", "test_id", "--model", "m"], FakeModel)


def test_wrong_number_of_completions_fails(config_path):
    def short(conversations, *_):
        return [Generation("x", 1, "stop")] * (len(conversations) - 1)

    with pytest.raises(RuntimeError, match="completions for"):
        run(["--config", str(config_path), "--split", "val", "--model", "m"], short)
