"""Tests for split construction: definitions, balance, leakage and reproducibility.

The builder runs on a small version of the real config (every split shrunk to SIZE), so
these tests exercise the same code path as `make data` in about a second.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
import yaml

from precedence.dsl.schema import Family, Policy, Rule, Transaction
from precedence.engine.evaluate import evaluate
from precedence.splits.build import (
    SPLITS,
    Config,
    build,
    check,
    load_config,
    main,
    plan_cells,
    to_jsonl,
)

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data.yaml"
SIZE = 60
PAIRS = {
    frozenset({"F2_category_block", "F9_trusted_override"}),
    frozenset({"F3_velocity", "F6_new_device"}),
    frozenset({"F5_new_account", "F10_cumulative"}),
}
F8 = "F8_night_window"
F9 = "F9_trusted_override"

Splits = dict[str, list[dict[str, Any]]]


def small(config: Config, size: int = SIZE) -> Config:
    return dataclasses.replace(
        config, splits=tuple(dataclasses.replace(s, size=size) for s in config.splits)
    )


@pytest.fixture(scope="module")
def config() -> Config:
    return small(load_config(CONFIG_PATH))


@pytest.fixture(scope="module")
def splits(config: Config) -> Splits:
    return build(config, seed=1234)


def families(record: dict[str, Any]) -> set[str]:
    return {r["family"] for r in record["policy"]}


def matched_families(record: dict[str, Any]) -> set[str]:
    return {r["family"] for r in record["policy"] if r["id"] in record["gold"]["matched"]}


# --------------------------------------------------------------------------------------
# The real config matches the spec (changing it needs sign-off: CLAUDE.md)
# --------------------------------------------------------------------------------------


def test_config_matches_the_spec() -> None:
    config = load_config(CONFIG_PATH)
    sizes = {s.name: s.size for s in config.splits}
    assert sizes == {
        "train_sft": 20_000,
        "train_grpo": 8_000,
        "val": 500,
        "test_id": 1_000,
        "test_ood_combo": 1_000,
        "test_ood_family": 1_000,
        "test_ood_length": 1_000,
    }
    assert {frozenset(f.value for f in p) for p in config.pairs} == PAIRS
    assert config.held_out_family is Family.F8_NIGHT_WINDOW
    assert (config.k, config.k_length) == ((2, 8), (9, 12))
    assert dict(config.decisions) == {"APPROVE": 0.35, "DENY": 0.35, "ESCALATE": 0.30}
    assert (config.default, config.min_conflict, config.near_threshold) == (0.15, 0.30, 0.50)


def _broken_config(tmp_path: Path, edit: Any) -> Path:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    edit(raw)
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda r: r["targets"]["decisions"].update(DENY=0.5), "add up to 1"),
        (lambda r: r["splits"].pop("val"), "splits must be"),
        (lambda r: r["policy"]["family_weights"].pop("F1_threshold"), "every family"),
        (lambda r: r["policy"].update(f9_outranks=0.7), "n/\\(n\\+1\\)"),
        (lambda r: r["held_out"].update(family="F2_category_block"), "overlap"),
    ],
)
def test_config_validation(tmp_path: Path, edit: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        load_config(_broken_config(tmp_path, edit))


# --------------------------------------------------------------------------------------
# Split definitions: each test changes exactly one thing
# --------------------------------------------------------------------------------------


def test_every_split_is_built_at_its_size(splits: Splits) -> None:
    assert tuple(splits) == SPLITS
    assert all(len(records) == SIZE for records in splits.values())


@pytest.mark.parametrize("name", ["train_sft", "train_grpo", "val", "test_id"])
def test_in_distribution_splits_hold_nothing_out(splits: Splits, name: str) -> None:
    for record in splits[name]:
        present = families(record)
        assert F8 not in present
        assert not any(pair <= present for pair in PAIRS)
        assert 2 <= record["meta"]["k"] <= 8


def test_combo_has_exactly_one_held_out_pair(splits: Splits) -> None:
    for record in splits["test_ood_combo"]:
        present = families(record)
        assert sum(pair <= present for pair in PAIRS) == 1
        assert F8 not in present
        assert 2 <= record["meta"]["k"] <= 8


def test_family_test_has_f8_and_no_pair(splits: Splits) -> None:
    for record in splits["test_ood_family"]:
        present = families(record)
        assert F8 in present
        assert not any(pair <= present for pair in PAIRS)
        assert 2 <= record["meta"]["k"] <= 8


def test_length_test_only_changes_the_length(splits: Splits) -> None:
    for record in splits["test_ood_length"]:
        present = families(record)
        assert F8 not in present
        assert not any(pair <= present for pair in PAIRS)
        assert 9 <= record["meta"]["k"] <= 12


def test_at_most_three_rules_per_family_and_no_identical_rules(splits: Splits) -> None:
    for records in splits.values():
        for record in records:
            assert max(Counter(r["family"] for r in record["policy"]).values()) <= 3
            conditions = [json.dumps(r["when"]) for r in record["policy"]]
            assert len(set(conditions)) == len(conditions)


def test_held_out_rules_match_in_at_least_half(splits: Splits, config: Config) -> None:
    combo = splits["test_ood_combo"]
    both = sum(any(pair <= matched_families(r) for pair in PAIRS) for r in combo)
    assert both / len(combo) >= config.focus_matched
    family = splits["test_ood_family"]
    assert sum(F8 in matched_families(r) for r in family) / len(family) >= config.focus_matched


# --------------------------------------------------------------------------------------
# Balance
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SPLITS)
def test_label_mix_is_exact(splits: Splits, name: str) -> None:
    records = splits[name]
    decisions = Counter(r["gold"]["decision"] for r in records)
    default = sum(r["gold"]["rule"] == "DEFAULT" for r in records)
    # SIZE 60: 35% / 35% / 30% and 15% DEFAULT, exactly.
    assert decisions == {"APPROVE": 21, "DENY": 21, "ESCALATE": 18}
    assert default == 9


@pytest.mark.parametrize("name", SPLITS)
def test_conflict_and_near_threshold_shares(splits: Splits, name: str) -> None:
    records = splits[name]
    assert sum(r["meta"]["n_matched"] >= 2 for r in records) / len(records) >= 0.30
    assert sum(r["meta"]["near_threshold"] for r in records) == len(records) // 2


def test_f9_does_not_always_win_when_it_matches(splits: Splits) -> None:
    lost = won = 0
    for record in splits["train_sft"] + splits["train_grpo"]:
        if F9 in matched_families(record):
            winner = next(r for r in record["policy"] if r["id"] == record["gold"]["rule"])
            won += winner["family"] == F9
            lost += winner["family"] != F9
    assert lost >= 0.2 * (won + lost)


def test_plan_has_exact_shares(config: Config) -> None:
    cells = plan_cells(1_000, config, "combo", random.Random(0))
    assert Counter(c.decision for c in cells) == {
        "DEFAULT": 150,
        "APPROVE": 200,
        "DENY": 350,
        "ESCALATE": 300,
    }
    assert sum(c.conflict for c in cells) == 300
    assert sum(c.near for c in cells) == 500
    assert sum(c.focus for c in cells) == 500
    assert sum(c.f9_loses for c in cells) == round(200 * 0.25 / 0.75)
    assert not any(c.decision == "DEFAULT" and (c.conflict or c.focus) for c in cells)
    assert all(c.decision in ("DENY", "ESCALATE") for c in cells if c.f9_loses)


# --------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------


def test_records_follow_the_spec_format(splits: Splits) -> None:
    for name, records in splits.items():
        for i, record in enumerate(records):
            expected = {"id", "split", "policy", "transaction", "prompt", "gold", "meta"}
            if name == "train_sft":
                expected.add("completion")
            assert set(record) == expected
            assert record["split"] == name
            assert record["id"].endswith(f"-{i:06d}")
            assert set(record["meta"]) == {
                "k",
                "n_matched",
                "families",
                "near_threshold",
                "n_distractors",
            }
            assert record["meta"]["k"] == len(record["policy"])
            assert record["meta"]["n_matched"] == len(record["gold"]["matched"])


def test_gold_labels_survive_json_and_match_the_engine(splits: Splits) -> None:
    for records in splits.values():
        for record in json.loads("[" + to_jsonl(records).decode().replace("\n", ",")[:-1] + "]"):
            policy = Policy(rules=tuple(Rule(**r) for r in record["policy"]))
            result = evaluate(policy, Transaction(**record["transaction"]))
            assert record["gold"] == {
                "decision": result.decision.value,
                "rule": result.rule_id,
                "matched": list(result.matched_ids),
            }


def test_prompt_shows_every_rule_and_field(splits: Splits) -> None:
    for record in splits["test_id"]:
        for rule in record["policy"]:
            assert (
                f"[{rule['id']} | priority {rule['priority']}] {rule['text']}" in record["prompt"]
            )
        for field in record["transaction"]:
            assert f"\n{field}: " in record["prompt"]


def test_sft_completion_ends_with_the_gold_answer(splits: Splits) -> None:
    for record in splits["train_sft"]:
        gold = record["gold"]
        answer = json.dumps({"decision": gold["decision"], "rule": gold["rule"]})
        assert record["completion"].endswith(f"<answer>{answer}</answer>")


# --------------------------------------------------------------------------------------
# Leakage checks and reproducibility
# --------------------------------------------------------------------------------------


def test_no_duplicates_anywhere(splits: Splits, config: Config) -> None:
    check(splits, config)  # raises on duplicates, leaks or wrong labels


def test_check_catches_a_leaked_held_out_family(splits: Splits, config: Config) -> None:
    tampered = copy.deepcopy(splits)
    f8_rule = next(r for r in splits["test_ood_family"][0]["policy"] if r["family"] == F8)
    tampered["train_sft"][0]["policy"].append(f8_rule | {"id": "R99", "priority": 99})
    with pytest.raises(ValueError, match="leaked"):
        check(tampered, config)


def test_check_catches_a_wrong_label(splits: Splits, config: Config) -> None:
    tampered = copy.deepcopy(splits)
    gold = tampered["val"][0]["gold"]
    gold["decision"] = "DENY" if gold["decision"] != "DENY" else "ESCALATE"
    with pytest.raises(ValueError, match="gold label"):
        check(tampered, config)


def test_check_catches_a_duplicate_across_splits(splits: Splits, config: Config) -> None:
    tampered = copy.deepcopy(splits)
    copied = copy.deepcopy(tampered["train_sft"][0])
    tampered["test_id"][0] = copied | {"id": "id-000000", "split": "test_id"}
    with pytest.raises(ValueError, match="duplicates"):
        check(tampered, config)


def test_same_seed_gives_identical_bytes(config: Config, splits: Splits) -> None:
    again = build(config, seed=1234)
    for name in SPLITS:
        assert to_jsonl(again[name]) == to_jsonl(splits[name])


def test_different_seed_gives_different_data(config: Config, splits: Splits) -> None:
    other = build(config, seed=4321)
    assert to_jsonl(other["train_sft"]) != to_jsonl(splits["train_sft"])


def test_command_line_writes_files_card_and_checksums(tmp_path: Path) -> None:
    raw = yaml.safe_load(CONFIG_PATH.read_text())
    for split in raw["splits"].values():
        split["size"] = 20
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    out = tmp_path / "data"
    main(["--config", str(config_path), "--seed", "7", "--out", str(out)])

    card = (out / "DATASET_CARD.md").read_text()
    assert "make data SEED=7" in card
    for name in SPLITS:
        blob = (out / f"{name}.jsonl").read_bytes()
        assert len(blob.splitlines()) == 20
        assert hashlib.sha256(blob).hexdigest() in card
