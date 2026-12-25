"""Tests for the failure analysis: each first-pass category on a hand-built case checked by
the real engine, deterministic sampling of OOD errors, and the hand-check gate on the table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from eval.failures import (
    CATEGORIES,
    checked_labels,
    failure_table,
    first_pass,
    main,
    reasoning_decision,
    sample,
)
from precedence.engine.evaluate import evaluate
from tests.helpers import cond, policy, rule, txn

ROOT = Path(__file__).parent.parent

R_SMALL = rule("R01", 3, "APPROVE", cond("amount_usd", "lt", 500))
R_BIG = rule("R02", 9, "DENY", cond("amount_usd", "gt", 900))
R_TWO = rule("R03", 5, "ESCALATE", cond("device_new", "eq", True), cond("amount_usd", "gt", 100))
R_SUM = rule(
    "R04", 7, "ESCALATE", cond("amount_usd + amount_24h_usd", "gt", 9000), family="F10_cumulative"
)
R_TIER = rule("R05", 2, "ESCALATE", cond("customer_tier", "eq", "premium"))


def record(p, t, split="test_ood_combo", rid="x-1"):
    result = evaluate(p, t)
    return {
        "id": rid,
        "split": split,
        "policy": [r.model_dump(mode="json") for r in p.rules],
        "transaction": t.model_dump(mode="json"),
        "gold": {
            "decision": result.decision.value,
            "rule": result.rule_id,
            "matched": list(result.matched_ids),
        },
    }


def answer(decision, rule_id, reasoning="", rid="x-1", ok=True):
    text = f"<reasoning>{reasoning}</reasoning><answer>...</answer>"
    return {
        "id": rid,
        "parsed": {"ok": ok, "decision": decision, "rule": rule_id, "error": None},
        "decision_correct": False,
        "completion": text,
    }


def test_format():
    rec = record(policy(R_SMALL), txn(amount_usd=100))
    assert first_pass(rec, answer(None, None, ok=False))[0] == "Format"


def test_answer_that_contradicts_its_own_rule_is_a_mismatch():
    rec = record(policy(R_SMALL, R_BIG), txn(amount_usd=1000))  # R02 decides: DENY
    assert first_pass(rec, answer("APPROVE", "R02"))[0] == "Reasoning-answer mismatch"
    assert first_pass(rec, answer("DENY", "DEFAULT"))[0] == "Reasoning-answer mismatch"


def test_matched_but_outranked_is_a_priority_error():
    p = policy(R_TWO, R_BIG)  # both match a new-device $1000 txn; R02 (9) beats R03 (5)
    rec = record(p, txn(amount_usd=1000, device_new=True))
    label, reason = first_pass(rec, answer("ESCALATE", "R03"))
    assert label == "Priority error"
    assert "R02" in reason and "9" in reason


def test_unmatched_rule_near_its_threshold_is_a_boundary_error():
    rec = record(policy(R_BIG), txn(amount_usd=899.99))  # "over 900" is false by a cent
    assert first_pass(rec, answer("DENY", "R02"))[0] == "Boundary error"


def test_unmatched_sum_rule_is_an_arithmetic_error():
    rec = record(policy(R_SUM), txn(amount_usd=1000, amount_24h_usd=2000))  # 3000, not > 9000
    assert first_pass(rec, answer("ESCALATE", "R04"))[0] == "Arithmetic error"


def test_one_false_condition_of_two_is_a_missed_condition():
    rec = record(policy(R_TWO), txn(amount_usd=5000, device_new=False))
    assert first_pass(rec, answer("ESCALATE", "R03"))[0] == "Missed condition"


def test_a_single_clearly_false_condition_suggests_a_hallucinated_fact():
    rec = record(policy(R_TIER), txn(customer_tier="standard"))
    assert first_pass(rec, answer("ESCALATE", "R05"))[0] == "Hallucinated fact"


def test_default_cited_while_a_rule_matched():
    near = record(policy(R_BIG), txn(amount_usd=905))
    assert first_pass(near, answer("APPROVE", "DEFAULT"))[0] == "Boundary error"
    far = record(policy(R_TIER), txn(customer_tier="premium"))
    assert first_pass(far, answer("APPROVE", "DEFAULT"))[0] == "Other"


def test_reasoning_that_ends_on_another_decision_is_noted():
    rec = record(policy(R_SMALL, R_BIG), txn(amount_usd=1000))
    _, reason = first_pass(rec, answer("APPROVE", "R01", reasoning="R02 matches, so it is denied."))
    assert "last decision word is DENY" in reason


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("so we approve it <answer>DENY</answer>", "APPROVE"),
        ("R01 says ESCALATE but R02 says Denied", "DENY"),
        ("no decision words here", None),
    ],
)
def test_reasoning_decision(text, expected):
    assert reasoning_decision(text) == expected


# --- sampling and the table ----------------------------------------------------------------


@pytest.fixture
def config(tmp_path) -> dict:
    data, results = tmp_path / "data", tmp_path / "results"
    data.mkdir()
    rows_by_split = {}
    for split in ("test_id", "test_ood_combo"):
        recs, rows = [], []
        for i in range(30):
            rec = record(policy(R_SMALL, R_BIG), txn(amount_usd=1000), split, f"{split}-{i}")
            recs.append(rec)
            row = answer("APPROVE", "R01", rid=rec["id"])  # wrong: R01 doesn't match
            row["decision_correct"] = i % 3 == 0  # every third one is right
            rows.append(row)
        (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
        rows_by_split[split] = rows
    for folder in ("base-0shot", "grpo-seed1/checkpoint-50"):
        (results / folder).mkdir(parents=True)
        for split, rows in rows_by_split.items():
            (results / folder / f"{split}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
    (results / "grpo-seed1" / "selection.json").write_text(
        json.dumps({"chosen": {"checkpoint": "checkpoint-50"}})
    )
    return {
        "results_dir": str(results),
        "splits": ["test_id", "test_ood_combo"],
        "id_split": "test_id",
        "conditions": {
            "B0": {"runs": ["base-0shot"]},
            "B3": {"runs": ["grpo-seed1"], "trained": True},
        },
        "failures": {
            "data_dir": str(data),
            "out_dir": str(tmp_path / "failures"),
            "per_condition": 15,
            "seed": 0,
        },
    }


def test_sample_takes_only_ood_errors_from_the_chosen_checkpoint(config):
    items = sample(config)
    assert [sum(it["condition"] == c for it in items) for c in ("B0", "B3")] == [15, 15]
    assert {it["split"] for it in items} == {"test_ood_combo"}  # never the ID split
    assert all(int(it["id"].split("-")[-1]) % 3 != 0 for it in items)  # only wrong answers
    assert {it["run"] for it in items if it["condition"] == "B3"} == {"grpo-seed1/checkpoint-50"}
    assert len({(it["condition"], it["id"]) for it in items}) == 30  # no repeats
    assert [it["n"] for it in items] == list(range(1, 31))


def test_sample_is_deterministic_and_takes_all_when_there_are_few(config):
    assert [it["id"] for it in sample(config)] == [it["id"] for it in sample(config)]
    config["failures"]["per_condition"] = 500
    assert sum(it["condition"] == "B0" for it in sample(config)) == 20  # all 20 errors


def test_review_files_and_refusing_to_overwrite_hand_labels(config, tmp_path):
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    main(["--config", str(path)])
    out = Path(config["failures"]["out_dir"])
    with (out / "review.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30 and all(r["label"] == "" for r in rows)
    assert "## 30. B3" in (out / "review.md").read_text()
    with pytest.raises(SystemExit, match="--force"):
        main(["--config", str(path)])
    main(["--config", str(path), "--force"])


def write_labels(path: Path, labels: list[str]) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "condition", "auto_label", "label"])
        w.writeheader()
        for i, label in enumerate(labels, 1):
            cond_name = "B3" if i > 2 else "B2"
            w.writerow(
                {"n": i, "condition": cond_name, "auto_label": "Priority error", "label": label}
            )


def test_table_needs_every_label_checked(tmp_path):
    path = tmp_path / "review.csv"
    write_labels(path, ["ok", "", "boundary error"])
    with pytest.raises(SystemExit, match="1 of 3 labels not checked yet: rows 2"):
        checked_labels(path)
    write_labels(path, ["ok", "Misread", "ok"])
    with pytest.raises(SystemExit, match="unknown labels: 2"):
        checked_labels(path)


def test_table_counts_final_labels_and_hand_changes(tmp_path):
    path = tmp_path / "review.csv"
    write_labels(path, ["ok", "Format", "boundary error", "OK"])
    t = failure_table(checked_labels(path))
    assert t["counts"]["B2"]["Priority error"] == 1 and t["counts"]["B2"]["Format"] == 1
    assert t["counts"]["B3"]["Boundary error"] == 1 and t["counts"]["B3"]["Priority error"] == 1
    assert t["sampled"] == {"B2": 2, "B3": 2}
    assert t["changed_by_hand"] == 2
    assert list(t["counts"]["B2"]) == list(CATEGORIES)


def test_project_config_samples_50_per_condition():
    cfg = yaml.safe_load((ROOT / "configs" / "compare.yaml").read_text())
    assert cfg["failures"]["per_condition"] == 50
