"""Tests for the lenient reading of base-model answers: what counts as a readable answer,
the accuracy it gives, and that it never replaces the official (strict) score."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from eval.lenient import lenient, main, read_decision

ROOT = Path(__file__).parent.parent
FENCED = '```json\n{\n  "decision": "%s",\n  "rule": "R02"\n}\n```\n\n**Explanation:** ...'


def row(completion: str, gold: str = "DENY", ok: bool = False, decision: str | None = None):
    return {
        "id": "x",
        "completion": completion,
        "gold": {"decision": gold},
        "parsed": {"ok": ok, "decision": decision},
        "decision_correct": ok and decision == gold,
    }


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (FENCED % "DENY", ("DENY", "lenient")),  # the base model's habit: no tags
        (FENCED % " deny ", ("DENY", "lenient")),  # case and spaces forgiven, as when strict
        ('{"decision": "DENY"} so again {"decision": "DENY", "rule": "R1"}', ("DENY", "lenient")),
        ('{"decision": "DENY"} or maybe {"decision": "APPROVE"}', (None, "unreadable")),
        ('{"decision": "APPROVE|DENY|ESCALATE", "rule": "R01|...|DEFAULT"}', (None, "unreadable")),
        ('{"decision": "Denied"}', (None, "unreadable")),
        ('{"decision": 1}', (None, "unreadable")),
        ("The decision is **DENY** under R02.", (None, "unreadable")),  # prose is not read
        ('{"decision": "DENY",}', (None, "unreadable")),  # not valid JSON
    ],
)
def test_read_decision(completion, expected):
    assert read_decision(row(completion)) == expected


def test_a_strict_parse_is_used_as_is():
    r = row(
        '<answer>{"decision": "ESCALATE", "rule": "R01"}</answer>', ok=True, decision="ESCALATE"
    )
    assert read_decision(r) == ("ESCALATE", "strict")


def write_run(results: Path, run: str, split: str, rows: list[dict]) -> None:
    (results / run).mkdir(parents=True, exist_ok=True)
    (results / run / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def config(tmp_path) -> dict:
    rows = [
        row(FENCED % "DENY", gold="DENY"),  # lenient, right
        row(FENCED % "APPROVE", gold="DENY"),  # lenient, wrong
        row("no idea", gold="APPROVE"),  # unreadable
        row("<answer>...</answer>", gold="APPROVE", ok=True, decision="APPROVE"),  # strict, right
    ]
    write_run(tmp_path / "results", "base-0shot", "test_id", rows)
    return {
        "results_dir": str(tmp_path / "results"),
        "out_dir": str(tmp_path / "results" / "compare"),
        "splits": ["test_id"],
        "lenient_runs": ["base-0shot"],
        "bootstrap": {"resamples": 200, "ci": 0.95, "seed": 0},
    }


def test_accuracy_counts_and_the_strict_score_alongside(config):
    s = lenient(config)["base-0shot"]["test_id"]
    assert s["n"] == 4
    assert s["strict_accuracy"] == 0.25  # the official score, unchanged
    assert s["lenient_accuracy"]["value"] == 0.5
    lo, hi = s["lenient_accuracy"]["ci"]
    assert 0 <= lo <= 0.5 <= hi <= 1
    assert s["read"] == {"strict": 1, "lenient": 2, "unreadable": 1}


def test_same_seed_same_interval(config):
    assert lenient(config) == lenient(config)


def test_missing_split_stops(config):
    with pytest.raises(SystemExit, match="test_ood_combo"):
        lenient(config, ["test_ood_combo"])


def test_main_writes_json_and_a_labeled_table(config, tmp_path, capsys):
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    main(["--config", str(path)])
    out = Path(config["out_dir"])
    assert json.loads((out / "lenient.json").read_text())["base-0shot"]["test_id"]["n"] == 4
    table = (out / "LENIENT.md").read_text()
    assert "Not an official score" in table
    assert table == capsys.readouterr().out


def test_val_reading_goes_to_its_own_files(config, tmp_path):
    write_run(Path(config["results_dir"]), "base-0shot", "val", [row(FENCED % "DENY")])
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    main(["--config", str(path), "--splits", "val"])
    assert (Path(config["out_dir"]) / "lenient_val.json").exists()
    assert not (Path(config["out_dir"]) / "lenient.json").exists()


def test_project_config_reads_only_base_runs_and_tests_h1_against_3shot():
    cfg = yaml.safe_load((ROOT / "configs" / "compare.yaml").read_text())
    base_runs = {r for c in cfg["conditions"].values() if not c.get("trained") for r in c["runs"]}
    assert set(cfg["lenient_runs"]) <= base_runs
    assert ["B3", "B1"] in cfg["head_to_head"]
