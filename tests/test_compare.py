"""Tests for the final comparison: accuracies, OOD gaps, paired tests and the k slope.

Every test builds small synthetic results in a temporary folder; no real test split is read.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from eval.compare import compare, main, markdown, mcnemar_exact, slope

SPLITS = ["test_id", "test_ood_combo", "test_ood_family", "test_ood_length"]


def write(folder: Path, split: str, correct: list[int], ks: list[int] | None = None) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ks = ks or [3] * len(correct)
    rows = [
        {"id": f"{split}-{i:04d}", "decision_correct": bool(c), "meta": {"k": k}}
        for i, (c, k) in enumerate(zip(correct, ks, strict=True))
    ]
    (folder / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def config(tmp_path: Path, conditions: dict, pairs: list) -> dict:
    return {
        "results_dir": str(tmp_path),
        "out_dir": str(tmp_path / "compare"),
        "splits": SPLITS,
        "id_split": "test_id",
        "length_splits": ["test_id", "test_ood_length"],
        "conditions": conditions,
        "head_to_head": pairs,
        "bootstrap": {"resamples": 300, "ci": 0.95, "seed": 0},
    }


def trained(tmp_path: Path, run: str, checkpoint: str, by_split: dict[str, list[int]]) -> None:
    (tmp_path / run).mkdir(parents=True, exist_ok=True)
    (tmp_path / run / "selection.json").write_text(
        json.dumps({"chosen": {"checkpoint": checkpoint}})
    )
    for s, c in by_split.items():
        ks = [2] * (len(c) // 2) + [10] * (len(c) - len(c) // 2)
        write(tmp_path / run / checkpoint, s, c, ks)


def setup(tmp_path: Path) -> dict:
    """Base: 50% everywhere. SFT: 90% ID, 50% OOD. GRPO: 90% ID, 80% OOD. 10 items/split."""
    base = {s: [1, 0] * 5 for s in SPLITS}
    sft = {"test_id": [1] * 9 + [0], **{s: [1, 0] * 5 for s in SPLITS[1:]}}
    grpo = {"test_id": [1] * 9 + [0], **{s: [1] * 8 + [0] * 2 for s in SPLITS[1:]}}
    for s, c in base.items():
        write(tmp_path / "base-0shot", s, c, [2] * 5 + [10] * 5)
    trained(tmp_path, "sft-seed1", "checkpoint-100", sft)
    trained(tmp_path, "grpo-seed1", "checkpoint-300", grpo)
    trained(tmp_path, "grpo-seed2", "checkpoint-200", grpo)
    conditions = {
        "B0": {"runs": ["base-0shot"]},
        "B2": {"runs": ["sft-seed1"], "trained": True},
        "B3": {"runs": ["grpo-seed1", "grpo-seed2"], "trained": True},
    }
    return config(tmp_path, conditions, [["B3", "B2"], ["B3", "B0"]])


def test_accuracy_gap_and_head_to_head(tmp_path):
    s = compare(setup(tmp_path))
    assert s["runs"]["B3"][0].endswith("grpo-seed1/checkpoint-300")  # the val-chosen checkpoint
    assert s["accuracy"]["B3"]["test_id"]["mean"] == 0.9
    assert s["accuracy"]["B3"]["test_id"]["sd"] == 0.0  # two identical seeds
    assert s["accuracy"]["B0"]["test_ood_combo"]["sd"] is None  # one run: no spread
    assert s["ood_gap"]["B2"]["test_ood_combo"]["value"] == pytest.approx(0.4)
    assert s["ood_gap"]["B3"]["test_ood_combo"]["value"] == pytest.approx(0.1)
    h2 = s["head_to_head"][0]
    assert (h2["first"], h2["second"]) == ("B3", "B2")
    assert h2["splits"]["test_id"]["accuracy_difference"]["value"] == 0.0
    assert h2["splits"]["test_ood_combo"]["accuracy_difference"]["value"] == pytest.approx(0.3)
    assert h2["gap_reduction"]["test_ood_combo"]["value"] == pytest.approx(0.3)  # 0.4 - 0.1
    assert len(h2["splits"]["test_id"]["mcnemar"]) == 2  # the 1 SFT run vs each GRPO seed
    assert len(s["head_to_head"][1]["splits"]["test_id"]["mcnemar"]) == 2  # 1 base run x 2 seeds


def test_cis_contain_the_value_and_are_reproducible(tmp_path):
    cfg = setup(tmp_path)
    a, b = compare(cfg), compare(cfg)
    assert a == b
    m = a["head_to_head"][0]["gap_reduction"]["test_ood_combo"]
    assert m["ci"][0] <= m["value"] <= m["ci"][1]


def test_mcnemar_exact_matches_hand_calculation():
    a = np.array([1] * 3 + [0] * 7 + [1] * 5)
    b = np.array([0] * 3 + [1] * 7 + [1] * 5)  # 3 only-a, 7 only-b, 5 both right
    m = mcnemar_exact(a, b)
    assert (m["only_first_right"], m["only_second_right"]) == (3, 7)
    assert m["p_value"] == pytest.approx(352 / 1024)  # 2 * (1 + 10 + 45 + 120) / 2^10
    assert mcnemar_exact(np.ones(5), np.ones(5))["p_value"] == 1.0  # no disagreements
    assert mcnemar_exact(np.ones(10), np.zeros(10))["p_value"] == pytest.approx(2 / 1024)


def test_slope_of_accuracy_against_rule_count():
    k = np.array([2, 2, 4, 4])
    assert slope(k, np.array([1.0, 1.0, 0.0, 0.0])) == pytest.approx(-0.5)
    assert slope(k, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.0)


def test_items_must_match_across_conditions(tmp_path):
    cfg = setup(tmp_path)
    write(tmp_path / "base-0shot", "test_id", [1, 0, 1])  # a --limit run, say
    with pytest.raises(SystemExit, match="different items"):
        compare(cfg)


def test_trained_runs_need_a_selection(tmp_path):
    cfg = setup(tmp_path)
    (tmp_path / "sft-seed1" / "selection.json").unlink()
    with pytest.raises(SystemExit, match="make select"):
        compare(cfg)


def test_main_writes_summary_and_table(tmp_path):
    import yaml

    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(setup(tmp_path)))
    summary = main(["--config", str(path)])
    out = tmp_path / "compare"
    assert json.loads((out / "summary.json").read_text()) == summary
    table = (out / "RESULTS.md").read_text()
    assert table == markdown(summary)
    assert "| B3 | 0.900 ± 0.000" in table and "## B3 vs B2" in table


def test_shipped_config_names_every_condition():
    import yaml

    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / "compare.yaml").read_text())
    assert list(cfg["conditions"]) == ["B0", "B1", "B2", "B3"]
    assert cfg["splits"] == SPLITS and cfg["bootstrap"]["resamples"] == 1000
    assert ["B3", "B2"] in cfg["head_to_head"]
