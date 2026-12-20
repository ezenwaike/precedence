"""Tests for the figures: each one is drawn, and its CSV holds exactly the plotted numbers."""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pytest
import yaml

from eval import compare, plots

SPLITS = ["test_id", "test_ood_combo", "test_ood_family", "test_ood_length"]
RUNS = {"B0": ["base"], "B2": ["sft-seed1"], "B3": ["grpo-seed1", "grpo-seed2"]}


def write_split(folder: Path, split: str, rng: random.Random) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(60):
        k = rng.randint(9, 12) if split == "test_ood_length" else rng.randint(2, 8)
        rows.append(
            {"id": f"{split}-{i}", "decision_correct": rng.random() < 0.6, "meta": {"k": k}}
        )
    (folder / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def config(tmp_path) -> dict:
    rng = random.Random(0)
    results, runs_dir = tmp_path / "results", tmp_path / "runs"
    for cond, runs in RUNS.items():
        for run in runs:
            trained = cond != "B0"
            folder = results / run / ("checkpoint-100" if trained else "")
            if trained:
                (results / run).mkdir(parents=True, exist_ok=True)
                ckpts = [
                    {
                        "checkpoint": f"checkpoint-{s}",
                        "step": s,
                        "decision_accuracy": {"value": 0.5 + s / 1000},
                    }
                    for s in (50, 100)
                ]
                selection = {"chosen": {"checkpoint": "checkpoint-100"}, "checkpoints": ckpts}
                (results / run / "selection.json").write_text(json.dumps(selection))
            for s in SPLITS:
                write_split(folder, s, rng)
    for run in RUNS["B3"]:
        history = [
            {
                "step": step,
                **{f"rewards/{k}/mean": 0.5 for _, k in plots.REWARDS},
                "completions/mean_length": 200.0,
                **{f"monitor/pred_share/{d}": 0.25 for d in plots.DECISIONS},
            }
            for step in (5, 10, 15)
        ]
        history.append({"step": 15, "eval_loss": 1.0})  # eval entries lack the train keys
        (runs_dir / run).mkdir(parents=True)
        (runs_dir / run / "log_history.json").write_text(json.dumps(history))
    cfg = yaml.safe_load((Path(__file__).parent.parent / "configs" / "compare.yaml").read_text())
    cfg.update(
        results_dir=str(results),
        out_dir=str(tmp_path / "compare"),
        runs_dir=str(runs_dir),
        figures_dir=str(tmp_path / "figures"),
        conditions={
            "B0": {"runs": RUNS["B0"]},
            "B2": {"runs": RUNS["B2"], "trained": True},
            "B3": {"runs": RUNS["B3"], "trained": True},
        },
        head_to_head=[["B3", "B2"]],
    )
    cfg["bootstrap"]["resamples"] = 50
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(cfg))
    compare.main(["--config", str(path)])
    return cfg | {"_path": str(path)}


def read_csv(path: Path) -> list[list[str]]:
    with path.open() as f:
        return list(csv.reader(f))


def test_all_four_figures_with_their_tables(config):
    made = plots.main(["--config", config["_path"]])
    names = [p.stem for p in made]
    assert names == [
        "fig1_headline",
        "fig2_length_scaling",
        "fig3_training_dynamics",
        "fig4_hacking_monitor",
    ]
    for p in made:
        assert p.stat().st_size > 10_000  # a real image
        assert p.with_suffix(".csv").exists()


def test_headline_table_matches_the_summary(config):
    plots.main(["--config", config["_path"]])
    out = Path(config["figures_dir"])
    summary = json.loads((Path(config["out_dir"]) / "summary.json").read_text())
    rows = read_csv(out / "fig1_headline.csv")[1:]
    assert len(rows) == 3 * len(SPLITS)  # every condition on every split
    b3_id = next(r for r in rows if r[0] == "B3" and r[2] == "test_id")
    assert b3_id[1] == "GRPO"  # the label from the config
    assert float(b3_id[3]) == summary["accuracy"]["B3"]["test_id"]["pooled"]["value"]


def test_length_table_covers_every_rule_count(config):
    plots.main(["--config", config["_path"]])
    rows = read_csv(Path(config["figures_dir"]) / "fig2_length_scaling.csv")[1:]
    ks = sorted({int(r[2]) for r in rows if r[0] == "B0"})
    assert ks == list(range(2, 13))
    assert sum(int(r[4]) for r in rows if r[0] == "B0") == 120  # test-ID + OOD-length items


def test_training_figures_are_skipped_without_logs(config, capsys):
    for run in RUNS["B3"]:
        (Path(config["runs_dir"]) / run / "log_history.json").unlink()
    made = plots.main(["--config", config["_path"]])
    assert [p.stem for p in made] == ["fig1_headline", "fig2_length_scaling"]
    assert "skipped dynamics" in capsys.readouterr().out
