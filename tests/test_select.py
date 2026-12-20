"""Tests for checkpoint selection: val only, the tie rules, and skipping scored checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from eval.select_checkpoint import checkpoints, choose, main

ROOT = Path(__file__).parent.parent


def metric(value: float) -> dict:
    return {"value": value, "ci": [value - 0.05, value + 0.05]}


def make_run(tmp_path: Path, steps: list[int], final: bool, last_step: int | None) -> Path:
    run = tmp_path / "runs" / "grpo-seed1"
    for s in steps:
        (run / f"checkpoint-{s}").mkdir(parents=True)
    if final:
        (run / "final").mkdir(parents=True)
    run.mkdir(parents=True, exist_ok=True)
    (run / "run.json").write_text(json.dumps({"config": {"model": "org/base"}}))
    if last_step is not None:
        (run / "log_history.json").write_text(json.dumps([{"step": 5}, {"step": last_step}]))
    return run


def test_checkpoints_in_step_order_and_final_only_when_newer(tmp_path):
    run = make_run(tmp_path, [100, 50, 400], final=True, last_step=400)
    assert [p.name for _, p in checkpoints(run)] == [
        "checkpoint-50",
        "checkpoint-100",
        "checkpoint-400",
    ]
    run2 = make_run(tmp_path / "b", [100, 200], final=True, last_step=225)  # e.g. SFT
    assert [(s, p.name) for s, p in checkpoints(run2)][-1] == (225, "final")


def test_no_checkpoints_is_an_error(tmp_path):
    run = make_run(tmp_path, [], final=False, last_step=None)
    with pytest.raises(SystemExit, match="no checkpoints"):
        checkpoints(run)


def row(step: int, acc: float, exact: float) -> dict:
    return {
        "checkpoint": f"checkpoint-{step}",
        "step": step,
        "decision_accuracy": metric(acc),
        "exact_match": metric(exact),
    }


def test_choose_highest_accuracy_then_exact_match_then_earliest():
    assert choose([row(50, 0.6, 0.5), row(100, 0.7, 0.4), row(150, 0.65, 0.6)])["step"] == 100
    assert choose([row(50, 0.7, 0.4), row(100, 0.7, 0.5)])["step"] == 100
    assert choose([row(50, 0.7, 0.5), row(100, 0.7, 0.5)])["step"] == 50


def config_file(tmp_path: Path) -> Path:
    raw = yaml.safe_load((ROOT / "configs" / "eval.yaml").read_text())
    raw["results_dir"] = str(tmp_path / "results")
    path = tmp_path / "eval.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


class FakeEval:
    """Stands in for the eval script: records each command and writes val metrics."""

    def __init__(self, results: Path, accuracy: dict[str, float]):
        self.results, self.accuracy, self.commands = results, accuracy, []

    def __call__(self, cmd: list[str]) -> None:
        self.commands.append(cmd)
        run = cmd[cmd.index("--run") + 1]
        acc = self.accuracy[run.split("/")[-1]]
        overall = {
            "n": 500,
            "decision_accuracy": metric(acc),
            "exact_match": metric(acc - 0.1),
            "format_valid_rate": metric(0.99),
        }
        out = self.results / run
        out.mkdir(parents=True, exist_ok=True)
        (out / "metrics.json").write_text(json.dumps({"val": {"overall": overall}}))


def test_main_scores_every_checkpoint_on_val_and_picks_the_best(tmp_path, capsys):
    run = make_run(tmp_path, [50, 100, 150], final=False, last_step=150)
    cfg = config_file(tmp_path)
    fake = FakeEval(
        tmp_path / "results", {"checkpoint-50": 0.6, "checkpoint-100": 0.72, "checkpoint-150": 0.7}
    )
    selection = main(["--run-dir", str(run), "--config", str(cfg)], runner=fake)
    assert selection["chosen"]["checkpoint"] == "checkpoint-100"
    for cmd in fake.commands:
        assert cmd[cmd.index("--split") + 1] == "val"  # never a test split
        assert cmd[cmd.index("--model") + 1] == "org/base"
    saved = json.loads((tmp_path / "results" / "grpo-seed1" / "selection.json").read_text())
    assert saved == selection
    printed = capsys.readouterr().err
    assert "<- chosen" in printed and "SPLIT=test_ood_family FINAL=1" in printed


def test_already_scored_checkpoints_are_skipped(tmp_path):
    run = make_run(tmp_path, [50, 100], final=False, last_step=100)
    cfg = config_file(tmp_path)
    accuracy = {"checkpoint-50": 0.6, "checkpoint-100": 0.7}
    first = FakeEval(tmp_path / "results", accuracy)
    main(["--run-dir", str(run), "--config", str(cfg)], runner=first)
    again = FakeEval(tmp_path / "results", accuracy)
    main(["--run-dir", str(run), "--config", str(cfg)], runner=again)
    assert len(first.commands) == 2 and again.commands == []
