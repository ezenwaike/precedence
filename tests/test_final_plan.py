"""Tests for the final eval's job list and its runner script (DRY_RUN): the right commands,
trained runs first, finished splits skipped, and a missing val-phase file stops it early."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from eval.final_plan import main, plan

ROOT = Path(__file__).parent.parent
SCRIPT = ROOT / "scripts" / "final_eval.sh"
SPLITS = ["test_id", "test_ood_combo"]


def write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


@pytest.fixture
def config(tmp_path) -> dict:
    results = tmp_path / "results"
    write(
        results / "Base-0shot" / "metrics.json",
        {"val": {"run": {"model": "org/Base", "few_shot": 0}}},
    )
    write(
        results / "Base-3shot" / "metrics.json",
        {"val": {"run": {"model": "org/Base", "few_shot": 3}}},
    )
    for run, ckpt in [("sft-seed1", "checkpoint-400"), ("grpo-seed1", "checkpoint-350")]:
        write(
            results / run / "selection.json",
            {"model": "org/Base", "chosen": {"checkpoint": ckpt, "adapter": f"runs/{run}/{ckpt}"}},
        )
    return {
        "results_dir": str(results),
        "splits": SPLITS,
        "conditions": {
            "B0": {"runs": ["Base-0shot"]},
            "B1": {"runs": ["Base-3shot"]},
            "B2": {"runs": ["sft-seed1"], "trained": True},
            "B3": {"runs": ["grpo-seed1"], "trained": True},
        },
    }


def test_trained_runs_first_then_base_each_on_every_split(config):
    names = [j.name for j in plan(config)]
    assert names == [
        "sft-seed1-checkpoint-400-test_id",
        "sft-seed1-checkpoint-400-test_ood_combo",
        "grpo-seed1-checkpoint-350-test_id",
        "grpo-seed1-checkpoint-350-test_ood_combo",
        "Base-0shot-test_id",
        "Base-0shot-test_ood_combo",
        "Base-3shot-test_id",
        "Base-3shot-test_ood_combo",
    ]


def test_commands_score_the_chosen_checkpoint_and_the_recorded_shots(config):
    commands = {j.name: j.command for j in plan(config)}
    assert commands["grpo-seed1-checkpoint-350-test_id"] == (
        "make eval MODEL=org/Base ADAPTER=runs/grpo-seed1/checkpoint-350 SPLIT=test_id "
        "FINAL=1 RUN=grpo-seed1/checkpoint-350"
    )
    assert commands["Base-3shot-test_ood_combo"] == (
        "make eval MODEL=org/Base SHOTS=3 SPLIT=test_ood_combo FINAL=1 RUN=Base-3shot"
    )
    assert all("FINAL=1" in c for c in commands.values())


def test_finished_splits_are_skipped(config):
    results = Path(config["results_dir"])
    (results / "grpo-seed1" / "checkpoint-350" / "test_id.jsonl").parent.mkdir(parents=True)
    (results / "grpo-seed1" / "checkpoint-350" / "test_id.jsonl").touch()
    (results / "Base-0shot" / "test_ood_combo.jsonl").touch()
    names = [j.name for j in plan(config)]
    assert "grpo-seed1-checkpoint-350-test_id" not in names
    assert "Base-0shot-test_ood_combo" not in names
    assert len(names) == 6


def test_missing_selection_stops_before_any_job(config):
    (Path(config["results_dir"]) / "sft-seed1" / "selection.json").unlink()
    with pytest.raises(SystemExit, match=r"sft-seed1.*make select"):
        plan(config)


def test_base_run_without_val_metrics_stops(config):
    write(Path(config["results_dir"]) / "Base-0shot" / "metrics.json", {})
    with pytest.raises(SystemExit, match=r"Base-0shot.*val"):
        plan(config)


def test_main_prints_name_tab_command(config, tmp_path, capsys):
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    jobs = main(["--config", str(path)])
    lines = capsys.readouterr().out.splitlines()
    assert lines == [f"{j.name}\t{j.command}" for j in jobs]


def run_script(config: dict, tmp_path: Path, **env: str) -> subprocess.CompletedProcess:
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    env = (
        os.environ
        | {
            "DRY_RUN": "1",
            "CONFIG": str(path),
            "LOGS": str(tmp_path / "logs"),
            "PYTHON": sys.executable,
        }
        | env
    )
    return subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)


def test_script_runs_every_job_then_compare_plots_and_lenient(config, tmp_path):
    out = run_script(config, tmp_path)
    assert out.returncode == 0, out.stdout + out.stderr
    status = (tmp_path / "logs" / "status.txt").read_text()
    ends = [line.split("end   ")[1] for line in status.splitlines() if "end   " in line]
    assert ends == [f"{j.name}: exit 0" for j in plan(config)] + [
        "compare: exit 0",
        "plots: exit 0",
        "lenient: exit 0",
    ]
    assert "every job passed" in status


def test_script_skips_compare_after_a_failed_eval_but_runs_the_rest(config, tmp_path):
    out = run_script(config, tmp_path, DRY_FAIL="grpo-seed1-checkpoint-350-test_id")
    assert out.returncode != 0
    status = (tmp_path / "logs" / "status.txt").read_text()
    assert "Base-3shot-test_ood_combo: exit 0" in status  # later jobs still ran
    assert "start compare" not in status
    assert "start lenient" not in status
    assert "failed: grpo-seed1-checkpoint-350-test_id" in status


def test_script_stops_when_there_is_no_job_list(config, tmp_path):
    (Path(config["results_dir"]) / "grpo-seed1" / "selection.json").unlink()
    out = run_script(config, tmp_path)
    assert out.returncode != 0
    status = (tmp_path / "logs" / "status.txt").read_text()
    assert "not started" in status
    assert "start " not in status


def test_real_mode_runs_every_job_even_if_a_job_reads_stdin(config, tmp_path):
    """Jobs run inside a loop that reads the job list from stdin. A job that reads stdin
    (as vLLM or make might) must not swallow the rest of the list."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    fakes = {
        "timeout": f'cat >/dev/null; echo "$*" >>{calls}',  # reads all of stdin
        "tar": 'touch "$2"',
    }
    for name, body in fakes.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {"PATH": f"{bin_dir}:{os.environ['PATH']}", "BUNDLE": str(tmp_path / "b.tgz")}
    out = run_script(config, tmp_path, DRY_RUN="", **env)
    assert out.returncode == 0, out.stdout + out.stderr
    ran = calls.read_text().splitlines()
    assert len(ran) == len(plan(config)) + 3  # every eval, then compare, plots and lenient
    assert ran[0].startswith("--signal=INT --kill-after=10m 1h make eval")
    assert (tmp_path / "b.tgz").exists()


def test_bundle_is_written_outside_every_folder_it_packs(config, tmp_path):
    """tar fails when a folder changes as it reads it, as one holding the bundle does."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    tar_args = tmp_path / "tar_args.txt"
    for name, body in {"timeout": "true", "tar": f'printf "%s\\n" "$@" > {tar_args}'}.items():
        (bin_dir / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_dir / name).chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k != "BUNDLE"}
    env |= {"PATH": f"{bin_dir}:{os.environ['PATH']}"}
    path = tmp_path / "compare.yaml"
    path.write_text(yaml.safe_dump(config))
    env |= {"CONFIG": str(path), "LOGS": str(tmp_path / "logs"), "PYTHON": sys.executable}
    subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    args = tar_args.read_text().splitlines()
    bundle, packed = args[1], [a.split("/")[0] for a in args[2:]]
    assert packed[:2] == ["results", "logs"]
    assert bundle.split("/")[0] not in packed
