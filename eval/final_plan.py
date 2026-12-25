"""The final eval's job list: every condition in configs/compare.yaml on every test split.

    uv run python -m eval.final_plan --config configs/compare.yaml

Run by scripts/final_eval.sh, once every checkpoint is frozen. Reads only what the val phase
left behind: a base run's model and shot count from its val metrics.json, and a trained
run's chosen checkpoint from its selection.json. Trained conditions come first. A split
whose results file already exists is skipped, so an interrupted final eval can be rerun.

Prints one job per line: its name, a tab, then the make command.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Job:
    name: str
    command: str


def base_run(results_dir: Path, run: str) -> tuple[str, str]:
    """Results folder and make arguments for a base-model run, as its val eval recorded them."""
    metrics = results_dir / run / "metrics.json"
    val = json.loads(metrics.read_text()).get("val") if metrics.exists() else None
    if val is None:
        raise SystemExit(f"{run}: no val entry in {metrics}; score it on val first")
    info = val["run"]
    return run, f"MODEL={info['model']} SHOTS={info['few_shot']}"


def trained_run(results_dir: Path, run: str) -> tuple[str, str]:
    """Results folder and make arguments for a training run at its chosen checkpoint."""
    path = results_dir / run / "selection.json"
    if not path.exists():
        raise SystemExit(f"{run}: no {path}; run make select first")
    selection = json.loads(path.read_text())
    chosen = selection["chosen"]
    return (
        f"{run}/{chosen['checkpoint']}",
        f"MODEL={selection['model']} ADAPTER={chosen['adapter']}",
    )


def plan(config: dict[str, Any]) -> list[Job]:
    """Every (run, test split) still to score: trained conditions first, then base ones."""
    results_dir = Path(config["results_dir"])
    conditions = list(config["conditions"].values())
    ordered = [c for c in conditions if c.get("trained")]
    ordered += [c for c in conditions if not c.get("trained")]
    jobs = []
    for cond in ordered:
        for run in cond["runs"]:
            find = trained_run if cond.get("trained") else base_run
            folder, args = find(results_dir, run)
            for split in config["splits"]:
                if (results_dir / folder / f"{split}.jsonl").exists():
                    continue
                jobs.append(
                    Job(
                        f"{folder.replace('/', '-')}-{split}",
                        f"make eval {args} SPLIT={split} FINAL=1 RUN={folder}",
                    )
                )
    return jobs


def main(argv: Sequence[str] | None = None) -> list[Job]:
    p = argparse.ArgumentParser(description="List the final eval's jobs.")
    p.add_argument("--config", default="configs/compare.yaml")
    args = p.parse_args(argv)
    jobs = plan(yaml.safe_load(Path(args.config).read_text()))
    for job in jobs:
        print(f"{job.name}\t{job.command}")
    return jobs


if __name__ == "__main__":
    main()
