"""Shared pieces of the SFT and GRPO scripts (SPEC.md, "Models, baselines and training config").

Everything here runs without a GPU and is unit-tested on a laptop. The trainers import
torch, trl, peft and datasets inside their main functions, so only they need the GPU stack.

A training config has the run's data and LoRA settings at the top level, and a `trainer`
section passed unchanged to TRL's SFTConfig or GRPOConfig. A wrong key there fails at
startup, before any GPU time is spent.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import subprocess
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from precedence.render.prompt import as_messages

PACKAGES = ("torch", "transformers", "trl", "peft", "vllm", "datasets", "accelerate")
REQUIRED = ("model", "data_dir", "train_split", "runs_dir", "seed", "lora", "trainer")


def load_train_config(path: str | Path, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """The YAML config, with any `section.key=value` overrides applied."""
    config = yaml.safe_load(Path(path).read_text())
    missing = [k for k in REQUIRED if k not in config]
    if missing:
        raise ValueError(f"{path}: missing {', '.join(missing)}")
    if "reward_weights" in config.get("trainer", {}):
        raise ValueError("reward weights are fixed in precedence/reward/reward.py, not configs")
    return apply_overrides(config, overrides)


def apply_overrides(config: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply `a.b=value` overrides, e.g. trainer.learning_rate=2e-5, to a copy."""
    config = copy.deepcopy(config)
    for item in overrides:
        key, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"override {item!r} is not key=value")
        value: Any = yaml.safe_load(raw)
        if isinstance(value, str):  # YAML reads "2e-5" as a string
            with contextlib.suppress(ValueError):
                value = float(value)
        *parents, leaf = key.split(".")
        node = config
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return config


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sft_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prompt-completion chat rows: the loss falls on the gold reasoning and answer only."""
    return [
        {
            "prompt": as_messages(r["prompt"]),
            "completion": [{"role": "assistant", "content": r["completion"]}],
        }
        for r in records
    ]


def grpo_rows(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Chat prompts plus the columns the reward functions and monitors read."""
    return [
        {
            "prompt": as_messages(r["prompt"]),
            "policy_ids": [p["id"] for p in r["policy"]],
            "gold_decision": r["gold"]["decision"],
            "gold_rule": r["gold"]["rule"],
            "gold_matched": r["gold"]["matched"],
        }
        for r in records
    ]


def lora_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    return {"task_type": "CAUSAL_LM", **config["lora"]}


def make_run_dir(runs_dir: str | Path, name: str) -> Path:
    """A fresh folder for one run. Refuses to reuse one, so no run overwrites another."""
    path = Path(runs_dir) / name
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f"{path} already has a run in it: pick another --name")
    path.mkdir(parents=True, exist_ok=True)
    return path


def git_commit() -> str | None:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{head}-dirty" if dirty else head


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        with contextlib.suppress(metadata.PackageNotFoundError):
            versions[name] = metadata.version(name)
    return versions


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def run_info(
    config: dict[str, Any], name: str, resolved: dict[str, Any] | None = None
) -> dict[str, Any]:
    """What to record next to every run: config, resolved trainer args, commit, versions."""
    return {
        "name": name,
        "command": sys.argv,
        "config": config,
        "resolved_trainer_args": resolved,
        "git_commit": git_commit(),
        "packages": package_versions(),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def parse_args(argv: Sequence[str] | None, default_config: str) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a Precedence LoRA adapter.")
    p.add_argument("--config", default=default_config)
    p.add_argument("--seed", type=int, help="training seed (default: seed in the config)")
    p.add_argument("--name", help="run folder under runs_dir (default: <config>-seed<seed>)")
    p.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. --set trainer.learning_rate=2e-5",
    )
    return p.parse_args(argv)


def resolve(argv: Sequence[str] | None, default_config: str) -> tuple[dict[str, Any], str, Path]:
    """Config (with --seed and --set applied), run name and a fresh run folder."""
    args = parse_args(argv, default_config)
    overrides = list(args.set)
    if args.seed is not None:
        overrides.append(f"seed={args.seed}")
    config = load_train_config(args.config, overrides)
    name = args.name or f"{Path(args.config).stem}-seed{config['seed']}"
    return config, name, make_run_dir(config["runs_dir"], name)
