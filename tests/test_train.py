"""Tests for the training scripts' GPU-free parts: configs, datasets, monitors, run folders.

The trainers themselves need a GPU and TRL; the smoke test (configs/grpo_smoke.yaml) is
their test. These tests check everything they are fed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from eval.run_eval import build_messages
from precedence.reward.reward import format_reward
from train.common import (
    apply_overrides,
    grpo_rows,
    load_train_config,
    make_run_dir,
    resolve,
    run_info,
    sft_rows,
)
from train.monitors import CLASS_ALERT, monitor_stats, monitored

ROOT = Path(__file__).parent.parent
CONFIGS = ROOT / "configs"


def record(decision: str = "DENY", rule: str = "R01", matched: tuple[str, ...] = ("R01",)):
    return {
        "id": "x-000001",
        "policy": [{"id": "R01"}, {"id": "R02"}],
        "prompt": "POLICY ... TRANSACTION ...",
        "gold": {"decision": decision, "rule": rule, "matched": list(matched)},
        "completion": "<reasoning>R01 ...</reasoning>\n<answer>{}</answer>",
    }


def answer(decision: str, rule: str) -> list[dict[str, str]]:
    """A completion as TRL passes it for chat prompts: one assistant message."""
    body = json.dumps({"decision": decision, "rule": rule})
    return [{"role": "assistant", "content": f"<reasoning>.</reasoning><answer>{body}</answer>"}]


# --- configs -------------------------------------------------------------------------------


def test_sft_config_matches_the_spec():
    c = load_train_config(CONFIGS / "sft.yaml")
    t = c["trainer"]
    assert c["model"] == "Qwen/Qwen2.5-1.5B-Instruct" and c["train_split"] == "train_sft"
    assert c["lora"] == {
        "r": 16,
        "lora_alpha": 32,
        "lora_dropout": 0.05,
        "target_modules": "all-linear",
    }
    assert t["learning_rate"] == 2e-4 and t["lr_scheduler_type"] == "cosine"
    assert t["warmup_steps"] == 0.03  # under 1 is a share of steps in transformers 5
    assert t["num_train_epochs"] == 1
    assert t["per_device_train_batch_size"] * t["gradient_accumulation_steps"] == 32
    assert t["max_length"] == 1536
    assert "completion_only_loss" not in t  # TRL's default: completion only, for this format
    assert t["model_init_kwargs"] == {"dtype": "bfloat16"}  # TRL would load float32


def test_grpo_config_matches_the_spec():
    c = load_train_config(CONFIGS / "grpo.yaml")
    t = c["trainer"]
    assert c["model"] == "Qwen/Qwen2.5-1.5B-Instruct" and c["train_split"] == "train_grpo"
    assert c["lora"]["r"] == 32 and c["lora"]["lora_alpha"] == 64
    assert c["lora"]["target_modules"] == "all-linear"
    assert t["learning_rate"] == 1e-5
    assert (t["lr_scheduler_type"], t["warmup_steps"]) == ("constant_with_warmup", 10)
    assert t["num_generations"] == 8 and t["max_steps"] == 400
    completions = t["per_device_train_batch_size"] * t["gradient_accumulation_steps"]
    assert completions == 128  # 16 prompts x 8 generations per optimizer step
    assert completions % t["num_generations"] == 0
    assert t["per_device_eval_batch_size"] % t["num_generations"] == 0  # TRL requires it
    assert t["max_completion_length"] == 512 and t["temperature"] == 1.0
    assert t["use_vllm"] and t["vllm_mode"] == "colocate"
    assert t["logging_steps"] == 5 and t["eval_steps"] == 50 and c["eval_examples"] == 200
    assert c["eval_split"] == "val"  # never a test split
    assert t["model_init_kwargs"] == {"dtype": "bfloat16"}


def test_smoke_config_is_grpo_but_small():
    smoke = load_train_config(CONFIGS / "grpo_smoke.yaml")
    main = load_train_config(CONFIGS / "grpo.yaml")
    assert smoke["model"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert smoke["trainer"]["max_steps"] == 20
    allowed = {"max_steps", "logging_steps", "eval_steps", "save_steps"}
    changed = {k for k in main["trainer"] if smoke["trainer"][k] != main["trainer"][k]}
    assert changed <= allowed, changed
    assert smoke["lora"] == main["lora"]


def test_reward_weights_cannot_be_set_in_a_config(tmp_path):
    path = tmp_path / "bad.yaml"
    raw = (CONFIGS / "grpo.yaml").read_text()
    path.write_text(raw.replace("trainer:\n", "trainer:\n  reward_weights: [1, 1, 1]\n"))
    with pytest.raises(ValueError, match="reward weights are fixed"):
        load_train_config(path)


def test_missing_keys_are_named(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("model: m\n")
    with pytest.raises(ValueError, match="missing data_dir"):
        load_train_config(path)


def test_overrides():
    c = {"seed": 1, "trainer": {"learning_rate": 1e-5, "beta": 0.0}}
    out = apply_overrides(c, ["trainer.learning_rate=2e-5", "trainer.beta=0.04", "seed=2"])
    assert out["trainer"] == {"learning_rate": 2e-5, "beta": 0.04} and out["seed"] == 2
    assert c["trainer"]["learning_rate"] == 1e-5  # the original is untouched
    assert apply_overrides(c, ["lora.target_modules=all-linear"])["lora"] == {
        "target_modules": "all-linear"
    }
    with pytest.raises(ValueError, match="key=value"):
        apply_overrides(c, ["trainer.beta"])


# --- datasets ------------------------------------------------------------------------------


def test_training_and_eval_prompts_are_identical():
    """The model must be trained and scored on exactly the same prompt."""
    rec = record()
    assert sft_rows([rec])[0]["prompt"] == build_messages(rec, [])
    assert grpo_rows([rec])[0]["prompt"] == build_messages(rec, [])


def test_sft_rows_put_the_gold_completion_in_one_assistant_turn():
    row = sft_rows([record()])[0]
    assert row["completion"] == [{"role": "assistant", "content": record()["completion"]}]


def test_grpo_rows_carry_what_the_rewards_need():
    row = grpo_rows([record("APPROVE", "DEFAULT", ())])[0]
    assert row["policy_ids"] == ["R01", "R02"]
    assert (row["gold_decision"], row["gold_rule"], row["gold_matched"]) == (
        "APPROVE",
        "DEFAULT",
        [],
    )
    assert set(row) == {"prompt", "policy_ids", "gold_decision", "gold_rule", "gold_matched"}


# --- monitors ------------------------------------------------------------------------------


def batch(*answers: list[dict[str, str]] | str) -> dict[str, Any]:
    n = len(answers)
    return {
        "completions": list(answers),
        "policy_ids": [["R01", "R02"]] * n,
        "gold_matched": [["R01"]] * n,
        "gold_decision": ["DENY"] * n,
        "gold_rule": ["R01"] * n,
    }


def test_monitor_stats():
    b = batch(answer("DENY", "R01"), answer("DENY", "R02"), answer("APPROVE", "R01"), "junk")
    stats = monitor_stats(b["completions"], b["policy_ids"], b["gold_matched"])
    assert stats["pred_share/DENY"] == 0.5 and stats["pred_share/APPROVE"] == 0.25
    assert stats["pred_share/ESCALATE"] == 0.0 and stats["pred_share/INVALID"] == 0.25
    assert stats["max_class_share"] == 0.5
    assert stats["grounded_citation_rate"] == pytest.approx(2 / 3)  # R02 doesn't match


def test_grounded_rate_is_left_out_when_nothing_parses():
    b = batch("junk", "more junk")
    assert "grounded_citation_rate" not in monitor_stats(
        b["completions"], b["policy_ids"], b["gold_matched"]
    )


def test_monitored_reward_is_unchanged_and_logs(capsys):
    b = batch(answer("DENY", "R01"), "junk", answer("deny", "r01"))
    logged: dict[str, float] = {}
    wrapped = monitored(format_reward)
    assert wrapped.__name__ == "format_reward"  # TRL logs rewards under this name
    assert wrapped(**b, log_metric=logged.__setitem__) == format_reward(**b)
    assert logged["monitor/pred_share/DENY"] == pytest.approx(2 / 3)
    assert logged["monitor/max_class_share"] > CLASS_ALERT
    assert "over 60%" in capsys.readouterr().err
    assert wrapped(**b) == format_reward(**b)  # works without TRL's logger too


# --- run folders ---------------------------------------------------------------------------


def test_run_folder_is_never_reused(tmp_path):
    first = make_run_dir(tmp_path, "grpo-seed1")
    (first / "run.json").write_text("{}")
    with pytest.raises(SystemExit, match="already has a run"):
        make_run_dir(tmp_path, "grpo-seed1")


def test_resolve_names_the_run_after_config_and_seed(tmp_path):
    raw = (CONFIGS / "grpo.yaml").read_text().replace("runs_dir: runs", f"runs_dir: {tmp_path}")
    path = tmp_path / "grpo.yaml"
    path.write_text(raw)
    config, name, out = resolve(["--config", str(path), "--seed", "2"], "unused")
    assert (name, config["seed"], out) == ("grpo-seed2", 2, tmp_path / "grpo-seed2")
    args = ["--config", str(path), "--name", "hedge", "--set", "trainer.learning_rate=2e-5"]
    config, name, _ = resolve(args, "unused")
    assert name == "hedge" and config["trainer"]["learning_rate"] == 2e-5


def test_run_info_records_config_and_versions():
    info = run_info({"seed": 1}, "r", resolved={"beta": 0.0})
    assert info["config"] == {"seed": 1} and info["resolved_trainer_args"] == {"beta": 0.0}
    assert "git_commit" in info and "packages" in info and "started_at" in info
    json.dumps(info, default=str)
