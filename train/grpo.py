"""GRPO, the main condition B3 (SPEC.md, "GRPO config"): `make grpo TRAIN_SEED=1`.

LoRA on train-GRPO prompts, rewarded by the three reward functions with their fixed
weights, generating with vLLM in colocate mode. Logs the reward components and lengths
(TRL) plus the hacking monitors (train/monitors.py). A slice of val is scored during
training as a monitor; the checkpoint itself is picked afterwards with the greedy eval
script on val (`make eval ADAPTER=runs/<name>/checkpoint-N`), never on test.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from precedence.reward.reward import REWARD_WEIGHTS, decision_reward, format_reward, rule_reward
from train.common import (
    grpo_rows,
    lora_kwargs,
    read_jsonl,
    resolve,
    run_info,
    write_json,
)
from train.monitors import monitored

REWARD_FUNCS = [monitored(format_reward), decision_reward, rule_reward]


def main(argv: Sequence[str] | None = None) -> None:
    config, name, out = resolve(argv, "configs/grpo.yaml")
    write_json(out / "run.json", run_info(config, name))  # written first, in case of a crash

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    data = Path(config["data_dir"])
    train = read_jsonl(data / f"{config['train_split']}.jsonl")
    eval_records = read_jsonl(data / f"{config['eval_split']}.jsonl")[: config["eval_examples"]]
    args = GRPOConfig(
        output_dir=str(out),
        seed=config["seed"],
        reward_weights=list(REWARD_WEIGHTS),
        **config["trainer"],
    )
    trainer = GRPOTrainer(
        model=config["model"],
        reward_funcs=REWARD_FUNCS,
        args=args,
        train_dataset=Dataset.from_list(grpo_rows(train)),
        eval_dataset=Dataset.from_list(grpo_rows(eval_records)) if eval_records else None,
        peft_config=LoraConfig(**lora_kwargs(config)),
    )
    write_json(out / "run.json", run_info(config, name, resolved=args.to_dict()))
    trainer.train()
    trainer.save_model(str(out / "final"))
    write_json(out / "log_history.json", trainer.state.log_history)


if __name__ == "__main__":
    main()
