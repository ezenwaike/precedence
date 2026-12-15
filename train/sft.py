"""SFT baseline B2 (SPEC.md, "SFT config"): `make sft TRAIN_SEED=1`.

LoRA on the gold reasoning and answer from train-SFT, loss on completion tokens only.
Writes runs/<name>/: checkpoints, the final adapter, run.json (config, resolved trainer
args, git commit, package versions) and log_history.json. Score checkpoints with
`make eval ADAPTER=runs/<name>/checkpoint-N` and pick one on val only.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from train.common import (
    lora_kwargs,
    read_jsonl,
    resolve,
    run_info,
    sft_rows,
    write_json,
)


def main(argv: Sequence[str] | None = None) -> None:
    config, name, out = resolve(argv, "configs/sft.yaml")
    write_json(out / "run.json", run_info(config, name))  # written first, in case of a crash

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    records = read_jsonl(Path(config["data_dir"]) / f"{config['train_split']}.jsonl")
    args = SFTConfig(output_dir=str(out), seed=config["seed"], **config["trainer"])
    trainer = SFTTrainer(
        model=config["model"],
        args=args,
        train_dataset=Dataset.from_list(sft_rows(records)),
        peft_config=LoraConfig(**lora_kwargs(config)),
    )
    write_json(out / "run.json", run_info(config, name, resolved=args.to_dict()))
    trainer.train()
    trainer.save_model(str(out / "final"))
    write_json(out / "log_history.json", trainer.state.log_history)


if __name__ == "__main__":
    main()
