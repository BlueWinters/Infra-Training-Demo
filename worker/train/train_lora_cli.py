
import argparse
from train_lora_config import TrainingLoraConfig
from train_lora_pipe import train_pipe


def parse_cli_args() -> TrainingLoraConfig:
    parser = argparse.ArgumentParser(description="Minimal LoRA Training Script")
    # 动态绑定默认值，保持与 TrainingConfig 同步
    for f in TrainingLoraConfig.__dataclass_fields__.values():
        parser.add_argument(f"--{f.name.replace('_', '-')}", type=f.type, default=f.default)

    args = parser.parse_args()
    return TrainingLoraConfig(**vars(args))


if __name__ == "__main__":
    config = parse_cli_args()
    train_pipe(config)
