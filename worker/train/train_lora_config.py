
from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class TrainingLoraConfig:
    """LoRA 训练参数配置"""
    pretrained_model: str = "/mnt/800GB/sfj/vlm/aigc"
    input_dir: str = 'cache/input_images'
    output_dir: str = "cache/output_lora"
    train_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    num_epochs: int = 1
    lora_rank: int = 4
    checkpointing_steps: int = 500
    resume_from_checkpoint: Optional[str] = None
    use_grad_checkpointing: bool = False
    mixed_precision: Literal["fp16", "bf16", "fp32"] = "fp16"
    seed: int = 42
    num_workers: int = 2

    # 可选：添加运行时验证
    def __post_init__(self):
        valid_precisions = {"fp16", "bf16", "fp32"}
        if self.mixed_precision not in valid_precisions:
            raise ValueError(f"mixed_precision 必须是 {valid_precisions} 之一")
        if self.lora_rank <= 0:
            raise ValueError("lora_rank 必须为正整数")
