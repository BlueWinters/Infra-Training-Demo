
from dataclasses import dataclass, field
from typing import Optional, Literal


@dataclass
class EvalLoraConfig:
    """LoRA Eval"""
    pretrained_model: str = "/mnt/800GB/sfj/vlm/aigc"
    lora_path: str = 'cache/output_lora/checkpoints/final/lora.safetensors'
    # Clip-Score & FID
    clip_model_path: str = '/mnt/800GB/sfj/vlm/clip-vit-large-patch14'
    source_image_path: str = 'cache/input_images'
    prompts = [
        "a red sports car on a mountain road, photorealistic",
        "a golden retriever playing in snow, cinematic lighting",
    ]
    output_image_path: str = 'cache/output_gen_images'
    batch_size: int = 4
