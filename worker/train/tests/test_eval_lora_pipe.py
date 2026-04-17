import os
from pathlib import Path

import pytest
import torch
from PIL import Image

import eval_lora_pipe
from eval_lora_config import EvalLoraConfig


class DummyCLIPModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **inputs):
        batch_size = inputs["input_ids"].shape[0]
        replies = type("O", (), {})
        setattr(replies, "image_embeds", torch.ones((batch_size, 4), dtype=torch.float32))
        setattr(replies, "text_embeds", torch.ones((batch_size, 4), dtype=torch.float32))
        return replies


class DummyInputs:
    def __init__(self, batch_size):
        self.input_ids = torch.zeros((batch_size, 1), dtype=torch.long)
        self.pixel_values = torch.zeros((batch_size, 3, 32, 32), dtype=torch.float32)

    def to(self, device):
        return self


class DummyProcessor:
    def __call__(self, text, images, return_tensors, padding):
        return DummyInputs(len(text))


def test_evaluate_from_paths_returns_metrics(monkeypatch, tmp_path):
    real_dir = tmp_path / "real_images"
    real_dir.mkdir()
    for i in range(2):
        Image.new("RGB", (16, 16), color=(i * 100, 0, 0)).save(real_dir / f"real_{i}.png")

    output_image_dir = tmp_path / "generated"
    output_image_dir.mkdir()

    config = EvalLoraConfig(
        source_image_path=str(real_dir),
        output_image_path=str(output_image_dir),
        clip_model_path="dummy-clip",
        prompts=["a red apple", "a blue car"],
        batch_size=2,
    )

    def fake_generate_and_save_images(pretrained_model, lora_path, output_dir, prompts, device="cuda", steps=30, cfg=7.5, seed=42):
        saved_paths = []
        for i, prompt in enumerate(prompts):
            path = Path(output_dir) / f"gen_{i:04d}.png"
            Image.new("RGB", (16, 16), color=(255, 255, 255)).save(path)
            saved_paths.append(str(path))
        return saved_paths

    monkeypatch.setattr(eval_lora_pipe, "generate_and_save_images", fake_generate_and_save_images)
    monkeypatch.setattr(eval_lora_pipe.fid, "compute_fid", lambda *args, **kwargs: 9.87)
    monkeypatch.setattr(eval_lora_pipe.CLIPModel, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyCLIPModel()))
    monkeypatch.setattr(eval_lora_pipe.CLIPProcessor, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyProcessor()))

    metrics = eval_lora_pipe.evaluate_from_paths(config)

    assert pytest.approx(metrics["FID"], rel=1e-4) == 9.87
    assert pytest.approx(metrics["CLIP_Score"], rel=1e-4) == 100.0


def test_evaluate_from_paths_requires_two_images(monkeypatch, tmp_path):
    real_dir = tmp_path / "real_single"
    real_dir.mkdir()
    Image.new("RGB", (16, 16), color=(255, 255, 255)).save(real_dir / "real_0.png")

    output_image_dir = tmp_path / "generated_single"
    output_image_dir.mkdir()

    config = EvalLoraConfig(
        source_image_path=str(real_dir),
        output_image_path=str(output_image_dir),
        clip_model_path="dummy-clip",
        prompts=["a red apple", "a blue car"],
        batch_size=2,
    )

    monkeypatch.setattr(eval_lora_pipe, "generate_and_save_images", lambda *args, **kwargs: [str(output_image_dir / "gen_0000.png")])
    monkeypatch.setattr(eval_lora_pipe.fid, "compute_fid", lambda *args, **kwargs: 1.0)
    monkeypatch.setattr(eval_lora_pipe.CLIPModel, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyCLIPModel()))
    monkeypatch.setattr(eval_lora_pipe.CLIPProcessor, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyProcessor()))

    with pytest.raises(ValueError, match="至少 2 张真实图与 2 张生成图"):
        eval_lora_pipe.evaluate_from_paths(config)
