import contextlib
import os
from pathlib import Path

import torch

import train_lora_pipe
from train_lora_config import TrainingLoraConfig


class DummyUNet:
    def __init__(self):
        self._parameters = [torch.nn.Parameter(torch.zeros(1, requires_grad=True))]

    def set_attn_processor(self, _):
        return None

    def enable_gradient_checkpointing(self):
        return None

    def print_trainable_parameters(self):
        return None

    def parameters(self):
        return self._parameters

    def to(self, device):
        return self

    def train(self):
        return None

    def __call__(self, noisy_latents, timesteps, encoder_hidden_states):
        return type("Out", (), {"sample": noisy_latents})()

    def state_dict(self):
        return {"lora_weight": torch.tensor([1.0])}


class DummyScheduler:
    def __init__(self):
        self.config = type("Cfg", (), {"num_train_timesteps": 1000})()

    def add_noise(self, latents, noise, timesteps):
        return latents + noise


class DummyDataset:
    def __init__(self, image_paths, captions, vae, text_encoder, tokenizer, resolution=512, augment=False,
                 cache_dir=None, device="cuda"):
        self._batch = {
            "latents": torch.zeros((1, 2, 2), dtype=torch.float32),
            "prompt_embeds": torch.zeros((1, 1, 2), dtype=torch.float32)
        }

    def __len__(self):
        return 1

    def __getitem__(self, idx):
        return self._batch


class DummyDataLoader:
    def __init__(self, dataset, batch_size, shuffle, num_workers, pin_memory):
        self.dataset = dataset

    def __iter__(self):
        yield self.dataset[0]

    def __len__(self):
        return 1


def test_train_pipe_runs_without_gpu(monkeypatch, tmp_path):
    output_dir = tmp_path / "output"
    input_dir = tmp_path / "input"
    input_dir.mkdir()

    config = TrainingLoraConfig(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        pretrained_model="dummy-model",
        num_epochs=1,
        train_batch_size=1,
        gradient_accumulation_steps=1,
        checkpointing_steps=1,
        lora_rank=1,
        mixed_precision="fp32",
        num_workers=0,
    )

    monkeypatch.setattr(train_lora_pipe, "prepare_data_pairs", lambda dataset_dir: ([str(input_dir / "image1.png")], ["a photo of image1"]))
    monkeypatch.setattr(train_lora_pipe, "split_dataset", lambda n: ([0], []))
    monkeypatch.setattr(train_lora_pipe, "LoRADataset", DummyDataset)
    monkeypatch.setattr(train_lora_pipe, "DataLoader", DummyDataLoader)
    monkeypatch.setattr(train_lora_pipe.UNet2DConditionModel, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyUNet()))
    monkeypatch.setattr(train_lora_pipe.DDPMScheduler, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyScheduler()))
    monkeypatch.setattr(train_lora_pipe, "get_peft_model", lambda model, cfg: model)
    monkeypatch.setattr(train_lora_pipe.AutoencoderKL, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe.CLIPTextModel, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe.CLIPTokenizer, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe, "save_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_lora_pipe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(train_lora_pipe.torch, "autocast", contextlib.nullcontext)

    result = train_lora_pipe.train_pipe(config)

    assert result["status"] == "success"
    assert os.path.isdir(result["final_path"])
    assert result["total_steps"] == 1


def test_train_pipe_creates_checkpoint_directory(monkeypatch, tmp_path):
    output_dir = tmp_path / "output2"
    input_dir = tmp_path / "input2"
    input_dir.mkdir()

    config = TrainingLoraConfig(
        input_dir=str(input_dir),
        output_dir=str(output_dir),
        pretrained_model="dummy-model",
        num_epochs=1,
        train_batch_size=1,
        gradient_accumulation_steps=1,
        checkpointing_steps=1,
        lora_rank=1,
        mixed_precision="fp32",
        num_workers=0,
    )

    monkeypatch.setattr(train_lora_pipe, "prepare_data_pairs", lambda dataset_dir: ([str(input_dir / "image1.png")], ["a photo of image1"]))
    monkeypatch.setattr(train_lora_pipe, "split_dataset", lambda n: ([0], []))
    monkeypatch.setattr(train_lora_pipe, "LoRADataset", DummyDataset)
    monkeypatch.setattr(train_lora_pipe, "DataLoader", DummyDataLoader)
    monkeypatch.setattr(train_lora_pipe.UNet2DConditionModel, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyUNet()))
    monkeypatch.setattr(train_lora_pipe.DDPMScheduler, "from_pretrained", staticmethod(lambda *args, **kwargs: DummyScheduler()))
    monkeypatch.setattr(train_lora_pipe, "get_peft_model", lambda model, cfg: model)
    monkeypatch.setattr(train_lora_pipe.AutoencoderKL, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe.CLIPTextModel, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe.CLIPTokenizer, "from_pretrained", staticmethod(lambda *args, **kwargs: object()))
    monkeypatch.setattr(train_lora_pipe, "save_file", lambda *args, **kwargs: None)
    monkeypatch.setattr(train_lora_pipe.torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(train_lora_pipe.torch, "autocast", contextlib.nullcontext)

    result = train_lora_pipe.train_pipe(config)

    assert (Path(result["final_path"]).exists())
    assert "final" in str(result["final_path"])
