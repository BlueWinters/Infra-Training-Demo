import os
import torch
import diffusers
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image
from tqdm import tqdm
import logging


def validate_and_filter_images(
        image_dir: str,
        min_resolution: int = 256,
        min_aspect_ratio: float = 0.5,
        max_aspect_ratio: float = 2.0
) -> List[str]:
    """遍历目录，过滤格式、尺寸、长宽比及损坏图像"""
    valid_paths = []
    img_exts = {".png", ".jpg", ".jpeg", ".webp"}

    for p in Path(image_dir).rglob("*"):
        if p.suffix.lower() not in img_exts:
            continue
        try:
            # 快速验证文件头是否损坏
            with Image.open(p) as img:
                img.verify()
            # 重新打开获取尺寸
            with Image.open(p) as img:
                w, h = img.size
                if w < min_resolution or h < min_resolution:
                    continue
                aspect = w / h
                if not (min_aspect_ratio <= aspect <= max_aspect_ratio):
                    continue
            valid_paths.append(str(p.resolve()))
        except Exception:
            # 跳过损坏/无法读取的图像
            continue
    return valid_paths


def generate_captions(image_paths: List[str]) -> List[str]:
    """基于文件名生成基础提示词，可按需替换为 BLIP/LLaVA 等模型"""
    captions = []
    for p in image_paths:
        # 提取文件名并清理分隔符
        name = Path(p).stem.replace("_", " ").replace("-", " ")
        captions.append("a photo of {}".format(name))
    return captions


class LoRADataset(Dataset):
    def __init__(
            self,
            image_paths: List[str],
            captions: List[str],
            vae,
            text_encoder,
            tokenizer,
            resolution: int = 512,
            augment: bool = False,
            cache_dir: Optional[str] = None,
            device: str = "cuda"
    ):
        # 1. 基础校验
        if len(image_paths) != len(captions):
            raise ValueError(f"图像与文本数量不匹配: {len(image_paths)} vs {len(captions)}")

        self.image_paths = image_paths
        self.captions = captions
        self.resolution = resolution
        self.augment = augment
        self.device = device

        # 2. 绑定编码器模型 (强制 eval 模式 + 冻结梯度，避免干扰训练)
        self.vae = vae
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer

        # 安全获取缩放因子 (SD1.5 默认 0.18215, SDXL 默认 0.13025)
        self.vae_scale_factor = getattr(self.vae.config, "scaling_factor", 0.18215)

        # 3. 缓存目录配置
        self.cache_dir = cache_dir or os.path.join(os.path.dirname(image_paths[0]), ".latent_cache")
        os.makedirs(self.cache_dir, exist_ok=True)

        # 预构建缓存路径映射
        self.cache_files: List[Dict[str, str]] = [
            {
                "latent": os.path.join(self.cache_dir, f"{os.path.splitext(os.path.basename(p))[0]}_latent.pt"),
                "embed": os.path.join(self.cache_dir, f"{os.path.splitext(os.path.basename(p))[0]}_embed.pt")
            }
            for p in image_paths
        ]

        # 4. 构建数据预处理 Pipeline
        self.transforms = self._setup_transforms()

        # 5. 预生成/检查缓存 (避免训练 step 中重复推理阻塞)
        self._precache()

    def _setup_transforms(self) -> transforms.Compose:
        """构建标准化图像预处理流程"""
        ops = []

        if self.augment:
            # LoRA 训练通常只推荐水平翻转，避免过度增强破坏原始构图分布
            ops.append(transforms.RandomHorizontalFlip(p=0.5))

        ops.extend([
            transforms.Resize(self.resolution, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(self.resolution),
            transforms.ToTensor(),
            # 归一化到 [-1, 1]，与 Diffusers VAE 训练分布一致
            transforms.Normalize(mean=[0.5], std=[0.5])
        ])
        return transforms.Compose(ops)

    def _precache(self):
        """预计算 Latents 与 Prompt Embeds 并缓存到磁盘"""
        missing_items = [
            (idx, img_p, cap_p, cache)
            for idx, (img_p, cap_p, cache) in enumerate(zip(self.image_paths, self.captions, self.cache_files))
            if not (os.path.exists(cache["latent"]) and os.path.exists(cache["embed"]))
        ]

        if not missing_items:
            logging.info("✅ 所有数据缓存已存在，跳过预处理")
            return

        logging.info(f"🔄 开始预处理 {len(missing_items)} 条新数据 (VAE + TextEncoder)...")
        with torch.no_grad():
            for idx, img_path, caption, cache in tqdm(missing_items, desc="Caching Data"):
                # 1. 图像 → Latent
                image = Image.open(img_path).convert("RGB")
                img_tensor = self.transforms(image).unsqueeze(0).to(self.device)
                latent = self.vae.encode(img_tensor).latent_dist.sample()
                latent = latent * self.vae_scale_factor
                torch.save(latent.squeeze(0).cpu(), cache["latent"])

                # 2. 文本 → Embed
                inputs = self.tokenizer(
                    caption,
                    padding="max_length",
                    max_length=self.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt"
                )
                prompt_embeds = self.text_encoder(inputs.input_ids.to(self.device)).last_hidden_state
                torch.save(prompt_embeds.squeeze(0).cpu(), cache["embed"])

        logging.info("✅ 数据缓存完成")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        cache = self.cache_files[idx]
        return {
            "latents": torch.load(cache["latent"], map_location="cpu"),
            "prompt_embeds": torch.load(cache["embed"], map_location="cpu")
        }


def split_dataset(
        num: int,
        train_ratio: float = 0.9,
        seed: int = 12315,
):
    # 划分训练集/验证集
    indices = torch.randperm(num, generator=torch.Generator().manual_seed(seed)).tolist()
    split_idx = int(len(indices) * train_ratio)
    train_idx, val_idx = indices[:split_idx], indices[split_idx:]
    return train_idx, val_idx


def prepare_data_pairs(image_dir: str, auto_save_captions: bool = True):
    # 质量过滤与验证
    valid_paths = validate_and_filter_images(image_dir)
    if len(valid_paths) == 0:
        raise ValueError(f"未在 {image_dir} 找到符合条件的图像。")

    # 生成描述
    captions = generate_captions(valid_paths)
    assert len(valid_paths) == len(captions)
    if auto_save_captions:
        for path, cap in zip(valid_paths, captions):
            path_txt = '{}.txt'.format(os.path.splitext(path)[0])
            open(path_txt, 'w').write(cap + '\n')
    return valid_paths, captions

