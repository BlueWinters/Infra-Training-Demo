import os
import torch
import tempfile
from PIL import Image
from typing import List, Dict
from diffusers import StableDiffusionPipeline
from cleanfid import fid
from transformers import CLIPModel, CLIPProcessor
from eval_lora_config import EvalLoraConfig


def generate_and_save_images(
        pretrained_model: str,
        lora_path: str,
        output_dir: str,
        prompts: List[str],
        device: str = "cuda",
        steps: int = 30,
        cfg: float = 7.5,
        seed: int = 42
) -> List[str]:
    """
    加载 Base 模型与 LoRA，按 prompts 批量生成图像并保存。
    返回：保存的图像绝对路径列表
    """
    os.makedirs(output_dir, exist_ok=True)
    pipe = StableDiffusionPipeline.from_pretrained(pretrained_model).to(device)  # torch_dtype=torch.float16
    pipe.load_lora_weights(lora_path)

    gen = torch.Generator(device=device).manual_seed(seed)
    results = pipe(prompts, num_inference_steps=steps, generator=gen, guidance_scale=cfg)

    saved_paths = []
    for i, img in enumerate(results.images):
        path = os.path.abspath(os.path.join(output_dir, f"gen_{i:04d}.png"))
        img.save(path)
        saved_paths.append(path)

    pipe.unload_lora_weights()
    del pipe
    torch.cuda.empty_cache()
    return saved_paths


def evaluate_from_paths(config: EvalLoraConfig) -> Dict[str, float]:
    """
    输入生成图路径、真实图路径、对应 Prompt 文本。
    返回：{"FID": float, "CLIP_Score": float}
    """
    is_image = lambda p: p.endswith('jpg') or p.endswith('png') or p.endswith('bmp') or p.endswith('webp')
    real_paths = [os.path.join(config.source_image_path, f) for f in os.listdir(config.source_image_path)]
    real_paths = [p for p in real_paths if os.path.isfile(p) and is_image(p)][:len(config.prompts)]
    texts = config.prompts
    clip_model_path = config.clip_model_path
    device = "cuda"

    # FID
    gen_paths = generate_and_save_images(
        config.pretrained_model,
        config.lora_path,
        config.output_image_path,
        config.prompts,
    )

    if len(gen_paths) < 2 or len(real_paths) < 2:
        raise ValueError("FID 统计需至少 2 张真实图与 2 张生成图。")
    if len(gen_paths) != len(texts):
        raise ValueError("生成图像数量必须与Prompt文本数量严格一致。")

    with tempfile.TemporaryDirectory() as dir_gen, \
            tempfile.TemporaryDirectory() as dir_real:
        for i, p in enumerate(gen_paths):
            Image.open(p).convert("RGB").save(os.path.join(dir_gen, f"g_{i:04d}.png"))
        for i, p in enumerate(real_paths):
            Image.open(p).convert("RGB").save(os.path.join(dir_real, f"r_{i:04d}.png"))

        fid_val = fid.compute_fid(dir_gen, dir_real, mode="clean", num_workers=0)

    # CLIP Score
    clip_model = CLIPModel.from_pretrained(clip_model_path, local_files_only=True).to(device).eval()
    clip_proc = CLIPProcessor.from_pretrained(clip_model_path, local_files_only=True)

    images = [Image.open(p).convert("RGB") for p in gen_paths]
    similarities = []
    with torch.no_grad():
        batch_size = config.batch_size
        for i in range(0, len(images), batch_size):
            batch_imgs = images[i:i + batch_size]
            batch_txts = texts[i:i + batch_size]

            inputs = clip_proc(
                text=batch_txts,
                images=batch_imgs,
                return_tensors="pt",
                padding=True
            ).to(device)

            outputs = clip_model(**inputs)
            batch_sim = torch.cosine_similarity(
                outputs.image_embeds,
                outputs.text_embeds,
                dim=1
            )
            similarities.extend(batch_sim.cpu().tolist())
        clip_val = (sum(similarities) / len(similarities)) * 100.0

    print(f"FID: {fid_val:.2f} (越低分布越接近真实)")
    print(f"CLIP Score: {clip_val:.2f} (越高图文对齐越好)")
    return {"FID": fid_val, "CLIP_Score": clip_val}


if __name__ == '__main__':
    config = EvalLoraConfig()
    evaluate_from_paths(config)
