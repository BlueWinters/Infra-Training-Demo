
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL
from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import UNet2DConditionModel, DDPMScheduler
from diffusers.models.attention_processor import AttnProcessor2_0
from peft import LoraConfig, get_peft_model
from safetensors.torch import save_file, load_file
from tqdm import tqdm
import logging
import gc
import typing
from train_lora_config import TrainingLoraConfig
from train_lora_monitor import TrainingProgressMonitor
from train_lora_dataset import LoRADataset, prepare_data_pairs, split_dataset


def train_pipe(config: TrainingLoraConfig, **kwargs):
    """
    LoRA 训练主函数

    Args:
        config: TrainingLoraConfig 配置实例
        **kwargs: 可选扩展参数:
            - monitor: TrainingProgressMonitor 实例 (提供 Web 查询接口)
    """
    # 初始化日志
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler()]
    )
    logger = logging.getLogger(__name__)
    logger.info(f"📜 加载配置: {config}")

    # 提取可选 monitor
    monitor: typing.Optional[TrainingProgressMonitor] = kwargs.get("monitor")

    # 环境设置
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    dtype = dtype_map[config.mixed_precision]
    logger.info(f"🔧 使用设备: {device} | 精度: {config.mixed_precision} ({dtype})")

    # 创建输出目录
    os.makedirs(config.output_dir, exist_ok=True)
    ckpt_dir = os.path.join(config.output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    # ===== 加载基础模型 =====
    logger.info(f"📦 加载 UNet: {config.pretrained_model}")
    unet = UNet2DConditionModel.from_pretrained(config.pretrained_model, subfolder="unet")
    noise_scheduler = DDPMScheduler.from_pretrained(config.pretrained_model, subfolder="scheduler")

    # 🟢 GPU 显存优化
    unet.set_attn_processor(AttnProcessor2_0())  # Flash Attention 2.0
    if config.use_grad_checkpointing:
        unet.enable_gradient_checkpointing()
        logger.info("✅ 启用梯度检查点 (节省显存 ~30%)")

    # ===== 注入 LoRA =====
    lora_config = LoraConfig(
        r=config.lora_rank,
        lora_alpha=config.lora_rank,
        target_modules=["to_q", "to_k", "to_v", "to_out.0"],
        init_lora_weights="gaussian"
    )
    unet = get_peft_model(unet, lora_config)
    unet.print_trainable_parameters()
    logger.info(f"🎯 LoRA 可训练参数: {sum(p.numel() for p in unet.parameters() if p.requires_grad):,}")

    # 优化器
    optimizer = torch.optim.AdamW(
        unet.parameters(),
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=1e-2
    )

    # 数据加载
    paths, captions = prepare_data_pairs(config.input_dir)
    train_index, eval_index = split_dataset(len(paths))
    vae = AutoencoderKL.from_pretrained(config.pretrained_model, subfolder="vae").to(device)
    text_encoder = CLIPTextModel.from_pretrained(config.pretrained_model, subfolder="text_encoder").to(device)
    tokenizer = CLIPTokenizer.from_pretrained(config.pretrained_model, subfolder="tokenizer")
    train_dataset = LoRADataset(
        [paths[i] for i in train_index],
        [captions[i] for i in train_index],
        vae,
        text_encoder,
        tokenizer,
        augment=True)
    dataloader = DataLoader(
        train_dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True
    )

    steps_per_epoch = len(dataloader)

    # 🟢 断点续训恢复
    global_step = 0
    start_epoch = 0
    if config.resume_from_checkpoint and os.path.exists(config.resume_from_checkpoint):
        logger.info(f"🔄 从检查点恢复: {config.resume_from_checkpoint}")
        try:
            lora_sd = load_file(os.path.join(config.resume_from_checkpoint, "lora.safetensors"))
            unet.load_state_dict(lora_sd, strict=False)
            optimizer.load_state_dict(
                torch.load(os.path.join(config.resume_from_checkpoint, "optimizer.pt"), map_location=device)
            )
            state = torch.load(
                os.path.join(config.resume_from_checkpoint, "training_state.pt"),
                map_location=device
            )
            global_step = state["global_step"]
            start_epoch = state["epoch"]
            logger.info(f"✅ 恢复成功: global_step={global_step}, epoch={start_epoch}")
        except Exception as e:
            logger.warning(f"⚠️ 恢复检查点失败: {e}, 从头开始训练")

    # 模型移至设备
    unet.to(device)
    unet.train()

    # 初始化 monitor (如果提供了)
    if monitor:
        monitor.update_step(
            epoch=0, total_epochs=config.num_epochs,
            step=0, global_step=global_step,
            loss=0.0, lr=config.learning_rate
        )

    logger.info(f"🚀 开始训练: {config.num_epochs} epochs, ~{steps_per_epoch} steps/epoch")

    try:
        # ===== 训练主循环 =====
        for epoch in range(start_epoch, config.num_epochs):
            pbar = tqdm(
                dataloader,
                desc=f"Epoch {epoch + 1}/{config.num_epochs}",
                unit="batch",
                leave=True
            )

            epoch_loss_sum = 0.0
            epoch_steps = 0

            for step, batch in enumerate(pbar):
                # 数据准备
                latents = batch["latents"].to(device, dtype=dtype)
                prompt_embeds = batch["prompt_embeds"].to(device, dtype=dtype)
                batch_size = latents.shape[0]

                # 加噪 (DDPM forward)
                noise = torch.randn_like(latents, device=device, dtype=dtype)
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (batch_size,), device=device
                ).long()
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # 混合精度前向传播
                with torch.autocast(device_type="cuda", dtype=dtype):
                    noise_pred = unet(
                        noisy_latents,
                        timesteps,
                        encoder_hidden_states=prompt_embeds
                    ).sample

                # 损失计算 (转为 fp32 保证数值稳定)
                loss = F.mse_loss(noise_pred.float(), noise.float())
                loss_scaled = loss / config.gradient_accumulation_steps
                loss_scaled.backward()

                # 梯度累积与优化步
                if (step + 1) % config.gradient_accumulation_steps == 0:
                    # torch.nn.utils.clip_grad_norm_(
                    #     unet.parameters(),
                    #     max_norm=config.gradient_clip_norm
                    # )
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)  # 节省显存
                    global_step += 1

                # 记录 loss
                current_loss = loss.item() * config.gradient_accumulation_steps
                epoch_loss_sum += current_loss
                epoch_steps += 1

                # 终端进度显示
                avg_loss = epoch_loss_sum / max(epoch_steps, 1)
                pbar.set_postfix({
                    "loss": f"{current_loss:.4f}",
                    "avg": f"{avg_loss:.4f}",
                    "step": global_step,
                    "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
                })

                # 🟢 通知 monitor 更新 (每个优化步)
                if monitor:
                    monitor.update_step(
                        epoch=epoch,
                        total_epochs=config.num_epochs,
                        step=step,
                        global_step=global_step,
                        loss=current_loss,
                        lr=optimizer.param_groups[0]["lr"],
                        avg_loss=avg_loss,
                        steps_per_epoch=steps_per_epoch
                    )

                # 🟢 检查点保存
                if global_step % config.checkpointing_steps == 0 and global_step > 0:
                    save_path = os.path.join(ckpt_dir, f"checkpoint-{global_step}")
                    os.makedirs(save_path, exist_ok=True)

                    # 仅保存 LoRA 权重 (safetensors 格式)
                    lora_state = {
                        k: v for k, v in unet.state_dict().items()
                        if "lora_" in k
                    }
                    save_file(lora_state, os.path.join(save_path, "lora.safetensors"))
                    torch.save(
                        optimizer.state_dict(),
                        os.path.join(save_path, "optimizer.pt")
                    )
                    torch.save(
                        {"global_step": global_step, "epoch": epoch},
                        os.path.join(save_path, "training_state.pt")
                    )
                    logger.info(f"💾 检查点已保存: {save_path}")

                    # 通知 monitor
                    if monitor:
                        monitor.update_checkpoint(save_path, global_step)

                    # 清理显存碎片
                    torch.cuda.empty_cache()
                    gc.collect()

            # ===== Epoch 结束 =====
            epoch_avg_loss = epoch_loss_sum / max(epoch_steps, 1)
            logger.info(f"✅ Epoch {epoch + 1} 完成 | Avg Loss: {epoch_avg_loss:.4f} | Global Step: {global_step}")

            if monitor:
                monitor.update_epoch_end(epoch, global_step)

        # ===== 训练完成 =====
        final_path = os.path.join(ckpt_dir, "final")
        os.makedirs(final_path, exist_ok=True)

        lora_state = {k: v for k, v in unet.state_dict().items() if "lora_" in k}
        save_file(lora_state, os.path.join(final_path, "lora.safetensors"))

        logger.info(f"🎉 训练结束! 最终 LoRA 权重: {final_path}/lora.safetensors")

        if monitor:
            monitor.mark_completed(final_path, global_step)

        return {"status": "success", "final_path": final_path, "total_steps": global_step}

    except Exception as e:
        logger.error(f"❌ 训练异常: {e}", exc_info=True)
        if monitor:
            monitor.mark_error(str(e))
        raise
    finally:
        # 可选: 训练结束后清理
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    config = TrainingLoraConfig()
    train_pipe(config)
