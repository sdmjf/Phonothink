"""VRAM-adaptive Dr.GRPO training script for PhonoThink (EMNLP 2025 revision).

Trains LoRA adapters on top of the PhonoThink SFT checkpoint using Unsloth +
TRL GRPOTrainer with `loss_type="dr_grpo"`, five anti-reward-hacking phonological
rewards, automatic checkpoint resumption, and 16-bit merged weight export.
"""

import argparse
import inspect
import json
import os
from pathlib import Path

from vram_profile import detect_vram_profile


def _default_paths():
    script_dir = Path(__file__).resolve().parent
    colab_cfg = Path("/content/pipeline_config.json")
    cfg_path = script_dir / "pipeline_config.json" if (script_dir / "pipeline_config.json").exists() else colab_cfg

    drive_root_file = Path("/content/drive_root.txt")
    if drive_root_file.exists():
        drive_root = Path(drive_root_file.read_text(encoding="utf-8").strip())
        data_dir = Path("/content/clean_data")
        ckpt_dir = drive_root / "checkpoints"
        merged_dir = Path("/content/PhonoThink-Qwen-RL-v2-merged")
    else:
        data_dir = script_dir / "clean_data"
        ckpt_dir = script_dir / "checkpoints"
        merged_dir = script_dir / "PhonoThink-Qwen-RL-v2-merged"

    return cfg_path, data_dir, ckpt_dir, merged_dir


def parse_args():
    default_cfg, default_data, default_ckpt, default_merged = _default_paths()
    parser = argparse.ArgumentParser(description="Train PhonoThink with VRAM-adaptive Dr.GRPO.")
    parser.add_argument("--config", type=Path, default=default_cfg, help="Path to pipeline_config.json")
    parser.add_argument("--data-dir", type=Path, default=default_data, help="Directory with grpo_train/dev.jsonl")
    parser.add_argument("--output-dir", type=Path, default=default_ckpt, help="Checkpoint output directory")
    parser.add_argument("--merged-dir", type=Path, default=default_merged, help="Local path to save merged 16-bit model")
    parser.add_argument("--push-to-hub", action="store_true", help="Push checkpoints and merged weights to Hugging Face Hub")
    parser.add_argument("--hub-private", action="store_true", help="Create Hub repos as private when pushing")
    return parser.parse_args()


def build_safe_grpo_config(grpo_config_cls, **kwargs):
    valid_params = set(inspect.signature(grpo_config_cls.__init__).parameters.keys())
    filtered = {k: v for k, v in kwargs.items() if k in valid_params}
    dropped = set(kwargs.keys()) - set(filtered.keys())
    if dropped:
        print(f"[TRL Compatibility] Ignored unsupported GRPOConfig parameters: {sorted(dropped)}")
    return grpo_config_cls(**filtered)


def main():
    args = parse_args()

    # Must detect VRAM profile and configure UNSLOTH_VLLM_STANDBY before importing unsloth.
    hw = detect_vram_profile(target_effective_trajectories=32, default_num_gens=8)
    if hw["standby_env"] == "1":
        os.environ["UNSLOTH_VLLM_STANDBY"] = "1"
    else:
        os.environ.pop("UNSLOTH_VLLM_STANDBY", None)

    from datasets import load_dataset
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer
    from unsloth import FastLanguageModel

    from rewards import (
        r_step1_locate,
        r_step2_pinyin,
        r_step3_candidates,
        r_step4_restore,
        r_xml_format,
    )

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    sft_base_model = cfg["sft_base_model"]
    hf_backup_repo = cfg.get("hf_backup_repo", "mjfmark/PhonoThink-Qwen-RL-v2")
    ckpt_dir = str(args.output_dir)
    merged_dir = str(args.merged_dir)

    print(f"=== [Dynamic VRAM Config] {hw['gpu_name']} ({hw['vram_gb']} GB) -> {hw['tier']} ===")
    print(
        f"  load_in_4bit={hw['load_in_4bit']} | standby={hw['standby_env']} | "
        f"per_device_batch={hw['per_device_train_batch_size']} | grad_accum={hw['gradient_accumulation_steps']} | "
        f"effective_trajectories={hw['per_device_train_batch_size'] * hw['gradient_accumulation_steps']}"
    )
    if hw["load_in_4bit"]:
        print(
            "  [Note] GPU VRAM < 34 GB: enabled 4-bit QLoRA fallback. "
            "Use a >=40 GB GPU for exact 16-bit paper reproduction."
        )

    Path(ckpt_dir).mkdir(parents=True, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=sft_base_model,
        max_seq_length=1536,
        load_in_4bit=hw["load_in_4bit"],
        fast_inference=True,
        max_lora_rank=16,
        gpu_memory_utilization=hw["train_vllm_mem"],
    )

    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    dataset = load_dataset(
        "json",
        data_files={
            "train": str(args.data_dir / "grpo_train.jsonl"),
            "validation": str(args.data_dir / "grpo_dev.jsonl"),
        },
    )

    training_args = build_safe_grpo_config(
        GRPOConfig,
        output_dir=ckpt_dir,
        loss_type="dr_grpo",
        scale_rewards=False,
        epsilon=0.20,
        epsilon_high=0.28,
        beta=0.01,
        learning_rate=1e-5,
        optim="adamw_8bit",
        lr_scheduler_type="cosine",
        warmup_ratio=0.10,
        num_train_epochs=1,
        per_device_train_batch_size=hw["per_device_train_batch_size"],
        per_device_eval_batch_size=hw["per_device_train_batch_size"],
        gradient_accumulation_steps=hw["gradient_accumulation_steps"],
        generation_batch_size=hw["generation_batch_size"],
        num_generations=hw["num_generations"],
        temperature=0.9,
        max_prompt_length=512,
        max_completion_length=960,
        mask_truncated_completions=True,
        bf16=hw["bf16"],
        fp16=hw["fp16"],
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=60,
        save_strategy="steps",
        save_steps=30,
        save_total_limit=6,
        push_to_hub=args.push_to_hub,
        hub_model_id=hf_backup_repo if args.push_to_hub else None,
        hub_private_repo=args.hub_private,
        hub_strategy="every_save",
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[
            r_xml_format,
            r_step1_locate,
            r_step2_pinyin,
            r_step3_candidates,
            r_step4_restore,
        ],
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
    )

    last_ckpt = get_last_checkpoint(ckpt_dir)
    if last_ckpt is not None:
        print(f"Resuming training from checkpoint: {last_ckpt}")
        trainer.train(resume_from_checkpoint=last_ckpt)
    else:
        print("Starting VRAM-adaptive Dr.GRPO training from scratch...")
        trainer.train()

    final_lora_dir = os.path.join(ckpt_dir, "final_lora_adapter")
    model.save_pretrained(final_lora_dir)
    tokenizer.save_pretrained(final_lora_dir)

    model.save_pretrained_merged(merged_dir, tokenizer, save_method="merged_16bit")
    if args.push_to_hub:
        merged_repo = cfg.get("hf_merged_repo", hf_backup_repo + "-merged")
        model.push_to_hub_merged(
            merged_repo, tokenizer, save_method="merged_16bit", private=args.hub_private
        )
        print(f"Training complete! LoRA saved to {final_lora_dir} | Merged model pushed to {merged_repo}")
    else:
        print(f"Training complete! LoRA saved to {final_lora_dir} | Merged 16-bit model saved to {merged_dir}")


if __name__ == "__main__":
    main()
