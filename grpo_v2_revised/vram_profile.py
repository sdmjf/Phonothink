"""Dynamic GPU VRAM profiler for PhonoThink Dr.GRPO training and evaluation.

Automatically adapts per-device batch size, gradient accumulation steps,
quantization mode, and vLLM memory utilization to the available GPU VRAM while
preserving mathematical equivalence (32 effective trajectories per optimizer
step) across >=40 GB GPUs.
"""

import torch


def detect_vram_profile(
    target_effective_trajectories: int = 32,
    default_num_gens: int = 8,
) -> dict:
    """Detect current GPU VRAM tier and compute optimal batch/vLLM settings."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Please run on a CUDA-enabled GPU "
            "(or enable GPU accelerator in Colab Runtime -> Change runtime type)."
        )

    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    gpu_name = props.name
    supports_bf16 = torch.cuda.is_bf16_supported()
    num_gens = default_num_gens

    if vram_gb >= 110:
        # H200-141GB / B200: full parallel without vLLM standby swapping
        per_device_bs = 32
        profile = {
            "tier": "Ultra-VRAM (>=110GB)",
            "standby_env": "0",
            "load_in_4bit": False,
            "train_vllm_mem": 0.55,
            "eval_vllm_mem": 0.90,
            "max_num_seqs": 512,
            "enforce_eager": False,
            "prefix_caching": True,
            "generation_batch_size": 64,
        }
    elif vram_gb >= 70:
        # A100-80GB / H100-80GB: 16-bit full parallel (batch=32, grad_accum=1)
        per_device_bs = 32
        profile = {
            "tier": "High-VRAM (80GB Class)",
            "standby_env": "1",
            "load_in_4bit": False,
            "train_vllm_mem": 0.82,
            "eval_vllm_mem": 0.90,
            "max_num_seqs": 256,
            "enforce_eager": False,
            "prefix_caching": True,
            "generation_batch_size": 32,
        }
    elif vram_gb >= 45:
        # L40S / A40 / RTX 6000 Ada (48GB): 16-bit (batch=16, grad_accum=2)
        per_device_bs = 16
        profile = {
            "tier": "Mid-High VRAM (48GB Class)",
            "standby_env": "1",
            "load_in_4bit": False,
            "train_vllm_mem": 0.72,
            "eval_vllm_mem": 0.88,
            "max_num_seqs": 192,
            "enforce_eager": False,
            "prefix_caching": True,
            "generation_batch_size": 16,
        }
    elif vram_gb >= 34:
        # Standard A100-40GB: 16-bit native precision (batch=8, grad_accum=4)
        per_device_bs = 8
        profile = {
            "tier": "Standard A100 (40GB Class)",
            "standby_env": "1",
            "load_in_4bit": False,
            "train_vllm_mem": 0.65,
            "eval_vllm_mem": 0.85,
            "max_num_seqs": 128,
            "enforce_eager": False,
            "prefix_caching": True,
            "generation_batch_size": 8,
        }
    elif vram_gb >= 20:
        # L4 (22.5GB) / RTX 4090 (24GB): 4-bit QLoRA fallback to prevent OOM
        per_device_bs = 8
        profile = {
            "tier": "Compact VRAM (24GB Class - 4bit Fallback)",
            "standby_env": "1",
            "load_in_4bit": True,
            "train_vllm_mem": 0.55,
            "eval_vllm_mem": 0.84,
            "max_num_seqs": 32,
            "enforce_eager": True,
            "prefix_caching": False,
            "generation_batch_size": 8,
        }
    else:
        # T4 (15GB): smoke-test fallback
        num_gens = 4
        per_device_bs = 4
        profile = {
            "tier": "Low VRAM (<20GB Smoke-Test - 4bit Fallback)",
            "standby_env": "1",
            "load_in_4bit": True,
            "train_vllm_mem": 0.45,
            "eval_vllm_mem": 0.78,
            "max_num_seqs": 16,
            "enforce_eager": True,
            "prefix_caching": False,
            "generation_batch_size": 4,
        }

    grad_accum = max(1, target_effective_trajectories // per_device_bs)
    profile.update(
        {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "per_device_train_batch_size": per_device_bs,
            "gradient_accumulation_steps": grad_accum,
            "num_generations": num_gens,
            "bf16": supports_bf16,
            "fp16": not supports_bf16,
            "vllm_dtype": "bfloat16" if supports_bf16 else "float16",
        }
    )
    return profile


if __name__ == "__main__":
    p = detect_vram_profile()
    precision = "4-bit QLoRA (fallback)" if p["load_in_4bit"] else "16-bit bf16 LoRA (paper standard)"
    print(f"[GPU Profile] {p['gpu_name']} ({p['vram_gb']} GB) -> Tier: {p['tier']}")
    print(
        f"  Precision: {precision} | "
        f"per_device_batch: {p['per_device_train_batch_size']} | "
        f"grad_accum: {p['gradient_accumulation_steps']} | "
        f"train_vllm_mem: {p['train_vllm_mem']}"
    )
