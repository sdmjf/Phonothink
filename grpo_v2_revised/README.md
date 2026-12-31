# PhonoThink — Revised Leakage-Free Dr.GRPO Pipeline (EMNLP Revision)

This directory contains the clean, reproducible training and evaluation code for the EMNLP revision of **PhonoThink** (*"PhonoThink: Improving Large Language Models' Reasoning on Chinese Phonological Ambiguities"*).

## Model Weights (Hugging Face)

- **Merged 16-bit Model (Step 1149)**: [`mjfmark/PhonoThink-Qwen-RL-v2-merged`](https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-merged)
- **LoRA Adapter Only (Step 1149)**: [`mjfmark/PhonoThink-Qwen-RL-v2-lora`](https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-lora)
- **SFT Base Checkpoint**: [`mjfmark/qwen2.5-7b-multi-task-learning-data2221-2epoch`](https://huggingface.co/mjfmark/qwen2.5-7b-multi-task-learning-data2221-2epoch)

## Files

| File | Description |
| --- | --- |
| `pipeline_config.json` | Verified dataset paths, column aliases, system prompt, and model IDs |
| `vram_profile.py` | Dynamic GPU VRAM tier profiler (24 GB / 40 GB / 48 GB / 80 GB+) |
| `rewards.py` | Five anti-reward-hacking phonological reasoning reward functions + unit test |
| `build_clean_data.py` | Leakage-free word-pair grouped split (`GroupShuffleSplit`) + Subtask-3 dedup + Pass@8 offline filtering |
| `train_grpo_colab.py` | VRAM-adaptive Dr.GRPO (`loss_type="dr_grpo"`) LoRA training & 16-bit merge script |
| `eval_benchmarks.py` | Unified greedy evaluation across Synthetic, CTC, ASR, and CIHP locked test sets (1,702 samples) |
| `emnlp_revision_metrics.csv` | Aggregated Table 1 & step-by-step diagnostic metrics (%) |
| `PhonoThink_GRPO_Rerun_Colab.ipynb` | Clean Colab notebook (outputs cleared) covering the full Steps 1–6 workflow |

## Quick Start

```bash
pip install unsloth unsloth_zoo vllm trl peft pypinyin scikit-learn pandas tabulate

# 1. Verify reward functions and GPU VRAM tier
python grpo_v2_revised/rewards.py
python grpo_v2_revised/vram_profile.py

# 2. Build leakage-free train/dev/locked-test splits (Pass@8 filtering)
python grpo_v2_revised/build_clean_data.py

# 3. Run Dr.GRPO training
python grpo_v2_revised/train_grpo_colab.py

# 4. Evaluate Base, SFT, and Revised RL models on the locked test set
python grpo_v2_revised/eval_benchmarks.py
```

## Main Results (`emnlp_revision_metrics.csv`)

Sentence-level restoration accuracy (`step4_sentence_acc`, %) on the leakage-free locked test set (`Synthetic`: 429, `CTC`: 684, `ASR`: 309, `CIHP`: 280):

| Model | Synthetic | CTC | ASR | CIHP |
| --- | :---: | :---: | :---: | :---: |
| Qwen2.5-7B-Instruct (Base) | 30.30 | 12.87 | 4.53 | 24.29 |
| PhonoThink-Qwen-MIX (SFT) | 31.47 | 8.19 | 5.50 | 25.71 |
| **PhonoThink-Qwen-RL (Revised, Step 1149)** | **64.57** | **23.83** | **15.21** | **35.00** |
