## EMNLP Revision Update (Leakage-Free GRPO Rerun)

To ensure strict evaluation hygiene for the EMNLP revision, we retrained **PhonoThink-Qwen-RL** with **Dr.GRPO** (final checkpoint at **Step 1149**) under strict carrier-sentence deduplication and leakage-free word-pair grouped splitting (`GroupShuffleSplit` on `error_word -> original_word` pairs). All revised data-splitting, reward, VRAM-adaptive training, and unified evaluation code is released in [`grpo_v2_revised/`](grpo_v2_revised/).

### Revised Table 1: Sentence-Level Restoration Accuracy (%)

Evaluated on the locked leakage-free test set (`Synthetic`: 429, `CTC`: 684, `ASR`: 309, `CIHP`: 280; greedy decoding, see [`grpo_v2_revised/emnlp_revision_metrics.csv`](grpo_v2_revised/emnlp_revision_metrics.csv) for full step-by-step diagnostic metrics):

| Model | Synthetic | CTC | ASR | CIHP |
| --- | :---: | :---: | :---: | :---: |
| Qwen2.5-7B-Instruct (Base) | 30.30% | 12.87% | 4.53% | 24.29% |
| PhonoThink-Qwen-MIX (SFT) | 31.47% | 8.19% | 5.50% | 25.71% |
| **PhonoThink-Qwen-RL (Revised, Step 1149)** | **64.57%** | **23.83%** | **15.21%** | **35.00%** |

### Released Model Weights (Hugging Face)

- **Merged 16-bit Model**: [https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-merged](https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-merged)
- **LoRA Adapter Only**: [https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-lora](https://huggingface.co/mjfmark/PhonoThink-Qwen-RL-v2-lora)
- **SFT Base Checkpoint**: [https://huggingface.co/mjfmark/qwen2.5-7b-multi-task-learning-data2221-2epoch](https://huggingface.co/mjfmark/qwen2.5-7b-multi-task-learning-data2221-2epoch)

---

**PhonoThink**  

We are pleased to announce that our paper, *"PhonoThink: Improving Large Language Models’ Reasoning on Chinese Phonological Ambiguities"*, has been accepted by EMNLP 2025.  

This work presents a framework designed to enhance large language models' ability to disambiguate Chinese homophones and paronyms by strengthening their phonological reasoning capabilities.  

In this repository, we provide:  
- Synthetic and real-world datasets used for Supervised Fine-Tuning (SFT)  
- Data for Reinforcement Learning from Human Feedback (RLHF) with the GRPO algorithm  
- Evaluation datasets  

Fine-tuned model checkpoints (including both SFT and GRPO-optimized versions) will be released shortly.  

Stay tuned for updates!n.
