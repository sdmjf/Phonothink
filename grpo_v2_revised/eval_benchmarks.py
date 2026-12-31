"""Unified benchmark evaluation on the locked leakage-free test set.

Evaluates Qwen2.5-7B-Instruct (Base), PhonoThink-Qwen-MIX (SFT), and
PhonoThink-Qwen-RL (Revised) with greedy decoding (temperature=0.0) across
Synthetic, CTC, ASR, and CIHP benchmarks, exporting per-sample prediction logs
and the aggregated `emnlp_revision_metrics.csv` summary table (Table 1 & Table 3).
"""

import argparse
import gc
import json
import re
from pathlib import Path

import pandas as pd
import torch

from rewards import (
    REQUIRED_TAGS,
    extract_step1_error_word,
    normalize_pred_pinyin,
    parse_strict_xml,
    word_to_tone3_list,
)
from vram_profile import detect_vram_profile


def _default_paths():
    script_dir = Path(__file__).resolve().parent
    colab_cfg = Path("/content/pipeline_config.json")
    cfg_path = script_dir / "pipeline_config.json" if (script_dir / "pipeline_config.json").exists() else colab_cfg

    drive_root_file = Path("/content/drive_root.txt")
    if drive_root_file.exists():
        drive_root = Path(drive_root_file.read_text(encoding="utf-8").strip())
        test_file = Path("/content/clean_data/locked_test.jsonl")
        eval_dir = drive_root / "eval_results"
        local_merged = Path("/content/PhonoThink-Qwen-RL-v2-merged")
    else:
        test_file = script_dir / "clean_data" / "locked_test.jsonl"
        eval_dir = script_dir / "eval_results"
        local_merged = script_dir / "PhonoThink-Qwen-RL-v2-merged"

    return cfg_path, test_file, eval_dir, local_merged


def parse_args():
    default_cfg, default_test, default_eval, default_merged = _default_paths()
    parser = argparse.ArgumentParser(description="Evaluate PhonoThink models on locked benchmarks.")
    parser.add_argument("--config", type=Path, default=default_cfg, help="Path to pipeline_config.json")
    parser.add_argument("--test-file", type=Path, default=default_test, help="Path to locked_test.jsonl")
    parser.add_argument("--eval-dir", type=Path, default=default_eval, help="Directory to save metrics CSV and predictions")
    parser.add_argument(
        "--rl-model",
        type=str,
        default=str(default_merged),
        help="Local path or Hugging Face repo ID for PhonoThink-Qwen-RL (Revised); falls back to HF merged repo if local path is missing",
    )
    return parser.parse_args()


def fallback_extract_answer(raw_text: str):
    ok, parsed = parse_strict_xml(raw_text)
    if ok:
        return parsed["clean_answer"], parsed
    ans_tag = REQUIRED_TAGS[-1]
    m = re.search(rf"<{ans_tag}>(.*?)</{ans_tag}>", raw_text, re.S | re.I)
    if m:
        return re.sub(r'[“”"\'。，！？\s]', "", m.group(1).strip()), None
    quoted = re.findall(r'[“"\']([\u4e00-\u9fff]{1,8})[”"\']', raw_text)
    return (quoted[-1] if quoted else ""), None


def evaluate_single_model(
    tag: str,
    model_path: str,
    test_items: list,
    hw: dict,
    eval_dir: Path,
    fallback_hf: str,
) -> list:
    from vllm import LLM, SamplingParams

    if (model_path.startswith("/") or model_path.startswith(".")) and not Path(model_path).exists():
        print(f"Local model path {model_path} not found; falling back to Hugging Face repo: {fallback_hf}")
        model_path = fallback_hf

    print(f"\n>>> Evaluating: {tag} ({model_path}) | Tier: {hw['tier']}")
    llm_kwargs = dict(
        model=model_path,
        dtype=hw["vllm_dtype"],
        gpu_memory_utilization=hw["eval_vllm_mem"],
        max_model_len=2048,
        max_num_seqs=hw["max_num_seqs"],
        enforce_eager=hw["enforce_eager"],
        enable_prefix_caching=hw["prefix_caching"],
    )
    if hw["vram_gb"] < 20:
        llm_kwargs["quantization"] = "bitsandbytes"
        llm_kwargs["load_format"] = "bitsandbytes"

    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()

    prompts = [
        tok.apply_chat_template(x["prompt"], tokenize=False, add_generation_prompt=True)
        for x in test_items
    ]
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=960))

    t1, t2, t3 = REQUIRED_TAGS[0], REQUIRED_TAGS[1], REQUIRED_TAGS[2]
    rows = []
    for item, out in zip(test_items, outs):
        raw = out.outputs[0].text
        y_pred, parsed = fallback_extract_answer(raw)
        sent, w_gt, y_gt = item["sentence"], item["error_word"], item["original_word"]
        gold_sent = sent.replace(w_gt, y_gt, 1)

        w_pred = extract_step1_error_word(parsed[t1], sent) if parsed else ""
        pred_sent = (
            sent.replace(w_pred or w_gt, y_pred, 1)
            if (w_pred or w_gt) in sent and y_pred
            else ""
        )

        exact_acc = int(y_pred == y_gt)
        sent_acc = int(y_pred == y_gt or (bool(pred_sent) and pred_sent == gold_sent))

        s1_exact = int(w_pred == w_gt)
        s2_exact = (
            int(normalize_pred_pinyin(parsed[t2]) == word_to_tone3_list(w_gt))
            if parsed
            else 0
        )
        s3_cands = set(re.findall(r"[\u4e00-\u9fff]{1,8}", parsed[t3])) if parsed else set()
        s3_recall = int(y_gt in s3_cands and len(s3_cands) >= 5)

        rows.append(
            {
                "model": tag,
                "source": item["source"],
                "id": item["id"],
                "xml_valid": int(parsed is not None),
                "step1_locate_acc": s1_exact,
                "step2_pinyin_acc": s2_exact,
                "step3_cand_recall": s3_recall,
                "step4_exact_acc": exact_acc,
                "step4_sentence_acc": sent_acc,
                "pred_word": y_pred,
                "gold_word": y_gt,
                "raw_output": raw,
            }
        )

    safe_name = re.sub(r"[^a-zA-Z0-9_]+", "_", tag)
    pd.DataFrame(rows).to_json(
        eval_dir / f"preds_{safe_name}.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


def main():
    args = parse_args()
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    eval_dir = args.eval_dir
    eval_dir.mkdir(parents=True, exist_ok=True)
    hw = detect_vram_profile()

    fallback_hf = cfg.get("hf_merged_repo", cfg.get("hf_backup_repo", "mjfmark/PhonoThink-Qwen-RL-v2") + "-merged")
    models_to_eval = [
        ("Qwen2.5-7B-Instruct (Base)", "Qwen/Qwen2.5-7B-Instruct"),
        ("PhonoThink-Qwen-MIX (SFT)", cfg["sft_base_model"]),
        ("PhonoThink-Qwen-RL (Revised)", args.rl_model),
    ]

    test_items = [
        json.loads(line)
        for line in args.test_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    all_rows = []
    for tag, path in models_to_eval:
        all_rows.extend(
            evaluate_single_model(tag, path, test_items, hw, eval_dir, fallback_hf)
        )

    df = pd.DataFrame(all_rows)
    summary = (
        df.groupby(["source", "model"])[
            [
                "xml_valid",
                "step1_locate_acc",
                "step2_pinyin_acc",
                "step3_cand_recall",
                "step4_exact_acc",
                "step4_sentence_acc",
            ]
        ]
        .mean()
        .mul(100)
        .round(2)
        .reset_index()
    )
    print("\n================ EMNLP Revision Benchmark Summary (%) ================")
    print(summary.to_markdown(index=False))
    csv_path = eval_dir / "emnlp_revision_metrics.csv"
    summary.to_csv(csv_path, index=False)
    print(f"\nSaved metrics summary and per-sample predictions to: {eval_dir}")


if __name__ == "__main__":
    main()
