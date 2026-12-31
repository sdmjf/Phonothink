"""Leakage-free data splitting and Pass@8 four-bucket offline filtering.

Constructs strictly deduplicated train/dev/locked-test splits for PhonoThink:
  1. Removes any Synthetic test carrier sentences overlapping Subtask-3 SFT data.
  2. Splits authentic benchmarks (CTC, ASR, CIHP) by (error_word -> original_word)
     pairs using GroupShuffleSplit (20% RL candidate pool / 80% locked test) and
     removes any residual sentence-skeleton overlaps.
  3. Runs vLLM Pass@8 sampling with the SFT base model to partition RL candidates
     into Boundary / Bridge / Anchor / Dropped buckets.
  4. Saves grpo_train.jsonl, grpo_dev.jsonl, locked_test.jsonl, and SHA-256 manifest.
"""

import argparse
import hashlib
import json
import random
import re
import tarfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from rewards import (
    REQUIRED_TAGS,
    SYSTEM_PROMPT,
    extract_step1_error_word,
    parse_strict_xml,
)
from vram_profile import detect_vram_profile

SEED = 42


def _default_paths():
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    colab_cfg = Path("/content/pipeline_config.json")
    cfg_path = script_dir / "pipeline_config.json" if (script_dir / "pipeline_config.json").exists() else colab_cfg

    repo_data = repo_root / "PhonoThink_data"
    if not repo_data.exists() and Path("/content/Phonothink/PhonoThink_data").exists():
        repo_data = Path("/content/Phonothink/PhonoThink_data")

    drive_root_file = Path("/content/drive_root.txt")
    if drive_root_file.exists():
        drive_root = Path(drive_root_file.read_text(encoding="utf-8").strip())
        out_dir = Path("/content/clean_data")
        locked_tar = drive_root / "clean_splits" / "phonothink_locked_v2.tar.gz"
    else:
        out_dir = script_dir / "clean_data"
        locked_tar = out_dir / "phonothink_locked_v2.tar.gz"

    return cfg_path, repo_data, out_dir, locked_tar


def pick_field(row: dict, candidates: list) -> str:
    for k in candidates:
        if k in row and row[k] is not None and pd.notna(row[k]) and str(row[k]).strip():
            return str(row[k]).strip()
    raise KeyError(f"Could not match any of {candidates} in row keys {list(row.keys())}")


def _read_table(path: Path) -> list:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix in (".csv", ".tsv"):
        return pd.read_csv(path, sep="\t" if path.suffix == ".tsv" else ",").to_dict("records")
    if path.suffix == ".xlsx":
        return pd.read_excel(path).to_dict("records")
    raise ValueError(f"Unsupported dataset format: {path}")


def load_records(repo_data: Path, rel_path: str, source_name: str, col_aliases: dict) -> list:
    raw = _read_table(repo_data / rel_path)
    cleaned = []
    for idx, r in enumerate(raw):
        sent = pick_field(r, col_aliases["sentence"])
        err = pick_field(r, col_aliases["error_word"])
        orig = pick_field(r, col_aliases["original_word"])
        if err in sent or "____" in sent:
            cleaned.append(
                {
                    "id": f"{source_name}_{idx}",
                    "source": source_name,
                    "sentence": sent,
                    "error_word": err,
                    "original_word": orig,
                }
            )
    return cleaned


def load_subtask3_skeletons(repo_data: Path, rel_path: str, col_aliases: dict) -> set:
    """Load carrier-sentence skeletons from Subtask-3 cloze training data."""
    raw = _read_table(repo_data / rel_path)
    skeletons = set()
    word_aliases = ["word"] + [k for k in col_aliases["original_word"] if k != "word"]
    for r in raw:
        sent = pick_field(r, col_aliases["sentence"])
        word = pick_field(r, word_aliases)
        restored = re.sub(r"_+", word, sent)
        skeletons.add(norm_skeleton(restored))
    return skeletons


def norm_skeleton(s: str) -> str:
    return re.sub(r"[\s\W_]+", "", s)


def group_split(records: list, train_ratio: float = 0.20, seed: int = SEED):
    groups = [f"{r['error_word']}->{r['original_word']}" for r in records]
    gss = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    tr_idx, te_idx = next(gss.split(records, groups=groups))
    return [records[i] for i in tr_idx], [records[i] for i in te_idx]


def attach_prompt(item: dict) -> dict:
    return {
        **item,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"请分析并还原以下句子中的谐音/近音词：\n{item['sentence']}"},
        ],
    }


def save_jsonl(path: Path, items: list):
    with path.open("w", encoding="utf-8") as f:
        for x in items:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def parse_args():
    default_cfg, default_repo_data, default_out_dir, default_tar = _default_paths()
    parser = argparse.ArgumentParser(description="Build leakage-free GRPO train/dev/test splits.")
    parser.add_argument("--config", type=Path, default=default_cfg, help="Path to pipeline_config.json")
    parser.add_argument("--repo-data", type=Path, default=default_repo_data, help="Path to PhonoThink_data/")
    parser.add_argument("--out-dir", type=Path, default=default_out_dir, help="Output directory for JSONL splits")
    parser.add_argument("--locked-tar", type=Path, default=default_tar, help="Archive path to lock/restore splits")
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore existing locked archive and rebuild")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed (default: 42)")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    data_files = cfg["data_files"]
    col_aliases = cfg["col_aliases"]
    force_rebuild = args.force_rebuild or cfg.get("force_rebuild_data", False)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    locked_tar = args.locked_tar

    if locked_tar and locked_tar.exists() and not force_rebuild:
        print(f"Found locked split archive {locked_tar}; extracting to {out_dir} ...")
        with tarfile.open(locked_tar, "r:gz") as tar:
            tar.extractall(out_dir)
        for f in sorted(out_dir.glob("*.jsonl")):
            cnt = sum(1 for _ in f.open(encoding="utf-8"))
            print(f"  - {f.name}: {cnt} samples")
        return

    hw = detect_vram_profile()
    print(f"[Pass@8 VRAM Config] {hw['gpu_name']} ({hw['vram_gb']} GB) -> {hw['tier']}")

    sub3_skel = set()
    if data_files.get("subtask3"):
        sub3_skel = load_subtask3_skeletons(args.repo_data, data_files["subtask3"], col_aliases)

    if data_files["synthetic_rl"] == data_files["synthetic_test"]:
        syn_all = load_records(args.repo_data, data_files["synthetic_rl"], "Synthetic", col_aliases)
        syn_rl_pool, syn_test = group_split(syn_all, train_ratio=0.80, seed=args.seed)
    else:
        syn_rl_pool = load_records(args.repo_data, data_files["synthetic_rl"], "Synthetic", col_aliases)
        syn_test = load_records(args.repo_data, data_files["synthetic_test"], "Synthetic", col_aliases)

    if sub3_skel:
        before = len(syn_test)
        syn_test = [
            x
            for x in syn_test
            if norm_skeleton(x["sentence"].replace(x["error_word"], x["original_word"], 1))
            not in sub3_skel
        ]
        print(f"Synthetic Test carrier-sentence dedup vs Subtask-3: {before} -> {len(syn_test)}")

    auth_rl_pool, locked_tests = [], list(syn_test)
    for key, label in [("ctc", "CTC"), ("asr", "ASR"), ("cihp", "CIHP")]:
        if not data_files.get(key):
            continue
        recs = load_records(args.repo_data, data_files[key], label, col_aliases)
        rl_20, test_80 = group_split(recs, train_ratio=0.20, seed=args.seed)
        rl_sents = {norm_skeleton(x["sentence"]) for x in rl_20}
        test_80 = [x for x in test_80 if norm_skeleton(x["sentence"]) not in rl_sents]
        auth_rl_pool.extend(rl_20)
        locked_tests.extend(test_80)
        print(f"[{label}] 20% RL pool: {len(rl_20)} | 80% locked test: {len(test_80)}")

    from vllm import LLM, SamplingParams

    sft_id = cfg["sft_base_model"]
    llm_kwargs = dict(
        model=sft_id,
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

    all_candidates = syn_rl_pool + auth_rl_pool
    prompts = [
        tok.apply_chat_template(
            attach_prompt(x)["prompt"], tokenize=False, add_generation_prompt=True
        )
        for x in all_candidates
    ]
    outputs = llm.generate(
        prompts, SamplingParams(n=8, temperature=0.9, top_p=0.95, max_tokens=900)
    )

    t1, t3 = REQUIRED_TAGS[0], REQUIRED_TAGS[2]
    kept_syn, kept_auth = [], []
    stats = {"boundary": 0, "bridge": 0, "anchor": 0, "dropped": 0}
    for item, out in zip(all_candidates, outputs):
        s4_hits, s3_rec, s1_hits = 0, 0, 0
        gold_sent = item["sentence"].replace(item["error_word"], item["original_word"], 1)
        for seq in out.outputs:
            ok, parsed = parse_strict_xml(seq.text)
            if not ok:
                continue
            w_pred = extract_step1_error_word(parsed[t1], item["sentence"])
            y_pred = parsed["clean_answer"]
            pred_sent = item["sentence"].replace(w_pred, y_pred, 1) if w_pred else ""
            if y_pred == item["original_word"] or pred_sent == gold_sent:
                s4_hits += 1
            if w_pred == item["error_word"]:
                s1_hits += 1
            if item["original_word"] in parsed[t3]:
                s3_rec += 1

        keep = False
        if 1 <= s4_hits <= 6:
            keep, stats["boundary"] = True, stats["boundary"] + 1
        elif s4_hits == 0 and (s3_rec >= 1 or s1_hits >= 2):
            keep, stats["bridge"] = True, stats["bridge"] + 1
        elif s4_hits >= 7 and random.random() < 0.18:
            keep, stats["anchor"] = True, stats["anchor"] + 1
        else:
            stats["dropped"] += 1

        if keep:
            (kept_syn if item["source"] == "Synthetic" else kept_auth).append(attach_prompt(item))

    print("Pass@8 filtering bucket distribution:", stats)

    random.shuffle(kept_syn)
    random.shuffle(kept_auth)
    dev_auth_n = min(80, max(15, len(kept_auth) // 5)) if kept_auth else 0
    dev_syn_n = min(120, max(25, len(kept_syn) // 10)) if kept_syn else 0

    grpo_dev = kept_auth[:dev_auth_n] + kept_syn[:dev_syn_n]
    grpo_train = (kept_auth[dev_auth_n:] * 3) + kept_syn[dev_syn_n:]
    random.shuffle(grpo_train)

    locked_tests_prompted = [attach_prompt(x) for x in locked_tests]

    save_jsonl(out_dir / "grpo_train.jsonl", grpo_train)
    save_jsonl(out_dir / "grpo_dev.jsonl", grpo_dev)
    save_jsonl(out_dir / "locked_test.jsonl", locked_tests_prompted)

    manifest = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in sorted(out_dir.glob("*.jsonl"))
    }
    (out_dir / "manifest_sha256.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    if locked_tar:
        locked_tar.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(locked_tar, "w:gz") as tar:
            for f in sorted(out_dir.iterdir()):
                if f.resolve() != locked_tar.resolve():
                    tar.add(f, arcname=f.name)
        print(f"Locked split archive saved to: {locked_tar}")

    print(
        f"Split counts -> Train={len(grpo_train)}, Dev={len(grpo_dev)}, "
        f"LockedTest={len(locked_tests_prompted)}"
    )


if __name__ == "__main__":
    main()
