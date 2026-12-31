"""Anti-reward-hacking multi-step reward functions for PhonoThink Dr.GRPO.

Implements five structured rewards over strict XML phonological reasoning:
  1. r_xml_format      : Strict non-overlapping tag ordering & non-empty answer
  2. r_step1_locate    : Exact minimal error-word localization in context
  3. r_step2_pinyin    : Tone-aware (and toneless partial) Pinyin conversion
  4. r_step3_candidates: Deduplicated, phonetically valid candidate generation
  5. r_step4_restore   : Exact / sentence-level restoration + faithfulness bonus
"""

import json
import re
from pathlib import Path
from pypinyin import Style, pinyin

TONE_MAP = {
    "ā": ("a", "1"), "á": ("a", "2"), "ǎ": ("a", "3"), "à": ("a", "4"),
    "ē": ("e", "1"), "é": ("e", "2"), "ě": ("e", "3"), "è": ("e", "4"),
    "ī": ("i", "1"), "í": ("i", "2"), "ǐ": ("i", "3"), "ì": ("i", "4"),
    "ō": ("o", "1"), "ó": ("o", "2"), "ǒ": ("o", "3"), "ò": ("o", "4"),
    "ū": ("u", "1"), "ú": ("u", "2"), "ǔ": ("u", "3"), "ù": ("u", "4"),
    "ǖ": ("v", "1"), "ǘ": ("v", "2"), "ǚ": ("v", "3"), "ǜ": ("v", "4"),
    "ü": ("v", ""),
}

DEFAULT_REQUIRED_TAGS = ["step1", "step2", "step3", "step4", "answer"]
DEFAULT_SYSTEM_PROMPT = (
    "你是一个精通汉语语音学与上下文语义消歧的专家。给定一个包含同音或近音错别字/谐音词的中文句子，"
    "请严格按以下五个XML标签依次完成四步推理并给出最终还原词：\n"
    "<step1>词法与语义连贯性分析，并在末尾用“错误词：XXX”明确标出最小错误词单元</step1>\n"
    "<step2>将该错误词转换为准确的汉语拼音（含声调）</step2>\n"
    "<step3>结合上下文填空属性与拼音近音扩展，生成10个不重复的近音候选词</step3>\n"
    "<step4>结合句子语境对比候选词，说明最优选择理由</step4>\n"
    "<answer>仅输出最终选定的唯一还原词</answer>"
)


def _load_config() -> dict:
    for candidate in (
        Path(__file__).resolve().parent / "pipeline_config.json",
        Path("/content/pipeline_config.json"),
    ):
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    return {}


_CFG = _load_config()
REQUIRED_TAGS = _CFG.get("required_tags", DEFAULT_REQUIRED_TAGS)
SYSTEM_PROMPT = _CFG.get("system_prompt", DEFAULT_SYSTEM_PROMPT)


def _extract_text(completion) -> str:
    if isinstance(completion, list):
        return completion[0].get("content", "") if completion else ""
    if isinstance(completion, dict):
        return completion.get("content", "")
    return str(completion)


def parse_strict_xml(text: str):
    """Parse strict ordered, non-duplicated XML reasoning tags."""
    spans, parsed = [], {}
    for tag in REQUIRED_TAGS:
        opens = list(re.finditer(rf"<{tag}>", text, re.IGNORECASE))
        closes = list(re.finditer(rf"</{tag}>", text, re.IGNORECASE))
        if len(opens) != 1 or len(closes) != 1:
            return False, {}
        s_idx, e_idx = opens[0].end(), closes[0].start()
        if s_idx >= e_idx:
            return False, {}
        spans.append((opens[0].start(), closes[0].end()))
        parsed[tag] = text[s_idx:e_idx].strip()

    for i in range(len(spans) - 1):
        if spans[i][1] > spans[i + 1][0]:
            return False, {}

    ans_tag = REQUIRED_TAGS[-1]
    ans = re.sub(r'[“”"\'。，！？\s]', "", parsed[ans_tag])
    if not ans or len(ans) > 12:
        return False, {}
    parsed["clean_answer"] = ans
    return True, parsed


def word_to_tone3_list(word: str):
    py = pinyin(word, style=Style.TONE3, neutral_tone_with_five=True)
    return [item[0].lower().replace("ü", "v") for item in py]


def normalize_pred_pinyin(raw_py: str):
    cleaned = raw_py.lower().replace("pinyin:", "").replace("拼音：", "").replace("拼音:", "")
    tokens = re.findall(r"[a-zāáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜü]+[1-5]?", cleaned)
    norm_tokens = []
    for tok in tokens:
        tone = tok[-1] if tok[-1].isdigit() else ""
        chars = []
        for ch in (tok[:-1] if tone else tok):
            if ch in TONE_MAP:
                base, t = TONE_MAP[ch]
                chars.append(base)
                if t:
                    tone = t
            else:
                chars.append(ch)
        norm_tokens.append(f"{''.join(chars)}{tone or '5'}")
    return norm_tokens


def extract_step1_error_word(step1_text: str, sentence: str) -> str:
    m = re.search(
        r'(?:错误词|目标词|提取结果|error)[：:\s]*[“"\']?([\u4e00-\u9fff]{1,8})[”"\']?',
        step1_text,
        re.I,
    )
    if m and m.group(1) in sentence:
        return m.group(1)
    quoted = re.findall(r'[“"\']([\u4e00-\u9fff]{1,8})[”"\']', step1_text)
    in_sent = [w for w in quoted if w in sentence and len(w) < len(sentence)]
    return in_sent[-1] if in_sent else ""


def r_xml_format(completions, **kwargs):
    return [0.20 if parse_strict_xml(_extract_text(c))[0] else -1.00 for c in completions]


def r_step1_locate(completions, sentence, error_word, **kwargs):
    t1 = REQUIRED_TAGS[0]
    scores = []
    for comp, sent, w_gt in zip(completions, sentence, error_word):
        ok, parsed = parse_strict_xml(_extract_text(comp))
        if not ok:
            scores.append(0.0)
            continue
        w_pred = extract_step1_error_word(parsed[t1], sent)
        if w_pred == w_gt:
            scores.append(0.30)
        elif w_pred and (w_gt in w_pred) and (len(w_pred) - len(w_gt) <= 2):
            scores.append(0.05)
        else:
            scores.append(0.0)
    return scores


def r_step2_pinyin(completions, error_word, **kwargs):
    t2 = REQUIRED_TAGS[1]
    scores = []
    for comp, w_gt in zip(completions, error_word):
        ok, parsed = parse_strict_xml(_extract_text(comp))
        if not ok:
            scores.append(0.0)
            continue
        gt_py = word_to_tone3_list(w_gt)
        pred_py = normalize_pred_pinyin(parsed[t2])
        if pred_py == gt_py:
            scores.append(0.30)
        elif [s[:-1] for s in pred_py] == [s[:-1] for s in gt_py]:
            scores.append(0.15)
        else:
            scores.append(0.0)
    return scores


def r_step3_candidates(completions, error_word, original_word, **kwargs):
    t3 = REQUIRED_TAGS[2]
    scores = []
    for comp, w_gt, y_gt in zip(completions, error_word, original_word):
        ok, parsed = parse_strict_xml(_extract_text(comp))
        if not ok:
            scores.append(0.0)
            continue
        raw_cands = [
            c for c in re.findall(r"[\u4e00-\u9fff]{1,8}", parsed[t3])
            if c != w_gt and abs(len(c) - len(y_gt)) <= 1
        ]
        uniq_cands = list(dict.fromkeys(raw_cands))
        if len(uniq_cands) < 5 or (len(uniq_cands) / max(len(raw_cands), 1)) < 0.65:
            scores.append(0.0)
            continue
        gt_toneless = [s[:-1] for s in word_to_tone3_list(w_gt)]
        phonetic_valid = sum(
            1
            for cand in uniq_cands
            if len(word_to_tone3_list(cand)) == len(gt_toneless)
            and any(
                a[:-1] == b or a[0] == b[0]
                for a, b in zip(word_to_tone3_list(cand), gt_toneless)
            )
        )
        if phonetic_valid < 3:
            scores.append(0.0)
            continue
        scores.append(0.50 if y_gt in uniq_cands else 0.10)
    return scores


def r_step4_restore(completions, sentence, error_word, original_word, **kwargs):
    t1, t3 = REQUIRED_TAGS[0], REQUIRED_TAGS[2]
    scores = []
    for comp, sent, w_gt, y_gt in zip(completions, sentence, error_word, original_word):
        ok, parsed = parse_strict_xml(_extract_text(comp))
        if not ok:
            scores.append(0.0)
            continue
        y_pred = parsed["clean_answer"]
        w_pred = extract_step1_error_word(parsed[t1], sent) or w_gt
        gold_sent = sent.replace(w_gt, y_gt, 1)
        pred_sent = sent.replace(w_pred, y_pred, 1) if w_pred in sent else ""

        if y_pred == w_gt and w_gt != y_gt:
            scores.append(-0.30)
        elif y_pred == y_gt or (pred_sent and pred_sent == gold_sent):
            step3_words = set(re.findall(r"[\u4e00-\u9fff]{1,8}", parsed[t3]))
            scores.append(2.00 + (0.30 if y_pred in step3_words else 0.0))
        else:
            scores.append(0.0)
    return scores


if __name__ == "__main__":
    t1, t2, t3, t4, ta = REQUIRED_TAGS
    good = (
        f"<{t1}>句中“阔落”不是规范词。错误词：阔落</{t1}>"
        f"<{t2}>kuò luò</{t2}>"
        f"<{t3}>阔乐、快落、酷乐、科罗、可乐、阔佬、括落、廓落</{t3}>"
        f"<{t4}>结合冰镇饮料语境，可乐最合适。</{t4}>"
        f"<{ta}>可乐</{ta}>"
    )
    hack = f"<{t1}>错误词：冰阔落</{t1}><{t1}>重复标签</{t1}><{ta}>可乐</{ta}>"
    s_args = {
        "sentence": ["冰阔落喝起来真爽！", "冰阔落喝起来真爽！"],
        "error_word": ["阔落", "阔落"],
        "original_word": ["可乐", "可乐"],
    }
    total = [
        sum(x)
        for x in zip(
            r_xml_format([good, hack]),
            r_step1_locate([good, hack], **s_args),
            r_step2_pinyin([good, hack], **s_args),
            r_step3_candidates([good, hack], **s_args),
            r_step4_restore([good, hack], **s_args),
        )
    ]
    assert abs(total[0] - 3.60) < 1e-6, f"Unexpected good score: {total[0]}"
    assert abs(total[1] - (-1.00)) < 1e-6, f"Unexpected hack score: {total[1]}"
    print(
        f"Unit test passed -> Valid reasoning score: {total[0]:.2f} (expected 3.60) | "
        f"Duplicate-tag hack score: {total[1]:.2f} (expected -1.00)"
    )
