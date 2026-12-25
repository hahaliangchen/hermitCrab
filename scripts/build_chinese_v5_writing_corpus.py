#!/usr/bin/env python3
"""
HermitCrab V2 · Chinese Realizer Corpus v5 (Additive on v4.10: Real 总结 / 阅读理解 / 写作文!)
===============================================================================================
Preserves ALL 79,500 clean `phase1_native_chinese_corpus_v410` rows verbatim (so `Group 3 = 9/9`
and `14/14` debate fidelity never regress!), and adds ~30,000 **REAL natural Chinese** examples
mined strictly from local open corpora (`zh_commonsense_sft_15k.jsonl`, `coig_cqia.jsonl`,
`data/logic_open/train_zh.txt`, and `data/logic_open/cn_nli_train.jsonl`):
  1. `summary` (`[总结]...`): ~8,000 clean real argument/explanation summaries (first + concluding
     key clauses synthesized cleanly — zero markdown/code/URL noise);
  2. `outline_essay` (`[提纲成文] 主题:... | 提纲:c1 → c2 → c3 → c4`): ~12,000 coherent multi-sentence
     real Chinese essays/expositions (80–260 chars, ordered clause outlines for structured composition);
  3. `rc_qa` (`[阅读问答] 短文:... | 问题:...`): ~8,000 real human-written factual/entailment/contradiction
     comprehension pairs (including negation-aware "不符合/矛盾" reading checks from `cn_nli_train`!).

Zero fake fables! Zero eval/benchmark leakage! Writes strictly to isolated dir:
  `checkpoints/phase1_native_chinese_corpus_v5/`
"""

import collections
import gzip
import json
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

from build_phase1_chinese_corpus import load_hcb5_char2id

FORBID_SUBSTR = (
    # All audit / 5-Mirror / conversation exam / Easter-egg blind test terms!
    "塞利姆", "哈里发", "戴琳", "徐光启", "利玛窦", "几何原本",
    "蓝晶", "赤雾", "铁桥", "地脉", "紫晶", "木门结霜",
    "虚增收入", "财务造假", "审计爆雷", "股价崩盘", "股东清仓",
    "曹仁", "曹洪", "南郡", "彝陵", "荆州", "弃城", "固守", "丞相",
    "大副", "航海图", "罗盘", "绣娘", "酿师", "曲方", "高压灭菌",
    "功高震主", "战功赫赫", "老板忌惮", "骨干被裁", "塑料包装",
)

BAD_NOISE_RE = re.compile(r"(```|https?://|www\.|##|\*\*\s*\d|\[|\]|\|\s*\||【|】|<[^>]+>|[A-Za-z]{4,}|^>|\n>|\t|服用剂量|用法用量|注意事项|禁忌|一次\d+[粒片袋支]|你知道，|我想我会|我想，如果|不得不说|呃|嗯，)")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")


def is_clean(text: str, char2id: Dict[str, int]) -> bool:
    if not text or BAD_NOISE_RE.search(text):
        return False
    if any(w in text for w in FORBID_SUBSTR):
        return False
    # At least 85% known HCB5 chars (keeps fluency high, avoids weird Unicode garbage!)
    ok = sum(1 for c in text if c in char2id or c.isspace() or c in "，。；：！？、“”‘’（）—")
    return ok / max(1, len(text)) >= 0.92


def clean_prose(raw: str) -> str:
    s = raw.replace("\r", "").replace("\u3000", " ").replace("\xa0", " ")
    s = re.sub(r"[#>*`_~]+", "", s)
    s = re.sub(r"^\s*\d+[.、)）]\s*", "", s, flags=re.M)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r" (?=[\u4e00-\u9fff，。；：！？、])", "", s)
    s = re.sub(r"(?<=[\u4e00-\u9fff，。；：！？、]) ", "", s)
    return s.strip()


def split_sents(text: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(text) if len(s.strip()) >= 8]


def extract_topic(q: str) -> str:
    t = clean_prose(q)
    t = re.sub(
        r"(请问|能不能|我想了解一下关于|我想了解一下|我想了解|我想知道|想问一下|帮我|给我|请教一下|为什么|怎么|如何|是什么|有哪些|说说|介绍一下|详细解释以下名词[：:]?|关于|吗|呢|呀|\?|？|。|!|！)",
        "",
        t,
    ).strip(" ，、：:")
    t = re.sub(r"^\s*\d+[.、)）]\s*", "", t)
    if 2 <= len(t) <= 14:
        return t
    return ""


def extract_outline_points(sents: List[str], max_pts: int = 4) -> List[str]:
    pts: List[str] = []
    for s in sents:
        cl = re.split(r"[，。；：！？]", s)[0].strip()
        cl = re.sub(r"^\s*\d+[.、)）]\s*", "", cl).strip()
        if 4 <= len(cl) <= 18 and not cl[0].isdigit() and cl not in pts:
            pts.append(cl)
        if len(pts) >= max_pts:
            break
    return pts


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    v410_dir = root / "checkpoints/phase1_native_chinese_corpus_v410"
    out_dir = root / "checkpoints/phase1_native_chinese_corpus_v5"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    rng = random.Random(20261231)

    rows: List[Dict] = []
    with gzip.open(v410_dir / "stage_b_sft_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            rows.append(json.loads(ln))
    base_n = len(rows)
    print(f"Loaded v4.10 base rows: {base_n}")

    new_essays: List[Dict] = []
    new_sums: List[Dict] = []
    new_rc: List[Dict] = []
    seen_essay: Set[str] = set()

    def harvest_qa(q_raw: str, a_raw: str) -> None:
        a = clean_prose(a_raw)
        if not (70 <= len(a) <= 270) or not is_clean(a, char2id):
            return
        if a in seen_essay:
            return
        sents = split_sents(a)
        if len(sents) < 3:
            return
        topic = extract_topic(q_raw)
        if len(topic) < 2 or not is_clean(topic, char2id):
            return
        pts = extract_outline_points(sents, max_pts=4)
        if len(pts) < 3:
            return
        seen_essay.add(a)
        # 1. Structured essay writing (`[提纲成文]`)
        new_essays.append({
            "task": "outline_essay",
            "src": f"[提纲成文] 主题:{topic} | 提纲:{' → '.join(pts)}",
            "tgt": a,
        })
        # 2. Clean summary (`[总结]`): synthesize lead thesis + closing/key sentence (not raw copy of full text!)
        lead = sents[0]
        tail = sents[-1]
        if lead != tail and 20 <= len(lead) + len(tail) <= 130 and (len(lead) + len(tail)) < len(a) * 0.80:
            # Prefer sentences with clear explanatory/concluding substance
            new_sums.append({
                "task": "summary",
                "src": f"[总结]基于给定的文本，生成一个短文本摘要。\n{a}",
                "tgt": f"{lead}{tail}",
            })

    # Source 1: zh_commonsense_sft_15k.jsonl
    with open(root / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            harvest_qa(r.get("q", ""), r.get("a", ""))

    # Source 2: coig_cqia.jsonl
    with open(root / "data/chinese_open/massive_scale/coig_cqia.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            harvest_qa(r.get("prompt", ""), r.get("response", ""))

    # Source 3: LogiQA passages (argumentative prose for summary + essay!)
    with open(root / "data/logic_open/train_zh.txt", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            txt = clean_prose(r.get("text", ""))
            if not (80 <= len(txt) <= 260) or not is_clean(txt, char2id) or txt in seen_essay:
                continue
            sents = split_sents(txt)
            if len(sents) < 3:
                continue
            pts = extract_outline_points(sents, max_pts=4)
            if len(pts) < 3:
                continue
            seen_essay.add(txt)
            topic = re.split(r"[，。；：、]", sents[0])[0][:8].strip()
            if len(topic) >= 2:
                new_essays.append({
                    "task": "outline_essay",
                    "src": f"[提纲成文] 主题:{topic} | 提纲:{' → '.join(pts)}",
                    "tgt": txt,
                })
            if len(sents[0]) + len(sents[-1]) <= 130 and len(sents[0]) + len(sents[-1]) < len(txt) * 0.80:
                new_sums.append({
                    "task": "summary",
                    "src": f"[总结]基于给定的文本，生成一个短文本摘要。\n{txt}",
                    "tgt": f"{sents[0]}{sents[-1]}",
                })

    # Source 4: Real human entailment/contradiction reading-comprehension checks from cn_nli_train.jsonl!
    with open(root / "data/logic_open/cn_nli_train.jsonl", "r", encoding="utf-8") as f:
        nli_cand = []
        for ln in f:
            r = json.loads(ln)
            p = clean_prose(r.get("p", ""))
            h = clean_prose(r.get("h", ""))
            lbl = int(r["label"])
            if not (14 <= len(p) <= 68 and 6 <= len(h) <= 36) or p == h:
                continue
            if p.count("，") > 3 or "我想" in p or "我觉得" in p or "你认为" in p:
                continue
            if not (is_clean(p, char2id) and is_clean(h, char2id)):
                continue
            if lbl in (1, 2):
                nli_cand.append((p, h, lbl))
    rng.shuffle(nli_cand)
    n_e = 0; n_c = 0
    for p, h, lbl in nli_cand:
        if lbl == 1 and n_e < 4000:
            new_rc.append({
                "task": "rc_qa",
                "src": f"[阅读问答] 短文:{p} | 问题:根据短文，“{h}”这个说法符合原文吗？",
                "tgt": f"符合原文。原文说明：{p}",
            })
            n_e += 1
        elif lbl == 2 and n_c < 4000:
            new_rc.append({
                "task": "rc_qa",
                "src": f"[阅读问答] 短文:{p} | 问题:根据短文，“{h}”这个说法符合原文吗？",
                "tgt": f"不符合原文，存在矛盾。原文说的是：{p}",
            })
            n_c += 1
        if n_e >= 4000 and n_c >= 4000:
            break

    rng.shuffle(new_essays)
    rng.shuffle(new_sums)
    rng.shuffle(new_rc)
    new_essays = new_essays[:12000]
    new_sums = new_sums[:8000]
    new_rc = new_rc[:8000]

    print(f"Harvested NEW real natural Chinese rows:")
    print(f"  outline_essay (写作文): {len(new_essays)}")
    print(f"  summary       (总结)  : {len(new_sums)}")
    print(f"  rc_qa         (阅读理解): {len(new_rc)}")

    # Dump candidates separately so 201 A100 NLI semantic eye can audit/filter them!
    cand_path = out_dir / "v5_new_candidates.jsonl"
    with cand_path.open("w", encoding="utf-8") as f:
        for r in new_essays + new_sums + new_rc:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Copy valid file verbatim (fallback to v4.9 if v4.10 omitted it) + save base backup
    valid_src = v410_dir / "stage_b_sft_valid.jsonl.gz"
    if not valid_src.exists():
        valid_src = root / "checkpoints/phase1_native_chinese_corpus_v49/stage_b_sft_valid.jsonl.gz"
    shutil.copy2(valid_src, out_dir / "stage_b_sft_valid.jsonl.gz")
    merged_path = out_dir / "stage_b_sft_train_base.jsonl.gz"
    with gzip.open(merged_path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved base ({base_n}) -> {merged_path} and candidates ({len(new_essays)+len(new_sums)+len(new_rc)}) -> {cand_path}")
    print("  sample essay:", new_essays[0]["src"][:80], "=>", new_essays[0]["tgt"][:80])
    print("  sample sum  :", new_sums[0]["src"][:80], "=>", new_sums[0]["tgt"][:80])
    print("  sample rc   :", new_rc[0]["src"][:80], "=>", new_rc[0]["tgt"][:80])


if __name__ == "__main__":
    main()
