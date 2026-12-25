#!/usr/bin/env python3
"""
HermitCrab V2 · Real Natural Chinese Reasoning Corpus Builder v6 (Zero Fake Fables!)
====================================================================================
Mines genuine, human-written Chinese reasoning data strictly from local open corpora:
  - `data/logic_open/cn_nli_train.jsonl` (442,220 real entail / neutral / contradict pairs!)
  - `data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl` (78,592 real Chinese sentences!)
  - `data/logic_open/train_zh.txt` (12,750 real LogiQA passages!)

Writes strictly to isolated directory `checkpoints/real_chinese_reasoning_v6/`:
  1. `real_causal_pairs.jsonl`:
     Genuine real-world causal (`L->R` + `R->L` attributed) + negated/non-causal descriptive
     sentences (`0%` synthetic Frankenstein fables, `0%` negated positive leakage, `0%` false
     compound hits like `打造成`/`起源于`/`营造`).
  2. `real_nli_triples.jsonl`:
     Balanced real `(premise, hypothesis, label)` subset (`entail=1 / neutral=0 / contradict=2`)
     for training a genuine **semantic entailment / contradiction / polarity** axis on real
     human Chinese instead of 86 fake fables!
  3. `implicit_qdir_pairs.jsonl`:
     Copied read-only from `v3` (`10/10` verified).

Strict zero-leakage guard: blocks ALL 5-Mirror, `audit_memorization_vs_reasoning`,
`exp_gated_process_verify`, AND the New Three Kingdoms `曹仁弃城` easter-egg blind test!
"""

import collections
import json
import random
import re
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

from build_implicit_reasoning_corpus import EXAM_FORBID_WORDS, is_safe
from build_phase1_chinese_corpus import load_hcb5_char2id

EXTRA_FORBID: Set[str] = {
    # New Three Kingdoms easter-egg blind test (NEVER leak!)
    "曹仁", "曹洪", "南郡", "彝陵", "荆州", "弃城", "固守", "丞相", "发不出救兵",
    # `exp_gated_process_verify` held-out sentences
    "功高震主", "战功赫赫", "皇帝", "将领", "大殿", "议事", "业绩突出", "老板忌惮",
    "骨干被裁", "功劳很大", "皇帝信赖", "大臣受罚", "高压灭菌", "气压", "沸点",
    "酒坊", "酿师", "曲方", "跳绳", "操场", "蓝晶", "赤雾", "铁桥", "地脉",
    "虚增收入", "财务造假", "审计爆雷", "股价崩盘", "股东清仓", "山路塌方", "农作物减产",
}

NEG_PREFIX_RE = re.compile(r"(不|没|未|并非|并不是|绝非|无须|无需|别|不要|难以|很难|不会|不能|没有|未必|不一定).{0,4}$")
BAD_COMPOUND_RE = re.compile(r"(打造成|塑造成|改造成|建造成|制造成|构造成|起源于|发源于|营造|酿造|打造|创造|造假|造成影响)")
FWD_RE = re.compile(r"^(.{2,14}?)(?:会|容易|必然|直接|往往|可能|从而|进而|最终|随后)?(导致|引发|造成|引起|促使|带来|触发)(?:了|出)?(.{2,14})$")
REV_RE = re.compile(r"^(.{2,14}?)(?:之所以.{0,6})?(是因为|源于|源自|来源于|归因于|全因|起因于)(.{2,14})$")
BG_RE = re.compile(r"^(.{2,12}?)[和与跟](.{2,12}?)(?:在|摆在|放|站|坐|走|聊|看|讨论|一起|同时|并列|旁边|之间|同样|都是|各有)(.{0,12})$")
ANY_CAUSAL_CUE_RE = re.compile(r"(导致|引发|造成|引起|促使|因为|由于|因此|所以|如果|只要|只有|除非|源于|源自|从而|进而|必然|结果|使得|以致|故而|既然)")
ZH_CLEAN_RE = re.compile(r"^[\u4e00-\u9fff，。、；：！？“”‘’（）]+$")


def clean_ok(text: str, char2id: Dict[str, int]) -> bool:
    if not text or not ZH_CLEAN_RE.match(text):
        return False
    if any(w in text for w in EXTRA_FORBID):
        return False
    return is_safe(text, char2id)


def strip_clause_edges(s: str) -> str:
    return s.strip(" ，。、；：！？“”‘’（）,.!?;:")


def extract_real_causal_and_bg(
    root: Path,
    char2id: Dict[str, int],
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    seen_text: Set[str] = set()
    fwd_rows: List[Dict] = []
    rev_rows: List[Dict] = []
    bg_rows: List[Dict] = []

    def consider_sentence(raw: str, source: str) -> None:
        s = strip_clause_edges(raw)
        if not (7 <= len(s) <= 34) or s in seen_text:
            return
        if not clean_ok(s, char2id):
            return
        # Check forward causal (strictly reject negated cues and false compounds like `打造成`!)
        m = FWD_RE.match(s)
        if m and not BAD_COMPOUND_RE.search(s):
            left, op, right = strip_clause_edges(m.group(1)), m.group(2), strip_clause_edges(m.group(3))
            if (
                2 <= len(left) <= 10
                and 2 <= len(right) <= 10
                and "，" not in op
                and not NEG_PREFIX_RE.search(left)
                and not left.endswith(("不", "没", "未", "非", "别"))
                and left not in right
                and right not in left
                and s.find(left) >= 0
                and s.find(right) >= 0
            ):
                seen_text.add(s)
                fwd_rows.append({"kind": "causal", "dir": "L->R", "text": s, "src": left, "dst": right, "op": op, "source": source})
                return
        # Check reversed causal attribution (`B是因为A` / `B源于A` -> `src=A, dst=B`!)
        m = REV_RE.match(s)
        if m and not BAD_COMPOUND_RE.search(s):
            left, op, right = strip_clause_edges(m.group(1)), m.group(2), strip_clause_edges(m.group(3))
            if (
                2 <= len(left) <= 10
                and 2 <= len(right) <= 10
                and not NEG_PREFIX_RE.search(left)
                and not left.endswith(("不", "没", "未", "非", "别", "只", "就"))
                and left not in right
                and right not in left
                and s.find(left) >= 0
                and s.find(right) >= 0
            ):
                seen_text.add(s)
                rev_rows.append({"kind": "causal", "dir": "R->L", "text": s, "src": right, "dst": left, "op": op, "source": source})
                return
        # Check genuinely non-causal descriptive/spatial/co-activity sentences!
        if not ANY_CAUSAL_CUE_RE.search(s):
            m = BG_RE.match(s)
            if m:
                left, right = strip_clause_edges(m.group(1)), strip_clause_edges(m.group(2))
                if (
                    2 <= len(left) <= 8
                    and 2 <= len(right) <= 8
                    and left not in right
                    and right not in left
                    and s.find(left) >= 0
                    and s.find(right) >= 0
                ):
                    seen_text.add(s)
                    bg_rows.append({"kind": "bg", "text": s, "a": left, "b": right, "source": source})

    # Source 1: `cn_nli_train.jsonl` (442k real Chinese sentences!)
    with open(root / "data/logic_open/cn_nli_train.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            for key in ("p", "h"):
                for seg in re.split(r"[。！？；\n]", r.get(key, "")):
                    consider_sentence(seg, "cn_nli")

    # Source 2: `zh_commonsense_sft_15k.jsonl` (15k real commonsense explanations!)
    with open(root / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            for seg in re.split(r"[。！？；\n]", r.get("a", "")):
                consider_sentence(seg, "zh_cs")

    # Source 3: `train_zh.txt` (LogiQA real Chinese reasoning passages!)
    with open(root / "data/logic_open/train_zh.txt", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            for seg in re.split(r"[。！？；\n]", r.get("text", "")):
                consider_sentence(seg, "logiqa")

    return fwd_rows, rev_rows, bg_rows


def extract_real_nli_triples(
    root: Path,
    char2id: Dict[str, int],
    per_label: int = 20000,
    seed: int = 20261230,
) -> List[Dict]:
    rng = random.Random(seed)
    buckets: Dict[int, List[Dict]] = {0: [], 1: [], 2: []}
    with open(root / "data/logic_open/cn_nli_train.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            lbl = int(r["label"])
            p = strip_clause_edges(r.get("p", ""))
            h = strip_clause_edges(r.get("h", ""))
            if not (6 <= len(p) <= 48 and 4 <= len(h) <= 32):
                continue
            if not (clean_ok(p, char2id) and clean_ok(h, char2id)):
                continue
            if p == h:
                continue
            buckets[lbl].append({"p": p, "h": h, "label": lbl, "src": r.get("src", "nli")})
    out: List[Dict] = []
    for lbl in (0, 1, 2):
        rng.shuffle(buckets[lbl])
        out.extend(buckets[lbl][:per_label])
    rng.shuffle(out)
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/real_chinese_reasoning_v6"
    out_dir.mkdir(parents=True, exist_ok=True)
    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")

    fwd, rev, bg = extract_real_causal_and_bg(root, char2id)
    print(f"Mined REAL unique sentences: fwd={len(fwd)} | rev={len(rev)} | bg={len(bg)}")
    print("  sample FWD:", [r["text"] for r in fwd[:3]])
    print("  sample REV:", [r["text"] for r in rev[:3]])
    print("  sample BG :", [r["text"] for r in bg[:3]])

    rng = random.Random(20261230)
    rng.shuffle(fwd)
    rng.shuffle(rev)
    rng.shuffle(bg)

    # Strictly balance bg `L->R` and `R->L` 50/50!
    causal_rows: List[Dict] = []
    for r in fwd:
        causal_rows.append({"kind": "causal", "text": r["text"], "src": r["src"], "dst": r["dst"], "source": r["source"]})
    for r in rev:
        causal_rows.append({"kind": "causal", "text": r["text"], "src": r["src"], "dst": r["dst"], "source": r["source"]})
    for idx, r in enumerate(bg):
        a, b = r["a"], r["b"]
        pa, pb = r["text"].find(a), r["text"].find(b)
        if idx % 2 == 0:
            src, dst = (a, b) if pa < pb else (b, a)
        else:
            src, dst = (b, a) if pa < pb else (a, b)
        causal_rows.append({"kind": "bg", "text": r["text"], "src": src, "dst": dst, "source": r["source"]})
    rng.shuffle(causal_rows)

    with open(out_dir / "real_causal_pairs.jsonl", "w", encoding="utf-8") as f:
        for r in causal_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    nli = extract_real_nli_triples(root, char2id, per_label=20000)
    with open(out_dir / "real_nli_triples.jsonl", "w", encoding="utf-8") as f:
        for r in nli:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    shutil.copy2(
        root / "checkpoints/implicit_reasoning_corpus_v3/implicit_qdir_pairs.jsonl",
        out_dir / "implicit_qdir_pairs.jsonl",
    )

    cnt = collections.Counter()
    for r in causal_rows:
        s = r["text"]
        pa, pb = s.find(r["src"]), s.find(r["dst"])
        if pa >= 0 and pb >= 0:
            cnt[(r["kind"], "L->R" if pa < pb else "R->L")] += 1
    print(f"\nSaved real_causal_pairs.jsonl ({len(causal_rows)} rows):")
    for k, v in sorted(cnt.items()):
        print(f"  {k}: {v}")
    print(f"Saved real_nli_triples.jsonl ({len(nli)} balanced real entail/neutral/contradict rows)")


if __name__ == "__main__":
    main()
