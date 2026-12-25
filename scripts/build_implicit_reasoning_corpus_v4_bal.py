#!/usr/bin/env python3
"""
HermitCrab V2 · Zero-Leakage Direction-Balanced Causal Corpus v4 (Isolated, Never Overwrites v3!)
================================================================================================
Fixes the catastrophic `R->L` spurious shortcut found in `implicit_reasoning_corpus_v3`:
  - v3 had `('bg', 'L->R') = 3,484` vs `('bg', 'R->L') = 316` (11:1!), making `P(causal | R->L) = 90.5%`!
  - v4 builds `implicit_causal_pairs.jsonl` with:
      1. Balanced `bg` across `L->R` and `R->L` (50% / 50%) including comma-joined / spatial /
         co-activity non-causal sentences (ZERO test/eval words, checked by `is_safe` + extra guard!).
      2. Re-uses v3's `implicit_qdir_pairs.jsonl` and `implicit_analogy_triplets.jsonl` by copying
         read-only into `checkpoints/implicit_reasoning_corpus_v4_bal/`.
"""

import collections
import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from build_implicit_reasoning_corpus import EXAM_FORBID_WORDS, is_safe, mine_clean_spans
from build_phase1_chinese_corpus import load_hcb5_char2id


EXTRA_TEST_FORBID = {
    "功高震主", "战功赫赫", "皇帝", "将领", "大殿", "议事", "业绩突出", "老板忌惮",
    "骨干被裁", "功劳很大", "皇帝信赖", "大臣受罚", "高压灭菌", "气压", "沸点",
    "酒坊", "酿师", "曲方", "跳绳", "操场", "蓝晶", "赤雾", "南美", "原产",
}


def is_clean(text: str, char2id: Dict[str, int]) -> bool:
    if not is_safe(text, char2id):
        return False
    return not any(w in text for w in EXTRA_TEST_FORBID)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    v3_dir = root / "checkpoints/implicit_reasoning_corpus_v3"
    out_dir = root / "checkpoints/implicit_reasoning_corpus_v4_bal"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy qdir and analogy triplets read-only from v3 (zero overwrite, identical controlled testbed!)
    for fname in ("implicit_qdir_pairs.jsonl", "implicit_analogy_triplets.jsonl"):
        shutil.copy2(v3_dir / fname, out_dir / fname)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    real_spans, rare_compounds = mine_clean_spans(root, char2id, seed=20261229)
    real_spans = [w for w in real_spans if is_clean(w, char2id)]
    rare_compounds = [w for w in rare_compounds if is_clean(w, char2id)]

    rng = random.Random(20261229)

    def pick_pair(use_rare: bool) -> Tuple[str, str]:
        pool = rare_compounds if use_rare else real_spans
        a = pool[rng.randrange(len(pool))]
        b = pool[rng.randrange(len(pool))]
        while b == a or a in b or b in a:
            b = pool[rng.randrange(len(pool))]
        return a, b

    # Load all causal rows verbatim from v3 so causal template coverage (12/13 1B!) is preserved identically.
    rows: List[Dict] = []
    with open(v3_dir / "implicit_causal_pairs.jsonl", "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            if r["kind"] == "causal":
                rows.append(r)

    # Build strictly direction-balanced background (`50% L->R`, `50% R->L`), INCLUDING generic
    # spatial / co-occurrence / comma-joined descriptive non-causal sentences!
    bg_tpls = [
        # Static co-occurrence & spatial location
        "{a}和{b}在旁边同时出现",
        "{a}与{b}摆在同一个屋子里",
        "昨天同时看到了{a}和{b}",
        "{a}在左边而{b}在右边",
        "清单上记录着{a}以及{b}",
        "大家在讨论{a}和{b}的区别",
        "书桌上面放着{a}与{b}",
        "{a}跟{b}是两种不同的东西",
        "人们常把{a}和{b}拿来比较",
        "货架里陈列着{a}与{b}",
        "清早经过时看见{a}旁边有{b}",
        "笔记里并列写着{a}和{b}",
        # Comma-joined descriptive / co-activity non-causal (prevents comma -> causal shortcut!)
        "午后雨歇，{a}和{b}留在院内",
        "清晨集合，{a}与{b}一同前往广场",
        "天气晴好，{a}在窗边查看{b}",
        "会议开始，{a}和{b}在桌旁商谈",
        "活动期间，{a}在台上介绍{b}",
        "巡查完毕，{a}把{b}放回原处",
        # Pure temporal succession WITHOUT causation
        "先看到了{a}，接着又遇见了{b}",
        "上午提到{a}，下午顺便聊起了{b}",
        "先处理完{a}，随后再去看{b}",
        "昨天刚经历{a}，今天碰巧遇到{b}",
        "先经过{a}，然后路过了{b}",
        "先记录了{a}，之后才整理{b}",
        # Negated / independent non-causation
        "{a}并不会导致{b}",
        "{a}与{b}互不影响",
        "{a}和{b}之间没有因果关系",
        "虽然发生了{a}，但并没有引起{b}",
        "{b}并不是因为{a}",
        "{b}并非源于{a}",
        "{a}并没有带来{b}",
        "{b}和{a}并无必然联系",
    ]

    # Target ~6,900 balanced bg rows (matching ~6,900 causal rows -> 50/50 class AND 50/50 direction!)
    target_each = 3450
    bg_lr = 0
    bg_rl = 0
    idx = 0
    while bg_lr < target_each or bg_rl < target_each:
        a, b = pick_pair(use_rare=(idx % 10 < 5))
        tpl = bg_tpls[idx % len(bg_tpls)]
        idx += 1
        sent = tpl.format(a=a, b=b)
        if not is_clean(sent, char2id):
            continue
        pa, pb = sent.find(a), sent.find(b)
        if pa < 0 or pb < 0:
            continue
        # Randomly assign (src, dst) order to match L->R or R->L quota evenly across EVERY template!
        if bg_lr < target_each and (bg_rl >= target_each or idx % 2 == 0):
            src, dst = (a, b) if pa < pb else (b, a)
            bg_lr += 1
        else:
            src, dst = (b, a) if pa < pb else (a, b)
            bg_rl += 1
        rows.append({"kind": "bg", "text": sent, "src": src, "dst": dst})

    rng.shuffle(rows)
    out_path = out_dir / "implicit_causal_pairs.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    cnt = collections.Counter()
    for r in rows:
        s = r["text"]
        pa, pb = s.find(r["src"]), s.find(r["dst"])
        if pa >= 0 and pb >= 0:
            cnt[(r["kind"], "L->R" if pa < pb else "R->L")] += 1
    print(f"Wrote {len(rows)} rows to {out_path}")
    for k, v in sorted(cnt.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
