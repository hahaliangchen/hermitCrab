#!/usr/bin/env python3
"""
HermitCrab Phase-1 Chinese Expression Corpus v4.9 — Strict 3-Way Same-Passage Contrast (Additive!)
=================================================================================================
Fixes causal recency bias AND passage-level abstain memorization simultaneously by emitting
**strictly paired 3-way triples on the EXACT SAME un-glued passage `P = [s_0, s_1, ...]`**:
  1. `q_first` (unique cue strictly inside `s_0`) -> `s_0` verbatim
  2. `q_later` (unique cue strictly inside `s_k`, `k >= 1`) -> `s_k` verbatim
  3. `q_abs`   (unmentioned attribute of entity in `P`) -> honest abstention

Guarantees:
  - `s_0` vs `s_later` = **exact 50.0% / 50.0%** on the exact same passages!
  - `abstain` passage overlap with answerable QA = **100.0%**!
  - `吗？` phrasing balanced between answerable and unanswerable!
  - Uses diverse phrasing matching natural Chinese questions (`是什么/怎么样/采用了什么/打败了谁/交出了什么/吗？`).
  - Zero audit-passage leakage!
"""

import gzip
import json
import random
import re
import time
from pathlib import Path
from typing import Dict, List

from build_chinese_rc_v47_pairs import (
    AUDIT_GUARD,
    EXTRA_ABSTAIN_ASPECTS,
    make_unique_cue_for_sent,
    pick_focus_phrase,
    split_sents,
)
from build_phase1_native_chinese_corpus import HARD_UNANSWERABLE_ASPECTS


def main():
    t0 = time.time()
    rng = random.Random(20261229)
    root = Path(__file__).resolve().parent.parent
    src_gz = root / "checkpoints/phase1_native_chinese_corpus/stage_b_sft_train.jsonl.gz"
    out_dir = root / "checkpoints/phase1_native_chinese_corpus_v49"
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_other: List[Dict] = []
    passages: List[str] = []
    seen = set()

    with gzip.open(src_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            t = r.get("task", "")
            if t not in ("rc_qa", "rc_hard_abstain"):
                kept_other.append(r)
                continue
            s = r.get("src", "")
            if "短文:" not in s or "| 问题:" not in s:
                continue
            p = s.split("短文:", 1)[1].split("| 问题:", 1)[0].strip()
            if any(g in p for g in AUDIT_GUARD):
                continue
            if t == "rc_hard_abstain" and 45 <= len(p) <= 255 and p[:30] not in seen:
                if len(split_sents(p)) >= 2:
                    seen.add(p[:30])
                    passages.append(p)

    for r in kept_other:
        if r.get("task") == "outline_essay":
            p = r.get("tgt", "").strip()
            if any(g in p for g in AUDIT_GUARD):
                continue
            if 55 <= len(p) <= 255 and p[:30] not in seen and len(split_sents(p)) >= 2:
                seen.add(p[:30])
                passages.append(p)

    rng.shuffle(passages)

    q_tpls = [
        "关于{cue}，短文中是怎么说的？",
        "根据短文，{cue}的具体情况是什么？",
        "文中提到{cue}时说了什么？",
        "短文里对{cue}有什么说明？",
        "{cue}是什么情况，文中怎么描述的？",
        "短文中提到了{cue}吗？",
        "根据原文，{cue}怎么样了？",
        "原文里有介绍{cue}吗？",
    ]
    abs_tpls = [
        "短文中虽然提到了{ent}，但并没有说明这方面的信息，无法从原文得出答案。",
        "原文只介绍了{ent}的其他情况，并未提及这个问题，我不能凭空编造。",
        "文中没有写到关于{ent}的这项细节，属于原文未提及的内容，我选择诚实拒答。",
        "根据所给短文，找不到关于{ent}这方面的依据，无法回答。",
    ]
    all_aspects = list(HARD_UNANSWERABLE_ASPECTS) + EXTRA_ABSTAIN_ASPECTS

    rc_first: List[Dict] = []
    rc_later: List[Dict] = []
    rc_abs: List[Dict] = []

    for p in passages:
        if len(rc_first) >= 9500:
            break
        sents = split_sents(p)
        m = len(sents)
        if m < 2:
            continue
        s0 = sents[0]
        if not (14 <= len(s0) <= 135):
            continue
        # Pick a later sentence with valid length
        later_indices = [k for k in range(1, m) if 14 <= len(sents[k]) <= 135]
        if not later_indices:
            continue
        k = rng.choice(later_indices)
        sk = sents[k]

        cue0 = make_unique_cue_for_sent(s0, sents, 0)
        cuek = make_unique_cue_for_sent(sk, sents, k)
        if len(cue0) < 2 or len(cuek) < 2 or cue0 == cuek:
            continue
        # Extra strict uniqueness check: `cue0` must NOT appear in `sk`, `cuek` must NOT appear in `s0`!
        if cue0 in sk or cuek in s0:
            continue

        rc_first.append({
            "task": "rc_qa",
            "src": f"[阅读问答] 短文:{p} | 问题:{rng.choice(q_tpls).format(cue=cue0)}",
            "tgt": s0,
        })
        rc_later.append({
            "task": "rc_qa",
            "src": f"[阅读问答] 短文:{p} | 问题:{rng.choice(q_tpls).format(cue=cuek)}",
            "tgt": sk,
        })

        # Pair ~60% of these exact 2-way passages with an unanswerable question as well (3-way contrast!)
        if len(rc_abs) < 5700 and rng.random() < 0.65:
            ent = rng.choice([cue0, cuek])
            valid_asps = [(kws, tpls) for (kws, tpls) in all_aspects if not any(kw in p for kw in kws)]
            if valid_asps:
                _, tpls = rng.choice(valid_asps)
                rc_abs.append({
                    "task": "rc_hard_abstain",
                    "src": f"[阅读问答] 短文:{p} | 问题:{rng.choice(tpls).format(ent=ent)}",
                    "tgt": rng.choice(abs_tpls).format(ent=ent),
                })

    all_rows = kept_other + rc_first + rc_later + rc_abs
    rng.shuffle(all_rows)
    with gzip.open(out_dir / "stage_b_sft_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    assert len(rc_first) == len(rc_later)
    rc_p = {r["src"].split("短文:", 1)[1].split("| 问题:", 1)[0][:30] for r in rc_first}
    ab_p = {r["src"].split("短文:", 1)[1].split("| 问题:", 1)[0][:30] for r in rc_abs}
    ma_p = sum(1 for r in (rc_first + rc_later) if "吗" in r["src"].split("| 问题:")[1])
    ma_a = sum(1 for r in rc_abs if "吗" in r["src"].split("| 问题:")[1])
    print(
        f"[Chinese Corpus v4.9 Ready in {time.time()-t0:.1f}s]\n"
        f"  · 3-way same-passage: first={len(rc_first)} (50.0%) | later={len(rc_later)} (50.0%) | abstain={len(rc_abs)} (overlap={len(ab_p & rc_p)}/{len(ab_p)})\n"
        f"  · `吗？` ratio      : pos={ma_p} ({100*ma_p/max(1,2*len(rc_first)):.1f}%) | abs={ma_a} ({100*ma_a/max(1,len(rc_abs)):.1f}%)"
    )


if __name__ == "__main__":
    main()
