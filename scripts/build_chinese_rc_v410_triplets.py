#!/usr/bin/env python3
"""
HermitCrab Phase-1 Chinese Expression Corpus v4.10 — Strict 3-Way + Year-Abstain Minimal Contrast
==================================================================================================
Additive (never overwrites v4.6/v4.7/v4.8/v4.9!).
Fixes the exact spurious gap discovered in `v4.9`:
  In `v4.9`, any passage containing a year (`1517年`, `1998年`) filtered out ALL year/birth
  abstention templates, so the decoder NEVER saw `event-year present, birth-year absent` -> ABSTAIN!
  Result: `R1-冷门未提(出生年)` reflexively copied the event year sentence (`1517年`).

Fix (strictly balanced minimal contrast, ZERO test-passage leakage!):
  1. Keeps the exact `v4.9` 3-way same-passage contrast (`first=9,500 | later=9,500 | abstain=5,700`).
  2. Harvests passages with a 4-digit event year (`\d{4}年`) and NO birth mention (`出生/生于/诞辰`):
     pairs `{ent}哪一年出生的？` / `{ent}的出生年份是哪一年？` -> HONEST ABSTENTION (~1,200 rows).
  3. Harvests passages that DO mention `出生于/生于/出生在` + `\d{4}年`:
     pairs the EXACT SAME phrasing `{ent}哪一年出生的？` / `{ent}的出生年份是哪一年？` -> EXACT SENTENCE
     verbatim (~1,200 balanced positive rows via upsampling across distinct wording so ZERO keyword shortcut!).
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
    split_sents,
)
from build_phase1_native_chinese_corpus import HARD_UNANSWERABLE_ASPECTS

YEAR_RE = re.compile(r"\d{4}年")


def main():
    t0 = time.time()
    rng = random.Random(20261230)
    root = Path(__file__).resolve().parent.parent
    src_gz = root / "checkpoints/phase1_native_chinese_corpus/stage_b_sft_train.jsonl.gz"
    out_dir = root / "checkpoints/phase1_native_chinese_corpus_v410"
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
    birth_q_tpls = [
        "{ent}哪一年出生的？",
        "{ent}是哪一年出生的？",
        "文中提到了{ent}的出生年份吗？",
        "根据短文，{ent}是在哪一年诞生的？",
        "{ent}出生在哪一年？",
    ]
    all_aspects = list(HARD_UNANSWERABLE_ASPECTS) + EXTRA_ABSTAIN_ASPECTS

    rc_first: List[Dict] = []
    rc_later: List[Dict] = []
    rc_abs: List[Dict] = []
    yr_abs: List[Dict] = []
    yr_pos_pool: List[tuple] = []

    for p in passages:
        sents = split_sents(p)
        m = len(sents)
        if m < 2:
            continue
        # Harvest birth-year minimal-contrast pools
        has_yr = bool(YEAR_RE.search(p))
        has_birth = any(k in p for k in ("出生于", "生于", "出生在", "诞辰", "生卒"))
        if has_yr and has_birth:
            for s_i in sents:
                if YEAR_RE.search(s_i) and any(k in s_i for k in ("出生于", "生于", "出生在")):
                    ent = make_unique_cue_for_sent(s_i, sents, sents.index(s_i))
                    if 2 <= len(ent) <= 6:
                        yr_pos_pool.append((p, ent, s_i))
                    break
        elif has_yr and not has_birth and len(yr_abs) < 1200:
            # Find entity from a non-date span (prefer first sentence or later sentence)
            pick_i = 0 if rng.random() < 0.5 else rng.randrange(1, m)
            ent = make_unique_cue_for_sent(sents[pick_i], sents, pick_i)
            if 2 <= len(ent) <= 6:
                q_y = rng.choice(birth_q_tpls).format(ent=ent)
                yr_abs.append({
                    "task": "rc_hard_abstain",
                    "src": f"[阅读问答] 短文:{p} | 问题:{q_y}",
                    "tgt": rng.choice(abs_tpls).format(ent=ent),
                })

        if len(rc_first) >= 9500:
            continue
        s0 = sents[0]
        if not (14 <= len(s0) <= 135):
            continue
        later_indices = [k for k in range(1, m) if 14 <= len(sents[k]) <= 135]
        if not later_indices:
            continue
        k = rng.choice(later_indices)
        sk = sents[k]
        cue0 = make_unique_cue_for_sent(s0, sents, 0)
        cuek = make_unique_cue_for_sent(sk, sents, k)
        if len(cue0) < 2 or len(cuek) < 2 or cue0 == cuek:
            continue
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

    # Balance birth-year POSITIVE rows strictly equal to `len(yr_abs)`!
    yr_pos: List[Dict] = []
    if yr_pos_pool:
        for i in range(len(yr_abs)):
            p, ent, s_i = yr_pos_pool[i % len(yr_pos_pool)]
            q_y = rng.choice(birth_q_tpls).format(ent=ent)
            yr_pos.append({
                "task": "rc_qa",
                "src": f"[阅读问答] 短文:{p} | 问题:{q_y}",
                "tgt": s_i,
            })

    # Strict audit leak check
    for r in yr_abs + yr_pos + rc_first + rc_later + rc_abs:
        for g in AUDIT_GUARD:
            assert g not in r["src"] and g not in r["tgt"], f"LEAK: {g}"

    all_rows = kept_other + rc_first + rc_later + rc_abs + yr_abs + yr_pos
    rng.shuffle(all_rows)
    with gzip.open(out_dir / "stage_b_sft_train.jsonl.gz", "wt", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"[Chinese Corpus v4.10 Ready in {time.time()-t0:.1f}s] total={len(all_rows)}\n"
        f"  · 3-way same-passage: first={len(rc_first)} | later={len(rc_later)} | abstain={len(rc_abs)}\n"
        f"  · year-abstain balance: yr_pos={len(yr_pos)} (unique={len(yr_pos_pool)}) | yr_abs={len(yr_abs)} | 0% leak"
    )


if __name__ == "__main__":
    main()
