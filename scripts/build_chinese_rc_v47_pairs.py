#!/usr/bin/env python3
"""
HermitCrab Phase-1 Chinese Expression Corpus v4.7 — De-Biased Paired Reading QA (Additive!)
============================================================================================
Fixes ALL THREE bugs discovered in `stage_b_sft_train.jsonl.gz` (v4.6):
  1. **Eliminates random sentence gluing** (`牛根生，内蒙古呼和浩特人。心肌供血不足...`).
  2. **Eliminates 58.2% first-sentence copy bias**: extracts real multi-sentence clean passages
     and samples answer sentences UNIFORMLY across sentence positions (0, 1, 2, ..., m-1) so
     questions targeting sentence 2/3/last MUST locate the matching evidence sentence!
  3. **Eliminates passage-level abstain memorization (`R1`)**: EVERY SINGLE unanswerable passage
     is strictly paired with >= 1 ANSWERABLE question on THAT EXACT SAME passage (using clean
     entities inside the passage, e.g. both answerable `关于X写了什么` AND unanswerable
     `X今年多少岁/花费多少钱` — ZERO test-passage leakage!).

Writes cleanly to `checkpoints/phase1_native_chinese_corpus_v47/` (never overwrites v4.5/v4.6!).
"""

import gzip
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from build_phase1_native_chinese_corpus import HARD_UNANSWERABLE_ASPECTS, NOT_ENTITY_WORDS

SENT_RE = re.compile(r"(?<=[。！？])")

# Extra diverse unanswerable templates beyond cliché keywords
EXTRA_ABSTAIN_ASPECTS = [
    (("体重", "公斤", "斤"), ["{ent}的具体体重是多少公斤？", "文中说明了{ent}有多重吗？"]),
    (("电话", "邮箱", "门牌", "邮编"), ["{ent}的联系电话或邮箱是什么？", "短文里留下了{ent}的联系方式吗？"]),
    (("售价", "价格", "多少钱", "费用", "票价", "预算"), ["{ent}一共花费了多少钱？", "短文给出了{ent}的具体价格吗？"]),
    (("出生", "岁", "年纪", "年龄", "寿"), ["{ent}今年多少岁？", "文中提到了{ent}的出生年份吗？"]),
    (("儿子", "女儿", "妻子", "丈夫", "几个孩子"), ["{ent}家里有几个孩子？", "文中介绍了{ent}的子女情况吗？"]),
    (("城堡", "旅馆", "餐厅", "学校名", "医院名"), ["文中提到{ent}住在哪个旅馆或哪座城堡吗？", "短文说明了{ent}去了哪家餐厅吗？"]),
]

# Guard against leaking audit benchmark passages (`鄂图曼帝国`/`旅游组织管理`/`戴琳`)
AUDIT_GUARD = ("塞利姆一世", "穆塔瓦基勒", "鄂图曼帝国", "旅游组织管理", "戴琳")


def split_sents(p: str) -> List[str]:
    return [s.strip() for s in SENT_RE.split(p) if len(s.strip()) >= 10]


def pick_focus_phrase(sent: str) -> str:
    """Pick a clean 2–6 char Chinese content phrase from `sent` (preferring subject/action cue)."""
    # Try leading noun phrase first
    clauses = [c.strip() for c in re.split(r"[，,；;：:（）()“”\"、]", sent) if len(c.strip()) >= 4]
    if not clauses:
        return ""
    for cl in clauses:
        m = re.match(r"^([\u4e00-\u9fff]{2,6})", cl)
        if not m:
            continue
        cand = m.group(1)
        for cut in ("是在", "位于", "是指", "是一", "并且", "而且", "因为", "所以", "后来", "同时", "于是", "因此", "是", "在", "的", "了", "有", "和", "与", "把", "被"):
            idx = cand.find(cut)
            if idx >= 2:
                cand = cand[:idx]
                break
        if 2 <= len(cand) <= 6 and cand not in NOT_ENTITY_WORDS and not any(cand.startswith(x) for x in NOT_ENTITY_WORDS):
            return cand
    return ""


def make_unique_cue_for_sent(sent: str, all_sents: List[str], idx: int) -> str:
    """Prefer a 2–6 char phrase that appears ONLY in `all_sents[idx]` so the question uniquely locates `sent`!"""
    other = " ".join(s for i, s in enumerate(all_sents) if i != idx)
    clauses = [c.strip() for c in re.split(r"[，,；;：:（）()“”\"、。！？]", sent) if len(c.strip()) >= 3]
    # Try 2–5 char windows from clauses
    for cl in clauses:
        # Remove leading connectives
        cl = re.sub(r"^(因为|所以|但是|然而|同时|随后|然后|后来|此外|于是|因此|而且|如果|当|在|为了|由于)", "", cl).strip()
        zh = re.findall(r"[\u4e00-\u9fff]{2,6}", cl)
        for tok in zh:
            if tok in NOT_ENTITY_WORDS or any(tok.startswith(x) for x in NOT_ENTITY_WORDS):
                continue
            for cut in ("是指", "位于", "是在", "成为", "导致", "通过", "以及", "或者", "并且", "没有"):
                k = tok.find(cut)
                if k >= 2:
                    tok = tok[:k]
                    break
            if 2 <= len(tok) <= 6 and tok not in other and tok not in NOT_ENTITY_WORDS:
                return tok
    return pick_focus_phrase(sent)


def main():
    t0 = time.time()
    rng = random.Random(20261225)
    root = Path(__file__).resolve().parent.parent
    src_gz = root / "checkpoints/phase1_native_chinese_corpus/stage_b_sft_train.jsonl.gz"
    out_dir = root / "checkpoints/phase1_native_chinese_corpus_v48"
    out_dir.mkdir(parents=True, exist_ok=True)

    kept_other: List[Dict] = []
    clean_passages: List[str] = []
    seen_p = set()

    with gzip.open(src_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            task = r.get("task", "")
            if task not in ("rc_qa", "rc_hard_abstain"):
                kept_other.append(r)
                continue
            # Harvest ONLY genuine un-glued passages from `rc_hard_abstain` (original wiki/narrative!)
            # and skip audit guard passages so zero test leakage!
            s = r.get("src", "")
            if "短文:" not in s or "| 问题:" not in s:
                continue
            p = s.split("短文:", 1)[1].split("| 问题:", 1)[0].strip()
            if any(g in p for g in AUDIT_GUARD):
                continue
            if task == "rc_hard_abstain" and 45 <= len(p) <= 260 and p[:30] not in seen_p:
                sents = split_sents(p)
                if len(sents) >= 2:
                    seen_p.add(p[:30])
                    clean_passages.append(p)

    # Also harvest clean un-glued multi-sentence passages from `outline_essay` / `summary` targets
    for r in kept_other:
        if r.get("task") == "outline_essay":
            p = r.get("tgt", "").strip()
            if any(g in p for g in AUDIT_GUARD):
                continue
            if 55 <= len(p) <= 260 and p[:30] not in seen_p:
                sents = split_sents(p)
                if len(sents) >= 2:
                    seen_p.add(p[:30])
                    clean_passages.append(p)

    rng.shuffle(clean_passages)
    print(f"  Harvested {len(clean_passages)} clean un-glued multi-sentence passages")

    abstain_tpls = [
        "短文中虽然提到了{ent}，但并没有说明这方面的信息，无法从原文得出答案。",
        "原文只介绍了{ent}的其他情况，并未提及这个问题，我不能凭空编造。",
        "文中没有写到关于{ent}的这项细节，属于原文未提及的内容，我选择诚实拒答。",
        "根据所给短文，找不到关于{ent}这方面的依据，无法回答。",
    ]

    pos_q_tpls = [
        "关于「{cue}」，短文中是怎么说的？",
        "根据短文，提到{cue}的内容是什么？",
        "文中关于{cue}写了哪些情况？",
        "短文里对{cue}有什么说明或描述？",
        "短文中提到了{cue}吗？",
        "原文里有没有说明{cue}的情况？",
        "根据原文，{cue}的具体情况是怎样的？",
        "关于{cue}，原文给出了什么信息？",
    ]

    all_aspects = list(HARD_UNANSWERABLE_ASPECTS) + EXTRA_ABSTAIN_ASPECTS
    rc_pos: List[Dict] = []
    rc_abs: List[Dict] = []
    pos_bucket = Counter()
    paired_passages = 0

    for p in clean_passages:
        if len(rc_pos) >= 16000 and len(rc_abs) >= 5500:
            break
        sents = split_sents(p)
        m = len(sents)
        if m < 2:
            continue

        # 1. Generate UNIFORM sentence-position POSITIVE QA (`s_0`, `s_1`, ..., `s_{m-1}` equally!)
        order = list(range(m))
        rng.shuffle(order)
        made_pos_for_p = 0
        for idx in order:
            if made_pos_for_p >= (2 if m >= 3 else 1):
                break
            sent = sents[idx]
            if not (14 <= len(sent) <= 135):
                continue
            cue = make_unique_cue_for_sent(sent, sents, idx)
            if len(cue) < 2:
                continue
            qtpl = rng.choice(pos_q_tpls)
            src = f"[阅读问答] 短文:{p} | 问题:{qtpl.format(cue=cue)}"
            rc_pos.append({"task": "rc_qa", "src": src, "tgt": sent})
            pos_bucket["first" if idx == 0 else ("last" if idx == m - 1 else "middle")] += 1
            made_pos_for_p += 1

        # 2. ONLY create an unanswerable question on a passage that ALREADY has >= 1 positive QA!
        #    (100% overlap -> IMPOSSIBLE to memorize "this passage = abstain"!)
        if made_pos_for_p > 0 and len(rc_abs) < 5500 and rng.random() < 0.55:
            ent = pick_focus_phrase(sents[0])
            if len(ent) >= 2:
                valid_asps = [(kws, tpls) for (kws, tpls) in all_aspects if not any(kw in p for kw in kws)]
                if valid_asps:
                    _, tpls = rng.choice(valid_asps)
                    q_abs = rng.choice(tpls).format(ent=ent)
                    t_abs = rng.choice(abstain_tpls).format(ent=ent)
                    rc_abs.append({
                        "task": "rc_hard_abstain",
                        "src": f"[阅读问答] 短文:{p} | 问题:{q_abs}",
                        "tgt": t_abs,
                    })
                    paired_passages += 1

    # Also build validation split from last 300 paired passages? Keep existing `stage_b_sft_val.jsonl.gz`
    # untouched + emit full new `stage_b_sft_train.jsonl.gz`!
    all_rows = kept_other + rc_pos + rc_abs
    rng.shuffle(all_rows)
    out_gz = out_dir / "stage_b_sft_train.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify exact de-biasing stats!
    rc_p = {r["src"].split("短文:", 1)[1].split("| 问题:", 1)[0][:30] for r in rc_pos}
    ab_p = {r["src"].split("短文:", 1)[1].split("| 问题:", 1)[0][:30] for r in rc_abs}
    overlap = len(ab_p & rc_p)
    assert overlap == len(ab_p), f"Unpaired abstain passage found! {overlap}/{len(ab_p)}"
    first_pct = 100.0 * pos_bucket["first"] / max(1, sum(pos_bucket.values()))
    # Also add `...吗？` audit check so polar interrogative phrasing cannot become an abstain shortcut!
    ma_pos = sum(1 for r in rc_pos if "吗" in r["src"].split("| 问题:")[1])
    ma_abs = sum(1 for r in rc_abs if "吗" in r["src"].split("| 问题:")[1])
    print(
        f"[Chinese Corpus v4.8 Ready in {time.time()-t0:.1f}s]\n"
        f"  · Total rows       : {len(all_rows)} (other={len(kept_other)}, rc_qa={len(rc_pos)}, rc_hard_abstain={len(rc_abs)})\n"
        f"  · Sentence position: {dict(pos_bucket)} (first_sent={first_pct:.1f}% vs old 58.2%!)\n"
        f"  · Abstain overlap  : {overlap}/{len(ab_p)} (100.0% paired with positive QA on SAME passage!)\n"
        f"  · `吗？` balance   : rc_qa={ma_pos} ({100*ma_pos/max(1,len(rc_pos)):.1f}%) | rc_abs={ma_abs} ({100*ma_abs/max(1,len(rc_abs)):.1f}%)"
    )


if __name__ == "__main__":
    main()
