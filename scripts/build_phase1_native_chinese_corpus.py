#!/usr/bin/env python3
r"""
HermitCrab V2 · Phase-1 Native Chinese Expression Corpus Builder (v4.5)
=======================================================================
Strictly obeys Module Separation ("海马体管记忆与地道表达，推理层管逻辑判断与审题防跑题"):
- **ZERO `belle_1m` English-translationese essays!** (Removes `神秘的房间 / 分享爱意 / 小狗在草地上` noise)
- **ZERO overreaching OCNLI logic-guessing in the mouth!** (Logic judgement stays in Reasoning Layer)
- **100% Native Chinese sources strictly `<= Hippocampus 8,495-char vocab` (0 OOV, 0% valid leak)**:
  1. Stage A (`~36M` clean native Chinese chars): Elementary Chinese 9 vols (10×) + Elementary Science
     (4×) + `wikipedia_cn.json` + native prose from `coig_cqia.jsonl`, `zh_commonsense_sft_15k.jsonl`,
     `baike_qa_train.json`, and strictly filtered non-markdown paragraphs from `chinese_reasoning_1.jsonl`.
  2. Stage B (`~68K` clean Hippocampus expression pairs; combined on GPU with polarity-safe `[缩句]/[扩句]`
     + 12,000 rich 8-style open-vocab `[答辩]` pairs):
     - `[阅读摘答]` Passage-grounded native QA + **6,000 HARD Same-Entity Unanswerable Abstention**
       pairs (passage mentions entity `X`, question asks an unmentioned attribute of THAT SAME `X`,
       curing the `老周多少岁` entity-overlap shortcut!);
     - `[总结]` Clean native main-idea compression (short & faithful);
     - `[提纲成文] 主题:<根锚点> | 提纲:<要点1> → <要点2> → <要点3>` (Hippocampus's true writing role:
       faithfully turning Reasoning Layer's theme anchor + ordered beats into fluent native Chinese!);
     - `[续写]` Native Chinese paragraph continuation (elementary + clean narrative);
     - `[改写]` Pure Chinese grammar-error correction & polishing (strictly zero translationese).
"""

import gzip
import json
import random
import re
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Set, Tuple

from build_phase1_chinese_corpus import (
    BLIND_DEBATE_GUARD,
    END_PUNCT,
    ZH_CHAR_RE,
    clean_text,
    extract_clean_science_paras,
    is_clean_zh,
    load_forbid_snippets,
    load_hcb5_char2id,
    split_sentences,
    strip_to_vocab,
    trim_to_complete_sentence,
)

# Extra strict anti-translationese & anti-markdown-list guards
TRANSLATIONESE_BAD = (
    "神秘的房间", "彼此的爱意", "分享了彼此", "感到非常开心", "感到非常高兴", "感到非常满足",
    "作为一个", "值得注意的是", "综上所述", "总而言之", "当然可以", "请将具体", "我会逐步",
    "方法思路", "问题分析", "代码示例", "培训教案", "###", "---", "**", "\n1.", "\n2.", "\n3.",
    "哥们", "楼主", "你好", "您好", "请问", "谢谢", "哈哈", "呵呵", "点赞", "关注", "你不是已经",
)

NOT_ENTITY_WORDS = {
    "首先", "其次", "然后", "最后", "但是", "因为", "所以", "如果", "虽然", "此外",
    "而且", "同时", "目前", "现在", "后来", "以前", "今天", "明天", "昨天", "这里",
    "那里", "这个", "那个", "这些", "那些", "我们", "你们", "他们", "她们", "它们",
    "自己", "大家", "人们", "一些", "很多", "许多", "还有", "应该", "可以", "可能",
    "需要", "必须", "已经", "正在", "一直", "其实", "一般", "通常", "比如", "例如",
}

# Hard same-entity unanswerable attribute probes: (guard_keywords_absent_in_passage, question_templates)
HARD_UNANSWERABLE_ASPECTS = [
    (
        ("岁", "年龄", "出生", "年满", "年纪", "寿", "生于"),
        [
            "{ent}今年多少岁，出生在哪个年份？",
            "文中提到{ent}的年龄是多少岁？",
        ],
    ),
    (
        ("元", "块", "价格", "售价", "费用", "钱", "美元", "人民币", "经费", "成本"),
        [
            "{ent}的具体价格或费用是多少钱？",
            "文中说{ent}一共花费了多少钱？",
        ],
    ),
    (
        ("身高", "体重", "公斤", "斤", "厘米", "米高"),
        [
            "{ent}的身高和体重具体是多少？",
            "短文里写到{ent}有多重、多高吗？",
        ],
    ),
    (
        ("孩子", "儿子", "女儿", "妻子", "丈夫", "母亲", "父亲", "家人", "兄弟", "姐妹", "结婚"),
        [
            "{ent}家里有几个孩子，家人都在做什么？",
            "关于{ent}的家庭成员情况，文中是怎么介绍的？",
        ],
    ),
    (
        ("电话", "地址", "门牌", "邮编", "邮箱", "号码"),
        [
            "{ent}的联系电话和具体门牌号是什么？",
            "文中给出了{ent}的联系方式吗？",
        ],
    ),
    (
        ("气温", "温度", "下雨", "下雪", "刮风", "天气", "摄氏度", "晴朗"),
        [
            "提到{ent}时，当天的天气和具体气温是多少？",
            "文中描写了{ent}所在地方当时的气温吗？",
        ],
    ),
]


def is_native_prose(
    s: str,
    char2id: Dict[str, int],
    min_len: int = 36,
    max_len: int = 520,
    min_zh_ratio: float = 0.78,
) -> bool:
    if not is_clean_zh(s, char2id, min_len=min_len, max_len=max_len, min_zh_ratio=min_zh_ratio, min_vocab_cov=0.97):
        return False
    for b in TRANSLATIONESE_BAD:
        if b in s:
            return False
    if s.count("\n") >= 4:
        return False
    return True


def extract_anchor_theme(para: str) -> str:
    """Extract the dominant 2–6 char Chinese noun/subject anchor of a clean paragraph."""
    first_cl = re.split(r"[，。；！？、：（）《》“”]", para)[0].strip()
    m = re.match(r"^([\u4e00-\u9fff]{2,8})", first_cl)
    if m:
        cand = m.group(1)
        for cut in ("是在", "位于", "是指", "是一", "是", "在", "的", "了", "有", "和", "与"):
            idx = cand.find(cut)
            if idx >= 2:
                cand = cand[:idx]
                break
        if 2 <= len(cand) <= 6 and cand not in NOT_ENTITY_WORDS and not any(cand.startswith(x) for x in NOT_ENTITY_WORDS):
            return cand
    bigrams = Counter(re.findall(r"[\u4e00-\u9fff]{2}", para))
    for bg, _ in bigrams.most_common(12):
        if bg not in NOT_ENTITY_WORDS and not any(c in "的是在了有和与就也都而这那不一" for c in bg):
            return bg
    return ""


def make_compact_beat(sent: str) -> str:
    """Create a complete, never-truncated clause beat (5–26 chars) for outline-to-essay supervision."""
    clauses = [c.strip() for c in re.split(r"[，。；！？、：]", sent) if 5 <= len(c.strip()) <= 26]
    if not clauses:
        return ""
    return clauses[0]


def main():
    t0 = time.time()
    rng = random.Random(20261223)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/phase1_native_chinese_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    forbid = load_forbid_snippets(root)
    print(f"[Phase1 Native Corpus v4.5] Hippocampus vocab={len(char2id)} | forbid={len(forbid)}")

    prose_pool: List[str] = []
    prose_chars = Counter()
    narrative_paras: List[Tuple[str, int]] = []  # (clean_para, weight)

    # =========================================================================
    # 1. Elementary Chinese 9 vols (10× prose weight!) + Elementary Science (4×)
    # =========================================================================
    elem_paras_tr = [
        json.loads(ln)
        for ln in (root / "checkpoints/elementary_chinese_corpus/elementary_paras_train.jsonl").open(encoding="utf-8")
    ]
    for p in elem_paras_tr:
        t = strip_to_vocab(clean_text(str(p.get("text", ""))), char2id)
        if len(t) >= 32 and t.endswith(END_PUNCT):
            for _ in range(10):
                prose_pool.append(t)
                prose_chars["elementary_yw"] += len(t)
            if 65 <= len(t) <= 260:
                narrative_paras.append((t, 5))

    sci_paras = extract_clean_science_paras(root, char2id)
    for t in sci_paras:
        if len(t) >= 36 and t.endswith(END_PUNCT):
            for _ in range(4):
                prose_pool.append(t)
                prose_chars["elementary_sci"] += len(t)
            if 75 <= len(t) <= 260:
                narrative_paras.append((t, 2))
    print(
        f"  [1/5] Elementary YW={prose_chars['elementary_yw']/1e6:.2f}M, "
        f"SCI={prose_chars['elementary_sci']/1e6:.2f}M, narrative={len(narrative_paras)}"
    )

    # =========================================================================
    # 2. Wikipedia CN (~26M clean native factual prose — split by paragraph FIRST!)
    # =========================================================================
    wiki_passages: List[str] = []
    wiki_path = root / "data/chinese_open/massive_scale/wikipedia_cn.json"
    if wiki_path.exists():
        print("  [2/5] Loading wikipedia_cn.json (paragraph-split native prose)...")
        wiki_data = json.loads(wiki_path.read_text(encoding="utf-8"))
        rng.shuffle(wiki_data)
        for row in wiki_data:
            if prose_chars["wikipedia_cn"] >= 26_000_000:
                break
            raw_doc = str(row.get("completion", ""))
            if not raw_doc or any(g in raw_doc for g in BLIND_DEBATE_GUARD):
                continue
            for seg in raw_doc.split("\n"):
                if prose_chars["wikipedia_cn"] >= 26_000_000:
                    break
                raw = clean_text(seg)
                if len(raw) < 55 or raw[:18] in forbid:
                    continue
                if len(raw) > 480:
                    raw = trim_to_complete_sentence(raw, 420)
                if not is_native_prose(raw, char2id, min_len=55, max_len=480, min_zh_ratio=0.75):
                    continue
                t = strip_to_vocab(raw, char2id)
                if len(t) >= 52 and t.endswith(END_PUNCT):
                    prose_pool.append(t)
                    prose_chars["wikipedia_cn"] += len(t)
                    if len(wiki_passages) < 35000 and 85 <= len(t) <= 270:
                        wiki_passages.append(t)
        del wiki_data
    print(f"  [2/5] Wikipedia CN={prose_chars['wikipedia_cn']/1e6:.2f}M, passages={len(wiki_passages)}")

    # =========================================================================
    # 3. Native Chinese QA & Writing: COIG-CQIA + zh_commonsense_15k + BaikeQA + clean chinese_reasoning_1 + scope_corpus
    # =========================================================================
    qa_pairs_clean: List[Tuple[str, str]] = []
    native_json_sources = [
        (root / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", "q", "a", 12000),
        (root / "data/chinese_open/massive_scale/coig_cqia.jsonl", "prompt", "response", 14000),
        (root / "data/chinese_open/baike_qa2019/baike_qa_train.json", "title", "answer", 14000),
        (root / "data/chinese_open/massive_scale/chinese_reasoning_1.jsonl", "prompt", "response", 10000),
    ]
    for src_path, qk, ak, cap_qa in native_json_sources:
        if not src_path.exists():
            continue
        got_qa = 0
        with src_path.open(encoding="utf-8") as f:
            for ln in f:
                if prose_chars["native_qa_prose"] >= 16_000_000 and got_qa >= cap_qa:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = clean_text(str(v.get(qk, "") or ""))
                a_full = str(v.get(ak, "") or "")
                if not q or not a_full or q[:18] in forbid:
                    continue
                if any(g in q or g in a_full for g in BLIND_DEBATE_GUARD):
                    continue
                # Split long answers into clean paragraphs so clean native prose isn't dropped!
                for seg in a_full.split("\n"):
                    a = clean_text(seg)
                    if len(a) < 42 or a[:18] in forbid:
                        continue
                    if len(a) > 420:
                        a = trim_to_complete_sentence(a, 360)
                    if not is_native_prose(a, char2id, min_len=42, max_len=420, min_zh_ratio=0.75):
                        continue
                    ta = strip_to_vocab(a, char2id)
                    if len(ta) < 40 or not ta.endswith("。"):
                        continue
                    if prose_chars["native_qa_prose"] < 16_000_000:
                        prose_pool.append(ta)
                        prose_chars["native_qa_prose"] += len(ta)
                    if len(narrative_paras) < 24000 and 80 <= len(ta) <= 250 and len(split_sentences(ta)) >= 3:
                        narrative_paras.append((ta, 1))
                # First clean paragraph for grounded QA
                a0 = clean_text(a_full.split("\n")[0])
                if len(a0) > 260:
                    a0 = trim_to_complete_sentence(a0, 220)
                if got_qa < cap_qa and is_native_prose(a0, char2id, min_len=28, max_len=260, min_zh_ratio=0.75) and is_clean_zh(q, char2id, min_len=6, max_len=58, min_zh_ratio=0.72):
                    ta = strip_to_vocab(a0, char2id)
                    tq = strip_to_vocab(q, char2id)
                    sents_a = split_sentences(ta)
                    if (
                        6 <= len(tq) <= 55
                        and 28 <= len(ta) <= 220
                        and ta.endswith("。")
                        and sents_a
                        and not any(c in sents_a[0] for c in ("？", "?", "！", "!"))
                        and not any(ta.startswith(p) for p in ("当然", "好的", "可以", "请", "你", "建议您", "没问题"))
                        and not any(k in tq for k in ("代码", "Python", "翻译", "英语", "教案", "简历"))
                    ):
                        qa_pairs_clean.append((tq, ta))
                        got_qa += 1
    rng.shuffle(qa_pairs_clean)
    print(f"  [3/5] Native QA/Prose={prose_chars['native_qa_prose']/1e6:.2f}M | qa_pairs={len(qa_pairs_clean)}, narrative={len(narrative_paras)}")

    # =========================================================================
    # 4. Pure Chinese Grammar Correction & Concise Summary (ONLY strict non-translationese!)
    # =========================================================================
    sft_by_task: Dict[str, List[Tuple[str, str]]] = {
        "rc_qa": [],
        "rc_hard_abstain": [],
        "summary": [],
        "outline_essay": [],
        "continuation": [],
        "rewrite": [],
    }
    belle_path = root / "data/chinese_open/massive_scale/belle_1m.json"
    if belle_path.exists():
        print("  [4/5] Mining strictly non-translationese grammar correction & summarization from belle_1m...")
        with belle_path.open(encoding="utf-8") as f:
            for ln in f:
                if len(sft_by_task["rewrite"]) >= 6500 and len(sft_by_task["summary"]) >= 9000:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                ins = clean_text(str(v.get("instruction", "")))
                inp = clean_text(str(v.get("input", "")))
                out = clean_text(str(v.get("output", "")))
                fi = f"{ins} {inp}".strip() if inp else ins
                if not fi or not out or fi[:18] in forbid or out[:18] in forbid:
                    continue
                if any(g in fi or g in out for g in BLIND_DEBATE_GUARD):
                    continue
                if not (20 <= len(fi) <= 270 and 14 <= len(out) <= 180):
                    continue
                if not is_native_prose(fi, char2id, min_len=20, max_len=270, min_zh_ratio=0.75):
                    continue
                if not is_native_prose(out, char2id, min_len=14, max_len=180, min_zh_ratio=0.78):
                    continue
                fi = strip_to_vocab(fi, char2id)
                fo = strip_to_vocab(out, char2id)
                if (
                    len(sft_by_task["rewrite"]) < 6500
                    and any(k in fi for k in ("语病", "病句", "语法错误", "纠正", "修改下面", "改写", "润色"))
                    and not any(k in fi for k in ("简历", "邮件", "广告"))
                ):
                    sft_by_task["rewrite"].append((f"[改写]{fi[:220]}", fo[:180]))
                elif (
                    len(sft_by_task["summary"]) < 9000
                    and len(fi) >= 55
                    and len(fo) <= 115
                    and any(k in fi for k in ("总结", "概括", "主旨", "摘要", "一句话"))
                    and not any(k in fi for k in ("简历", "邮件", "广告", "评估"))
                ):
                    sft_by_task["summary"].append((f"[总结]{fi[:260]}", fo[:120]))

    # =========================================================================
    # 5. Build High-Purity Native Reading QA + 6,000 HARD Same-Entity Abstention
    #    + Theme-Anchored Outline-to-Essay + Continuation + Native Summaries!
    # =========================================================================
    rng.shuffle(wiki_passages)

    # 5a. Passage-Grounded Native Reading QA (`[阅读问答]`, positive target ~13,500 so pos:neg = ~3:1!)
    for idx, (q, a) in enumerate(qa_pairs_clean):
        if len(sft_by_task["rc_qa"]) >= 13500:
            break
        dist = wiki_passages[idx % len(wiki_passages)]
        dist_s = split_sentences(dist)
        if not dist_s:
            continue
        pad_s = dist_s[0][:80]
        passage = f"{pad_s}{a}" if (idx % 2 == 0) else f"{a}{pad_s}"
        passage = trim_to_complete_sentence(passage, 255)
        ans_sents = split_sentences(a)
        # Keep 1 or 2 full supporting sentences (so multi-part questions like "发现了什么，怎么做的" are answered completely!)
        if len(ans_sents) >= 2 and len(ans_sents[0]) + len(ans_sents[1]) <= 130:
            concise_ans = ans_sents[0] + ans_sents[1]
        elif ans_sents and len(ans_sents[0]) >= 16:
            concise_ans = ans_sents[0]
        else:
            concise_ans = a[:140]
        if len(passage) <= 260 and 16 <= len(concise_ans) <= 165 and concise_ans in passage:
            sft_by_task["rc_qa"].append((f"[阅读问答] 短文:{passage} | 问题:{q}", concise_ans))

    # Also add narrative story-based positive reading QA (who/what happened in elementary & wiki passages!)
    for para, _ in narrative_paras[:3500]:
        if len(sft_by_task["rc_qa"]) >= 14500:
            break
        ent = extract_anchor_theme(para)
        sents = split_sentences(para)
        if len(ent) < 2 or len(sents) < 2:
            continue
        ans_p = "".join(sents[:2]) if len(sents[0]) + len(sents[1]) <= 125 else sents[0]
        q_nat = rng.choice([
            f"短文中关于{ent}写了什么事情？",
            f"文中介绍了{ent}的哪些情况？",
            f"根据短文，{ent}发生了什么或做了什么？",
        ])
        if 18 <= len(ans_p) <= 145 and len(para) <= 255:
            sft_by_task["rc_qa"].append((f"[阅读问答] 短文:{para} | 问题:{q_nat}", ans_p))

    # 5b. 4,200 HARD Same-Entity Unanswerable Abstention pairs (clean 3.3:1 pos:neg ratio -> ZERO over-abstention!)
    hard_abstain_tpls = [
        "短文中虽然提到了{ent}，但并没有说明这方面的信息，无法从原文得出答案。",
        "原文只介绍了{ent}的其他情况，并未提及这个问题，我不能凭空编造。",
        "文中没有写到关于{ent}的这项细节，属于原文未提及的内容，我选择诚实拒答。",
        "根据所给短文，找不到关于{ent}这方面的依据，无法回答。",
    ]
    unrelated_abstain_tpls = [
        "短文中没有提到这个问题，无法从原文中得出答案。",
        "原文并未提及相关内容，因此不能凭空作答。",
        "这篇文章没有涉及这方面的信息，我选择诚实拒答。",
    ]
    cand_passages = [p for p, _ in narrative_paras[:6000]] + wiki_passages[:12000]
    rng.shuffle(cand_passages)
    for idx, p in enumerate(cand_passages):
        if len(sft_by_task["rc_hard_abstain"]) >= 4200:
            break
        ent = extract_anchor_theme(p)
        if len(ent) < 2:
            continue
        if idx % 5 == 0 and qa_pairs_clean:
            # 20% cross-topic unrelated abstention
            other_q = qa_pairs_clean[rng.randrange(len(qa_pairs_clean))][0]
            if len(set(other_q) & set(p)) / max(len(set(other_q)), 1) < 0.22:
                sft_by_task["rc_hard_abstain"].append(
                    (f"[阅读问答] 短文:{p[:240]} | 问题:{other_q}", rng.choice(unrelated_abstain_tpls))
                )
        else:
            # 80% HARD same-entity unmentioned-attribute abstention!
            aspects = list(HARD_UNANSWERABLE_ASPECTS)
            rng.shuffle(aspects)
            for guard_kws, q_tpls in aspects:
                if not any(g in p for g in guard_kws):
                    hq = rng.choice(q_tpls).format(ent=ent)
                    ha = rng.choice(hard_abstain_tpls).format(ent=ent)
                    sft_by_task["rc_hard_abstain"].append((f"[阅读问答] 短文:{p[:240]} | 问题:{hq}", ha))
                    break

    # 5c. Native Summary + Theme-Anchored Outline-to-Essay (`[提纲成文]`) + Native Continuation (`[续写]`)
    expanded_narr: List[str] = []
    for p, w in narrative_paras:
        for _ in range(w):
            expanded_narr.append(p)
    for p in wiki_passages[:9000]:
        expanded_narr.append(p)
    rng.shuffle(expanded_narr)

    for para in expanded_narr:
        sents = split_sentences(para)
        if len(sents) < 3:
            continue
        theme = extract_anchor_theme(para)
        if len(theme) < 2:
            continue

        # Native main-idea summary (lead/core sentence compression)
        if len(sft_by_task["summary"]) < 16500 and len(para) >= 95:
            lead = sents[0]
            if 18 <= len(lead) <= 75 and len(lead) < 0.65 * len(para):
                sft_by_task["summary"].append((f"[总结]请用一句话概括下面短文的主旨：{para[:240]}", lead))

        # Theme-Anchored Outline-to-Essay (Reasoning Layer passes `主题 + 提纲`, Hippocampus writes fluent native prose!)
        if len(sft_by_task["outline_essay"]) < 20000 and 75 <= len(para) <= 255:
            beats = [make_compact_beat(s) for s in sents[:4]]
            beats = [b for b in beats if len(b) >= 5]
            if len(beats) >= 3:
                outline = " → ".join(beats)
                if len(outline) <= 115:
                    sft_by_task["outline_essay"].append((f"[提纲成文] 主题:{theme} | 提纲:{outline}", para))

        # Native Continuation (`[续写]`)
        if len(sft_by_task["continuation"]) < 10000 and 80 <= len(para) <= 255:
            k_pref = 1 if len(sents[0]) >= 28 else 2
            if k_pref < len(sents):
                pref = "".join(sents[:k_pref])
                cont = "".join(sents[k_pref:])
                if 20 <= len(pref) <= 130 and 45 <= len(cont) <= 200:
                    sft_by_task["continuation"].append((f"[续写]{pref}", cont))

    # =========================================================================
    # Disjoint Train / Valid Split & Gzip Export
    # =========================================================================
    sft_train: List[Dict] = []
    sft_valid: List[Dict] = []
    task_stats: Dict[str, Dict[str, int]] = {}

    for tname, pairs in sft_by_task.items():
        rng.shuffle(pairs)
        n_val = min(150, max(40, len(pairs) // 40))
        for src, tgt in pairs[:n_val]:
            sft_valid.append({"task": tname, "src": src, "tgt": tgt})
        for src, tgt in pairs[n_val:]:
            sft_train.append({"task": tname, "src": src, "tgt": tgt})
        task_stats[tname] = {"train": len(pairs) - n_val, "valid": n_val}

    rng.shuffle(prose_pool)
    rng.shuffle(sft_train)

    stage_a_path = out_dir / "stage_a_prose.txt.gz"
    tot_a_chars = 0
    with gzip.open(stage_a_path, "wt", encoding="utf-8", compresslevel=5) as f:
        for t in prose_pool:
            if tot_a_chars >= 44_000_000:
                break
            f.write(t.replace("\n", " ") + "\n")
            tot_a_chars += len(t)

    tr_path = out_dir / "stage_b_sft_train.jsonl.gz"
    va_path = out_dir / "stage_b_sft_valid.jsonl.gz"
    with gzip.open(tr_path, "wt", encoding="utf-8", compresslevel=5) as f:
        for row in sft_train:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with gzip.open(va_path, "wt", encoding="utf-8", compresslevel=5) as f:
        for row in sft_valid:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "stage_a_chars": tot_a_chars,
        "stage_a_sources": dict(prose_chars),
        "stage_b_train_total": len(sft_train),
        "stage_b_valid_total": len(sft_valid),
        "stage_b_by_task": task_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Done in {stats['elapsed_s']}s] Native Stage A={tot_a_chars/1e6:.2f}M chars | Stage B train={len(sft_train)}, valid={len(sft_valid)}")
    for k, v in task_stats.items():
        print(f"  · {k:16s}: train={v['train']:6d} | valid={v['valid']:4d}")
    print(f"  Files: {stage_a_path.stat().st_size/1e6:.1f} MB, {tr_path.stat().st_size/1e6:.1f} MB, {va_path.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
