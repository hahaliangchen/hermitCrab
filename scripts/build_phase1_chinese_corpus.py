#!/usr/bin/env python3
r"""
HermitCrab V2 · Phase-1 Chinese Reading Comprehension & Essay Writing Corpus Builder
====================================================================================
Cleans and assembles strictly `<= Hippocampus 8,495-char vocab` (0 OOV, 0% valid leak!)
high-purity Chinese prose and task pairs from local repositories:
  - Stage A (`~52M` clean Chinese chars): `wikipedia_cn.json` + `belle_1m.json` +
    `zh_commonsense_sft_train0.parquet` + `coig_cqia.jsonl` + elementary Chinese/Science textbooks.
  - Stage B (`~135K` train / `~1.5K` unseen held-out valid):
      1. `[阅读问答]` Reading Comprehension QA (passage + question -> faithful grounded answer,
         PLUS explicit unanswerable/not-mentioned abstention pairs!)
      2. `[阅读判断]` Reading Comprehension NLI (`cn_nli_train.jsonl` / held-out `cn_nli_val.jsonl`:
         `label=1 符合原文` / `label=2 与原文矛盾` / `label=0 原文未提及`)
      3. `[总结]` True abstractive main-idea summarization (`belle_1m` + elementary Chinese)
      4. `[命题作文]` Complete 110–260 char cohesive essays/stories/descriptions (zero bullet spam,
         zero AI boilerplate, clean sentence endings!)
      5. `[提纲作文]` Multi-beat outline -> cohesive multi-sentence essay
      6. `[续写]` Story/paragraph continuation (consistent characters & plot)
      7. `[改写]` Sentence/paragraph polishing & grammar correction

All outputs are gzip-compressed into `checkpoints/phase1_chinese_corpus/` for fast A100 upload.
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

HCB5_MAGIC = b"HCB5"

# Strict held-out blind debate guard (zero leakage into any synthetic/training samples!)
BLIND_DEBATE_GUARD = [
    "财报", "资金链", "股东", "抵押", "撤资", "贬值", "呼吸困难", "细菌感染",
    "拖欠货款", "刘邦封韩信", "韩信封刘邦", "高海拔缺氧", "高原徒步",
]

# Reject AI boilerplate / placeholder garbage / markdown list spam
BAD_SUBSTRS = (
    "作为人工智能", "作为一个AI", "作为AI", "语言模型", "OpenAI", "ChatGPT", "GPT-",
    "http://", "https://", "www.", "```", "<html>", "<div", "[组织名]", "[公司名]",
    "[$", "【注】", "参考答案", "翻译成英文", "翻译为英文", "translate", "English",
    "英文翻译", "用英语", "Python", "Java", "C++", "SQL", "HTML", "CSS",
)

ZH_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")
ZH_AND_PUNCT_RE = re.compile(r"[\u4e00-\u9fff0-9，。！？；：、“”‘’（）《》、—…·\-]")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])")
END_PUNCT = ("。", "！", "？", "”", "」")


def load_hcb5_char2id(hcb_path: Path) -> Dict[str, int]:
    """Read exact `char2id` from `HCB5 v1` without loading heavy float tensors."""
    with hcb_path.open("rb") as f:
        magic = f.read(4)
        assert magic == HCB5_MAGIC, f"Invalid HCB5 magic: {magic}"
        (ver,) = struct.unpack("<I", f.read(4))
        assert ver == 1
        dm, nl, nh, fd, mrd, sd, seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        char2id: Dict[str, int] = {}
        stride = dm * 4
        for i in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            char2id[chr(code)] = i + 2
            f.seek(stride, 1)
    return char2id


def clean_text(raw: str) -> str:
    s = raw.replace("\r", "").replace("\u3000", "").replace("\xa0", " ")
    s = re.sub(r"[#>*`]+", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{2,}", "\n", s)
    return s.strip()


def has_repetition_spam(s: str) -> bool:
    if len(s) < 24:
        return False
    # Check 4-gram repetition
    grams = [s[i : i + 4] for i in range(len(s) - 3)]
    if not grams:
        return False
    top_cnt = Counter(grams).most_common(1)[0][1]
    if top_cnt >= max(4, len(grams) // 6):
        return True
    return False


def is_clean_zh(
    s: str,
    char2id: Dict[str, int],
    min_len: int = 20,
    max_len: int = 600,
    min_zh_ratio: float = 0.72,
    min_vocab_cov: float = 0.96,
) -> bool:
    n = len(s)
    if n < min_len or n > max_len:
        return False
    for bad in BAD_SUBSTRS:
        if bad in s:
            return False
    zh_n = len(ZH_CHAR_RE.findall(s))
    if zh_n / n < min_zh_ratio:
        return False
    allowed_n = len(ZH_AND_PUNCT_RE.findall(s))
    if allowed_n / n < 0.88:
        return False
    if has_repetition_spam(s):
        return False
    in_v = sum(1 for c in s if c in char2id or c == "\n" or c == " ")
    if in_v / n < min_vocab_cov:
        return False
    return True


def strip_to_vocab(s: str, char2id: Dict[str, int]) -> str:
    # Keep strictly characters present in Hippocampus `char2id` (replace newline with space if needed)
    out = []
    for c in s:
        if c in char2id:
            out.append(c)
        elif c == "\n" and " " in char2id:
            out.append(" ")
    res = re.sub(r" {2,}", " ", "".join(out)).strip()
    return res


def trim_to_complete_sentence(s: str, max_len: int) -> str:
    if len(s) <= max_len:
        return s
    sub = s[:max_len]
    for p in ("。", "！", "？"):
        idx = sub.rfind(p)
        if idx >= max_len // 2:
            return sub[: idx + 1]
    return sub


def split_sentences(s: str) -> List[str]:
    parts = [p.strip() for p in SENT_SPLIT_RE.split(s) if p.strip()]
    return [p for p in parts if len(p) >= 6]


def load_forbid_snippets(root: Path) -> Set[str]:
    forbid: Set[str] = set()
    elem_dir = root / "checkpoints/elementary_chinese_corpus"
    if (elem_dir / "elementary_sents_valid.jsonl").exists():
        for ln in (elem_dir / "elementary_sents_valid.jsonl").open(encoding="utf-8"):
            t = json.loads(ln).get("text", "").strip()
            if len(t) >= 8:
                forbid.add(t[:18])
    if (elem_dir / "elementary_paras_valid.jsonl").exists():
        for ln in (elem_dir / "elementary_paras_valid.jsonl").open(encoding="utf-8"):
            t = json.loads(ln).get("text", "").strip()
            if len(t) >= 8:
                forbid.add(t[:18])
    for vp in [
        root / "checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz",
        root / "checkpoints/v2_hippo_512_grad_v3/clean_coig_valid_300.tsv.gz",
    ]:
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8") as f:
                for ln in f:
                    for col in ln.rstrip("\n").split("\t")[:2]:
                        if len(col.strip()) >= 8:
                            forbid.add(col.strip()[:18])
    nli_val = root / "data/logic_open/cn_nli_val.jsonl"
    if nli_val.exists():
        for ln in nli_val.open(encoding="utf-8"):
            v = json.loads(ln)
            for k in ("p", "h"):
                t = str(v.get(k, "")).strip()
                if len(t) >= 8:
                    forbid.add(t[:18])
    return forbid


def extract_clean_science_paras(root: Path, char2id: Dict[str, int]) -> List[str]:
    paras: List[str] = []
    tb_dir = root / "data/china_textbook"
    for p in sorted(tb_dir.glob("sci_g*.txt")):
        if "_alt" in p.name:
            continue
        raw = p.read_text(encoding="utf-8", errors="ignore")
        buf = []
        for ln in raw.splitlines():
            t = clean_text(ln)
            if len(t) < 8:
                if buf:
                    joined = "".join(buf)
                    if is_clean_zh(joined, char2id, min_len=36, max_len=450, min_zh_ratio=0.75):
                        paras.append(strip_to_vocab(joined, char2id))
                    buf = []
                continue
            if len(ZH_CHAR_RE.findall(t)) / max(len(t), 1) < 0.72:
                continue
            buf.append(t)
        if buf:
            joined = "".join(buf)
            if is_clean_zh(joined, char2id, min_len=36, max_len=450, min_zh_ratio=0.75):
                paras.append(strip_to_vocab(joined, char2id))
    return paras


def main():
    t0 = time.time()
    rng = random.Random(20261223)
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "checkpoints/phase1_chinese_corpus"
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id(root / "checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    forbid = load_forbid_snippets(root)
    print(f"[Phase1 Corpus Builder] Hippocampus vocab={len(char2id)} chars | forbid_guard={len(forbid)}")

    prose_pool: List[str] = []
    prose_chars = Counter()

    # =========================================================================
    # 1. Elementary Chinese + Elementary Science clean prose
    # =========================================================================
    elem_paras_tr = [
        json.loads(ln)
        for ln in (root / "checkpoints/elementary_chinese_corpus/elementary_paras_train.jsonl").open(encoding="utf-8")
    ]
    elem_paras_va = [
        json.loads(ln)
        for ln in (root / "checkpoints/elementary_chinese_corpus/elementary_paras_valid.jsonl").open(encoding="utf-8")
    ]
    for _ in range(6):
        for p in elem_paras_tr:
            t = strip_to_vocab(clean_text(str(p.get("text", ""))), char2id)
            if len(t) >= 30:
                prose_pool.append(t)
                prose_chars["elementary_yw"] += len(t)

    sci_paras = extract_clean_science_paras(root, char2id)
    for _ in range(3):
        for t in sci_paras:
            prose_pool.append(t)
            prose_chars["elementary_sci"] += len(t)
    print(f"  [1/5] Elementary YW+SCI prose: yw={prose_chars['elementary_yw']/1e6:.2f}M, sci={prose_chars['elementary_sci']/1e6:.2f}M")

    # =========================================================================
    # 2. Wikipedia CN (~24M clean prose + passage pool for grounded QA & continuation)
    # =========================================================================
    wiki_path = root / "data/chinese_open/massive_scale/wikipedia_cn.json"
    wiki_passages: List[str] = []
    if wiki_path.exists():
        print("  [2/5] Streaming wikipedia_cn.json...")
        wiki_data = json.loads(wiki_path.read_text(encoding="utf-8"))
        rng.shuffle(wiki_data)
        target_wiki_chars = 24_000_000
        for row in wiki_data:
            if prose_chars["wikipedia_cn"] >= target_wiki_chars:
                break
            raw = clean_text(str(row.get("completion", "")))
            if not raw or raw[:18] in forbid:
                continue
            if any(g in raw for g in BLIND_DEBATE_GUARD):
                continue
            if not is_clean_zh(raw, char2id, min_len=60, max_len=550, min_zh_ratio=0.76, min_vocab_cov=0.97):
                continue
            t = strip_to_vocab(trim_to_complete_sentence(raw, 420), char2id)
            if len(t) >= 55 and t.endswith(END_PUNCT):
                prose_pool.append(t)
                prose_chars["wikipedia_cn"] += len(t)
                if len(wiki_passages) < 25000 and 100 <= len(t) <= 300:
                    wiki_passages.append(t)
        del wiki_data
    print(f"  [2/5] Wikipedia CN clean prose={prose_chars['wikipedia_cn']/1e6:.2f}M chars, passages={len(wiki_passages)}")

    # =========================================================================
    # 3. BELLE 1M: clean prose (~16M) + Reading QA + Summary + Essay + Rewrite
    # =========================================================================
    belle_path = root / "data/chinese_open/massive_scale/belle_1m.json"
    sft_by_task: Dict[str, List[Tuple[str, str]]] = {
        "rc_qa": [],
        "rc_abstain": [],
        "rc_nli": [],
        "summary": [],
        "essay_prompt": [],
        "essay_outline": [],
        "continuation": [],
        "rewrite": [],
    }
    if belle_path.exists():
        print("  [3/5] Scanning belle_1m.json for clean prose + Reading/Summary/Essay/Rewrite...")
        target_belle_chars = 24_000_000
        with belle_path.open(encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                ins = clean_text(str(v.get("instruction", "")))
                inp = clean_text(str(v.get("input", "")))
                out = clean_text(str(v.get("output", "")))
                full_in = f"{ins} {inp}".strip() if inp else ins
                if not full_in or not out:
                    continue
                if full_in[:18] in forbid or out[:18] in forbid:
                    continue
                if any(g in full_in or g in out for g in BLIND_DEBATE_GUARD):
                    continue

                # Add clean outputs to Stage-A fluency prose
                if prose_chars["belle_prose"] < target_belle_chars:
                    if (
                        len(out) >= 60
                        and out.endswith(END_PUNCT)
                        and "\n1." not in out
                        and "1、" not in out
                        and is_clean_zh(out, char2id, min_len=60, max_len=460, min_zh_ratio=0.78, min_vocab_cov=0.97)
                    ):
                        t = strip_to_vocab(trim_to_complete_sentence(out, 380), char2id)
                        if len(t) >= 55:
                            prose_pool.append(t)
                            prose_chars["belle_prose"] += len(t)

                # Filter clean task pairs (must fit inside max_len=512: prompt<=280, output<=220)
                if not (14 <= len(full_in) <= 300 and 12 <= len(out) <= 260):
                    continue
                if not is_clean_zh(full_in, char2id, min_len=14, max_len=300, min_zh_ratio=0.72, min_vocab_cov=0.96):
                    continue
                if not is_clean_zh(out, char2id, min_len=12, max_len=260, min_zh_ratio=0.75, min_vocab_cov=0.97):
                    continue

                fi = strip_to_vocab(full_in, char2id)
                fo = strip_to_vocab(out, char2id)
                if len(fi) < 12 or len(fo) < 10:
                    continue

                # Categorize strictly into Reading QA / Summarization / Essay / Rewrite
                is_list_spam = ("1." in fo and "2." in fo and "3." in fo) or ("- " in fo and fo.count("\n") >= 3)
                if (
                    len(sft_by_task["rc_qa"]) < 26000
                    and len(fi) >= 45
                    and any(k in fi for k in ("根据以下", "根据下面", "阅读下面", "阅读以下", "短文", "文章中", "这段话", "文中"))
                    and any(k in fi for k in ("？", "?", "什么", "为什么", "怎么", "哪", "谁", "多少", "原因", "回答", "请问"))
                    and not any(k in fi for k in ("写一篇", "作文", "翻译"))
                ):
                    sft_by_task["rc_qa"].append((f"[阅读问答]{fi[:260]}", fo[:200]))
                elif (
                    len(sft_by_task["summary"]) < 22000
                    and len(fi) >= 45
                    and len(fo) <= 130
                    and any(k in fi for k in ("总结", "概括", "摘要", "主旨", "归纳", "一句话"))
                    and not is_list_spam
                ):
                    sft_by_task["summary"].append((f"[总结]{fi[:280]}", fo[:140]))
                elif (
                    len(sft_by_task["essay_prompt"]) < 18000
                    and len(fo) >= 95
                    and fo.endswith(END_PUNCT)
                    and not is_list_spam
                    and any(k in fi for k in ("写一篇", "作文", "写一个故事", "写一段", "描写", "短文", "散文", "日记", "寓言"))
                    and not any(k in fi for k in ("广告", "代码", "简历", "邮件", "通知", "新闻稿", "推销"))
                ):
                    sft_by_task["essay_prompt"].append((f"[命题作文]{fi[:180]}", trim_to_complete_sentence(fo, 260)))
                elif (
                    len(sft_by_task["rewrite"]) < 10000
                    and len(fi) >= 24
                    and any(k in fi for k in ("改写", "扩写", "润色", "纠正", "修改", "病句", "通顺"))
                    and not is_list_spam
                ):
                    sft_by_task["rewrite"].append((f"[改写]{fi[:230]}", fo[:220]))

    print(
        f"  [3/5] BELLE prose={prose_chars['belle_prose']/1e6:.2f}M | "
        f"rc_qa={len(sft_by_task['rc_qa'])}, sum={len(sft_by_task['summary'])}, "
        f"essay={len(sft_by_task['essay_prompt'])}, rewrite={len(sft_by_task['rewrite'])}"
    )

    # =========================================================================
    # 4. Commonsense & COIG & BaikeQA pure-JSON clean prose (~12M) + Grounded Reading QA
    # =========================================================================
    qa_pairs_clean: List[Tuple[str, str]] = []
    json_sources = [
        (root / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl", "q", "a"),
        (root / "data/chinese_open/massive_scale/coig_cqia.jsonl", "prompt", "response"),
        (root / "data/chinese_open/baike_qa2019/baike_qa_train.json", "title", "answer"),
    ]
    for src_path, qk, ak in json_sources:
        if not src_path.exists():
            continue
        with src_path.open(encoding="utf-8") as f:
            for ln in f:
                if prose_chars["commonsense_prose"] >= 12_000_000 and len(qa_pairs_clean) >= 20000:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = clean_text(str(v.get(qk, "") or ""))
                a = clean_text(str(v.get(ak, "") or ""))
                if not q or not a or q[:18] in forbid or a[:18] in forbid:
                    continue
                if any(g in q or g in a for g in BLIND_DEBATE_GUARD):
                    continue
                if is_clean_zh(a, char2id, min_len=45, max_len=420, min_zh_ratio=0.76, min_vocab_cov=0.97):
                    ta = strip_to_vocab(trim_to_complete_sentence(a, 360), char2id)
                    if prose_chars["commonsense_prose"] < 12_000_000 and len(ta) >= 45 and ta.endswith(END_PUNCT):
                        prose_pool.append(ta)
                        prose_chars["commonsense_prose"] += len(ta)
                    if len(qa_pairs_clean) < 20000 and is_clean_zh(q, char2id, min_len=6, max_len=60, min_zh_ratio=0.70):
                        tq = strip_to_vocab(q, char2id)
                        bad_forum = any(ta.startswith(p) for p in ("哥们", "楼主", "你好", "您好", "请问", "谢谢", "哈哈", "呵呵"))
                        if (
                            6 <= len(tq) <= 55
                            and 32 <= len(ta) <= 220
                            and ta.endswith("。")
                            and not bad_forum
                            and not split_sentences(ta)[0].endswith(("？", "?"))
                        ):
                            qa_pairs_clean.append((tq, ta))
    rng.shuffle(qa_pairs_clean)
    print(f"  [4/5] Commonsense+COIG+BaikeQA prose={prose_chars['commonsense_prose']/1e6:.2f}M, qa_pairs={len(qa_pairs_clean)}")

    # Build Passage-Grounded Reading QA + Unanswerable ("原文未提及") Abstention pairs!
    # For each (q, a) where a is 2-3 sentences: embed `a` alongside a distractor sentence from
    # Wikipedia so the model MUST read the passage to locate the exact supporting sentences!
    rng.shuffle(wiki_passages)
    abstain_tpls = [
        "短文中没有提到这个问题，无法从原文中得出答案。",
        "原文并未提及相关内容，因此不能凭空作答。",
        "根据所给短文，找不到关于这个问题的依据，我选择诚实拒答。",
        "这篇文章没有涉及这方面的信息，无法回答。",
    ]
    for idx, (q, a) in enumerate(qa_pairs_clean):
        dist = wiki_passages[idx % len(wiki_passages)]
        dist_s = split_sentences(dist)
        if not dist_s:
            continue
        pad_s = dist_s[0][:90]
        if idx % 2 == 0:
            passage = f"{pad_s}{a}"
        else:
            passage = f"{a}{pad_s}"
        passage = passage[:240]
        ans_sents = split_sentences(a)
        concise_ans = ans_sents[0] if ans_sents and len(ans_sents[0]) >= 18 else a[:140]
        if len(sft_by_task["rc_qa"]) < 38000 and len(passage) <= 245 and len(concise_ans) <= 160:
            sft_by_task["rc_qa"].append((f"[阅读问答] 短文:{passage} | 问题:{q}", concise_ans))

        # Every 3rd item also creates a strictly UNANSWERABLE passage-question pair!
        if idx % 3 == 0 and len(sft_by_task["rc_abstain"]) < 5500:
            other_q = qa_pairs_clean[(idx + 777) % len(qa_pairs_clean)][0]
            # Ensure low char overlap so it's genuinely unanswerable
            ov = len(set(other_q) & set(dist[:180])) / max(len(set(other_q)), 1)
            if ov < 0.25:
                sft_by_task["rc_abstain"].append(
                    (f"[阅读问答] 短文:{dist[:220]} | 问题:{other_q}", rng.choice(abstain_tpls))
                )

    # Build Continuation (`[续写]`) & Outline-to-Essay (`[提纲作文]`) from clean multi-sentence prose!
    multi_paras = []
    for p in elem_paras_tr:
        t = strip_to_vocab(clean_text(str(p.get("text", ""))), char2id)
        if 80 <= len(t) <= 260 and t.endswith(END_PUNCT):
            multi_paras.append((t, True))
    for t in wiki_passages[:14000]:
        if 110 <= len(t) <= 260 and t.endswith(END_PUNCT):
            multi_paras.append((t, False))
    for _, essay_txt in sft_by_task["essay_prompt"][:10000]:
        if 110 <= len(essay_txt) <= 260 and essay_txt.endswith(END_PUNCT):
            multi_paras.append((essay_txt, True))
    rng.shuffle(multi_paras)

    for para, is_narrative in multi_paras:
        sents = split_sentences(para)
        if len(sents) < 3:
            continue
        # Continuation: first 1–2 sentences -> remaining sentences!
        if len(sft_by_task["continuation"]) < 12000:
            k_pref = 1 if len(sents[0]) >= 28 else 2
            if k_pref < len(sents):
                pref = "".join(sents[:k_pref])
                cont = "".join(sents[k_pref:])
                if 20 <= len(pref) <= 130 and 45 <= len(cont) <= 210:
                    sft_by_task["continuation"].append((f"[续写]{pref}", cont))

        # Clean multi-beat outline -> full cohesive essay!
        # Extract each sentence's compact core clause (first clause or salient slice, 8–18 chars)
        if len(sft_by_task["essay_outline"]) < 14000 and is_narrative:
            beats = []
            for s in sents[:4]:
                cl = re.split(r"[，。；！？、：]", s)[0].strip()
                if 5 <= len(cl) <= 20:
                    beats.append(cl)
            if len(beats) >= 3:
                outline = " → ".join(beats)
                if len(outline) <= 110 and 85 <= len(para) <= 260:
                    sft_by_task["essay_outline"].append((f"[提纲作文]{outline}", para))

    # =========================================================================
    # 5. OCNLI Reading Judgement (`[阅读判断]`: Entailment / Contradiction / Neutral)
    # =========================================================================
    nli_tpls = {
        1: [
            "符合原文。根据原文内容，可以合理推出「{h}」。",
            "正确。原文的表述直接支持「{h}」这一说法。",
            "符合原文所述，从文中的信息能够推断出「{h}」。",
            "这一说法成立，与原文给出的事实保持一致。",
        ],
        2: [
            "与原文矛盾。原文内容和「{h}」直接冲突，该说法不成立。",
            "不符合原文，这里与文中的表述相矛盾。",
            "错误的说法。根据原文信息，「{h}」与事实相反。",
            "与原文冲突：文章的意思正好否定了「{h}」。",
        ],
        0: [
            "原文未提及。根据原文信息，既不能确认也不能否定「{h}」。",
            "无法判断。原文里没有提供足够线索来证明「{h}」。",
            "短文并未提及这一点，不能据此断定「{h}」是否成立。",
            "原文没有说到这个内容，属于未提及的信息。",
        ],
    }

    def load_nli_file(path: Path, cap_per_label: int) -> List[Tuple[str, str, int]]:
        buckets = {0: [], 1: [], 2: []}
        with path.open(encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                lb = v.get("label")
                if lb not in buckets:
                    continue
                p = strip_to_vocab(clean_text(str(v.get("p", ""))), char2id)
                h = strip_to_vocab(clean_text(str(v.get("h", ""))), char2id)
                if not (10 <= len(p) <= 150 and 6 <= len(h) <= 75):
                    continue
                if any(g in p or g in h for g in BLIND_DEBATE_GUARD):
                    continue
                buckets[lb].append((p, h, lb))
        out_rows = []
        for lb in (0, 1, 2):
            rng.shuffle(buckets[lb])
            out_rows.extend(buckets[lb][:cap_per_label])
        rng.shuffle(out_rows)
        return out_rows

    nli_train_rows = load_nli_file(root / "data/logic_open/cn_nli_train.jsonl", cap_per_label=9000)
    nli_valid_rows = load_nli_file(root / "data/logic_open/cn_nli_val.jsonl", cap_per_label=100)
    for p, h, lb in nli_train_rows:
        if p[:18] in forbid or h[:18] in forbid:
            continue
        ans = rng.choice(nli_tpls[lb]).format(h=h)
        sft_by_task["rc_nli"].append((f"[阅读判断] 原文:{p} | 说法:{h}", ans))

    # =========================================================================
    # Split strictly disjoint held-out validation sets + write compressed files
    # =========================================================================
    sft_train: List[Dict] = []
    sft_valid: List[Dict] = []
    task_stats: Dict[str, Dict[str, int]] = {}

    for tname, pairs in sft_by_task.items():
        rng.shuffle(pairs)
        n_val = 0 if tname == "rc_nli" else min(200, max(40, len(pairs) // 40))
        val_slice = pairs[:n_val]
        tr_slice = pairs[n_val:]
        for src, tgt in val_slice:
            sft_valid.append({"task": tname, "src": src, "tgt": tgt})
        for src, tgt in tr_slice:
            sft_train.append({"task": tname, "src": src, "tgt": tgt})
        task_stats[tname] = {"train": len(tr_slice), "valid": len(val_slice)}

    # Add held-out OCNLI validation rows with ground-truth label!
    for p, h, lb in nli_valid_rows:
        sft_valid.append({
            "task": "rc_nli",
            "src": f"[阅读判断] 原文:{p} | 说法:{h}",
            "tgt": nli_tpls[lb][0].format(h=h),
            "label": lb,
        })
    task_stats["rc_nli"]["valid"] = len(nli_valid_rows)

    rng.shuffle(prose_pool)
    rng.shuffle(sft_train)

    # Write Stage A compressed prose
    stage_a_path = out_dir / "stage_a_prose.txt.gz"
    tot_a_chars = 0
    with gzip.open(stage_a_path, "wt", encoding="utf-8", compresslevel=5) as f:
        for t in prose_pool:
            if tot_a_chars >= 52_000_000:
                break
            f.write(t.replace("\n", " ") + "\n")
            tot_a_chars += len(t)

    # Write Stage B compressed train & valid SFT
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
    print(f"\n[Done in {stats['elapsed_s']}s] Stage A={tot_a_chars/1e6:.2f}M chars | Stage B train={len(sft_train)}, valid={len(sft_valid)}")
    for k, v in task_stats.items():
        print(f"  · {k:14s}: train={v['train']:6d} | valid={v['valid']:4d}")
    print(f"  Files: {stage_a_path.stat().st_size/1e6:.1f} MB, {tr_path.stat().st_size/1e6:.1f} MB, {va_path.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
