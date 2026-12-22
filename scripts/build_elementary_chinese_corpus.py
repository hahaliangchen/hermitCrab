#!/usr/bin/env python3
"""
Wash the 9 local People's Education Press elementary Chinese textbooks
(`data/china_textbook/yw_g1_1.txt` .. `yw_g6_2.txt`) into a clean, zero-noise
corpus of sentences and multi-sentence paragraphs for:
  1. Elementary Chinese 4-stage training & held-out graduation benchmarks
     (Shrink / Expand-Realize / Summarize / Closed-Loop Short Essay);
  2. Hippocampus 512D Vector-RAG commonsense & Chinese expression corpus.

Strictly removes covers, copyright pages, tables of contents, page numbers,
pinyin-only lines, character/vocabulary tables (`识字表 / 写字表 / 词语表`),
and exercise headers while keeping genuine Chinese narrative/expository prose.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
TEXTBOOK_DIR = ROOT / "data/china_textbook"
OUT_DIR = ROOT / "checkpoints/elementary_chinese_corpus"

NOISE_SECTION_MARKERS = (
    "识字表",
    "写字表",
    "词语表",
    "目 录",
    "目录",
    "图书在版编目",
    "责任编辑",
    "义务教育教科书",
    "全国优秀教材",
    "绿色印刷产品",
    "人民教育出版社",
    "审图号",
    "印次",
    "定价：",
    ".indd",
)

EXERCISE_PREFIXES = (
    "◎",
    "●",
    "◆",
    "△",
    "小练笔",
    "选做",
    "资料袋",
    "阅读链接",
    "日积月累",
    "词句段运用",
    "交流平台",
    "书写提示",
    "字词句运用",
    "语文园地",
    "快乐读书吧",
    "口语交际",
    "习作",
    "默读课文",
    "朗读课文",
    "背诵课文",
    "有感情地朗读",
    "分角色朗读",
    "说说课文",
    "读一读",
    "写一写",
    "抄写",
    "查字典",
)

ZH_RE = re.compile(r"[\u4e00-\u9fff]")
PINYIN_TONE_RE = re.compile(r"[āáǎàēéěèīíǐìōóǒòūúǔùǖǘǚǜ]")
DOT_LEADER_RE = re.compile(r"[·\.…]{3,}")
PAGE_NUM_RE = re.compile(r"^\s*\d+\s*$")
LESSON_TITLE_RE = re.compile(r"^\s*\d+\*?\s+[\u4e00-\u9fff]")


def zh_ratio(s: str) -> float:
    if not s:
        return 0.0
    zh = len(ZH_RE.findall(s))
    return zh / max(len(s), 1)


def clean_line(raw: str) -> str:
    s = raw.replace("\u3000", " ").replace("\u2003", " ").replace("\u00a0", " ")
    # Remove embedded inline pinyin / footnote numbers
    s = re.sub(r"[①②③④⑤⑥⑦⑧⑨⑩\[\]]", "", s)
    s = re.sub(r"\s+", "", s).strip()
    return s


def is_prose_sentence(s: str) -> bool:
    if len(s) < 10 or len(s) > 120:
        return False
    if zh_ratio(s) < 0.72:
        return False
    if PINYIN_TONE_RE.search(s):
        return False
    if DOT_LEADER_RE.search(s):
        return False
    if any(k in s for k in NOISE_SECTION_MARKERS):
        return False
    if s.startswith(EXERCISE_PREFIXES):
        return False
    if s.startswith(("〔", "【", "注：", "注释", "本文选自")) or any(
        q in s for q in ("本文选自", "选作课文", "联系生活", "课后题", "想一想", "填一填", "抄写下面", "注意加点", "联系上下文", "说说你如何", "读下面的", "照样子")
    ):
        return False
    # Exclude standalone character-table rows (e.g. "春冬风雪花飞入姓氏什双国")
    if not any(p in s for p in ("，", "。", "！", "？", "；", "：", "、", "“", "”")):
        return False
    return True


def wash_single_textbook(path: Path) -> Tuple[List[Dict], List[Dict]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    grade_tag = path.stem  # e.g. yw_g3_1
    has_ff = text.count("\x0c") >= 10
    pages = text.split("\x0c") if has_ff else [text]

    paragraphs: List[Dict] = []
    sentences: List[Dict] = []

    in_back_matter = False
    for pi, page in enumerate(pages):
        # Skip first few cover/copyright/TOC pages when form-feeds exist
        if has_ff and pi < 4:
            continue
        lines = [ln.strip() for ln in page.splitlines()]
        joined_page = "".join(lines)
        # Only trigger back-matter cutoff in the last 30% of the textbook (never on the TOC!)
        if (
            has_ff
            and pi > int(len(pages) * 0.70)
            and any(m in joined_page for m in ("识字表", "写字表", "词语表"))
            and len(joined_page) < 1500
        ):
            in_back_matter = True
        if in_back_matter:
            continue
        # Skip TOC pages (many dotted leaders)
        if has_ff and sum(1 for ln in lines if DOT_LEADER_RE.search(ln)) >= 3:
            continue

        # Merge wrapped lines inside the page into natural paragraphs
        cur_para = ""
        for li, ln in enumerate(lines):
            if not has_ff and li > len(lines) * 0.78 and any(m == ln.strip() for m in ("识字表", "写字表", "词语表")):
                break
            if not ln or PAGE_NUM_RE.match(ln):
                continue
            cl = clean_line(ln)
            # Skip pure PDF-font pinyin fragments (e.g. `sU shP`, `zhL`, `shK`) without breaking paragraph!
            if not cl or PAGE_NUM_RE.match(cl) or PINYIN_TONE_RE.search(cl) or DOT_LEADER_RE.search(cl) or zh_ratio(cl) < 0.45:
                continue
            if any(k in cl for k in NOISE_SECTION_MARKERS) or cl.startswith(EXERCISE_PREFIXES):
                if cur_para:
                    if len(cur_para) >= 24 and zh_ratio(cur_para) >= 0.75:
                        paragraphs.append({"grade": grade_tag, "page": pi + 1, "text": cur_para})
                    cur_para = ""
                continue
            # Short standalone headings break paragraphs
            if len(cl) <= 8 and not any(p in cl for p in ("，", "。", "！", "？", "；")):
                if cur_para:
                    if len(cur_para) >= 24 and zh_ratio(cur_para) >= 0.75:
                        paragraphs.append({"grade": grade_tag, "page": pi + 1, "text": cur_para})
                    cur_para = ""
                continue

            cur_para += cl
            if cur_para.endswith(("。", "！", "？", "”")) and len(cur_para) >= 60:
                if zh_ratio(cur_para) >= 0.75 and not PINYIN_TONE_RE.search(cur_para):
                    paragraphs.append({"grade": grade_tag, "page": pi + 1, "text": cur_para})
                cur_para = ""

        if cur_para and len(cur_para) >= 24 and zh_ratio(cur_para) >= 0.75 and not PINYIN_TONE_RE.search(cur_para):
            if not any(k in cur_para for k in NOISE_SECTION_MARKERS) and not cur_para.startswith(EXERCISE_PREFIXES):
                paragraphs.append({"grade": grade_tag, "page": pi + 1, "text": cur_para})

    # Deduplicate paragraphs and split into clean prose sentences
    seen_p = set()
    clean_paras = []
    seen_s = set()
    for p in paragraphs:
        txt = p["text"]
        # Filter out exercise/question prompt paragraphs
        if any(q in txt for q in ("课后题", "想一想", "填一填", "抄写下面", "注意加点", "联系上下文")):
            continue
        if txt in seen_p:
            continue
        seen_p.add(txt)
        # Split sentences while preserving closing punctuation
        raw_parts = re.findall(r"[^。！？]+[。！？]”?", txt)
        good_parts = []
        for s in raw_parts:
            s = s.strip()
            if is_prose_sentence(s):
                good_parts.append(s)
                if s not in seen_s:
                    seen_s.add(s)
                    sentences.append({"grade": grade_tag, "text": s})
        if len(good_parts) >= 2:
            clean_paras.append({"grade": grade_tag, "sentences": good_parts, "text": "".join(good_parts)})

    return clean_paras, sentences


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(TEXTBOOK_DIR.glob("yw_g*.txt"))
    all_paras: List[Dict] = []
    all_sents: List[Dict] = []
    for p in files:
        ps, ss = wash_single_textbook(p)
        print(f"  · {p.name:<14} -> {len(ps):4d} 干净段落 | {len(ss):4d} 干净课文句")
        all_paras.extend(ps)
        all_sents.extend(ss)

    # Deduplicate globally
    uniq_sents = []
    seen = set()
    for x in all_sents:
        if x["text"] not in seen:
            seen.add(x["text"])
            uniq_sents.append(x)

    # Hold out 15% strictly unseen sentences & paragraphs by grade (deterministic stride)
    train_sents, valid_sents = [], []
    for i, x in enumerate(uniq_sents):
        if i % 7 == 0:
            valid_sents.append(x)
        else:
            train_sents.append(x)

    train_paras, valid_paras = [], []
    for i, x in enumerate(all_paras):
        if i % 7 == 0:
            valid_paras.append(x)
        else:
            train_paras.append(x)

    for name, rows in [
        ("elementary_sents_train.jsonl", train_sents),
        ("elementary_sents_valid.jsonl", valid_sents),
        ("elementary_paras_train.jsonl", train_paras),
        ("elementary_paras_valid.jsonl", valid_paras),
    ]:
        with (OUT_DIR / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(
        f"\n★ 小学语文 9 册清洗完成: 总计 {len(all_paras)} 段落 (训 {len(train_paras)} / 留出考 {len(valid_paras)})"
        f" | {len(uniq_sents)} 句 (训 {len(train_sents)} / 留出考 {len(valid_sents)})"
    )
    print("\n[抽样检查 · 干净课文句]:")
    for x in valid_sents[:: max(1, len(valid_sents) // 8)][:8]:
        print(f"  [{x['grade']}] {x['text']}")
    print("\n[抽样检查 · 干净课文段落]:")
    for x in valid_paras[:: max(1, len(valid_paras) // 3)][:3]:
        print(f"  [{x['grade']}] ({len(x['sentences'])}句) {x['text'][:120]}...")


if __name__ == "__main__":
    main()
