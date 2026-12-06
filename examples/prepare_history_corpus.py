"""Cleanly extract and segment local history PDFs into pure-text corpora (100% local CPU).

Usage:
    python examples/prepare_history_corpus.py
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from pypdf import PdfReader

try:
    import jieba  # type: ignore

    HAS_JIEBA = True
except ImportError:
    HAS_JIEBA = False

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "history_washed"

PDF_SPECS = [
    (
        "ershiwushi",
        Path(r"d:\BaiduNetdiskDownload\二十五史经典故事.pdf"),
        6,  # skip front-matter & TOC pages (0-indexed: page 7 onwards is body text)
    ),
    (
        "zizhitongjian",
        Path(r"d:\BaiduNetdiskDownload\资治通鉴经典故事.pdf"),
        5,  # page 6 onwards is body text
    ),
]

# Running header / folio patterns unique to these two illustrated books
HEADER_RE = re.compile(
    r"(?:[一二三四五六七八九十○〇零\d\s]{1,12})?"
    r"(?:史记|汉书|后汉书|三国志|晋书|宋书|南齐书|梁书|陈书|魏书|北齐书|周书|隋书|南史|北史|旧唐书|新唐书|旧五代史|新五代史|宋史|辽史|金史|元史|明史|周纪|秦纪|汉纪|魏纪|晋纪|宋纪|齐纪|梁纪|陈纪|隋纪|唐纪|后梁纪|后唐纪|后晋纪|后汉纪|后周纪)?"
    r"(?:宋·司马光\s*原撰\s*◎\s*)?(?:二十五史经典故事|资治通鉴经典故事)"
)
PAGE_NUM_PREFIX_RE = re.compile(r"^\s*[一二三四五六七八九十○〇零\s]{1,10}(?=[\u4e00-\u9fff])")
CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff，。；！？、：（）《》“”])\s+(?=[\u4e00-\u9fff，。；！？、：（）《》“”])")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])")


def clean_page_text(raw: str) -> list[str]:
    text = raw.replace("\r", "\n")
    text = HEADER_RE.sub("\n", text)
    # Collapse PDF column-wrap newlines and CJK intra-line spaces
    text = re.sub(r"\n+", " ", text)
    text = CJK_SPACE_RE.sub("", text)
    text = PAGE_NUM_PREFIX_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()

    sentences: list[str] = []
    for part in SENT_SPLIT_RE.split(text):
        s = part.strip()
        # Keep genuine prose sentences (skip tiny captions/folio fragments)
        cjk_chars = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        if cjk_chars >= 8:
            sentences.append(s)
    return sentences


def build_fallback_segmenter():
    """Load Shiji vocab for longest-match segmentation if jieba is unavailable."""
    shiji = ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"
    vocab: set[str] = set()
    if shiji.is_file():
        for ln in shiji.read_text(encoding="utf-8").splitlines():
            for w in ln.split():
                if len(w) >= 2:
                    vocab.add(w)
    # Add common post-Han historical entities/verbs so fallback stays sharp
    vocab.update(
        "曹操 刘备 孙权 诸葛亮 关羽 张飞 周瑜 司马懿 刘秀 班超 张衡 李世民 武则天 安禄山 岳飞 文天祥 "
        "朱元璋 郑和 商鞅 苏秦 张仪 廉颇 蔺相如 王翦 李信 蒙恬 智伯瑶 赵襄子 魏桓子 韩康子 "
        "攻打 进攻 击败 打败 攻陷 包围 围困 投降 灭亡 杀害 处死 诛杀 封赏 分封 任命 派遣 率军 辅佐 推荐 联合 反叛 背叛".split()
    )
    max_len = min(6, max((len(w) for w in vocab), default=4))

    def seg(s: str) -> list[str]:
        out: list[str] = []
        i, n = 0, len(s)
        while i < n:
            ch = s[i]
            if ch.isspace():
                i += 1
                continue
            hit = None
            for L in range(min(max_len, n - i), 1, -1):
                cand = s[i : i + L]
                if cand in vocab:
                    hit = cand
                    break
            if hit:
                out.append(hit)
                i += len(hit)
            else:
                out.append(ch)
                i += 1
        return out

    return seg


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Segmenter: {'jieba' if HAS_JIEBA else 'shiji-vocab-fallback'}")
    if HAS_JIEBA:
        jieba.setLogLevel(20)
        # Seed key historical multi-char names into jieba so they never split wrongly
        for name in [
            "智伯瑶", "赵襄子", "魏桓子", "韩康子", "韩虔", "赵籍", "魏斯", "秦始皇", "汉高祖",
            "光武帝", "诸葛亮", "司马懿", "李世民", "武则天", "安禄山", "郭子仪", "朱元璋", "戚继光",
            "王翦", "王贲", "李信", "蒙恬", "商鞅", "苏秦", "张仪", "廉颇", "蔺相如", "卫青", "霍去病",
            "班超", "张衡", "刘秀", "刘备", "曹操", "孙权", "周瑜", "关羽", "张飞", "司马光",
        ]:
            jieba.add_word(name, freq=10000)
        seg_fn = lambda s: [w.strip() for w in jieba.cut(s) if w.strip()]
    else:
        seg_fn = build_fallback_segmenter()

    for key, pdf_path, start_page in PDF_SPECS:
        t0 = time.perf_counter()
        reader = PdfReader(str(pdf_path))
        all_sents: list[str] = []
        total_chars = 0
        for pno in range(start_page, len(reader.pages)):
            txt = reader.pages[pno].extract_text() or ""
            sents = clean_page_text(txt)
            for s in sents:
                total_chars += len(s)
                all_sents.append(s)

        seg_lines = [" ".join(seg_fn(s)) for s in all_sents]
        out_path = OUT_DIR / f"{key}_segmented.txt"
        out_path.write_text("\n".join(seg_lines) + "\n", encoding="utf-8")
        dt = (time.perf_counter() - t0) * 1000.0
        print(
            f"  - {key:14s}: {len(reader.pages)} pages -> {len(seg_lines):5d} sentences "
            f"({total_chars:,} chars) -> {out_path.name} [{dt:.0f} ms]"
        )
        print(f"    Sample: {seg_lines[0][:100] if seg_lines else '(empty)'}")


if __name__ == "__main__":
    main()
