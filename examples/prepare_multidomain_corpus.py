"""Parallel Pure-CPU Multi-Domain PDF Text Cleaner & Segmenter.

Extracts clean prose sentences from the curated multi-domain book set in
D:\BaiduNetdiskDownload, strips running headers / folio numbers, segments with
jieba, and writes streaming-friendly UTF-8 corpus files to
data/multidomain_washed/.

Usage:
    python examples/prepare_multidomain_corpus.py
"""

from __future__ import annotations

import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = Path(r"D:\BaiduNetdiskDownload")
OUT_DIR = ROOT / "data" / "multidomain_washed"

# Curated non-redundant multi-domain curriculum (skipping duplicates & redundant children's editions)
BOOK_SPECS: list[tuple[str, str, str, int]] = [
    # (key, domain_tag, filename, skip_front_pages)
    ("shiwan_youth", "科普问答", "十万个为什么[青少年版].pdf", 6),
    ("life_tips", "生活技巧", "家庭生活实用技巧全书.pdf", 6),
    ("youth_encyc", "综合百科", "中国青少年百科全书.pdf", 6),
    ("logic_iq", "智力逻辑", "中国少年儿童智力开发百科全书.pdf", 6),
    ("idioms", "成语典故", "中华成语典故.pdf", 6),
    ("stratagems36", "策略谋略", "三十六计经典故事.pdf", 6),
    ("sunzi", "兵法规律", "孙子兵法.pdf", 6),
    ("zhouyi", "周易哲理", "周易.pdf", 6),
]

# Generic running-header stripper for this publisher series
BOOK_TITLE_RE = re.compile(
    r"(?:[一二三四五六七八九十○〇零\d\s]{1,12})?"
    r"(?:十万个为什么|家庭生活实用技巧全书|中国青少年百科全书|中国少年儿童智力开发百科全书|"
    r"中华成语典故|三十六计经典故事|孙子兵法|周易|二十五史经典故事|资治通鉴经典故事)"
    r"(?:[\[（(][^\]）)]{1,10}[\]）)])?"
)
PAGE_NUM_PREFIX_RE = re.compile(r"^\s*[一二三四五六七八九十○〇零\d\s]{1,10}(?=[\u4e00-\u9fff])")
CJK_SPACE_RE = re.compile(r"(?<=[\u4e00-\u9fff，。；！？、：（）《》“”])\s+(?=[\u4e00-\u9fff，。；！？、：（）《》“”])")
SENT_SPLIT_RE = re.compile(r"(?<=[。！？])")


def clean_page_text(raw: str) -> list[str]:
    text = raw.replace("\r", "\n")
    text = BOOK_TITLE_RE.sub("\n", text)
    text = re.sub(r"\n+", " ", text)
    text = CJK_SPACE_RE.sub("", text)
    text = PAGE_NUM_PREFIX_RE.sub("", text)
    text = re.sub(r"\s+", " ", text).strip()

    out: list[str] = []
    for part in SENT_SPLIT_RE.split(text):
        s = part.strip()
        cjk = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
        if cjk >= 8:
            out.append(s)
    return out


def process_one_book(spec: tuple[str, str, str, int]) -> dict:
    import jieba  # type: ignore

    jieba.setLogLevel(20)
    key, domain, filename, skip_pages = spec
    pdf_path = SRC_DIR / filename
    t0 = time.perf_counter()
    if not pdf_path.is_file():
        return {"key": key, "domain": domain, "ok": False, "error": f"missing: {pdf_path}"}

    reader = PdfReader(str(pdf_path))
    n_pages = len(reader.pages)
    text_pages = 0
    total_chars = 0
    seg_lines: list[str] = []

    for pno in range(min(skip_pages, n_pages), n_pages):
        try:
            raw = reader.pages[pno].extract_text() or ""
        except Exception:
            raw = ""
        sents = clean_page_text(raw)
        if sents:
            text_pages += 1
        for s in sents:
            total_chars += len(s)
            toks = [w.strip() for w in jieba.cut(s) if w.strip()]
            if len(toks) >= 4:
                seg_lines.append(" ".join(toks))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{key}_segmented.txt"
    out_path.write_text("\n".join(seg_lines) + ("\n" if seg_lines else ""), encoding="utf-8")
    dt = (time.perf_counter() - t0) * 1000.0
    sample = seg_lines[min(5, len(seg_lines) - 1)][:100] if seg_lines else "(no extractable text)"
    return {
        "key": key,
        "domain": domain,
        "filename": filename,
        "ok": True,
        "pages": n_pages,
        "text_pages": text_pages,
        "sentences": len(seg_lines),
        "chars": total_chars,
        "ms": dt,
        "out": str(out_path),
        "sample": sample,
    }


def main() -> None:
    t_all = time.perf_counter()
    workers = min(len(BOOK_SPECS), max(2, (os.cpu_count() or 4) // 2))
    print(f"Extracting {len(BOOK_SPECS)} multi-domain books in parallel (workers={workers})...\n")
    results: list[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(process_one_book, sp): sp for sp in BOOK_SPECS}
        for fut in as_completed(futs):
            results.append(fut.result())

    # Print in original curriculum order
    order = {sp[0]: i for i, sp in enumerate(BOOK_SPECS)}
    results.sort(key=lambda r: order.get(r["key"], 999))

    tot_sents = 0
    tot_chars = 0
    for r in results:
        if not r.get("ok"):
            print(f"  [SKIP] {r['key']}: {r.get('error')}")
            continue
        tot_sents += r["sentences"]
        tot_chars += r["chars"]
        status = "OK" if r["sentences"] > 100 else "LOW/SCANNED"
        print(
            f"  [{status:11s}] {r['domain']:4s} | {r['filename']:28s} | "
            f"pages={r['text_pages']:3d}/{r['pages']:3d} | sents={r['sentences']:6d} | "
            f"chars={r['chars']:7,d} | {r['ms']:6.0f} ms"
        )
        print(f"                Sample: {r['sample']}")

    print(
        f"\nDone in {(time.perf_counter() - t_all):.2f} s | "
        f"New extracted total: {tot_sents:,} sentences, {tot_chars:,} chars -> {OUT_DIR}"
    )


if __name__ == "__main__":
    main()
