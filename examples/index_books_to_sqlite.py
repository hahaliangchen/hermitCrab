"""Index all 11 washed books into leaves_memory.sqlite with chapter & dynasty timeline metadata.

Enables genuine multi-step thinking operators:
  - Event window person aggregation (e.g., "鸿门宴的人物有谁？")
  - Chronological / post-era cross-book filtering (e.g., "后世谁提到过刘邦？")
  - Cross-book factual verification without bloating RAM!

Usage:
    python examples/index_books_to_sqlite.py
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "outputs" / "big_chinese_tree" / "leaves_memory.sqlite"

# Ordered historical dynasty timeline (used by chronological thinking operator!)
DYNASTY_ORDER: list[tuple[int, str, tuple[str, ...]]] = [
    (1, "夏商", ("夏朝", "夏本纪", "商朝", "殷本纪", "大禹", "商汤", "夏桀", "商纣")),
    (2, "西周春秋", ("西周", "春秋", "周武王", "周公", "齐桓公", "晋文公", "楚庄王", "孔子", "孙武", "伍子胥", "勾践")),
    (3, "战国", ("战国", "商鞅", "苏秦", "张仪", "廉颇", "蔺相如", "白起", "赵襄子", "智伯瑶", "屈原", "荆轲", "孟尝君")),
    (4, "秦朝", ("秦始皇", "嬴政", "秦朝", "秦二世", "胡亥", "李斯", "蒙恬", "陈胜", "吴广", "秦纪")),
    (5, "西汉", ("西汉", "汉高祖", "刘邦", "项羽", "韩信", "张良", "萧何", "彭越", "樊哙", "鸿门宴", "文帝", "景帝", "汉武帝", "卫青", "霍去病", "司马迁", "张骞")),
    (6, "东汉", ("东汉", "后汉书", "光武帝", "刘秀", "班超", "张衡", "王莽", "蔡伦", "董卓", "黄巾")),
    (7, "三国", ("三国", "三国志", "曹操", "刘备", "孙权", "诸葛亮", "周瑜", "关羽", "张飞", "司马懿", "赤壁", "魏武帝", "曹丕", "吕布", "袁绍")),
    (8, "两晋南北朝", ("晋书", "西晋", "东晋", "司马炎", "祖逖", "谢安", "淝水", "南北朝", "北魏", "孝文帝", "萧道成", "刘裕", "侯景", "陶渊明")),
    (9, "隋唐", ("隋朝", "隋炀帝", "唐朝", "唐太宗", "李世民", "李渊", "武则天", "唐玄宗", "安禄山", "郭子仪", "魏征", "房玄龄", "杜如晦", "李白", "杜甫", "薛仁贵")),
    (10, "五代宋辽金元", ("五代", "宋朝", "赵匡胤", "宋太祖", "司马光", "王安石", "苏轼", "岳飞", "文天祥", "成吉思汗", "忽必烈", "元朝", "资治通鉴")),
    (11, "明清", ("明朝", "朱元璋", "明太祖", "朱棣", "郑和", "戚继光", "张居正", "于谦", "清朝", "康熙", "乾隆", "明史")),
]

NOISE_RE = re.compile(r"(?:周易彩图版|ZHOUYICAITUBAN|FOR THE STUDENTS|经典故事|彩图版|[A-Z]{4,})", re.IGNORECASE)

BOOKS: list[tuple[str, str, Path]] = [
    ("史记", "历史", ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"),
    ("二十五史", "历史", ROOT / "data" / "history_washed" / "ershiwushi_segmented.txt"),
    ("资治通鉴", "历史", ROOT / "data" / "history_washed" / "zizhitongjian_segmented.txt"),
    ("十万个为什么", "科普问答", ROOT / "data" / "multidomain_washed" / "shiwan_youth_segmented.txt"),
    ("家庭生活技巧", "生活日常", ROOT / "data" / "multidomain_washed" / "life_tips_segmented.txt"),
    ("青少年百科", "综合百科", ROOT / "data" / "multidomain_washed" / "youth_encyc_segmented.txt"),
    ("智力开发百科", "智力逻辑", ROOT / "data" / "multidomain_washed" / "logic_iq_segmented.txt"),
    ("中华成语典故", "成语典故", ROOT / "data" / "multidomain_washed" / "idioms_segmented.txt"),
    ("三十六计", "策略谋略", ROOT / "data" / "multidomain_washed" / "stratagems36_segmented.txt"),
    ("孙子兵法", "兵法规律", ROOT / "data" / "multidomain_washed" / "sunzi_segmented.txt"),
    ("周易", "周易哲理", ROOT / "data" / "multidomain_washed" / "zhouyi_segmented.txt"),
]


def detect_era(text: str, prev_era: int, prev_name: str, book: str) -> tuple[int, str]:
    """Detect historical dynasty order from textual cues (tracks chapter progression cleanly)."""
    # Prefer the HIGHEST (latest) dynasty mentioned in a sentence when a later-era figure cites an earlier one!
    best_ord = 0
    best_name = ""
    for e_ord, e_name, cues in DYNASTY_ORDER:
        if book == "史记" and e_ord > 5:
            continue  # 史记 ends at Western Han (Wu Di)
        if any(c in text for c in cues):
            if e_ord > best_ord:
                best_ord = e_ord
                best_name = e_name
    if best_ord > 0:
        return best_ord, best_name
    return prev_era, prev_name


def main() -> None:
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(DB_PATH))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        DROP TABLE IF EXISTS book_passages;
        CREATE TABLE book_passages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            book TEXT NOT NULL,
            domain TEXT NOT NULL,
            line_no INTEGER NOT NULL,
            era_order INTEGER NOT NULL,
            era_name TEXT NOT NULL,
            text TEXT NOT NULL,
            seg TEXT NOT NULL
        );
        """
    )

    rows = []
    for book, domain, path in BOOKS:
        if not path.is_file():
            continue
        cur_era, cur_era_name = (5, "西汉") if book == "史记" else (0, "未知")
        with path.open("r", encoding="utf-8") as fh:
            for lno, raw in enumerate(fh, 1):
                seg = raw.strip()
                if not seg:
                    continue
                txt = NOISE_RE.sub("", seg.replace(" ", "")).strip()
                if len(txt) < 6:
                    continue
                if domain in ("历史", "策略谋略", "成语典故", "兵法规律"):
                    cur_era, cur_era_name = detect_era(txt, cur_era, cur_era_name, book)
                else:
                    cur_era, cur_era_name = 0, domain
                rows.append((book, domain, lno, cur_era, cur_era_name, txt, seg))

    cur.executemany(
        "INSERT INTO book_passages (book, domain, line_no, era_order, era_name, text, seg) VALUES (?, ?, ?, ?, ?, ?, ?)",
        rows,
    )
    cur.executescript(
        """
        CREATE INDEX idx_bp_book_line ON book_passages(book, line_no);
        CREATE INDEX idx_bp_era ON book_passages(era_order);
        """
    )
    conn.commit()
    conn.close()
    dt = time.perf_counter() - t0
    print(f"Indexed {len(rows):,} book passages with dynasty timeline into {DB_PATH.name} in {dt:.2f} s")


if __name__ == "__main__":
    main()
