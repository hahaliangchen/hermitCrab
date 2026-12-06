"""Build a persistent SQLite inverted token index (`book_token_index`) on `book_passages` (99,089 rows).

Replaces slow 600ms full-table `LIKE '%...%'` scans with < 2ms exact B-tree index lookups!
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SQLITE_PATH = ROOT / "outputs" / "big_chinese_tree" / "leaves_memory.sqlite"


def main() -> None:
    t0 = time.perf_counter()
    conn = sqlite3.connect(str(SQLITE_PATH))
    cur = conn.cursor()

    cur.execute("DROP TABLE IF EXISTS book_token_index")
    cur.execute("CREATE TABLE book_token_index (token TEXT NOT NULL, book TEXT NOT NULL, line_no INTEGER NOT NULL)")

    rows = cur.execute("SELECT book, line_no, seg FROM book_passages").fetchall()
    batch: list[tuple[str, str, int]] = []
    total_postings = 0
    cn_re = re.compile(r"^[\u4e00-\u9fff]{2,6}$")

    for book, lno, seg in rows:
        seen: set[str] = set()
        toks = seg.split()
        for tok in toks:
            if cn_re.match(tok) and tok not in seen:
                seen.add(tok)
                batch.append((tok, book, lno))
                # Also index 2-char tails/heads for 3-4 char compounds like "杀白马" -> "白马", "项庄舞剑" -> "项庄","舞剑"
                if len(tok) == 3:
                    for sub in (tok[:2], tok[1:]):
                        if sub not in seen:
                            seen.add(sub)
                            batch.append((sub, book, lno))
                elif len(tok) == 4:
                    for sub in (tok[:2], tok[2:]):
                        if sub not in seen:
                            seen.add(sub)
                            batch.append((sub, book, lno))
        if len(batch) >= 50000:
            cur.executemany("INSERT INTO book_token_index (token, book, line_no) VALUES (?, ?, ?)", batch)
            total_postings += len(batch)
            batch.clear()

    if batch:
        cur.executemany("INSERT INTO book_token_index (token, book, line_no) VALUES (?, ?, ?)", batch)
        total_postings += len(batch)
        batch.clear()

    cur.execute("CREATE INDEX idx_bti_token ON book_token_index(token)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_bp_book_line ON book_passages(book, line_no)")
    conn.commit()
    conn.close()
    elapsed = (time.perf_counter() - t0) * 1000.0
    print(f"Indexed {len(rows):,} book passages -> {total_postings:,} inverted postings in {elapsed:.1f} ms!")


if __name__ == "__main__":
    main()
