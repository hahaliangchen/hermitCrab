"""Download Real Open-Source Chinese Human Commonsense Datasets (via hf-mirror.com)."""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "chinese_open" / "commonsense"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    ("wikihow_en_zh.jsonl", "https://hf-mirror.com/datasets/cahya/wikihow-en-zh/resolve/main/train.jsonl"),
    ("zh_commonsense_sft_val.parquet", "https://hf-mirror.com/datasets/hellorobot/zh-common-sense-sft-v1/resolve/main/val-00000.parquet"),
    ("zh_commonsense_sft_train0.parquet", "https://hf-mirror.com/datasets/hellorobot/zh-common-sense-sft-v1/resolve/main/train-00000.parquet"),
]


def download_file(dest: Path, url: str) -> None:
    if dest.exists() and dest.stat().st_size > 1000:
        print(f"  [skip] {dest.name} ({dest.stat().st_size/1024/1024:.2f} MB already exists)")
        return
    t0 = time.perf_counter()
    print(f"  [downloading] {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
        while True:
            chunk = r.read(1024 * 512)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dest)
    print(f"  [done] {dest.name}: {dest.stat().st_size/1024/1024:.2f} MB in {time.perf_counter()-t0:.1f}s", flush=True)


def main() -> None:
    for fname, url in FILES:
        download_file(OUT_DIR / fname, url)

    # Inspect schemas & samples
    wh = OUT_DIR / "wikihow_en_zh.jsonl"
    with wh.open("r", encoding="utf-8") as f:
        lines = [json.loads(line) for _, line in zip(range(2), f)]
    print("\n[wikihow_en_zh] keys:", list(lines[0].keys()), "sample:", str(lines[0])[:180])

    for p_name in ("zh_commonsense_sft_val.parquet", "zh_commonsense_sft_train0.parquet"):
        pf = pq.read_table(OUT_DIR / p_name)
        print(f"\n[{p_name}] rows={pf.num_rows:,} cols={pf.column_names}")
        row0 = {c: pf[c][0].as_py() for c in pf.column_names}
        print("  sample 0:", str(row0)[:260])
        row1 = {c: pf[c][1].as_py() for c in pf.column_names}
        print("  sample 1:", str(row1)[:260])


if __name__ == "__main__":
    main()
