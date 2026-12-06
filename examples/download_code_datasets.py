"""Download Real Open-Source Rust + Multi-Language Code Datasets via hf-mirror.com.

Datasets pulled (100% open, gated=False):
  1. WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K (10.55 MB JSONL — 3.9K Rust feature->code pairs)
  2. ysr/rust_instruction_dataset (Rust instructions -> code)
  3. CoIR-Retrieval/cosqa (Microsoft CoSQA full queries/corpus/train/valid/test — real search->code benchmark!)
  4. Convence/Rust-Coder (first parquet shard if <= 40 MB — broad Rust idioms & std/crate code)
  5. CoIR-Retrieval/CodeSearchNet (compact retrieval corpus/queries/qrels if <= 45 MB)
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "code_open"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DIRECT_FILES: list[tuple[str, str]] = [
    (
        "magicoder_rust_3.9k.jsonl",
        "https://hf-mirror.com/datasets/WrittenWithRust/Magicoder-OSS-Instruct-Rust-cleaned-3.9K/resolve/main/data-oss_instruct-cleaned_english.jsonl",
    ),
    (
        "ysr_rust_instruct.parquet",
        "https://hf-mirror.com/datasets/ysr/rust_instruction_dataset/resolve/main/data/train-00000-of-00001.parquet",
    ),
    (
        "cosqa_corpus.parquet",
        "https://hf-mirror.com/datasets/CoIR-Retrieval/cosqa/resolve/main/corpus/corpus-00000-of-00001.parquet",
    ),
    (
        "cosqa_queries.parquet",
        "https://hf-mirror.com/datasets/CoIR-Retrieval/cosqa/resolve/main/queries/queries-00000-of-00001.parquet",
    ),
    (
        "cosqa_train.parquet",
        "https://hf-mirror.com/datasets/CoIR-Retrieval/cosqa/resolve/main/data/train-00000-of-00001.parquet",
    ),
    (
        "cosqa_valid.parquet",
        "https://hf-mirror.com/datasets/CoIR-Retrieval/cosqa/resolve/main/data/valid-00000-of-00001.parquet",
    ),
    (
        "cosqa_test.parquet",
        "https://hf-mirror.com/datasets/CoIR-Retrieval/cosqa/resolve/main/data/test-00000-of-00001.parquet",
    ),
]


def download_file(dest: Path, url: str) -> bool:
    if dest.exists() and dest.stat().st_size > 500:
        print(f"  [skip] {dest.name} ({dest.stat().st_size / 1024 / 1024:.2f} MB exists)", flush=True)
        return True
    t0 = time.perf_counter()
    print(f"  [downloading] {dest.name} ...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(req, timeout=90) as r, tmp.open("wb") as f:
            while True:
                chunk = r.read(1024 * 512)
                if not chunk:
                    break
                f.write(chunk)
        tmp.replace(dest)
        print(f"  [done] {dest.name}: {dest.stat().st_size / 1024 / 1024:.2f} MB in {time.perf_counter() - t0:.1f}s", flush=True)
        return True
    except Exception as e:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        print(f"  [warn] failed {dest.name}: {e}", flush=True)
        return False


def discover_and_grab_first_shard(repo: str, subdir: str, out_name: str, max_mb: float = 45.0) -> None:
    dest = OUT_DIR / out_name
    if dest.exists() and dest.stat().st_size > 500:
        print(f"  [skip] {out_name} ({dest.stat().st_size / 1024 / 1024:.2f} MB exists)", flush=True)
        return
    url = f"https://hf-mirror.com/api/datasets/{repo}/tree/main/{subdir}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            items = json.loads(r.read().decode("utf-8"))
        cands = [
            it for it in items
            if it.get("type") == "file"
            and (it["path"].endswith(".parquet") or it["path"].endswith(".jsonl"))
            and 0 < it.get("size", 0) <= max_mb * 1024 * 1024
        ]
        if not cands:
            print(f"  [info] {repo}/{subdir}: no shard <= {max_mb} MB", flush=True)
            return
        pick = cands[0]
        dl_url = f"https://hf-mirror.com/datasets/{repo}/resolve/main/{pick['path']}"
        download_file(dest, dl_url)
    except Exception as e:
        print(f"  [warn] discover {repo}/{subdir}: {e}", flush=True)


def main() -> None:
    print(f"=== 下载开源 Rust + 多语言代码预训练数据集 -> {OUT_DIR} ===", flush=True)
    for fname, url in DIRECT_FILES:
        download_file(OUT_DIR / fname, url)

    # Also pull compact shards of Convence/Rust-Coder & code-alchemy-rust & harmonia rust triples
    discover_and_grab_first_shard("Convence/Rust-Coder", "train", "rust_coder_train0.parquet", max_mb=40.0)
    discover_and_grab_first_shard("adityabhushannagar/code-alchemy-rust", "code-dev", "code_alchemy_rust_dev0.parquet", max_mb=40.0)
    discover_and_grab_first_shard("CoIR-Retrieval/CodeSearchNet", "corpus", "csn_corpus0.parquet", max_mb=45.0)
    discover_and_grab_first_shard("CoIR-Retrieval/CodeSearchNet", "queries", "csn_queries0.parquet", max_mb=25.0)
    discover_and_grab_first_shard("CoIR-Retrieval/CodeSearchNet", "data", "csn_qrels0.parquet", max_mb=25.0)

    print("\n=== 已下载数据集体量与字段巡检 ===", flush=True)
    total_mb = 0.0
    for p in sorted(OUT_DIR.iterdir()):
        if not p.is_file() or p.name.endswith(".part"):
            continue
        mb = p.stat().st_size / 1024 / 1024
        total_mb += mb
        if p.suffix == ".parquet":
            t = pq.read_table(p)
            print(f"  {p.name:34s} | {mb:6.2f} MB | rows={t.num_rows:7,d} | cols={t.column_names}", flush=True)
        elif p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8") as f:
                n_lines = 0
                keys = []
                for ln in f:
                    if ln.strip():
                        if not keys:
                            keys = list(json.loads(ln).keys())
                        n_lines += 1
            print(f"  {p.name:34s} | {mb:6.2f} MB | rows={n_lines:7,d} | keys={keys}", flush=True)
    print(f"总下载体积: {total_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
