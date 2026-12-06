"""Download baike_qa2019 (baike2018qa: 1.5M Chinese QA pairs) into data/chinese_open/baike_qa2019/.

Tries hf-mirror.com first (fast in China), falling back to huggingface.co.
Supports HTTP Range resume and reports progress cleanly.

Usage:
    python examples/download_baike_qa.py
"""

from __future__ import annotations

import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "chinese_open" / "baike_qa2019"

FILES = [
    ("baike_qa_valid.json", "baike2018qa/baike_qa_valid.json"),
    ("baike_qa_train.json", "baike2018qa/baike_qa_train.json"),
]

MIRRORS = [
    "https://hf-mirror.com/datasets/ZhouLV/Chinese-Train-Datasets/resolve/main/",
    "https://huggingface.co/datasets/ZhouLV/Chinese-Train-Datasets/resolve/main/",
]


def pick_working_url(rel_path: str) -> tuple[str, int] | None:
    for base in MIRRORS:
        url = base + rel_path
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                size = int(resp.headers.get("Content-Length", "0") or 0)
                return resp.geturl(), size
        except Exception as exc:
            print(f"  [mirror probe failed] {base} -> {exc}")
    return None


def download_file(local_name: str, rel_path: str) -> bool:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dest = OUT_DIR / local_name
    probed = pick_working_url(rel_path)
    if probed is None:
        print(f"  [ERROR] Could not reach any mirror for {rel_path}")
        return False
    url, expected_size = probed
    existing = dest.stat().st_size if dest.exists() else 0
    if expected_size > 0 and existing == expected_size:
        print(f"  [OK] {local_name} already complete ({existing / (1024*1024):.1f} MB)")
        return True

    headers = {"User-Agent": "Mozilla/5.0"}
    mode = "wb"
    if existing > 0 and (expected_size == 0 or existing < expected_size):
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
        print(f"  Resuming {local_name} from {existing / (1024*1024):.1f} MB ...")
    else:
        existing = 0
        print(f"  Downloading {local_name} ({expected_size / (1024*1024):.1f} MB) from {url[:65]}...")

    req = urllib.request.Request(url, headers=headers)
    t0 = time.perf_counter()
    downloaded = existing
    last_print = t0
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open(mode) as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            now = time.perf_counter()
            if now - last_print >= 3.0:
                speed = (downloaded - existing) / max(now - t0, 1e-6) / (1024 * 1024)
                pct = (100.0 * downloaded / expected_size) if expected_size > 0 else 0.0
                print(
                    f"    {local_name}: {downloaded / (1024*1024):.1f} / {expected_size / (1024*1024):.1f} MB "
                    f"({pct:.1f}%) @ {speed:.2f} MB/s",
                    flush=True,
                )
                last_print = now

    dt = time.perf_counter() - t0
    print(f"  [DONE] {local_name}: {downloaded / (1024*1024):.1f} MB in {dt:.1f} s -> {dest}")
    return True


def main() -> None:
    usage = shutil.disk_usage(str(ROOT))
    free_gb = usage.free / (1024**3)
    print(f"Disk D: free space = {free_gb:.1f} GB")
    if free_gb < 20.0:
        print("Aborting: free disk space below 20 GB safety threshold.")
        sys.exit(2)

    for local_name, rel_path in FILES:
        ok = download_file(local_name, rel_path)
        if not ok:
            sys.exit(1)


if __name__ == "__main__":
    main()
