"""Download clean open-source Chinese QA / Question-Generation datasets (CMRC2018 + C3).

Uses hf-mirror.com first (fast in China), falling back to huggingface.co.
Saves raw files + clean unified JSONL into data/chinese_open/qg_datasets/.

Usage:
    python examples/download_qg_datasets.py
"""

from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "chinese_open" / "qg_datasets"

MIRRORS = ["https://hf-mirror.com", "https://huggingface.co"]

REPOS = [
    ("cmrc2018", "hfl/cmrc2018"),
    ("c3", "clue/clue"),
]


def fetch_json(url: str, timeout: int = 15):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(url: str, dest: Path) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, dest.open("wb") as fh:
        total = 0
        while True:
            chunk = resp.read(512 * 1024)
            if not chunk:
                break
            fh.write(chunk)
            total += len(chunk)
    return total


def pull_hf_dataset_parquet_or_json(name: str, repo_id: str, subdir_filter: str | None = None) -> list[Path]:
    saved: list[Path] = []
    for base in MIRRORS:
        try:
            # Use HuggingFace parquet auto-converted branch or main repo tree!
            api_url = f"{base}/api/datasets/{repo_id}/parquet"
            pq_map = fetch_json(api_url)
            target_cfg = subdir_filter if (subdir_filter and subdir_filter in pq_map) else next(iter(pq_map.keys()))
            splits = pq_map[target_cfg]
            print(f"[{name}] Found parquet config '{target_cfg}' via {base}: splits={list(splits.keys())}")
            for split, urls in splits.items():
                for idx, u in enumerate(urls):
                    # Rewrite to mirror host if needed
                    if base == "https://hf-mirror.com" and u.startswith("https://huggingface.co"):
                        u = u.replace("https://huggingface.co", "https://hf-mirror.com", 1)
                    dest = OUT_DIR / name / f"{split}_{idx}.parquet"
                    if dest.is_file() and dest.stat().st_size > 0:
                        print(f"  [OK] {dest.name} ({dest.stat().st_size / 1024:.1f} KB)")
                        saved.append(dest)
                        continue
                    t0 = time.perf_counter()
                    nbytes = download_file(u, dest)
                    print(f"  [DONE] {dest.name}: {nbytes / 1024:.1f} KB in {time.perf_counter() - t0:.1f}s")
                    saved.append(dest)
            return saved
        except Exception as exc:
            print(f"  [{name}] parquet API via {base} failed: {exc}")
    return saved


def convert_cmrc2018_to_jsonl(parquet_files: list[Path]) -> dict:
    """Convert CMRC2018 parquet splits into clean UTF-8 JSONL (context, question, answer)."""
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        try:
            import pandas as pd  # type: ignore
        except ImportError:
            return {"converted": False, "reason": "neither pyarrow nor pandas installed"}
        else:
            pq = None
    else:
        pd = None

    out_jsonl = OUT_DIR / "cmrc2018_qa.jsonl"
    count = 0
    samples = []
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for pf in parquet_files:
            split = pf.stem.split("_")[0]
            if pq is not None:
                rows = pq.read_table(str(pf)).to_pylist()
            else:
                rows = pd.read_parquet(str(pf)).to_dict(orient="records")  # type: ignore
            for row in rows:
                ctx = str(row.get("context", "")).strip()
                q = str(row.get("question", "")).strip()
                ans_obj = row.get("answers", {})
                if isinstance(ans_obj, dict):
                    texts = ans_obj.get("text", [])
                    starts = ans_obj.get("answer_start", [])
                    ans = str(texts[0]).strip() if len(texts) > 0 else ""
                    ans_start = int(starts[0]) if len(starts) > 0 else -1
                else:
                    ans, ans_start = str(ans_obj).strip(), -1
                if not q or not ans:
                    continue
                rec = {"split": split, "context": ctx, "question": q, "answer": ans, "answer_start": ans_start}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
                if len(samples) < 3:
                    samples.append(rec)
    return {"converted": True, "path": str(out_jsonl), "count": count, "samples": samples}


def convert_c3_to_jsonl(parquet_files: list[Path]) -> dict:
    try:
        import pyarrow.parquet as pq  # type: ignore
    except ImportError:
        return {"converted": False, "reason": "pyarrow not installed"}

    out_jsonl = OUT_DIR / "c3_reasoning_qa.jsonl"
    count = 0
    samples = []
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for pf in parquet_files:
            split = pf.stem.split("_")[0]
            rows = pq.read_table(str(pf)).to_pylist()
            for row in rows:
                ctx_raw = row.get("context", [])
                ctx = "\n".join(str(x) for x in ctx_raw) if isinstance(ctx_raw, list) else str(ctx_raw)
                q = str(row.get("question", "")).strip()
                ans = str(row.get("answer", "")).strip()
                choice = row.get("choice", [])
                if not q:
                    continue
                rec = {"split": split, "context": ctx.strip(), "question": q, "answer": ans, "choice": list(choice) if isinstance(choice, (list, tuple)) else []}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                count += 1
                if len(samples) < 2:
                    samples.append(rec)
    return {"converted": True, "path": str(out_jsonl), "count": count, "samples": samples}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cmrc_files = pull_hf_dataset_parquet_or_json("cmrc2018", "hfl/cmrc2018")
    if cmrc_files:
        res1 = convert_cmrc2018_to_jsonl(cmrc_files)
        print("CMRC2018 convert:", res1.get("count"), res1.get("path") or res1.get("reason"))
        for s in res1.get("samples", []):
            print(f"  [CMRC] Q: {s['question']} | A: {s['answer']} | Ctx: {s['context'][:50]}...")

    c3_files = pull_hf_dataset_parquet_or_json("c3", "clue/clue", subdir_filter="c3")
    if c3_files:
        res2 = convert_c3_to_jsonl(c3_files)
        print("C3 convert:", res2.get("count"), res2.get("path") or res2.get("reason"))
        for s in res2.get("samples", []):
            print(f"  [C3]   Q: {s['question']} | A: {s['answer']} | Ctx: {s['context'][:50]}...")


if __name__ == "__main__":
    main()
