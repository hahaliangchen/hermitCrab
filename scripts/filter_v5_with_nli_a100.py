#!/usr/bin/env python3
"""
Use HermitCrab's OWN trained `nli_cross_512d_best.pt` semantic eye on GPU to curate
`phase1_native_chinese_corpus_v5` BEFORE training `zh v5`:
  1. `summary`: drop any candidate summary judged HIGH-CONFIDENCE CONTRADICT (`C > 0.3 && C > E`)
     against its source text (prevents teaching hallucination!);
  2. `outline_essay`: drop any candidate essay with a high-confidence self-contradiction between
     consecutive sentences (`C > 0.8 && C > N + 0.5 && C > E + 0.5`);
  3. `rc_qa`: keep human-labeled NLI entail/contradict checks verbatim.
Merges curated rows onto `stage_b_sft_train_base.jsonl.gz` (79,500 v4.10 rows untouched!)
and writes final `stage_b_sft_train.jsonl.gz`.
"""
import argparse
import gzip
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_nli_cross_512d_a100 import NliCrossEncoder512, encode_pair  # noqa: E402

SENT_RE = re.compile(r"(?<=[。！？；])")


@torch.no_grad()
def score_batch(model, char2id, pairs: List[Tuple[str, str]], device, bs: int = 256) -> List[List[float]]:
    out: List[List[float]] = []
    for i in range(0, len(pairs), bs):
        chunk = pairs[i:i + bs]
        enc = [encode_pair(p, h, char2id, 64, 48) for p, h in chunk]
        ml = max(len(x[0]) for x in enc)
        B = len(enc)
        ids = torch.zeros((B, ml), dtype=torch.long, device=device)
        seg = torch.zeros((B, ml), dtype=torch.long, device=device)
        msk = torch.zeros((B, ml), dtype=torch.bool, device=device)
        for j, (si, sg, _) in enumerate(enc):
            L = len(si)
            ids[j, :L] = torch.tensor(si, dtype=torch.long, device=device)
            seg[j, :L] = torch.tensor(sg, dtype=torch.long, device=device)
            msk[j, :L] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg, _ = model(ids, seg, msk)
        out.extend(lg.float().cpu().tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nli-pt", required=True)
    ap.add_argument("--corpus-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{args.gpu}")
    ckpt = torch.load(args.nli_pt, map_location="cpu")
    char2id = ckpt["char2id"]
    vocab = ckpt["model"]["backbone.char_emb.weight"].shape[0]
    model = NliCrossEncoder512(vocab_size=vocab, dropout=0.0)
    model.load_state_dict(ckpt["model"], strict=True)
    model.to(device).eval()

    cdir = Path(args.corpus_dir)
    cands = [json.loads(ln) for ln in (cdir / "v5_new_candidates.jsonl").open("r", encoding="utf-8")]
    essays = [r for r in cands if r["task"] == "outline_essay"]
    sums = [r for r in cands if r["task"] == "summary"]
    rcs = [r for r in cands if r["task"] == "rc_qa"]
    print(f"Auditing candidates with nli_cross_512d: essays={len(essays)} sums={len(sums)} rc={len(rcs)}", flush=True)

    # 1. Audit summaries: (source_body, summary)
    sum_pairs = [(r["src"].split("\n", 1)[-1], r["tgt"]) for r in sums]
    sum_sc = score_batch(model, char2id, sum_pairs, device)
    kept_sums = []
    drop_sums = 0
    for r, sc in zip(sums, sum_sc):
        n_l, e_l, c_l = sc
        if c_l > 0.3 and c_l > e_l:
            drop_sums += 1
        else:
            kept_sums.append(r)

    # 2. Audit essays: check consecutive sentence pairs for self-contradiction
    epairs: List[Tuple[str, str]] = []
    e_owner: List[int] = []
    for idx, r in enumerate(essays):
        ss = [s.strip() for s in SENT_RE.split(r["tgt"]) if len(s.strip()) >= 8]
        for k in range(len(ss) - 1):
            epairs.append((ss[k], ss[k + 1]))
            e_owner.append(idx)
    e_sc = score_batch(model, char2id, epairs, device)
    bad_essay = set()
    for owner, sc in zip(e_owner, e_sc):
        n_l, e_l, c_l = sc
        if c_l > 0.8 and c_l > n_l + 0.5 and c_l > e_l + 0.5:
            bad_essay.add(owner)
    kept_essays = [r for i, r in enumerate(essays) if i not in bad_essay]

    print(f"  NLI gate results ({time.time()-t0:.1f}s):")
    print(f"    summary       : kept={len(kept_sums)} / {len(sums)} (dropped_contradict={drop_sums})")
    print(f"    outline_essay : kept={len(kept_essays)} / {len(essays)} (dropped_self_contradict={len(bad_essay)})")
    print(f"    rc_qa         : kept={len(rcs)} / {len(rcs)}")

    base_rows = []
    with gzip.open(cdir / "stage_b_sft_train_base.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            base_rows.append(json.loads(ln))
    merged = base_rows + kept_essays + kept_sums + rcs
    random.Random(20261231).shuffle(merged)
    out_gz = cdir / "stage_b_sft_train.jsonl.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as f:
        for r in merged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    report = {
        "base_v410": len(base_rows),
        "sums_kept": len(kept_sums), "sums_dropped": drop_sums,
        "essays_kept": len(kept_essays), "essays_dropped": len(bad_essay),
        "rc_kept": len(rcs), "total_final": len(merged),
        "sec": round(time.time() - t0, 1),
    }
    (cdir / "nli_filter_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote final {out_gz} ({len(merged)} rows) | report={report}", flush=True)


if __name__ == "__main__":
    main()
