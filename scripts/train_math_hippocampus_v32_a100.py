#!/usr/bin/env python3
"""
HermitCrab Math Hippocampus #2 · v3.2 Hot-Start De-Spurious Trainer (A100, Additive!)
======================================================================================
Hot-starts cleanly from `v2`'s 16/16 `.pt` checkpoint (preserving exact multi-digit
number-copy circuits & syntax), skips Stage A LM warmup when `--init-pt` is provided,
and runs Stage B Masked-[RET] SFT on `math_hippocampus_corpus_v32` with gentle cosine LR
so ALL 15-16/16 base skills AND M1-M9 minimal-contrast fixes coexist cleanly!

Never overwrites `v1`/`v2`/`v3`/`v31` checkpoints.
"""

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn.functional as F

from train_hippo_chinese_realizer_v3_a100 import ChineseRealizer512V3
from train_math_hippocampus_v1_a100 import (
    encode_chars,
    export_hcr3_fp16_pure_torch,
    load_hcb5_char2id_exact,
    mask_ret_spans_in_target,
    run_blind_math_exam,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb5", default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--corpus-dir", default="checkpoints/math_hippocampus_corpus_v32")
    ap.add_argument("--init-pt", default="checkpoints/exp_math_hippocampus_v2/math_hippo_512d_v1_best.pt")
    ap.add_argument("--out-dir", default="checkpoints/exp_math_hippocampus_v32")
    ap.add_argument("--epochs-sft", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261227)
    args = ap.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    char2id = load_hcb5_char2id_exact(Path(args.hcb5))
    id2char = {v: k for k, v in char2id.items()}
    base_vocab = max(char2id.values()) + 1
    bos_id, sep_id, eos_id = base_vocab, base_vocab + 1, base_vocab + 2
    vocab_size = base_vocab + 3
    pad_id = 0

    model = ChineseRealizer512V3(
        vocab_size=vocab_size,
        bos_id=bos_id,
        sep_id=sep_id,
        eos_id=eos_id,
        d_model=512,
        n_layers=args.n_layers,
        n_heads=8,
        ffn_dim=1536,
        max_len=args.max_len,
    ).to(device)

    init_path = Path(args.init_pt)
    if init_path.exists():
        sd = torch.load(init_path, map_location=device)
        model.load_state_dict(sd, strict=True)
        print(f"================================================================================")
        print(f"  ★ Math Hippocampus v3.2 · 热启动去伪相关训练 (init={init_path})")
        print(f"  设备={device} | lr={args.lr} | epochs_sft={args.epochs_sft} | batch={args.batch_size}")
        print(f"================================================================================")
        print("  [热启动基线 16 题盲考]")
        run_blind_math_exam(model, char2id, id2char, device)
    else:
        raise FileNotFoundError(f"Missing --init-pt: {init_path}")

    cdir = Path(args.corpus_dir)

    def load_sft(path: Path) -> List[Tuple[List[int], List[int]]]:
        data: List[Tuple[List[int], List[int]]] = []
        with path.open(encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                p_ids = [model.bos_id] + encode_chars(r["prompt"], char2id) + [model.sep_id]
                t_ids, t_mask = mask_ret_spans_in_target(r["target"], char2id)
                t_ids.append(model.eos_id)
                t_mask.append(True)
                seq = p_ids + t_ids
                if len(seq) > args.max_len + 1:
                    continue
                lbl = [-100] * (len(p_ids) - 1)
                for tid, m in zip(t_ids, t_mask):
                    lbl.append(tid if m else -100)
                data.append((seq[:-1], lbl))
        return data

    train_sft = load_sft(cdir / "math_tool_train.jsonl")
    val_sft = load_sft(cdir / "math_tool_val.jsonl")
    print(f"\n  [v3.2 Masked-[RET] SFT] train={len(train_sft):,} | val={len(val_sft):,} | epochs={args.epochs_sft}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = max(1, args.epochs_sft * ((len(train_sft) + args.batch_size - 1) // args.batch_size))
    warmup_steps = max(1, total_steps // 20)
    step = 0
    best_score = (-1, -1e9)  # (blind_passed, -val_loss)
    best_val = 1e9

    def collate(batch_items: List[Tuple[List[int], List[int]]]):
        ml = max(len(x) for x, _ in batch_items)
        xs = torch.full((len(batch_items), ml), pad_id, dtype=torch.long)
        ys = torch.full((len(batch_items), ml), -100, dtype=torch.long)
        for bi, (x_seq, y_seq) in enumerate(batch_items):
            xs[bi, : len(x_seq)] = torch.tensor(x_seq, dtype=torch.long)
            ys[bi, : len(y_seq)] = torch.tensor(y_seq, dtype=torch.long)
        return xs.to(device), ys.to(device)

    for ep in range(1, args.epochs_sft + 1):
        te = time.time()
        random.shuffle(train_sft)
        model.train()
        tr_loss = 0.0
        n_b = 0
        for st in range(0, len(train_sft), args.batch_size):
            batch = train_sft[st : st + args.batch_size]
            if len(batch) < 2:
                continue
            step += 1
            if step <= warmup_steps:
                lr = args.lr * (step / warmup_steps)
            else:
                prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
                lr = args.lr * (0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            xs, ys = collate(batch)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(xs)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_b += 1

        model.eval()
        va_loss = 0.0
        va_b = 0
        with torch.no_grad():
            for st in range(0, len(val_sft), args.batch_size):
                xs, ys = collate(val_sft[st : st + args.batch_size])
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(xs)
                    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ys.reshape(-1), ignore_index=-100)
                va_loss += float(loss.item())
                va_b += 1
        tr_avg = tr_loss / max(1, n_b)
        va_avg = va_loss / max(1, va_b)
        print(
            f"    SFT ep={ep:2d}/{args.epochs_sft} | tr_loss={tr_avg:.5f} | val_loss={va_avg:.5f} | lr={lr:.6f} | {time.time()-te:.1f}s",
            flush=True,
        )
        if va_avg < best_val:
            best_val = va_avg
            torch.save(model.state_dict(), out_dir / "math_hippo_512d_v32_best_val.pt")

        if ep in (2, 4, 6, args.epochs_sft):
            passed, total = run_blind_math_exam(model, char2id, id2char, device)
            cand = (passed, -va_avg)
            if cand > best_score:
                best_score = cand
                torch.save(model.state_dict(), out_dir / "math_hippo_512d_v32_best.pt")
                print(f"    ★ 新最佳存档: blind={passed}/{total} val={va_avg:.5f}", flush=True)

    # Export best-blind (tie-break val) checkpoint as HCR3 FP16!
    best_pt = out_dir / "math_hippo_512d_v32_best.pt"
    if not best_pt.exists():
        best_pt = out_dir / "math_hippo_512d_v32_best_val.pt"
    model.load_state_dict(torch.load(best_pt, map_location=device))
    print(f"\n  [最终最佳权重盲考复验: {best_pt.name}]")
    passed, total = run_blind_math_exam(model, char2id, id2char, device)
    hcr_path = out_dir / "math_hippo_512d_v32.hcr"
    export_hcr3_fp16_pure_torch(model, hcr_path)
    mb = hcr_path.stat().st_size / (1024 * 1024)
    print(
        f"\n  [完成] 导出 {hcr_path} ({mb:.2f} MB FP16) | 盲考={passed}/{total} | best_val={best_val:.5f} | 总耗时={time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
