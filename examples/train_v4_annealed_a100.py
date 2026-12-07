"""HermitCrab V4 Annealed Dual-System Training on A100 (Sys2 Loss Annealing + Scaled Real Corpus).

Upgrades `train_v4_dual_system.py` with:
  1. Dynamic `L_sys2` weight annealing:
       - Phase 1 (early epochs): strong anti-shortcut weight (e.g. 0.60) to fully wake up pure 3D Sys2 (`r_reason`)
       - Phase 2 (later epochs): smooth cosine anneal down to `sys2_weight_end` (e.g. 0.08) so fused Sys1+Sys2 converges cleanly!
  2. Optional scaled real corpus loading (e.g., 300k baike_qa + full 68k zh_commonsense_sft + balanced Code & EN<->ZH)
     with IDENTICAL zero-leakage held-out validation splits and zero within-batch duplicate collisions!
  3. Best-checkpoint tracking on mean held-out Top-1 across (ZH_QA, Code, EN<->ZH) + per-epoch V4 dual-system audit.
  4. Multi-layer White-Box Knockout + Sum-Ledger Attribution on held-out ZH_QA & Code pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.pre_ffn_3d_circuit import PreFFN3DCausalCircuit, PreFFN3DCircuitConfig
from bert_simple.sparse_dynamic_3d import TrainableBilingualTokenizer
from examples.run_pre_ffn_3d_both_battlefields import evaluate_circuit_retrieval
from examples.train_sparse_dynamic_3d import DATA_DIR, load_real_training_and_val_data
from examples.train_v4_dual_system import audit_v4_dual_system

OUT_DIR = ROOT / "outputs" / "pre_ffn_3d_circuit"


def compute_sys2_weight(epoch: int, epochs: int, start_w: float, end_w: float, hold_epochs: int) -> float:
    """Hold high anti-shortcut weight for `hold_epochs`, then cosine-anneal to `end_w`."""
    if epoch <= hold_epochs:
        return start_w
    rem = max(1, epochs - hold_epochs)
    prog = min(1.0, float(epoch - hold_epochs) / float(rem))
    return end_w + (start_w - end_w) * 0.5 * (1.0 + math.cos(math.pi * prog))


def _parse_sft_msg(raw_m: Any) -> tuple[str, str] | None:
    if isinstance(raw_m, str):
        try:
            raw_m = json.loads(raw_m)
        except Exception:
            return None
    if isinstance(raw_m, list) and len(raw_m) >= 2:
        if isinstance(raw_m[0], list) and len(raw_m[0]) >= 2 and isinstance(raw_m[1], list) and len(raw_m[1]) >= 2:
            return str(raw_m[0][1]).strip()[:220], str(raw_m[1][1]).strip()[:360]
        if isinstance(raw_m[0], dict) and isinstance(raw_m[1], dict):
            return str(raw_m[0].get("content") or "").strip()[:220], str(raw_m[1].get("content") or "").strip()[:360]
    return None


def load_scaled_domain_pools(
    baike_limit: int,
    sft_limit: int,
    seed: int = 42,
) -> tuple[dict[str, list[tuple[str, str]]], dict[str, list[tuple[str, str]]]]:
    """Build exact-same zero-leakage val sets as baseline while unlocking more real baike_qa & sft train rows."""
    # Get EXACT baseline val_sets and exact baseline train split for code & bilingual (zero leakage!)
    _, val_sets = load_real_training_and_val_data(seed=seed)

    val_code_set = set(val_sets["code"])
    val_bi_set = set(val_sets["bilingual"]) | {(en, zh) for zh, en in val_sets["bilingual"]}

    pools: dict[str, list[tuple[str, str]]] = {"baike": [], "sft": [], "code": [], "bilingual": []}

    # 1) baike_qa_train (up to baike_limit real rows from separate train file)
    baike_tr = DATA_DIR / "chinese_open" / "baike_qa2019" / "baike_qa_train.json"
    if baike_tr.exists():
        with baike_tr.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(pools["baike"]) >= baike_limit:
                    break
                try:
                    row = json.loads(line)
                    q = (str(row.get("title") or "") + " " + str(row.get("desc") or "")).strip()[:220]
                    a = str(row.get("answer") or "").strip()[:360]
                    if len(q) >= 6 and len(a) >= 16:
                        pools["baike"].append((q, a))
                except Exception:
                    continue

    # 2) zh_commonsense_sft_train0 (up to sft_limit real rows from separate train file)
    sft_tr = DATA_DIR / "chinese_open" / "commonsense" / "zh_commonsense_sft_train0.parquet"
    if sft_tr.exists():
        tbl = pq.read_table(sft_tr, columns=["messages"])
        for msgs in tbl["messages"].to_pylist():
            if len(pools["sft"]) >= sft_limit:
                break
            parsed = _parse_sft_msg(msgs)
            if parsed and len(parsed[0]) >= 6 and len(parsed[1]) >= 16:
                pools["sft"].append(parsed)

    # 3) wikihow_en_zh train rows strictly excluding val_sets["bilingual"]
    wh_path = DATA_DIR / "chinese_open" / "commonsense" / "wikihow_en_zh.jsonl"
    if wh_path.exists():
        with wh_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    en = str(row.get("en") or "").strip()[:260]
                    zh = str(row.get("zh") or "").strip()[:260]
                    if len(en) >= 8 and len(zh) >= 4 and (zh, en) not in val_bi_set:
                        pools["bilingual"].append((zh, en))
                        pools["bilingual"].append((en, zh))
                except Exception:
                    continue

    # 4) Code train rows strictly excluding val_sets["code"]
    code_all: list[tuple[str, str]] = []
    cosqa_q_p = DATA_DIR / "code_open" / "cosqa_queries.parquet"
    cosqa_c_p = DATA_DIR / "code_open" / "cosqa_corpus.parquet"
    if cosqa_q_p.exists() and cosqa_c_p.exists():
        qmap = {r["_id"]: r["text"] for r in pq.read_table(cosqa_q_p).to_pylist() if "_id" in r}
        cmap = {r["_id"]: r["text"] for r in pq.read_table(cosqa_c_p).to_pylist() if "_id" in r}
        for sp in ("cosqa_train.parquet", "cosqa_valid.parquet", "cosqa_test.parquet"):
            sp_p = DATA_DIR / "code_open" / sp
            if sp_p.exists():
                for r in pq.read_table(sp_p).to_pylist():
                    if float(r.get("score", 0)) > 0:
                        qt = str(qmap.get(r.get("query-id"), "")).strip()[:220]
                        ct = str(cmap.get(r.get("corpus-id"), "")).strip()[:450]
                        if len(qt) >= 6 and len(ct) >= 20:
                            code_all.append((qt, ct))
    mag_p = DATA_DIR / "code_open" / "magicoder_rust_3.9k.jsonl"
    if mag_p.exists():
        with mag_p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    qt = str(row.get("instruction") or row.get("problem") or "").strip()[:240]
                    ct = str(row.get("response") or row.get("solution") or "").strip()[:450]
                    if len(qt) >= 10 and len(ct) >= 25:
                        code_all.append((qt, ct))
                except Exception:
                    continue
    rc_p = DATA_DIR / "code_open" / "rust_coder_train0.parquet"
    if rc_p.exists():
        for row in pq.read_table(rc_p, columns=["instruction", "code"]).to_pylist():
            qt = str(row.get("instruction") or "").strip()[:240]
            ct = str(row.get("code") or "").strip()[:450]
            if len(qt) >= 10 and len(ct) >= 25:
                code_all.append((qt, ct))
    ysr_p = DATA_DIR / "code_open" / "ysr_rust_instruct.parquet"
    if ysr_p.exists():
        cols = pq.read_table(ysr_p).column_names
        qcol = "instruction" if "instruction" in cols else cols[0]
        ccol = "output" if "output" in cols else cols[-1]
        for row in pq.read_table(ysr_p, columns=[qcol, ccol]).to_pylist():
            qt = str(row.get(qcol) or "").strip()[:240]
            ct = str(row.get(ccol) or "").strip()[:450]
            if len(qt) >= 10 and len(ct) >= 25:
                code_all.append((qt, ct))

    pools["code"] = [p for p in code_all if p not in val_code_set]

    print(
        f"  [ScaledPools] baike={len(pools['baike']):,} | sft={len(pools['sft']):,} | "
        f"code={len(pools['code']):,} | bilingual={len(pools['bilingual']):,} | "
        f"val=(zh_qa={len(val_sets['zh_qa'])}, code={len(val_sets['code'])}, bi={len(val_sets['bilingual'])})",
        flush=True,
    )
    return pools, val_sets


def build_collision_free_epoch_batches(
    pool_ranges: dict[str, list[int]],
    repeats: dict[str, int],
    batch_size: int,
    rng: random.Random,
) -> list[list[int]]:
    """Construct balanced mixed batches with ZERO duplicate pair indices inside any single batch!"""
    # Build stratified passes: each pass uses every index at most once, then shuffle batches
    stream: dict[str, list[int]] = {}
    for k, idxs in pool_ranges.items():
        rep = max(1, int(repeats.get(k, 1)))
        seq: list[int] = []
        for _ in range(rep):
            copy_idx = list(idxs)
            rng.shuffle(copy_idx)
            seq.extend(copy_idx)
        stream[k] = seq

    total = sum(len(v) for v in stream.values())
    n_batches = total // batch_size
    if n_batches <= 0:
        return []

    # Proportional quota per batch for each domain so every InfoNCE batch has hard negatives from all domains
    quotas: dict[str, int] = {}
    assigned = 0
    keys = [k for k in ("baike", "sft", "code", "bilingual") if stream.get(k)]
    for k in keys[:-1]:
        q = max(1, int(round(batch_size * len(stream[k]) / total)))
        # Never exceed unique pool size in a single batch!
        q = min(q, len(pool_ranges[k]))
        quotas[k] = q
        assigned += q
    quotas[keys[-1]] = max(1, min(batch_size - assigned, len(pool_ranges[keys[-1]])))

    cursors = {k: 0 for k in keys}
    batches: list[list[int]] = []
    for _ in range(n_batches):
        batch: list[int] = []
        seen: set[int] = set()
        for k in keys:
            q = quotas[k]
            s = stream[k]
            c = cursors[k]
            taken = 0
            while taken < q:
                if c >= len(s):
                    # Wrap cleanly with a fresh shuffle
                    fresh = list(pool_ranges[k])
                    rng.shuffle(fresh)
                    s.extend(fresh)
                idx = s[c]
                c += 1
                if idx not in seen:
                    seen.add(idx)
                    batch.append(idx)
                    taken += 1
            cursors[k] = c
        rng.shuffle(batch)
        batches.append(batch)
    rng.shuffle(batches)
    return batches


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HermitCrab V4 Annealed Dual-System Training")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=1.6e-3)
    p.add_argument("--weight-decay", type=float, default=0.03)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-len", type=int, default=96)
    p.add_argument("--max-vocab", type=int, default=24576)
    p.add_argument("--hidden-size", type=int, default=288)
    p.add_argument("--num-3d-spaces", type=int, default=32)
    p.add_argument("--sys1-layers", type=int, default=2)
    p.add_argument("--sys2-layers", type=int, default=4)
    p.add_argument("--num-heads", type=int, default=8)
    p.add_argument("--sparsity-weight", type=float, default=0.30)
    p.add_argument("--sys2-w-start", type=float, default=0.60)
    p.add_argument("--sys2-w-end", type=float, default=0.08)
    p.add_argument("--sys2-hold-epochs", type=int, default=2)
    p.add_argument("--baike-limit", type=int, default=300000)
    p.add_argument("--sft-limit", type=int, default=70000)
    p.add_argument("--code-repeat", type=int, default=4)
    p.add_argument("--bilingual-repeat", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", type=str, default="v4_scaled300k_a100")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"Device: {device} ({gpu_name})", flush=True)
    print(f"Config: {vars(args)}", flush=True)

    pools, val_sets = load_scaled_domain_pools(args.baike_limit, args.sft_limit, seed=args.seed)

    # Flatten unique pairs and track index ranges per domain
    unique_pairs: list[tuple[str, str]] = []
    pool_ranges: dict[str, list[int]] = {}
    for k in ("baike", "sft", "code", "bilingual"):
        start = len(unique_pairs)
        unique_pairs.extend(pools[k])
        pool_ranges[k] = list(range(start, len(unique_pairs)))

    # Fit bilingual tokenizer on balanced sample across ALL domains (so code & EN tokens are well-represented!)
    tok_samples: list[str] = []
    for k, cap in (("baike", 25000), ("sft", 15000), ("code", 20000), ("bilingual", 2000)):
        for q, c in pools[k][:cap]:
            tok_samples.append(q)
            tok_samples.append(c)
    tok = TrainableBilingualTokenizer.fit_from_texts(tok_samples, max_vocab=args.max_vocab, min_freq=3)

    cfg = PreFFN3DCircuitConfig(
        vocab_size=tok.vocab_size,
        hidden_size=args.hidden_size,
        num_3d_spaces=args.num_3d_spaces,
        sys1_layers=args.sys1_layers,
        sys2_layers=args.sys2_layers,
        num_heads=args.num_heads,
        max_seq_len=max(128, args.max_len + 16),
        dropout=args.dropout,
        sparsity_target_weight=args.sparsity_weight,
        dual_stream_decoupled=True,
        dual_system_v4=True,
    )
    model = PreFFN3DCausalCircuit(cfg).to(device)
    repeats = {"baike": 1, "sft": 1, "code": args.code_repeat, "bilingual": args.bilingual_repeat}
    eff_epoch_size = sum(len(pool_ranges[k]) * repeats[k] for k in pool_ranges)
    print(
        f"\n=== HermitCrab V4 大语料均衡退火版 ({model.count_parameters()/1e6:.2f}M params) | "
        f"Unique={len(unique_pairs):,} | EpochViews={eff_epoch_size:,} | "
        f"Sys2权重 {args.sys2_w_start}->{args.sys2_w_end} (保持{args.sys2_hold_epochs}轮后余弦退火) ===",
        flush=True,
    )

    t_tok = time.perf_counter()
    all_q = [tok.encode(q, max_len=args.max_len) for q, _ in unique_pairs]
    all_c = [tok.encode(c, max_len=args.max_len) for _, c in unique_pairs]
    print(f"Pre-tokenized {len(unique_pairs):,} unique pairs in {time.perf_counter() - t_tok:.1f}s (vocab={tok.vocab_size:,})", flush=True)

    def _collate(indices: list[int]):
        ql = max(len(all_q[i]) for i in indices)
        cl = max(len(all_c[i]) for i in indices)
        qi = torch.zeros((len(indices), ql), dtype=torch.long)
        qm = torch.zeros((len(indices), ql), dtype=torch.bool)
        ci = torch.zeros((len(indices), cl), dtype=torch.long)
        cm = torch.zeros((len(indices), cl), dtype=torch.bool)
        for bi, idx in enumerate(indices):
            s1, s2 = all_q[idx], all_c[idx]
            qi[bi, : len(s1)] = torch.tensor(s1, dtype=torch.long)
            qm[bi, : len(s1)] = True
            ci[bi, : len(s2)] = torch.tensor(s2, dtype=torch.long)
            cm[bi, : len(s2)] = True
        return qi, qm, ci, cm

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    rng = random.Random(args.seed)
    steps_per_ep = eff_epoch_size // args.batch_size
    total_steps = steps_per_ep * args.epochs
    warmup_steps = max(40, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    t_all = time.perf_counter()
    history: list[dict[str, Any]] = []
    best_mean_top1 = -1.0
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None

    for ep in range(1, args.epochs + 1):
        sys2_w = compute_sys2_weight(ep, args.epochs, args.sys2_w_start, args.sys2_w_end, args.sys2_hold_epochs)
        batches = build_collision_free_epoch_batches(pool_ranges, repeats, args.batch_size, rng)
        model.train()
        ep_t0 = time.perf_counter()
        ep_nce = ep_nce2 = 0.0
        nb = 0
        for batch_idxs in batches:
            qi, qm, ci, cm = _collate(batch_idxs)
            qi, qm = qi.to(device, non_blocking=True), qm.to(device, non_blocking=True)
            ci, cm = ci.to(device, non_blocking=True), cm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, m = model.contrastive_loss(qi, qm, ci, cm, sys2_loss_weight=sys2_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_nce += m["nce"]
            ep_nce2 += m["nce_sys2"]
            nb += 1

        ep_sec = time.perf_counter() - ep_t0
        v_zh = evaluate_circuit_retrieval(model, tok, val_sets["zh_qa"], device)
        v_cd = evaluate_circuit_retrieval(model, tok, val_sets["code"], device)
        v_bi = evaluate_circuit_retrieval(model, tok, val_sets["bilingual"], device)
        mean_top1 = round((v_zh["top1"] + v_cd["top1"] + v_bi["top1"]) / 3.0, 2)

        rec: dict[str, Any] = {
            "epoch": ep,
            "steps": nb,
            "sys2_loss_weight": round(sys2_w, 4),
            "lr": round(scheduler.get_last_lr()[0], 6),
            "sec": round(ep_sec, 1),
            "nce": round(ep_nce / max(1, nb), 3),
            "nce_sys2": round(ep_nce2 / max(1, nb), 3),
            "mean_top1": mean_top1,
            "zh_qa": v_zh,
            "code": v_cd,
            "bilingual": v_bi,
        }

        print(
            f"  Epoch {ep:2d}/{args.epochs} ({ep_sec:5.1f}s, {nb} steps) | w_s2={sys2_w:.2f} | "
            f"NCE={rec['nce']:.3f} (Sys2={rec['nce_sys2']:.3f}) | "
            f"ZH_QA={v_zh['top1']:5.1f}% (MRR={v_zh['mrr']:.3f}) | "
            f"Code={v_cd['top1']:5.1f}% (MRR={v_cd['mrr']:.3f}) | "
            f"EN↔ZH={v_bi['top1']:5.1f}% | Mean={mean_top1:5.2f}% | "
            f"3D关断={v_cd['channel_zero_pct']:4.1f}% ReLU²零={v_cd['attn_zero_pct']:4.1f}%",
            flush=True,
        )

        ep_audit = audit_v4_dual_system(model, tok, val_sets, device)
        rec["v4_audit"] = ep_audit
        history.append(rec)

        if mean_top1 > best_mean_top1:
            best_mean_top1 = mean_top1
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_sec = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        print(f"\n=== 恢复最佳轮次 Checkpoint (Epoch {best_epoch}, Mean Top-1 = {best_mean_top1:.2f}%) ===", flush=True)

    print("\n=== 1. V4 大语料均衡退火版双系统拆账审计（Fused vs Pure-Sys2 vs Sys1-Only） ===", flush=True)
    final_audit = audit_v4_dual_system(model, tok, val_sets, device)
    final_zh = evaluate_circuit_retrieval(model, tok, val_sets["zh_qa"], device)
    final_cd = evaluate_circuit_retrieval(model, tok, val_sets["code"], device)
    final_bi = evaluate_circuit_retrieval(model, tok, val_sets["bilingual"], device)
    g_vals = (0.35 + 0.40 * torch.sigmoid(model.sys_fusion_logit.detach().float())).cpu()
    fusion_gate_stats = {
        "mean": round(float(g_vals.mean().item()), 4),
        "min": round(float(g_vals.min().item()), 4),
        "max": round(float(g_vals.max().item()), 4),
    }
    print(f"  Fusion gate g (Sys2 weight in [0.35, 0.75]): {fusion_gate_stats}", flush=True)

    print("\n=== 2. 跨层白盒拔插头敲除 + 累加和查账（留出样本零作弊） ===", flush=True)
    audits: dict[str, Any] = {}
    for label, pair in [("zh_qa", val_sets["zh_qa"][0]), ("code", val_sets["code"][0])]:
        a = model.whitebox_causal_audit_retrieval(pair[0], pair[1], tok, device, max_len=args.max_len)
        audits[label] = {"query": pair[0][:100], "audit": a}
        print(f"  [{label}] Query: {pair[0][:80]}", flush=True)
        print(f"    Base Cosine={a['base_cosine']} | 3D关断={a['channel_zero_pct']}% | ReLU²纯零={a['attn_zero_pct']}%", flush=True)
        print(f"    🔌 Top 因果 3D 通道: {a['top_causal_3d_spaces'][:4]}", flush=True)
        print(f"    📒 跨层累加和 Top-5 责任词: {a['sum_ledger_top_tokens'][:5]}", flush=True)
        print(f"    ✂️ 最低贡献/截断词: {a['sum_ledger_pruned_tokens']}", flush=True)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / f"pre_ffn_3d_circuit_{args.tag}.pt"
    report_path = OUT_DIR / f"{args.tag}_report.json"
    report = {
        "tag": args.tag,
        "gpu": gpu_name,
        "args": vars(args),
        "params": model.count_parameters(),
        "unique_train_pairs": len(unique_pairs),
        "epoch_views": eff_epoch_size,
        "train_sec": total_sec,
        "peak_vram_mb": peak_vram,
        "best_epoch": best_epoch,
        "best_mean_top1": best_mean_top1,
        "final_metrics": {"zh_qa": final_zh, "code": final_cd, "bilingual": final_bi},
        "final_v4_audit": final_audit,
        "fusion_gate_stats": fusion_gate_stats,
        "whitebox_audits": audits,
        "history": history,
    }
    model.to("cpu").save_checkpoint(ckpt_path, tok, meta=report)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"\n💾 Saved: {ckpt_path} ({ckpt_path.stat().st_size/1024/1024:.2f} MB) | "
        f"Report: {report_path} | Total train={total_sec}s | Peak VRAM={peak_vram} MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
