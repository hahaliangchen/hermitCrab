"""End-to-End GPU Training, Controlled Scientific Ablation & Fisher-EWC Verification
for our ZERO-Word-Bridge, ZERO-Handcrafted-Feature `SparseDynamic3DEncoder`.

Compares head-to-head on NVIDIA RTX 4070 SUPER (exact same corpus, tokenizer, optimizer, seed):
  1. Old v1 Dense `[B, H, T, T, C]` 5D 3D-Attention memory/speed probe (reproduces v1 OOM/slowdown).
  2. Matched `StandardTransformerEncoder` (same param count, RoPE + RMSNorm + SwiGLU + SDPA).
  3. Our `SparseDynamic3DEncoder` (Sparse Top-K Dynamic 3D Q/K/V + Dynamic 3x6 Fractal FFN).
  4. Genuine End-to-End Fisher-EWC Continual Learning on `.quickagent/blueprint/` (zero dictionaries!).
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.sparse_dynamic_3d import (
    SparseDynamic3DConfig,
    SparseDynamic3DEncoder,
    StandardTransformerEncoder,
    TrainableBilingualTokenizer,
)

DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs" / "sparse_dynamic_3d"
QUICKAGENT_ROOT = Path(r"d:\enterpriseProject\codex-workspace-mcp")


# ======================================================================
# 1. Part A: Real VRAM & Speed Contrast vs Old v1 Dense [B, H, T, T, C]
# ======================================================================
def benchmark_v1_dense_vs_sparse_3d(cfg: SparseDynamic3DConfig, device: torch.device) -> dict[str, Any]:
    """Measure real CUDA peak VRAM & step time of v1 Dense 5D [B,H,T,T,C] vs Sparse Top-K Dynamic 3D."""
    print("\n=== [Part A] 显存与速度实测: 初版稠密 [B,H,T,T,C] vs 稀疏 Top-K 动态 3D vs 标准 Transformer ===")
    B, T = 32, 96
    H = cfg.num_heads
    Dh = cfg.hidden_size // H
    results: dict[str, Any] = {}

    # 1) Old v1 Dense 5D [B, H, T, T, C] (like dynamic_qk_model.py with C=256 relation channels!)
    C_v1 = 256
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    try:
        t0 = time.perf_counter()
        # Simulates 1 layer of v1 dynamic_qk_model.py materializing [B, H, T, T, C]
        q_c = torch.randn(B, H, T, C_v1, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
        k_c = torch.randn(B, H, T, C_v1, 3, device=device, dtype=torch.bfloat16, requires_grad=True)
        scores_5d = torch.einsum("bhtci,bhsci->bhtsc", q_c, k_c)  # [B, H, T, T, C]
        loss = scores_5d.mean()
        loss.backward()
        torch.cuda.synchronize(device)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        results["v1_dense_1layer_C256"] = {"status": "ok", "peak_vram_mb": vram_mb, "step_ms": ms}
        print(f"  [初版稠密 5D · 仅1层 C={C_v1}]  Peak VRAM = {vram_mb:8.1f} MB | 1-step = {ms:7.2f} ms (6层约 {vram_mb*4.5:.0f} MB!)")
        del q_c, k_c, scores_5d, loss
    except torch.cuda.OutOfMemoryError:
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        results["v1_dense_1layer_C256"] = {"status": "CUDA_OOM", "peak_vram_mb": vram_mb}
        print(f"  [初版稠密 5D · 仅1层 C={C_v1}]  💥 CUDA OOM (显存爆炸! Peak={vram_mb:.1f} MB)")
    torch.cuda.empty_cache()

    # 2) Our 6-layer SparseDynamic3DEncoder (FULL 6 layers forward+backward!)
    for label, model in [
        ("sparse_dynamic_3d_6layer", SparseDynamic3DEncoder(cfg).to(device)),
        ("std_transformer_6layer", StandardTransformerEncoder(cfg, ffn_mult=3.5).to(device)),
    ]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        q_ids = torch.randint(4, cfg.vocab_size, (B, T), device=device)
        c_ids = torch.randint(4, cfg.vocab_size, (B, T), device=device)
        mask = torch.ones((B, T), dtype=torch.bool, device=device)
        # Warmup
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.contrastive_loss(q_ids, mask, c_ids, mask)
        loss.backward()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = model.contrastive_loss(q_ids, mask, c_ids, mask)
        loss.backward()
        torch.cuda.synchronize(device)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        n_params = model.count_parameters()
        results[label] = {"params": n_params, "peak_vram_mb": vram_mb, "step_ms": ms}
        print(f"  [{label:26s}] Params = {n_params/1e6:5.2f}M | Peak VRAM = {vram_mb:6.1f} MB | 1-step (双塔6层) = {ms:6.2f} ms")
        del model, q_ids, c_ids, mask, loss
        torch.cuda.empty_cache()

    return results


# ======================================================================
# 2. Part B: Assemble 100% Real, Zero-Leakage Bilingual + Code Corpus
# ======================================================================
def load_real_training_and_val_data(seed: int = 42) -> tuple[list[tuple[str, str]], dict[str, list[tuple[str, str]]]]:
    rng = random.Random(seed)
    train_pairs: list[tuple[str, str]] = []
    val_sets: dict[str, list[tuple[str, str]]] = {"zh_qa": [], "code": [], "bilingual": []}

    # 1) Chinese QA: baike_qa_train (sample 35,000) + baike_qa_valid (512 held-out)
    baike_tr = DATA_DIR / "chinese_open" / "baike_qa2019" / "baike_qa_train.json"
    if baike_tr.exists():
        cnt = 0
        with baike_tr.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if cnt >= 35000:
                    break
                try:
                    row = json.loads(line)
                    q = (str(row.get("title") or "") + " " + str(row.get("desc") or "")).strip()[:220]
                    a = str(row.get("answer") or "").strip()[:360]
                    if len(q) >= 6 and len(a) >= 16:
                        train_pairs.append((q, a))
                        cnt += 1
                except Exception:
                    continue
        print(f"  [Corpus] baike_qa_train: {cnt:,} pairs")

    baike_va = DATA_DIR / "chinese_open" / "baike_qa2019" / "baike_qa_valid.json"
    if baike_va.exists():
        with baike_va.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if len(val_sets["zh_qa"]) >= 512:
                    break
                try:
                    row = json.loads(line)
                    q = (str(row.get("title") or "") + " " + str(row.get("desc") or "")).strip()[:220]
                    a = str(row.get("answer") or "").strip()[:360]
                    if len(q) >= 6 and len(a) >= 16:
                        val_sets["zh_qa"].append((q, a))
                except Exception:
                    continue

    # 2) Chinese Commonsense SFT (train 25,000 + val 512)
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

    sft_tr = DATA_DIR / "chinese_open" / "commonsense" / "zh_commonsense_sft_train0.parquet"
    if sft_tr.exists():
        tbl = pq.read_table(sft_tr, columns=["messages"])
        cnt = 0
        for msgs in tbl["messages"].to_pylist():
            if cnt >= 25000:
                break
            parsed = _parse_sft_msg(msgs)
            if parsed and len(parsed[0]) >= 6 and len(parsed[1]) >= 16:
                train_pairs.append(parsed)
                cnt += 1
        print(f"  [Corpus] zh_commonsense_sft: {cnt:,} pairs")

    sft_va = DATA_DIR / "chinese_open" / "commonsense" / "zh_commonsense_sft_val.parquet"
    if sft_va.exists():
        tbl = pq.read_table(sft_va, columns=["messages"])
        for msgs in tbl["messages"].to_pylist():
            if len(val_sets["zh_qa"]) >= 1024:
                break
            parsed = _parse_sft_msg(msgs)
            if parsed and len(parsed[0]) >= 6 and len(parsed[1]) >= 16:
                val_sets["zh_qa"].append(parsed)

    # 3) Bilingual EN <-> ZH Parallel Alignment (wikihow_en_zh.jsonl: strict 85/15 split!)
    wh_path = DATA_DIR / "chinese_open" / "commonsense" / "wikihow_en_zh.jsonl"
    if wh_path.exists():
        wh_rows = []
        with wh_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    row = json.loads(line)
                    en = str(row.get("en") or "").strip()[:260]
                    zh = str(row.get("zh") or "").strip()[:260]
                    if len(en) >= 8 and len(zh) >= 4:
                        wh_rows.append((zh, en))
                except Exception:
                    continue
        rng.shuffle(wh_rows)
        split_n = max(1, int(len(wh_rows) * 0.85))
        for zh, en in wh_rows[:split_n]:
            train_pairs.append((zh, en))
            train_pairs.append((en, zh))
        val_sets["bilingual"] = wh_rows[split_n : split_n + 512]
        print(f"  [Corpus] wikihow_en_zh: {split_n * 2:,} train (both dirs), {len(val_sets['bilingual'])} val")

    # 4) Open-Source Code <-> Query Pairs (CoSQA Python + Magicoder Rust + Rust-Coder + YSR Rust)
    code_all: list[tuple[str, str]] = []
    # CoSQA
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

    # Magicoder Rust 3.9K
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

    # Rust-Coder 10.8K
    rc_p = DATA_DIR / "code_open" / "rust_coder_train0.parquet"
    if rc_p.exists():
        for row in pq.read_table(rc_p, columns=["instruction", "code"]).to_pylist():
            qt = str(row.get("instruction") or "").strip()[:240]
            ct = str(row.get("code") or "").strip()[:450]
            if len(qt) >= 10 and len(ct) >= 25:
                code_all.append((qt, ct))

    # YSR Rust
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

    rng.shuffle(code_all)
    val_code_n = min(1024, max(256, len(code_all) // 10))
    val_sets["code"] = code_all[:val_code_n]
    train_pairs.extend(code_all[val_code_n:])
    print(f"  [Corpus] Open-Source Code (Rust+Python): {len(code_all) - val_code_n:,} train, {val_code_n} val")

    rng.shuffle(train_pairs)
    print(f"  [Total] Train = {len(train_pairs):,} pairs | Val = zh_qa({len(val_sets['zh_qa'])}), code({len(val_sets['code'])}), bilingual({len(val_sets['bilingual'])})")
    return train_pairs, val_sets


# ======================================================================
# 3. Evaluation Helper: 1-vs-255 Pure Neural Cosine Retrieval (ZERO Rules!)
# ======================================================================
@torch.no_grad()
def evaluate_retrieval(
    model: nn.Module,
    tok: TrainableBilingualTokenizer,
    pairs: list[tuple[str, str]],
    device: torch.device,
    max_len: int = 96,
    pool_size: int = 256,
) -> dict[str, float]:
    model.eval()
    if len(pairs) < 8:
        return {"top1": 0.0, "top5": 0.0, "mrr": 0.0}
    subset = pairs[:pool_size]
    qs = [p[0] for p in subset]
    cs = [p[1] for p in subset]

    q_embs, c_embs = [], []
    bs = 128
    for i in range(0, len(subset), bs):
        qi, qm = tok.encode_batch(qs[i : i + bs], max_len=max_len)
        ci, cm = tok.encode_batch(cs[i : i + bs], max_len=max_len)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            qe, _ = model(qi.to(device), qm.to(device))
            ce, _ = model(ci.to(device), cm.to(device))
        q_embs.append(qe.float())
        c_embs.append(ce.float())

    Q = torch.cat(q_embs, dim=0)  # [N, D]
    C = torch.cat(c_embs, dim=0)  # [N, D]
    sims = Q @ C.T                # [N, N]
    N = sims.size(0)
    diag = sims.diag().unsqueeze(1)
    # 1-based rank of ground-truth diagonal entry among all N candidates
    ranks = 1 + (sims > diag).sum(dim=1).float()
    top1 = float((ranks == 1).float().mean().item() * 100.0)
    top5 = float((ranks <= 5).float().mean().item() * 100.0)
    mrr = float((1.0 / ranks).mean().item())
    return {"top1": round(top1, 2), "top5": round(top5, 2), "mrr": round(mrr, 4)}


def train_encoder(
    name: str,
    model: nn.Module,
    tok: TrainableBilingualTokenizer,
    train_pairs: list[tuple[str, str]],
    val_sets: dict[str, list[tuple[str, str]]],
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 128,
    lr: float = 1.2e-3,
    max_len: int = 96,
) -> dict[str, Any]:
    print(f"\n=== 训练模型: {name} ({model.count_parameters()/1e6:.2f}M params) | {epochs} epochs × {len(train_pairs):,} pairs ===")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02, betas=(0.9, 0.98))
    steps_per_epoch = max(1, len(train_pairs) // batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(20, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    # Pre-tokenize once on CPU RAM so GPU stays saturated at ~100%!
    t_tok0 = time.perf_counter()
    all_q_ids = [tok.encode(q, max_len=max_len) for q, _ in train_pairs]
    all_c_ids = [tok.encode(c, max_len=max_len) for _, c in train_pairs]
    print(f"  Pre-tokenized {len(train_pairs):,} pairs in {time.perf_counter() - t_tok0:.2f}s (ZERO hardcoded bridges!)")

    def _collate(indices: list[int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ql = max(len(all_q_ids[i]) for i in indices)
        cl = max(len(all_c_ids[i]) for i in indices)
        qi = torch.zeros((len(indices), ql), dtype=torch.long)
        qm = torch.zeros((len(indices), ql), dtype=torch.bool)
        ci = torch.zeros((len(indices), cl), dtype=torch.long)
        cm = torch.zeros((len(indices), cl), dtype=torch.bool)
        for bi, idx in enumerate(indices):
            s1, s2 = all_q_ids[idx], all_c_ids[idx]
            qi[bi, : len(s1)] = torch.tensor(s1, dtype=torch.long)
            qm[bi, : len(s1)] = True
            ci[bi, : len(s2)] = torch.tensor(s2, dtype=torch.long)
            cm[bi, : len(s2)] = True
        return qi, qm, ci, cm

    order = list(range(len(train_pairs)))
    rng = random.Random(42)
    t_train0 = time.perf_counter()
    history = []

    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(order)
        ep_loss = 0.0
        ep_acc = 0.0
        ep_t0 = time.perf_counter()
        n_batches = 0
        for start in range(0, len(order) - batch_size + 1, batch_size):
            batch_idx = order[start : start + batch_size]
            qi, qm, ci, cm = _collate(batch_idx)
            qi, qm, ci, cm = qi.to(device, non_blocking=True), qm.to(device, non_blocking=True), ci.to(device, non_blocking=True), cm.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, metrics = model.contrastive_loss(qi, qm, ci, cm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ep_loss += metrics["nce"]
            ep_acc += metrics["batch_top1"]
            n_batches += 1

        ep_sec = time.perf_counter() - ep_t0
        val_zh = evaluate_retrieval(model, tok, val_sets["zh_qa"], device, max_len=max_len)
        val_cd = evaluate_retrieval(model, tok, val_sets["code"], device, max_len=max_len)
        val_bi = evaluate_retrieval(model, tok, val_sets["bilingual"], device, max_len=max_len)
        rec = {
            "epoch": ep,
            "sec": round(ep_sec, 1),
            "train_nce": round(ep_loss / max(1, n_batches), 4),
            "train_batch_top1": round(ep_acc / max(1, n_batches) * 100.0, 2),
            "val_zh_qa": val_zh,
            "val_code": val_cd,
            "val_bilingual": val_bi,
        }
        history.append(rec)
        print(
            f"  Epoch {ep}/{epochs} ({ep_sec:4.1f}s) | NCE={rec['train_nce']:.3f} | "
            f"Val(1v255) ZH_QA Top1={val_zh['top1']:5.1f}% MRR={val_zh['mrr']:.3f} | "
            f"Code Top1={val_cd['top1']:5.1f}% MRR={val_cd['mrr']:.3f} | "
            f"EN↔ZH Top1={val_bi['top1']:5.1f}% MRR={val_bi['mrr']:.3f}"
        )

    total_sec = round(time.perf_counter() - t_train0, 2)
    return {"name": name, "params": model.count_parameters(), "train_sec": total_sec, "final": history[-1], "history": history}


# ======================================================================
# 4. Part C: True End-to-End Fisher-EWC Continual Learning on Blueprints
# ======================================================================
def verify_end_to_end_neural_ewc_on_blueprints(
    model: SparseDynamic3DEncoder,
    tok: TrainableBilingualTokenizer,
    train_pairs: list[tuple[str, str]],
    val_sets: dict[str, list[tuple[str, str]]],
    device: torch.device,
) -> dict[str, Any]:
    print("\n=== [Part C] 真实端到端 Fisher-EWC 持续学习验证（蓝图中文描述 -> 真实 Rust 源码，零词桥/零查表！） ===")
    # 1. Compute Fisher Information Anchor over pretrained data (16 batches)
    fisher_batches = []
    bs = 64
    for i in range(0, min(16 * bs, len(train_pairs)), bs):
        chunk = train_pairs[i : i + bs]
        qi, qm = tok.encode_batch([p[0] for p in chunk], max_len=96)
        ci, cm = tok.encode_batch([p[1] for p in chunk], max_len=96)
        fisher_batches.append((qi, qm, ci, cm))
    t0 = time.perf_counter()
    model.compute_fisher_anchor(fisher_batches, device)
    print(f"  Computed full-network diagonal Fisher anchor ({model.count_parameters()/1e6:.2f}M params) in {time.perf_counter()-t0:.2f}s")

    # 2. Extract real (Chinese blueprint intent, actual Rust source code) pairs from `.quickagent/blueprint/`
    bp_pairs: list[tuple[str, str]] = []
    bp_dir = QUICKAGENT_ROOT / ".quickagent" / "blueprint" / "modules"
    if bp_dir.exists():
        for jf in sorted(bp_dir.rglob("*.js")):
            txt = jf.read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r"(?:/\*\*(?P<doc>[\s\S]*?)\*/\s*)?export\s+class\s+(?P<name>[A-Za-z_0-9]+)[^{]*\{(?P<body>[\s\S]*?)(?=export\s+class|\Z)", txt):
                doc = re.sub(r"\s*\*+\s*", " ", (m.group("doc") or "")).strip()
                body = m.group("body")
                m_anc = re.search(r"static\s+anchors\s*=\s*\[([\s\S]*?)\]", body)
                m_rul = re.search(r"static\s+rules\s*=\s*\[([\s\S]*?)\]", body)
                rules = " ".join(re.findall(r"['\"]([^'\"]{6,180})['\"]", m_rul.group(1))) if m_rul else ""
                if not m_anc:
                    continue
                anchors = [a.replace("\\", "/") for a in re.findall(r"['\"]([^'\"]+)['\"]", m_anc.group(1)) if a.endswith((".rs", ".ts", ".tsx"))]
                intent = f"{doc} {rules}".strip()[:220]
                if len(intent) < 8:
                    continue
                for anc in anchors[:2]:
                    src_p = QUICKAGENT_ROOT / anc
                    if src_p.is_file():
                        code_snippet = src_p.read_text(encoding="utf-8", errors="ignore")[:500]
                        bp_pairs.append((intent, f"// {anc}\n{code_snippet}"))

    if len(bp_pairs) < 4:
        print("  [WARN] Blueprint pairs < 4; skipping blueprint EWC probe.")
        return {"ok": False}

    # Build a hard 64-candidate code distractor pool from real Rust files in QuickAgent!
    distractor_codes = [c for _, c in bp_pairs]
    for rs_p in sorted((QUICKAGENT_ROOT / "src").rglob("*.rs"))[:80]:
        if len(distractor_codes) >= 64:
            break
        rel = rs_p.relative_to(QUICKAGENT_ROOT).as_posix()
        if any(rel in c[:120] for c in distractor_codes):
            continue
        distractor_codes.append(f"// {rel}\n{rs_p.read_text(encoding='utf-8', errors='ignore')[:500]}")

    @torch.no_grad()
    def _eval_bp() -> dict[str, float]:
        model.eval()
        qi, qm = tok.encode_batch([p[0] for p in bp_pairs], max_len=96)
        ci, cm = tok.encode_batch(distractor_codes, max_len=96)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            Q, _ = model(qi.to(device), qm.to(device))
            C, _ = model(ci.to(device), cm.to(device))
        sims = Q.float() @ C.float().T  # [M, 64], ground truth for query i is col i!
        ranks = []
        for i in range(len(bp_pairs)):
            r = 1 + int((sims[i] > sims[i, i]).sum().item())
            ranks.append(r)
        top1 = sum(1 for r in ranks if r == 1) / len(ranks) * 100.0
        top5 = sum(1 for r in ranks if r <= 5) / len(ranks) * 100.0
        mrr = sum(1.0 / r for r in ranks) / len(ranks)
        return {"top1": round(top1, 2), "top5": round(top5, 2), "mrr": round(mrr, 4)}

    bp_before = _eval_bp()
    zh_before = evaluate_retrieval(model, tok, val_sets["zh_qa"], device)
    cd_before = evaluate_retrieval(model, tok, val_sets["code"], device)

    # 3. Run REAL end-to-end neural EWC gradient updates (18 steps, pure backprop through ALL layers!)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    qi, qm = tok.encode_batch([p[0] for p in bp_pairs], max_len=96)
    ci, cm = tok.encode_batch([p[1] for p in bp_pairs], max_len=96)
    qi, qm, ci, cm = qi.to(device), qm.to(device), ci.to(device), cm.to(device)
    ewc_lambda = 25.0
    t_ewc = time.perf_counter()
    model.train()
    for _ in range(18):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            nce_loss, _ = model.contrastive_loss(qi, qm, ci, cm)
        ewc_pen = model.ewc_penalty(device)
        total = nce_loss + ewc_lambda * ewc_pen
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    ewc_ms = round((time.perf_counter() - t_ewc) * 1000.0, 1)

    bp_after = _eval_bp()
    zh_after = evaluate_retrieval(model, tok, val_sets["zh_qa"], device)
    cd_after = evaluate_retrieval(model, tok, val_sets["code"], device)

    print(f"  Blueprint CN->Rust (1v{len(distractor_codes)} 纯神经余弦, 0词桥): BEFORE Top1={bp_before['top1']}% MRR={bp_before['mrr']} -> AFTER Top1={bp_after['top1']}% MRR={bp_after['mrr']} ({ewc_ms} ms GPU)")
    print(f"  防遗忘校验 (ZH_QA): BEFORE Top1={zh_before['top1']}% -> AFTER Top1={zh_after['top1']}% (Δ={zh_after['top1']-zh_before['top1']:+.2f}%)")
    print(f"  防遗忘校验 (Code):  BEFORE Top1={cd_before['top1']}% -> AFTER Top1={cd_after['top1']}% (Δ={cd_after['top1']-cd_before['top1']:+.2f}%)")
    return {
        "ok": True,
        "ewc_gpu_ms": ewc_ms,
        "bp_pairs": len(bp_pairs),
        "bp_before": bp_before,
        "bp_after": bp_after,
        "zh_before": zh_before,
        "zh_after": zh_after,
        "code_before": cd_before,
        "code_after": cd_after,
    }


def main() -> None:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # 1. Load real corpus & fit pure corpus-driven tokenizer (ZERO hardcoded word bridges!)
    train_pairs, val_sets = load_real_training_and_val_data(seed=42)
    t_fit = time.perf_counter()
    sample_texts = [t for p in train_pairs[:40000] for t in p]
    tok = TrainableBilingualTokenizer.fit_from_texts(sample_texts, max_vocab=24576, min_freq=3)
    print(f"  Fitted corpus tokenizer: vocab_size={tok.vocab_size:,} in {time.perf_counter()-t_fit:.2f}s")

    cfg = SparseDynamic3DConfig(
        vocab_size=tok.vocab_size,
        hidden_size=288,        # 96 x 3D groups / 48 x 6D groups!
        num_layers=6,
        num_heads=8,            # head_dim = 36 = 12 x 3D
        num_3d_experts=16,
        top_k_attn=2,
        num_3x6_ffn_experts=8,
        top_k_ffn=2,
        max_seq_len=128,
        dropout=0.08,
    )

    # 2. Part A: Hardware VRAM & Speed profile (v1 Dense 5D vs Sparse 3D vs Standard Transformer)
    hw_profile = benchmark_v1_dense_vs_sparse_3d(cfg, device)

    # 3. Part B: Head-to-head controlled A/B training on RTX 4070 SUPER!
    std_model = StandardTransformerEncoder(cfg, ffn_mult=3.5)
    std_res = train_encoder("StandardTransformer (Baseline)", std_model, tok, train_pairs, val_sets, device, epochs=5)
    del std_model
    torch.cuda.empty_cache()

    sd3_model = SparseDynamic3DEncoder(cfg)
    sd3_res = train_encoder("SparseDynamic3D (Ours)", sd3_model, tok, train_pairs, val_sets, device, epochs=5)

    # 4. Part C: True End-to-End Neural Fisher-EWC on QuickAgent Blueprints
    ewc_res = verify_end_to_end_neural_ewc_on_blueprints(sd3_model, tok, train_pairs, val_sets, device)

    # 5. Measure pure inference latency (GPU & CPU) and save checkpoint!
    sd3_model.eval()
    qi, qm = tok.encode_batch(["资源没释放怎么排查？"], max_len=96)
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(50):
            sd3_model(qi.to(device), qm.to(device))
    torch.cuda.synchronize(device)
    gpu_ms = round((time.perf_counter() - t0) * 1000.0 / 50.0, 2)

    sd3_cpu = sd3_model.to("cpu")
    t1 = time.perf_counter()
    with torch.no_grad():
        for _ in range(20):
            sd3_cpu(qi, qm)
    cpu_ms = round((time.perf_counter() - t1) * 1000.0 / 20.0, 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / "sparse_dynamic_3d.pt"
    report = {
        "hw_profile": hw_profile,
        "baseline_transformer": std_res,
        "sparse_dynamic_3d": sd3_res,
        "neural_ewc_blueprint": ewc_res,
        "inference_single_query_ms": {"gpu_rtx4070s": gpu_ms, "cpu": cpu_ms},
    }
    sd3_cpu.save_checkpoint(ckpt_path, tok, meta=report)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)
    (OUT_DIR / "ablation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ 最终科学消融总结 ================")
    print(f"Checkpoint saved: {ckpt_path} ({ckpt_mb} MB | {sd3_res['params']/1e6:.2f}M trainable params, 0 word-bridge, 0 handcrafted features)")
    print(f"Single-query inference: GPU = {gpu_ms} ms | Pure CPU = {cpu_ms} ms")
    print(f"Standard Transformer ({std_res['params']/1e6:.2f}M, {std_res['train_sec']}s): ZH_QA={std_res['final']['val_zh_qa']} | Code={std_res['final']['val_code']} | EN↔ZH={std_res['final']['val_bilingual']}")
    print(f"Sparse Dynamic 3D    ({sd3_res['params']/1e6:.2f}M, {sd3_res['train_sec']}s): ZH_QA={sd3_res['final']['val_zh_qa']} | Code={sd3_res['final']['val_code']} | EN↔ZH={sd3_res['final']['val_bilingual']}")


if __name__ == "__main__":
    main()
