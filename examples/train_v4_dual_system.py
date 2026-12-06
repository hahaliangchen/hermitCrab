"""HermitCrab V4: Bounded-Transistor Dual-Stream Scale-Aligned Dual-System Benchmark.

Combines ALL empirical lessons learned from V3 + V3.5:
  1. Physically bounded transistor saturation [0.0, 1.0] -> ZERO 36,633 bf16 norm explosion!
  2. Dual-Stream Decoupling inside System 2:
       - `x_conn`: residual copper wire ONLY (never leaks raw System 1 into System 2!)
       - `r_reason`: starts at STRICT 0.0000; 100% pure Pre-FFN 3D + ReLU^2 Sparse Attention!
  3. Scale-Aligned Final Partnership (`RMSNorm(x_sys1)` + `RMSNorm(r_reason)` with bounded gate [0.35, 0.75])
     + Anti-Shortcut Auxiliary InfoNCE Loss directly on pure `r_reason`!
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

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.pre_ffn_3d_circuit import PreFFN3DCausalCircuit, PreFFN3DCircuitConfig
from bert_simple.sparse_dynamic_3d import TrainableBilingualTokenizer
from examples.run_pre_ffn_3d_both_battlefields import evaluate_circuit_retrieval
from examples.train_sparse_dynamic_3d import load_real_training_and_val_data

OUT_DIR = ROOT / "outputs" / "pre_ffn_3d_circuit"
QUICKAGENT_ROOT = Path(r"d:\enterpriseProject\codex-workspace-mcp")


@torch.no_grad()
def audit_v4_dual_system(
    model: PreFFN3DCausalCircuit,
    tok: TrainableBilingualTokenizer,
    val_sets: dict[str, list[tuple[str, str]]],
    device: torch.device,
) -> dict[str, Any]:
    """Compare Fused (Sys1+Sys2), Sys1-only, and PURE Sys2-only (`r_reason`) + vector norms!"""
    model.eval()
    results: dict[str, Any] = {}
    for mode in ("v4_fused", "v4_sys2_pure", "v4_sys1_only"):
        per_ds = {}
        norms = []
        for k in ("zh_qa", "code", "bilingual"):
            sub = val_sets[k][:256]
            qs, cs = [], []
            for i in range(0, len(sub), 128):
                for arr, src in ((qs, [p[0] for p in sub[i : i + 128]]), (cs, [p[1] for p in sub[i : i + 128]])):
                    ii, mm = tok.encode_batch(src, 96)
                    ii, mm = ii.to(device), mm.to(device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        if mode == "v4_fused":
                            emb, st = model.encode_sequence(ii, mm)
                            if k == "code":
                                norms.append((float(st["sys1_norm"]), float(st["conn_norm"]), float(st["reason_norm"])))
                        elif mode == "v4_sys2_pure":
                            _, st = model.encode_sequence(ii, mm)
                            emb = st["sys2_pure_emb"]
                        else:  # v4_sys1_only
                            x = model.embed(ii)
                            for l in model.sys1:
                                x = l(x, mm)
                            h1 = model.norm_sys1_out(x) * mm.unsqueeze(-1).to(x.dtype)
                            emb, _ = model._pool_tokens(h1, mm, model.embed_proj)
                        arr.append(emb.float())
            Q, C = torch.cat(qs), torch.cat(cs)
            s = Q @ C.T
            ranks = 1 + (s > s.diag().unsqueeze(1)).sum(1).float()
            per_ds[k] = round(float((ranks == 1).float().mean().item() * 100.0), 2)
        if norms:
            per_ds["sys1_norm"] = round(sum(a for a, _, _ in norms) / len(norms), 2)
            per_ds["conn_norm"] = round(sum(b for _, b, _ in norms) / len(norms), 2)
            per_ds["reason_norm"] = round(sum(c for _, _, c in norms) / len(norms), 2)
        results[mode] = per_ds
        extra = f" | ||Sys1||={per_ds['sys1_norm']} | ||x_conn||={per_ds['conn_norm']} | ||r_reason||={per_ds['reason_norm']}" if "sys1_norm" in per_ds else ""
        print(f"  [V4Audit:{mode:13s}] ZH_QA={per_ds['zh_qa']:5.1f}% | Code={per_ds['code']:5.1f}% | EN↔ZH={per_ds['bilingual']:5.1f}%{extra}")
    return results


def main() -> None:
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    train_pairs, val_sets = load_real_training_and_val_data(seed=42)
    sample_texts = [t for p in train_pairs[:40000] for t in p]
    tok = TrainableBilingualTokenizer.fit_from_texts(sample_texts, max_vocab=24576, min_freq=3)

    cfg = PreFFN3DCircuitConfig(
        vocab_size=tok.vocab_size,
        hidden_size=288,
        num_3d_spaces=32,
        sys1_layers=2,
        sys2_layers=4,
        num_heads=8,
        max_seq_len=128,
        dropout=0.08,
        sparsity_target_weight=0.30,
        dual_stream_decoupled=True,
        dual_system_v4=True,
    )
    model = PreFFN3DCausalCircuit(cfg).to(device)
    print(f"\n=== HermitCrab V4 有界晶体管·双流尺度对齐双系统 ({model.count_parameters()/1e6:.2f}M params) ===")

    max_len = 96
    all_q = [tok.encode(q, max_len=max_len) for q, _ in train_pairs]
    all_c = [tok.encode(c, max_len=max_len) for _, c in train_pairs]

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

    epochs = 5
    batch_size = 128
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.4e-3, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = (len(train_pairs) // batch_size) * epochs
    warmup_steps = max(20, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    order = list(range(len(train_pairs)))
    rng = random.Random(42)

    torch.cuda.reset_peak_memory_stats(device)
    t_all = time.perf_counter()
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        rng.shuffle(order)
        ep_t0 = time.perf_counter()
        ep_nce = ep_nce2 = 0.0
        nb = 0
        for st_i in range(0, len(order) - batch_size + 1, batch_size):
            qi, qm, ci, cm = _collate(order[st_i : st_i + batch_size])
            qi, qm = qi.to(device, non_blocking=True), qm.to(device, non_blocking=True)
            ci, cm = ci.to(device, non_blocking=True), cm.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                loss, m = model.contrastive_loss(qi, qm, ci, cm)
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
        rec = {
            "epoch": ep,
            "sec": round(ep_sec, 1),
            "nce": round(ep_nce / max(1, nb), 3),
            "nce_sys2": round(ep_nce2 / max(1, nb), 3),
            "zh_qa": v_zh,
            "code": v_cd,
            "bilingual": v_bi,
        }
        history.append(rec)
        print(
            f"  Epoch {ep}/{epochs} ({ep_sec:4.1f}s) | NCE={rec['nce']:.3f} (Sys2={rec['nce_sys2']:.3f}) | "
            f"ZH_QA Top1={v_zh['top1']:5.1f}% MRR={v_zh['mrr']:.3f} | "
            f"Code Top1={v_cd['top1']:5.1f}% MRR={v_cd['mrr']:.3f} | "
            f"EN↔ZH Top1={v_bi['top1']:5.1f}% | "
            f"3D关断={v_cd['channel_zero_pct']:4.1f}% ReLU²零度={v_cd['attn_zero_pct']:4.1f}%"
        )

    total_sec = round(time.perf_counter() - t_all, 1)
    peak_vram = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

    print("\n=== 1. V4 双系统协作 + 独立 3D 推理流真实查账（检查模长稳定性！） ===")
    v4_audit = audit_v4_dual_system(model, tok, val_sets, device)

    # 2. Full-Network Fisher-EWC on QuickAgent Blueprints
    print("\n=== 2. V4 全网络 Fisher-EWC 蓝图持续学习（零词桥/零查表） ===")
    fisher_batches = [_collate(order[i : i + 64]) for i in range(0, 16 * 64, 64)]
    model.compute_fisher_anchor(fisher_batches, device)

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
                        bp_pairs.append((intent, f"// {anc}\n{src_p.read_text(encoding='utf-8', errors='ignore')[:500]}"))

    distractor_codes = [c for _, c in bp_pairs]
    for rs_p in sorted((QUICKAGENT_ROOT / "src").rglob("*.rs"))[:80]:
        if len(distractor_codes) >= 64:
            break
        rel = rs_p.relative_to(QUICKAGENT_ROOT).as_posix()
        if any(rel in c[:120] for c in distractor_codes):
            continue
        distractor_codes.append(f"// {rel}\n{rs_p.read_text(encoding='utf-8', errors='ignore')[:500]}")

    @torch.no_grad()
    def _eval_bp():
        model.eval()
        qi, qm = tok.encode_batch([p[0] for p in bp_pairs], max_len=96)
        ci, cm = tok.encode_batch(distractor_codes, max_len=96)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            Q, _ = model.encode_sequence(qi.to(device), qm.to(device))
            C, _ = model.encode_sequence(ci.to(device), cm.to(device))
        sims = Q.float() @ C.float().T
        ranks = [1 + int((sims[i] > sims[i, i]).sum().item()) for i in range(len(bp_pairs))]
        return {
            "top1": round(sum(1 for r in ranks if r == 1) / len(ranks) * 100.0, 2),
            "top5": round(sum(1 for r in ranks if r <= 5) / len(ranks) * 100.0, 2),
            "mrr": round(sum(1.0 / r for r in ranks) / len(ranks), 4),
        }

    bp_before = _eval_bp()
    zh_before = evaluate_circuit_retrieval(model, tok, val_sets["zh_qa"], device)
    cd_before = evaluate_circuit_retrieval(model, tok, val_sets["code"], device)

    opt_ewc = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    qi, qm = tok.encode_batch([p[0] for p in bp_pairs], max_len=96)
    ci, cm = tok.encode_batch([p[1] for p in bp_pairs], max_len=96)
    qi, qm, ci, cm = qi.to(device), qm.to(device), ci.to(device), cm.to(device)
    t_ewc = time.perf_counter()
    model.train()
    for _ in range(18):
        opt_ewc.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            nce_l, _ = model.contrastive_loss(qi, qm, ci, cm)
        (nce_l + 25.0 * model.ewc_penalty(device)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_ewc.step()
    ewc_ms = round((time.perf_counter() - t_ewc) * 1000.0, 1)

    bp_after = _eval_bp()
    zh_after = evaluate_circuit_retrieval(model, tok, val_sets["zh_qa"], device)
    cd_after = evaluate_circuit_retrieval(model, tok, val_sets["code"], device)
    print(f"  Blueprint CN->Rust (1v{len(distractor_codes)} 纯神经余弦): BEFORE Top1={bp_before['top1']}% MRR={bp_before['mrr']} -> AFTER Top1={bp_after['top1']}% MRR={bp_after['mrr']} ({ewc_ms} ms GPU)")
    print(f"  防遗忘校验 (ZH_QA): {zh_before['top1']}% -> {zh_after['top1']}% (Δ={zh_after['top1']-zh_before['top1']:+.2f}%)")
    print(f"  防遗忘校验 (Code):  {cd_before['top1']}% -> {cd_after['top1']}% (Δ={cd_after['top1']-cd_before['top1']:+.2f}%)")

    # 3. White-Box Knockout + Sum-Ledger Attribution (now crisp with bounded [0,1] transistors!)
    audit = model.whitebox_causal_audit_retrieval(bp_pairs[0][0], bp_pairs[0][1], tok, device)
    print("\n=== 3. V4 白盒拔插头敲除 + 累加和查账 ===")
    print(f"  Base Cosine={audit['base_cosine']} | 3D通道物理关断={audit['channel_zero_pct']}% | ReLU²注意力纯零={audit['attn_zero_pct']}%")
    print(f"  🔌 拔插头核心因果 3D 通道: {audit['top_causal_3d_spaces'][:4]}")
    print(f"  📒 累加和查账 Top-5 责任词: {audit['sum_ledger_top_tokens'][:5]}")
    print(f"  ✂️ 最低权重/截断词: {audit['sum_ledger_pruned_tokens']}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = OUT_DIR / "pre_ffn_3d_circuit_v4_dual_system.pt"
    report = {
        "params": model.count_parameters(),
        "train_sec": total_sec,
        "peak_vram_mb": peak_vram,
        "history": history,
        "v4_audit": v4_audit,
        "ewc": {"ms": ewc_ms, "bp_before": bp_before, "bp_after": bp_after, "zh_before": zh_before, "zh_after": zh_after, "code_before": cd_before, "code_after": cd_after},
        "whitebox_audit": audit,
    }
    model.to("cpu").save_checkpoint(ckpt_path, tok, meta=report)
    (OUT_DIR / "v4_dual_system_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 Saved V4 checkpoint: {ckpt_path} ({ckpt_path.stat().st_size/1024/1024:.2f} MB) | Total train={total_sec}s | VRAM={peak_vram} MB")


if __name__ == "__main__":
    main()
