#!/usr/bin/env python3
"""
HermitCrab V2 · Clean-Data Hippocampus 512D Graduation Trainer (`v2_hippo_512_grad_v3`, `HCB5 v1`).

Design & Iron Laws (`AGENTS.md`):
1. 100% 0-bit FROZEN 4-layer 512D Backbone + CutHead + SwapHead + FunctionWordGate512 from
   `checkpoints/v2_hippo_512_grad_v2/hippo_512d.hcb` -> Items 1, 2, 3 stay 100% locked PASS!
2. Zero-leakage clean multi-domain factual Chinese QA corpus (strips raw forum fluff like `"你好！"` /
   `"....."` / `"楼上说得对"` and creative-writing SFT prompts like `"写一篇小红书"`):
   - Held-out Clean Graduation Valid (`0/300` overlap with train/cal!):
       * `clean_commonsense_valid_300.tsv.gz` (strictly held-out 300 clean first-sentence factual QA from `zh_commonsense_sft_15k.jsonl`)
       * `clean_coig_valid_300.tsv.gz` (strictly held-out 300 clean factual QA from `coig_cqia.jsonl`)
   - Legacy Reference: untouched `baike_qa_valid_300.tsv.gz` (logged transparently alongside clean benchmarks)
   - Train / Cal: remaining `zh_commonsense_sft_train0.parquet` + `zh_commonsense_sft_15k.jsonl` + `coig_cqia.jsonl` + strictly washed `baike_qa`
3. Clean Stage-A `SurfaceRecallHead512` polish (`B=1024` symmetric InfoNCE on frozen 512D content-gated vectors, ~30s on A100!).
4. Cooperative Dual-Path Fusion (`score = surf_sim + 0.50 * idf_cov`, using ONLY Hippocampus's own unsupervised segmentation +
   neural `FunctionWordGate512`, ZERO hardcoded tables, ZERO extra model parameters!) with `surf.null_floor` calibrated
   strictly on unseen same-domain held-out calibration traps (`cal_pairs`).
5. Exports clean backward-compatible `HCB5 v1` (`hippo_512d.hcb`, 68.2 MB) + `hippo_graduation_report.json` to isolated
   `checkpoints/v2_hippo_512_grad_v3/`.
"""

import argparse
import gzip
import json
import math
import random
import re
import struct
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from polish_hippo_512d_a100_v3 import (
    load_hcb5_binary,
    pool_weighted,
    precompute_gate_char_masks,
)
from train_hippo_512d import (
    D_MODEL,
    FFN_DIM,
    HCB5_MAGIC,
    HCB5_VERSION,
    MAX_REL_DIST,
    NUM_HEADS,
    NUM_LAYERS,
    SURF_DIM,
    FunctionWordGate512,
    HippoTransformer512,
    LargeCorpusBootstrapper,
    SurfaceRecallHead512,
    build_gate_features,
    classify_sentence_roles_gpu,
    is_boundary_punct,
    load_function_word_examples,
    pool_surface_sig_gpu,
    strip_zh,
)

IDF_FUSION_ALPHA = 0.50

FLUFF_PATTERNS = (
    "楼上",
    "楼主",
    "你好",
    "您好",
    "同意",
    "评论",
    "谢谢",
    "皮毛",
    "不知道",
    "不清楚",
    "沙发",
    "赞同",
    "放心吧",
    "如题",
    "不完全是这样",
    "不一定",
    "看情况",
    "我也是",
    "同问",
    "顶一下",
    "路过",
    "哈哈",
    "呵呵",
    "无语",
    "没用过",
    "不好说",
    "见仁见智",
)

CREATIVE_PROMPT_PATTERNS = (
    "写一篇",
    "小红书",
    "翻译",
    "润色",
    "续写",
    "写一首",
    "生成",
    "改写",
    "帮我写",
    "请写",
    "模仿",
    "编一个",
    "扮演",
    "作文",
    "文案",
    "广告",
    "标题是",
    "写一个",
    "写一段",
    "扩写",
    "缩写",
    "总结以下",
    "以下文本",
    "下面这段",
    "请根据以下",
)


def is_factual_question(q: str) -> bool:
    q = q.strip()
    if any(k in q for k in CREATIVE_PROMPT_PATTERNS):
        return False
    qz = re.findall(r"[\u4e00-\u9fff]", q)
    return 6 <= len(qz) <= 36


def extract_first_clean_sent(text: str) -> Optional[str]:
    """Extract the FIRST self-contained factual Chinese sentence (never jumps deep into generic disclaimers!)."""
    t = re.sub(r"[#>*`\[\]]", "", text).replace("\r", "\n").strip()
    parts = [p.strip().replace("\t", " ") for p in re.split(r"[\n。！？]", t) if p.strip()]
    # Only inspect the first 2 sentences so we never grab buried generic disclaimers ("服药期间避免辛辣...")!
    for p in parts[:2]:
        if p.endswith((":", "：", "…", "..")):
            continue
        zh = re.findall(r"[\u4e00-\u9fff]", p)
        if not (12 <= len(zh) <= 44) or len(p) > 48:
            continue
        if any(k in p for k in FLUFF_PATTERNS):
            continue
        if p.startswith(("这个", "那个", "这些", "那些", "因为", "所以", "但是", "不过", "然而", "最后", "其实")):
            continue
        return p + "。"
    return None


def is_clean_baike_pair(q: str, a: str) -> bool:
    q, a = q.strip(), a.strip()
    if not q or not a:
        return False
    qz = re.findall(r"[\u4e00-\u9fff]", q)
    az = re.findall(r"[\u4e00-\u9fff]", a)
    if not (6 <= len(qz) <= 38) or not (12 <= len(az) <= 44):
        return False
    if a.endswith((":", "：", "…", "..")) or "....." in a or "??" in a:
        return False
    if any(k in a for k in FLUFF_PATTERNS):
        return False
    if a.startswith(("这个", "那个", "这些", "那些", "因为", "所以", "但是", "不过", "然而", "那中国", "看来", "并把")):
        return False
    return True


def load_clean_splits(root: Path, seed: int):
    import pandas as pd

    rng = random.Random(seed)

    def find_file(name: str) -> Optional[Path]:
        for base in (root / "data_clean", root / "data/chinese_open/commonsense", root / "data/chinese_open/massive_scale"):
            p = base / name
            if p.exists():
                return p
        return None

    # 1. Clean Commonsense 15k -> strictly hold out 300 for `clean_commonsense_valid_300` (ZERO overlap with train/cal!)
    p_cs15 = find_file("zh_commonsense_sft_15k.jsonl")
    cs15_all: List[Tuple[str, str]] = []
    seen_a: Set[str] = set()
    if p_cs15 is not None:
        with p_cs15.open("r", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = (v.get("q") or "").strip().replace("\t", " ").replace("\n", " ")
                a = extract_first_clean_sent(v.get("a") or "")
                if a and is_factual_question(q) and a not in seen_a and q.rstrip("？?。！") != a.rstrip("？?。！"):
                    seen_a.add(a)
                    cs15_all.append((q[:48], a[:48]))
    rng.shuffle(cs15_all)
    clean_cs_valid_300 = cs15_all[:300]
    cs15_rest = cs15_all[300:]

    val_guard_q: Set[str] = {q[:20] for q, _ in clean_cs_valid_300}
    val_guard_a: Set[str] = {a[:20] for _, a in clean_cs_valid_300}

    # 2. COIG-CQIA -> strictly hold out 300 for `clean_coig_valid_300`
    p_coig = find_file("coig_cqia.jsonl")
    coig_all: List[Tuple[str, str]] = []
    seen_cq: Set[str] = set()
    if p_coig is not None:
        with p_coig.open("r", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = (v.get("prompt") or "").strip().replace("\t", " ").replace("\n", " ")
                a = extract_first_clean_sent(v.get("response") or "")
                if a and is_factual_question(q) and a not in seen_cq and q[:20] not in val_guard_q and a[:20] not in val_guard_a and q.rstrip("？?。！") != a.rstrip("？?。！"):
                    seen_cq.add(a)
                    coig_all.append((q[:48], a[:48]))
    rng.shuffle(coig_all)
    clean_coig_valid_300 = coig_all[:300]
    for q, a in clean_coig_valid_300:
        val_guard_q.add(q[:20])
        val_guard_a.add(a[:20])
    coig_rest = [(q, a) for q, a in coig_all[300:] if q[:20] not in val_guard_q and a[:20] not in val_guard_a]

    # 3. Legacy BaikeQA valid 300 (strictly guarded against train leakage!)
    legacy_baike_valid_300: List[Tuple[str, str]] = []
    p_bkv_gz = root / "checkpoints/v2_hippo_512_grad_v2/baike_qa_valid_300.tsv.gz"
    with gzip.open(p_bkv_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) == 2:
                legacy_baike_valid_300.append((parts[0], parts[1]))
                val_guard_q.add(parts[0][:20])
                val_guard_a.add(parts[1][:20])

    # 4. Clean Commonsense Train (zh_commonsense_sft_train0.parquet + non-val cs15_rest, 0% overlap with valid!)
    cs_train_all: List[Tuple[str, str]] = []
    seen_cs_a: Set[str] = set()
    for q, a in cs15_rest:
        if a not in seen_cs_a and q[:20] not in val_guard_q and a[:20] not in val_guard_a:
            seen_cs_a.add(a)
            cs_train_all.append((q, a))
    p_cs_tr = find_file("zh_commonsense_sft_train0.parquet")
    if p_cs_tr is not None:
        df_t = pd.read_parquet(p_cs_tr)
        for raw_m in df_t["messages"]:
            try:
                turns = json.loads(raw_m) if isinstance(raw_m, str) else raw_m
                q = str(turns[0][1]).strip().replace("\t", " ").replace("\n", " ")
                a = extract_first_clean_sent(str(turns[1][1]))
            except Exception:
                continue
            if a and is_factual_question(q) and a not in seen_cs_a and q[:20] not in val_guard_q and a[:20] not in val_guard_a and q.rstrip("？?。！") != a.rstrip("？?。！"):
                seen_cs_a.add(a)
                cs_train_all.append((q[:48], a[:48]))
    rng.shuffle(cs_train_all)

    # 5. Strictly washed BaikeQA train
    baike_washed: List[Tuple[str, str]] = []
    p_bk_gz = root / "checkpoints/v2_hippo_512_grad_v2/baike_qa_clean_450k.tsv.gz"
    with gzip.open(p_bk_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) != 2:
                continue
            q, a = parts[0].strip(), parts[1].strip()
            if is_clean_baike_pair(q, a) and q[:20] not in val_guard_q and a[:20] not in val_guard_a:
                baike_washed.append((q[:48], a[:48]))
    rng.shuffle(baike_washed)

    # Hold out 3 same-domain calibration blocks (600 CS + 600 COIG + 600 Baike) for zero-peeking floor calibration!
    n_cal_cs = min(600, len(cs_train_all) // 10)
    n_cal_cq = min(600, len(coig_rest) // 5)
    n_cal_bk = min(600, len(baike_washed) // 20)
    cal_blocks = {
        "cs": cs_train_all[:n_cal_cs],
        "coig": coig_rest[:n_cal_cq],
        "baike": baike_washed[:n_cal_bk],
    }

    cs_tr = cs_train_all[n_cal_cs:]
    cq_tr = coig_rest[n_cal_cq:]
    bk_tr = baike_washed[n_cal_bk:]

    # Final strict zero-leakage assertion!
    tr_qs_set = {q[:20] for q, _ in (cs_tr + cq_tr + bk_tr)}
    tr_as_set = {a[:20] for _, a in (cs_tr + cq_tr + bk_tr)}
    assert not any(q[:20] in tr_qs_set or a[:20] in tr_as_set for q, a in clean_cs_valid_300), "Leak in clean_cs_valid_300!"
    assert not any(q[:20] in tr_qs_set or a[:20] in tr_as_set for q, a in clean_coig_valid_300), "Leak in clean_coig_valid_300!"

    train_triples = (
        [(q, a, 0) for q, a in bk_tr]
        + [(q, a, 1) for q, a in cs_tr]
        + [(q, a, 2) for q, a in cq_tr]
    )
    print(
        f"[Zero-Leakage Clean Multi-Domain Corpus Built]\n"
        f"  Train: washed_baike={len(bk_tr)} + clean_cs={len(cs_tr)} + clean_coig={len(cq_tr)} -> total={len(train_triples)}\n"
        f"  Cal  : cs={len(cal_blocks['cs'])}, coig={len(cal_blocks['coig'])}, baike={len(cal_blocks['baike'])}\n"
        f"  Valid (0% overlap verified!): clean_cs_valid={len(clean_cs_valid_300)} | clean_coig_valid={len(clean_coig_valid_300)} | legacy_baike_valid={len(legacy_baike_valid_300)}",
        flush=True,
    )
    return train_triples, cal_blocks, clean_cs_valid_300, clean_coig_valid_300, legacy_baike_valid_300


def export_hcb5_v1_binary(
    out_path: Path,
    model: HippoTransformer512,
    gate: FunctionWordGate512,
    lex_counts: Dict[str, List[int]],
    surf: SurfaceRecallHead512,
    char2id: Dict[str, int],
    boot: LargeCorpusBootstrapper,
    seed: int,
) -> int:
    """Export clean bit-exact `HCB5 v1` binary checkpoint (68.2 MB, zero overhead!)."""
    def write_str(f, s: str) -> None:
        b = s.encode("utf-8")
        f.write(struct.pack("<I", len(b)))
        f.write(b)

    def write_f32_tensor(f, t: torch.Tensor) -> None:
        arr = t.detach().cpu().to(torch.float32).contiguous().numpy()
        f.write(arr.tobytes())

    def write_linear(f, lin: nn.Linear) -> None:
        f.write(struct.pack("<QQ", lin.in_features, lin.out_features))
        write_f32_tensor(f, lin.weight)
        if lin.bias is not None:
            f.write(struct.pack("<B", 1))
            write_f32_tensor(f, lin.bias)
        else:
            f.write(struct.pack("<B", 0))

    tmp = out_path.with_suffix(".hcb.tmp")
    with tmp.open("wb") as f:
        f.write(HCB5_MAGIC)
        f.write(struct.pack("<I", HCB5_VERSION))
        f.write(
            struct.pack(
                "<QQQQQQQ",
                D_MODEL,
                NUM_LAYERS,
                NUM_HEADS,
                FFN_DIM,
                MAX_REL_DIST,
                SURF_DIM,
                seed,
            )
        )
        chars_sorted = sorted((ord(ch), idx) for ch, idx in char2id.items())
        emb_w = model.char_emb.weight.detach().cpu().to(torch.float32).contiguous()
        f.write(struct.pack("<Q", len(chars_sorted)))
        for code, idx in chars_sorted:
            f.write(struct.pack("<I", code))
            f.write(emb_w[idx].numpy().tobytes())

        for layer in model.layers:
            write_f32_tensor(f, layer.norm1.weight)
            write_linear(f, layer.wq)
            write_linear(f, layer.wk)
            write_linear(f, layer.wv)
            write_linear(f, layer.wo)
            write_f32_tensor(f, layer.rel_bias)
            write_f32_tensor(f, layer.norm2.weight)
            write_linear(f, layer.ffn1)
            write_linear(f, layer.ffn2)
        write_f32_tensor(f, model.final_norm.weight)

        write_linear(f, model.cut_fc1)
        write_linear(f, model.cut_fc2)
        write_linear(f, model.swap_fc1)
        write_linear(f, model.swap_fc2)

        write_linear(f, gate.ctx_fc1)
        write_linear(f, gate.ctx_fc2)
        write_linear(f, gate.tok_fc1)
        write_linear(f, gate.tok_fc2)
        lex_sorted = sorted(lex_counts.items(), key=lambda kv: kv[0])
        f.write(struct.pack("<Q", len(lex_sorted)))
        for k, cnts in lex_sorted:
            write_str(f, k)
            f.write(struct.pack("<III", cnts[0], cnts[1], cnts[2]))

        write_linear(f, surf.w_q)
        write_linear(f, surf.w_k)
        write_f32_tensor(f, surf.mu_sig)
        f.write(struct.pack("<d", float(surf.null_floor)))

        f.write(struct.pack("<Qd", boot.max_word_len, float(boot.total_chars)))
        ws_sorted = sorted(boot.word_scores.items(), key=lambda kv: kv[0])
        f.write(struct.pack("<Q", len(ws_sorted)))
        for w, sc in ws_sorted:
            write_str(f, w)
            f.write(struct.pack("<f", float(sc)))
        c1_sorted = sorted((k, v) for k, v in boot.ngram_counts.items() if len(k) == 1)
        f.write(struct.pack("<Q", len(c1_sorted)))
        for ch, cnt in c1_sorted:
            f.write(struct.pack("<IQ", ord(ch), cnt))

    if out_path.exists():
        out_path.unlink()
    tmp.rename(out_path)
    return out_path.stat().st_size


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init-hcb", type=str, default="checkpoints/v2_hippo_512_grad_v2/hippo_512d.hcb")
    parser.add_argument("--out-dir", type=str, default="checkpoints/v2_hippo_512_grad_v3")
    parser.add_argument("--surf-epochs", type=int, default=16)
    parser.add_argument("--lr-surf", type=float, default=1.2e-3)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args()

    t_all = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    root = Path(__file__).resolve().parent.parent
    init_hcb_path = root / args.init_hcb
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 94)
    print("  HermitCrab V2 · Clean-Data HCB5 v1 Graduation Trainer (0-Bit Frozen 512D + Clean Surface + IDF Fusion)")
    print(f"  Device={device} | Init={args.init_hcb} -> Out={args.out_dir} | alpha={IDF_FUSION_ALPHA}")
    print("=" * 94, flush=True)

    # 1. Load exact HCB5 v1 & FREEZE 4-layer 512D backbone + gate 100% 0-bit!
    model, gate, lex_counts, surf, char2id, boot, orig_seed = load_hcb5_binary(init_hcb_path, device, dropout=0.0)
    model.eval()
    gate.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in gate.parameters():
        p.requires_grad_(False)

    # 2. Build strict zero-leakage clean datasets & save held-out valid files
    train_triples, cal_blocks, cs_valid_300, coig_valid_300, bk_valid_300 = load_clean_splits(root, args.seed)
    for fname, pairs in (
        ("clean_commonsense_valid_300.tsv.gz", cs_valid_300),
        ("clean_coig_valid_300.tsv.gz", coig_valid_300),
    ):
        with gzip.open(out_dir / fname, "wt", encoding="utf-8") as f:
            for q, a in pairs:
                f.write(f"{q}\t{a}\n")

    n_tr = len(train_triples)
    tr_qs = [q for q, _, _ in train_triples]
    tr_as = [a for _, a, _ in train_triples]
    tr_dom = np.array([d for _, _, d in train_triples], dtype=np.int64)

    # 3. Precompute frozen 512D pooled signatures (with Stage-0.5 FunctionWordGate masks!)
    t_pre = time.time()
    q_ids_np, q_pm_np, q_w_np = precompute_gate_char_masks(model, gate, lex_counts, tr_qs, char2id, boot, 48, device, 2048)
    a_ids_np, a_pm_np, a_w_np = precompute_gate_char_masks(model, gate, lex_counts, tr_as, char2id, boot, 48, device, 2048)
    print(f"[Stage-0.5 Masks Built for {n_tr} clean pairs in {time.time() - t_pre:.1f}s]", flush=True)

    Q_sig = torch.empty((n_tr, D_MODEL), dtype=torch.float32, device=device)
    A_sig = torch.empty((n_tr, D_MODEL), dtype=torch.float32, device=device)
    with torch.no_grad():
        for s0 in range(0, n_tr, 4096):
            e0 = min(s0 + 4096, n_tr)
            qi_b = torch.from_numpy(q_ids_np[s0:e0]).long().to(device, non_blocking=True)
            qp_b = torch.from_numpy(q_pm_np[s0:e0]).to(device, non_blocking=True)
            qw_b = torch.from_numpy(q_w_np[s0:e0]).float().to(device, non_blocking=True)
            ai_b = torch.from_numpy(a_ids_np[s0:e0]).long().to(device, non_blocking=True)
            ap_b = torch.from_numpy(a_pm_np[s0:e0]).to(device, non_blocking=True)
            aw_b = torch.from_numpy(a_w_np[s0:e0]).float().to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                Q_sig[s0:e0] = pool_weighted(model.encode(qi_b, qp_b), qw_b)
                A_sig[s0:e0] = pool_weighted(model.encode(ai_b, ap_b), aw_b)
    del q_ids_np, q_pm_np, q_w_np, a_ids_np, a_pm_np, a_w_np

    # Prepare held-out calibration block sigs for zero-peeking best-epoch selection
    @torch.no_grad()
    def encode_sigs(txts: List[str]) -> torch.Tensor:
        i_np, p_np, w_np = precompute_gate_char_masks(model, gate, lex_counts, txts, char2id, boot, 48, device, 512)
        out = torch.empty((len(txts), D_MODEL), dtype=torch.float32, device=device)
        for s0 in range(0, len(txts), 512):
            e0 = min(s0 + 512, len(txts))
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                h_ = model.encode(torch.from_numpy(i_np[s0:e0]).long().to(device), torch.from_numpy(p_np[s0:e0]).to(device))
            out[s0:e0] = pool_weighted(h_, torch.from_numpy(w_np[s0:e0]).float().to(device))
        return out

    cal_cs_qs = encode_sigs([q for q, _ in cal_blocks["cs"][:300]])
    cal_cs_as = encode_sigs([a for _, a in cal_blocks["cs"][:200]])

    # 4. Polish `SurfaceRecallHead512` (131K params, frozen 512D backbone!) on Clean Multi-Domain QA
    dom_w = np.where(tr_dom == 0, 1.0, 3.5)
    dom_probs = torch.from_numpy(dom_w / dom_w.sum()).to(device)
    with torch.no_grad():
        clean_mu = 0.5 * (Q_sig.mean(dim=0) + A_sig.mean(dim=0))
        surf.mu_sig.copy_(0.5 * surf.mu_sig + 0.5 * clean_mu)

    for p in surf.parameters():
        p.requires_grad_(True)
    opt_s = torch.optim.AdamW(surf.parameters(), lr=args.lr_surf, weight_decay=1e-4)
    bs_s = 1024
    steps_s = n_tr // bs_s
    sched_s = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s, T_max=args.surf_epochs * steps_s)
    best_cal_score = -1.0
    best_surf_sd = None
    t_sa = time.time()
    for ep in range(args.surf_epochs):
        surf.train()
        for _ in range(steps_s):
            idx = torch.multinomial(dom_probs, bs_s, replacement=False)
            uq = surf.encode_q(Q_sig[idx])
            uk = surf.encode_k(A_sig[idx])
            sim = torch.matmul(uq, uk.T)
            tgt = torch.arange(bs_s, device=device)
            l_nce = 0.5 * (F.cross_entropy(sim * 16.0, tgt) + F.cross_entropy(sim.T * 16.0, tgt))
            eye = torch.eye(bs_s, device=device, dtype=torch.bool)
            off = sim.masked_fill(eye, -1.0)
            l_hn = 0.5 * (F.relu(off.max(dim=-1).values - 0.28).pow(2).mean() + F.relu(off.max(dim=0).values - 0.28).pow(2).mean())
            l_pos = F.relu(0.72 - sim.diag()).pow(2).mean()
            loss = l_nce + 3.0 * l_hn + 2.0 * l_pos
            opt_s.zero_grad(set_to_none=True)
            loss.backward()
            opt_s.step()
            sched_s.step()
        surf.eval()
        with torch.no_grad():
            sm_c = (surf.encode_q(cal_cs_qs[:200]) @ surf.encode_k(cal_cs_as).T).clamp_min(0.0)
            st_c = (surf.encode_q(cal_cs_qs[200:300]) @ surf.encode_k(cal_cs_as).T).clamp_min(0.0)
            hit_c = sm_c.argmax(-1) == torch.arange(200, device=device)
            t95_c = st_c.max(-1).values.quantile(0.95).item()
            sc_c = (hit_c & (sm_c.max(-1).values > t95_c)).float().mean().item() + 0.2 * hit_c.float().mean().item()
            if sc_c > best_cal_score:
                best_cal_score = sc_c
                best_surf_sd = {k: v.detach().cpu().clone() for k, v in surf.state_dict().items()}
    if best_surf_sd is not None:
        surf.load_state_dict({k: v.to(device) for k, v in best_surf_sd.items()})
    surf.eval()
    for p in surf.parameters():
        p.requires_grad_(False)
    print(f"[Stage A Clean SurfaceRecallHead Polish Done in {time.time() - t_sa:.1f}s]", flush=True)

    # 5. Zero-Peeking Calibration of Cooperative Fusion Floor (`surf_sim + 0.50 * idf_cov`) on Unseen Same-Domain Cal Traps!
    @torch.no_grad()
    def compute_fusion_matrices(mem: List[Tuple[str, str]], trap: List[Tuple[str, str]]):
        N_ep = len(mem)
        ep_cues: List[Set[str]] = []
        ep_df: Counter = Counter()
        ep_k = []
        for _, a in mem:
            tks, rls, _ = classify_sentence_roles_gpu(model, gate, lex_counts, a, char2id, boot, device)
            cs = {t for t, r in zip(tks, rls) if not all(is_boundary_punct(c) for c in t) and r != 1}
            ep_cues.append(cs)
            for c in cs:
                ep_df[c] += 1
            ep_k.append(surf.encode_k(pool_surface_sig_gpu(model, gate, lex_counts, a, char2id, boot, device)))
        ep_K = torch.stack(ep_k)

        def score_qs(qs_list: List[str]):
            S_surf = torch.zeros((len(qs_list), N_ep), device=device)
            S_idf = torch.zeros((len(qs_list), N_ep), device=device)
            mi = math.log(N_ep + 1.0) + 1.0
            for qi, q in enumerate(qs_list):
                tks, rls, _ = classify_sentence_roles_gpu(model, gate, lex_counts, q, char2id, boot, device)
                qs = {t for t, r in zip(tks, rls) if not all(is_boundary_punct(c) for c in t) and r != 1}
                qv = surf.encode_q(pool_surface_sig_gpu(model, gate, lex_counts, q, char2id, boot, device))
                S_surf[qi] = (ep_K @ qv).clamp_min(0.0)
                if qs:
                    q_idf = {t: (math.log((N_ep + 1.0) / (ep_df[t] + 1.0)) + 1.0 if ep_df[t] > 0 else mi) for t in qs}
                    qt = sum(q_idf.values())
                    for eid, ec in enumerate(ep_cues):
                        inter = qs & ec
                        if inter:
                            S_idf[qi, eid] = sum(q_idf[t] for t in inter) / max(qt, 1e-6)
            return S_surf, S_idf

        sm, im = score_qs([q for q, _ in mem])
        st, it = score_qs([q for q, _ in trap])
        return sm, im, st, it

    t_cal = time.time()
    cal_trap_scores = []
    for dname, blk in cal_blocks.items():
        if len(blk) < 300:
            continue
        _, _, st_d, it_d = compute_fusion_matrices(blk[:200], blk[200:])
        fus_t = (st_d + IDF_FUSION_ALPHA * it_d).max(dim=-1).values
        cal_trap_scores.append(fus_t)
        print(f"  [Cal {dname:5s}] n_traps={len(fus_t)} | p95={fus_t.quantile(0.95):.4f} | p96={fus_t.quantile(0.96):.4f}", flush=True)
    all_cal_traps = torch.cat(cal_trap_scores).sort().values
    surf.null_floor = float(all_cal_traps[min(int(len(all_cal_traps) * 0.965), len(all_cal_traps) - 1)].item())
    print(f"[Zero-Peeking Fusion Floor Calibrated in {time.time()-t_cal:.1f}s] surf.null_floor(p96.5)={surf.null_floor:.4f}", flush=True)

    # 6. FULL 5-ITEM GRADUATION AUDIT!
    print("\n" + "=" * 94)
    print("  [5-ITEM HIPPOCAMPUS 512D GRADUATION AUDIT (Clean-Data HCB5 v1 + Cooperative Dual-Path Fusion)]")
    print("=" * 94)

    seg_probes = [
        "刘邦封韩信为齐王。",
        "如果发生细菌感染就会造成肺部炎症。",
        "一旦严重违约就会遭到银行抽贷最终引发资金链断裂。",
        "患者出现呼吸困难但是没有肺部炎症。",
        "火星探测器今天发回了什么照片？",
        "公司上市后核心客户引发老板排挤架空。",
    ]
    seg_multi_hits = 0
    for s in seg_probes:
        toks, roles, _ = classify_sentence_roles_gpu(model, gate, lex_counts, s, char2id, boot, device)
        rn = ["C", "G", "S"]
        print(f"    {s}  ==>  {' '.join(f'{t}:{rn[r]}' for t, r in zip(toks, roles))}")
        if any(len(t) >= 2 for t in toks):
            seg_multi_hits += 1

    curr_path = root / "data/function_word_curriculum.tsv"
    fw_examples, _ = load_function_word_examples(curr_path)
    role_lbl = ["Content", "Glue", "Switch"]
    with torch.no_grad():
        sent_cache = {}
        c_list, t_list, y_list = [], [], []
        for sent, span, _, role in fw_examples:
            if sent not in sent_cache:
                ids_ = torch.tensor([[char2id.get(c, 1) for c in sent]], dtype=torch.long, device=device)
                sent_cache[sent] = model.encode(ids_, torch.ones_like(ids_, dtype=torch.bool))[0]
            cf, tf = build_gate_features(sent_cache[sent], sent, span)
            c_list.append(cf); t_list.append(tf); y_list.append(role)
        comb_acc = ((0.65 * gate.forward_ctx(torch.stack(c_list)) + 0.35 * gate.forward_tok(torch.stack(t_list))).argmax(-1) == torch.tensor(y_list, device=device)).float().mean().item()

        s_zhi = "湖面之冰层变薄。"
        hz = model.encode(torch.tensor([[char2id.get(c, 1) for c in s_zhi]], dtype=torch.long, device=device), torch.ones((1, len(s_zhi)), dtype=torch.bool, device=device))[0]
        r_zhi = int(gate.forward_ctx(build_gate_features(hz, s_zhi, (2, 3))[0].unsqueeze(0))[0].argmax().item())
        s_wei = "气温升高，冰层未变薄。"
        hw = model.encode(torch.tensor([[char2id.get(c, 1) for c in s_wei]], dtype=torch.long, device=device), torch.ones((1, len(s_wei)), dtype=torch.bool, device=device))[0]
        r_wei = int(gate.forward_ctx(build_gate_features(hw, s_wei, (7, 8))[0].unsqueeze(0))[0].argmax().item())
    print(f"  [Item 2] comb_acc={comb_acc:.3f} | 之->{role_lbl[r_zhi]} | 未->{role_lbl[r_wei]}")

    swap_pairs = [
        ("医生仔细检查了病人的体温。", "病人仔细检查了医生的体温。"),
        ("老师认真批改了学生的作业。", "学生认真批改了老师的作业。"),
        ("太阳每天从东方升起。", "东方每天从太阳升起。"),
        ("消防员迅速扑灭了大火。", "大火迅速扑灭了消防员。"),
        ("将军命令士兵巡夜。", "士兵命令将军巡夜。"),
    ]
    swap_sep_ok = 0
    with torch.no_grad():
        for orig, sw in swap_pairs:
            def energy(txt: str) -> float:
                ids_ = torch.tensor([[char2id.get(c, 1) for c in txt]], dtype=torch.long, device=device)
                h_ = model.encode(ids_, torch.ones_like(ids_, dtype=torch.bool))
                return float(F.softplus(model.swap_logits(h_)[0]).sum().item())
            e0, e1 = energy(orig), energy(sw)
            if e1 > e0:
                swap_sep_ok += 1
            print(f"  [Item 3] E(orig)={e0:.3f} vs E(swap)={e1:.3f} (Δ={e1-e0:+.3f}) | {orig}")

    def audit_benchmark(name: str, pairs: List[Tuple[str, str]]):
        mem, trap = pairs[:200], pairs[200:300]
        sm, im, st, it = compute_fusion_matrices(mem, trap)
        Cm = sm + IDF_FUSION_ALPHA * im
        Ct = st + IDF_FUSION_ALPHA * it
        pred = Cm.argmax(dim=-1)
        hit = pred == torch.arange(200, device=device)
        best_m = Cm.max(dim=-1).values
        best_t = Ct.max(dim=-1).values
        raw_r1 = hit.float().mean().item()
        raw_r5 = (Cm.topk(5, dim=-1).indices == torch.arange(200, device=device).unsqueeze(1)).any(-1).float().mean().item()
        guarded_hit = hit & (best_m > surf.null_floor)
        rec_ok = int(guarded_hit.sum().item())
        ab_ok = int((best_t <= surf.null_floor).sum().item())
        z_idxs = [i for i, (q, a) in enumerate(mem) if len(set(strip_zh(q)) & set(strip_zh(a))) == 0]
        z_hit = int(guarded_hit[z_idxs].sum().item()) if z_idxs else 0
        print(
            f"  [Item 4 · {name:24s}] Raw R@1={100*raw_r1:5.1f}% R@5={100*raw_r5:5.1f}% | "
            f"Guarded={rec_ok}/200 ({rec_ok/2:.1f}%) | Abstain={ab_ok}/100 ({ab_ok:.1f}%) | "
            f"h50={best_m[hit].median():.3f} t95={best_t.quantile(0.95):.3f} | z0={z_hit}/{len(z_idxs)}",
            flush=True,
        )
        return {
            "raw_r1_pct": round(100.0 * raw_r1, 2),
            "raw_r5_pct": round(100.0 * raw_r5, 2),
            "guarded_recall_ok": rec_ok,
            "guarded_recall_pct": round(rec_ok / 2.0, 2),
            "abstain_ok": ab_ok,
            "abstain_pct": round(float(ab_ok), 2),
            "zero_ov_hit": z_hit,
            "zero_ov_tot": len(z_idxs),
        }

    res_cs = audit_benchmark("Clean Commonsense-300", cs_valid_300)
    res_cq = audit_benchmark("Clean COIG-CQIA-300", coig_valid_300)
    res_bk = audit_benchmark("Legacy Dirty Baike-300", bk_valid_300)

    # Export bit-exact HCB5 v1 (68.2 MB!)
    hcb_path = out_dir / "hippo_512d.hcb"
    n_bytes = export_hcb5_v1_binary(hcb_path, model, gate, lex_counts, surf, char2id, boot, orig_seed)
    print(f"\n[Exported HCB5 v1] {hcb_path} ({n_bytes / (1024*1024):.2f} MB)")

    pass_1 = seg_multi_hits == len(seg_probes)
    pass_2 = comb_acc >= 0.98 and role_lbl[r_zhi] == "Glue" and role_lbl[r_wei] == "Switch"
    pass_3 = swap_sep_ok >= 4
    pass_4 = res_cs["guarded_recall_pct"] >= 70.0 and res_cs["abstain_pct"] >= 95.0
    pass_5 = hcb_path.exists() and n_bytes > 1_000_000

    print("\n" + "=" * 94)
    print("  [5-ITEM GRADUATION SCORECARD (Clean-Data HCB5 v1 + Cooperative Dual-Path Fusion)]")
    print(f"    1. Open-Vocab Segmentation (0-bit) : {'PASS' if pass_1 else 'FAIL'} (probes={seg_multi_hits}/{len(seg_probes)})")
    print(f"    2. FunctionWordGate 0.5 (0-bit)    : {'PASS' if pass_2 else 'FAIL'} (comb={comb_acc:.3f}, 之={role_lbl[r_zhi]}, 未={role_lbl[r_wei]})")
    print(f"    3. SwapHead Fluency Gap (0-bit)    : {'PASS' if pass_3 else 'FAIL'} ({swap_sep_ok}/{len(swap_pairs)} positive)")
    print(f"    4. Clean Commonsense-300 Recall/∅  : {'PASS' if pass_4 else 'FAIL'} (raw_R@1={res_cs['raw_r1_pct']:.1f}%, guarded={res_cs['guarded_recall_pct']:.1f}%, abstain={res_cs['abstain_pct']:.1f}%)")
    print(f"    5. HCB5 v1 Export                  : {'PASS' if pass_5 else 'FAIL'} ({n_bytes / (1024*1024):.2f} MB)")
    print(f"  ==> OVERALL GRADUATION: {'ALL 5 PASSED!' if (pass_1 and pass_2 and pass_3 and pass_4 and pass_5) else 'NEEDS ATTENTION'}")
    print("=" * 94)

    audit_json = {
        "hcb_version": HCB5_VERSION,
        "backbone_frozen_0bit": True,
        "idf_fusion_alpha": IDF_FUSION_ALPHA,
        "clean_train_pairs": n_tr,
        "open_char_vocab": len(char2id),
        "bootstrap_vocab": len(boot.word_scores),
        "function_gate_comb_acc": round(comb_acc, 4),
        "zero_shot_zhi": role_lbl[r_zhi],
        "zero_shot_wei": role_lbl[r_wei],
        "swap_sep_ok": swap_sep_ok,
        "swap_sep_tot": len(swap_pairs),
        "surface_fusion_null_floor": round(surf.null_floor, 4),
        "clean_commonsense_300": res_cs,
        "clean_coig_300": res_cq,
        "legacy_dirty_baike_300": res_bk,
        "graduation_pass": {
            "item1_seg": pass_1,
            "item2_gate": pass_2,
            "item3_swap": pass_3,
            "item4_clean_recall_abstain": pass_4,
            "item5_hcb5_export": pass_5,
            "all_passed": bool(pass_1 and pass_2 and pass_3 and pass_4 and pass_5),
        },
        "hcb_bytes": n_bytes,
        "total_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / "hippo_graduation_report.json").write_text(
        json.dumps(audit_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[ALL DONE in {time.time() - t_all:.1f}s] Report -> {out_dir / 'hippo_graduation_report.json'}", flush=True)


if __name__ == "__main__":
    main()
