#!/usr/bin/env python3
r"""
HermitCrab V2 · Isolated Experiment: Self-Learned Word Importance Gate on Frozen 512D Hippocampus
==================================================================================================
ZERO hand-written TSV, ZERO manual word lists, ZERO hardcoded Glue/Switch rules!

How the model learns on its own which words are true zero-impact filler particles (`啊/呀/了/呢/吧...`)
vs structural/relational/polarity/content words (`是/在/和/有/不/没/把/被/实体...`):
1. **Frozen 512D Backbone Unsupervised LOO Contextual Perturbation (Δ_ctx)**:
   For any real Chinese sentence S, drop word w_i and run the 0-bit frozen 4-layer 512D Hippocampus
   Transformer. Measure how much the contextual representations of all OTHER characters j != i shift:
       Δ_ctx(w_i) = mean_{j not in w_i} (1 - cos(h_j(S), h_j(S \ {w_i})))
   Plus unmasked sentence representation shift Δ_sem(w_i).
2. **End-to-End QA Contrastive Loss + Sparse ReLU² Gate**:
   Replace the old manual-`Glue` mask in `SurfaceRecallHead512` pooling with a differentiable sparse
   ReLU² gate `g_i = ReLU²(z_i) / (1 + ReLU²(z_i)) in [0, 1]` trained jointly with:
     - Symmetric QA InfoNCE retrieval loss (real clean Chinese QA pairs)
     - L1 sparsity pressure pushing non-contributing words toward exact `0`
     - Unsupervised LOO contextual disturbance alignment (preserving polarity/order/relation words!)

Outputs strictly to an isolated directory (`checkpoints/exp_learned_word_gate/`). Never touches
formal checkpoints.
"""

import argparse
import gzip
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from polish_hippo_512d_a100_v3 import load_hcb5_binary, pool_weighted
from train_hippo_512d import (
    D_MODEL,
    SURF_DIM,
    SurfaceRecallHead512,
    is_boundary_punct,
)


def encode_char_ids(text: str, char2id: Dict[str, int], max_len: int = 96) -> Tuple[List[int], List[str]]:
    chars = list(text.strip())[:max_len]
    ids = [char2id.get(c, 1) for c in chars]
    return ids, chars


def segment_to_spans(boot, text: str, max_len: int = 96) -> Tuple[List[int], List[str], List[Tuple[int, int]]]:
    s = text.strip()[:max_len]
    toks, _ = boot.segment_with_cuts(s)
    clean_toks, clean_spans = [], []
    pos = 0
    for t in toks:
        a, b = pos, pos + len(t)
        pos = b
        ts = t.strip()
        if not ts or all(is_boundary_punct(ch) or ch.isspace() for ch in ts):
            continue
        if b > a and b <= len(s):
            clean_toks.append(ts)
            clean_spans.append((a, b))
    return [0], clean_toks, clean_spans


class SparseWordGate512(nn.Module):
    """Lightweight context-aware sparse ReLU² gate: maps 512D frozen backbone span features -> g in [0, 1]."""

    def __init__(self, d_model: int = D_MODEL, hidden: int = 128):
        super().__init__()
        # Features: [h_tok_mean, h_prev, h_next, h_next - h_prev] + 4 cheap structural scalars (pos, len)
        self.fc1 = nn.Linear(d_model * 4 + 4, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        nn.init.normal_(self.fc1.weight, std=0.02)
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.fc2.weight, std=0.02)
        nn.init.constant_(self.fc2.bias, 0.8)  # Start open so gradients flow cleanly, sparsity prunes!

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(feats))
        h = h * h  # ReLU²
        z = self.fc2(h).squeeze(-1)
        r = F.relu(z)
        r2 = r * r
        return r2 / (1.0 + r2)


def extract_span_features(
    hidden_row: torch.Tensor,  # [L, D]
    spans: List[Tuple[int, int]],
    seq_len: int,
) -> torch.Tensor:
    """Build [N_tok, 4*D + 4] span feature matrix from frozen 512D backbone hidden states."""
    device = hidden_row.device
    d = hidden_row.size(-1)
    zeros = torch.zeros(d, device=device, dtype=hidden_row.dtype)
    rows = []
    denom = max(seq_len - 1, 1)
    for (s, e) in spans:
        h_tok = hidden_row[s:e].mean(dim=0)
        h_prev = hidden_row[s - 1] if s > 0 else zeros
        h_next = hidden_row[e] if e < seq_len else zeros
        h_diff = h_next - h_prev
        tlen = e - s
        sc = torch.tensor(
            [
                1.0 if s == 0 else 0.0,
                1.0 if e >= seq_len else 0.0,
                min(tlen, 4) / 4.0,
                s / denom,
            ],
            device=device,
            dtype=hidden_row.dtype,
        )
        rows.append(torch.cat([h_tok, h_prev, h_next, h_diff, sc], dim=0))
    return torch.stack(rows, dim=0)


@torch.no_grad()
def compute_backbone_loo_deltas(
    model: nn.Module,
    boot,
    char2id: Dict[str, int],
    sentences: List[str],
    device: torch.device,
    batch_size: int = 256,
) -> List[Tuple[str, List[str], List[Tuple[int, int]], List[float], List[float]]]:
    """
    Purely unsupervised Leave-One-Out perturbation on the 0-bit frozen 512D Hippocampus backbone.
    For every token w_i in sentence S, drops w_i and measures:
      - delta_ctx: mean cosine shift of all OTHER characters' 512D contextual representations
      - delta_sem: cosine shift of the unmasked mean-pooled 512D sentence representation
    """
    parsed = []
    for raw in sentences:
        s = raw.strip()[:80]
        if len(s) < 6:
            continue
        _, toks, spans = segment_to_spans(boot, s, max_len=80)
        if len(toks) < 3:
            continue
        ids = [char2id.get(c, 1) for c in s]
        parsed.append((s, ids, toks, spans))

    # 1. Encode all full sentences in batches
    full_h_list: List[torch.Tensor] = []
    full_mean_list: List[torch.Tensor] = []
    for st in range(0, len(parsed), batch_size):
        chunk = parsed[st : st + batch_size]
        max_l = max(len(x[1]) for x in chunk)
        inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=device)
        for bi, x in enumerate(chunk):
            l = len(x[1])
            inp[bi, :l] = torch.tensor(x[1], dtype=torch.long, device=device)
            msk[bi, :l] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(inp, msk).float()
        for bi, x in enumerate(chunk):
            l = len(x[1])
            hl = F.normalize(h[bi, :l], dim=-1)
            full_h_list.append(hl.cpu())
            full_mean_list.append(F.normalize(h[bi, :l].mean(dim=0, keepdim=True), dim=-1).squeeze(0).cpu())

    # 2. Build all LOO-dropped variants and encode in large GPU batches!
    loo_jobs: List[Tuple[int, int, int, int, List[int]]] = []
    for si, (s, ids, toks, spans) in enumerate(parsed):
        for ti, (a, b) in enumerate(spans):
            dropped_ids = ids[:a] + ids[b:]
            if len(dropped_ids) < 2:
                continue
            loo_jobs.append((si, ti, a, b, dropped_ids))

    ctx_deltas = [[0.0] * len(x[2]) for x in parsed]
    sem_deltas = [[0.0] * len(x[2]) for x in parsed]

    for st in range(0, len(loo_jobs), batch_size):
        chunk = loo_jobs[st : st + batch_size]
        max_l = max(len(x[4]) for x in chunk)
        inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=device)
        for bi, x in enumerate(chunk):
            l = len(x[4])
            inp[bi, :l] = torch.tensor(x[4], dtype=torch.long, device=device)
            msk[bi, :l] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.encode(inp, msk).float()
        h_cpu = h.cpu()
        for bi, (si, ti, a, b, dropped_ids) in enumerate(chunk):
            ld = len(dropped_ids)
            hd = F.normalize(h_cpu[bi, :ld], dim=-1)
            hf = full_h_list[si]
            # Align surviving positions [0..a) and [b..L)
            parts = []
            if a > 0:
                parts.append(hf[:a])
            if b < hf.size(0):
                parts.append(hf[b:])
            hf_keep = torch.cat(parts, dim=0)
            cos_each = (hf_keep * hd).sum(dim=-1).clamp(-1.0, 1.0)
            ctx_deltas[si][ti] = float((1.0 - cos_each).mean().item())
            m_drop = F.normalize(h_cpu[bi, :ld].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            sem_deltas[si][ti] = float(1.0 - torch.dot(full_mean_list[si], m_drop).clamp(-1.0, 1.0).item())

    out = []
    for si, (s, ids, toks, spans) in enumerate(parsed):
        out.append((s, toks, spans, ctx_deltas[si], sem_deltas[si]))
    return out


def load_dialogue_and_qa_sentences(root: Path, n_dialog: int = 2400, n_wiki: int = 1200, seed: int = 42) -> List[str]:
    rng = random.Random(seed)
    dial_sents: List[str] = []
    wiki_sents: List[str] = []

    # 1. Load directly from locked Hippocampus scope corpus (`Wave2_对话推理` + `Wave1/3/4`)
    scope_gz = root / "checkpoints/v2_hippo_512_grad_v2/scope_corpus.jsonl.gz"
    if scope_gz.exists():
        with gzip.open(scope_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                w = str(v.get("wave", ""))
                p = str(v.get("text", "")).strip()
                if not (8 <= len(p) <= 45) or not re.search(r"[\u4e00-\u9fff]", p):
                    continue
                if "对话" in w:
                    dial_sents.append(p)
                else:
                    wiki_sents.append(p)

    # 2. Also pull clean sentences from `data_clean/zh_commonsense_sft_15k.jsonl` & `coig_cqia.jsonl`
    for cand in [
        root / "data_clean/zh_commonsense_sft_15k.jsonl",
        root / "data/chinese_open/sft/zh_commonsense_sft_15k.jsonl",
        root / "data_clean/coig_cqia.jsonl",
    ]:
        if cand.exists():
            with cand.open("r", encoding="utf-8") as f:
                for i, ln in enumerate(f):
                    if i >= 6000:
                        break
                    try:
                        v = json.loads(ln)
                    except Exception:
                        continue
                    for fld in ("instruction", "output"):
                        txt = str(v.get(fld, "")).strip()
                        for part in re.split(r"[\n。！？]", txt)[:2]:
                            p = part.strip()
                            if 10 <= len(p) <= 45 and re.search(r"[\u4e00-\u9fff]", p):
                                wiki_sents.append(p)

    rng.shuffle(dial_sents)
    rng.shuffle(wiki_sents)
    dial_sents = list(dict.fromkeys(dial_sents))[:n_dialog]
    wiki_sents = list(dict.fromkeys(wiki_sents))[:n_wiki]
    return dial_sents + wiki_sents


def load_clean_qa_pairs(root: Path, valid_cs_path: Path, valid_coig_path: Path, max_pairs: int = 16000, seed: int = 42):
    """Load clean zero-leakage QA pairs strictly disjoint from held-out validation splits."""
    forbidden_q, forbidden_a = set(), set()
    for vp in (valid_cs_path, valid_coig_path):
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8") as f:
                for ln in f:
                    parts = ln.rstrip("\n").split("\t")
                    if len(parts) >= 2:
                        forbidden_q.add(parts[0].strip())
                        forbidden_a.add(parts[1].strip())

    def first_clean(text: str) -> str:
        t = re.sub(r"[#>*`\[\]]", "", text).replace("\r", "\n").strip()
        for p in re.split(r"[\n。！？]", t)[:2]:
            p = p.strip().replace("\t", " ")
            zh = re.findall(r"[\u4e00-\u9fff]", p)
            if 10 <= len(zh) <= 44 and len(p) <= 48:
                return p + "。"
        return ""

    pairs: List[Tuple[str, str]] = []
    for rels, qk, ak in [
        (["data_clean/zh_commonsense_sft_15k.jsonl", "data/chinese_open/sft/zh_commonsense_sft_15k.jsonl"], "q", "a"),
        (["data_clean/coig_cqia.jsonl", "data/chinese_open/sft/coig_cqia.jsonl"], "prompt", "response"),
    ]:
        p = next((root / r for r in rels if (root / r).exists()), None)
        if p is None:
            continue
        with p.open("r", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = str(v.get(qk, "")).strip().replace("\t", " ")
                a = first_clean(str(v.get(ak, "")))
                if not q or not a or len(q) > 64:
                    continue
                if q in forbidden_q or a in forbidden_a:
                    continue
                pairs.append((q, a))
    rng = random.Random(seed)
    rng.shuffle(pairs)
    return pairs[:max_pairs]


def print_word_ranking_report(title: str, word_scores: Dict[str, List[float]], min_freq: int = 10):
    stats = [(w, float(np.mean(vs)), len(vs)) for w, vs in word_scores.items() if len(vs) >= min_freq]
    stats.sort(key=lambda x: x[1])
    print(f"\n{'=' * 78}")
    print(f"  {title} (unique words with freq>={min_freq}: {len(stats)})")
    print(f"{'=' * 78}")
    print("  [模型自学的最低分 Top 35（最像真虚词/可省略词）]:")
    for i in range(0, min(35, len(stats)), 5):
        row = " | ".join(f"{w}({sc:.3f},n={cnt})" for w, sc, cnt in stats[i : i + 5])
        print(f"    {row}")
    print("  [模型自学的最高分 Top 30（核心语义/实体/极性词）]:")
    top_hi = list(reversed(stats[-30:]))
    for i in range(0, min(30, len(top_hi)), 5):
        row = " | ".join(f"{w}({sc:.3f},n={cnt})" for w, sc, cnt in top_hi[i : i + 5])
        print(f"    {row}")

    # Post-hoc audit ONLY (NEVER used in training!)
    groups = {
        "语气/体态虚词(啊呀了呢吧嘛啦哦着过)": ["啊", "呀", "了", "呢", "吧", "嘛", "啦", "哦", "嗯", "哇", "着", "过"],
        "结构助词(的地得)": ["的", "地", "得"],
        "关系/介词骨架(是在有和与为于之)": ["是", "在", "有", "和", "与", "为", "于", "之"],
        "极性/角色开关(不没没有非别把被)": ["不", "没", "没有", "非", "别", "把", "被"],
    }
    print("  [事后对照审计（训练全程零使用，仅验分类是否符合直觉）]:")
    for gname, wlist in groups.items():
        found = [(w, float(np.mean(word_scores[w])), len(word_scores[w])) for w in wlist if w in word_scores and len(word_scores[w]) >= 3]
        if found:
            gmean = float(np.mean([x[1] for x in found]))
            detail = ", ".join(f"{w}:{sc:.3f}({n})" for w, sc, n in found)
            print(f"    · {gname:<30} | 组均分={gmean:.3f} | {detail}")
    all_vals = [float(np.mean(vs)) for _, vs in word_scores.items() if len(vs) >= min_freq]
    if all_vals:
        print(f"    · 全词表中位数={float(np.median(all_vals)):.3f} | P20={float(np.percentile(all_vals, 20)):.3f} | P80={float(np.percentile(all_vals, 80)):.3f}")


@torch.no_grad()
def eval_qa_valid_with_gate(
    model: nn.Module,
    boot,
    char2id: Dict[str, int],
    word_gate: SparseWordGate512,
    surf: SurfaceRecallHead512,
    valid_path: Path,
    device: torch.device,
) -> Dict[str, float]:
    pairs = []
    with gzip.open(valid_path, "rt", encoding="utf-8") as f:
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                pairs.append((parts[0].strip(), parts[1].strip()))
    mem_pairs = pairs[:200]
    trap_pairs = pairs[200:300]

    def encode_sigs(texts: List[str]) -> Tuple[torch.Tensor, List[List[str]]]:
        sigs = []
        tok_lists = []
        for t in texts:
            s = t.strip()[:96]
            ids = [char2id.get(c, 1) for c in s]
            _, toks, spans = segment_to_spans(boot, s, max_len=96)
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            msk = torch.ones_like(inp, dtype=torch.bool)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(inp, msk).float()[0]  # [L, D]
            if spans:
                feats = extract_span_features(h, spans, len(ids))
                g = word_gate(feats)  # [N_tok]
                w_char = torch.zeros(len(ids), device=device)
                kept = []
                for (a, b), gi, tok in zip(spans, g.tolist(), toks):
                    w_char[a:b] = gi
                    if gi > 0.15:
                        kept.append(tok)
                if w_char.sum() < 1e-6:
                    w_char.fill_(1.0)
                sig = pool_weighted(h.unsqueeze(0), w_char.unsqueeze(0)).squeeze(0)
                tok_lists.append(kept if kept else toks)
            else:
                sig = F.normalize(h.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                tok_lists.append(toks)
            sigs.append(sig)
        return torch.stack(sigs, dim=0), tok_lists

    a_sigs, a_toks = encode_sigs([a for _, a in mem_pairs])
    q_sigs, q_toks = encode_sigs([q for q, _ in mem_pairs])
    t_sigs, t_toks = encode_sigs([q for q, _ in trap_pairs])

    k_vecs = surf.encode_k(a_sigs)
    q_vecs = surf.encode_q(q_sigs)
    t_vecs = surf.encode_q(t_sigs)

    # IDF over memorized answers (purely using self-gated kept tokens!)
    df = Counter()
    for ts in a_toks:
        for w in set(ts):
            df[w] += 1
    n_doc = len(a_toks)
    idf = {w: math.log((n_doc + 1.0) / (c + 1.0)) + 1.0 for w, c in df.items()}
    a_sets = [set(ts) for ts in a_toks]

    def score_mat(qv: torch.Tensor, qtl: List[List[str]]) -> np.ndarray:
        sim = (qv @ k_vecs.T).cpu().numpy()
        out = sim.copy()
        for i, qts in enumerate(qtl):
            q_uniq = set(qts)
            denom = sum(idf.get(w, 1.0) for w in q_uniq)
            if denom <= 0:
                continue
            for j, aset in enumerate(a_sets):
                ov = q_uniq & aset
                if ov:
                    cov = sum(idf.get(w, 1.0) for w in ov) / denom
                    out[i, j] += 0.50 * cov
        return out

    s_mem = score_mat(q_vecs, q_toks)
    s_trap = score_mat(t_vecs, t_toks)
    r1 = float((s_mem.argmax(axis=1) == np.arange(len(mem_pairs))).mean())
    # Threshold at 95% abstention on traps
    trap_max = s_trap.max(axis=1)
    thr95 = float(np.quantile(trap_max, 0.95))
    mem_max = s_mem.max(axis=1)
    mem_arg = s_mem.argmax(axis=1)
    guarded = float(((mem_arg == np.arange(len(mem_pairs))) & (mem_max > thr95)).mean())
    abstain = float((trap_max <= thr95).mean())
    return {"r1": r1, "guarded_at_95": guarded, "abstain": abstain, "thr95": thr95}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_learned_word_gate")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[Exp · Self-Learned Word Gate] device={device} | loading 0-bit frozen 512D backbone from {args.hcb}")
    model, _old_gate, _old_lex, _old_surf, char2id, boot, _ = load_hcb5_binary(root / args.hcb, device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    # 1. Load real dialogue + encyclopedia sentences (ZERO labels!)
    raw_sents = load_dialogue_and_qa_sentences(root, n_dialog=2200, n_wiki=1200, seed=args.seed)
    print(f"  Loaded {len(raw_sents)} real Chinese sentences (C3 dialogue + Commonsense), computing frozen 512D LOO...")
    loo_data = compute_backbone_loo_deltas(model, boot, char2id, raw_sents, device, batch_size=256)
    print(f"  Frozen 512D LOO finished in {time.time() - t0:.1f}s over {len(loo_data)} sentences!")

    # Split 80/20 train/held-out for honest gate evaluation
    n_tr = int(len(loo_data) * 0.8)
    loo_train = loo_data[:n_tr]
    loo_valid = loo_data[n_tr:]

    # Report 1: Raw Unsupervised Frozen 512D LOO (BEFORE ANY GATE TRAINING!)
    raw_ctx_map: Dict[str, List[float]] = defaultdict(list)
    raw_sem_map: Dict[str, List[float]] = defaultdict(list)
    for _, toks, _, d_ctx, d_sem in loo_valid:
        # Per-sentence relative normalization (scale-invariant across short/long sentences!)
        m_ctx = float(np.mean(d_ctx)) + 1e-8
        m_sem = float(np.mean(d_sem)) + 1e-8
        for w, vc, vs in zip(toks, d_ctx, d_sem):
            raw_ctx_map[w].append(vc / m_ctx)
            raw_sem_map[w].append(vs / m_sem)
    print_word_ranking_report("探针 1 · 冻结 512D 海马体原生留一上下文扰动 Δ_ctx (零训练、零标注!)", raw_ctx_map, min_freq=8)
    print_word_ranking_report("探针 2 · 冻结 512D 海马体原生留一句向量偏移 Δ_sem (零训练、零标注!)", raw_sem_map, min_freq=8)

    # 2. Precompute frozen span features & self-supervised LOO targets for `loo_train`
    t1 = time.time()
    loo_feats_tr, loo_tgt_tr = [], []
    with torch.no_grad():
        for st in range(0, len(loo_train), 128):
            chunk = loo_train[st : st + 128]
            max_l = max(len(x[0]) for x in chunk)
            inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
            msk = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=device)
            for bi, x in enumerate(chunk):
                ids = [char2id.get(c, 1) for c in x[0]]
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                msk[bi, : len(ids)] = True
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(inp, msk).float()
            for bi, (s, toks, spans, d_ctx, d_sem) in enumerate(chunk):
                ft = extract_span_features(h[bi, : len(s)], spans, len(s))
                # Purely unsupervised combined LOO target normalized per sentence into [0, 1]
                comb = np.array(d_ctx, dtype=np.float32) / (float(np.mean(d_ctx)) + 1e-8)
                comb = 0.65 * comb + 0.35 * (np.array(d_sem, dtype=np.float32) / (float(np.mean(d_sem)) + 1e-8))
                # Soft-compress relative importance into [0, 1] via smooth saturating curve (0 -> 0, 1 -> 0.65, 2 -> 0.90)
                tgt = np.clip(1.0 - np.exp(-1.1 * np.maximum(comb - 0.25, 0.0)), 0.0, 1.0)
                loo_feats_tr.append(ft.cpu())
                loo_tgt_tr.append(torch.from_numpy(tgt.astype(np.float32)))
    all_loo_x = torch.cat(loo_feats_tr, dim=0).to(device)
    all_loo_y = torch.cat(loo_tgt_tr, dim=0).to(device)

    # 3. Load clean QA pairs & precompute frozen 512D hidden states + span features for joint E2E training
    valid_cs = root / "checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz"
    valid_coig = root / "checkpoints/v2_hippo_512_grad_v3/clean_coig_valid_300.tsv.gz"
    qa_pairs = load_clean_qa_pairs(root, valid_cs, valid_coig, max_pairs=10000, seed=args.seed)
    print(f"\n  [阶段 2 · 端到端联合训练 SparseWordGate512 + SurfaceRecallHead512] QA={len(qa_pairs)}对, LOO样本={len(all_loo_y)}词")

    # Precompute QA hidden states & span features in compact CPU lists (fast ~8s on A100!)
    def precompute_qa_side(texts: List[str]):
        res = []
        with torch.no_grad():
            for st in range(0, len(texts), 256):
                chunk = texts[st : st + 256]
                parsed_c = []
                for t in chunk:
                    s = t.strip()[:80]
                    ids = [char2id.get(c, 1) for c in s]
                    _, toks, spans = segment_to_spans(boot, s, max_len=80)
                    parsed_c.append((ids, spans))
                max_l = max(len(x[0]) for x in parsed_c)
                inp = torch.zeros((len(chunk), max_l), dtype=torch.long, device=device)
                msk = torch.zeros((len(chunk), max_l), dtype=torch.bool, device=device)
                for bi, (ids, _) in enumerate(parsed_c):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    msk[bi, : len(ids)] = True
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = model.encode(inp, msk).float()
                for bi, (ids, spans) in enumerate(parsed_c):
                    l = len(ids)
                    hl = h[bi, :l]
                    if not spans:
                        spans = [(0, l)]
                    ft = extract_span_features(hl, spans, l)
                    tok_h = torch.stack([hl[a:b].mean(dim=0) for (a, b) in spans], dim=0)
                    res.append((ft.half().cpu(), tok_h.half().cpu()))
        return res

    qa_q_data = precompute_qa_side([q for q, _ in qa_pairs])
    qa_a_data = precompute_qa_side([a for _, a in qa_pairs])
    print(f"  Precomputed QA span cache in {time.time() - t1:.1f}s")

    # Estimate mu_sig from unmasked means
    mu_init = torch.stack([F.normalize(x[1].float().mean(dim=0), dim=0) for x in qa_a_data[:2000]]).mean(dim=0)

    word_gate = SparseWordGate512(D_MODEL, hidden=128).to(device)
    surf = SurfaceRecallHead512().to(device)
    surf.mu_sig.data.copy_(mu_init.to(device))

    opt = torch.optim.AdamW(
        list(word_gate.parameters()) + list(surf.parameters()),
        lr=2.5e-3,
        weight_decay=1e-4,
    )

    def pool_batch(items):
        # Pack variable-length span tensors into one flat gate call -> blazingly fast on A100!
        lens = [x[0].size(0) for x in items]
        all_ft = torch.cat([x[0] for x in items], dim=0).to(device, dtype=torch.float32)
        all_th = torch.cat([x[1] for x in items], dim=0).to(device, dtype=torch.float32)
        all_g = word_gate(all_ft)  # [sum_L]
        sigs = []
        off = 0
        for ln in lens:
            g = all_g[off : off + ln]
            th = all_th[off : off + ln]
            off += ln
            # Pure weighted sum (if all gates near 0, tiny floor keeps gradient alive)
            acc = (th * (g.unsqueeze(-1) + 1e-4)).sum(dim=0)
            sigs.append(F.normalize(acc, dim=0))
        return torch.stack(sigs, dim=0), all_g

    n_qa = len(qa_pairs)
    bs_qa = 256
    n_loo = all_loo_x.size(0)
    for ep in range(1, 13):
        perm = torch.randperm(n_qa).tolist()
        ep_qa_loss, ep_loo_loss, ep_sp, steps = 0.0, 0.0, 0.0, 0
        for st in range(0, n_qa - bs_qa + 1, bs_qa):
            idxs = perm[st : st + bs_qa]
            q_sig, q_g = pool_batch([qa_q_data[i] for i in idxs])
            a_sig, a_g = pool_batch([qa_a_data[i] for i in idxs])
            qv = surf.encode_q(q_sig)
            kv = surf.encode_k(a_sig)
            logits = (qv @ kv.T) * 14.0
            labels = torch.arange(bs_qa, device=device)
            loss_qa = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))

            # Unsupervised LOO batch
            li = torch.randint(0, n_loo, (1024,), device=device)
            g_loo = word_gate(all_loo_x[li])
            loss_loo = F.mse_loss(g_loo, all_loo_y[li])

            loss_sp = 0.5 * (q_g.mean() + a_g.mean())
            loss = loss_qa + 1.5 * loss_loo + 0.12 * loss_sp
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(word_gate.parameters()) + list(surf.parameters()), 2.0)
            opt.step()

            ep_qa_loss += loss_qa.item()
            ep_loo_loss += loss_loo.item()
            ep_sp += loss_sp.item()
            steps += 1
        if ep in (1, 4, 8, 12):
            print(
                f"    ep={ep:2d} | qa_loss={ep_qa_loss/steps:.4f} | loo_mse={ep_loo_loss/steps:.4f} | mean_gate={ep_sp/steps:.3f}"
            )

    # 4. Evaluate learned gate on held-out `loo_valid` sentences (ZERO seen during training!)
    word_gate.eval()
    surf.eval()
    learned_map: Dict[str, List[float]] = defaultdict(list)
    with torch.no_grad():
        for s, toks, spans, _, _ in loo_valid:
            ids = [char2id.get(c, 1) for c in s]
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            msk = torch.ones_like(inp, dtype=torch.bool)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.encode(inp, msk).float()[0]
            ft = extract_span_features(h, spans, len(ids))
            gs = word_gate(ft).cpu().tolist()
            for w, gv in zip(toks, gs):
                learned_map[w].append(gv)

    print_word_ranking_report("探针 3 · 端到端联合训出的 SparseWordGate512 权重 (held-out未见句, 零TSV/零手工词表!)", learned_map, min_freq=8)

    # 5. Evaluate held-out Clean QA Graduation Benchmarks using the self-learned gate (ZERO manual Glue!)
    cs_res = eval_qa_valid_with_gate(model, boot, char2id, word_gate, surf, valid_cs, device)
    coig_res = eval_qa_valid_with_gate(model, boot, char2id, word_gate, surf, valid_coig, device)
    print("\n  ★ [端到端自学习虚词门 · 洁净 QA 验证集成绩 (零手工 Glue 掩码!)]")
    print(f"    · clean_commonsense_valid_300: R@1={100*cs_res['r1']:.1f}% | Guarded@95%={100*cs_res['guarded_at_95']:.1f}% (Abstain={100*cs_res['abstain']:.1f}%)")
    print(f"    · clean_coig_valid_300       : R@1={100*coig_res['r1']:.1f}% | Guarded@95%={100*coig_res['guarded_at_95']:.1f}% (Abstain={100*coig_res['abstain']:.1f}%)")

    # Save isolated JSON summary
    summary = {
        "seed": args.seed,
        "loo_sentences": len(loo_data),
        "qa_train_pairs": len(qa_pairs),
        "clean_commonsense_valid": cs_res,
        "clean_coig_valid": coig_res,
    }
    (out_dir / "learned_word_gate_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    torch.save({"word_gate": word_gate.state_dict(), "surf": surf.state_dict()}, out_dir / "learned_word_gate.pt")
    print(f"\n  [Done in {time.time() - t0:.1f}s] Saved isolated artifacts to {out_dir}")


if __name__ == "__main__":
    main()
