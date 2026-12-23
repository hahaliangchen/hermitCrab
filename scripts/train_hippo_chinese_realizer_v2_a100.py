#!/usr/bin/env python3
r"""
HermitCrab V2 · Hippocampus 512D Speaking Organ v2 (`ChineseRealizer512`, 6-Layer × 512D)
=========================================================================================
Strictly inside the Hippocampus module (4-layer 512D BERT encoder stays **100% 0-bit FROZEN**,
ZERO interference with Reasoning Layer weights, strictly <= Hippocampus 8,495-char vocab!).

Two-Stage Training Methodology (fixing both v1 weaknesses without changing architecture):
- **Stage A · Pure Chinese Fluency Pretraining (~15M–20M clean chars, ~6 min on A100)**:
  Pretrains the 6-layer 512D causal decoder (`~26.5M` params) on clean Chinese prose from
  `zh_commonsense_sft_train0.parquet` + `coig_cqia.jsonl` + `baike_qa_clean_450k.tsv.gz` +
  `scope_corpus.jsonl.gz` + 9-volume elementary Chinese textbooks (strictly 0% overlap with
  held-out validation splits!), eliminating v1's "600K-char cold-start stuttering".
- **Stage B · Polarity-Safe Skeleton + 4-Stage Elementary Chinese & Diverse Debate SFT (~3 min)**:
  1. Polarity-preserving skeleton extraction: combines self-learned `SparseWordGate512` (zero TSV!)
     with frozen Hippocampus `Switch` tokens (`role==2`), so negation/role markers (`不是/没有/被/把`)
     are NEVER dropped during shrink/expand!
  2. Elementary Chinese 4 stages (`[缩句] / [扩句] / [总结] / [作文]`) + `[常识]` grounded QA +
     2,400 programmatically varied domain-free `[答辩]` verbalizations (zero overlap with 5 held-out
     logic domains!).
  3. Exports compact Rust-loadable FP16 binary (`chinese_realizer_512d_v2.hcr`, ~53 MB) and runs
     the full 4-stage Elementary Chinese + Logic Debate blind graduation check!
"""

import argparse
import gzip
import json
import math
import random
import re
import struct
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_learned_word_gate_a100 import SparseWordGate512, extract_span_features, segment_to_spans
from polish_hippo_512d_a100_v3 import load_hcb5_binary
from train_hippo_512d import D_MODEL, RMSNorm, build_gate_features

BOS_ID = 0
EOS_ID = 1
HCR_MAGIC = b"HCR2"


class RealizerBlock512(nn.Module):
    """Pre-RMSNorm Causal Self-Attention + Cross-Attention to Frozen 512D Hippocampus + SiLU FFN."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, ffn_dim: int = 1536, dropout: float = 0.05):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.self_q = nn.Linear(d_model, d_model, bias=False)
        self.self_k = nn.Linear(d_model, d_model, bias=False)
        self.self_v = nn.Linear(d_model, d_model, bias=False)
        self.self_o = nn.Linear(d_model, d_model, bias=False)

        self.norm2 = RMSNorm(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_k = nn.Linear(d_model, d_model, bias=False)
        self.cross_v = nn.Linear(d_model, d_model, bias=False)
        self.cross_o = nn.Linear(d_model, d_model, bias=False)

        self.norm3 = RMSNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim, bias=True)
        self.ffn2 = nn.Linear(ffn_dim, d_model, bias=True)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        enc_h: torch.Tensor,
        enc_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        S = enc_h.size(1)

        h = self.norm1(x)
        q = self.self_q(h).view(B, T, H, Hd).transpose(1, 2)
        k = self.self_k(h).view(B, T, H, Hd).transpose(1, 2)
        v = self.self_v(h).view(B, T, H, Hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.self_o(ctx.transpose(1, 2).contiguous().view(B, T, D)))

        h = self.norm2(x)
        cq = self.cross_q(h).view(B, T, H, Hd).transpose(1, 2)
        ck = self.cross_k(enc_h).view(B, S, H, Hd).transpose(1, 2)
        cv = self.cross_v(enc_h).view(B, S, H, Hd).transpose(1, 2)
        c_mask = enc_mask.unsqueeze(1).unsqueeze(2).expand(B, 1, T, S)
        cctx = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=c_mask, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.cross_o(cctx.transpose(1, 2).contiguous().view(B, T, D)))

        h = self.norm3(x)
        x = x + self.drop(self.ffn2(F.silu(self.ffn1(h))))
        return x


class ChineseRealizer512V2(nn.Module):
    """6-layer × 512D Hippocampus Speaking Organ (~26.5M params, ~53 MB FP16, pure-CPU deployable!)."""

    def __init__(self, vocab_size: int, d_model: int = 512, n_layers: int = 6, n_heads: int = 8, ffn_dim: int = 1536, max_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.ffn_dim = ffn_dim
        self.max_len = max_len

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(0.05)
        self.blocks = nn.ModuleList([RealizerBlock512(d_model, n_heads, ffn_dim, dropout=0.05) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        # Standard Transformer init (crucial: PyTorch default Embedding std=1.0 is 50x too large!)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        resid_std = 0.02 / math.sqrt(2.0 * n_layers)
        for blk in self.blocks:
            for lin in (blk.self_q, blk.self_k, blk.self_v, blk.cross_q, blk.cross_k, blk.cross_v, blk.ffn1):
                nn.init.normal_(lin.weight, mean=0.0, std=0.02)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)
            for lin in (blk.self_o, blk.cross_o, blk.ffn2):
                nn.init.normal_(lin.weight, mean=0.0, std=resid_std)
                if lin.bias is not None:
                    nn.init.zeros_(lin.bias)

    def forward(self, tgt_in: torch.Tensor, enc_h: torch.Tensor, enc_mask: torch.Tensor) -> torch.Tensor:
        B, T = tgt_in.shape
        pos = torch.arange(T, device=tgt_in.device).unsqueeze(0).expand(B, T)
        x = self.drop(self.tok_emb(tgt_in) + self.pos_emb(pos))
        for blk in self.blocks:
            x = blk(x, enc_h, enc_mask)
        return self.lm_head(self.final_norm(x))

    @torch.no_grad()
    def generate(
        self,
        enc_h: torch.Tensor,
        enc_mask: torch.Tensor,
        id2char: Dict[int, str],
        max_new_tokens: int = 140,
        repetition_penalty: float = 1.12,
    ) -> str:
        self.eval()
        device = enc_h.device
        seq = [BOS_ID]
        for _ in range(max_new_tokens):
            if len(seq) >= self.max_len:
                break
            inp = torch.tensor([seq], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.forward(inp, enc_h, enc_mask)[0, -1].float()
            for prev_id in set(seq[-14:]):
                if prev_id > 1:
                    if logits[prev_id] > 0:
                        logits[prev_id] /= repetition_penalty
                    else:
                        logits[prev_id] *= repetition_penalty
            logits[BOS_ID] = -1e9
            nxt = int(logits.argmax().item())
            if nxt == EOS_ID:
                break
            seq.append(nxt)
        return "".join(id2char.get(i, "") for i in seq[1:])


def export_hcr2_fp16(realizer: ChineseRealizer512V2, path: Path) -> int:
    """Export compact FP16 binary `HCR2` (~53 MB) for future pure-CPU Rust Hippocampus loading."""
    def write_t(f, t: torch.Tensor):
        arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
        f.write(arr.tobytes())

    with path.open("wb") as f:
        f.write(HCR_MAGIC)
        f.write(struct.pack("<IIIIII", 2, realizer.vocab_size, realizer.d_model, realizer.n_layers, realizer.n_heads, realizer.ffn_dim))
        f.write(struct.pack("<I", realizer.max_len))
        write_t(f, realizer.tok_emb.weight)
        write_t(f, realizer.pos_emb.weight)
        for blk in realizer.blocks:
            write_t(f, blk.norm1.weight)
            write_t(f, blk.self_q.weight)
            write_t(f, blk.self_k.weight)
            write_t(f, blk.self_v.weight)
            write_t(f, blk.self_o.weight)
            write_t(f, blk.norm2.weight)
            write_t(f, blk.cross_q.weight)
            write_t(f, blk.cross_k.weight)
            write_t(f, blk.cross_v.weight)
            write_t(f, blk.cross_o.weight)
            write_t(f, blk.norm3.weight)
            write_t(f, blk.ffn1.weight)
            write_t(f, blk.ffn1.bias)
            write_t(f, blk.ffn2.weight)
            write_t(f, blk.ffn2.bias)
        write_t(f, realizer.final_norm.weight)
    return path.stat().st_size


def load_clean_fluency_chunks(
    root: Path,
    char2id: Dict[str, int],
    forbid_snippets: Set[str],
    elem_paras_tr: List[Dict],
    max_chars: int = 18_000_000,
    chunk_len: int = 160,
    seed: int = 20261222,
) -> List[List[int]]:
    """
    Gather ~15M–18M characters of clean, grammatical Chinese prose strictly within `char2id`
    and 100% disjoint from held-out validation splits!
    """
    texts: List[str] = []
    # 1. Elementary Chinese train paragraphs (repeated 4× for crisp elementary prose style)
    for _ in range(4):
        for p in elem_paras_tr:
            t = str(p.get("text", "")).strip()
            if len(t) >= 24:
                texts.append(t)

    def clean_prose(raw: str) -> str:
        s = re.sub(r"[#>*`\[\]\r]", "", raw)
        s = re.sub(r"\n+", "\n", s).strip()
        return s

    def is_clean_text(s: str) -> bool:
        if len(s) < 20:
            return False
        zh = len(re.findall(r"[\u4e00-\u9fff]", s))
        if zh / max(len(s), 1) < 0.65:
            return False
        if s[:18] in forbid_snippets:
            return False
        return True

    # 2. zh_commonsense_sft_train0.parquet (massive clean commonsense Chinese prose!)
    pq_path = root / "data_clean/zh_commonsense_sft_train0.parquet"
    if pq_path.exists():
        try:
            import pyarrow.parquet as pq
            tbl = pq.read_table(pq_path)
            cols = tbl.column_names
            ans_col = next((c for c in ("a", "answer", "output", "response", "text") if c in cols), cols[-1])
            q_col = next((c for c in ("q", "question", "instruction", "prompt") if c in cols), cols[0])
            qs = tbl[q_col].to_pylist()
            ans = tbl[ans_col].to_pylist()
            for q, a in zip(qs, ans):
                if not a:
                    continue
                s = clean_prose(str(a))
                if is_clean_text(s) and (not q or str(q).strip()[:18] not in forbid_snippets):
                    texts.append(s[:400])
        except Exception as e:
            print(f"  [warn] parquet load skipped: {e}")

    # 3. zh_commonsense_sft_15k.jsonl & coig_cqia.jsonl
    for fname, qk, ak in [
        ("data_clean/zh_commonsense_sft_15k.jsonl", "q", "a"),
        ("data_clean/coig_cqia.jsonl", "prompt", "response"),
    ]:
        p = root / fname
        if p.exists():
            with p.open(encoding="utf-8") as f:
                for ln in f:
                    try:
                        v = json.loads(ln)
                    except Exception:
                        continue
                    q = str(v.get(qk, "")).strip()
                    a = clean_prose(str(v.get(ak, "")))
                    if is_clean_text(a) and q[:18] not in forbid_snippets:
                        texts.append(a[:400])

    # 4. scope_corpus.jsonl.gz (locked Hippocampus encyclopedic + dialogue + procedural sentences)
    scope_gz = root / "checkpoints/v2_hippo_512_grad_v2/scope_corpus.jsonl.gz"
    if scope_gz.exists():
        buf = []
        with gzip.open(scope_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                t = str(v.get("text", "")).strip()
                if len(t) >= 12 and t[:18] not in forbid_snippets:
                    buf.append(t if t.endswith(("。", "！", "？")) else t + "。")
                    if len(buf) >= 3:
                        texts.append("".join(buf))
                        buf = []

    rng = random.Random(seed)
    rng.shuffle(texts)

    # Pack into clean <=chunk_len token ID sequences strictly inside char2id
    chunks: List[List[int]] = []
    tot_chars = 0
    for txt in texts:
        if tot_chars >= max_chars:
            break
        # Keep only characters inside Hippocampus char2id (zero OOV!)
        ids = [char2id[c] for c in txt if c in char2id]
        if len(ids) < 20:
            continue
        for off in range(0, len(ids), chunk_len):
            sub = ids[off : off + chunk_len]
            if len(sub) >= 24:
                chunks.append(sub)
                tot_chars += len(sub)
                if tot_chars >= max_chars:
                    break
    return chunks


@torch.no_grad()
def classify_spans_fast_gpu(
    old_gate: nn.Module,
    lex_counts: Dict[str, List[int]],
    hl: torch.Tensor,
    sent: str,
    toks: List[str],
    spans: List[Tuple[int, int]],
) -> List[int]:
    if not spans:
        return []
    ctx_list, tok_list = [], []
    for (a, b) in spans:
        cf, tf = build_gate_features(hl, sent, (a, b))
        ctx_list.append(cf)
        tok_list.append(tf)
    sc_ctx = old_gate.forward_ctx(torch.stack(ctx_list, dim=0)).cpu().numpy()
    sc_tok = old_gate.forward_tok(torch.stack(tok_list, dim=0)).cpu().numpy()
    roles: List[int] = []
    for ti, tok in enumerate(toks):
        comb = [0.65 * float(sc_ctx[ti, c]) + 0.35 * float(sc_tok[ti, c]) for c in range(3)]
        if tok in lex_counts:
            lc = lex_counts[tok]
            tot = sum(lc)
            if tot > 0:
                for c in range(3):
                    comb[c] += 1.4 * (lc[c] / tot)
        roles.append(max(range(3), key=lambda c: comb[c]))
    return roles


@torch.no_grad()
def extract_polarity_safe_skeletons(
    enc_model: nn.Module,
    old_gate: nn.Module,
    lex_counts: Dict[str, List[int]],
    word_gate: SparseWordGate512,
    boot,
    char2id: Dict[str, int],
    sentences: List[str],
    device: torch.device,
    keep_ratio: float = 0.45,
) -> List[Tuple[str, str]]:
    """
    Polarity-safe skeleton extraction:
    - Uses frozen 512D Hippocampus + self-learned `SparseWordGate512` (zero TSV!) for core salience;
    - ALWAYS protects frozen Hippocampus `Switch` tokens (`role == 2`, e.g. `不/不是/没/没有/把/被/非/别`)
      so negation and role direction are NEVER lost during shrink/expand!
    """
    out: List[Tuple[str, str]] = []
    bs = 192
    for st in range(0, len(sentences), bs):
        chunk = [s.strip()[:96] for s in sentences[st : st + bs] if len(s.strip()) >= 8]
        if not chunk:
            continue
        parsed = []
        for s in chunk:
            ids = [char2id.get(c, 1) for c in s]
            _, toks, spans = segment_to_spans(boot, s, max_len=96)
            if len(toks) >= 3:
                parsed.append((s, ids, toks, spans))
        if not parsed:
            continue
        max_l = max(len(x[1]) for x in parsed)
        inp = torch.zeros((len(parsed), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(parsed), max_l), dtype=torch.bool, device=device)
        for bi, x in enumerate(parsed):
            l = len(x[1])
            inp[bi, :l] = torch.tensor(x[1], dtype=torch.long, device=device)
            msk[bi, :l] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = enc_model.encode(inp, msk).float()
        for bi, (s, ids, toks, spans) in enumerate(parsed):
            hl = h[bi, : len(ids)]
            ft = extract_span_features(hl, spans, len(ids))
            gs = word_gate(ft).cpu().numpy()
            # Protect Hippocampus's own learned `Switch` tokens (role == 2) from ever being dropped!
            roles = classify_spans_fast_gpu(old_gate, lex_counts, hl, s, toks, spans)
            k = max(2, min(len(toks) - 1, int(round(len(toks) * keep_ratio))))
            picked = set(np.argsort(-gs)[:k].tolist())
            for ti, r in enumerate(roles):
                if r == 2:
                    picked.add(ti)
            # Cap at len(toks) - 1 so shrink always actually simplifies when possible
            if len(picked) >= len(toks) and len(toks) > 3:
                non_sw = [ti for ti in picked if roles[ti] != 2]
                if non_sw:
                    drop_i = min(non_sw, key=lambda idx: gs[idx])
                    picked.discard(drop_i)
            top_idx = sorted(picked)
            skel = " ".join(toks[i] for i in top_idx)
            out.append((s, skel))
    return out


@torch.no_grad()
def build_paragraph_pairs_v2(
    enc_model: nn.Module,
    old_gate: nn.Module,
    lex_counts: Dict[str, List[int]],
    word_gate: SparseWordGate512,
    boot,
    char2id: Dict[str, int],
    paras: List[Dict],
    device: torch.device,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    sum_pairs: List[Tuple[str, str]] = []
    essay_pairs: List[Tuple[str, str]] = []
    for p in paras:
        sents = [s.strip() for s in p.get("sentences", []) if 8 <= len(s.strip()) <= 64][:4]
        if len(sents) < 2:
            continue
        full_p = "".join(sents)[:180]
        all_txt = [full_p] + sents
        max_l = max(len(t) for t in all_txt)
        inp = torch.zeros((len(all_txt), max_l), dtype=torch.long, device=device)
        msk = torch.zeros((len(all_txt), max_l), dtype=torch.bool, device=device)
        for bi, t in enumerate(all_txt):
            ids = [char2id.get(c, 1) for c in t]
            inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            msk[bi, : len(ids)] = True
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = enc_model.encode(inp, msk).float()
        vecs = [F.normalize(h[bi, : len(t)].mean(dim=0), dim=0) for bi, t in enumerate(all_txt)]
        best_i = int(np.argmax([float(torch.dot(vecs[0], vecs[1 + j]).item()) for j in range(len(sents))]))
        sum_pairs.append((f"[总结]{full_p}", sents[best_i]))

        skels = []
        for j, s in enumerate(sents):
            _, toks, spans = segment_to_spans(boot, s, max_len=len(s))
            if len(toks) >= 2 and spans:
                hl = h[1 + j, : len(s)]
                ft = extract_span_features(hl, spans, len(s))
                gs = word_gate(ft).cpu().numpy()
                roles = classify_spans_fast_gpu(old_gate, lex_counts, hl, s, toks, spans)
                k = max(2, min(len(toks), int(round(len(toks) * 0.45))))
                picked = set(np.argsort(-gs)[:k].tolist())
                for ti, r in enumerate(roles):
                    if r == 2:
                        picked.add(ti)
                skels.append(" ".join(toks[i] for i in sorted(picked)))
        if len(skels) >= 2:
            essay_pairs.append((f"[作文]{' → '.join(skels)}", full_p))
    return sum_pairs, essay_pairs


def build_diverse_debate_pairs(seed: int = 20261222) -> List[Tuple[str, str]]:
    """
    2,400 varied, natural Chinese logic-debate phrasing pairs strictly over generic everyday concepts
    (ZERO overlap with held-out 5-domain evaluation entities or Shiji entities!).
    Teaches Hippocampus how to articulate Reasoning Layer's 6 proof outcomes fluently & faithfully.
    """
    rng = random.Random(seed)
    # Generic everyday causal triples (cause1, cause2, cause3, effect) — ZERO eval domain overlap!
    everyday = [
        ("连续暴雨", "上游泄洪", "堤坝渗水", "河水暴涨"),
        ("长期干旱", "灌溉中断", "气温骤升", "庄稼枯萎"),
        ("电瓶亏电", "油箱见底", "点火器老化", "汽车无法启动"),
        ("路面结冰", "刚洒过水", "积雪未清", "行人容易滑倒"),
        ("熬夜加班", "噪音干扰", "咖啡过量", "白天精神萎靡"),
        ("线路老化", "电压不稳", "保险丝烧断", "室内突然停电"),
        ("土壤板结", "光照不足", "浇水过多", "盆栽叶片发黄"),
        ("交通拥堵", "临时封路", "突发大雾", "通勤严重迟到"),
        ("食材变质", "生熟混放", "保存温度过高", "食物引发腹泻"),
        ("门窗未关", "空调滤网堵塞", "制冷剂泄漏", "房间降温缓慢"),
        ("水压不足", "管道结垢", "阀门未全开", "水龙头出水变小"),
        ("信号干扰", "路由过热", "网线松动", "视频画面卡顿"),
        ("铁器受潮", "沾染盐水", "漆面脱落", "金属表面生锈"),
        ("面粉受潮", "酵母失效", "室温偏低", "面团难以发酵"),
        ("轮胎漏气", "刹车卡滞", "轴承缺油", "骑行格外费力"),
        ("暴雨冲刷", "山体松动", "植被破坏", "山路发生塌方"),
        ("火候过大", "油温过高", "翻炒不及时", "菜肴容易烧焦"),
        ("通风不畅", "墙体渗漏", "湿度过高", "屋角滋生霉斑"),
        ("镜头起雾", "手部抖动", "对焦偏移", "照片画面模糊"),
        ("电池老化", "后台常驻过多", "屏幕过亮", "手机续航骤降"),
    ]
    swap_pairs = [
        ("小明", "帮助", "小红"), ("老师", "表扬", "学生"), ("猫", "追赶", "老鼠"),
        ("哥哥", "送给", "弟弟一本画册"), ("消防员", "救出", "受困群众"), ("厨师", "端给", "客人一碗面"),
        ("大风", "吹倒", "路边小树"), ("猎豹", "追逐", "羚羊"), ("师傅", "教会", "徒弟手艺"),
        ("姐姐", "提醒", "妹妹带伞"), ("医生", "叮嘱", "病人按时吃药"), ("牧羊犬", "引导", "羊群回圈"),
    ]

    pairs: List[Tuple[str, str]] = []
    for _ in range(18):
        for c1, c2, c3, eff in everyday:
            # 1. Valid multi-hop deduction
            tpl1 = rng.choice([
                f"成立。只要出现{c1}，顺着因果链就必然会导致{eff}。",
                f"这个推论成立：一旦发生{c1}，最终一定会引发{eff}。",
                f"可以确定成立，因为{c1}会一步步造成{eff}。",
            ])
            pairs.append((f"[答辩] 结论:成立 | 方式:正推 | 前提:{c1} | 推出:{eff}", tpl1))

            # 2. Zero-shot contrapositive
            tpl2 = rng.choice([
                f"成立。根据逆否律，既然没有出现{eff}，就可以断定并没有发生{c1}。",
                f"由逆否推演可知成立：目前没有{eff}，因此必然排除了{c1}的可能。",
                f"这个逆否结论成立，因为只要有{c1}就会引发{eff}，现在没有{eff}，说明一定没有{c1}。",
            ])
            pairs.append((f"[答辩] 结论:成立 | 方式:逆否 | 排除:{eff} | 推出:没有{c1}", tpl2))

            # 3. Fallacy rebuttal + concrete matrix counterexamples
            tpl3 = rng.choice([
                f"这个说法不必然成立。出现{eff}并不一定是{c1}造成的，也可能是{c2}或{c3}引起的。",
                f"不能这样直接倒推。除了{c1}之外，{c2}和{c3}同样会导致{eff}，因此结论不必然成立。",
                f"不必然成立，这里存在反例：{eff}未必来自{c1}，{c2}、{c3}都能独立引发同样的结果。",
            ])
            pairs.append((f"[答辩] 结论:不必然 | 观测:{eff} | 猜测:{c1} | 反例:{c2}、{c3}", tpl3))

            # 4. Cross-hop contradiction
            tpl4 = rng.choice([
                f"这两句话自相矛盾，既然已经确认{c1}，就不可能同时没有出现{eff}。",
                f"前后矛盾，无法同时成立：{c1}必然导致{eff}，不能一边说存在{c1}，一边又说没有{eff}。",
            ])
            pairs.append((f"[答辩] 结论:矛盾 | 条件1:{c1} | 条件2:没有{eff}", tpl4))

            # 5. Cross-paragraph q_gap recovery
            ev = f"早前的记录提到现场曾出现{c3}"
            tpl5 = rng.choice([
                f"结合你已经排除的条件，我从早前记忆里找回了关键伏笔「{c3}」：原文记录是「{ev}」，正好解释了当前未解的因果缺口。",
                f"我从之前的记忆中回捞到隐藏线索「{c3}」（原话：{ev}），它能直接补上目前解释不了的缺口。",
            ])
            pairs.append((f"[答辩] 结论:回捞伏笔 | 线索:{c3} | 证据:{ev}", tpl5))

    for _ in range(25):
        for a, v, b in swap_pairs:
            fact = f"{a}{v}{b}"
            wrong = f"{b}{v}{a}"
            tpl = rng.choice([
                f"这里角色说反了，我不能认同。记住的事实是「{fact}」，并不是「{wrong}」。",
                f"主宾顺序颠倒了：原文事实是「{fact}」，不是「{wrong}」。",
            ])
            pairs.append((f"[答辩] 结论:换位冲突 | 事实:{fact} | 错误:{wrong}", tpl))

    for _ in range(40):
        pairs.append((
            "[答辩] 结论:拒答 | 依据:无",
            rng.choice([
                "我目前没有查到足够可靠的事实资料或逻辑闭环证据，不能凭空编造答案。",
                "记忆库和逻辑房里都没有相关依据，我选择诚实拒答，不会胡乱猜测。",
            ]),
        ))

    rng.shuffle(pairs)
    return pairs[:2600]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--gate-pt", type=str, default="checkpoints/exp_learned_word_gate/learned_word_gate.pt")
    ap.add_argument("--elem-dir", type=str, default="checkpoints/elementary_chinese_corpus")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_chinese_realizer_v2")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--pretrain-chars", type=int, default=16_000_000)
    ap.add_argument("--pretrain-epochs", type=int, default=2)
    ap.add_argument("--sft-epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=128)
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

    print(f"[ChineseRealizer512 v2 · 6L×512D] device={device} | Loading 0-bit frozen 512D Hippocampus...")
    enc_model, old_gate, lex_counts, _, char2id, boot, _ = load_hcb5_binary(root / args.hcb, device)
    enc_model.eval()
    old_gate.eval()
    for p in list(enc_model.parameters()) + list(old_gate.parameters()):
        p.requires_grad_(False)

    vocab_size = max(char2id.values()) + 2
    id2char = {v: k for k, v in char2id.items()}

    word_gate = SparseWordGate512(D_MODEL, hidden=128).to(device)
    gate_ckpt = torch.load(root / args.gate_pt, map_location=device)
    word_gate.load_state_dict(gate_ckpt["word_gate"])
    word_gate.eval()
    for p in word_gate.parameters():
        p.requires_grad_(False)

    elem_dir = root / args.elem_dir
    elem_sents_tr = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_train.jsonl").open(encoding="utf-8")]
    elem_sents_va = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_valid.jsonl").open(encoding="utf-8")]
    elem_paras_tr = [json.loads(ln) for ln in (elem_dir / "elementary_paras_train.jsonl").open(encoding="utf-8")]
    elem_paras_va = [json.loads(ln) for ln in (elem_dir / "elementary_paras_valid.jsonl").open(encoding="utf-8")]

    # Build strict zero-leakage validation guard
    forbid_snippets: Set[str] = set()
    for s in elem_sents_va:
        forbid_snippets.add(s[:18])
    for p in elem_paras_va:
        forbid_snippets.add(str(p.get("text", ""))[:18])
    for vp in [
        root / "checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz",
        root / "checkpoints/v2_hippo_512_grad_v3/clean_coig_valid_300.tsv.gz",
    ]:
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8") as f:
                for ln in f:
                    for col in ln.rstrip("\n").split("\t")[:2]:
                        if len(col.strip()) >= 8:
                            forbid_snippets.add(col.strip()[:18])

    realizer = ChineseRealizer512V2(
        vocab_size=vocab_size, d_model=D_MODEL, n_layers=6, n_heads=8, ffn_dim=1536, max_len=200
    ).to(device)
    with torch.no_grad():
        n_copy = min(enc_model.char_emb.weight.size(0), realizer.tok_emb.weight.size(0))
        realizer.tok_emb.weight[:n_copy].copy_(enc_model.char_emb.weight[:n_copy])
    n_params = sum(p.numel() for p in realizer.parameters())
    print(f"  ChineseRealizer512V2 params = {n_params / 1e6:.2f}M (6L×512D, backbone 0-bit FROZEN!)")

    # =========================================================================
    # STAGE A: Pure Chinese Fluency Pretraining (~16M clean chars!)
    # =========================================================================
    t_a = time.time()
    pre_chunks = load_clean_fluency_chunks(
        root, char2id, forbid_snippets, elem_paras_tr, max_chars=args.pretrain_chars, chunk_len=160, seed=args.seed
    )
    tot_pre_chars = sum(len(c) for c in pre_chunks)
    print(
        f"\n  [阶段 A · 纯中文流利语感预热] chunks={len(pre_chunks)} ({tot_pre_chars / 1e6:.2f}M chars, 0 OOV, 0% valid leak)"
    )

    # Precompute a single shared neutral prompt encoding `[语言]` for pure LM pretraining
    lm_prompt_ids = torch.tensor([[char2id.get(c, 1) for c in "[语言]"]], dtype=torch.long, device=device)
    lm_prompt_msk = torch.ones_like(lm_prompt_ids, dtype=torch.bool)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lm_enc_h_1 = enc_model.encode(lm_prompt_ids, lm_prompt_msk)  # [1, 4, D]

    opt_a = torch.optim.AdamW(realizer.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    steps_a = max(args.pretrain_epochs * (len(pre_chunks) // args.batch_size), 1)
    warmup_a = min(300, max(steps_a // 10, 1))
    def lr_lambda_a(step: int) -> float:
        if step < warmup_a:
            return float(step + 1) / float(warmup_a)
        prog = float(step - warmup_a) / float(max(steps_a - warmup_a, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    sched_a = torch.optim.lr_scheduler.LambdaLR(opt_a, lr_lambda_a)
    rng = random.Random(args.seed)

    for ep in range(1, args.pretrain_epochs + 1):
        realizer.train()
        rng.shuffle(pre_chunks)
        lsum, st_cnt = 0.0, 0
        te = time.time()
        for st in range(0, len(pre_chunks) - args.batch_size + 1, args.batch_size):
            batch = pre_chunks[st : st + args.batch_size]
            B = len(batch)
            max_t = max(len(x) for x in batch) + 1
            tgt_in = torch.zeros((B, max_t), dtype=torch.long, device=device)
            tgt_out = torch.full((B, max_t), -100, dtype=torch.long, device=device)
            for bi, ids in enumerate(batch):
                tgt_in[bi, 0] = BOS_ID
                tgt_in[bi, 1 : 1 + len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                tgt_out[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                tgt_out[bi, len(ids)] = EOS_ID

            eh = lm_enc_h_1.expand(B, -1, -1)
            em = lm_prompt_msk.expand(B, -1)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = realizer(tgt_in, eh, em)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1), ignore_index=-100)
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(realizer.parameters(), 1.5)
            opt_a.step()
            sched_a.step()
            lsum += loss.item()
            st_cnt += 1
        avg_l = lsum / max(st_cnt, 1)
        print(f"    Stage-A ep={ep}/{args.pretrain_epochs} | lm_loss={avg_l:.4f} | ppl={math.exp(min(avg_l, 10.0)):.2f} | {time.time()-te:.1f}s")
    print(f"  [阶段 A 完成] 耗时={time.time() - t_a:.1f}s")

    # =========================================================================
    # STAGE B: Polarity-Safe 4-Stage Elementary Chinese + QA + Diverse Debate SFT
    # =========================================================================
    t_b = time.time()
    extra_sents: List[str] = []
    scope_gz = root / "checkpoints/v2_hippo_512_grad_v2/scope_corpus.jsonl.gz"
    if scope_gz.exists():
        with gzip.open(scope_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                s = str(v.get("text", "")).strip()
                if 10 <= len(s) <= 56 and s[:18] not in forbid_snippets and all(c in char2id for c in s):
                    extra_sents.append(s)
    rng.shuffle(extra_sents)
    extra_sents = extra_sents[:28000]

    qa_train_pairs: List[Tuple[str, str]] = []
    cs15 = root / "data_clean/zh_commonsense_sft_15k.jsonl"
    if cs15.exists():
        with cs15.open(encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = str(v.get("q", "")).strip()
                a_raw = str(v.get("a", "")).strip()
                first_s = re.split(r"[\n。！？]", a_raw)[0].strip()
                if not (6 <= len(q) <= 40 and 12 <= len(first_s) <= 60):
                    continue
                a = first_s + "。"
                if q[:18] in forbid_snippets or a[:18] in forbid_snippets:
                    continue
                if all(c in char2id for c in a):
                    qa_train_pairs.append((f"[常识]{q} | 资料:{a}", a))
    rng.shuffle(qa_train_pairs)
    qa_train_pairs = qa_train_pairs[:10000]

    print(
        f"\n  [阶段 B · 极性保护骨架抽取 + 小学语文 4 关 & 多样化答辩精调] "
        f"(elem_tr={len(elem_sents_tr)}, extra={len(extra_sents)}, paras={len(elem_paras_tr)})"
    )
    elem_skel_tr = extract_polarity_safe_skeletons(enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_sents_tr, device, 0.46)
    elem_skel_va = extract_polarity_safe_skeletons(enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_sents_va, device, 0.46)
    extra_skel_tr = extract_polarity_safe_skeletons(enc_model, old_gate, lex_counts, word_gate, boot, char2id, extra_sents, device, 0.48)
    sum_tr, essay_tr = build_paragraph_pairs_v2(enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_paras_tr, device)
    sum_va, essay_va = build_paragraph_pairs_v2(enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_paras_va, device)

    sft_pairs: List[Tuple[str, str]] = []
    for s, sk in elem_skel_tr:
        sft_pairs.append((f"[扩句]{sk}", s))
        sft_pairs.append((f"[扩句]{sk}", s))
        sft_pairs.append((f"[缩句]{s}", sk))
    for s, sk in extra_skel_tr:
        sft_pairs.append((f"[扩句]{sk}", s))
        if rng.random() < 0.45:
            sft_pairs.append((f"[缩句]{s}", sk))
    for src, tgt in sum_tr:
        sft_pairs.append((src, tgt))
        sft_pairs.append((src, tgt))
    for src, tgt in essay_tr:
        sft_pairs.append((src, tgt))
        sft_pairs.append((src, tgt))
    sft_pairs.extend(qa_train_pairs)
    sft_pairs.extend(build_diverse_debate_pairs(args.seed))

    def encode_str(txt: str, max_l: int) -> List[int]:
        return [char2id.get(c, 1) for c in txt[:max_l]]

    sft_enc = []
    for src, tgt in sft_pairs:
        si = encode_str(src, 184)
        ti = encode_str(tgt, 160)
        if len(si) >= 3 and len(ti) >= 3:
            sft_enc.append((si, ti))
    print(f"  SFT pairs={len(sft_enc)} prepared in {time.time() - t_b:.1f}s!")

    opt_b = torch.optim.AdamW(realizer.parameters(), lr=2.5e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    steps_b = max(args.sft_epochs * (len(sft_enc) // args.batch_size), 1)
    warmup_b = min(200, max(steps_b // 10, 1))
    def lr_lambda_b(step: int) -> float:
        if step < warmup_b:
            return float(step + 1) / float(warmup_b)
        prog = float(step - warmup_b) / float(max(steps_b - warmup_b, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))
    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, lr_lambda_b)

    for ep in range(1, args.sft_epochs + 1):
        realizer.train()
        rng.shuffle(sft_enc)
        lsum, st_cnt = 0.0, 0
        te = time.time()
        for st in range(0, len(sft_enc) - args.batch_size + 1, args.batch_size):
            batch = sft_enc[st : st + args.batch_size]
            B = len(batch)
            max_s = max(len(x[0]) for x in batch)
            max_t = max(len(x[1]) for x in batch) + 1
            src_ids = torch.zeros((B, max_s), dtype=torch.long, device=device)
            src_msk = torch.zeros((B, max_s), dtype=torch.bool, device=device)
            tgt_in = torch.zeros((B, max_t), dtype=torch.long, device=device)
            tgt_out = torch.full((B, max_t), -100, dtype=torch.long, device=device)
            for bi, (si, ti) in enumerate(batch):
                src_ids[bi, : len(si)] = torch.tensor(si, dtype=torch.long, device=device)
                src_msk[bi, : len(si)] = True
                tgt_in[bi, 0] = BOS_ID
                tgt_in[bi, 1 : 1 + len(ti)] = torch.tensor(ti, dtype=torch.long, device=device)
                tgt_out[bi, : len(ti)] = torch.tensor(ti, dtype=torch.long, device=device)
                tgt_out[bi, len(ti)] = EOS_ID

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eh = enc_model.encode(src_ids, src_msk)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = realizer(tgt_in, eh, src_msk)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1), ignore_index=-100)
            opt_b.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(realizer.parameters(), 1.5)
            opt_b.step()
            sched_b.step()
            lsum += loss.item()
            st_cnt += 1
        avg_l = lsum / max(st_cnt, 1)
        if ep in (1, 2, 4, 6, args.sft_epochs):
            print(f"    Stage-B ep={ep:2d}/{args.sft_epochs} | sft_loss={avg_l:.4f} | ppl={math.exp(min(avg_l, 10.0)):.2f} | {time.time()-te:.1f}s")

    # =========================================================================
    # 4-STAGE ELEMENTARY CHINESE + DEBATE BLIND GRADUATION CHECK (100% UNSEEN!)
    # =========================================================================
    realizer.eval()

    def run_gen(prompt: str, max_tok: int = 128) -> str:
        si = encode_str(prompt, 184)
        src_ids = torch.tensor([si], dtype=torch.long, device=device)
        src_msk = torch.ones_like(src_ids, dtype=torch.bool)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eh = enc_model.encode(src_ids, src_msk)
        return realizer.generate(eh, src_msk, id2char, max_new_tokens=max_tok)

    print("\n" + "=" * 78)
    print("  ★ 小学语文 4 关毕业盲考 v2（16M字中文语感预热 + 极性保护 + 100% 未见考题）")
    print("=" * 78)

    # Stage 1: Shrink
    print("\n  [第 1 关 · 缩句（未见小学课文长句 -> 核心骨架）]")
    shrink_f1s = []
    for s, gold_sk in elem_skel_va[:80]:
        pred = run_gen(f"[缩句]{s}", 48)
        g_set = set(gold_sk.replace(" ", ""))
        p_set = set(pred.replace(" ", ""))
        ov = len(g_set & p_set)
        shrink_f1s.append(2 * ov / max(len(g_set) + len(p_set), 1))
    print(f"    · 80 句未见课文缩句字级 F1 = {100*np.mean(shrink_f1s):.1f}%")
    for s, gold_sk in elem_skel_va[:6]:
        print(f"      原句: {s}")
        print(f"      缩句: {run_gen(f'[缩句]{s}', 48)}  (参考: {gold_sk})")

    # Stage 2: Expand + Polarity Preservation
    print("\n  [第 2 关 · 扩句 / 骨架说人话（未见小学课文骨架 -> 通顺人话）]")
    skel_covs = []
    for s, sk in elem_skel_va[:80]:
        pred = run_gen(f"[扩句]{sk}", 76)
        kws = [w for w in sk.split() if w]
        skel_covs.append(sum(1 for w in kws if w in pred) / max(len(kws), 1))
    print(f"    · 80 句未见课文扩句核心词保真率 = {100*np.mean(skel_covs):.1f}%")
    for s, sk in elem_skel_va[:6]:
        print(f"      骨架: {sk}")
        print(f"      说人话: {run_gen(f'[扩句]{sk}', 76)}")
        print(f"      (原课文: {s})")
    # Explicit polarity check on "四十不是十四，十四不是四十。"
    pol_sk = "四十 不是 十四 十四 不是 四十"
    print(f"      [极性专项] 骨架: {pol_sk} -> {run_gen(f'[扩句]{pol_sk}', 48)}")

    # Stage 3: Summarize
    print("\n  [第 3 关 · 段落总结（未见小学课文多句段落 -> 一句话概括）]")
    for src, gold in sum_va[:5]:
        print(f"      段落: {src[4:110]}...")
        print(f"      总结: {run_gen(src, 76)}")

    # Stage 4: Closed-Loop Short Essay + Unseen Logic Debate
    print("\n  [第 4 关 · 闭环小作文（未见提纲 -> 多句连贯短文）]")
    for src, gold in essay_va[:4]:
        print(f"      提纲: {src[4:]}")
        print(f"      成文: {run_gen(src, 130)}")

    print("\n  [附加 · 全新未见领域逻辑答辩自然表达（金融 / 医疗 / 史记，训练 0 出现！）]")
    for p in [
        "[答辩] 结论:成立 | 方式:正推 | 前提:企业伪造财报 | 推出:资金链断裂",
        "[答辩] 结论:不必然 | 观测:资金链断裂 | 猜测:伪造财报 | 反例:核心股东撤资、抵押物贬值",
        "[答辩] 结论:成立 | 方式:逆否 | 排除:呼吸困难 | 推出:没有细菌感染",
        "[答辩] 结论:矛盾 | 条件1:恶意拖欠货款 | 条件2:没有资金链断裂",
        "[答辩] 结论:换位冲突 | 事实:刘邦封韩信为齐王 | 错误:韩信封刘邦为齐王",
        "[答辩] 结论:回捞伏笔 | 线索:高海拔缺氧 | 证据:上周小李在高原徒步时出现高海拔缺氧",
        "[答辩] 结论:拒答 | 依据:无",
    ]:
        print(f"      推理结论: {p}")
        print(f"      人话答辩: {run_gen(p, 96)}")

    # Export both PyTorch and compact Rust FP16 binary (.hcr)
    torch.save(
        {"realizer": realizer.state_dict(), "vocab_size": vocab_size, "d_model": D_MODEL, "n_layers": 6},
        out_dir / "chinese_realizer_512d_v2.pt",
    )
    hcr_path = out_dir / "chinese_realizer_512d_v2.hcr"
    hcr_bytes = export_hcr2_fp16(realizer, hcr_path)
    rep = {
        "seed": args.seed,
        "params": n_params,
        "pretrain_chars": tot_pre_chars,
        "sft_pairs": len(sft_enc),
        "shrink_char_f1": float(np.mean(shrink_f1s)),
        "expand_skeleton_coverage": float(np.mean(skel_covs)),
        "hcr_size_mb": round(hcr_bytes / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "graduation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  [Done in {time.time() - t0:.1f}s] Exported {hcr_path} ({rep['hcr_size_mb']} MB FP16)!")


if __name__ == "__main__":
    main()
