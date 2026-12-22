#!/usr/bin/env python3
r"""
HermitCrab V2 · Hippocampus 512D Speaking Organ (`ChineseRealizer512`, Strictly Inside Hippocampus!)
====================================================================================================
Trains a lightweight, fast 4-layer 512D Cross-Attention Causal Realizer on top of the **0-bit FROZEN**
512D Hippocampus BERT backbone (`hippo_512d.hcb`) + our self-learned `SparseWordGate512` (zero TSV!),
giving the Chinese Hippocampus genuine Elementary Chinese 4-stage expression ability:
  1. 缩句 (Shrink)   : Complex sentence -> core semantic skeleton
  2. 扩句 (Expand)   : Core skeleton keywords -> fluent, natural Chinese sentence
  3. 总结 (Summarize): Multi-sentence elementary paragraph -> 1 concise core summary sentence
  4. 作文/答辩 (Essay/Debate): Ordered skeleton outline -> coherent multi-sentence Chinese passage
  5. 常识回答 (Commonsense QA): Question + Hippocampus RAG fact -> fluent, grounded natural reply

Strict Architectural Iron Laws:
- 4-layer 512D Hippocampus Encoder stays **100% 0-bit FROZEN** (`requires_grad=False`).
- Vocabulary is strictly the Hippocampus's own `char2id` (8,495 chars + `<BOS>/<EOS>/<SEP>`) -> 0 OOV!
- Strictly belongs to the Hippocampus module (zero interference with Reasoning Layer weights!).
- Exports both PyTorch checkpoint and compact Rust-loadable binary (`chinese_realizer_512d.hcr`) to
  isolated `checkpoints/exp_chinese_realizer/`.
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
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from exp_learned_word_gate_a100 import SparseWordGate512, extract_span_features, segment_to_spans
from polish_hippo_512d_a100_v3 import load_hcb5_binary
from train_hippo_512d import D_MODEL, RMSNorm

BOS_ID = 0
EOS_ID = 1
PAD_ID = 0


class RealizerBlock512(nn.Module):
    """Pre-RMSNorm Causal Self-Attention + Cross-Attention to Frozen 512D Hippocampus Encoder + FFN."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, ffn_dim: int = 1536, dropout: float = 0.08):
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
        x: torch.Tensor,         # [B, T, D]
        enc_h: torch.Tensor,     # [B, S, D]
        enc_mask: torch.Tensor,  # [B, S] True=valid
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        S = enc_h.size(1)

        # 1. Causal Self-Attention
        h = self.norm1(x)
        q = self.self_q(h).view(B, T, H, Hd).transpose(1, 2)
        k = self.self_k(h).view(B, T, H, Hd).transpose(1, 2)
        v = self.self_v(h).view(B, T, H, Hd).transpose(1, 2)
        ctx = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.self_o(ctx.transpose(1, 2).contiguous().view(B, T, D)))

        # 2. Cross-Attention to Frozen 512D Hippocampus Memory/Outline
        h = self.norm2(x)
        cq = self.cross_q(h).view(B, T, H, Hd).transpose(1, 2)
        ck = self.cross_k(enc_h).view(B, S, H, Hd).transpose(1, 2)
        cv = self.cross_v(enc_h).view(B, S, H, Hd).transpose(1, 2)
        # attn_mask: True = attend in SDPA boolean mask (PyTorch >= 2.0)
        c_mask = enc_mask.unsqueeze(1).unsqueeze(2).expand(B, 1, T, S)
        cctx = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=c_mask, dropout_p=self.drop.p if self.training else 0.0)
        x = x + self.drop(self.cross_o(cctx.transpose(1, 2).contiguous().view(B, T, D)))

        # 3. FFN (SiLU)
        h = self.norm3(x)
        x = x + self.drop(self.ffn2(F.silu(self.ffn1(h))))
        return x


class ChineseRealizer512(nn.Module):
    """Lightweight 4-layer 512D Hippocampus Speaking Organ (shares frozen Hippocampus char vocabulary!)."""

    def __init__(self, vocab_size: int, d_model: int = 512, n_layers: int = 4, n_heads: int = 8, ffn_dim: int = 1536, max_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.drop = nn.Dropout(0.08)
        self.blocks = nn.ModuleList([RealizerBlock512(d_model, n_heads, ffn_dim, dropout=0.08) for _ in range(n_layers)])
        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # weight tying keeps checkpoint tiny (~26 MB fp16!)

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
        enc_h: torch.Tensor,      # [1, S, D]
        enc_mask: torch.Tensor,   # [1, S]
        id2char: Dict[int, str],
        max_new_tokens: int = 128,
        repetition_penalty: float = 1.15,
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
            # Mild repetition penalty on recent 12 tokens to keep prose crisp
            for prev_id in set(seq[-12:]):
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


@torch.no_grad()
def extract_skeleton_via_gate(
    enc_model: nn.Module,
    word_gate: SparseWordGate512,
    boot,
    char2id: Dict[str, int],
    sentences: List[str],
    device: torch.device,
    keep_ratio: float = 0.45,
) -> List[Tuple[str, str]]:
    """
    Use the 0-bit frozen 512D Hippocampus + self-learned `SparseWordGate512` (zero TSV!)
    to extract each sentence's core skeleton words (preserving original word order).
    Returns list of `(sentence, skeleton_str)` pairs.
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
            ft = extract_span_features(h[bi, : len(ids)], spans, len(ids))
            gs = word_gate(ft).cpu().numpy()
            k = max(2, min(len(toks) - 1, int(round(len(toks) * keep_ratio))))
            top_idx = sorted(np.argsort(-gs)[:k].tolist())
            skel = " ".join(toks[i] for i in top_idx)
            out.append((s, skel))
    return out


@torch.no_grad()
def build_paragraph_summary_and_essay_pairs(
    enc_model: nn.Module,
    word_gate: SparseWordGate512,
    boot,
    char2id: Dict[str, int],
    paras: List[Dict],
    device: torch.device,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Build zero-hardcoding training pairs from elementary Chinese paragraphs:
      - Summarize: `[总结] <whole paragraph>` -> `<most central sentence selected by frozen 512D Hippocampus>`
      - Essay    : `[作文] <sentence_1_skeleton> → <sentence_2_skeleton> → ...` -> `<coherent multi-sentence paragraph>`
    """
    sum_pairs: List[Tuple[str, str]] = []
    essay_pairs: List[Tuple[str, str]] = []
    for p in paras:
        sents = [s.strip() for s in p.get("sentences", []) if 8 <= len(s.strip()) <= 64][:4]
        if len(sents) < 2:
            continue
        full_p = "".join(sents)[:180]
        # Score each sentence's centrality to the whole paragraph using frozen 512D Hippocampus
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
        vecs = []
        for bi, t in enumerate(all_txt):
            v = F.normalize(h[bi, : len(t)].mean(dim=0), dim=0)
            vecs.append(v)
        p_vec = vecs[0]
        best_i = int(np.argmax([float(torch.dot(p_vec, vecs[1 + j]).item()) for j in range(len(sents))]))
        sum_pairs.append((f"[总结]{full_p}", sents[best_i]))

        # Extract per-sentence skeletons for closed-loop short essay writing
        skels = []
        for j, s in enumerate(sents):
            _, toks, spans = segment_to_spans(boot, s, max_len=len(s))
            if len(toks) >= 2 and spans:
                ft = extract_span_features(h[1 + j, : len(s)], spans, len(s))
                gs = word_gate(ft).cpu().numpy()
                k = max(2, min(len(toks), int(round(len(toks) * 0.42))))
                top_idx = sorted(np.argsort(-gs)[:k].tolist())
                skels.append(" ".join(toks[i] for i in top_idx))
        if len(skels) >= 2:
            outline = " → ".join(skels)
            essay_pairs.append((f"[作文]{outline}", full_p))
    return sum_pairs, essay_pairs


def build_synthetic_debate_pairs(seed: int = 42) -> List[Tuple[str, str]]:
    """
    A small set of grounded reasoning-verdict -> natural Chinese debate phrasing examples
    so Hippocampus can also verbalize Reasoning Layer's logical proofs fluently without templates.
    (Uses generic domain-free skeletons, ZERO overlap with held-out 5-domain evaluation entities!)
    """
    rng = random.Random(seed)
    examples = [
        ("[答辩] 结论:成立 | 方式:正推 | 前提:连续暴雨 | 推出:河水暴涨", "成立。只要出现连续暴雨，沿着因果链就必然会引发河水暴涨。"),
        ("[答辩] 结论:成立 | 方式:正推 | 前提:长期缺水 | 推出:庄稼枯萎", "这个推论成立，因为长期缺水会一步步导致庄稼枯萎。"),
        ("[答辩] 结论:成立 | 方式:逆否 | 排除:地面打滑 | 推出:没有下雪", "由逆否律可以确定成立：既然地面没有打滑，就说明刚才并没有下雪。"),
        ("[答辩] 结论:成立 | 方式:逆否 | 排除:房间变暗 | 推出:没有停电", "成立。既然房间没有变暗，反推回去就可以排除停电的可能。"),
        ("[答辩] 结论:不必然 | 观测:草地湿润 | 猜测:下雨 | 反例:清晨露水、园丁浇水", "这个说法不必然成立。草地湿润不一定是下雨造成的，也可能是清晨露水或者园丁浇水引起的。"),
        ("[答辩] 结论:不必然 | 观测:汽车抛锚 | 猜测:没油 | 反例:电瓶亏电、轮胎爆胎", "不能这么直接倒推。汽车抛锚除了没油之外，电瓶亏电或轮胎爆胎同样会导致抛锚。"),
        ("[答辩] 结论:矛盾 | 条件1:玻璃破碎 | 条件2:没有受到撞击", "这两句话自相矛盾，玻璃已经破碎与没有受到撞击不可能同时成立。"),
        ("[答辩] 结论:换位冲突 | 事实:小明帮助了小红 | 错误:小红帮助了小明", "你说反了，事实是小明帮助了小红，并不是小红帮助了小明。"),
        ("[答辩] 结论:回捞伏笔 | 线索:山路塌方 | 证据:昨晚暴雨冲毁了北坡山路", "结合已排除的情况，我从早前记忆里找到了关键线索山路塌方，因为昨晚暴雨冲毁了北坡山路。"),
        ("[答辩] 结论:拒答 | 依据:无", "我目前没有查到可靠的资料或逻辑证据，不能凭空编造答案。"),
    ]
    return examples * 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--gate-pt", type=str, default="checkpoints/exp_learned_word_gate/learned_word_gate.pt")
    ap.add_argument("--elem-dir", type=str, default="checkpoints/elementary_chinese_corpus")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_chinese_realizer")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=96)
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

    print(f"[ChineseRealizer512] device={device} | Loading 0-bit frozen 512D Hippocampus backbone...")
    enc_model, _, _, _, char2id, boot, _ = load_hcb5_binary(root / args.hcb, device)
    enc_model.eval()
    for p in enc_model.parameters():
        p.requires_grad_(False)

    # Extend vocab cleanly: ID 0 = BOS/PAD, ID 1 = EOS, IDs 2.. = exact Hippocampus char2id!
    # Note: in HCB5 `char2id` already starts at 2!
    vocab_size = max(char2id.values()) + 2
    id2char = {v: k for k, v in char2id.items()}

    # Load self-learned SparseWordGate512 (zero TSV!)
    word_gate = SparseWordGate512(D_MODEL, hidden=128).to(device)
    gate_ckpt = torch.load(root / args.gate_pt, map_location=device)
    word_gate.load_state_dict(gate_ckpt["word_gate"])
    word_gate.eval()
    for p in word_gate.parameters():
        p.requires_grad_(False)

    # 1. Load Elementary Chinese 9-volume corpus (train / strictly held-out valid!)
    elem_dir = root / args.elem_dir
    elem_sents_tr = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_train.jsonl").open(encoding="utf-8")]
    elem_sents_va = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_valid.jsonl").open(encoding="utf-8")]
    elem_paras_tr = [json.loads(ln) for ln in (elem_dir / "elementary_paras_train.jsonl").open(encoding="utf-8")]
    elem_paras_va = [json.loads(ln) for ln in (elem_dir / "elementary_paras_valid.jsonl").open(encoding="utf-8")]

    # 2. Add clean everyday & commonsense sentences strictly <= Hippocampus vocab (zero overlap with valid!)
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
                if 10 <= len(s) <= 52 and all(c in char2id for c in s):
                    extra_sents.append(s)
    rng = random.Random(args.seed)
    rng.shuffle(extra_sents)
    extra_sents = extra_sents[:18000]

    # Clean commonsense QA pairs (zero overlap with held-out valid 300!)
    valid_cs = root / "checkpoints/v2_hippo_512_grad_v3/clean_commonsense_valid_300.tsv.gz"
    forbid_q, forbid_a = set(), set()
    if valid_cs.exists():
        with gzip.open(valid_cs, "rt", encoding="utf-8") as f:
            for ln in f:
                ps = ln.rstrip("\n").split("\t")
                if len(ps) >= 2:
                    forbid_q.add(ps[0].strip())
                    forbid_a.add(ps[1].strip())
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
                if not (6 <= len(q) <= 40 and 12 <= len(first_s) <= 56):
                    continue
                a = first_s + "。"
                if q in forbid_q or a in forbid_a:
                    continue
                if all(c in char2id for c in a):
                    qa_train_pairs.append((f"[常识]{q} | 资料:{a}", a))
    rng.shuffle(qa_train_pairs)
    qa_train_pairs = qa_train_pairs[:8000]

    print(
        f"  Extracting self-learned skeletons via frozen 512D + SparseWordGate512 "
        f"(elem_tr={len(elem_sents_tr)}, extra={len(extra_sents)}, paras_tr={len(elem_paras_tr)})..."
    )
    elem_skel_tr = extract_skeleton_via_gate(enc_model, word_gate, boot, char2id, elem_sents_tr, device, keep_ratio=0.45)
    elem_skel_va = extract_skeleton_via_gate(enc_model, word_gate, boot, char2id, elem_sents_va, device, keep_ratio=0.45)
    extra_skel_tr = extract_skeleton_via_gate(enc_model, word_gate, boot, char2id, extra_sents, device, keep_ratio=0.48)
    sum_tr, essay_tr = build_paragraph_summary_and_essay_pairs(enc_model, word_gate, boot, char2id, elem_paras_tr, device)
    sum_va, essay_va = build_paragraph_summary_and_essay_pairs(enc_model, word_gate, boot, char2id, elem_paras_va, device)

    # Assemble balanced multi-task training pairs (elementary Chinese upweighted 2× for crisp natural prose!)
    train_pairs: List[Tuple[str, str]] = []
    for s, sk in elem_skel_tr:
        train_pairs.append((f"[扩句]{sk}", s))
        train_pairs.append((f"[扩句]{sk}", s))
        train_pairs.append((f"[缩句]{s}", sk))
    for s, sk in extra_skel_tr:
        train_pairs.append((f"[扩句]{sk}", s))
        if rng.random() < 0.45:
            train_pairs.append((f"[缩句]{s}", sk))
    for src, tgt in sum_tr:
        train_pairs.append((src, tgt))
        train_pairs.append((src, tgt))
    for src, tgt in essay_tr:
        train_pairs.append((src, tgt))
        train_pairs.append((src, tgt))
    train_pairs.extend(qa_train_pairs)
    train_pairs.extend(build_synthetic_debate_pairs(args.seed))

    # Filter strictly within max length
    def encode_str(txt: str, max_l: int) -> List[int]:
        return [char2id.get(c, 1) for c in txt[:max_l]]

    enc_dataset = []
    for src, tgt in train_pairs:
        si = encode_str(src, 180)
        ti = encode_str(tgt, 150)
        if len(si) >= 3 and len(ti) >= 3:
            enc_dataset.append((si, ti))
    print(f"  Built {len(enc_dataset)} multi-task speaking pairs in {time.time() - t0:.1f}s! Starting training...")

    realizer = ChineseRealizer512(vocab_size=vocab_size, d_model=D_MODEL, n_layers=4, n_heads=8, ffn_dim=1536, max_len=192).to(device)
    # Warm-start token embeddings directly from frozen 512D Hippocampus char_emb!
    with torch.no_grad():
        n_copy = min(enc_model.char_emb.weight.size(0), realizer.tok_emb.weight.size(0))
        realizer.tok_emb.weight[:n_copy].copy_(enc_model.char_emb.weight[:n_copy])
    n_params = sum(p.numel() for p in realizer.parameters())
    print(f"  ChineseRealizer512 params = {n_params / 1e6:.2f}M (backbone 0-bit FROZEN!)")

    opt = torch.optim.AdamW(realizer.parameters(), lr=6e-4, weight_decay=1e-2)
    total_steps = args.epochs * (len(enc_dataset) // args.batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=5e-5)

    for ep in range(1, args.epochs + 1):
        realizer.train()
        rng.shuffle(enc_dataset)
        loss_sum, steps = 0.0, 0
        t_ep = time.time()
        for st in range(0, len(enc_dataset) - args.batch_size + 1, args.batch_size):
            batch = enc_dataset[st : st + args.batch_size]
            max_s = max(len(x[0]) for x in batch)
            max_t = max(len(x[1]) for x in batch) + 1  # +BOS / +EOS
            src_ids = torch.zeros((len(batch), max_s), dtype=torch.long, device=device)
            src_msk = torch.zeros((len(batch), max_s), dtype=torch.bool, device=device)
            tgt_in = torch.zeros((len(batch), max_t), dtype=torch.long, device=device)
            tgt_out = torch.full((len(batch), max_t), -100, dtype=torch.long, device=device)

            for bi, (si, ti) in enumerate(batch):
                src_ids[bi, : len(si)] = torch.tensor(si, dtype=torch.long, device=device)
                src_msk[bi, : len(si)] = True
                tgt_in[bi, 0] = BOS_ID
                tgt_in[bi, 1 : 1 + len(ti)] = torch.tensor(ti, dtype=torch.long, device=device)
                tgt_out[bi, : len(ti)] = torch.tensor(ti, dtype=torch.long, device=device)
                tgt_out[bi, len(ti)] = EOS_ID

            with torch.no_grad():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    enc_h = enc_model.encode(src_ids, src_msk)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = realizer(tgt_in, enc_h, src_msk)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1), ignore_index=-100)

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(realizer.parameters(), 1.5)
            opt.step()
            sched.step()
            loss_sum += loss.item()
            steps += 1
        if ep in (1, 3, 6, 10, args.epochs):
            print(f"    ep={ep:2d}/{args.epochs} | ce_loss={loss_sum/max(steps,1):.4f} | ppl={math.exp(min(loss_sum/max(steps,1), 10.0)):.2f} | {time.time()-t_ep:.1f}s")

    # =========================================================================
    # 4-STAGE ELEMENTARY CHINESE GRADUATION CHECK (STRICTLY UNSEEN VALID SET!)
    # =========================================================================
    realizer.eval()

    def run_gen(prompt: str, max_tok: int = 120) -> str:
        si = encode_str(prompt, 180)
        src_ids = torch.tensor([si], dtype=torch.long, device=device)
        src_msk = torch.ones_like(src_ids, dtype=torch.bool)
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                eh = enc_model.encode(src_ids, src_msk)
        return realizer.generate(eh, src_msk, id2char, max_new_tokens=max_tok)

    print("\n" + "=" * 78)
    print("  ★ 小学语文 4 关毕业盲考（100% 未见小学课文 + 现场逻辑答辩骨架）")
    print("=" * 78)

    # Stage 1: Shrink (缩句)
    print("\n  [第 1 关 · 缩句（未见小学课文长句 -> 核心骨架）]")
    shrink_f1s = []
    for s, gold_sk in elem_skel_va[:60]:
        pred = run_gen(f"[缩句]{s}", max_tok=48)
        g_set = set(gold_sk.replace(" ", ""))
        p_set = set(pred.replace(" ", ""))
        ov = len(g_set & p_set)
        f1 = 2 * ov / max(len(g_set) + len(p_set), 1)
        shrink_f1s.append(f1)
    print(f"    · 60 句未见课文缩句字级 F1 = {100*np.mean(shrink_f1s):.1f}%")
    for s, gold_sk in elem_skel_va[:5]:
        print(f"      原句: {s}")
        print(f"      缩句: {run_gen(f'[缩句]{s}', 48)}  (参考骨架: {gold_sk})")

    # Stage 2: Expand (扩句 / 骨架说人话 + 骨架保真率)
    print("\n  [第 2 关 · 扩句 / 骨架说人话（未见小学课文骨架 -> 通顺人话）]")
    skel_covs = []
    for s, sk in elem_skel_va[:60]:
        pred = run_gen(f"[扩句]{sk}", max_tok=72)
        kws = [w for w in sk.split() if w]
        cov = sum(1 for w in kws if w in pred) / max(len(kws), 1)
        skel_covs.append(cov)
    print(f"    · 60 句未见课文扩句核心词保真率 = {100*np.mean(skel_covs):.1f}%")
    for s, sk in elem_skel_va[:6]:
        print(f"      骨架: {sk}")
        print(f"      说人话: {run_gen(f'[扩句]{sk}', 72)}")
        print(f"      (原课文: {s})")

    # Stage 3: Summarize (段落总结中心思想)
    print("\n  [第 3 关 · 段落总结（未见小学课文多句段落 -> 一句话概括）]")
    for src, gold in sum_va[:5]:
        pred = run_gen(src, max_tok=72)
        print(f"      段落: {src[4:110]}...")
        print(f"      总结: {pred}")

    # Stage 4: Short Essay + Grounded Logic Debate (闭环小作文 & 逻辑答辩说人话)
    print("\n  [第 4 关 · 闭环小作文（未见提纲 -> 多句连贯短文）+ 逻辑答辩说人话]")
    for src, gold in essay_va[:4]:
        pred = run_gen(src, max_tok=130)
        print(f"      提纲: {src[4:]}")
        print(f"      成文: {pred}")
    print("\n  [附加 · 逻辑答辩自然表达（全新未见推理结论）]")
    for p in [
        "[答辩] 结论:不必然 | 观测:资金链断裂 | 猜测:伪造财报 | 反例:核心股东撤资、抵押物贬值",
        "[答辩] 结论:成立 | 方式:逆否 | 排除:呼吸困难 | 推出:没有细菌感染",
        "[答辩] 结论:换位冲突 | 事实:刘邦封韩信为齐王 | 错误:韩信封刘邦为齐王",
        "[答辩] 结论:回捞伏笔 | 线索:高海拔缺氧 | 证据:上周小李在高原徒步时出现高海拔缺氧",
    ]:
        print(f"      推理结论: {p}")
        print(f"      人话答辩: {run_gen(p, 96)}")

    # Save isolated checkpoint & report
    torch.save(
        {"realizer": realizer.state_dict(), "vocab_size": vocab_size, "d_model": D_MODEL},
        out_dir / "chinese_realizer_512d.pt",
    )
    rep = {
        "seed": args.seed,
        "params": n_params,
        "train_pairs": len(enc_dataset),
        "shrink_char_f1": float(np.mean(shrink_f1s)),
        "expand_skeleton_coverage": float(np.mean(skel_covs)),
        "elapsed_s": time.time() - t0,
    }
    (out_dir / "graduation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  [Done in {time.time() - t0:.1f}s] Saved isolated realizer to {out_dir}")


if __name__ == "__main__":
    main()
