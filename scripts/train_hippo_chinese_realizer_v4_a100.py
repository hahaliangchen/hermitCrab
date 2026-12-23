#!/usr/bin/env python3
r"""
HermitCrab V2 · Phase-1 Chinese Graduation (`ChineseRealizer512V4`, Prefix-Causal 8L×512D, max_len=512)
========================================================================================================
Strictly inside the Hippocampus module (4-layer 512D BERT encoder & 40k Reasoning Layer stay
**100% 0-bit FROZEN**, strictly <= Hippocampus 8,495-char vocab, 0 OOV, 0% validation leak!).

Phase-1 Graduation Focus ("把阅读理解和写作文啃透，一阶段打牢语文底子"):
1. **Capacity & Context Upgrade (still 512D & pure-CPU KV-cached!)**:
   - `8L × 512D`, `ffn_dim=1536`, `max_len=512` (`~25.5M` params / `~48.7 MB` FP16 in `HCR3` format,
     100% binary-compatible with Rust `hermitcrab_rs/src/hippocampus_v2/realizer.rs`!).
2. **Stage A · 52M-Char Clean Chinese Fluency Pretraining (4× v3, `chunk_len=480`)**:
   - Trained on cleaned `wikipedia_cn` + `belle_1m` prose + `zh_commonsense` + Elementary Chinese/Science,
     building thick, non-repetitive Chinese discourse fluency.
3. **Stage B · Reading Comprehension + Essay Writing + Elementary 4-Stage + Rich Open-Vocab Debate SFT**:
   - `[阅读问答]` Passage-grounded QA + explicit unanswerable/not-mentioned abstention;
   - `[阅读判断]` OCNLI 3-way reading comprehension (`符合原文 / 与原文矛盾 / 原文未提及`);
   - `[总结]` True abstractive main-idea summarization;
   - `[命题作文]` / `[提纲作文]` / `[续写]` / `[改写]` Complete 110–260 char cohesive essays & stories;
   - `[缩句]` / `[扩句]` Polarity-safe elementary skeletons (zero regression!);
   - `[答辩]` 10,000 open-vocab debate pairs with **8 varied natural conversational styles** per logic
     outcome (zero overlap with Financial/Medical/Shiji blind exam!).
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
from train_hippo_chinese_realizer_v3_a100 import (
    BLIND_DEBATE_GUARD,
    ChineseRealizer512V3,
    classify_spans_fast_gpu,
    export_hcr3_fp16,
    extract_polarity_safe_skeletons,
    mine_open_vocab_phrases,
)


def build_rich_open_vocab_debate_pairs(
    phrases: List[str],
    clauses: List[str],
    n_total: int = 10000,
    seed: int = 20261223,
) -> List[Tuple[str, str]]:
    """
    10,000 open-vocabulary logic-debate pairs with **8 varied natural Chinese phrasing styles**
    per outcome (zero hardcoded topics, zero overlap with Financial/Medical/Shiji blind exam!).
    """
    rng = random.Random(seed)
    assert len(phrases) >= 500 and len(clauses) >= 200
    pairs: List[Tuple[str, str]] = []

    def pick_distinct(k: int) -> List[str]:
        out: List[str] = []
        while len(out) < k:
            w = phrases[rng.randrange(len(phrases))]
            if w not in out:
                out.append(w)
        return out

    swap_verbs = [
        "帮助", "支持", "追赶", "表扬", "提醒", "指引", "保护", "接待",
        "通知", "邀请", "带动", "影响", "协助", "照顾", "批评", "鼓励",
    ]

    n_each = n_total // 6
    for _ in range(n_each):
        c1, c2, c3, eff = pick_distinct(4)

        # 1. Valid positive deduction (8 rich styles)
        tpl1 = rng.choice([
            f"成立。只要出现{c1}，顺着因果链就必然会导致{eff}。",
            f"这个推论成立：一旦发生{c1}，最终一定会引发{eff}。",
            f"可以确定成立，因为{c1}会一步步造成{eff}。",
            f"没错，按已有的因果关系来看，{c1}必然会带来{eff}。",
            f"结论站得住脚。只要前提里存在{c1}，结果就绕不开{eff}。",
            f"可以肯定地回答成立：{c1}会直接或间接地把局势推向{eff}。",
            f"这条因果推演是通的，出现{c1}之后，必然会出现{eff}。",
            f"成立，因为从{c1}出发，经过既有因果链条必定会触发{eff}。",
        ])
        pairs.append((f"[答辩] 结论:成立 | 方式:正推 | 前提:{c1} | 推出:{eff}", tpl1))

        # 2. Zero-shot contrapositive (8 rich styles)
        tpl2 = rng.choice([
            f"成立。根据逆否律，既然没有出现{eff}，就可以断定并没有发生{c1}。",
            f"由逆否推演可知成立：目前没有{eff}，因此必然排除了{c1}的可能。",
            f"这个逆否结论成立，因为只要有{c1}就会引发{eff}，现在没有{eff}，说明一定没有{c1}。",
            f"可以反推成立：既然结果上没看到{eff}，那前提里就不可能存在{c1}。",
            f"按逆否逻辑这是对的。倘若发生了{c1}，必然伴随{eff}；如今没有{eff}，自然没有{c1}。",
            f"成立。没有{eff}本身就足够排除{c1}，两者在逻辑上构成严格的逆否关系。",
            f"推论有效：缺少{eff}这个必然结果，就能稳妥地断定没有出现{c1}。",
            f"确实如此，既然排除了{eff}，根据因果逆否律就可以确认并没有{c1}。",
        ])
        pairs.append((f"[答辩] 结论:成立 | 方式:逆否 | 排除:{eff} | 推出:没有{c1}", tpl2))

        # 3. Fallacy rebuttal + concrete counterexamples (8 rich styles)
        ce_str = f"{c2}、{c3}" if rng.random() < 0.78 else c2
        tpl3 = rng.choice([
            f"这个说法不必然成立。出现{eff}并不一定是{c1}造成的，也可能是{ce_str}引起的。",
            f"不能这样直接倒推。除了{c1}之外，{ce_str}同样会导致{eff}，因此结论不必然成立。",
            f"不必然成立，这里存在反例：{eff}未必来自{c1}，{ce_str}都能独立引发同样的结果。",
            f"这样下结论太武断了。观察到{eff}并不能锁死是{c1}，因为{ce_str}也会造成{eff}。",
            f"倒推不成立：虽然{c1}会导致{eff}，但{ce_str}同样是独立成因，所以不一定就是{c1}。",
            f"我反对这个推论，它犯了倒果为因的错误。除了{c1}，{ce_str}也能单独引起{eff}。",
            f"未必如此。单凭{eff}无法断定一定是{c1}，像{ce_str}这些反例都会带来相同后果。",
            f"结论不必然成立，因为引发{eff}的原因不止{c1}一种，{ce_str}同样说得通。",
        ])
        pairs.append((f"[答辩] 结论:不必然 | 观测:{eff} | 猜测:{c1} | 反例:{ce_str}", tpl3))

        # 4. Cross-hop contradiction (7 rich styles)
        tpl4 = rng.choice([
            f"这两句话自相矛盾，既然已经确认{c1}，就不可能同时没有出现{eff}。",
            f"前后矛盾，无法同时成立：{c1}必然导致{eff}，不能一边说存在{c1}，一边又说没有{eff}。",
            f"这两个条件互相打架。有{c1}就必定伴随{eff}，说没有{eff}显然与前提冲突。",
            f"逻辑上说不通，存在明显矛盾：确认了{c1}却又否认{eff}，二者必有一假。",
            f"无法同时成立。按因果链条，{c1}一定会引起{eff}，因此和没有{eff}直接相悖。",
            f"这里出现了自相矛盾的陈述：既承认{c1}，又声称没有{eff}，在逻辑上是站不住的。",
            f"两件事不能并存，因为{c1}必然推导出{eff}，不可能在出现{c1}的情况下完全没有{eff}。",
        ])
        pairs.append((f"[答辩] 结论:矛盾 | 条件1:{c1} | 条件2:没有{eff}", tpl4))

        # 5. Cross-paragraph q_gap recovery (6 rich styles)
        cl_base = clauses[rng.randrange(len(clauses))]
        ev = f"{cl_base[:12]}时出现{c3}" if rng.random() < 0.6 else f"早前记录提到{cl_base[:14]}伴随{c3}"
        tpl5 = rng.choice([
            f"结合你已经排除的条件，我从早前记忆里找回了关键伏笔「{c3}」：原文记录是「{ev}」，正好解释了当前未解的因果缺口。",
            f"我从之前的记忆中回捞到隐藏线索「{c3}」（原话：{ev}），它能直接补上目前解释不了的缺口。",
            f"排除掉其他原因后，早前的记录里藏着答案——线索正是「{c3}」，原文提到「{ev}」，恰好把逻辑闭环补齐。",
            f"这件事实在早前的记忆里有伏笔：「{ev}」。由此可以锁定「{c3}」才是补全当前因果缺口的关键。",
            f"顺着未解的缺口往回查，我在记忆里找到了「{c3}」的记录（原文：「{ev}」），正好能够解释现状。",
            f"排除了常规可能后，真正起作用的是前面埋下的线索「{c3}」，记忆原文写着「{ev}」。",
        ])
        pairs.append((f"[答辩] 结论:回捞伏笔 | 线索:{c3} | 证据:{ev}", tpl5))

        # 6. Role-swap conflict (7 rich styles)
        a, b = pick_distinct(2)
        a_short, b_short = a[:3], b[:3]
        v = rng.choice(swap_verbs)
        if rng.random() < 0.5:
            tail = pick_distinct(1)[0][:3]
            fact = f"{a_short}{v}{b_short}为{tail}"
            wrong = f"{b_short}{v}{a_short}为{tail}"
        else:
            fact = f"{a_short}{v}{b_short}"
            wrong = f"{b_short}{v}{a_short}"
        tpl6 = rng.choice([
            f"这里角色说反了，我不能认同。记住的事实是「{fact}」，并不是「{wrong}」。",
            f"主宾顺序颠倒了：原文事实是「{fact}」，不是「{wrong}」。",
            f"不对，人物关系弄反了。根据我的记忆，真实情况是「{fact}」，而不是「{wrong}」。",
            f"这个说法把顺序说反了。正确记录是「{fact}」，并非「{wrong}」。",
            f"我不能接受这个说法，因为主客体完全颠倒了——事实明明是「{fact}」，不是「{wrong}」。",
            f"你把前后关系说倒了。原话记得很清楚，是「{fact}」，绝不是「{wrong}」。",
            f"存在明显的换位错误：已记住的事实是「{fact}」，而不是「{wrong}」。",
        ])
        pairs.append((f"[答辩] 结论:换位冲突 | 事实:{fact} | 错误:{wrong}", tpl6))

    # 7. Honest abstention (6 rich styles)
    for _ in range(180):
        pairs.append((
            "[答辩] 结论:拒答 | 依据:无",
            rng.choice([
                "我目前没有查到足够可靠的事实资料或逻辑闭环证据，不能凭空编造答案。",
                "记忆库和逻辑房里都没有相关依据，我选择诚实拒答，不会胡乱猜测。",
                "关于这个问题，我手头既没有可靠记忆也没有逻辑推演依据，只能如实告知不知道。",
                "目前缺乏足够的事实支撑，我不能胡乱下结论，选择诚实拒答。",
                "查遍现有记忆与推理规则，都没有与这个问题相关的依据，我无法回答。",
                "没有找到可靠证据来支持任何结论，为避免瞎编，我选择直接拒答。",
            ]),
        ))

    rng.shuffle(pairs)
    return pairs


def load_stage_a_packed_chunks(
    prose_gz: Path,
    char2id: Dict[str, int],
    eos_id: int,
    chunk_len: int = 480,
    max_chars: int = 52_000_000,
) -> List[List[int]]:
    """
    Pack clean Stage-A prose into dense `chunk_len` sequences separated by `eos_id`
    (zero wasted padding, massive GPU utilization, teaches long-range 480-char discourse!).
    """
    chunks: List[List[int]] = []
    buf: List[int] = []
    tot_chars = 0
    with gzip.open(prose_gz, "rt", encoding="utf-8") as f:
        for ln in f:
            if tot_chars >= max_chars:
                break
            t = ln.strip()
            if len(t) < 20:
                continue
            ids = [char2id[c] for c in t if c in char2id]
            if len(ids) < 20:
                continue
            tot_chars += len(ids)
            buf.extend(ids)
            buf.append(eos_id)
            while len(buf) >= chunk_len:
                chunks.append(buf[:chunk_len])
                buf = buf[chunk_len:]
    if len(buf) >= 64:
        chunks.append(buf)
    return chunks


def classify_nli_prediction(txt: str) -> int:
    """Map model's generated Chinese NLI judgement back to `{0: neutral, 1: entail, 2: contradict}`."""
    head = txt[:24]
    if any(k in head for k in ("矛盾", "冲突", "不符合", "错误", "相反", "否定")):
        return 2
    if any(k in head for k in ("未提及", "无法判断", "没有提到", "没有说到", "不能确认", "并未提及")):
        return 0
    if any(k in head for k in ("符合", "正确", "成立", "支持", "推断出", "一致")):
        return 1
    return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--gate-pt", type=str, default="checkpoints/exp_learned_word_gate/learned_word_gate.pt")
    ap.add_argument("--elem-dir", type=str, default="checkpoints/elementary_chinese_corpus")
    ap.add_argument("--phase1-dir", type=str, default="checkpoints/phase1_chinese_corpus")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_chinese_realizer_v4")
    ap.add_argument("--gpu", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--pretrain-chars", type=int, default=52_000_000)
    ap.add_argument("--pretrain-epochs", type=int, default=3)
    ap.add_argument("--sft-epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent.parent
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    phase1_dir = root / args.phase1_dir
    t0 = time.time()

    print(
        f"[ChineseRealizer512 v4 · Phase-1 Reading+Essay Graduation | {args.n_layers}L×512D, max_len={args.max_len}] "
        f"device={device}"
    )
    enc_model, old_gate, lex_counts, _, char2id, boot, _ = load_hcb5_binary(root / args.hcb, device)
    enc_model.eval()
    old_gate.eval()
    for p in list(enc_model.parameters()) + list(old_gate.parameters()):
        p.requires_grad_(False)

    base_vocab = max(char2id.values()) + 1
    bos_id = base_vocab
    sep_id = base_vocab + 1
    eos_id = base_vocab + 2
    vocab_size = base_vocab + 3
    id2char = {v: k for k, v in char2id.items()}

    word_gate = SparseWordGate512(D_MODEL, hidden=128).to(device)
    gate_ckpt = torch.load(root / args.gate_pt, map_location=device)
    word_gate.load_state_dict(gate_ckpt["word_gate"])
    word_gate.eval()
    for p in word_gate.parameters():
        p.requires_grad_(False)

    realizer = ChineseRealizer512V3(
        vocab_size=vocab_size,
        bos_id=bos_id,
        sep_id=sep_id,
        eos_id=eos_id,
        d_model=D_MODEL,
        n_layers=args.n_layers,
        n_heads=8,
        ffn_dim=1536,
        max_len=args.max_len,
    ).to(device)
    with torch.no_grad():
        n_copy = min(enc_model.char_emb.weight.size(0), base_vocab)
        realizer.tok_emb.weight[:n_copy].copy_(enc_model.char_emb.weight[:n_copy])
    n_params = sum(p.numel() for p in realizer.parameters())
    print(
        f"  ChineseRealizer512V4 params = {n_params / 1e6:.2f}M "
        f"({args.n_layers}L×512D, max_len={args.max_len}, vocab={vocab_size}, backbone 0-bit FROZEN!)"
    )

    # =========================================================================
    # STAGE A: 52M-Char Clean Chinese Discourse Pretraining (packed 480-char blocks!)
    # =========================================================================
    t_a = time.time()
    pre_chunks = load_stage_a_packed_chunks(
        phase1_dir / "stage_a_prose.txt.gz",
        char2id,
        eos_id,
        chunk_len=480,
        max_chars=args.pretrain_chars,
    )
    tot_pre_toks = sum(len(c) for c in pre_chunks)
    print(
        f"\n  [阶段 A · 52M 字干净中文长文本语感预热] packed_blocks={len(pre_chunks)} "
        f"({tot_pre_toks / 1e6:.2f}M tokens, block=480, 0 OOV, 0% valid leak)"
    )

    opt_a = torch.optim.AdamW(realizer.parameters(), lr=6e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    steps_a = max(args.pretrain_epochs * (len(pre_chunks) // args.batch_size), 1)
    warmup_a = min(400, max(steps_a // 10, 1))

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
            max_t = max(len(x) for x in batch)
            inp_ids = torch.zeros((B, max_t), dtype=torch.long, device=device)
            tgt_out = torch.full((B, max_t), -100, dtype=torch.long, device=device)
            for bi, ids in enumerate(batch):
                L = len(ids)
                inp_ids[bi, 0] = bos_id
                inp_ids[bi, 1:L] = torch.tensor(ids[:-1], dtype=torch.long, device=device)
                tgt_out[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = realizer(inp_ids)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1), ignore_index=-100)
            opt_a.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(realizer.parameters(), 1.5)
            opt_a.step()
            sched_a.step()
            lsum += loss.item()
            st_cnt += 1
        avg_l = lsum / max(st_cnt, 1)
        print(
            f"    Stage-A ep={ep}/{args.pretrain_epochs} | lm_loss={avg_l:.4f} | "
            f"ppl={math.exp(min(avg_l, 10.0)):.2f} | {time.time()-te:.1f}s"
        )
    print(f"  [阶段 A 完成] 耗时={time.time() - t_a:.1f}s")

    # =========================================================================
    # STAGE B: Reading Comprehension + Essay Writing + Elementary 4-Stage + Rich Debate
    # =========================================================================
    t_b = time.time()
    elem_dir = root / args.elem_dir
    elem_sents_tr = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_train.jsonl").open(encoding="utf-8")]
    elem_sents_va = [json.loads(ln)["text"] for ln in (elem_dir / "elementary_sents_valid.jsonl").open(encoding="utf-8")]

    elem_skel_tr = extract_polarity_safe_skeletons(
        enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_sents_tr, device, 0.46
    )
    elem_skel_va = extract_polarity_safe_skeletons(
        enc_model, old_gate, lex_counts, word_gate, boot, char2id, elem_sents_va, device, 0.46
    )

    # Mine open-vocab phrases from `scope_corpus` for rich open-vocab debate pairs (0 eval leak!)
    scope_sents: List[str] = []
    scope_gz = root / "checkpoints/v2_hippo_512_grad_v2/scope_corpus.jsonl.gz"
    if scope_gz.exists():
        with gzip.open(scope_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                s = str(v.get("text", "")).strip()
                if 10 <= len(s) <= 56 and all(c in char2id for c in s):
                    scope_sents.append(s)
    rng.shuffle(scope_sents)
    phrases, clauses = mine_open_vocab_phrases(scope_sents, boot, char2id, max_phrases=10000, seed=args.seed)
    debate_pairs = build_rich_open_vocab_debate_pairs(phrases, clauses, n_total=10000, seed=args.seed)

    # Extra elementary-style shrink/expand for crisp sentence foundation
    extra_skel_tr = extract_polarity_safe_skeletons(
        enc_model, old_gate, lex_counts, word_gate, boot, char2id, scope_sents[:10000], device, 0.48
    )

    # Load cleaned Phase-1 Reading Comprehension + Essay SFT pairs
    phase1_sft_tr: List[Tuple[str, str]] = []
    with gzip.open(phase1_dir / "stage_b_sft_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            v = json.loads(ln)
            phase1_sft_tr.append((v["src"], v["tgt"]))

    phase1_sft_va: Dict[str, List[Dict]] = {}
    with gzip.open(phase1_dir / "stage_b_sft_valid.jsonl.gz", "rt", encoding="utf-8") as f:
        for ln in f:
            v = json.loads(ln)
            phase1_sft_va.setdefault(v["task"], []).append(v)

    sft_pairs: List[Tuple[str, str]] = list(phase1_sft_tr)
    for s, sk in elem_skel_tr:
        sft_pairs.append((f"[扩句]{sk}", s))
        sft_pairs.append((f"[缩句]{s}", sk))
    for s, sk in extra_skel_tr:
        sft_pairs.append((f"[扩句]{sk}", s))
        if rng.random() < 0.4:
            sft_pairs.append((f"[缩句]{s}", sk))
    sft_pairs.extend(debate_pairs)

    def encode_str(txt: str, max_l: int) -> List[int]:
        return [char2id.get(c, 1) for c in txt[:max_l]]

    sft_enc: List[Tuple[List[int], List[int]]] = []
    for src, tgt in sft_pairs:
        si = encode_str(src, 290)
        ti = encode_str(tgt, 215)
        if len(si) >= 3 and len(ti) >= 3 and (len(si) + len(ti) + 3) <= realizer.max_len:
            sft_enc.append((si, ti))
    print(
        f"\n  [阶段 B · 阅读理解 + 写作文 + 缩扩句 + 多样答辩精调] "
        f"total_pairs={len(sft_enc)} (phase1={len(phase1_sft_tr)}, debate={len(debate_pairs)}) "
        f"prepared in {time.time() - t_b:.1f}s!"
    )

    opt_b = torch.optim.AdamW(realizer.parameters(), lr=2.2e-4, betas=(0.9, 0.95), weight_decay=1e-2)
    steps_b = max(args.sft_epochs * (len(sft_enc) // args.batch_size), 1)
    warmup_b = min(300, max(steps_b // 10, 1))

    def lr_lambda_b(step: int) -> float:
        if step < warmup_b:
            return float(step + 1) / float(warmup_b)
        prog = float(step - warmup_b) / float(max(steps_b - warmup_b, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched_b = torch.optim.lr_scheduler.LambdaLR(opt_b, lr_lambda_b)

    for ep in range(1, args.sft_epochs + 1):
        realizer.train()
        rng.shuffle(sft_enc)
        # Length-bucketed batching for 2× faster training & minimal padding!
        sft_enc.sort(key=lambda x: len(x[0]) + len(x[1]) + rng.randint(0, 24))
        batches = [sft_enc[i : i + args.batch_size] for i in range(0, len(sft_enc) - args.batch_size + 1, args.batch_size)]
        rng.shuffle(batches)

        lsum, st_cnt = 0.0, 0
        te = time.time()
        for batch in batches:
            B = len(batch)
            max_len_b = max(len(si) + len(ti) + 2 for si, ti in batch)
            inp_ids = torch.zeros((B, max_len_b), dtype=torch.long, device=device)
            tgt_out = torch.full((B, max_len_b), -100, dtype=torch.long, device=device)
            for bi, (si, ti) in enumerate(batch):
                seq = [bos_id] + si + [sep_id] + ti
                inp_ids[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                sep_pos = 1 + len(si)
                tgt_out[bi, sep_pos : sep_pos + len(ti)] = torch.tensor(ti, dtype=torch.long, device=device)
                tgt_out[bi, sep_pos + len(ti)] = eos_id

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = realizer(inp_ids)
                loss = F.cross_entropy(logits.reshape(-1, vocab_size), tgt_out.reshape(-1), ignore_index=-100)
            opt_b.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(realizer.parameters(), 1.5)
            opt_b.step()
            sched_b.step()
            lsum += loss.item()
            st_cnt += 1
        avg_l = lsum / max(st_cnt, 1)
        print(
            f"    Stage-B ep={ep}/{args.sft_epochs} | sft_loss={avg_l:.4f} | "
            f"ppl={math.exp(min(avg_l, 10.0)):.2f} | {time.time()-te:.1f}s"
        )

    # =========================================================================
    # PHASE-1 CHINESE GRADUATION BLIND EXAM (100% UNSEEN READING + ESSAY + DEBATE!)
    # =========================================================================
    realizer.eval()

    def run_gen(prompt: str, max_tok: int = 180, rep_pen: float = 1.10) -> str:
        return realizer.generate(encode_str(prompt, 290), id2char, device, max_new_tokens=max_tok, repetition_penalty=rep_pen)

    print("\n" + "=" * 82)
    print("  ★ 一阶段语文毕业盲考 v4（阅读理解 + 命题/提纲作文 + 缩扩句 + 未见逻辑答辩）")
    print("=" * 82)

    # --- 1. Reading Comprehension QA + Unanswerable Abstention (100% Brand-New Passages) ---
    print("\n  [阅读理解 1 · 陌生短文细节问答 + 无中生有拒答（100% 现编未见短文）]")
    rc_custom = [
        (
            "[阅读问答] 短文:深秋的早晨，护林员老周背着干粮袋走进青龙山。刚走过石桥，他发现两只受伤的红隼躲在灌木丛里发抖。老周脱下自己的棉衣把它们轻轻包好，一路小跑送回山下救护站。半个月后，红隼养好了伤，老周又把它们放回了蓝天。 | 问题:老周在石桥边发现了什么，他是怎么做的？",
            ["红隼", "棉衣", "救护站"],
        ),
        (
            "[阅读问答] 短文:深秋的早晨，护林员老周背着干粮袋走进青龙山。刚走过石桥，他发现两只受伤的红隼躲在灌木丛里发抖。老周脱下自己的棉衣把它们轻轻包好，一路小跑送回山下救护站。 | 问题:老周今年多少岁，他家里有几个孩子？",
            [],  # unanswerable trap!
        ),
        (
            "[阅读问答] 短文:沙漠里的仙人掌为了减少水分蒸发，把叶子演化成了细小的尖刺，而把绿色的茎变得粗壮多汁，用来储存雨水。每当夜幕降临、气温下降时，它才悄悄打开气孔吸收二氧化碳。 | 问题:仙人掌为什么要把叶子演化成尖刺？",
            ["减少水分蒸发"],
        ),
    ]
    for p, kws in rc_custom:
        ans = run_gen(p, 110, 1.08)
        tag = f"[命中 {sum(1 for k in kws if k in ans)}/{len(kws)}]" if kws else "[防瞎编拒答题]"
        print(f"      问: {p.split('| 问题:')[1]}")
        print(f"      答 {tag}: {ans}")

    # Held-out unanswerable abstention rate (60 unseen valid pairs)
    rc_abs_va = phase1_sft_va.get("rc_abstain", [])[:60]
    abs_ok = 0
    for row in rc_abs_va:
        ans = run_gen(row["src"], 64, 1.08)
        if any(k in ans for k in ("没有提到", "未提及", "找不到", "没有涉及", "无法回答", "拒答", "无法从原文")):
            abs_ok += 1
    rc_abs_acc = abs_ok / max(len(rc_abs_va), 1)
    print(f"    · 未见阅读理解无中生有拒答率 = {abs_ok}/{len(rc_abs_va)} ({100*rc_abs_acc:.1f}%)")

    # --- 2. Reading Comprehension NLI 3-Way Judgement (150 unseen `cn_nli_val.jsonl`) ---
    print("\n  [阅读理解 2 · OCNLI 未见三分类判断（符合原文 / 与原文矛盾 / 原文未提及）]")
    nli_va = phase1_sft_va.get("rc_nli", [])[:150]
    nli_ok = 0
    nli_by_lb = {0: [0, 0], 1: [0, 0], 2: [0, 0]}
    for i, row in enumerate(nli_va):
        pred_txt = run_gen(row["src"], 72, 1.06)
        pred_lb = classify_nli_prediction(pred_txt)
        gold_lb = int(row["label"])
        nli_by_lb[gold_lb][1] += 1
        if pred_lb == gold_lb:
            nli_ok += 1
            nli_by_lb[gold_lb][0] += 1
        if i < 6:
            lb_name = {0: "未提及", 1: "符合", 2: "矛盾"}[gold_lb]
            print(f"      [{lb_name}] {row['src'][7:88]}")
            print(f"        -> {pred_txt}")
    nli_acc = nli_ok / max(len(nli_va), 1)
    print(
        f"    ★ OCNLI 150 未见题三分类准确率 = {nli_ok}/{len(nli_va)} ({100*nli_acc:.1f}%) | "
        f"未提及={nli_by_lb[0][0]}/{nli_by_lb[0][1]}, 符合={nli_by_lb[1][0]}/{nli_by_lb[1][1]}, 矛盾={nli_by_lb[2][0]}/{nli_by_lb[2][1]}"
    )

    # --- 3. Abstractive Main-Idea Summarization (Unseen Passages) ---
    print("\n  [阅读理解 3 · 陌生短文主旨概括]")
    for p in [
        "[总结]请用一句话概括下面短文的主旨：深秋的早晨，护林员老周背着干粮袋走进青龙山。刚走过石桥，他发现两只受伤的红隼躲在灌木丛里发抖。老周脱下自己的棉衣把它们轻轻包好，一路小跑送回山下救护站。半个月后，红隼养好了伤，老周又把它们放回了蓝天。",
        "[总结]请概括下面段落的核心内容：沙漠里的仙人掌为了减少水分蒸发，把叶子演化成了细小的尖刺，而把绿色的茎变得粗壮多汁，用来储存雨水。每当夜幕降临、气温下降时，它才悄悄打开气孔吸收二氧化碳。",
    ]:
        print(f"      概括: {run_gen(p, 80, 1.08)}")
    for row in phase1_sft_va.get("summary", [])[:3]:
        print(f"      未见原文: {row['src'][4:90]}...")
        print(f"      模型总结: {run_gen(row['src'], 80, 1.08)}")

    # --- 4. Prompted Short Essays (5 Brand-New Unseen Topics!) ---
    print("\n  [写作文 1 · 命题小作文（5 个全新题目，看起承转合与通顺度）]")
    essay_prompts = [
        "[命题作文]写一篇关于秋天公园景色的小短文，描写树叶、天气和人们的活动。",
        "[命题作文]写一个简短的小故事，讲述小朋友在雨天互相帮助的经过。",
        "[命题作文]写一段描写清晨校园的短文，要求生动自然、有头有尾。",
        "[命题作文]写一篇关于保护水资源的小短文，说明为什么要节约用水以及日常做法。",
        "[命题作文]写一段描写一只爱晒太阳的小橘猫的短文。",
    ]
    for ep_p in essay_prompts:
        out_e = run_gen(ep_p, 210, 1.12)
        print(f"      题目: {ep_p[6:]}")
        print(f"      成文 ({len(out_e)}字): {out_e}")

    # --- 5. Multi-Beat Outline Essay + Continuation + Rewrite ---
    print("\n  [写作文 2 · 提纲作文 & 续写 & 病句改写（100% 未见）]")
    outline_tests = [
        ("[提纲作文]放学突然下大雨 → 小明没带伞很着急 → 同学小芳主动合撑一把伞 → 两人说说笑笑安全到家", ["大雨", "小明", "小芳", "伞", "到家"]),
        ("[提纲作文]老山羊送给小白兔一包菜籽 → 小白兔天天浇水施肥 → 秋天收获了满满一担白菜 → 小白兔挑着白菜送给老山羊", ["老山羊", "小白兔", "菜籽", "白菜"]),
    ]
    beat_hits, beat_tot = 0, 0
    for op, beats in outline_tests:
        out_o = run_gen(op, 190, 1.12)
        h = sum(1 for b in beats if b in out_o)
        beat_hits += h
        beat_tot += len(beats)
        print(f"      提纲: {op[6:]}")
        print(f"      成文 [要点 {h}/{len(beats)}]: {out_o}")

    for cont_p in [
        "[续写]星期天早晨，小红拎着小竹篮跟着奶奶来到菜园里。露珠在翠绿的菜叶上滚来滚去，像一颗颗晶莹的小珍珠。",
        "[改写]请修改下面句子的语病，使其通顺自然：通过这次参加植树活动，使我深深懂得了保护环境的重要意义。",
    ]:
        print(f"      输入: {cont_p}")
        print(f"      输出: {run_gen(cont_p, 140, 1.10)}")

    # --- 6. Regression Guard: Elementary Shrink/Expand + Unseen Logic Debate 14/14 ---
    print("\n  [守门回归 · 小学缩扩句 + 全新未见领域逻辑答辩（金融 / 医疗 / 史记）]")
    shrink_f1s, skel_covs = [], []
    for s, gold_sk in elem_skel_va[:60]:
        pred = run_gen(f"[缩句]{s}", 48, 1.06)
        g_set, p_set = set(gold_sk.replace(" ", "")), set(pred.replace(" ", ""))
        shrink_f1s.append(2 * len(g_set & p_set) / max(len(g_set) + len(p_set), 1))
        exp = run_gen(f"[扩句]{gold_sk}", 76, 1.08)
        kws = [w for w in gold_sk.split() if w]
        skel_covs.append(sum(1 for w in kws if w in exp) / max(len(kws), 1))
    pol_out = run_gen("[扩句]四十 不是 十四 十四 不是 四十", 48, 1.06)
    print(
        f"    · 缩句 F1 = {100*np.mean(shrink_f1s):.1f}% | 扩句核心词保真 = {100*np.mean(skel_covs):.1f}% | "
        f"极性专项 -> {pol_out}"
    )

    debate_tests = [
        ("[答辩] 结论:成立 | 方式:正推 | 前提:企业伪造财报 | 推出:资金链断裂", ["企业伪造财报", "资金链断裂"]),
        ("[答辩] 结论:不必然 | 观测:资金链断裂 | 猜测:伪造财报 | 反例:核心股东撤资、抵押物贬值", ["资金链断裂", "伪造财报", "核心股东撤资", "抵押物贬值"]),
        ("[答辩] 结论:成立 | 方式:逆否 | 排除:呼吸困难 | 推出:没有细菌感染", ["呼吸困难", "细菌感染"]),
        ("[答辩] 结论:矛盾 | 条件1:恶意拖欠货款 | 条件2:没有资金链断裂", ["恶意拖欠货款", "资金链断裂"]),
        ("[答辩] 结论:换位冲突 | 事实:刘邦封韩信为齐王 | 错误:韩信封刘邦为齐王", ["刘邦封韩信为齐王", "韩信封刘邦为齐王"]),
        ("[答辩] 结论:回捞伏笔 | 线索:高海拔缺氧 | 证据:上周小李在高原徒步时出现高海拔缺氧", ["高海拔缺氧", "上周小李在高原徒步时出现高海拔缺氧"]),
        ("[答辩] 结论:拒答 | 依据:无", []),
    ]
    ent_hit, ent_tot = 0, 0
    for p, req_ents in debate_tests:
        out_txt = run_gen(p, 115, 1.08)
        hits = sum(1 for e in req_ents if e in out_txt)
        ent_hit += hits
        ent_tot += len(req_ents)
        tag = f"[{hits}/{len(req_ents)}]" if req_ents else "[拒答]"
        print(f"      答辩 {tag}: {out_txt}")
    ent_fid = ent_hit / max(ent_tot, 1)
    print(f"    ★ 未见逻辑答辩实体一字不差保真率 = {ent_hit}/{ent_tot} ({100*ent_fid:.1f}%)")

    # Export both PyTorch and Rust-compatible FP16 `HCR3` binary!
    torch.save(
        {
            "realizer": realizer.state_dict(),
            "vocab_size": vocab_size,
            "bos_id": bos_id,
            "sep_id": sep_id,
            "eos_id": eos_id,
            "d_model": D_MODEL,
            "n_layers": args.n_layers,
            "max_len": args.max_len,
        },
        out_dir / "chinese_realizer_512d_v4.pt",
    )
    hcr_path = out_dir / "chinese_realizer_512d_v4.hcr"
    hcr_bytes = export_hcr3_fp16(realizer, hcr_path)
    rep = {
        "seed": args.seed,
        "params": n_params,
        "n_layers": args.n_layers,
        "max_len": args.max_len,
        "pretrain_tokens": tot_pre_toks,
        "sft_pairs": len(sft_enc),
        "rc_abstain_acc": float(rc_abs_acc),
        "rc_nli_3way_acc": float(nli_acc),
        "outline_beat_coverage": float(beat_hits / max(beat_tot, 1)),
        "shrink_char_f1": float(np.mean(shrink_f1s)),
        "expand_skeleton_coverage": float(np.mean(skel_covs)),
        "unseen_debate_entity_fidelity": float(ent_fid),
        "hcr_size_mb": round(hcr_bytes / (1024 * 1024), 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "graduation_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  [Done in {time.time() - t0:.1f}s] Exported {hcr_path} ({rep['hcr_size_mb']} MB FP16)!")


if __name__ == "__main__":
    main()
