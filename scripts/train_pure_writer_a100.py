#!/usr/bin/env python3
"""
HermitCrab V2 · Isolated Pure-Writing Organ Trainer (Configurable Architecture A/B!)
=====================================================================================
Tests whether `8L×512D` (`25.59M` params, `51.2 MB` FP16) capacity itself is sufficient
for fluent, coherent, grounded Chinese short essays & summaries once **completely decoupled**
from `rc_hard_abstain` (`找不到依据`), `rc_qa`, and Baike bullet noise!

Reusable for apples-to-apples A/B capacity comparison:
  - A group (now):  `--n-layers 8  --d-model 512  --n-heads 8  --ffn-dim 1536` (`25.6M`)
  - B group (later):`--n-layers 12 --d-model 768  --n-heads 12 --ffn-dim 2304` (`77.7M`)
  - C group (later):`--n-layers 8  --d-model 1024 --n-heads 16 --ffn-dim 3072` (`93.1M`)

Exports standard `HCR3` FP16 binary using the exact `HCB5` character vocabulary, plugging
straight into `HermitCrabV2::load_writing_realizer_hcr3` (`0-bit` frozen, ZERO interference!).
"""

import argparse
import gzip
import json
import math
import random
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import struct

from train_hippo_chinese_realizer_v3_a100 import ChineseRealizer512V3, export_hcr3_fp16
from train_hippo_chinese_realizer_v45_a100 import generate_no_repeat


def load_hcb5_char2id(hcb_path: Path) -> Dict[str, int]:
    """Read exact `char2id` from `HCB5 v1` without loading float tensors or external imports."""
    with hcb_path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"HCB5", f"Invalid HCB5 magic: {magic}"
        (ver,) = struct.unpack("<I", f.read(4))
        assert ver == 1
        dm, nl, nh, fd, mrd, sd, seed = struct.unpack("<QQQQQQQ", f.read(56))
        (n_chars,) = struct.unpack("<Q", f.read(8))
        char2id: Dict[str, int] = {}
        stride = dm * 4
        for i in range(n_chars):
            (code,) = struct.unpack("<I", f.read(4))
            char2id[chr(code)] = i + 2
            f.seek(stride, 1)
    return char2id

SENT_SPLIT_RE = re.compile(r"(?<=[。！？；])")
BAD_SUBSTRINGS = (
    "```", "def ", "class ", "import ", "http", "www.", "###", "**", "$$", "\\frac",
    "SELECT ", "printf", "ArrayList", "LinkedList", "服用剂量", "不良反应", "禁忌症",
    "适应症", "处方药", "医学咨询", "钉钉", "飞书", "API", "JSON", "Python", "Java",
    "HTML", "CSS", "SQL", "Git", "Docker", "Linux",
    "人工智能", "神经网络", "机器学习", "深度学习", "大模型", "提示词", "数据集",
    "算法", "架构", "优化方案", "接口", "模块", "部署", "代码", "程序", "框架",
    "服务器", "区块链", "元宇宙", "赋能", "抓手", "闭环运营", "ROI", "KPI",
)


def is_clean_prose(txt: str, char2id: Dict[str, int], min_len: int = 65, max_len: int = 340) -> bool:
    if not (min_len <= len(txt) <= max_len):
        return False
    if txt[0] in "-*•#0123456789(>【[":
        return False
    if any(b in txt for b in BAD_SUBSTRINGS):
        return False
    han = sum(1 for c in txt if "\u4e00" <= c <= "\u9fff")
    if han / len(txt) < 0.76:
        return False
    oov = sum(1 for c in txt if c not in char2id)
    if oov > 2:
        return False
    return True


def clean_text(raw: str) -> str:
    s = re.sub(r"\s+", " ", raw.strip())
    s = s.replace("“ ", "“").replace(" ”", "”")
    return s.strip()


def split_sents(txt: str) -> List[str]:
    return [s.strip() for s in SENT_SPLIT_RE.split(txt) if len(s.strip()) >= 8]


def extract_topic_from_sent(sent: str) -> str:
    head = re.split(r"[，。；：、！？（）()]", sent)[0].strip()
    if 2 <= len(head) <= 10:
        return head
    return head[:8].strip()


def extract_clause_outline(sents: List[str], max_pts: int = 4) -> List[str]:
    """Faithful clause-level beats pulled strictly from the target's own sentences (1-to-1 grounded)."""
    pts: List[str] = []
    for s in sents[:max_pts]:
        # Strip terminal punct; keep concise core clause
        c = s.strip().rstrip("。！？；")
        if len(c) > 22:
            parts = [p.strip() for p in re.split(r"[，、：]", c) if len(p.strip()) >= 5]
            c = parts[0] if parts else c[:20]
        if 5 <= len(c) <= 24:
            pts.append(c)
    return pts


def encode_chars(txt: str, char2id: Dict[str, int]) -> List[int]:
    return [char2id.get(c, 1) for c in txt]


def build_pure_writing_data(
    root: Path,
    char2id: Dict[str, int],
    max_stage_a: int = 90000,
    seed: int = 20261225,
) -> Tuple[List[str], List[Tuple[str, str]], List[Tuple[str, str]], Dict]:
    rng = random.Random(seed)
    stage_a_set: Set[str] = set()
    stage_a: List[str] = []
    src_counts: Dict[str, int] = {}

    def add_prose(raw: str, tag: str) -> None:
        s = clean_text(raw)
        if s in stage_a_set:
            return
        if not is_clean_prose(s, char2id, min_len=65, max_len=340):
            return
        if len(split_sents(s)) < 2:
            return
        stage_a_set.add(s)
        stage_a.append(s)
        src_counts[tag] = src_counts.get(tag, 0) + 1

    # 1. Elementary Chinese textbooks (highest purity narrative/expository seed — upweight in Stage B)
    elem_paras: List[str] = []
    ep = root / "checkpoints/elementary_chinese_corpus/elementary_paras_train.jsonl"
    if ep.exists():
        with ep.open("r", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                txt = clean_text(str(r.get("text", "") or r.get("para", "")))
                if is_clean_prose(txt, char2id, min_len=45, max_len=340) and len(split_sents(txt)) >= 2:
                    elem_paras.append(txt)
                    add_prose(txt, "elementary_yw")

    # 2. Clean WikiHow ZH & COIG-CQIA prose (fluent modern exposition & reasoning)
    for fn, key, tag in [
        (root / "data/chinese_open/commonsense/wikihow_en_zh.jsonl", "zh", "wikihow_zh"),
        (root / "data/chinese_open/massive_scale/coig_cqia.jsonl", "response", "coig_cqia"),
    ]:
        if fn.exists():
            with fn.open("r", encoding="utf-8") as f:
                for ln in f:
                    try:
                        r = json.loads(ln)
                    except Exception:
                        continue
                    txt = str(r.get(key, ""))
                    for para in txt.split("\n"):
                        para = para.strip()
                        if len(para) >= 65:
                            add_prose(para, tag)

    # 3. Clean paragraphs from Stage A native Chinese prose cache on 201 (41.5M chars, strictly filtered!)
    sa_gz = root / "checkpoints/phase1_native_chinese_corpus/stage_a_prose.txt.gz"
    if sa_gz.exists():
        with gzip.open(sa_gz, "rt", encoding="utf-8", errors="replace") as f:
            for ln in f:
                add_prose(ln, "stage_a_native")

    rng.shuffle(stage_a)
    if len(stage_a) > max_stage_a:
        stage_a = stage_a[:max_stage_a]

    # Stage B: Pure writing tasks ONLY (`outline_essay`, `continuation`, strict-ratio `summary`).
    # ZERO `rc_hard_abstain`, ZERO `rc_qa`!
    sft_rows: List[Tuple[str, str]] = []
    task_counts: Dict[str, int] = {}

    def push_sft(task: str, src: str, tgt: str) -> None:
        sft_rows.append((src, tgt))
        task_counts[task] = task_counts.get(task, 0) + 1

    # 3a. Faithful 1-to-1 `[提纲成文]`, `[续写]`, `[总结]` derived from clean Stage A + elementary prose!
    essay_pool = elem_paras * 4 + stage_a[:80000]
    for para in essay_pool:
        sents = split_sents(para)
        if len(sents) >= 3:
            topic = extract_topic_from_sent(sents[0])
            pts = extract_clause_outline(sents, max_pts=4)
            if len(topic) >= 2 and len(pts) >= 3:
                push_sft(
                    "outline_essay_clean",
                    f"[提纲成文] 主题:{topic} | 提纲:{' → '.join(pts)}",
                    para,
                )
        if len(sents) >= 2 and rng.random() < 0.30:
            cut = len(sents) // 2
            head = "".join(sents[:cut])
            tail = "".join(sents[cut:])
            if len(head) >= 18 and len(tail) >= 20:
                push_sft("continuation_clean", f"[续写]{head}", tail)
        if len(sents) >= 3 and rng.random() < 0.30:
            cand = sents[0]
            if len(cand) < 18:
                cand = f"{sents[0]}{sents[-1]}"
            ratio = len(cand) / max(1, len(para))
            if 0.22 <= ratio <= 0.65 and 18 <= len(cand) <= 95:
                push_sft(
                    "summary_clean",
                    f"[总结]基于给定的文本，生成一个短文本摘要。\n{para}",
                    cand,
                )

    # 3b. Reuse ONLY clean `outline_essay` / `continuation` / strict-ratio `summary` from v4.10
    #     (STRICTLY dropping all `rc_qa` and `rc_hard_abstain`!)
    v410_gz = root / "checkpoints/phase1_native_chinese_corpus_v410/stage_b_sft_train.jsonl.gz"
    if v410_gz.exists():
        with gzip.open(v410_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                r = json.loads(ln)
                t = r.get("task", "")
                if t not in ("outline_essay", "continuation", "summary"):
                    continue
                src, tgt = r.get("src", ""), r.get("tgt", "")
                if any(b in tgt for b in BAD_SUBSTRINGS) or any(b in src for b in BAD_SUBSTRINGS):
                    continue
                if t == "summary":
                    body = src.split("\n", 1)[-1]
                    ratio = len(tgt) / max(1, len(body))
                    if not (0.20 <= ratio <= 0.68):
                        continue
                if rng.random() < (0.80 if t == "outline_essay" else 0.40):
                    push_sft(f"v410_{t}", src, tgt)

    rng.shuffle(sft_rows)
    n_val = min(1200, max(300, len(sft_rows) // 60))
    val_rows = sft_rows[:n_val]
    train_rows = sft_rows[n_val:]

    # Cap Stage B train so both arms run on the exact same balanced pure-writing pool
    if len(train_rows) > 100000:
        train_rows = train_rows[:100000]

    stats = {
        "stage_a_total": len(stage_a),
        "stage_a_sources_raw": src_counts,
        "stage_b_train": len(train_rows),
        "stage_b_val": len(val_rows),
        "stage_b_tasks_raw": task_counts,
        "rc_hard_abstain_rows": 0,
        "rc_qa_rows": 0,
    }
    return stage_a, train_rows, val_rows, stats


def batch_stage_a(
    seqs: List[List[int]],
    max_len: int,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
):
    idxs = list(range(len(seqs)))
    rng.shuffle(idxs)
    for i in range(0, len(idxs), batch_size):
        chunk = [seqs[j][:max_len] for j in idxs[i : i + batch_size]]
        L = max(len(c) for c in chunk)
        inp = torch.zeros((len(chunk), L - 1), dtype=torch.long)
        tgt = torch.full((len(chunk), L - 1), -100, dtype=torch.long)
        for r, c in enumerate(chunk):
            inp[r, : len(c) - 1] = torch.tensor(c[:-1], dtype=torch.long)
            tgt[r, : len(c) - 1] = torch.tensor(c[1:], dtype=torch.long)
        yield inp.to(device, non_blocking=True), tgt.to(device, non_blocking=True)


def batch_sft(
    pairs: List[Tuple[List[int], List[int]]],
    bos_id: int,
    sep_id: int,
    eos_id: int,
    max_len: int,
    batch_size: int,
    device: torch.device,
    shuffle: bool,
    rng: random.Random,
):
    idxs = list(range(len(pairs)))
    if shuffle:
        rng.shuffle(idxs)
    for i in range(0, len(idxs), batch_size):
        built = []
        for j in idxs[i : i + batch_size]:
            src, tgt = pairs[j]
            tgt_c = tgt[: max_len // 2 + 64]
            max_src = max_len - len(tgt_c) - 3
            if max_src < 8:
                continue
            src_c = src[:max_src]
            seq = [bos_id] + src_c + [sep_id] + tgt_c + [eos_id]
            plen = len(src_c) + 2  # mask prefix + SEP
            built.append((seq, plen))
        if not built:
            continue
        L = max(len(s) for s, _ in built)
        inp = torch.zeros((len(built), L - 1), dtype=torch.long)
        lab = torch.full((len(built), L - 1), -100, dtype=torch.long)
        for r, (seq, plen) in enumerate(built):
            inp[r, : len(seq) - 1] = torch.tensor(seq[:-1], dtype=torch.long)
            lab[r, plen - 1 : len(seq) - 1] = torch.tensor(seq[plen:], dtype=torch.long)
        yield inp.to(device, non_blocking=True), lab.to(device, non_blocking=True)


def eval_loss(model, pairs, bos, sep, eos, max_len, bs, device, rng) -> float:
    model.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for inp, lab in batch_sft(pairs, bos, sep, eos, max_len, bs, device, False, rng):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lab.view(-1), ignore_index=-100)
            tot += float(loss.item())
            n += 1
    model.train()
    return tot / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb", type=str, default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--out-dir", type=str, default="checkpoints/exp_pure_writer_512d_8l")
    ap.add_argument("--n-layers", type=int, default=8)
    ap.add_argument("--d-model", type=int, default=512)
    ap.add_argument("--n-heads", type=int, default=8)
    ap.add_argument("--ffn-dim", type=int, default=1536)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--max-stage-a", type=int, default=90000)
    ap.add_argument("--epochs-a", type=int, default=2)
    ap.add_argument("--epochs-b", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--lr-a", type=float, default=5e-4)
    ap.add_argument("--lr-b", type=float, default=2.5e-4)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261225)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    root = Path.cwd()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}")

    # Load exact shared HCB5 character vocabulary (ZERO OOV when mounted in HermitCrabV2!)
    char2id = load_hcb5_char2id(Path(args.hcb))
    id2char = {v: k for k, v in char2id.items()}
    base_size = max(char2id.values()) + 1
    # Match exact v4.10 vocab size (8500) + special tokens at tail: BOS=8497, SEP=8498, EOS=8499
    bos_id = base_size
    sep_id = bos_id + 1
    eos_id = bos_id + 2
    vocab_size = eos_id + 1
    if vocab_size != 8500:
        print(f"[WARN] vocab_size={vocab_size} (base_size={base_size})")
    print(f"Vocab={vocab_size} (BOS={bos_id}, SEP={sep_id}, EOS={eos_id}) | Device={device}")

    print("Building pure-writing corpus (0 rc_hard_abstain, 0 rc_qa)...")
    stage_a_txt, sft_train_txt, sft_val_txt, stats = build_pure_writing_data(
        root, char2id, max_stage_a=args.max_stage_a, seed=args.seed
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))

    # Pre-tokenize
    sa_seqs = [[bos_id] + encode_chars(s, char2id) + [eos_id] for s in stage_a_txt]
    tr_pairs = [(encode_chars(s, char2id), encode_chars(t, char2id)) for s, t in sft_train_txt]
    va_pairs = [(encode_chars(s, char2id), encode_chars(t, char2id)) for s, t in sft_val_txt]

    model = ChineseRealizer512V3(
        vocab_size=vocab_size,
        bos_id=bos_id,
        sep_id=sep_id,
        eos_id=eos_id,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        ffn_dim=args.ffn_dim,
        max_len=args.max_len,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Initialized pure writer FROM SCRATCH: {args.n_layers}L×{args.d_model}D "
        f"(h={args.n_heads}, ffn={args.ffn_dim}, max_len={args.max_len}) | params={n_params/1e6:.2f}M"
    )

    # --- Stage A: Pure Fluency Language Modeling ---
    opt_a = torch.optim.AdamW(model.parameters(), lr=args.lr_a, weight_decay=0.02, betas=(0.9, 0.95))
    steps_a = args.epochs_a * max(1, math.ceil(len(sa_seqs) / args.batch_size))
    sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=steps_a, eta_min=args.lr_a * 0.1)
    model.train()
    hist_a = []
    for ep in range(1, args.epochs_a + 1):
        t0 = time.time()
        loss_sum, nb = 0.0, 0
        for inp, tgt in batch_stage_a(sa_seqs, args.max_len, args.batch_size, device, rng):
            opt_a.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_a.step()
            sched_a.step()
            loss_sum += float(loss.item())
            nb += 1
        avg_l = loss_sum / max(1, nb)
        hist_a.append({"ep": ep, "loss": round(avg_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Stage A] ep={ep}/{args.epochs_a} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)

    # --- Stage B: Pure Writing SFT (`[提纲成文]` + `[续写]` + `[总结]`) ---
    opt_b = torch.optim.AdamW(model.parameters(), lr=args.lr_b, weight_decay=0.01, betas=(0.9, 0.95))
    steps_b = args.epochs_b * max(1, math.ceil(len(tr_pairs) / args.batch_size))
    sched_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, T_max=steps_b, eta_min=args.lr_b * 0.08)
    best_val = float("inf")
    best_state = None
    hist_b = []
    for ep in range(1, args.epochs_b + 1):
        t0 = time.time()
        loss_sum, nb = 0.0, 0
        for inp, lab in batch_sft(tr_pairs, bos_id, sep_id, eos_id, args.max_len, args.batch_size, device, True, rng):
            opt_b.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(inp)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), lab.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_b.step()
            sched_b.step()
            loss_sum += float(loss.item())
            nb += 1
        tr_l = loss_sum / max(1, nb)
        va_l = eval_loss(model, va_pairs, bos_id, sep_id, eos_id, args.max_len, args.batch_size, device, rng)
        hist_b.append({"ep": ep, "tr_loss": round(tr_l, 4), "val_loss": round(va_l, 4), "sec": round(time.time() - t0, 1)})
        print(f"  [Stage B] ep={ep}/{args.epochs_b} tr={tr_l:.4f} val={va_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
        if va_l < best_val:
            best_val = va_l
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Export FP16 HCR3 binary + PT checkpoint
    hcr_name = f"pure_writer_{args.d_model}d_{args.n_layers}l.hcr"
    hcr_path = out_dir / hcr_name
    hcr_bytes = export_hcr3_fp16(model, hcr_path)
    print(f"Exported {hcr_path} ({hcr_bytes/1e6:.2f} MB FP16)")

    # Quick blind writing probes
    probes = [
        "[提纲成文] 主题:减少浪费与保护环境 | 提纲:日常生活产生大量浪费 → 节约资源能降低消耗 → 从随手关灯和少用一次性用品做起 → 共同守护清新环境",
        "[提纲成文] 主题:坚持的力量 | 提纲:很多事情短期难见成效 → 持续积累带来质变 → 每天进步一点点 → 最终收获成长与自信",
        "[提纲成文] 主题:阅读的意义 | 提纲:读书能拓宽视野 → 学会独立思考 → 遇到困难时更加从容 → 让内心变得丰富",
        "[总结]基于给定的文本，生成一个短文本摘要。\n城郊湿地公园改造时保留了原有的芦苇荡和浅滩，为迁徙水鸟留出了栖息空间。三年下来，观测到的候鸟种类从二十多种增加到四十多种，市民也多了一处亲近自然的地方。",
        "[总结]基于给定的文本，生成一个短文本摘要。\n连续三天的强降雨让城东多处低洼道路积水严重，市政部门连夜出动抽水泵车抢排，截至清晨主干道已经基本恢复通行，交警仍在路口疏导早高峰车流。",
    ]
    samples = []
    def rep4(txt: str) -> int:
        cs = [c for c in txt if not c.isspace()]
        seen, rep = set(), 0
        for i in range(max(0, len(cs) - 3)):
            g = "".join(cs[i : i + 4])
            if g in seen:
                rep += 1
            else:
                seen.add(g)
        return rep
    total_rep4 = 0
    for p in probes:
        out = generate_no_repeat(
            model, encode_chars(p, char2id), id2char, device,
            max_new_tokens=200, repetition_penalty=1.08, no_repeat_ngram=5,
        )
        r4 = rep4(out)
        total_rep4 += r4
        print(f"  PROBE(rep4={r4}): {p[:42]}...\n    => {out}", flush=True)
        samples.append({"prompt": p, "output": out, "rep4": r4})

    report = {
        "arch": f"{args.n_layers}L×{args.d_model}D (h={args.n_heads}, ffn={args.ffn_dim}, max_len={args.max_len})",
        "params_M": round(n_params / 1e6, 2),
        "hcr_bytes": hcr_bytes,
        "best_val_loss": round(best_val, 4),
        "total_rep4": total_rep4,
        "total_sec": round(time.time() - t_start, 1),
        "stats": stats,
        "hist_a": hist_a,
        "hist_b": hist_b,
        "samples": samples,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done in {report['total_sec']}s -> {out_dir}")


if __name__ == "__main__":
    main()
