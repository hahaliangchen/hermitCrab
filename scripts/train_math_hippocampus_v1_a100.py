#!/usr/bin/env python3
r"""
HermitCrab Phase 2 · Independent Elementary Math Hippocampus #2 (`MathHippocampus512V1`, A100)
==============================================================================================
Strictly obeys Module Separation & `0-bit` isolation:
- Trains a completely independent `6L × 512D` Prefix-Causal Math Hippocampus (`20.3M / 38.7 MB FP16`)
  from scratch using the shared HCB5 `8,495`-char vocabulary (ZERO weights touched in Chinese
  Hippocampus #1 or Reasoning Layer!).
- **Toolformer-style Masked `[RET:...]` Loss**:
  Computes next-token loss ONLY on reasoning steps, `[CALL:...]` invocations, and final conclusions;
  masks out `[RET:...]` return spans (`label = -100`) so 100% of neural capacity goes into
  understanding word problems, filtering distractor numbers, detecting missing conditions, emitting
  exact `[CALL:calc/frac/divmod/gcd/lcm/solve/unit/check(...)]` calls, and reading injected `[RET:...]`
  values faithfully — NEVER wasting capacity trying to memorize arbitrary multi-digit multiplication!
- Exports directly to `HCR3` FP16 binary (`math_hippo_512d_v1.hcr`) for instant `0.04s` pure-CPU
  Rust KV-Cache inference + deterministic `math_kernel.rs` execution + Dual-Hippocampus handover!
"""

import argparse
import ctypes
import json
import math
import random
import re
import struct
import time
from fractions import Fraction
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from train_hippo_chinese_realizer_v3_a100 import ChineseRealizer512V3


def load_hcb5_char2id_exact(hcb_path: Path) -> Dict[str, int]:
    """Read exact `char2id` from `HCB5 v1` (IDs `2 .. n_chars + 1`, zero NumPy needed!)."""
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


def export_hcr3_fp16_pure_torch(realizer: ChineseRealizer512V3, path: Path) -> int:
    """Export bit-exact FP16 binary `HCR3` without calling `.numpy()` (immune to NumPy 2.x ABI!)."""
    def write_t(f, t: torch.Tensor):
        c = t.detach().cpu().to(torch.float16).contiguous()
        f.write(ctypes.string_at(c.data_ptr(), c.numel() * 2))

    with path.open("wb") as f:
        f.write(b"HCR3")
        f.write(
            struct.pack(
                "<IIIIIIIIII",
                3,
                realizer.vocab_size,
                realizer.d_model,
                realizer.n_layers,
                realizer.n_heads,
                realizer.ffn_dim,
                realizer.max_len,
                realizer.bos_id,
                realizer.sep_id,
                realizer.eos_id,
            )
        )
        write_t(f, realizer.tok_emb.weight)
        write_t(f, realizer.pos_emb.weight)
        for blk in realizer.blocks:
            write_t(f, blk.norm1.weight)
            write_t(f, blk.self_q.weight)
            write_t(f, blk.self_k.weight)
            write_t(f, blk.self_v.weight)
            write_t(f, blk.self_o.weight)
            write_t(f, blk.norm2.weight)
            write_t(f, blk.ffn1.weight)
            write_t(f, blk.ffn1.bias)
            write_t(f, blk.ffn2.weight)
            write_t(f, blk.ffn2.bias)
        write_t(f, realizer.final_norm.weight)
    return path.stat().st_size


def encode_chars(text: str, char2id: Dict[str, int]) -> List[int]:
    return [char2id[c] for c in text if c in char2id]


def mask_ret_spans_in_target(target_text: str, char2id: Dict[str, int]) -> Tuple[List[int], List[bool]]:
    """
    Encode `target_text` into char IDs and a parallel `train_mask` (`True` = compute loss,
    `False` = inside `[RET:...]` injected by the deterministic Rust math kernel!).
    Notice we DO keep loss on the closing `]` or the token AFTER `]` so the model learns
    immediately what to emit after receiving `[RET:val]`, while masking the digits inside `[RET:...]`!
    """
    ids: List[int] = []
    masks: List[bool] = []
    n = len(target_text)
    i = 0
    while i < n:
        if target_text.startswith("[RET:", i):
            close = target_text.find("]", i + 5)
            if close != -1:
                # Mask the ENTIRE `[RET:...]` span — Rust injects `[RET:<exact>]` right after `[CALL:...]`!
                span = target_text[i : close + 1]
                for ch in span:
                    if ch in char2id:
                        ids.append(char2id[ch])
                        masks.append(False)
                i = close + 1
                continue
        ch = target_text[i]
        if ch in char2id:
            ids.append(char2id[ch])
            masks.append(True)
        i += 1
    return ids, masks


# =============================================================================
# Pure-Python Exact Mirror of Rust `math_kernel.rs` (for live A100 blind eval!)
# =============================================================================
def _fmt_ratio(fr: Fraction) -> str:
    if fr.denominator == 1:
        return str(fr.numerator)
    d = fr.denominator
    c2 = c5 = 0
    while d % 2 == 0:
        d //= 2
        c2 += 1
    while d % 5 == 0:
        d //= 5
        c5 += 1
    dec = max(c2, c5)
    if d == 1 and dec <= 6:
        scale = 10 ** dec
        neg = fr.numerator < 0
        abs_s = abs(fr.numerator) * (scale // fr.denominator)
        ip = abs_s // scale
        fp = f"{abs_s % scale:0{dec}d}".rstrip("0")
        sgn = "-" if neg else ""
        return f"{sgn}{ip}.{fp}" if fp else f"{sgn}{ip}"
    return f"{fr.numerator}/{fr.denominator}"


def _eval_frac_expr(expr: str) -> Fraction:
    s = (
        expr.replace("×", "*")
        .replace("÷", "/")
        .replace("（", "(")
        .replace("）", ")")
        .replace("％", "%")
        .replace("^", "**")
        .replace(" ", "")
    )
    # Replace numbers & percentages with Fraction literals safely
    def repl_num(m):
        raw = m.group(0)
        if raw.endswith("%"):
            return f"(Fraction('{raw[:-1]}')/100)"
        return f"Fraction('{raw}')"

    s_safe = re.sub(r"\d+(?:\.\d+)?%?", repl_num, s)
    val = eval(s_safe, {"__builtins__": None, "Fraction": Fraction}, {})
    return Fraction(val)


def py_exec_math_call(call_body: str) -> str:
    """Mirror of Rust `math_kernel::exec_math_call` for live A100 interactive blind exam."""
    try:
        m = re.match(r"^\s*([a-zA-Z]+)\s*\((.*)\)\s*$", call_body.strip())
        if not m:
            return "ERR"
        tool, args = m.group(1).lower(), m.group(2).strip()
        if tool == "calc":
            return _fmt_ratio(_eval_frac_expr(args))
        elif tool == "frac":
            r = _eval_frac_expr(args)
            return str(r.numerator) if r.denominator == 1 else f"{r.numerator}/{r.denominator}"
        elif tool == "divmod":
            a_s, b_s = [x.strip() for x in args.replace("，", ",").split(",")]
            a, b = int(_eval_frac_expr(a_s)), int(_eval_frac_expr(b_s))
            q, r = divmod(a, b)
            return str(q) if r == 0 else f"{q}余{r}"
        elif tool == "gcd":
            ps = [int(_eval_frac_expr(x.strip())) for x in args.replace("，", ",").split(",")]
            g = ps[0]
            for v in ps[1:]:
                g = math.gcd(g, v)
            return str(g)
        elif tool == "lcm":
            ps = [int(_eval_frac_expr(x.strip())) for x in args.replace("，", ",").split(",")]
            acc = ps[0]
            for v in ps[1:]:
                acc = acc * v // math.gcd(acc, v)
            return str(acc)
        elif tool == "solve":
            lhs_s, rhs_s = args.replace("＝", "=").split("=")
            # Linear evaluation at x=0 and x=1 -> a*x + b
            def eval_lin(ex: str):
                ex2 = re.sub(r"(\d)(x)", r"\1*\2", ex.replace("X", "x"))
                ex2 = re.sub(r"(\d)\(", r"\1*(", ex2)
                b = _eval_frac_expr(ex2.replace("x", "0"))
                a_plus_b = _eval_frac_expr(ex2.replace("x", "1"))
                return a_plus_b - b, b

            a1, b1 = eval_lin(lhs_s)
            a2, b2 = eval_lin(rhs_s)
            x = (b2 - b1) / (a1 - a2)
            return _fmt_ratio(x)
        elif tool == "unit":
            left, dst = re.split(r"->|→", args)
            left, dst = left.strip(), dst.strip()
            m2 = re.match(r"^([0-9./+-]+)\s*(.+)$", left)
            val = _eval_frac_expr(m2.group(1))
            src = m2.group(2).strip()
            table = {
                "毫米": ("L", 1), "厘米": ("L", 10), "分米": ("L", 100), "米": ("L", 1000), "千米": ("L", 1000000), "公里": ("L", 1000000),
                "克": ("M", 1), "千克": ("M", 1000), "公斤": ("M", 1000), "吨": ("M", 1000000),
                "平方厘米": ("A", 1), "平方分米": ("A", 100), "平方米": ("A", 10000), "公顷": ("A", 100000000), "平方千米": ("A", 10000000000),
                "毫升": ("V", 1), "升": ("V", 1000), "立方分米": ("V", 1000), "立方米": ("V", 1000000),
                "秒": ("T", 1), "分": ("T", 60), "分钟": ("T", 60), "时": ("T", 3600), "小时": ("T", 3600), "天": ("T", 86400),
                "角": ("C", 10), "元": ("C", 100),
            }
            d1, m1 = table[src]
            d2, m2_v = table[dst]
            assert d1 == d2
            return f"{_fmt_ratio(val * m1 / m2_v)}{dst}"
        elif tool == "check":
            for op in ("==", "!=", "<=", ">=", "<", ">"):
                if op in args:
                    l_s, r_s = args.split(op, 1)
                    lv, rv = _eval_frac_expr(l_s), _eval_frac_expr(r_s)
                    ok = {
                        "==": lv == rv, "!=": lv != rv, "<=": lv <= rv,
                        ">=": lv >= rv, "<": lv < rv, ">": lv > rv,
                    }[op]
                    return "PASS" if ok else "FAIL"
            return "ERR"
    except Exception:
        return "ERR"
    return "ERR"


@torch.no_grad()
def interactive_math_generate(
    model: ChineseRealizer512V3,
    prompt: str,
    char2id: Dict[str, int],
    id2char: Dict[int, str],
    device: torch.device,
    max_new: int = 240,
) -> str:
    """
    Live interactive multi-step tool-calling decoding:
    Every time the Math Hippocampus emits `[CALL:...]` ending at `]`, immediately invoke
    `py_exec_math_call(...)`, inject `[RET:<exact>]` directly into the token stream, and continue!
    """
    model.eval()
    seq = [model.bos_id] + encode_chars(prompt, char2id) + [model.sep_id]
    gen_chars: List[str] = []
    calls_done = 0

    while len(gen_chars) < max_new and len(seq) < model.max_len - 1:
        x = torch.tensor([seq], dtype=torch.long, device=device)
        logits = model(x)[0, -1]
        nxt = int(torch.argmax(logits).item())
        if nxt == model.eos_id:
            break
        seq.append(nxt)
        ch = id2char.get(nxt, "")
        gen_chars.append(ch)

        # Trigger deterministic exact math kernel whenever `[CALL:...]` closes with `]`!
        if ch == "]" and calls_done < 8:
            cur_text = "".join(gen_chars)
            idx = cur_text.rfind("[CALL:")
            if idx != -1 and "]" not in cur_text[idx + 6 : -1]:
                call_body = cur_text[idx + 6 : -1]
                ret_val = py_exec_math_call(call_body)
                inject = f"[RET:{ret_val}]"
                calls_done += 1
                for ic in inject:
                    if ic in char2id and len(seq) < model.max_len - 1:
                        seq.append(char2id[ic])
                        gen_chars.append(ic)
    return "".join(gen_chars)


def run_blind_math_exam(
    model: ChineseRealizer512V3,
    char2id: Dict[str, int],
    id2char: Dict[int, str],
    device: torch.device,
) -> Tuple[int, int]:
    """
    Zero-leakage Elementary Math 5-Gate Blind Exam using STRICTLY BANNED entities & unseen numbers!
    """
    cases = [
        # Gate 1: Large unseen arithmetic & fraction & unit
        ("1a.大数混合", "[数学解题] 题:脱式计算：473+29×17", "966"),
        ("1b.异分母分数", "[数学解题] 题:分数计算：5/12+3/8等于多少？（用最简分数表示）", "19/24"),
        ("1c.单位换算", "[数学解题] 题:3.75千米等于多少米？", "3750米"),
        ("1d.有余数装篮", "[数学解题] 题:阿明有83颗蓝莓，每竹编篮装9颗，可以装满几竹编篮？还剩几颗？", "9"),
        # Gate 2: Multi-step word problems (UNSEEN entities: 小琪 / 猕猴桃 / 八音盒 / 云桥书店!)
        ("2a.多步购物预算", "[数学解题] 题:小琪买了6个八音盒，每个27元，又买了1个38元的万花筒，带了220元够不够？还剩多少元？", "20元"),
        ("2b.相遇行程", "[数学解题] 题:甲车和乙车同时从星光小学和翠湖公园相向开出，甲车每小时行73千米，乙车每小时行47千米，经过6小时相遇，两地相距多少千米？", "720千米"),
        ("2c.圆形面积(直径)", "[数学解题] 题:一个圆形向日葵花坛的直径是14米，它的面积是多少平方米？（圆周率取3.14）", "153.86平方米"),
        ("2d.分数剩余", "[数学解题] 题:一袋猕猴桃重72千克，用去了5/12，还剩多少千克？", "42千克"),
        # Gate 3: Linear equations (unseen large chicken-rabbit & sum-multiple & work!)
        ("3a.鸡兔同笼(未见数)", "[数学解题] 题:笼子里有鸡和兔共37只，数一数共有106条腿，鸡和兔各有多少只？", "鸡有21只，兔有16只"),
        ("3b.和倍方程", "[数学解题] 题:阿明和小琪共有135张银杏叶书签，阿明的张数是小琪的4倍，两人各有多少张？", "27"),
        ("3c.合作工程", "[数学解题] 题:粉刷云桥书店，周老师单独做需要12天完成，老陈单独做需要24天完成，合作需要几天完成？", "8天"),
        # Gate 4: Distractor-number immunity!
        ("4a.干扰数免疫(年龄+班级)", "[数学解题] 题:今年11岁的林班长在5班上学，他带了150元去买4个单价28元的望远镜，还剩多少元？", "38元"),
        ("4b.干扰数免疫(无关物品)", "[数学解题] 题:桌上有19颗鹅卵石，苏阿姨又花了每把33元买了7把指南针，买指南针一共花了多少元？", "231元"),
        # Gate 5: Missing-condition honest abstention & error checking!
        ("5a.缺条件拒答(缺单价)", "[数学解题] 题:吴伯伯去海风文具店买了8个彩陶罐，一共花了多少钱？", "缺条件"),
        ("5b.缺条件拒答(缺宽)", "[数学解题] 题:一个长方形青松农场的长是45米，它的面积是多少平方米？", "缺条件"),
        ("5c.运算顺序验错", "[数学解题] 题:有人把 18+7×6 算成了 150，这样算对吗？", "60"),
    ]
    passed = 0
    print("\n  [小学数学海马体 #2 · 16 题零泄漏盲考（未见实体 + 未见数字 + 工具实时执行）]")
    for name, pr, expect in cases:
        out = interactive_math_generate(model, pr, char2id, id2char, device)
        ok = (expect in out) and ("ERR" not in out)
        if ok:
            passed += 1
        print(f"    [{'PASS' if ok else 'FAIL'}] {name:18s} => {out[:110]}")
    print(f"  => 盲考总分: {passed}/{len(cases)} ({100.0 * passed / len(cases):.1f}%)")
    return passed, len(cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hcb5", default="checkpoints/v2_hippo_512_grad_v3/hippo_512d.hcb")
    ap.add_argument("--corpus-dir", default="checkpoints/math_hippocampus_corpus")
    ap.add_argument("--out-dir", default="checkpoints/exp_math_hippocampus_v1")
    ap.add_argument("--epochs-lm", type=int, default=3)
    ap.add_argument("--epochs-sft", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=6)
    ap.add_argument("--max-len", type=int, default=384)
    ap.add_argument("--seed", type=int, default=20261223)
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
    print(f"================================================================================")
    print(f"  ★ 二阶段 · 独立训练小学数学海马体 #2 (MathHippocampus512V1, {args.n_layers}L×512D)")
    print(f"  设备={device} | 共享只读字表={base_vocab}字 (0-bit不动语文海马体!) | max_len={args.max_len}")
    print(f"================================================================================")

    bos_id = base_vocab
    sep_id = base_vocab + 1
    eos_id = base_vocab + 2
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
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  独立参数量: {n_params / 1e6:.2f}M (~{n_params * 2 / 1024 / 1024:.2f} MB FP16)")

    cdir = Path(args.corpus_dir)

    # -------------------------------------------------------------------------
    # Stage A: Math Prose & Textbook Warmup
    # -------------------------------------------------------------------------
    lm_text = (cdir / "math_lm_pretrain.txt").read_text(encoding="utf-8")
    lm_ids = encode_chars(lm_text, char2id)
    chunk = args.max_len
    n_chunks = (len(lm_ids) - 1) // chunk
    lm_chunks = [lm_ids[i * chunk : i * chunk + chunk + 1] for i in range(n_chunks)]
    print(f"\n  [阶段 A · 数学语感与教材定理预热] chars={len(lm_ids):,} | chunks={len(lm_chunks):,} | epochs={args.epochs_lm}")

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    total_lm_steps = max(1, args.epochs_lm * ((len(lm_chunks) + args.batch_size - 1) // args.batch_size))
    step = 0
    for ep in range(1, args.epochs_lm + 1):
        te = time.time()
        random.shuffle(lm_chunks)
        model.train()
        loss_sum = 0.0
        n_b = 0
        for st in range(0, len(lm_chunks), args.batch_size):
            batch = lm_chunks[st : st + args.batch_size]
            if len(batch) < 2:
                continue
            step += 1
            lr = 5e-4 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * step / total_lm_steps)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            t_b = torch.tensor(batch, dtype=torch.long, device=device)
            x, y = t_b[:, :-1], t_b[:, 1:]
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += float(loss.item())
            n_b += 1
        avg_l = loss_sum / max(1, n_b)
        print(f"    LM ep={ep}/{args.epochs_lm} | loss={avg_l:.4f} | ppl={math.exp(min(avg_l, 20)):.2f} | {time.time()-te:.1f}s", flush=True)

    # -------------------------------------------------------------------------
    # Stage B: Masked-[RET] Multi-Step Tool-Call SFT (115,000 examples!)
    # -------------------------------------------------------------------------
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
                # Next-token labels: -100 for prompt tokens AND inside `[RET:...]` spans!
                lbl = [-100] * (len(p_ids) - 1)
                for tid, m in zip(t_ids, t_mask):
                    lbl.append(tid if m else -100)
                data.append((seq[:-1], lbl))
        return data

    train_sft = load_sft(cdir / "math_tool_train.jsonl")
    val_sft = load_sft(cdir / "math_tool_val.jsonl")
    print(f"\n  [阶段 B · 工具调用列式 SFT (精确屏蔽 [RET:...] 损失)] train={len(train_sft):,} | val={len(val_sft):,} | epochs={args.epochs_sft}")

    opt = torch.optim.AdamW(model.parameters(), lr=3.5e-4, weight_decay=0.01, betas=(0.9, 0.95))
    total_sft_steps = max(1, args.epochs_sft * ((len(train_sft) + args.batch_size - 1) // args.batch_size))
    step = 0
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
            lr = 3.5e-4 * (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * step / total_sft_steps)))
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

        # Validation loss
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
            f"    SFT ep={ep:2d}/{args.epochs_sft} | tr_loss={tr_avg:.4f} | val_loss={va_avg:.4f} | lr={lr:.5f} | {time.time()-te:.1f}s",
            flush=True,
        )
        if va_avg < best_val:
            best_val = va_avg
            torch.save(model.state_dict(), out_dir / "math_hippo_512d_v1_best.pt")

        if ep in (5, args.epochs_sft):
            run_blind_math_exam(model, char2id, id2char, device)

    # Load best checkpoint & export HCR3 FP16 binary!
    model.load_state_dict(torch.load(out_dir / "math_hippo_512d_v1_best.pt", map_location=device))
    print("\n  [最终最佳权重盲考复验]")
    passed, total = run_blind_math_exam(model, char2id, id2char, device)
    hcr_path = out_dir / "math_hippo_512d_v1.hcr"
    export_hcr3_fp16_pure_torch(model, hcr_path)
    mb = hcr_path.stat().st_size / (1024 * 1024)
    print(
        f"\n  [完成] 导出 {hcr_path} ({mb:.2f} MB FP16) | 盲考={passed}/{total} | best_val={best_val:.4f} | 总耗时={time.time()-t0:.1f}s"
    )


if __name__ == "__main__":
    main()
