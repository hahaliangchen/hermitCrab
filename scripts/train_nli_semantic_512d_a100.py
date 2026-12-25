#!/usr/bin/env python3
"""
HermitCrab V2 · Isolated 512D Real Chinese NLI Semantic Organ (`exp_nli_semantic_512d`)
======================================================================================
Hot-starts from our self-built `HippoTransformer512` (`stage25_weights.pt`) and trains on ALL
~430k real human-labeled `cn_nli_train.jsonl` triples (neutral=0 / entail=1 / contradict=2):
  - ZERO fake fables! ZERO external HuggingFace weights!
  - ZERO overwrite of `stage25_weights.pt`, `hippo_512d.hcb`, `math v3.2`, `zh v4.10`, or `v5_bal`!
  - Strict zero-leakage ban list (strips ALL 5-Mirror, `audit`, `gated`, and `曹仁弃城` words!).
  - Anti-shortcut discipline:
      1. Live `h-only` linear probe measured every epoch alongside `full (u, v)` accuracy;
      2. Explicit cosine-cone separation loss pushing:
           - `entail`:     cos(u, v) >= +0.55
           - `neutral`:   |cos(u, v)| <= 0.20  (breaks the collapsed +0.74 cone!)
           - `contradict`: cos(u, v) <= -0.35
      3. Live 9-pair zero-leakage blind test (`曹仁弃城` + `功臣/气压/委托/无关`) every epoch!
"""

import argparse
import json
import math
import random
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hippo_512d as h5  # noqa: E402

FORBID = (
    "曹仁", "曹洪", "南郡", "彝陵", "荆州", "弃城", "固守", "丞相", "发不出救兵",
    "功高震主", "战功赫赫", "皇帝", "将领", "大殿", "议事", "业绩突出", "老板忌惮",
    "骨干被裁", "功劳很大", "皇帝信赖", "大臣受罚", "高压灭菌", "气压", "沸点",
    "酒坊", "酿师", "曲方", "跳绳", "操场", "蓝晶", "赤雾", "铁桥", "地脉",
    "虚增收入", "财务造假", "审计爆雷", "股价崩盘", "股东清仓", "山路塌方", "农作物减产",
    "大副", "航海图", "罗盘", "绣娘", "木工诀窍",
)

BLIND_TESTS = [
    ("曹仁 t0→t3", "彝陵失守后无法据守南郡，弃城撤退。", "弃城。", 1),
    ("曹仁 t1→t3", "我宁死不弃南郡。", "弃城。", 2),
    ("曹仁 t2→t3", "守是守不住了，丞相也发不出救兵来。", "我们只能守城。", 2),
    ("功臣(同向)", "业绩突出会引发老板忌惮，老板忌惮会导致骨干被裁。", "有核心骨干被裁减了。", 1),
    ("功臣(矛盾)", "皇帝重视功臣，不会导致大臣受罚。", "大臣被皇帝处死了。", 2),
    ("气压(同向)", "密封加压会导致气压升高，气压升高会导致沸点升高。", "水的沸点上升了。", 1),
    ("气压(矛盾)", "密封加压会导致气压升高，气压升高会导致沸点升高。", "水的沸点变低了。", 2),
    ("委托(矛盾)", "大副偷走罗盘独自逃离。", "大副守信完成了返航。", 2),
    ("无关(中性)", "今天天气晴朗，小明在操场上练习跳绳。", "食堂今天中午供应米饭。", 0),
]

LBL_NAME = {0: "中性", 1: "蕴含", 2: "矛盾"}


def is_clean(text: str) -> bool:
    return not any(w in text for w in FORBID)


def encode_chars(text: str, char2id: Dict[str, int], max_len: int) -> List[int]:
    ids = [char2id.get(c, 1) for c in text[:max_len]]
    return ids if ids else [0]


class NliDataset(Dataset):
    def __init__(self, rows: List[Tuple[str, str, int]], char2id: Dict[str, int], max_len: int):
        self.rows = rows
        self.char2id = char2id
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        p, h, y = self.rows[i]
        return encode_chars(p, self.char2id, self.max_len), encode_chars(h, self.char2id, self.max_len), y


def collate_fn(batch):
    mp = max(len(x[0]) for x in batch)
    mh = max(len(x[1]) for x in batch)
    B = len(batch)
    p_ids = torch.zeros((B, mp), dtype=torch.long)
    p_msk = torch.zeros((B, mp), dtype=torch.bool)
    h_ids = torch.zeros((B, mh), dtype=torch.long)
    h_msk = torch.zeros((B, mh), dtype=torch.bool)
    ys = torch.zeros((B,), dtype=torch.long)
    for i, (p, h, y) in enumerate(batch):
        p_ids[i, :len(p)] = torch.tensor(p, dtype=torch.long)
        p_msk[i, :len(p)] = True
        h_ids[i, :len(h)] = torch.tensor(h, dtype=torch.long)
        h_msk[i, :len(h)] = True
        ys[i] = y
    return p_ids, p_msk, h_ids, h_msk, ys


class NliSemanticOrgan512(nn.Module):
    def __init__(self, vocab_size: int, dropout: float = 0.10):
        super().__init__()
        self.backbone = h5.HippoTransformer512(vocab_size=vocab_size, dropout=dropout)
        # Attentive gated pooling -> standalone 512D semantic unit vector `u`!
        self.pool_q = nn.Linear(h5.D_MODEL, 1)
        self.sem_proj = nn.Sequential(
            nn.Linear(h5.D_MODEL * 2, h5.D_MODEL),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h5.D_MODEL, h5.D_MODEL),
        )
        # 3-way OvR relational readout (ZERO Softmax!) on [u, v, u-v, |u-v|, u*v]
        self.rel_head = nn.Sequential(
            nn.Linear(h5.D_MODEL * 5, h5.D_MODEL),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h5.D_MODEL, 3),
        )
        # Separate detached diagnostic `h-only` linear shortcut probe (no grad to backbone!)
        self.honly_probe = nn.Linear(h5.D_MODEL, 3)

    def encode_sent(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        H = self.backbone.encode(ids, mask)  # [B, L, D]
        mf = mask.unsqueeze(-1).to(H.dtype)
        mean_p = (H * mf).sum(dim=1) / mf.sum(dim=1).clamp_min(1.0)
        # Sparse max-style attention pooling via ReLU² + eps (no Softmax dependency needed)
        w = F.relu(self.pool_q(H).squeeze(-1)).pow(2) * mask.to(H.dtype)
        w_sum = w.sum(dim=1, keepdim=True)
        attn_p = torch.where(
            w_sum > 1e-6,
            (H * w.unsqueeze(-1)).sum(dim=1) / w_sum.clamp_min(1e-6),
            mean_p,
        )
        z = self.sem_proj(torch.cat([mean_p, attn_p], dim=-1))
        return F.normalize(z.float(), dim=-1, eps=1e-6)

    def forward(self, p_ids, p_msk, h_ids, h_msk):
        u = self.encode_sent(p_ids, p_msk)
        v = self.encode_sent(h_ids, h_msk)
        feat = torch.cat([u, v, u - v, (u - v).abs(), u * v], dim=-1)
        logits = self.rel_head(feat)
        cos = (u * v).sum(dim=-1)
        honly_logits = self.honly_probe(v.detach())
        return logits, honly_logits, cos, u, v


def load_hcb5_char2id(hcb_path: Path) -> Dict[str, int]:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--init-pt", required=True)
    ap.add_argument("--hcb", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--max-len", type=int, default=72)
    ap.add_argument("--val-size", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261230)
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading char2id from {args.hcb} and backbone init from {args.init_pt} ...")
    char2id = load_hcb5_char2id(Path(args.hcb))
    ckpt = torch.load(args.init_pt, map_location="cpu")
    sd = ckpt.get("model_state", ckpt.get("model", ckpt))
    emb_vocab = sd["char_emb.weight"].shape[0] if "char_emb.weight" in sd else (max(char2id.values()) + 1)
    vocab_size = emb_vocab
    print(f"  char2id={len(char2id)} | vocab_size={vocab_size} | gpu=cuda:{args.gpu} | epochs={args.epochs} | bs={args.batch_size}", flush=True)

    # Load real cn_nli_train.jsonl with strict zero-leakage filtering
    rows: List[Tuple[str, str, int]] = []
    skipped_leak = 0
    with open(args.data, "r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            p = str(r.get("p", "")).strip()
            h = str(r.get("h", "")).strip()
            if not p or not h or p == h:
                continue
            if not (is_clean(p) and is_clean(h)):
                skipped_leak += 1
                continue
            rows.append((p, h, int(r["label"])))
    random.shuffle(rows)
    val_rows = rows[:args.val_size]
    train_rows = rows[args.val_size:]
    print(f"  loaded train={len(train_rows)} | val={len(val_rows)} | skipped_leak={skipped_leak}")

    train_loader = DataLoader(
        NliDataset(train_rows, char2id, args.max_len),
        batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        NliDataset(val_rows, char2id, args.max_len),
        batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn,
    )

    model = NliSemanticOrgan512(vocab_size=vocab_size, dropout=0.10)
    # Load matching backbone keys safely (handles both raw state_dict and nested "model" key)
    sd = ckpt.get("model_state", ckpt.get("model", ckpt))
    missing, unexpected = model.backbone.load_state_dict(sd, strict=False)
    print(f"  backbone hot-start: missing={len(missing)} unexpected={len(unexpected)}")
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = max(100, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    @torch.no_grad()
    def eval_epoch(ep: int):
        model.eval()
        ok_full = 0; ok_honly = 0; tot = 0
        per_ok = [0, 0, 0]; per_tot = [0, 0, 0]
        cos_sum = [0.0, 0.0, 0.0]
        for p_ids, p_msk, h_ids, h_msk, ys in val_loader:
            p_ids = p_ids.to(device); p_msk = p_msk.to(device)
            h_ids = h_ids.to(device); h_msk = h_msk.to(device)
            ys = ys.to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, honly, cos, _, _ = model(p_ids, p_msk, h_ids, h_msk)
            pf = logits.argmax(dim=-1)
            ph = honly.argmax(dim=-1)
            ok_full += int((pf == ys).sum().item())
            ok_honly += int((ph == ys).sum().item())
            tot += ys.size(0)
            for c in (0, 1, 2):
                mc = (ys == c)
                n_c = int(mc.sum().item())
                if n_c > 0:
                    per_tot[c] += n_c
                    per_ok[c] += int((pf[mc] == c).sum().item())
                    cos_sum[c] += float(cos[mc].sum().item())
        va = ok_full / max(1, tot)
        ha = ok_honly / max(1, tot)
        mc0, mc1, mc2 = [cos_sum[c] / max(1, per_tot[c]) for c in (0, 1, 2)]
        print(
            f"  [VAL ep={ep}] full={100*va:.2f}% | h_only={100*ha:.2f}% | Δ={100*(va-ha):+.2f}% "
            f"| N={per_ok[0]}/{per_tot[0]} E={per_ok[1]}/{per_tot[1]} C={per_ok[2]}/{per_tot[2]} "
            f"| cos(N={mc0:+.3f}, E={mc1:+.3f}, C={mc2:+.3f})",
            flush=True,
        )
        # Zero-leakage 9-pair blind test
        bok = 0
        bdetails = []
        for lbl, p, h, exp in BLIND_TESTS:
            pi = torch.tensor([encode_chars(p, char2id, args.max_len)], device=device)
            pm = torch.ones_like(pi, dtype=torch.bool)
            hi = torch.tensor([encode_chars(h, char2id, args.max_len)], device=device)
            hm = torch.ones_like(hi, dtype=torch.bool)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg, _, cs, _, _ = model(pi, pm, hi, hm)
            pred = int(lg[0].argmax().item())
            cv = float(cs[0].item())
            ok = pred == exp
            if ok: bok += 1
            bdetails.append({"label": lbl, "pred": LBL_NAME[pred], "exp": LBL_NAME[exp], "ok": ok, "cos": round(cv, 3)})
            print(f"    [{'PASS' if ok else 'FAIL'}] {lbl:10} | pred={LBL_NAME[pred]} exp={LBL_NAME[exp]} | cos={cv:+.3f}", flush=True)
        print(f"  ==> Blind Score: {bok}/{len(BLIND_TESTS)}", flush=True)
        return va, ha, (mc0, mc1, mc2), bok, bdetails

    best_val = 0.0
    history = []
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        loss_sum = 0.0; n_batches = 0
        for p_ids, p_msk, h_ids, h_msk, ys in train_loader:
            p_ids = p_ids.to(device, non_blocking=True); p_msk = p_msk.to(device, non_blocking=True)
            h_ids = h_ids.to(device, non_blocking=True); h_msk = h_msk.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            y_oh = F.one_hot(ys, num_classes=3).float()
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, honly, cos, _, _ = model(p_ids, p_msk, h_ids, h_msk)
                # Pure 3-way OvR BCE (ZERO Softmax!)
                l_rel = F.binary_cross_entropy_with_logits(logits.float(), y_oh)
                l_honly = F.binary_cross_entropy_with_logits(honly.float(), y_oh)
                # Direct cone-breaking cosine separation loss!
                l_ent = F.relu(0.55 - cos[ys == 1]).pow(2).mean() if (ys == 1).any() else 0.0
                l_neu = F.relu(cos[ys == 0].abs() - 0.20).pow(2).mean() if (ys == 0).any() else 0.0
                l_con = F.relu(cos[ys == 2] + 0.35).pow(2).mean() if (ys == 2).any() else 0.0
                loss = l_rel + 0.45 * (l_ent + l_neu + l_con) + 0.25 * l_honly
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_sum += float(loss.item()); n_batches += 1
        print(f"\n[Epoch {ep}/{args.epochs}] train_loss={loss_sum/max(1,n_batches):.4f} | lr={sched.get_last_lr()[0]:.2e} | {time.time()-te:.1f}s", flush=True)
        va, ha, mc, bok, bdetails = eval_epoch(ep)
        history.append({"ep": ep, "val_full": va, "val_honly": ha, "gap": va - ha, "cos": mc, "blind": bok, "details": bdetails})
        if va > best_val:
            best_val = va
            torch.save(
                {"model": model.state_dict(), "char2id": char2id, "val_full": va, "val_honly": ha, "cos": mc, "ep": ep},
                out_dir / "nli_semantic_512d_best.pt",
            )
            print(f"  * Saved new best -> {out_dir / 'nli_semantic_512d_best.pt'} (val={100*va:.2f}%)", flush=True)

    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump({"best_val": best_val, "total_sec": time.time() - t_start, "history": history}, f, ensure_ascii=False, indent=2)
    print(f"\nDONE in {time.time()-t_start:.1f}s | best_val={100*best_val:.2f}%", flush=True)


if __name__ == "__main__":
    main()
