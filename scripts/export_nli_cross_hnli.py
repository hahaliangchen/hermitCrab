#!/usr/bin/env python3
"""
Export `nli_cross_512d_best.pt` -> compact read-only FP16 `HNLI v1` binary for Rust CPU inference.
Also dumps exact PyTorch FP32 reference logits for all 9 blind test pairs to verify Rust parity!
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_hippo_512d as h5  # noqa: E402
from train_nli_cross_512d_a100 import BLIND_TESTS, LBL_NAME, NliCrossEncoder512, encode_pair  # noqa: E402


def write_f16_tensor(f, t: torch.Tensor):
    arr = t.detach().to("cpu", dtype=torch.float16).contiguous()
    f.write(struct.pack("<QQ", arr.numel(), arr.ndim))
    f.write(arr.numpy().tobytes())


def write_linear(f, lin: torch.nn.Linear):
    # Stores (out_dim, in_dim, has_bias) + weight [out, in] fp16 + optional bias [out] fp16
    out_d, in_d = lin.weight.shape
    has_b = 1 if lin.bias is not None else 0
    f.write(struct.pack("<III", out_d, in_d, has_b))
    w = lin.weight.detach().to("cpu", dtype=torch.float16).contiguous()
    f.write(w.view(torch.uint16).numpy().tobytes() if hasattr(torch, "uint16") else w.numpy().tobytes())
    if has_b:
        b = lin.bias.detach().to("cpu", dtype=torch.float16).contiguous()
        f.write(b.view(torch.uint16).numpy().tobytes() if hasattr(torch, "uint16") else b.numpy().tobytes())


def write_f16_raw(f, t: torch.Tensor):
    # Pure raw uint16 IEEE-754 half bytes (works even when NumPy 2.x warning disables torch.numpy()!)
    arr = t.detach().to("cpu", dtype=torch.float16).contiguous().view(-1)
    # Use Python struct via bytes view on storage!
    raw = bytes(arr.untyped_storage())
    assert len(raw) == arr.numel() * 2, f"size mismatch {len(raw)} vs {arr.numel()*2}"
    f.write(raw)


def write_lin_raw(f, lin: torch.nn.Linear):
    out_d, in_d = lin.weight.shape
    has_b = 1 if lin.bias is not None else 0
    f.write(struct.pack("<III", out_d, in_d, has_b))
    write_f16_raw(f, lin.weight)
    if has_b:
        write_f16_raw(f, lin.bias)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-json", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.pt, map_location="cpu")
    char2id = ckpt["char2id"]
    sd = ckpt["model"]
    vocab_size = sd["backbone.char_emb.weight"].shape[0]
    model = NliCrossEncoder512(vocab_size=vocab_size, dropout=0.0)
    model.load_state_dict(sd, strict=True)
    model.eval()

    # Run PyTorch FP32 reference on all 9 blind test pairs
    refs = []
    print("=== PyTorch FP32 reference logits ===")
    with torch.no_grad():
        for lbl, p, h, exp in BLIND_TESTS:
            si, sg, _ = encode_pair(p, h, char2id, 64, 48)
            ids_t = torch.tensor([si], dtype=torch.long)
            seg_t = torch.tensor([sg], dtype=torch.long)
            msk_t = torch.ones_like(ids_t, dtype=torch.bool)
            lg, _ = model(ids_t, seg_t, msk_t)
            sc = [float(x) for x in lg[0].tolist()]
            pred = int(lg[0].argmax().item())
            refs.append({"label": lbl, "p": p, "h": h, "exp": exp, "pred": pred, "scores": sc})
            print(f"  {lbl:10} | pred={LBL_NAME[pred]} exp={LBL_NAME[exp]} | [N={sc[0]:+.4f} E={sc[1]:+.4f} C={sc[2]:+.4f}]")
    Path(args.ref_json).write_text(json.dumps(refs, ensure_ascii=False, indent=2), encoding="utf-8")

    # Export compact FP16 HNLI v1 binary (raw storage bytes -> immune to NumPy 2.x warning!)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        f.write(b"HNLI")
        f.write(struct.pack("<I", 1))
        f.write(
            struct.pack(
                "<IIIIII",
                h5.D_MODEL,
                h5.NUM_LAYERS,
                h5.NUM_HEADS,
                h5.FFN_DIM,
                h5.MAX_REL_DIST,
                vocab_size,
            )
        )
        # char2id table (codepoint u32, id u32)
        f.write(struct.pack("<I", len(char2id)))
        for ch, cid in sorted(char2id.items(), key=lambda kv: kv[1]):
            f.write(struct.pack("<II", ord(ch), cid))
        # char_emb [vocab_size, D] + seg_emb [2, D]
        write_f16_raw(f, model.backbone.char_emb.weight)
        write_f16_raw(f, model.seg_emb.weight)
        # layers
        for layer in model.backbone.layers:
            write_f16_raw(f, layer.norm1.weight)
            write_lin_raw(f, layer.wq)
            write_lin_raw(f, layer.wk)
            write_lin_raw(f, layer.wv)
            write_lin_raw(f, layer.wo)
            write_f16_raw(f, layer.rel_bias)
            write_f16_raw(f, layer.norm2.weight)
            write_lin_raw(f, layer.ffn1)
            write_lin_raw(f, layer.ffn2)
        # final_norm
        write_f16_raw(f, model.backbone.final_norm.weight)
        # pool_q + head (Sequential: Linear(4D, D), GELU, Dropout, Linear(D, 3))
        write_lin_raw(f, model.pool_q)
        write_lin_raw(f, model.head[0])
        write_lin_raw(f, model.head[3])

    print(f"Exported {out} ({out.stat().st_size / (1024*1024):.2f} MB FP16) | val_full={100*ckpt.get('val_full',0):.2f}%")


if __name__ == "__main__":
    main()
