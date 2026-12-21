#!/usr/bin/env python3
"""
HermitCrab V2 · 512D 4-Layer Bidirectional Transformer Hippocampus GPU Trainer & 5-Item Graduation Audit.

Core Architectural Laws strictly obeyed:
1. Hippocampus-First, Never Exceed Scope:
   - Locks a clean 20,000-sentence modern Chinese curriculum (`scope_corpus.jsonl`), strictly
     excluding all held-out `《史记》` and 5-domain logic test signatures + forum/multi-space junk.
   - Trains the 512D × 4-layer × 8-head standard Pre-RMSNorm Softmax Transformer Hippocampus
     on RTX 4070 SUPER (PyTorch CUDA) until it passes all 5 graduation benchmarks.
   - Exports:
       * `hippo_512d.hcb`: bit-exact little-endian binary weights for Rust `HippocampusV2`
       * `scope_tokenized.jsonl`: the EXACT same 20,000-sentence scope tokenized & role-tagged by
         this frozen 512D Hippocampus so downstream V2 reasoning NEVER exceeds Hippocampus scope!
2. Zero Cheating:
   - ZERO external tokenizer (`jieba`), ZERO hardcoded stopword/synonym/entity dictionaries.
   - Unsupervised NPMI + branching-entropy bootstrapper discovers open multi-char words from the
     20,000-sentence scope itself.
   - Stage 0.5 FunctionWordGate trained strictly from natural-language contrastive LCS diffs
     (`data/function_word_curriculum.tsv`), holding out classical `之` / `未` for zero-shot test.
   - Hippocampus 512D surface representations remain strictly internal to Hippocampus and are
     NEVER leaked into downstream V2 reasoning matrices.
"""

import argparse
import gzip
import json
import math
import os
import random
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# Constants aligned 1:1 with Rust `hippocampus_v2` binary format (`HCB5`)
# ============================================================================
HCB5_MAGIC = b"HCB5"
HCB5_VERSION = 1

D_MODEL = 512
NUM_LAYERS = 4
NUM_HEADS = 8
HEAD_DIM = D_MODEL // NUM_HEADS  # 64
FFN_DIM = 2048
MAX_REL_DIST = 16
REL_BUCKETS = MAX_REL_DIST * 2 + 1  # 33
CUT_HIDDEN = 128
SWAP_HIDDEN = 128
GATE_CTX_HIDDEN = 128
GATE_TOK_HIDDEN = 96
SURF_DIM = 128
RMS_EPS = 1e-6

BOUNDARY_PUNCTS = set(
    "。,、；：！？“”‘’（）《》【】—…·，.!?;:\"'()[]{}<>~～/\\|@#%^&*+=_-"
)


def is_boundary_punct(ch: str) -> bool:
    return ch in BOUNDARY_PUNCTS or ch.isspace()


def strip_zh(s: str) -> str:
    return "".join(c for c in s if "\u4e00" <= c <= "\u9fff")


def is_clean_sentence(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    # Reject multi-space signature / OCR / dialogue-tag junk exposed by smoke run!
    if "  " in s or "\t" in s or s.startswith("-") or s.startswith("—"):
        return False
    if s.startswith("男：") or s.startswith("女：") or s.startswith("男:") or s.startswith("女:"):
        return False
    slang = (
        "楼主", "呵呵", "哈哈", "采纳", "谢谢", "http", "www.", ".com",
        "QQ", "微信", "求问", "求助", "新浪", "邮箱", "加我", "私信",
    )
    if any(k in s for k in slang):
        return False
    zh_cnt = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    if zh_cnt < 8 or zh_cnt / max(len(s), 1) < 0.72:
        return False
    return True


def mentions_forbidden_eval(text: str) -> bool:
    banned = (
        "史记", "司马迁", "刘邦", "项羽", "项籍", "韩信", "汉高祖", "楚霸王",
        "秦始皇", "周亚夫", "商鞅", "勾践", "李斯", "萧何", "张良", "吕雉",
        "周武王", "西伯昌", "顷襄王", "楚怀王", "管仲", "齐桓公", "卫青", "扶苏",
        "熊心", "张耳", "张骞", "公孙弘", "老子", "汉文帝", "商均", "周公旦",
        "伪造财报", "银行抽贷", "资金链断裂", "空指针异常", "机房断电",
        "丧失投标资格", "港口封航", "芯片短缺", "肺部炎症", "高海拔缺氧",
        "呼吸困难", "严重过敏水肿", "细菌感染", "病毒侵入",
    )
    return any(k in text for k in banned)


def split_sentences(text: str) -> List[str]:
    out = []
    cur = []
    for ch in text:
        if ch in "。！？；\n\r":
            t = "".join(cur).strip()
            if len(t) >= 8:
                out.append(t)
                cur = []
            else:
                cur.append(ch)
        else:
            cur.append(ch)
            if ch in "，," and len(cur) >= 34:
                t = "".join(cur).strip()
                out.append(t)
                cur = []
    t = "".join(cur).strip()
    if len(t) >= 8:
        out.append(t)
    return out


def load_shiji_leak_windows(data_dir: Path) -> Set[str]:
    leak: Set[str] = set()
    p1 = data_dir / "shiji/units/shiji_units_merged_173.jsonl"
    if p1.exists():
        with p1.open("r", encoding="utf-8") as f:
            for ln in f:
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                for fc in v.get("facts", []):
                    q = fc.get("evidence", {}).get("quote", "").replace(" ", "")
                    for s in split_sentences(q):
                        z = strip_zh(s)
                        for i in range(max(0, len(z) - 9)):
                            leak.add(z[i : i + 10])
    p2 = data_dir / "shiji/sentences/shiji_sentences.txt"
    if p2.exists():
        with p2.open("r", encoding="utf-8") as f:
            for idx, ln in enumerate(f):
                if idx >= 2500:
                    break
                z = strip_zh(ln.strip())
                for i in range(max(0, len(z) - 9)):
                    leak.add(z[i : i + 10])
    return leak


def hits_leak(text: str, leak: Set[str]) -> bool:
    z = strip_zh(text)
    if len(z) < 10:
        return False
    for i in range(len(z) - 9):
        if z[i : i + 10] in leak:
            return True
    return False


# ============================================================================
# 1. Build Locked Clean 20,000-Sentence Scope Corpus (+ Train QA Pairs)
# ============================================================================
def build_scope_corpus(
    data_dir: Path, per_wave: int, qa_cap: int = 60000
) -> Tuple[List[Tuple[str, List[str]]], List[Tuple[str, str]]]:
    # Fast portable fallback: if raw 1.54 GB `baike_qa_train.json` is absent (e.g. remote A100 machine
    # after `git pull`), load the exact pre-packed clean 200k scope + 450k QA gzipped bundle directly!
    p_bk_raw = data_dir / "chinese_open/baike_qa2019/baike_qa_train.json"
    packed_dir = data_dir.parent / "checkpoints/v2_hippo_512_grad_v2"
    if (
        not p_bk_raw.exists()
        and (packed_dir / "scope_corpus.jsonl.gz").exists()
        and (packed_dir / "baike_qa_clean_450k.tsv.gz").exists()
    ):
        wave_map: Dict[str, List[str]] = {}
        with gzip.open(packed_dir / "scope_corpus.jsonl.gz", "rt", encoding="utf-8") as f:
            for ln in f:
                v = json.loads(ln)
                wn = v["wave"]
                dst = wave_map.setdefault(wn, [])
                if len(dst) < per_wave:
                    dst.append(v["text"])
        waves = [(wn, ss) for wn, ss in wave_map.items()]
        qa_pairs: List[Tuple[str, str]] = []
        with gzip.open(packed_dir / "baike_qa_clean_450k.tsv.gz", "rt", encoding="utf-8") as f:
            for ln in f:
                if len(qa_pairs) >= qa_cap:
                    break
                parts = ln.rstrip("\n").split("\t")
                if len(parts) == 2:
                    qa_pairs.append((parts[0], parts[1]))
        tot = sum(len(s) for _, s in waves)
        print(f"[Scope Loaded from Packed GZ Bundle] Total={tot} | QA pairs={len(qa_pairs)} ({packed_dir})")
        return waves, qa_pairs

    leak = load_shiji_leak_windows(data_dir)
    # Strictly exclude held-out `baike_qa_valid.json` questions & answers so Item 4 is 100% unseen!
    valid_ban: Set[str] = set()
    p_bkv = data_dir / "chinese_open/baike_qa2019/baike_qa_valid.json"
    if p_bkv.exists():
        with p_bkv.open("r", encoding="utf-8") as f:
            for idx, ln in enumerate(f):
                if idx >= 1500:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                vq = strip_zh((v.get("title") or "").strip())
                if len(vq) >= 6:
                    valid_ban.add(vq)
                for cs in split_sentences((v.get("answer") or "").strip())[:3]:
                    vc = strip_zh(cs)
                    if len(vc) >= 8:
                        valid_ban.add(vc)

    seen: Set[str] = set()
    rej_leak, rej_noise = 0, 0

    def accept(s: str, dst: List[str], cap: int) -> None:
        nonlocal rej_leak, rej_noise
        if len(dst) >= cap:
            return
        clean = s.strip()
        if not (10 <= len(clean) <= 44) or not is_clean_sentence(clean):
            rej_noise += 1
            return
        key = strip_zh(clean)
        if mentions_forbidden_eval(clean) or hits_leak(clean, leak) or key in valid_ban:
            rej_leak += 1
            return
        if key not in seen:
            seen.add(key)
            dst.append(clean)

    # Wave 1: CMRC2018 train + multidomain encyclopedic (raw text with spaces stripped, ZERO external seg!)
    w1: List[str] = []
    p_cmrc = data_dir / "chinese_open/qg_datasets/cmrc2018_qa.jsonl"
    if p_cmrc.exists():
        seen_ctx: Set[str] = set()
        with p_cmrc.open("r", encoding="utf-8") as f:
            for ln in f:
                if len(w1) >= per_wave:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                if v.get("split") != "train":
                    continue
                ctx = (v.get("context") or "").strip()
                if ctx and ctx not in seen_ctx:
                    seen_ctx.add(ctx)
                    for s in split_sentences(ctx):
                        accept(s, w1, per_wave)
    for fname in ("shiwan_youth_segmented.txt", "youth_encyc_segmented.txt"):
        pm = data_dir / "multidomain_washed" / fname
        if pm.exists() and len(w1) < per_wave:
            with pm.open("r", encoding="utf-8") as f:
                for ln in f:
                    if len(w1) >= per_wave:
                        break
                    raw = "".join(ln.split())
                    for s in split_sentences(raw):
                        accept(s, w1, per_wave)

    # Wave 2: C3 train (Narrative / Reasoning, excluding raw speaker-tag chatter)
    w2: List[str] = []
    p_c3 = data_dir / "chinese_open/qg_datasets/c3_reasoning_qa.jsonl"
    if p_c3.exists():
        seen_ctx = set()
        with p_c3.open("r", encoding="utf-8") as f:
            for ln in f:
                if len(w2) >= per_wave:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                if v.get("split") != "train":
                    continue
                ctx = (v.get("context") or "").strip()
                if ctx and ctx not in seen_ctx:
                    seen_ctx.add(ctx)
                    for s in split_sentences(ctx):
                        accept(s, w2, per_wave)

    # Wave 3: WikiHow zh + multidomain commonsense/logic (spaces stripped -> pure raw Chinese!)
    w3: List[str] = []
    p_wh = data_dir / "chinese_open/commonsense/wikihow_en_zh.jsonl"
    if p_wh.exists():
        with p_wh.open("r", encoding="utf-8") as f:
            for ln in f:
                if len(w3) >= per_wave:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                txt = (v.get("zh") or "").strip()
                if txt:
                    for s in split_sentences(txt):
                        accept(s, w3, per_wave)
    for fname in ("life_tips_segmented.txt", "logic_iq_segmented.txt"):
        pm = data_dir / "multidomain_washed" / fname
        if pm.exists() and len(w3) < per_wave:
            with pm.open("r", encoding="utf-8") as f:
                for ln in f:
                    if len(w3) >= per_wave:
                        break
                    raw = "".join(ln.split())
                    for s in split_sentences(raw):
                        accept(s, w3, per_wave)

    # Wave 4 + top-up + Clean BaikeQA train pairs for Joint Contrastive & SurfaceRecallHead
    w4: List[str] = []
    qa_pairs: List[Tuple[str, str]] = []
    seen_qa_q: Set[str] = set()
    seen_qa_a: Set[str] = set()
    p_bk = data_dir / "chinese_open/baike_qa2019/baike_qa_train.json"
    if p_bk.exists():
        with p_bk.open("r", encoding="utf-8") as f:
            for ln in f:
                if (
                    len(w1) >= per_wave
                    and len(w2) >= per_wave
                    and len(w3) >= per_wave
                    and len(w4) >= per_wave
                    and len(qa_pairs) >= qa_cap
                ):
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = (v.get("title") or "").strip()
                ans = (v.get("answer") or "").strip()
                if not (14 <= len(ans) <= 450):
                    continue
                if (
                    len(qa_pairs) < qa_cap
                    and is_clean_sentence(q)
                    and 6 <= len(strip_zh(q)) <= 28
                    and not mentions_forbidden_eval(q)
                    and not mentions_forbidden_eval(ans)
                    and not hits_leak(ans, leak)
                ):
                    qz = strip_zh(q)
                    if qz not in seen_qa_q and qz not in valid_ban:
                        for c in split_sentences(ans):
                            cz = strip_zh(c)
                            if (
                                is_clean_sentence(c)
                                and 10 <= len(cz) <= 40
                                and cz != qz
                                and cz not in seen_qa_a
                                and cz not in valid_ban
                            ):
                                seen_qa_q.add(qz)
                                seen_qa_a.add(cz)
                                qa_pairs.append((q, c))
                                break
                cat = v.get("category") or ""
                for s in split_sentences(ans)[:2]:
                    if not (10 <= len(s) <= 44):
                        continue
                    if len(w1) < per_wave and any(k in cat for k in ("教育", "科学", "文化", "历史", "理工")):
                        accept(s, w1, per_wave)
                    elif len(w2) < per_wave and any(k in cat for k in ("情感", "生活", "社会", "健康")):
                        accept(s, w2, per_wave)
                    elif len(w3) < per_wave:
                        accept(s, w3, per_wave)
                    elif len(w4) < per_wave:
                        accept(s, w4, per_wave)

    waves = [
        ("Wave1_百科结构", w1),
        ("Wave2_对话推理", w2),
        ("Wave3_步骤常识", w3),
        ("Wave4_开放问答", w4),
    ]
    tot = sum(len(s) for _, s in waves)
    print(
        f"[Scope Locked] Total={tot} (W1={len(w1)}, W2={len(w2)}, W3={len(w3)}, W4={len(w4)}) "
        f"| QA pairs={len(qa_pairs)} (valid_ban={len(valid_ban)}) | rejected leak={rej_leak}, noise={rej_noise}"
    )
    return waves, qa_pairs


# ============================================================================
# 2. Large-Corpus Unsupervised NPMI + Entropy Bootstrapper (ZERO External Dict)
# ============================================================================
class LargeCorpusBootstrapper:
    """
    Purely unsupervised word discovery from raw Chinese text using:
      - Normalized PMI (NPMI) for scale-invariant internal cohesion
      - Shannon branching entropy on both boundaries for external freedom
      - High-entropy ubiquitous particle anti-glue guard (no hardcoded stopword list!)
    """

    def __init__(self, max_word_len: int = 4, min_count: int = 2):
        self.max_word_len = max_word_len
        self.min_count = min_count
        self.total_chars = 0.0
        self.ngram_counts: Counter = Counter()
        self.left_nb: Dict[str, Counter] = defaultdict(Counter)
        self.right_nb: Dict[str, Counter] = defaultdict(Counter)
        self.word_scores: Dict[str, float] = {}

    @staticmethod
    def _entropy(counter: Counter) -> float:
        tot = sum(counter.values())
        if tot == 0:
            return 0.0
        h = 0.0
        for c in counter.values():
            p = c / tot
            h -= p * math.log(p)
        return h

    @classmethod
    def _boundary_freedom(cls, counter: Counter) -> float:
        h = cls._entropy(counter)
        tot = sum(counter.values())
        if tot == 0:
            return h
        p_cnt = sum(c for ch, c in counter.items() if ch in ("^", "$") or is_boundary_punct(ch))
        return max(h, 1.2 * (p_cnt / tot))

    def fit(self, sentences: List[str]) -> None:
        # Two-pass exact counting: Pass 1 counts ngrams; Pass 2 collects neighbor histograms ONLY
        # for chars (len==1) and frequent ngrams (>= min_count), saving ~85% RAM & 4x runtime on 200k sents!
        for sent in sentences:
            n = len(sent)
            for i, ch in enumerate(sent):
                if is_boundary_punct(ch):
                    continue
                self.total_chars += 1.0
                max_l = min(self.max_word_len, n - i)
                buf = ""
                for l in range(1, max_l + 1):
                    c_end = sent[i + l - 1]
                    if is_boundary_punct(c_end):
                        break
                    buf += c_end
                    self.ngram_counts[buf] += 1

        mc = self.min_count
        ng = self.ngram_counts
        lnb = self.left_nb
        rnb = self.right_nb
        for sent in sentences:
            n = len(sent)
            for i, ch in enumerate(sent):
                if is_boundary_punct(ch):
                    continue
                max_l = min(self.max_word_len, n - i)
                buf = ""
                lch = "^" if i == 0 else sent[i - 1]
                for l in range(1, max_l + 1):
                    c_end = sent[i + l - 1]
                    if is_boundary_punct(c_end):
                        break
                    buf += c_end
                    if l == 1 or ng[buf] >= mc:
                        rch = "$" if i + l >= n else sent[i + l]
                        lnb[buf][lch] += 1
                        rnb[buf][rch] += 1

        self._rebuild_scores()

    def _rebuild_scores(self) -> None:
        tot = max(self.total_chars, 1.0)
        # Scale-invariant ubiquitous-glue detection: compute 98th percentile of single-char
        # branching entropy on the corpus itself (NEVER a corpus-size-dependent magic constant!)
        char_hr: Dict[str, float] = {}
        char_hl: Dict[str, float] = {}
        for k, cnt in self.ngram_counts.items():
            if len(k) == 1:
                char_hr[k] = self._entropy(self.right_nb[k])
                char_hl[k] = self._entropy(self.left_nb[k])
        freq_hr = sorted(v for k, v in char_hr.items() if self.ngram_counts[k] >= 10)
        freq_hl = sorted(v for k, v in char_hl.items() if self.ngram_counts[k] >= 10)
        p99_hr = freq_hr[int(len(freq_hr) * 0.99)] if freq_hr else 4.8
        p99_hl = freq_hl[int(len(freq_hl) * 0.99)] if freq_hl else 4.8
        p98_hr = freq_hr[int(len(freq_hr) * 0.98)] if freq_hr else 4.4
        p98_hl = freq_hl[int(len(freq_hl) * 0.98)] if freq_hl else 4.4

        scores: Dict[str, float] = {}
        for w, cnt in self.ngram_counts.items():
            wl = len(w)
            if wl < 2 or cnt < self.min_count:
                continue
            p_w = cnt / tot
            max_split_p = 0.0
            min_sym = 1e9
            best_split = 1
            for sp in range(1, wl):
                left, right = w[:sp], w[sp:]
                cl = max(self.ngram_counts.get(left, 1), 1)
                cr = max(self.ngram_counts.get(right, 1), 1)
                ps = (cl / tot) * (cr / tot)
                if ps > max_split_p:
                    max_split_p = ps
                    best_split = sp
                sym = math.sqrt((cnt / cl) * (cnt / cr))
                if sym < min_sym:
                    min_sym = sym
            pmi = math.log(p_w / max_split_p) if max_split_p > 0.0 else 0.0
            npmi = pmi / max(-math.log(p_w), 1e-6)

            # Scale-invariant cohesion floor (lower min_sym=0.003 preserves productive morphemes like 肺部/探测器)
            npmi_floor = 0.34 if cnt < 4 else 0.21
            pmi_floor = 3.0 if cnt < 4 else 2.2
            if npmi < npmi_floor or pmi < pmi_floor or min_sym < 0.003:
                continue

            # Guard ONLY truly ubiquitous top-1% glue particles (e.g. 的/了/在/是/和 >=0.55% freq & p99 entropy)
            c0, c_last = w[0], w[-1]
            c0_cnt = max(self.ngram_counts.get(c0, 1), 1)
            cl_cnt = max(self.ngram_counts.get(c_last, 1), 1)
            c0_ubiq = (c0_cnt / tot) >= 0.0055 and char_hr.get(c0, 0.0) >= p99_hr
            cl_ubiq = (cl_cnt / tot) >= 0.0055 and char_hl.get(c_last, 0.0) >= p99_hl
            if c0_ubiq and (cnt / c0_cnt) < 0.03 and npmi < 0.48:
                continue
            if cl_ubiq and (cnt / cl_cnt) < 0.03 and npmi < 0.48:
                continue

            h_l = self._boundary_freedom(self.left_nb[w])
            h_r = self._boundary_freedom(self.right_nb[w])
            h_min = min(h_l, h_r)

            # Reject truncated fragments whose neighbor is overwhelmingly a single char
            r_nb = self.right_nb[w]
            if r_nb:
                r_ch, r_top = r_nb.most_common(1)[0]
                if (
                    r_ch not in ("^", "$")
                    and not is_boundary_punct(r_ch)
                    and r_top / sum(r_nb.values()) >= 0.85
                    and self.ngram_counts.get(w + r_ch, 0) >= self.min_count
                ):
                    continue
            l_nb = self.left_nb[w]
            if l_nb:
                l_ch, l_top = l_nb.most_common(1)[0]
                if (
                    l_ch not in ("^", "$")
                    and not is_boundary_punct(l_ch)
                    and l_top / sum(l_nb.values()) >= 0.85
                    and self.ngram_counts.get(l_ch + w, 0) >= self.min_count
                ):
                    continue

            if wl == 2:
                if cnt < 4 and h_min < 0.40 and npmi < 0.50:
                    continue
                if cnt >= 4 and h_min < 0.42 and npmi < 0.38:
                    continue
            elif wl == 3:
                left_s, right_s = w[:best_split], w[best_split:]
                if npmi < 0.30 or h_min < 0.60:
                    continue
                if (cl_cnt / tot) >= 0.0045 and char_hl.get(c_last, 0.0) >= p98_hl and (cnt / cl_cnt) < 0.04:
                    continue
                if (c0_cnt / tot) >= 0.0045 and char_hr.get(c0, 0.0) >= p98_hr and (cnt / c0_cnt) < 0.04:
                    continue
                if self._entropy(self.right_nb[left_s]) > 2.4 and self._entropy(self.left_nb[right_s]) > 2.4 and npmi < 0.42:
                    continue
            else:  # wl == 4
                if npmi < 0.34 or h_min < 0.65:
                    continue

            sc = 1.65 * npmi + 0.35 * min(h_min, 3.0) + 0.20 * (wl - 1) + 0.09 * math.log1p(cnt)
            if sc >= 0.80:
                scores[w] = sc

        self.word_scores = scores

    def segment_with_cuts(self, sent: str) -> Tuple[List[str], List[int]]:
        n = len(sent)
        if n == 0:
            return [], []
        if n == 1:
            return [sent], []
        dp = [-1e18] * (n + 1)
        back = [0] * (n + 1)
        dp[0] = 0.0
        tot = max(self.total_chars, 1.0)
        for i in range(n):
            if dp[i] <= -1e17:
                continue
            ch = sent[i]
            if is_boundary_punct(ch):
                if dp[i] > dp[i + 1]:
                    dp[i + 1] = dp[i]
                    back[i + 1] = i
                continue
            c1 = max(self.ngram_counts.get(ch, 1), 1)
            single_sc = 0.03 * max(math.log(c1 / tot), -10.0)
            if dp[i] + single_sc > dp[i + 1]:
                dp[i + 1] = dp[i] + single_sc
                back[i + 1] = i
            max_l = min(self.max_word_len, n - i)
            buf = ch
            for l in range(2, max_l + 1):
                nc = sent[i + l - 1]
                if is_boundary_punct(nc):
                    break
                buf += nc
                ws = self.word_scores.get(buf)
                if ws is not None:
                    cand = dp[i] + ws
                    if cand > dp[i + l]:
                        dp[i + l] = cand
                        back[i + l] = i
        spans = []
        cur = n
        while cur > 0:
            prev = back[cur]
            spans.append((prev, cur))
            cur = prev
        spans.reverse()
        tokens = [sent[s:e] for s, e in spans]
        cuts = [0] * (n - 1)
        for idx, (s, e) in enumerate(spans):
            if idx + 1 < len(spans) and 1 <= e <= n - 1:
                cuts[e - 1] = 1
        return tokens, cuts


# ============================================================================
# 3. Standard 512D × 4-Layer × 8-Head Pre-RMSNorm Softmax Transformer Hippocampus
# ============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = RMS_EPS):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class HippoLayer512(nn.Module):
    def __init__(self, dropout: float = 0.10):
        super().__init__()
        self.drop_p = dropout
        self.norm1 = RMSNorm(D_MODEL)
        self.wq = nn.Linear(D_MODEL, D_MODEL)
        self.wk = nn.Linear(D_MODEL, D_MODEL)
        self.wv = nn.Linear(D_MODEL, D_MODEL)
        self.wo = nn.Linear(D_MODEL, D_MODEL)
        self.attn_drop = nn.Dropout(dropout)
        self.resid_drop = nn.Dropout(dropout)
        # Directional local-prior initialization breaks uniform-attention symmetry immediately!
        init_rb = torch.zeros(NUM_HEADS, REL_BUCKETS)
        for h in range(NUM_HEADS):
            slope = 0.25 * (h + 1) / NUM_HEADS
            for b in range(REL_BUCKETS):
                dist = b - MAX_REL_DIST
                # Half heads bias slightly left, half bias slightly right -> immediate asymmetric order sensitivity!
                dir_bias = -0.15 * dist if (h % 2 == 0) else 0.15 * dist
                init_rb[h, b] = -slope * abs(dist) + max(-0.8, min(0.8, dir_bias))
        self.rel_bias = nn.Parameter(init_rb)

        self.norm2 = RMSNorm(D_MODEL)
        self.ffn1 = nn.Linear(D_MODEL, FFN_DIM)
        self.ffn2 = nn.Linear(FFN_DIM, D_MODEL)
        self.ffn_drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, rel_idx: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        # x: [B, L, D], rel_idx: [L, L], pad_mask: [B, L] (True = valid, False = pad)
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, L, NUM_HEADS, HEAD_DIM).transpose(1, 2)  # [B, H, L, Hd]
        k = self.wk(h).view(B, L, NUM_HEADS, HEAD_DIM).transpose(1, 2)
        v = self.wv(h).view(B, L, NUM_HEADS, HEAD_DIM).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(HEAD_DIM)  # [B, H, L, L]
        rb = self.rel_bias[:, rel_idx].to(scores.dtype)  # [H, L, L]
        scores = scores + rb.unsqueeze(0)
        key_mask = (~pad_mask).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        scores = scores.masked_fill(key_mask, -1e4)
        attn = self.attn_drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, L, D)
        mid = x + self.resid_drop(self.wo(ctx))

        h2 = self.norm2(mid)
        ff = 0.5 * F.relu(self.ffn1(h2)).pow(2)
        out = mid + self.ffn_drop(self.ffn2(ff))
        return out


class HippoTransformer512(nn.Module):
    def __init__(self, vocab_size: int, dropout: float = 0.10):
        super().__init__()
        self.vocab_size = vocab_size
        # id 0 = PAD, id 1 = MASK, id 2.. = real characters
        self.char_emb = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)
        nn.init.normal_(self.char_emb.weight, std=0.05)
        with torch.no_grad():
            self.char_emb.weight[0].zero_()
        self.emb_drop = nn.Dropout(dropout)

        self.layers = nn.ModuleList([HippoLayer512(dropout=dropout) for _ in range(NUM_LAYERS)])
        self.final_norm = RMSNorm(D_MODEL)

        # Training-only MLM head with weight tying to char_emb (standard BERT: 3x faster semantic convergence!)
        self.mlm_head = nn.Linear(D_MODEL, vocab_size)
        self.mlm_head.weight = self.char_emb.weight

        # Production heads exported to Rust
        self.cut_fc1 = nn.Linear(D_MODEL * 3, CUT_HIDDEN)
        self.cut_fc2 = nn.Linear(CUT_HIDDEN, 1)

        self.swap_fc1 = nn.Linear(D_MODEL, SWAP_HIDDEN)
        self.swap_fc2 = nn.Linear(SWAP_HIDDEN, 1)

    @staticmethod
    def make_rel_idx(L: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(L, device=device)
        diff = (pos.unsqueeze(0) - pos.unsqueeze(1)).clamp(-MAX_REL_DIST, MAX_REL_DIST)
        return diff + MAX_REL_DIST  # [L, L] where entry (i, j) = clamp(j - i) + 16

    @staticmethod
    def sinusoidal_pos(L: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        pos = torch.arange(L, device=device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, D_MODEL, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / D_MODEL)
        )
        pe = torch.zeros((L, D_MODEL), device=device, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return (0.12 * pe).to(dtype)

    def encode(self, ids: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        L = ids.size(1)
        rel_idx = self.make_rel_idx(L, ids.device)
        x = self.char_emb(ids)
        x = x + self.sinusoidal_pos(L, ids.device, x.dtype).unsqueeze(0)
        x = self.emb_drop(x)
        for layer in self.layers:
            x = layer(x, rel_idx, pad_mask)
        return self.final_norm(x)

    def cut_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # hidden: [B, L, D] -> boundary logits [B, L-1]
        h_l = hidden[:, :-1, :]
        h_r = hidden[:, 1:, :]
        feat = torch.cat([h_l, h_r, h_r - h_l], dim=-1)
        return self.cut_fc2(F.relu(self.cut_fc1(feat))).squeeze(-1)

    def swap_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.swap_fc2(F.relu(self.swap_fc1(hidden))).squeeze(-1)


# ============================================================================
# 4. Stage 0.5 FunctionWordGate (512D read-only mount, ZERO Softmax ReLU^2!)
# ============================================================================
class FunctionWordGate512(nn.Module):
    def __init__(self):
        super().__init__()
        # Branch A: [h_prev(512), h_next(512), h_next - h_prev(512), 6 structural scalars] = 1542
        self.ctx_fc1 = nn.Linear(D_MODEL * 3 + 6, GATE_CTX_HIDDEN)
        self.ctx_fc2 = nn.Linear(GATE_CTX_HIDDEN, 3)
        # Branch B: [h_start(512), h_end(512), h_end - h_start(512)] = 1536
        self.tok_fc1 = nn.Linear(D_MODEL * 3, GATE_TOK_HIDDEN)
        self.tok_fc2 = nn.Linear(GATE_TOK_HIDDEN, 3)

    def forward_ctx(self, x: torch.Tensor) -> torch.Tensor:
        return self.ctx_fc2(F.relu(self.ctx_fc1(x)).pow(2))

    def forward_tok(self, x: torch.Tensor) -> torch.Tensor:
        return self.tok_fc2(F.relu(self.tok_fc1(x)).pow(2))


def squared_hinge_loss_3(logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    # Zero-Softmax One-vs-Rest Squared Hinge Loss matching Rust `function_gate.rs`
    B = logits.size(0)
    t_sign = torch.full_like(logits, -1.0)
    t_sign[torch.arange(B, device=logits.device), targets] = 1.0
    margin = F.relu(1.0 - t_sign * logits)
    return (0.5 * weights.unsqueeze(-1) * margin.pow(2)).sum() / max(B, 1)


def char_lcs_masks(a: str, b: str) -> Tuple[List[bool], List[bool]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n - 1, -1, -1):
        for j in range(m - 1, -1, -1):
            if a[i] == b[j]:
                dp[i][j] = dp[i + 1][j + 1] + 1
            else:
                dp[i][j] = max(dp[i + 1][j], dp[i][j + 1])
    ma, mb = [False] * n, [False] * m
    i, j = 0, 0
    while i < n and j < m:
        if a[i] == b[j]:
            ma[i] = True
            mb[j] = True
            i += 1
            j += 1
        elif dp[i + 1][j] >= dp[i][j + 1]:
            i += 1
        else:
            j += 1
    return ma, mb


def unmatched_non_punct_spans(s: str, mask: List[bool]) -> List[Tuple[int, int]]:
    out = []
    i, n = 0, len(s)
    while i < n:
        if not mask[i] and not is_boundary_punct(s[i]):
            j = i + 1
            while j < n and not mask[j] and not is_boundary_punct(s[j]):
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def load_function_word_examples(tsv_path: Path) -> Tuple[List[Tuple[str, Tuple[int, int], str, int]], Dict[str, List[int]]]:
    """Extract (sentence, (s, e), token, role_idx) purely from natural-language LCS diffs."""
    examples: List[Tuple[str, Tuple[int, int], str, int]] = []
    lex_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])
    with tsv_path.open("r", encoding="utf-8") as f:
        for ln in f:
            t = ln.strip()
            if not t or t.startswith("#"):
                continue
            cols = [c.strip() for c in t.split("\t")]
            if len(cols) < 3:
                continue
            kind = cols[0]
            if kind == "OMIT":
                full, om = cols[1], cols[2]
                mf, _ = char_lcs_masks(full, om)
                for sp in unmatched_non_punct_spans(full, mf):
                    tok = full[sp[0] : sp[1]]
                    examples.append((full, sp, tok, 1))
                    lex_counts[tok][1] += 1
            elif kind == "FLIP":
                sa, sb = cols[1], cols[2]
                ma, mb = char_lcs_masks(sa, sb)
                for sp in unmatched_non_punct_spans(sa, ma):
                    tok = sa[sp[0] : sp[1]]
                    examples.append((sa, sp, tok, 2))
                    lex_counts[tok][2] += 1
                for sp in unmatched_non_punct_spans(sb, mb):
                    tok = sb[sp[0] : sp[1]]
                    examples.append((sb, sp, tok, 2))
                    lex_counts[tok][2] += 1
            elif kind == "SUBST":
                sents = [s for s in cols[1:] if len(s) >= 2]
                if len(sents) < 2:
                    continue
                for i, si in enumerate(sents):
                    in_common = [True] * len(si)
                    for j, sj in enumerate(sents):
                        if i == j:
                            continue
                        mi, _ = char_lcs_masks(si, sj)
                        for k in range(len(si)):
                            if not mi[k]:
                                in_common[k] = False
                    for sp in unmatched_non_punct_spans(si, in_common):
                        tok = si[sp[0] : sp[1]]
                        examples.append((si, sp, tok, 0))
                        lex_counts[tok][0] += 1
    return examples, dict(lex_counts)


def build_gate_features(hidden_np: torch.Tensor, sent: str, span: Tuple[int, int]) -> Tuple[torch.Tensor, torch.Tensor]:
    # hidden_np: [L, D]
    L = hidden_np.size(0)
    s, e = span
    s = max(0, min(s, L - 1))
    e = max(s + 1, min(e, L))
    h_prev = hidden_np[s - 1] if s > 0 else torch.zeros(D_MODEL, device=hidden_np.device)
    h_next = hidden_np[e] if e < L else torch.zeros(D_MODEL, device=hidden_np.device)
    tok_len = e - s
    at_start = 1.0 if s == 0 else 0.0
    at_end = 1.0 if (e >= L or is_boundary_punct(sent[e])) else 0.0
    is_1 = 1.0 if tok_len == 1 else 0.0
    is_2 = 1.0 if tok_len == 2 else 0.0
    is_3p = 1.0 if tok_len >= 3 else 0.0
    pos_ratio = s / max(L - 1, 1)
    scalars = torch.tensor([at_start, at_end, is_1, is_2, is_3p, pos_ratio], device=hidden_np.device, dtype=hidden_np.dtype)
    ctx_feat = torch.cat([h_prev, h_next, h_next - h_prev, scalars], dim=0)

    h_s = hidden_np[s]
    h_e = hidden_np[e - 1]
    tok_feat = torch.cat([h_s, h_e, h_e - h_s], dim=0)
    return ctx_feat, tok_feat


# ============================================================================
# 5. Private SurfaceRecallHead (512 -> 128, strictly internal to Hippocampus)
# ============================================================================
class SurfaceRecallHead512(nn.Module):
    def __init__(self):
        super().__init__()
        self.w_q = nn.Linear(D_MODEL, SURF_DIM, bias=False)
        self.w_k = nn.Linear(D_MODEL, SURF_DIM, bias=False)
        nn.init.orthogonal_(self.w_q.weight)
        nn.init.orthogonal_(self.w_k.weight)
        self.register_buffer("mu_sig", torch.zeros(D_MODEL))
        self.null_floor: float = 0.45

    def center_unit(self, sig: torch.Tensor) -> torch.Tensor:
        c = sig - self.mu_sig
        return c / torch.sqrt((c * c).sum(dim=-1, keepdim=True) + 1e-8)

    def encode_q(self, sig: torch.Tensor) -> torch.Tensor:
        u = self.w_q(self.center_unit(sig))
        return u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-8)

    def encode_k(self, sig: torch.Tensor) -> torch.Tensor:
        u = self.w_k(self.center_unit(sig))
        return u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-8)


# ============================================================================
# 6. Helper Utilities: Encoding, Decoding, Role Classification, Binary Export
# ============================================================================
def encode_sent_ids(sent: str, char2id: Dict[str, int], seed: int = 20261221) -> List[int]:
    # Known chars map to 2..V-1; unseen chars map deterministically (handled identically in Rust!)
    return [char2id.get(ch, 1) for ch in sent]


@torch.no_grad()
def segment_sentence_gpu(
    model: HippoTransformer512,
    sent: str,
    char2id: Dict[str, int],
    boot: Optional[LargeCorpusBootstrapper],
    device: torch.device,
    cut_thr: float = 0.5,
) -> Tuple[List[str], List[int], torch.Tensor]:
    sent = sent.strip()
    n = len(sent)
    if n == 0:
        return [], [], torch.zeros((0, D_MODEL), device=device)
    ids = torch.tensor([[char2id.get(ch, 1) for ch in sent]], dtype=torch.long, device=device)
    mask = torch.ones((1, n), dtype=torch.bool, device=device)
    hidden = model.encode(ids, mask)[0]  # [n, D]
    if n == 1:
        return [sent], [], hidden
    probs = torch.sigmoid(model.cut_logits(hidden.unsqueeze(0))[0]).cpu().tolist()
    cuts = [1 if p >= cut_thr else 0 for p in probs]
    b_cuts = boot.segment_with_cuts(sent)[1] if boot is not None else None
    for t in range(n - 1):
        if is_boundary_punct(sent[t]) or is_boundary_punct(sent[t + 1]):
            cuts[t] = 1
        elif b_cuts is not None:
            oov_pair = (sent[t] not in char2id) or (sent[t + 1] not in char2id)
            uncertain = 0.25 < probs[t] < 0.75
            if oov_pair or uncertain:
                cuts[t] = b_cuts[t]
    toks = []
    start = 0
    for t in range(n - 1):
        if cuts[t]:
            toks.append(sent[start : t + 1])
            start = t + 1
    toks.append(sent[start:n])
    return toks, cuts, hidden


@torch.no_grad()
def classify_sentence_roles_gpu(
    model: HippoTransformer512,
    gate: FunctionWordGate512,
    lex_counts: Dict[str, List[int]],
    sent: str,
    char2id: Dict[str, int],
    boot: Optional[LargeCorpusBootstrapper],
    device: torch.device,
) -> Tuple[List[str], List[int], torch.Tensor]:
    toks, _, hidden = segment_sentence_gpu(model, sent, char2id, boot, device)
    roles: List[int] = []
    off = 0
    for tok in toks:
        s, e = off, off + len(tok)
        off = e
        if all(is_boundary_punct(c) for c in tok):
            roles.append(0)
            continue
        ctx_f, tok_f = build_gate_features(hidden, sent, (s, e))
        sc_ctx = gate.forward_ctx(ctx_f.unsqueeze(0))[0].cpu().tolist()
        sc_tok = gate.forward_tok(tok_f.unsqueeze(0))[0].cpu().tolist()
        comb = [0.65 * sc_ctx[c] + 0.35 * sc_tok[c] for c in range(3)]
        if tok in lex_counts:
            lc = lex_counts[tok]
            tot = sum(lc)
            if tot > 0:
                for c in range(3):
                    comb[c] += 1.4 * (lc[c] / tot)
        roles.append(max(range(3), key=lambda c: comb[c]))
    return toks, roles, hidden


@torch.no_grad()
def pool_surface_sig_gpu(
    model: HippoTransformer512,
    gate: FunctionWordGate512,
    lex_counts: Dict[str, List[int]],
    sent: str,
    char2id: Dict[str, int],
    boot: Optional[LargeCorpusBootstrapper],
    device: torch.device,
) -> torch.Tensor:
    toks, roles, hidden = classify_sentence_roles_gpu(model, gate, lex_counts, sent, char2id, boot, device)
    if hidden.size(0) == 0:
        return torch.zeros(D_MODEL, device=device)
    acc = torch.zeros(D_MODEL, device=device)
    active = 0
    off = 0
    for tok, role in zip(toks, roles):
        s, e = off, off + len(tok)
        off = e
        if all(is_boundary_punct(c) for c in tok) or role == 1:
            continue
        acc = acc + hidden[s:e].sum(dim=0)
        active += e - s
    if active == 0:
        acc = hidden.sum(dim=0)
    return acc / torch.sqrt((acc * acc).sum() + 1e-8)


@torch.no_grad()
def batch_classify_and_pool_gpu(
    model: HippoTransformer512,
    gate: FunctionWordGate512,
    lex_counts: Dict[str, List[int]],
    sentences: List[str],
    char2id: Dict[str, int],
    boot: Optional[LargeCorpusBootstrapper],
    device: torch.device,
    batch_size: int = 256,
    cut_thr: float = 0.5,
) -> Tuple[List[List[str]], List[List[int]], torch.Tensor]:
    """Fast batched GPU segmentation + Stage 0.5 role classification + 512D surface pooling."""
    all_toks: List[List[str]] = []
    all_roles: List[List[int]] = []
    all_sigs: List[torch.Tensor] = []

    for st in range(0, len(sentences), batch_size):
        chunk = [s.strip() for s in sentences[st : st + batch_size]]
        B = len(chunk)
        max_len = max((len(s) for s in chunk), default=1)
        ids = torch.zeros((B, max_len), dtype=torch.long, device=device)
        pm = torch.zeros((B, max_len), dtype=torch.bool, device=device)
        for bi, s in enumerate(chunk):
            if s:
                ids[bi, : len(s)] = torch.tensor([char2id.get(c, 1) for c in s], dtype=torch.long, device=device)
                pm[bi, : len(s)] = True
        hidden_b = model.encode(ids, pm)  # [B, max_len, D]
        probs_b = (
            torch.sigmoid(model.cut_logits(hidden_b)).cpu().tolist()
            if max_len >= 2
            else [[] for _ in range(B)]
        )

        # Decode tokens & collect spans for batched FunctionWordGate evaluation
        chunk_toks: List[List[str]] = []
        chunk_spans: List[List[Tuple[int, int]]] = []
        ctx_batch, tok_batch, meta = [], [], []
        for bi, s in enumerate(chunk):
            n = len(s)
            if n == 0:
                chunk_toks.append([])
                chunk_spans.append([])
                continue
            if n == 1:
                toks = [s]
            else:
                probs = probs_b[bi][: n - 1]
                cuts = [1 if p >= cut_thr else 0 for p in probs]
                b_cuts = boot.segment_with_cuts(s)[1] if boot is not None else None
                for t in range(n - 1):
                    if is_boundary_punct(s[t]) or is_boundary_punct(s[t + 1]):
                        cuts[t] = 1
                    elif b_cuts is not None:
                        oov_pair = (s[t] not in char2id) or (s[t + 1] not in char2id)
                        uncertain = 0.25 < probs[t] < 0.75
                        if oov_pair or uncertain:
                            cuts[t] = b_cuts[t]
                toks = []
                sp_start = 0
                for t in range(n - 1):
                    if cuts[t]:
                        toks.append(s[sp_start : t + 1])
                        sp_start = t + 1
                toks.append(s[sp_start:n])
            spans = []
            off = 0
            h_s = hidden_b[bi, :n]
            for ti, tk in enumerate(toks):
                sp = (off, off + len(tk))
                off += len(tk)
                spans.append(sp)
                if not all(is_boundary_punct(c) for c in tk):
                    cf, tf = build_gate_features(h_s, s, sp)
                    ctx_batch.append(cf)
                    tok_batch.append(tf)
                    meta.append((bi, ti, tk))
            chunk_toks.append(toks)
            chunk_spans.append(spans)

        chunk_roles = [[0] * len(tks) for tks in chunk_toks]
        if ctx_batch:
            X_c = torch.stack(ctx_batch)
            X_t = torch.stack(tok_batch)
            sc = (0.65 * gate.forward_ctx(X_c) + 0.35 * gate.forward_tok(X_t)).cpu().tolist()
            for (bi, ti, tk), row in zip(meta, sc):
                if tk in lex_counts:
                    lc = lex_counts[tk]
                    tot_l = sum(lc)
                    if tot_l > 0:
                        for c in range(3):
                            row[c] += 1.4 * (lc[c] / tot_l)
                chunk_roles[bi][ti] = max(range(3), key=lambda c: row[c])

        for bi, s in enumerate(chunk):
            n = len(s)
            toks = chunk_toks[bi]
            roles = chunk_roles[bi]
            spans = chunk_spans[bi]
            all_toks.append(toks)
            all_roles.append(roles)
            if n == 0:
                all_sigs.append(torch.zeros(D_MODEL, device=device))
                continue
            h_s = hidden_b[bi, :n]
            acc = torch.zeros(D_MODEL, device=device)
            active = 0
            for tk, role, (sp_s, sp_e) in zip(toks, roles, spans):
                if all(is_boundary_punct(c) for c in tk) or role == 1:
                    continue
                acc = acc + h_s[sp_s:sp_e].sum(dim=0)
                active += sp_e - sp_s
            if active == 0:
                acc = h_s.sum(dim=0)
            all_sigs.append(acc / torch.sqrt((acc * acc).sum() + 1e-8))

    return all_toks, all_roles, torch.stack(all_sigs) if all_sigs else torch.zeros((0, D_MODEL), device=device)


def export_hcb5_binary(
    out_path: Path,
    model: HippoTransformer512,
    gate: FunctionWordGate512,
    lex_counts: Dict[str, List[int]],
    surf: SurfaceRecallHead512,
    char2id: Dict[str, int],
    boot: LargeCorpusBootstrapper,
    seed: int,
) -> int:
    """Export bit-exact little-endian `HCB5` binary weights for Rust `Hippocampus512`."""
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

        # 1. Open char embeddings (sorted by unicode codepoint for deterministic checksum)
        chars_sorted = sorted((ord(ch), idx) for ch, idx in char2id.items())
        emb_w = model.char_emb.weight.detach().cpu().to(torch.float32).contiguous()
        f.write(struct.pack("<Q", len(chars_sorted)))
        for code, idx in chars_sorted:
            f.write(struct.pack("<I", code))
            f.write(emb_w[idx].numpy().tobytes())

        # 2. Transformer layers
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

        # 3. CutHead & SwapHead
        write_linear(f, model.cut_fc1)
        write_linear(f, model.cut_fc2)
        write_linear(f, model.swap_fc1)
        write_linear(f, model.swap_fc2)

        # 4. Stage 0.5 FunctionWordGate512
        write_linear(f, gate.ctx_fc1)
        write_linear(f, gate.ctx_fc2)
        write_linear(f, gate.tok_fc1)
        write_linear(f, gate.tok_fc2)
        lex_sorted = sorted(lex_counts.items(), key=lambda kv: kv[0])
        f.write(struct.pack("<Q", len(lex_sorted)))
        for k, cnts in lex_sorted:
            write_str(f, k)
            f.write(struct.pack("<III", cnts[0], cnts[1], cnts[2]))

        # 5. Private SurfaceRecallHead512
        write_linear(f, surf.w_q)
        write_linear(f, surf.w_k)
        write_f32_tensor(f, surf.mu_sig)
        f.write(struct.pack("<d", float(surf.null_floor)))

        # 6. Compact bootstrapper word_scores + char counts for OOV / uncertain fallback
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


# ============================================================================
# 7. Main GPU Training & 5-Item Graduation Audit
# ============================================================================
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-wave", type=int, default=50000, help="Sentences per wave (4 waves total -> 200,000)")
    parser.add_argument("--qa-cap", type=int, default=450000, help="Clean BaikeQA train pairs for joint contrastive & SurfaceRecall")
    parser.add_argument("--boot-min-count", type=int, default=0, help="Bootstrapper min ngram count (0=auto: 4 if >=80k else 2)")
    parser.add_argument("--epochs", type=int, default=10, help="Transformer joint training epochs on GPU")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--qa-batch-size", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.10, help="Standard Transformer dropout during training only")
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--out-dir", type=str, default="checkpoints/v2_hippo_512_grad")
    parser.add_argument("--resume", action="store_true", help="Resume Stage 2 from stage2_ckpt.pt if present")
    parser.add_argument("--skip-scope-export", action="store_true", help="Skip exporting scope_tokenized.jsonl")
    args = parser.parse_args()

    t_all = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 86)
    print(f"  HermitCrab V2 · 512D 4-Layer Transformer Hippocampus GPU Trainer (Large-Scale)")
    print(f"  Device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(
        f"  Scope Target={args.per_wave * 4} sents | QA Cap={args.qa_cap} "
        f"| D={D_MODEL}, L={NUM_LAYERS}, H={NUM_HEADS}, FFN={FFN_DIM}"
    )
    print("=" * 86)

    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lock clean scope corpus (+ strictly unseen-valid QA pairs)
    waves, qa_pairs = build_scope_corpus(data_dir, args.per_wave, qa_cap=args.qa_cap)
    all_sents: List[Tuple[str, str]] = []
    for wname, sents in waves:
        for s in sents:
            all_sents.append((wname, s))

    scope_raw_path = out_dir / "scope_corpus.jsonl"
    with scope_raw_path.open("w", encoding="utf-8") as f:
        for wname, s in all_sents:
            f.write(json.dumps({"wave": wname, "text": s}, ensure_ascii=False) + "\n")

    # 2. Fit Large-Corpus Unsupervised Bootstrapper on the ENTIRE locked scope (ZERO external dict!)
    t_boot = time.time()
    raw_texts = [s for _, s in all_sents]
    boot_mc = args.boot_min_count if args.boot_min_count > 0 else (4 if len(raw_texts) >= 80000 else 2)
    boot = LargeCorpusBootstrapper(max_word_len=4, min_count=boot_mc)
    boot.fit(raw_texts)
    print(
        f"\n[Stage 1 · Unsupervised Bootstrapper] Discovered {len(boot.word_scores)} multi-char words "
        f"(min_count={boot_mc}) from {len(raw_texts)} sents in {time.time() - t_boot:.2f}s (ZERO external dictionary!)"
    )

    # Quick sanity preview of bootstrapper segmentation before GPU training
    demo_probes = [
        "刘邦封韩信为齐王。",
        "如果发生细菌感染就会造成肺部炎症。",
        "一旦严重违约就会遭到银行抽贷最终引发资金链断裂。",
        "患者出现呼吸困难但是没有肺部炎症。",
        "火星探测器今天发回了什么照片？",
    ]
    print("  [Bootstrapper Preview]")
    for dp in demo_probes:
        toks, _ = boot.segment_with_cuts(dp)
        print(f"    {dp} -> {' / '.join(toks)}")

    # Pre-tokenize all 20,000 sentences with the unsupervised bootstrapper
    prepared: List[Tuple[str, List[str], List[int]]] = []
    tok_lens = []
    multi_char_toks = 0
    total_toks = 0
    for s in raw_texts:
        toks, cuts = boot.segment_with_cuts(s)
        if len(s) >= 4 and len(cuts) == len(s) - 1:
            prepared.append((s, toks, cuts))
            for t in toks:
                if not all(is_boundary_punct(c) for c in t):
                    total_toks += 1
                    tok_lens.append(len(t))
                    if len(t) >= 2:
                        multi_char_toks += 1
    avg_wlen = sum(tok_lens) / max(len(tok_lens), 1)
    multi_pct = 100.0 * multi_char_toks / max(total_toks, 1)
    print(
        f"  [Scope Segmentation Stats] valid={len(prepared)} | avg_word_len={avg_wlen:.2f} "
        f"| multi-char token ratio={multi_pct:.1f}%"
    )

    # Build open char vocab covering the entire scope + function-word curriculum (no unseen leak!)
    char_counter: Counter = Counter()
    for s, _, _ in prepared:
        char_counter.update(s)
    curr_path = data_dir / "function_word_curriculum.tsv"
    fw_examples, lex_counts = load_function_word_examples(curr_path)
    for s, _, _, _ in fw_examples:
        char_counter.update(s)
    for q, a in qa_pairs:
        char_counter.update(q)
        char_counter.update(a)

    # Hold out classical `之`/`未` from lex_counts check (they are not in curriculum anyway)
    char2id: Dict[str, int] = {}
    for ch, _ in sorted(char_counter.items(), key=lambda x: (-x[1], x[0])):
        char2id[ch] = len(char2id) + 2  # 0=PAD, 1=MASK
    vocab_size = len(char2id) + 2
    print(f"  [Open Char Vocab] {len(char2id)} unique chars (vocab_size={vocab_size}, ZERO <UNK>)")

    # Split QA pairs strictly into train and held-out calibration (max 6,000 cal) BEFORE Stage 2!
    random.shuffle(qa_pairs)
    qa_cal_n = min(6000, max(600, int(len(qa_pairs) * 0.05)))
    qa_cal_pairs = qa_pairs[:qa_cal_n]
    qa_train_pairs = qa_pairs[qa_cal_n:]

    # 3. GPU Joint Pre-Training of 512D × 4-Layer Transformer (MLM + CutHead + SwapHead + Joint QA Surface Alignment)
    t_gpu = time.time()
    model = HippoTransformer512(vocab_size, dropout=args.dropout).to(device)
    surf = SurfaceRecallHead512().to(device)
    n_params = sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in surf.parameters())
    print(
        f"\n[Stage 2 · GPU Training 512D Transformer + Joint QA Surface] params={n_params / 1e6:.2f}M "
        f"| epochs={args.epochs} | bs={args.batch_size} | qa_bs={args.qa_batch_size} | drop={args.dropout} "
        f"| qa_tr={len(qa_train_pairs)}, qa_cal={len(qa_cal_pairs)}"
    )

    optimizer = torch.optim.AdamW(
        list(model.parameters()) + list(surf.parameters()), lr=args.lr, weight_decay=1e-2
    )
    steps_per_ep = (len(prepared) + args.batch_size - 1) // args.batch_size
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(total_steps // 20, 80)
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    # Pre-encode all scope sentences & QA pairs into compact NumPy arrays ONCE (5x faster GPU feeding!)
    enc_items = []
    for s, toks, cuts in prepared:
        ids_arr = np.fromiter((char2id[c] for c in s), dtype=np.int64, count=len(s))
        cuts_arr = np.asarray(cuts, dtype=np.float32)
        tok_spans: List[Tuple[int, int, bool]] = []
        non_punct_tok_idxs: List[int] = []
        off = 0
        for ti, tk in enumerate(toks):
            tl = len(tk)
            is_np = not all(is_boundary_punct(c) for c in tk)
            tok_spans.append((off, off + tl, is_np))
            if is_np:
                non_punct_tok_idxs.append(ti)
            off += tl
        enc_items.append((ids_arr, cuts_arr, tok_spans, non_punct_tok_idxs))

    # Pre-pad QA training pairs into GPU-ready contiguous tensors (capped at 44 chars -> immune to OOM spikes!)
    n_qa_tr = len(qa_train_pairs)
    if n_qa_tr >= 16:
        max_ql = min(40, max(len(q) for q, _ in qa_train_pairs))
        max_al = min(44, max(len(a) for _, a in qa_train_pairs))
        qa_q_ids_all = np.zeros((n_qa_tr, max_ql), dtype=np.int64)
        qa_q_pm_all = np.zeros((n_qa_tr, max_ql), dtype=np.bool_)
        qa_q_np_all = np.zeros((n_qa_tr, max_ql), dtype=np.float32)
        qa_a_ids_all = np.zeros((n_qa_tr, max_al), dtype=np.int64)
        qa_a_pm_all = np.zeros((n_qa_tr, max_al), dtype=np.bool_)
        qa_a_np_all = np.zeros((n_qa_tr, max_al), dtype=np.float32)
        for qi, (q, a) in enumerate(qa_train_pairs):
            q_tr = q[:max_ql]
            a_tr = a[:max_al]
            lq, la = len(q_tr), len(a_tr)
            qa_q_ids_all[qi, :lq] = [char2id.get(c, 1) for c in q_tr]
            qa_q_pm_all[qi, :lq] = True
            qa_q_np_all[qi, :lq] = [0.0 if is_boundary_punct(c) else 1.0 for c in q_tr]
            qa_a_ids_all[qi, :la] = [char2id.get(c, 1) for c in a_tr]
            qa_a_pm_all[qi, :la] = True
            qa_a_np_all[qi, :la] = [0.0 if is_boundary_punct(c) else 1.0 for c in a_tr]
        t_qa_q_ids = torch.from_numpy(qa_q_ids_all).to(device)
        t_qa_q_pm = torch.from_numpy(qa_q_pm_all).to(device)
        t_qa_q_np = torch.from_numpy(qa_q_np_all).to(device)
        t_qa_a_ids = torch.from_numpy(qa_a_ids_all).to(device)
        t_qa_a_pm = torch.from_numpy(qa_a_pm_all).to(device)
        t_qa_a_np = torch.from_numpy(qa_a_np_all).to(device)
        qa_q_lens = np.array([len(q) for q, _ in qa_train_pairs], dtype=np.int64)
        qa_a_lens = np.array([len(a) for _, a in qa_train_pairs], dtype=np.int64)

    def pool_non_punct(hidden: torch.Tensor, np_mask: torch.Tensor) -> torch.Tensor:
        # Matches Rust `bert512.rs` surface pooling (sum over active chars -> unit L2 norm)
        acc = (hidden * np_mask.unsqueeze(-1).to(hidden.dtype)).sum(dim=1)
        norm = torch.sqrt((acc * acc).sum(dim=-1, keepdim=True) + 1e-8)
        return (acc / norm).float()

    qa_perm = torch.empty(0, dtype=torch.long, device=device)
    qa_cursor = 0
    start_ep = 0
    ckpt_path = out_dir / "stage2_ckpt.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        surf.load_state_dict(ck["surf"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_ep = int(ck["epoch"])
        print(f"  [Resumed Stage 2] Loaded {ckpt_path} at completed epoch {start_ep}/{args.epochs}")

    for ep in range(start_ep, args.epochs):
        # Length-bucketed batching minimizes padding waste while preserving full epoch randomness
        order = sorted(range(len(enc_items)), key=lambda i: len(enc_items[i][0]) + random.randint(-3, 3))
        batches = [order[st : st + args.batch_size] for st in range(0, len(order), args.batch_size)]
        random.shuffle(batches)

        ep_mlm, ep_cut, ep_swap, ep_qa, steps = 0.0, 0.0, 0.0, 0.0, 0
        t_ep = time.time()
        model.train()
        surf.train()
        qa_weight = 0.30 if ep == 0 else 1.20

        for batch_idx in batches:
            B = len(batch_idx)
            max_len = max(len(enc_items[i][0]) for i in batch_idx)

            # Fast NumPy batch construction (only 9 tensor transfers per step instead of 1,280!)
            clean_np = np.zeros((B, max_len), dtype=np.int64)
            mlm_np = np.zeros((B, max_len), dtype=np.int64)
            mlm_tgt_np = np.full((B, max_len), -100, dtype=np.int64)
            pad_np = np.zeros((B, max_len), dtype=np.bool_)
            cut_tgt_np = np.zeros((B, max_len - 1), dtype=np.float32)
            cut_mask_np = np.zeros((B, max_len - 1), dtype=np.float32)

            swap_np = np.zeros((B, max_len), dtype=np.int64)
            swap_tgt_np = np.zeros((B, max_len), dtype=np.float32)
            swap_mask_np = np.zeros((B, max_len), dtype=np.bool_)

            for bi, idx in enumerate(batch_idx):
                ids_arr, cuts_arr, tok_spans, np_idxs = enc_items[idx]
                L = len(ids_arr)
                clean_np[bi, :L] = ids_arr
                mlm_np[bi, :L] = ids_arr
                pad_np[bi, :L] = True
                cut_tgt_np[bi, : L - 1] = cuts_arr
                cut_mask_np[bi, : L - 1] = 1.0

                n_ct = len(np_idxs)
                if n_ct > 0:
                    n_mask = max(1, int(round(n_ct * 0.18)))
                    for ti in random.sample(np_idxs, min(n_mask, n_ct)):
                        s_p, e_p, _ = tok_spans[ti]
                        r = random.random()
                        mlm_tgt_np[bi, s_p:e_p] = ids_arr[s_p:e_p]
                        if r < 0.8:
                            mlm_np[bi, s_p:e_p] = 1
                        elif r < 0.9:
                            mlm_np[bi, s_p:e_p] = np.random.randint(2, vocab_size, size=e_p - s_p)

                # Token-level swap negative example (slice-copy directly from ids_arr!)
                if n_ct >= 2:
                    if n_ct >= 3 and random.random() < 0.70:
                        k0 = random.randint(0, n_ct - 2)
                        gap = 2 if (k0 + 2 < n_ct and random.random() < 0.50) else 1
                        ti, tj = np_idxs[k0], np_idxs[k0 + gap]
                    else:
                        ti, tj = random.sample(np_idxs, 2)
                    if ti > tj:
                        ti, tj = tj, ti
                    si, ei, _ = tok_spans[ti]
                    sj, ej, _ = tok_spans[tj]
                    if (ei - si != ej - sj) or not np.array_equal(ids_arr[si:ei], ids_arr[sj:ej]):
                        p0 = si
                        len_j = ej - sj
                        len_mid = sj - ei
                        len_i = ei - si
                        swap_np[bi, :p0] = ids_arr[:si]
                        swap_np[bi, p0 : p0 + len_j] = ids_arr[sj:ej]
                        swap_tgt_np[bi, p0 : p0 + len_j] = 1.0
                        p1 = p0 + len_j
                        swap_np[bi, p1 : p1 + len_mid] = ids_arr[ei:sj]
                        p2 = p1 + len_mid
                        swap_np[bi, p2 : p2 + len_i] = ids_arr[si:ei]
                        swap_tgt_np[bi, p2 : p2 + len_i] = 1.0
                        p3 = p2 + len_i
                        swap_np[bi, p3:L] = ids_arr[ej:L]
                        swap_mask_np[bi, :L] = True
                    else:
                        swap_np[bi, :L] = ids_arr
                        swap_mask_np[bi, :L] = True
                else:
                    swap_np[bi, :L] = ids_arr
                    swap_mask_np[bi, :L] = True

            clean_ids = torch.from_numpy(clean_np).to(device, non_blocking=True)
            mlm_ids = torch.from_numpy(mlm_np).to(device, non_blocking=True)
            mlm_tgt = torch.from_numpy(mlm_tgt_np).to(device, non_blocking=True)
            pad_mask = torch.from_numpy(pad_np).to(device, non_blocking=True)
            cut_tgt = torch.from_numpy(cut_tgt_np).to(device, non_blocking=True)
            cut_mask = torch.from_numpy(cut_mask_np).to(device, non_blocking=True)
            swap_ids = torch.from_numpy(swap_np).to(device, non_blocking=True)
            swap_tgt = torch.from_numpy(swap_tgt_np).to(device, non_blocking=True)
            swap_mask = torch.from_numpy(swap_mask_np).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            # Sub-step A1: MLM backward alone (immediately frees h_mlm -> keeps peak VRAM < 5.5 GB!)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                h_mlm = model.encode(mlm_ids, pad_mask)
                m_sel = mlm_tgt != -100
                logits_mlm = model.mlm_head(h_mlm[m_sel])
                loss_mlm = F.cross_entropy(logits_mlm, mlm_tgt[m_sel])
            scaler.scale(loss_mlm).backward()
            mlm_val = loss_mlm.item()
            del h_mlm, logits_mlm, loss_mlm

            # Sub-step A2: Cut + Swap backward (immediately frees h_clean + h_swap!)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                h_clean = model.encode(clean_ids, pad_mask)
                c_logits = model.cut_logits(h_clean)
                loss_cut = (
                    F.binary_cross_entropy_with_logits(c_logits, cut_tgt, reduction="none") * cut_mask
                ).sum() / cut_mask.sum().clamp_min(1.0)

                pos_sw = model.swap_logits(h_clean)
                pos_loss = (
                    F.binary_cross_entropy_with_logits(pos_sw, torch.zeros_like(pos_sw), reduction="none")
                    * pad_mask.float()
                ).sum() / pad_mask.float().sum().clamp_min(1.0)

                h_swap = model.encode(swap_ids, swap_mask)
                neg_sw = model.swap_logits(h_swap)
                pos_w = torch.tensor(1.15, device=device)
                neg_loss = (
                    F.binary_cross_entropy_with_logits(neg_sw, swap_tgt, pos_weight=pos_w, reduction="none")
                    * swap_mask.float()
                ).sum() / swap_mask.float().sum().clamp_min(1.0)

                loss_swap = pos_loss + neg_loss
                loss_cs = 2.0 * loss_cut + 2.5 * loss_swap

            scaler.scale(loss_cs).backward()
            cut_val = loss_cut.item()
            swap_val = loss_swap.item()
            del h_clean, c_logits, pos_sw, h_swap, neg_sw, loss_cut, loss_swap, loss_cs

            # Sub-step B: Joint QA Surface Contrastive pass with ZERO-DILUTION row-max hard-negative suppression!
            if n_qa_tr >= 16:
                if qa_cursor + args.qa_batch_size > qa_perm.numel():
                    qa_perm = torch.randperm(n_qa_tr, device=device)
                    qa_cursor = 0
                q_sel = qa_perm[qa_cursor : qa_cursor + args.qa_batch_size]
                qa_cursor += args.qa_batch_size
                q_ids = t_qa_q_ids[q_sel]
                q_pm = t_qa_q_pm[q_sel]
                q_np = t_qa_q_np[q_sel]
                a_ids = t_qa_a_ids[q_sel]
                a_pm = t_qa_a_pm[q_sel]
                a_np = t_qa_a_np[q_sel]
                lq_b = int(q_pm.sum(dim=1).max().item())
                la_b = int(a_pm.sum(dim=1).max().item())
                q_ids, q_pm, q_np = q_ids[:, :lq_b], q_pm[:, :lq_b], q_np[:, :lq_b]
                a_ids, a_pm, a_np = a_ids[:, :la_b], a_pm[:, :la_b], a_np[:, :la_b]

                with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                    hq = model.encode(q_ids, q_pm)
                    ha = model.encode(a_ids, a_pm)
                    q_sig = pool_non_punct(hq, q_np)
                    a_sig = pool_non_punct(ha, a_np)
                    with torch.no_grad():
                        b_mu = 0.5 * (q_sig.mean(dim=0) + a_sig.mean(dim=0))
                        if steps == 0 and ep == 0:
                            surf.mu_sig.copy_(b_mu)
                        else:
                            surf.mu_sig.mul_(0.98).add_(0.02 * b_mu)
                    uq = surf.encode_q(q_sig)
                    uk = surf.encode_k(a_sig)
                    sim = torch.matmul(uq, uk.T)
                    t_qa = torch.arange(sim.size(0), device=device)
                    loss_nce = 0.5 * (
                        F.cross_entropy(sim * 14.0, t_qa) + F.cross_entropy(sim.T * 14.0, t_qa)
                    )
                    # Zero-dilution row-max & col-max hard-negative suppression: directly pushes `neg_p95` < 0.35!
                    eye_qa = torch.eye(sim.size(0), device=device, dtype=torch.bool)
                    sim_off = sim.masked_fill(eye_qa, -1.0)
                    hard_r = sim_off.max(dim=-1).values
                    hard_c = sim_off.max(dim=0).values
                    loss_hard_neg = 0.5 * (
                        F.relu(hard_r - 0.22).pow(2).mean() + F.relu(hard_c - 0.22).pow(2).mean()
                    )
                    loss_pos_pull = F.relu(0.72 - sim.diag()).pow(2).mean()
                    loss_qa = loss_nce + 8.0 * loss_hard_neg + 4.0 * loss_pos_pull
                    loss_qa_w = qa_weight * loss_qa
                scaler.scale(loss_qa_w).backward()
                ep_qa += loss_qa.item()
                del hq, ha, q_sig, a_sig, uq, uk, sim, sim_off, loss_qa_w
            else:
                ep_qa += 0.0

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(surf.parameters()), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            ep_mlm += mlm_val
            ep_cut += cut_val
            ep_swap += swap_val
            steps += 1

        # Quick 0.5s live held-out generalization check on 200 unseen calibration pairs!
        cal_msg = ""
        if len(qa_cal_pairs) >= 200 and ((ep + 1) % 2 == 0 or ep + 1 == args.epochs):
            model.eval()
            surf.eval()
            with torch.no_grad():
                probe_c = qa_cal_pairs[:200]
                def quick_pool_batch(txts: List[str]) -> torch.Tensor:
                    ml = max(len(t) for t in txts)
                    ib = torch.zeros((len(txts), ml), dtype=torch.long, device=device)
                    pmb = torch.zeros((len(txts), ml), dtype=torch.bool, device=device)
                    npb = torch.zeros((len(txts), ml), dtype=torch.float32, device=device)
                    for bi_, t_ in enumerate(txts):
                        ib[bi_, :len(t_)] = torch.tensor([char2id.get(c, 1) for c in t_], dtype=torch.long, device=device)
                        pmb[bi_, :len(t_)] = True
                        npb[bi_, :len(t_)] = torch.tensor([0.0 if is_boundary_punct(c) else 1.0 for c in t_], dtype=torch.float32, device=device)
                    return pool_non_punct(model.encode(ib, pmb), npb)
                uq_p = surf.encode_q(quick_pool_batch([q for q, _ in probe_c]))
                uk_p = surf.encode_k(quick_pool_batch([a for _, a in probe_c]))
                sm_p = torch.matmul(uq_p, uk_p.T).clamp_min(0.0)
                r1_p = (sm_p.argmax(dim=-1) == torch.arange(200, device=device)).float().mean().item()
                diag_p = sm_p.diag().mean().item()
                neg_rm = sm_p.masked_fill(torch.eye(200, device=device, dtype=torch.bool), -1.0).max(dim=-1).values
                p95_p = neg_rm.quantile(0.95).item()
                cal_msg = f" | val200 R@1={100*r1_p:.1f}% pos={diag_p:.2f} neg_p95={p95_p:.2f}"

        # Atomic per-epoch checkpoint so restarts never lose progress!
        tmp_ck = out_dir / "stage2_ckpt.pt.tmp"
        torch.save(
            {
                "epoch": ep + 1,
                "model": model.state_dict(),
                "surf": surf.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            tmp_ck,
        )
        if ckpt_path.exists():
            ckpt_path.unlink()
        tmp_ck.rename(ckpt_path)

        print(
            f"  [Epoch {ep + 1:2d}/{args.epochs}] mlm={ep_mlm / steps:.4f} | cut={ep_cut / steps:.4f} "
            f"| swap={ep_swap / steps:.4f} | qa_nce={ep_qa / steps:.4f}{cal_msg} "
            f"| lr={scheduler.get_last_lr()[0]:.2e} | {time.time() - t_ep:.1f}s"
        )

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"  [Stage 2 Done] 512D Transformer trained & FROZEN in {time.time() - t_gpu:.1f}s")

    # 4. Stage 0.5 FunctionWordGate512 (Strictly read-only on frozen 512D hidden!)
    # Combines natural-language OMIT/FLIP/SUBST curriculum + unlabeled len>=2 high-cohesion scope nouns
    # (NEVER adds len==1 tokens, keeping zero-shot 1-char classical `之`/`未` 100% unbiased while protecting
    # mid-sentence multi-char content words like 肺部/银行/患者/探测器!)
    t_fg = time.time()
    print(f"\n[Stage 3 · Stage 0.5 FunctionWordGate512] curriculum examples={len(fw_examples)}")
    gate = FunctionWordGate512().to(device)
    ctx_feats_list, tok_feats_list, role_tgts_list, sample_w_list = [], [], [], []
    with torch.no_grad():
        sent_hidden_cache: Dict[str, torch.Tensor] = {}
        for sent, span, tok, role in fw_examples:
            if sent not in sent_hidden_cache:
                ids = torch.tensor([[char2id.get(c, 1) for c in sent]], dtype=torch.long, device=device)
                pm = torch.ones((1, len(sent)), dtype=torch.bool, device=device)
                sent_hidden_cache[sent] = model.encode(ids, pm)[0]
            cf, tf = build_gate_features(sent_hidden_cache[sent], sent, span)
            ctx_feats_list.append(cf)
            tok_feats_list.append(tf)
            role_tgts_list.append(role)
            sample_w_list.append(1.0)

        non_content_seen = {k for k, v in lex_counts.items() if v[1] > 0 or v[2] > 0}
        extra_content_added = 0
        for s, toks, _ in prepared[:800]:
            if extra_content_added >= 240:
                break
            ids = torch.tensor([[char2id[c] for c in s]], dtype=torch.long, device=device)
            pm = torch.ones((1, len(s)), dtype=torch.bool, device=device)
            h = model.encode(ids, pm)[0]
            off = 0
            # Pick a mid-sentence multi-char word (len>=2) so Gate learns mid-sentence multi-char = Content!
            cands = []
            for ti, tk in enumerate(toks):
                sp = (off, off + len(tk))
                off += len(tk)
                if (
                    len(tk) >= 2
                    and ti > 0
                    and tk not in non_content_seen
                    and tk in boot.word_scores
                    and boot.word_scores[tk] >= 1.35
                    and not any(is_boundary_punct(c) for c in tk)
                ):
                    cands.append((sp, tk))
            if cands:
                sp, _ = random.choice(cands)
                cf, tf = build_gate_features(h, s, sp)
                ctx_feats_list.append(cf)
                tok_feats_list.append(tf)
                role_tgts_list.append(0)
                sample_w_list.append(0.45)
                extra_content_added += 1

    X_ctx = torch.stack(ctx_feats_list)
    X_tok = torch.stack(tok_feats_list)
    Y_role = torch.tensor(role_tgts_list, dtype=torch.long, device=device)
    W_base = torch.tensor(sample_w_list, dtype=torch.float32, device=device)
    # Class-balanced weights computed strictly over the curriculum core so Glue/Switch never lose weight!
    curr_n = len(fw_examples)
    cnts = [(Y_role[:curr_n] == c).sum().item() for c in range(3)]
    tot_ex = sum(cnts)
    cls_w = torch.tensor([tot_ex / max(3 * cnts[c], 1) for c in range(3)], device=device)
    W_ex = W_base * cls_w[Y_role]

    fg_opt = torch.optim.AdamW(gate.parameters(), lr=3e-3, weight_decay=3e-2)
    for _ in range(180):
        fg_opt.zero_grad(set_to_none=True)
        # Mild feature jitter on neural dims only -> zero-shot robustness on unseen `之`/`未`!
        noise_c = torch.zeros_like(X_ctx)
        noise_c[:, : D_MODEL * 3] = 0.06 * torch.randn((X_ctx.size(0), D_MODEL * 3), device=device)
        x_c_in = X_ctx + noise_c
        x_t_in = X_tok + 0.04 * torch.randn_like(X_tok)
        l_ctx = squared_hinge_loss_3(gate.forward_ctx(x_c_in), Y_role, W_ex)
        l_tok = squared_hinge_loss_3(gate.forward_tok(x_t_in), Y_role, W_ex)
        (l_ctx + l_tok).backward()
        fg_opt.step()
    gate.eval()
    for p in gate.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        pred_ctx = gate.forward_ctx(X_ctx[:curr_n]).argmax(dim=-1)
        pred_comb = (0.65 * gate.forward_ctx(X_ctx[:curr_n]) + 0.35 * gate.forward_tok(X_tok[:curr_n])).argmax(dim=-1)
        ctx_acc = (pred_ctx == Y_role[:curr_n]).float().mean().item()
        comb_acc = (pred_comb == Y_role[:curr_n]).float().mean().item()
    print(
        f"  [Stage 3 Done] extra_len2p_content={extra_content_added} | "
        f"ctx_acc={ctx_acc:.3f} | comb_acc={comb_acc:.3f} | {time.time() - t_fg:.2f}s"
    )

    # 5. Stage 4 Private SurfaceRecallHead512 Final Polish on Exact Stage-0.5-Filtered Pooled Vectors
    t_sr = time.time()
    sr_train_sub = qa_train_pairs[: min(len(qa_train_pairs), 100000)]
    print(
        f"\n[Stage 4 · Private SurfaceRecallHead512 Polish] Batched 512D pooling for "
        f"{len(sr_train_sub)} train + {len(qa_cal_pairs)} cal QA pairs..."
    )
    q_tr_txt = [q for q, _ in sr_train_sub]
    a_tr_txt = [a for _, a in sr_train_sub]
    q_ca_txt = [q for q, _ in qa_cal_pairs]
    a_ca_txt = [a for _, a in qa_cal_pairs]
    _, _, Q_tr = batch_classify_and_pool_gpu(model, gate, lex_counts, q_tr_txt, char2id, boot, device, batch_size=512)
    _, _, A_tr = batch_classify_and_pool_gpu(model, gate, lex_counts, a_tr_txt, char2id, boot, device, batch_size=512)
    _, _, Q_cal = batch_classify_and_pool_gpu(model, gate, lex_counts, q_ca_txt, char2id, boot, device, batch_size=512)
    _, _, A_cal = batch_classify_and_pool_gpu(model, gate, lex_counts, a_ca_txt, char2id, boot, device, batch_size=512)
    tr_n = len(sr_train_sub)
    with torch.no_grad():
        surf.mu_sig.copy_(0.5 * (Q_tr.mean(dim=0) + A_tr.mean(dim=0)))

    surf.train()
    for p in surf.parameters():
        p.requires_grad_(True)
    sr_opt = torch.optim.AdamW(surf.parameters(), lr=1.2e-3, weight_decay=1e-4)
    bs_sr = 512
    sr_epochs = 16
    sr_sched = torch.optim.lr_scheduler.CosineAnnealingLR(sr_opt, T_max=sr_epochs)
    for ep in range(sr_epochs):
        perm = torch.randperm(tr_n, device=device)
        for st in range(0, tr_n, bs_sr):
            idx = perm[st : st + bs_sr]
            if len(idx) < 16:
                continue
            uq = surf.encode_q(Q_tr[idx])  # [b, 128]
            uk = surf.encode_k(A_tr[idx])  # [b, 128]
            sim = torch.matmul(uq, uk.T)  # [b, b]
            targets_b = torch.arange(len(idx), device=device)
            loss_nce = 0.5 * (
                F.cross_entropy(sim * 14.0, targets_b) + F.cross_entropy(sim.T * 14.0, targets_b)
            )
            pos = sim.diag().unsqueeze(1)
            eye = torch.eye(len(idx), device=device, dtype=torch.bool)
            diff = F.relu(0.45 - (pos - sim)).masked_fill(eye, 0.0)
            loss_hinge = (diff.pow(2)).sum() / (len(idx) * (len(idx) - 1))
            sim_off = sim.masked_fill(eye, -1.0)
            hard_r = sim_off.max(dim=-1).values
            hard_c = sim_off.max(dim=0).values
            loss_hard_neg = 0.5 * (
                F.relu(hard_r - 0.22).pow(2).mean() + F.relu(hard_c - 0.22).pow(2).mean()
            )
            loss_pos_pull = F.relu(0.72 - sim.diag()).pow(2).mean()
            loss_sr = loss_nce + 2.0 * loss_hinge + 8.0 * loss_hard_neg + 4.0 * loss_pos_pull
            sr_opt.zero_grad(set_to_none=True)
            loss_sr.backward()
            sr_opt.step()
        sr_sched.step()
    surf.eval()
    for p in surf.parameters():
        p.requires_grad_(False)

    # Calibrate null_floor strictly on held-out calibration unrelated rows using bank-wide ROW-MAX
    with torch.no_grad():
        uq_c = surf.encode_q(Q_cal)
        uk_c = surf.encode_k(A_cal)
        sim_mat = torch.matmul(uq_c, uk_c.T).clamp_min(0.0)
        eye_c = torch.eye(sim_mat.size(0), device=device, dtype=torch.bool)
        cal_r1 = (sim_mat.argmax(dim=-1) == torch.arange(sim_mat.size(0), device=device)).float().mean().item()
        bank_k = min(200, sim_mat.size(1))
        cal_r1_200 = (
            sim_mat[:bank_k, :bank_k].argmax(dim=-1) == torch.arange(bank_k, device=device)
        ).float().mean().item()
        sim_neg = sim_mat.masked_fill(eye_c, -1.0)
        row_max = sim_neg[:, :bank_k].max(dim=-1).values.sort().values
        q_idx = min(int(len(row_max) * 0.975), len(row_max) - 1)
        surf.null_floor = float(row_max[q_idx].item())
    print(
        f"  [Stage 4 Done] cal_R@1 ({len(Q_cal)}-way)={100.0 * cal_r1:.1f}% "
        f"| cal_R@1 ({bank_k}-way)={100.0 * cal_r1_200:.1f}% "
        f"| null_floor(row_max@{bank_k} p97.5)={surf.null_floor:.4f} | {time.time() - t_sr:.2f}s"
    )

    # ========================================================================
    # 6. 5-ITEM HIPPOCAMPUS GRADUATION AUDIT (Must Pass Before Downstream V2!)
    # ========================================================================
    print("\n" + "=" * 86)
    print("  [5-ITEM HIPPOCAMPUS 512D GRADUATION AUDIT]")
    print("=" * 86)

    # Item 1: Open-Vocab Segmentation Quality on Unseen Sentences
    print("\n  [Item 1 · Open-Vocab 512D Segmentation]")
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
        role_names = ["C", "G", "S"]
        tagged = " ".join(f"{t}:{role_names[r]}" for t, r in zip(toks, roles))
        print(f"    {s}  ==>  {tagged}")
        if any(len(t) >= 2 for t in toks):
            seg_multi_hits += 1

    # Item 2: Stage 0.5 FunctionWordGate Zero-Shot Classical `之` / `未` + Entity Content Protection
    print("\n  [Item 2 · FunctionWordGate Zero-Shot Classical & Content Protection]")
    role_lbl = ["Content", "Glue", "Switch"]
    with torch.no_grad():
        s_zhi = "湖面之冰层变薄。"
        ids_z = torch.tensor([[char2id.get(c, 1) for c in s_zhi]], dtype=torch.long, device=device)
        hz = model.encode(ids_z, torch.ones_like(ids_z, dtype=torch.bool))[0]
        cf_z, _ = build_gate_features(hz, s_zhi, (2, 3))
        r_zhi = int(gate.forward_ctx(cf_z.unsqueeze(0))[0].argmax().item())

        s_wei = "气温升高，冰层未变薄。"
        ids_w = torch.tensor([[char2id.get(c, 1) for c in s_wei]], dtype=torch.long, device=device)
        hw = model.encode(ids_w, torch.ones_like(ids_w, dtype=torch.bool))[0]
        cf_w, _ = build_gate_features(hw, s_wei, (7, 8))
        r_wei = int(gate.forward_ctx(cf_w.unsqueeze(0))[0].argmax().item())
    print(f"    Zero-shot 湖面[之]冰层 -> {role_lbl[r_zhi]} (expect Glue)")
    print(f"    Zero-shot 冰层[未]变薄 -> {role_lbl[r_wei]} (expect Switch)")

    # Item 3: Swap Sensitivity (Asymmetric Commonsense Role Reversals + Episodic Same-Bag Conflict Check)
    print("\n  [Item 3 · 512D SwapHead Fluency Energy on Asymmetric Role Reversals]")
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
                ids = torch.tensor([[char2id.get(c, 1) for c in txt]], dtype=torch.long, device=device)
                h = model.encode(ids, torch.ones_like(ids, dtype=torch.bool))
                return float(F.softplus(model.swap_logits(h)[0]).sum().item())
            e0, e1 = energy(orig), energy(sw)
            ok = e1 > e0
            if ok:
                swap_sep_ok += 1
            print(f"    E(orig)={e0:.3f} vs E(swap)={e1:.3f} (Δ={e1 - e0:+.3f}) | {orig} <-> {sw}")

    # Item 4: Real Unseen `baike_qa_valid` (200 Memorized Recall vs 100 Unmemorized Abstention `∅`)
    print("\n  [Item 4 · Real BaikeQA Valid: 200 Memorized Recall vs 100 Unmemorized Mystery Traps]")
    valid_pairs: List[Tuple[str, str]] = []
    seen_va: Set[str] = set()
    p_bkv = data_dir / "chinese_open/baike_qa2019/baike_qa_valid.json"
    p_bkv_gz = root / "checkpoints/v2_hippo_512_grad_v2/baike_qa_valid_300.tsv.gz"
    if p_bkv.exists():
        with p_bkv.open("r", encoding="utf-8") as f:
            for ln in f:
                if len(valid_pairs) >= 300:
                    break
                try:
                    v = json.loads(ln)
                except Exception:
                    continue
                q = (v.get("title") or "").strip()
                ans = (v.get("answer") or "").strip()
                if not is_clean_sentence(q) or not (6 <= len(strip_zh(q)) <= 28):
                    continue
                for c in split_sentences(ans):
                    if is_clean_sentence(c) and 10 <= len(strip_zh(c)) <= 36 and c not in seen_va:
                        seen_va.add(c)
                        valid_pairs.append((q, c))
                        break
    elif p_bkv_gz.exists():
        with gzip.open(p_bkv_gz, "rt", encoding="utf-8") as f:
            for ln in f:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) == 2:
                    valid_pairs.append((parts[0], parts[1]))

    mem_pairs = valid_pairs[:200]
    trap_pairs = valid_pairs[200:300]
    # Build episodic inverted index + surface keys for the 200 memorized entries
    ep_toks: List[List[str]] = []
    ep_cues: List[Set[str]] = []
    ep_df: Counter = Counter()
    ep_kvecs = []
    with torch.no_grad():
        for _, a in mem_pairs:
            toks, roles, _ = classify_sentence_roles_gpu(model, gate, lex_counts, a, char2id, boot, device)
            cues = {t for t, r in zip(toks, roles) if not all(is_boundary_punct(c) for c in t) and r != 1}
            ep_toks.append(toks)
            ep_cues.append(cues)
            for c in cues:
                ep_df[c] += 1
            ep_kvecs.append(surf.encode_k(pool_surface_sig_gpu(model, gate, lex_counts, a, char2id, boot, device)))
    ep_K = torch.stack(ep_kvecs)  # [200, 128]
    N_ep = len(mem_pairs)

    def recall_guarded(query: str) -> Optional[Tuple[int, str]]:
        toks, roles, _ = classify_sentence_roles_gpu(model, gate, lex_counts, query, char2id, boot, device)
        q_cues = [t for t, r in zip(toks, roles) if not all(is_boundary_punct(c) for c in t) and r != 1]
        q_set = set(q_cues)
        if not q_set:
            return None
        # IDF-weighted coverage guard: unseen topic words carry max IDF, defeating common-word collisions!
        max_idf = math.log(N_ep + 1.0) + 1.0
        q_idf_map = {
            t: (math.log((N_ep + 1.0) / (ep_df[t] + 1.0)) + 1.0 if ep_df[t] > 0 else max_idf)
            for t in q_set
        }
        q_total_idf = sum(q_idf_map.values())
        best_id, best_idf = None, 0.0
        for eid, ec in enumerate(ep_cues):
            inter = q_set & ec
            if not inter:
                continue
            m = len(inter)
            idf_sum = sum(q_idf_map[t] for t in inter)
            idf_cov = idf_sum / max(q_total_idf, 1e-6)
            has_multi = any(len(t) >= 2 for t in inter)
            if (m >= 2 and idf_cov >= 0.42) or (m == 1 and has_multi and idf_cov >= 0.50 and idf_sum >= 4.0):
                if idf_sum > best_idf:
                    best_idf = idf_sum
                    best_id = eid
        if best_id is not None:
            return best_id, "exact"
        # Path 2: Private 512D->128D SurfaceRecallHead (strictly above calibrated null_floor!)
        with torch.no_grad():
            qv = surf.encode_q(pool_surface_sig_gpu(model, gate, lex_counts, query, char2id, boot, device))
            sims = torch.matmul(ep_K, qv).clamp_min(0.0)
            top_v, top_i = sims.max(dim=0)
            if float(top_v.item()) > surf.null_floor:
                return int(top_i.item()), "surface"
        return None

    mem_exact_ok, mem_surf_ok, mem_miss = 0, 0, 0
    zero_ov_tot, zero_ov_hit = 0, 0
    for idx, (q, a) in enumerate(mem_pairs):
        q_chars = set(strip_zh(q))
        a_chars = set(strip_zh(a))
        is_zero = len(q_chars & a_chars) == 0
        if is_zero:
            zero_ov_tot += 1
        res = recall_guarded(q)
        if res is not None and res[0] == idx:
            if res[1] == "exact":
                mem_exact_ok += 1
            else:
                mem_surf_ok += 1
            if is_zero:
                zero_ov_hit += 1
        else:
            mem_miss += 1

    trap_abstain_ok = 0
    for q, _ in trap_pairs:
        if recall_guarded(q) is None:
            trap_abstain_ok += 1

    print(
        f"    Memorized 200-way Recall = {mem_exact_ok + mem_surf_ok}/{len(mem_pairs)} "
        f"({100.0 * (mem_exact_ok + mem_surf_ok) / max(len(mem_pairs), 1):.1f}% | exact={mem_exact_ok}, surface={mem_surf_ok})"
    )
    print(f"    Zero-Char-Overlap Hard Hits = {zero_ov_hit}/{zero_ov_tot}")
    print(
        f"    Unmemorized 100 Mystery Traps Honest Abstention ∅ = {trap_abstain_ok}/{len(trap_pairs)} "
        f"({100.0 * trap_abstain_ok / max(len(trap_pairs), 1):.1f}%)"
    )

    # 7. Export HCB5 Binary Weights + Scope Tokenized Manifest (STRICTLY the same locked scope!)
    hcb_path = out_dir / "hippo_512d.hcb"
    t_exp = time.time()
    n_bytes = export_hcb5_binary(hcb_path, model, gate, lex_counts, surf, char2id, boot, args.seed)
    print(
        f"\n[Exported HCB5 Binary] {hcb_path} ({n_bytes / (1024 * 1024):.2f} MB in {time.time() - t_exp:.2f}s)"
    )

    if not args.skip_scope_export:
        t_tok = time.time()
        tok_manifest_path = out_dir / "scope_tokenized.jsonl"
        scope_toks, scope_roles, _ = batch_classify_and_pool_gpu(
            model, gate, lex_counts, raw_texts, char2id, boot, device, batch_size=512
        )
        with tok_manifest_path.open("w", encoding="utf-8") as f:
            for (wname, s), toks, roles in zip(all_sents, scope_toks, scope_roles):
                f.write(
                    json.dumps(
                        {"wave": wname, "text": s, "tokens": toks, "roles": roles},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        print(
            f"[Exported Locked Scope Manifest] {tok_manifest_path} ({len(all_sents)} sents in {time.time() - t_tok:.1f}s)"
        )

    recall_pct = 100.0 * (mem_exact_ok + mem_surf_ok) / max(len(mem_pairs), 1)
    abstain_pct = 100.0 * trap_abstain_ok / max(len(trap_pairs), 1)
    pass_1 = avg_wlen >= 1.45 and multi_pct >= 35.0 and seg_multi_hits == len(seg_probes)
    pass_2 = comb_acc >= 0.98 and role_lbl[r_zhi] == "Glue" and role_lbl[r_wei] == "Switch"
    pass_3 = swap_sep_ok >= 4
    pass_4 = recall_pct >= 70.0 and abstain_pct >= 95.0
    pass_5 = hcb_path.exists() and n_bytes > 1_000_000

    print("\n" + "=" * 86)
    print("  [5-ITEM GRADUATION SCORECARD]")
    print(f"    1. Open-Vocab Segmentation : {'PASS' if pass_1 else 'FAIL'} (avg_wlen={avg_wlen:.2f}, multi={multi_pct:.1f}%, probes={seg_multi_hits}/{len(seg_probes)})")
    print(f"    2. FunctionWordGate 0.5    : {'PASS' if pass_2 else 'FAIL'} (comb={comb_acc:.3f}, 之={role_lbl[r_zhi]}, 未={role_lbl[r_wei]})")
    print(f"    3. SwapHead Fluency Gap    : {'PASS' if pass_3 else 'FAIL'} ({swap_sep_ok}/{len(swap_pairs)} positive)")
    print(f"    4. BaikeQA Valid Recall/∅  : {'PASS' if pass_4 else 'FAIL'} (recall={recall_pct:.1f}%, zero_ov={zero_ov_hit}/{zero_ov_tot}, abstain={abstain_pct:.1f}%)")
    print(f"    5. HCB5 Export & Scope Lock: {'PASS' if pass_5 else 'FAIL'} ({n_bytes / (1024 * 1024):.2f} MB)")
    print(f"  ==> OVERALL GRADUATION: {'ALL 5 PASSED!' if (pass_1 and pass_2 and pass_3 and pass_4 and pass_5) else 'NEEDS ATTENTION'}")
    print("=" * 86)

    audit_json = {
        "scope_sentences": len(all_sents),
        "qa_train_pairs": len(qa_train_pairs),
        "qa_cal_pairs": len(qa_cal_pairs),
        "bootstrap_vocab": len(boot.word_scores),
        "open_char_vocab": len(char2id),
        "avg_word_len": round(avg_wlen, 3),
        "multi_char_token_pct": round(multi_pct, 2),
        "function_gate_ctx_acc": round(ctx_acc, 4),
        "function_gate_comb_acc": round(comb_acc, 4),
        "zero_shot_zhi": role_lbl[r_zhi],
        "zero_shot_wei": role_lbl[r_wei],
        "swap_sep_ok": swap_sep_ok,
        "swap_sep_tot": len(swap_pairs),
        "surface_cal_r1_full": round(cal_r1, 4),
        "surface_cal_r1_200": round(cal_r1_200, 4),
        "surface_null_floor": round(surf.null_floor, 4),
        "baike_200_recall_exact": mem_exact_ok,
        "baike_200_recall_surface": mem_surf_ok,
        "baike_200_recall_tot": len(mem_pairs),
        "baike_200_zero_ov_hit": zero_ov_hit,
        "baike_200_zero_ov_tot": zero_ov_tot,
        "baike_100_mystery_abstain": trap_abstain_ok,
        "baike_100_mystery_tot": len(trap_pairs),
        "graduation_pass": {
            "item1_seg": pass_1,
            "item2_gate": pass_2,
            "item3_swap": pass_3,
            "item4_baike_recall_abstain": pass_4,
            "item5_hcb5_export": pass_5,
            "all_passed": bool(pass_1 and pass_2 and pass_3 and pass_4 and pass_5),
        },
        "hcb_bytes": n_bytes,
        "total_seconds": round(time.time() - t_all, 1),
    }
    (out_dir / "hippo_graduation_report.json").write_text(
        json.dumps(audit_json, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[ALL DONE in {time.time() - t_all:.1f}s] Report -> {out_dir / 'hippo_graduation_report.json'}")


if __name__ == "__main__":
    main()
