"""Multi-Core Streaming Big-Data Washer (1.47M baike_qa2019 + 11 Books) -> Persistent Fractal 3x6 Brain.

Architecture ("成千上万片叶子，几百条树枝，核心权重几十 KB，外挂叶子库按需加载"):
  1. Splits the 1.47 GB `baike_qa_train.json` + `baike_qa_valid.json` into byte-aligned
     shards and streams them across multiple CPU workers (bounded RAM, zero 32GB blowup!).
  2. Merges with the 11 washed books (史记/二十五史/资治通鉴/十万个为什么/生活技巧/
     青少年百科/智力开发/成语典故/三十六计/孙子兵法/周易).
  3. Persists TWO cleanly separated artifacts to `outputs/big_chinese_tree/`:
       - Core Brain (`fractal_3x6_brain.npz` + `brain_meta.json`): tiny (~30-80 KB)
         Layer-1 Branches (3x6) + Layer-2 Cross-Domain Anchor Bridges (3x6 built
         strictly from after-3x6 3D vectors) + Expressive Discourse Constructions.
       - Pluggable External Leaf Store (`leaves_memory.sqlite`): washed high-confidence
         relational facts + top clean Q&A memory entries for instant <0.1s reload!

Usage:
    python examples/wash_150m_chinese_bigdata.py
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "outputs" / "big_chinese_tree"
BAIKE_DIR = ROOT / "data" / "chinese_open" / "baike_qa2019"

# Universal Chinese relation cues (fast regex pre-filter before jieba!)
REL_VERBS = (
    "属于", "称为", "叫做", "叫作", "简称", "又称", "是指",
    "含有", "包含", "包括", "富含", "具有", "带有", "组成",
    "导致", "引起", "造成", "产生", "形成", "促使", "引发", "诱发",
    "防止", "避免", "消除", "去除", "去掉", "减少", "抑制", "阻止", "缓解", "预防", "治疗", "清洗",
    "吸收", "释放", "散发", "转化", "变成", "变为", "分解", "溶解",
    "用于", "用来", "利用", "采用", "使用", "支持", "运行", "安装", "连接", "生产", "提供",
    "发明", "发现", "创立", "提出", "建立", "创造", "设计",
    "攻打", "进攻", "打败", "击败", "包围", "派", "派遣", "任命", "封", "分封", "杀", "杀死", "处死", "灭亡",
)
REL_VERB_SET = frozenset(REL_VERBS)
REL_PREFILTER_RE = re.compile("|".join(re.escape(v) for v in REL_VERBS) + "|的儿子|的父亲|是一种")

DISCOURSE_PATTERNS: list[tuple[str, str, str]] = [
    ("因果:因为…所以…", "因为", "所以"),
    ("因果:由于…导致…", "由于", "导致"),
    ("条件IF-ELSE:如果…就…", "如果", "就"),
    ("条件IF-ELSE:只要…就…", "只要", "就"),
    ("条件IF-ELSE:只有…才…", "只有", "才"),
    ("条件IF-ELSE:一旦…就…", "一旦", "就"),
    ("转折:虽然…但是…", "虽然", "但是"),
    ("递进:不仅…而且…", "不仅", "而且"),
    ("方法步骤:先…再…", "先", "再"),
    ("方法用途:用…可以…", "用", "可以"),
    ("定义句:…是一种…", "是", "一种"),
    ("组成句:…是由…组成", "由", "组成"),
    ("建议句:建议…避免…", "建议", "避免"),
    ("诊断句:引起…治疗…", "引起", "治疗"),
]

SPAM_RE = re.compile(r"(?:请采纳|楼主您好|以下为转载|http://|https://|www\.|QQ|加我微信|联系电话|求下载|下载地址|求种子)")
CLEAN_WS_RE = re.compile(r"[\r\n\t\u3000]+")
SENT_SPLIT_RE = re.compile(r"[。！？；]")


def map_baike_domain(cat: str) -> str | None:
    if not cat:
        return "综合常识"
    if any(k in cat for k in ("电脑", "网络", "软件", "硬件", "数码", "手机", "通信", "编程", "互联网", "电子")):
        return "科技数码"
    if any(k in cat for k in ("医疗", "健康", "疾病", "药品", "中医", "内科", "外科", "皮肤", "口腔", "心理", "保健", "营养", "育儿")):
        return "医疗健康"
    if any(k in cat for k in ("教育", "科学", "理工", "物理", "化学", "生物", "数学", "天文", "地理", "工程", "自然")):
        return "科学教育"
    if any(k in cat for k in ("生活", "美食", "烹饪", "家居", "家电", "购物", "穿衣", "宠物", "花鸟", "汽车", "交通", "旅游", "体育")):
        return "生活日常"
    if any(k in cat for k in ("商业", "理财", "经济", "金融", "法律", "职场", "创业", "税务", "财务", "保险", "房产")):
        return "商业法律"
    if any(k in cat for k in ("文化", "艺术", "历史", "文学", "语言", "哲学", "社会", "民生", "军事", "历史")):
        return "人文社会"
    if any(k in cat for k in ("游戏", "明星", "动漫", "星座", "影视", "娱乐", "八卦")):
        return None  # Skip noisy game/gossip spam to keep corpus razor clean!
    if any(k in cat for k in ("烦恼", "恋爱", "情感")):
        return "情感日常"
    return "综合常识"


def _build_byte_shards(path: Path, n_shards: int) -> list[tuple[str, int, int]]:
    size = path.stat().st_size
    if size == 0:
        return []
    step = max(1, size // n_shards)
    offsets: list[int] = [0]
    with path.open("rb") as fh:
        for i in range(1, n_shards):
            pos = i * step
            if pos >= size:
                break
            fh.seek(pos)
            fh.readline()  # advance to next full line boundary
            nxt = fh.tell()
            if nxt > offsets[-1] and nxt < size:
                offsets.append(nxt)
    offsets.append(size)
    return [(str(path), offsets[i], offsets[i + 1]) for i in range(len(offsets) - 1)]


def _worker_wash_baike_shard(args: tuple[str, int, int, int]) -> dict[str, Any]:
    """Worker: stream one byte-range shard of baike_qa JSONL with O(1) file memory."""
    import jieba  # type: ignore
    from bert_simple.multidomain_washer import CANONICAL_ALIASES, FastPOSNounGuard

    jieba.setLogLevel(20)
    pos_guard = FastPOSNounGuard()

    file_str, start_off, end_off, qa_sample_budget = args
    p = Path(file_str)

    n_raw = 0
    n_kept = 0
    domain_counts: Counter = Counter()
    discourse_counts: Counter = Counter()
    discourse_examples: dict[str, tuple[str, str]] = {}
    # Compressed fact leaves: (subj, rel, obj) -> [count, domain_set_str]
    leaf_counts: Counter = Counter()
    leaf_domains: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    leaf_sample_sent: dict[tuple[str, str, str], str] = {}
    # High-value clean QA pairs sampled evenly across domains for SQLite leaf store
    qa_rows: list[tuple[str, str, str, str]] = []  # (domain, title, answer_short, keywords_space)
    qa_per_domain: Counter = Counter()
    max_per_dom = max(200, qa_sample_budget // 6)

    def nearest_anchor(toks: list[str], start: int, step: int, max_d: int = 4) -> str | None:
        idx, steps = start, 0
        while 0 <= idx < len(toks) and steps < max_d:
            t = toks[idx]
            if len(t) == 1 and t in "，。、；：？！（）《》“”":
                break
            c = CANONICAL_ALIASES.get(t, t)
            if pos_guard.is_clean_anchor(c):
                return c
            idx += step
            steps += 1
        return None

    with p.open("rb") as fh:
        fh.seek(start_off)
        while fh.tell() < end_off:
            raw_line = fh.readline()
            if not raw_line:
                break
            n_raw += 1
            try:
                obj = json.loads(raw_line.decode("utf-8", errors="ignore"))
            except Exception:
                continue

            domain = map_baike_domain(str(obj.get("category", "")))
            if domain is None:
                continue

            title = CLEAN_WS_RE.sub(" ", str(obj.get("title", ""))).strip()
            ans = CLEAN_WS_RE.sub(" ", str(obj.get("answer", ""))).strip()
            if len(title) < 4 or len(ans) < 16 or len(ans) > 550:
                continue
            if SPAM_RE.search(ans):
                continue

            n_kept += 1
            domain_counts[domain] += 1

            # Extract first 2 clean sentences of answer for crisp washing
            sents = [s.strip() for s in SENT_SPLIT_RE.split(ans) if len(s.strip()) >= 10][:3]
            if not sents:
                continue
            short_ans = "。".join(sents[:2])[:180]

            # 1. Fast substring discourse skeleton count (zero regex overhead!)
            for sk_name, c1, c2 in DISCOURSE_PATTERNS:
                p1 = short_ans.find(c1)
                if p1 >= 0 and short_ans.find(c2, p1 + len(c1)) > p1:
                    discourse_counts[sk_name] += 1
                    if sk_name not in discourse_examples and 18 <= len(short_ans) <= 90:
                        discourse_examples[sk_name] = (domain, short_ans)

            # 2. Sample clean Q&A pairs across all domains for pluggable SQLite leaf store
            if len(qa_rows) < qa_sample_budget and qa_per_domain[domain] < max_per_dom:
                # Prioritize concise, informative Q&A (especially covering rich everyday topics)
                if 6 <= len(title) <= 45 and 20 <= len(short_ans) <= 160:
                    q_toks = [w.strip() for w in jieba.cut(title) if w.strip()]
                    kws = [CANONICAL_ALIASES.get(t, t) for t in q_toks if pos_guard.is_clean_anchor(CANONICAL_ALIASES.get(t, t))]
                    if len(kws) >= 2:
                        qa_rows.append((domain, title, short_ans, " ".join(dict.fromkeys(kws[:8]))))
                        qa_per_domain[domain] += 1

            # 3. Fast pre-filter: ONLY run jieba relation extraction on sentences containing a relation verb!
            for s in sents:
                if not REL_PREFILTER_RE.search(s):
                    continue
                toks = [w.strip() for w in jieba.cut(s) if w.strip()]
                L = len(toks)
                if L < 3:
                    continue
                for i, t in enumerate(toks):
                    if t in REL_VERB_SET:
                        if i >= 2 and "被" in toks[max(0, i - 4) : i]:
                            bi = max(k for k in range(max(0, i - 4), i) if toks[k] == "被")
                            o_w = nearest_anchor(toks, bi - 1, -1, 4)
                            s_w = nearest_anchor(toks, bi + 1, 1, i - bi)
                        elif i >= 2 and any(b in toks[max(0, i - 4) : i] for b in ("把", "将")):
                            bi = max(k for k in range(max(0, i - 4), i) if toks[k] in ("把", "将"))
                            s_w = nearest_anchor(toks, bi - 1, -1, 4)
                            o_w = nearest_anchor(toks, bi + 1, 1, i - bi)
                        else:
                            s_w = nearest_anchor(toks, i - 1, -1, 4)
                            o_w = nearest_anchor(toks, i + 1, 1, 4)
                        if s_w and o_w and s_w != o_w:
                            key = (s_w, t, o_w)
                            leaf_counts[key] += 1
                            leaf_domains[key].add(domain)
                            if key not in leaf_sample_sent:
                                leaf_sample_sent[key] = s[:100]
                    elif t == "一种" and i >= 2 and toks[i - 1] == "是":
                        s_w = nearest_anchor(toks, i - 2, -1, 4)
                        o_w = nearest_anchor(toks, i + 1, 1, 4)
                        if s_w and o_w and s_w != o_w:
                            key = (s_w, "属于", o_w)
                            leaf_counts[key] += 1
                            leaf_domains[key].add(domain)
                            if key not in leaf_sample_sent:
                                leaf_sample_sent[key] = s[:100]

    # Prune one-off noisy triples inside worker? Keep all >= 1 so cross-shard frequencies sum accurately!
    compact_leaves = [
        (k[0], k[1], k[2], cnt, sorted(leaf_domains[k]), leaf_sample_sent.get(k, ""))
        for k, cnt in leaf_counts.items()
    ]
    return {
        "n_raw": n_raw,
        "n_kept": n_kept,
        "domain_counts": dict(domain_counts),
        "discourse_counts": dict(discourse_counts),
        "discourse_examples": discourse_examples,
        "leaves": compact_leaves,
        "qa_rows": qa_rows,
    }


def build_and_persist_brain(
    merged_leaves: dict[tuple[str, str, str], dict[str, Any]],
    discourse_counts: Counter,
    discourse_examples: dict[str, tuple[str, str]],
    qa_rows: list[tuple[str, str, str, str]],
    meta_summary: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    """Wash merged leaves into fractal 3x6 Branches + Anchor Bridges and persist to disk!"""
    from bert_simple.fractal_3x6_bridge import _orthonormal_frame_from_two, _procrustes_so3
    from bert_simple.dynamic_3x6_engine import rodrigues_so3

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()

    # Keep high-confidence washed facts (freq >= 2 across 1.5M entries, OR from curated books!)
    high_conf = [
        (s, r, o, info)
        for (s, r, o), info in merged_leaves.items()
        if info["count"] >= 2 or info.get("from_book", False)
    ]

    by_rel: dict[str, list[tuple[str, str, str, dict]]] = defaultdict(list)
    for item in high_conf:
        by_rel[item[1]].append(item)

    # Automatic 2nd-order "找不同" predicate clustering across ALL 1.5M entries!
    active_rels = [r for r, items in by_rel.items() if len(items) >= 20]
    subj_c = {r: Counter({x[0]: x[3]["count"] for x in by_rel[r]}) for r in active_rels}
    obj_c = {r: Counter({x[2]: x[3]["count"] for x in by_rel[r]}) for r in active_rels}

    def c_cos(a: Counter, b: Counter) -> float:
        common = set(a.keys()) & set(b.keys())
        if not common:
            return 0.0
        dot = sum(a[k] * b[k] for k in common)
        return dot / (math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values())) + 1e-12)

    parent = {r: r for r in active_rels}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if len(by_rel[ra]) >= len(by_rel[rb]):
                parent[rb] = ra
            else:
                parent[ra] = rb

    for i, r1 in enumerate(active_rels):
        for r2 in active_rels[i + 1 :]:
            if "父子" in (r1, r2):
                continue
            sc = c_cos(subj_c[r1], subj_c[r2])
            oc = c_cos(obj_c[r1], obj_c[r2])
            sh_ch = bool(set(r1) & set(r2))
            if (sh_ch and (sc + oc) >= 0.22) or (sc >= 0.38 and oc >= 0.38):
                union(r1, r2)

    grouped: dict[str, list[str]] = defaultdict(list)
    for r in active_rels:
        grouped[find(r)].append(r)

    washed_branches = []
    for _, preds in grouped.items():
        preds_s = sorted(preds, key=lambda p: len(by_rel[p]), reverse=True)
        items = [x for p in preds_s for x in by_rel[p]]
        if len(items) < 40:
            continue
        washed_branches.append(("/".join(preds_s[:3]), preds_s, items))
    washed_branches.sort(key=lambda x: len(x[2]), reverse=True)

    # Construct independent Layer-1 3x6 matrices + after-3x6 3D role vectors
    branch_meta: list[dict[str, Any]] = []
    branch_M_list: list[np.ndarray] = []
    branch_role_y3d: list[dict[tuple[str, int], np.ndarray]] = []
    branch_role_ents: list[dict[int, set[str]]] = []
    branch_centers: list[np.ndarray] = []
    branch_role_centroids: list[dict[int, np.ndarray]] = []
    entity_branches: dict[str, set[tuple[int, int]]] = defaultdict(set)
    entity_domains: dict[str, set[str]] = defaultdict(set)

    for bid, (label, preds, items) in enumerate(washed_branches):
        Q3, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
        if np.linalg.det(Q3) < 0:
            Q3[:, 2] *= -1.0
        center, t1, t2 = Q3[:, 0], Q3[:, 1], Q3[:, 2]
        R6, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(6, 6)))
        M_b = (Q3 @ R6[:3, :]).astype(np.float32)  # 72 bytes!
        branch_M_list.append(M_b)
        branch_centers.append(center)

        # Top entities per branch for clean 3D role geometry (cap to top 2000 frequent entities per branch for speed)
        ent_freq: Counter = Counter()
        r_ents: dict[int, set[str]] = {0: set(), 1: set()}
        dom_c: Counter = Counter()
        total_mentions = 0
        for s, _, o, info in items:
            cnt = info["count"]
            total_mentions += cnt
            ent_freq[s] += cnt
            ent_freq[o] += cnt
            r_ents[0].add(s)
            r_ents[1].add(o)
            for d in info["domains"]:
                dom_c[d] += cnt
                entity_domains[s].add(d)
                entity_domains[o].add(d)

        top_ents = [e for e, _ in ent_freq.most_common(2500)]
        top_set = set(top_ents)
        r_ents[0] &= top_set
        r_ents[1] &= top_set

        y3_map: dict[tuple[str, int], np.ndarray] = {}
        rot1 = rodrigues_so3(t1, math.pi / 3.0)
        for idx, ent in enumerate(top_ents):
            phi = 2.0 * math.pi * idx / max(len(top_ents), 1)
            y0 = 0.90 * center + math.sqrt(1.0 - 0.90**2) * (math.cos(phi) * t1 + math.sin(phi) * t2)
            y0 /= float(np.linalg.norm(y0)) + 1e-12
            if ent in r_ents[0]:
                y3_map[(ent, 0)] = y0
                entity_branches[ent].add((bid, 0))
            if ent in r_ents[1]:
                y1 = rot1 @ y0
                y1 /= float(np.linalg.norm(y1)) + 1e-12
                y3_map[(ent, 1)] = y1
                entity_branches[ent].add((bid, 1))

        centroids: dict[int, np.ndarray] = {}
        for r in (0, 1):
            vecs = [y3_map[(e, r)] for e in r_ents[r] if (e, r) in y3_map]
            m = np.mean(np.stack(vecs, axis=0), axis=0) if vecs else center.copy()
            centroids[r] = m / (float(np.linalg.norm(m)) + 1e-12)

        branch_role_y3d.append(y3_map)
        branch_role_ents.append(r_ents)
        branch_role_centroids.append(centroids)
        branch_meta.append(
            {
                "branch_id": bid,
                "name": label,
                "predicates": preds,
                "unique_facts": len(items),
                "total_mentions": total_mentions,
                "top_domains": dom_c.most_common(4),
                "n_role0": len(r_ents[0]),
                "n_role1": len(r_ents[1]),
            }
        )

    # Layer-2 Cross-Domain 3x6 Anchor Bridges (strictly after-3x6 3D -> 6D -> 3x6!)
    B = len(washed_branches)
    cands = []
    for b1 in range(B):
        sh_self = sorted(branch_role_ents[b1][1] & branch_role_ents[b1][0])
        if len(sh_self) >= 12 or ("父子" in branch_meta[b1]["name"] and len(sh_self) >= 2):
            cands.append((len(sh_self), "chain_relay", b1, 1, b1, 0, sh_self))
        for b2 in range(b1 + 1, B):
            for sb, db in ((b1, b2), (b2, b1)):
                sh = sorted(branch_role_ents[sb][1] & branch_role_ents[db][0])
                if len(sh) >= 15:
                    cands.append((len(sh), "chain_relay", sb, 1, db, 0, sh))
            sh11 = sorted(branch_role_ents[b1][1] & branch_role_ents[b2][1])
            if len(sh11) >= 15:
                cands.append((len(sh11), "state_transition", b1, 1, b2, 1, sh11))
            sh00 = sorted(branch_role_ents[b1][0] & branch_role_ents[b2][0])
            if len(sh00) >= 15:
                cands.append((len(sh00), "agent_facet", b1, 0, b2, 0, sh00))

    cands.sort(key=lambda x: x[0], reverse=True)
    # Keep top 250 strongest bridges so core brain stays feather-light (< 30 KB!)
    cands = cands[:250]

    bridge_meta: list[dict[str, Any]] = []
    bridge_M_list: list[np.ndarray] = []
    rl = {0: "主位", 1: "客位"}
    for idx, (_, fk, b1, r1, b2, r2, anchors) in enumerate(cands):
        sample_a = anchors[:80]
        Y1 = np.column_stack([branch_role_y3d[b1][(a, r1)] for a in sample_a])
        Y2 = np.column_stack([branch_role_y3d[b2][(a, r2)] for a in sample_a])
        F1 = _orthonormal_frame_from_two(branch_role_centroids[b1][r1], branch_centers[b1])
        F2 = _orthonormal_frame_from_two(branch_role_centroids[b2][r2], branch_centers[b2])
        Q_1to2 = _procrustes_so3(np.concatenate([F1 * 2.0, Y1], axis=1), np.concatenate([F2 * 2.0, Y2], axis=1))
        W_up, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(3, 3)))
        if np.linalg.det(W_up) < 0:
            W_up[:, 2] *= -1.0
        M_br = np.concatenate([0.5 * (W_up @ Q_1to2), 0.5 * W_up], axis=1)
        M_pinv = 2.0 * M_br.T
        bridge_M_list.append(M_br.astype(np.float32))

        cos_vals = []
        for a in sample_a[:30]:
            y1, y2 = branch_role_y3d[b1][(a, r1)], branch_role_y3d[b2][(a, r2)]
            y2_hat = M_pinv[3:, :] @ (2.0 * (M_br @ np.concatenate([y1, np.zeros(3)])))
            y2_hat /= float(np.linalg.norm(y2_hat)) + 1e-12
            cos_vals.append(float(np.dot(y2_hat, y2)))

        bridge_meta.append(
            {
                "bridge_id": idx,
                "name": f"[{branch_meta[b1]['name']}:{rl[r1]}] ↔ [{branch_meta[b2]['name']}:{rl[r2]}]",
                "flow_kind": fk,
                "b1": b1,
                "r1": r1,
                "b2": b2,
                "r2": r2,
                "n_anchors": len(anchors),
                "sample_anchors": anchors[:12],
                "align_cos": round(float(np.mean(cos_vals)), 4),
            }
        )

    # Persist Core Brain (.npz + .json)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OUT_DIR / "fractal_3x6_brain.npz"
    np.savez_compressed(
        npz_path,
        branch_M=np.stack(branch_M_list, axis=0) if branch_M_list else np.zeros((0, 3, 6), dtype=np.float32),
        bridge_M=np.stack(bridge_M_list, axis=0) if bridge_M_list else np.zeros((0, 3, 6), dtype=np.float32),
    )

    total_3x6 = len(branch_M_list) + len(bridge_M_list)
    mat_kb = (total_3x6 * 18 * 4) / 1024.0

    brain_meta = {
        "summary": {
            **meta_summary,
            "high_conf_unique_facts": len(high_conf),
            "branches": len(branch_meta),
            "bridges": len(bridge_meta),
            "raw_3x6_kb": round(mat_kb, 2),
            "npz_disk_kb": round(npz_path.stat().st_size / 1024.0, 2),
        },
        "branches": branch_meta,
        "bridges": bridge_meta,
        "discourse_constructions": [
            {"name": k, "count": int(v), "example": list(discourse_examples.get(k, ("", "")))}
            for k, v in discourse_counts.most_common()
        ],
    }
    meta_path = OUT_DIR / "brain_meta.json"
    meta_path.write_text(json.dumps(brain_meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Persist Pluggable External Leaf Store (SQLite with indexed lookup -> instant <0.1s reload!)
    db_path = OUT_DIR / "leaves_memory.sqlite"
    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE facts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            subj TEXT NOT NULL,
            rel TEXT NOT NULL,
            obj TEXT NOT NULL,
            freq INTEGER NOT NULL,
            domains TEXT NOT NULL,
            sample TEXT NOT NULL
        );
        CREATE TABLE qa_leaves (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            domain TEXT NOT NULL,
            title TEXT NOT NULL,
            answer TEXT NOT NULL,
            keywords TEXT NOT NULL
        );
        CREATE TABLE qa_token_index (
            token TEXT NOT NULL,
            qa_id INTEGER NOT NULL
        );
        """
    )
    cur.executemany(
        "INSERT INTO facts (subj, rel, obj, freq, domains, sample) VALUES (?, ?, ?, ?, ?, ?)",
        (
            (s, r, o, info["count"], "·".join(sorted(info["domains"])), info["sample"])
            for s, r, o, info in high_conf
        ),
    )
    # Insert QA leaves + build inverted sparse token index for sub-millisecond disk recall!
    tok_pairs: list[tuple[str, int]] = []
    for idx, (dom, title, ans, kws) in enumerate(qa_rows, 1):
        cur.execute("INSERT INTO qa_leaves (id, domain, title, answer, keywords) VALUES (?, ?, ?, ?, ?)", (idx, dom, title, ans, kws))
        for kw in kws.split():
            tok_pairs.append((kw, idx))
    cur.executemany("INSERT INTO qa_token_index (token, qa_id) VALUES (?, ?)", tok_pairs)
    cur.executescript(
        """
        CREATE INDEX idx_facts_subj ON facts(subj);
        CREATE INDEX idx_facts_obj ON facts(obj);
        CREATE INDEX idx_facts_rel ON facts(rel);
        CREATE INDEX idx_qa_tok ON qa_token_index(token);
        """
    )
    conn.commit()
    conn.close()

    return {
        "npz_path": str(npz_path),
        "meta_path": str(meta_path),
        "db_path": str(db_path),
        "db_mb": db_path.stat().st_size / (1024 * 1024),
        "mat_kb": mat_kb,
        "build_s": time.perf_counter() - t0,
        "branch_meta": branch_meta,
        "bridge_meta": bridge_meta,
        "entity_domains": entity_domains,
        "entity_branches": entity_branches,
        "high_conf_count": len(high_conf),
    }


def main() -> None:
    t_all = time.perf_counter()
    print("=== 终极纯 CPU 多核流式大数据洗礼：147 万条 baike_qa2019 (1.52 GB) + 11 本跨领域书 ===\n")

    valid_path = BAIKE_DIR / "baike_qa_valid.json"
    train_path = BAIKE_DIR / "baike_qa_train.json"

    workers = 4  # Bounded RAM (~1 GB total across 4 workers reusing warm jieba dicts!)
    import jieba  # type: ignore

    jieba.setLogLevel(20)
    jieba.initialize()  # ensure jieba.cache exists before spawning workers
    shards: list[tuple[str, int, int, int]] = []
    if valid_path.is_file():
        for fp, s, e in _build_byte_shards(valid_path, 2):
            shards.append((fp, s, e, 2500))
    if train_path.is_file():
        n_train_shards = 24
        for fp, s, e in _build_byte_shards(train_path, n_train_shards):
            shards.append((fp, s, e, 3500))

    print(f"[Step 1] 启动 {workers} 个 CPU 进程并行流式冲刷 {len(shards)} 个分片（1.52 GB，内存恒定低占用）...", flush=True)
    t_baike = time.perf_counter()
    tot_raw = 0
    tot_kept = 0
    domain_totals: Counter = Counter()
    discourse_counts: Counter = Counter()
    discourse_examples: dict[str, tuple[str, str]] = {}
    merged_leaves: dict[tuple[str, str, str], dict[str, Any]] = {}
    qa_rows: list[tuple[str, str, str, str]] = []

    done_shards = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_worker_wash_baike_shard, sh) for sh in shards]
        for fut in as_completed(futs):
            res = fut.result()
            done_shards += 1
            tot_raw += res["n_raw"]
            tot_kept += res["n_kept"]
            domain_totals.update(res["domain_counts"])
            discourse_counts.update(res["discourse_counts"])
            for k, v in res["discourse_examples"].items():
                if k not in discourse_examples:
                    discourse_examples[k] = v
            for s, r, o, cnt, doms, sample in res["leaves"]:
                key = (s, r, o)
                slot = merged_leaves.get(key)
                if slot is None:
                    merged_leaves[key] = {"count": cnt, "domains": set(doms), "sample": sample, "from_book": False}
                else:
                    slot["count"] += cnt
                    slot["domains"].update(doms)
            qa_rows.extend(res["qa_rows"])
            if done_shards % 6 == 0 or done_shards == len(shards):
                print(
                    f"    进度 {done_shards:2d}/{len(shards)} | 已扫 {tot_raw:,} 条 | 高质保留 {tot_kept:,} 条 "
                    f"| 暂存去重叶子 {len(merged_leaves):,} | 耗时 {time.perf_counter()-t_baike:.1f}s",
                    flush=True,
                )

    t_b_end = time.perf_counter()
    print(
        f"  ✓ 1.52 GB baike_qa2019 并行洗礼完成！耗时 {t_b_end - t_baike:.1f} 秒 "
        f"(速度 {tot_raw / max(t_b_end - t_baike, 1e-6):,.0f} 条/秒)\n"
    )

    # Step 2: Merge our 11 washed books (史记/二十五史/资治通鉴/十万个为什么/生活技巧/百科/智力/成语/三十六计/孙子/周易)
    print("[Step 2] 并入 11 本书（360 万字，历史/科普/生活/百科/智力/成语/三十六计/孙子/周易）...", flush=True)
    from bert_simple.multidomain_washer import StreamingMultiDomainWasher

    books: list[tuple[str, str, Path]] = [
        ("史记", "历史", ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"),
        ("二十五史", "历史", ROOT / "data" / "history_washed" / "ershiwushi_segmented.txt"),
        ("资治通鉴", "历史", ROOT / "data" / "history_washed" / "zizhitongjian_segmented.txt"),
        ("十万个为什么", "科学教育", ROOT / "data" / "multidomain_washed" / "shiwan_youth_segmented.txt"),
        ("家庭生活技巧", "生活日常", ROOT / "data" / "multidomain_washed" / "life_tips_segmented.txt"),
        ("青少年百科", "科学教育", ROOT / "data" / "multidomain_washed" / "youth_encyc_segmented.txt"),
        ("智力开发百科", "科学教育", ROOT / "data" / "multidomain_washed" / "logic_iq_segmented.txt"),
        ("中华成语典故", "人文社会", ROOT / "data" / "multidomain_washed" / "idioms_segmented.txt"),
        ("三十六计", "人文社会", ROOT / "data" / "multidomain_washed" / "stratagems36_segmented.txt"),
        ("孙子兵法", "人文社会", ROOT / "data" / "multidomain_washed" / "sunzi_segmented.txt"),
        ("周易", "人文社会", ROOT / "data" / "multidomain_washed" / "zhouyi_segmented.txt"),
    ]
    bw = StreamingMultiDomainWasher(seed=42)
    for bkey, dom, path in books:
        if path.is_file():
            bw.stream_corpus(bkey, dom, path, index_all_qa=False)
    for lf in bw.leaves:
        dom = lf.source.split(":")[0]
        key = (lf.subj, lf.rel, lf.obj)
        slot = merged_leaves.get(key)
        if slot is None:
            merged_leaves[key] = {"count": 1, "domains": {dom}, "sample": lf.clause[:100], "from_book": True}
        else:
            slot["count"] += 1
            slot["domains"].add(dom)
            slot["from_book"] = True
    discourse_counts.update(bw.discourse_counts)
    print(f"  ✓ 并入 11 本书纯净叶子 {len(bw.leaves):,} 条 -> 全局去重叶子总数 {len(merged_leaves):,} 条\n", flush=True)

    # Step 3: Build Fractal 3x6 Core Brain + Persist SQLite External Leaf Store!
    print("[Step 3] 提炼分形 3×6 核心大脑（树枝 + 锚点桥）并持久化落盘...", flush=True)
    meta_summary = {
        "baike_raw_entries": tot_raw,
        "baike_kept_entries": tot_kept,
        "books_lines": bw.total_lines,
        "total_unique_raw_leaves": len(merged_leaves),
        "qa_leaves_indexed": len(qa_rows),
        "domain_distribution": dict(domain_totals.most_common()),
    }
    res = build_and_persist_brain(merged_leaves, discourse_counts, discourse_examples, qa_rows, meta_summary)
    total_s = time.perf_counter() - t_all

    print(
        f"\n================= 1.52 GB + 11 本书大数据洗礼最终战报 ({total_s:.1f} 秒纯 CPU) =================\n"
        f"  - 总洗礼语料: {tot_raw:,} 条中文问答 (高质保留 {tot_kept:,} 条) + {bw.total_lines:,} 句经典书籍\n"
        f"  - 去重叶子池: {len(merged_leaves):,} 条 -> 高置信反复印证叶子: {res['high_conf_count']:,} 条\n"
        f"  - 收敛出的 Layer-1 核心「树枝」(3×6): 仅 {len(res['branch_meta'])} 条！\n"
        f"  - 收敛出的 Layer-2 跨界「锚点桥」(3×6): {len(res['bridge_meta'])} 座！\n"
        f"  - ★ 核心大脑 3×6 矩阵总权重: 仅 {res['mat_kb']:.2f} KB ({res['npz_path']})\n"
        f"  - ★ 外挂叶子记忆库 (SQLite, 可瞬时加载): {res['db_mb']:.1f} MB ({res['db_path']})"
    )

    print("\n[A] 150 万级语料洗出的 Top 15 核心「关系树枝」:")
    for b in res["branch_meta"][:15]:
        doms = "、".join(f"{d}({c})" for d, c in b["top_domains"][:3])
        print(
            f"    - Branch #{b['branch_id']:02d} 【{b['name']:14s}】: 独立事实={b['unique_facts']:5d} "
            f"(印证{b['total_mentions']:6,d}次) | 合并={b['predicates'][:4]} | 分布={doms}"
        )

    print("\n[B] 150 万级真实中国话洗出的「表达构式树枝」(Top 10):")
    for k, v in discourse_counts.most_common(10):
        ex = discourse_examples.get(k, ("", ""))
        print(f"    - {k:22s}: {v:7,d} 次 | 例[{ex[0]}]: {ex[1][:50]}")

    print("\n[C] 见证奇迹——真实大数据里自动长出来的跨界超级锚点（「苹果」「病毒」「系统」「水」「压力」！）:")
    for ent in ["苹果", "病毒", "系统", "水", "手机", "电脑", "压力", "曹操", "刘邦"]:
        doms = sorted(res["entity_domains"].get(ent, set()))
        roles = res["entity_branches"].get(ent, set())
        if not doms:
            continue
        # Pull top 4 high-freq facts across DIFFERENT domains for this anchor!
        ent_facts = [
            (info["count"], s, r, o, sorted(info["domains"]))
            for (s, r, o), info in merged_leaves.items()
            if (s == ent or o == ent) and (info["count"] >= 2 or info.get("from_book"))
        ]
        ent_facts.sort(reverse=True)
        # Pick diverse-domain examples
        picked = []
        seen_d = set()
        for cnt, s, r, o, ds in ent_facts:
            tag = ds[0]
            if tag not in seen_d or len(picked) < 4:
                picked.append(f"{s}-{r}->{o}[{'/'.join(ds[:2])},×{cnt}]")
                seen_d.add(tag)
            if len(picked) >= 4:
                break
        print(f"    - 锚点 【{ent:3s}】 跨 {len(doms)} 领域 ({'·'.join(doms)}) | {len(roles):2d} 个 3×6 角色位")
        print(f"      代表关系: {' | '.join(picked)}")

    print("\n[D] 跨领域 Layer-2 3×6 锚点桥 Top 8 (严格 3×6 之后 3D->6D->3×6):")
    for br in res["bridge_meta"][:8]:
        print(
            f"    - Bridge #{br['bridge_id']:03d} ({br['flow_kind']:16s}) {br['name']} | "
            f"锚点={br['n_anchors']:4d}个 ({'、'.join(br['sample_anchors'][:6])}) | 跨桥cos={br['align_cos']:.4f}"
        )


if __name__ == "__main__":
    main()
