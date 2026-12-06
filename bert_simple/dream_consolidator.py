"""Closed-Loop Self-Dreaming Consolidator, Curiosity Gap Detector & Chinese Question Washer (Pure CPU).

Implements:
  1. Closed-Loop Self-Dreaming ("胡思乱想但必须闭环回起点"):
       - Mines triangle closures (A --R1--> B --R2--> C  <=>  A --R3--> C)
         and directed feedback cycles (A --R1--> B --R2--> C --R3--> A).
       - Consolidates recurring cross-entity patterns into DUAL-TRACK matrices:
           * Fast Track:  T_shortcut = T_R2 @ T_R1  (3x3 SO(3) one-step f(g(x)) jump)
           * Slow Track:  M_rule ([c_R1 || c_R2]) -> c_R3  (3x6 = 72B, reversible via M_rule^+)
       - Persists learned dream rules into `outputs/big_chinese_tree/dream_rules.{npz,json}`.
  2. Open-Loop Curiosity / Doubt Detector ("只要逻辑闭环就没有疑问感，缺一环就产生疑问！"):
       - Detects open 2-step chains A --R1--> B --R2--> C matching a consolidated rule
         (R1 ∘ R2 => R3) where A --R3--> C is missing, generating concrete curiosity hypotheses!
  3. Slow-Track Trajectory Fork Detector (D = S_A - S_B):
       - Compares two N-step operator sequences via 3xN state trajectory matrices to pinpoint
         exact shared prefix steps (||D_t|| == 0) vs the IF-ELSE divergence step (||D_t|| > 0).
  4. Chinese Question-Pattern Washer ("问句找不同"):
       - Washes all 89,000 real Chinese questions in leaves_memory.sqlite to discover finite
         questioning modes and map each mode to its underlying logical gap.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from .dynamic_3x6_engine import rodrigues_so3
from .multidomain_washer import CANONICAL_ALIASES

ROOT = Path(__file__).resolve().parents[1]
BRAIN_DIR = ROOT / "outputs" / "big_chinese_tree"

# Clean Chinese question-mode skeletons mapped to their underlying logical gap / thinking operator
QUESTION_MODES: list[tuple[str, str, re.Pattern]] = [
    ("对策求解 (…怎么办/怎么解决/如何处理)", "缺「方法/对策」→ 查治疗/防止/去除/步骤", re.compile(r"(怎么办|怎么解决|如何解决|怎么处理|如何处理|怎么治|如何治疗|怎么去除|怎么去|咋办)")),
    ("因果溯源 (为什么…/什么原因/怎么回事)", "缺「原因/机制」→ 查导致/引起/因为", re.compile(r"(为什么|为何|啥原因|什么原因|怎么回事|为啥|为何会)")),
    ("定义归属 (…是什么/什么意思/属于什么)", "缺「定义/类属」→ 查属于/称为/是一种", re.compile(r"(是什么|什么意思|叫什么|属于什么|啥意思|是指什么)")),
    ("属性成分 (…有什么/有哪些/含什么)", "缺「属性/成员集」→ 查含有/富含/具有/窗口归集", re.compile(r"(有什么|有哪些|有啥|含有什么|富含什么|包括哪些|都有哪些)")),
    ("对比找不同 (…和…有什么区别/不同)", "缺「差异分叉」→ 双锚点求交与求差", re.compile(r"(有什么区别|什么区别|有什么不同|什么不同|的区别|的不同|哪个好|哪款好)")),
    ("人物归属 (…是谁/有谁/哪位)", "缺「人物实体」→ 查专名实体/多跳/事件窗", re.compile(r"(是谁|有谁|都有谁|哪位|谁提|谁发|谁写|谁建)")),
    ("方法步骤 (怎么…/如何…/怎样…)", "缺「操作流程」→ 查使用/安装/先…再…", re.compile(r"(怎么|如何|怎样|咋样)")),
    ("真伪确认 (…吗/是不是/能不能/可不可以)", "缺「真值判定 IF-ELSE」→ 查支持/冲突验证", re.compile(r"(是不是|能不能|可不可以|会不会|有没有|行不行|吗[？?]?$)")),
    ("时间顺序 (什么时候/多久/后世/以前)", "缺「时间向量坐标」→ 时间 1D 感官运算", re.compile(r"(什么时候|几时|多久|多少年|哪一年|后世|之前|之后)")),
    ("位置方向 (在哪里/哪个方向/东南西北)", "缺「空间 3D 坐标」→ 空间 3D 感官运算", re.compile(r"(在哪里|在哪儿|哪儿|哪里|什么地方|什么方向|东南|西北)")),
]


class DreamConsolidator:
    """Self-dreaming cycle miner, dual-track 3x6 rule consolidator, and question-mode washer."""

    def __init__(self, brain_dir: Path = BRAIN_DIR, seed: int = 108):
        self.brain_dir = brain_dir
        self.db_path = brain_dir / "leaves_memory.sqlite"
        self.rng = np.random.default_rng(seed)

        # Graph caches loaded from SQLite facts
        self.out_adj: dict[str, list[tuple[str, str, int, str]]] = defaultdict(list)
        self.pair_edges: dict[tuple[str, str], list[tuple[str, int, str]]] = defaultdict(list)
        self.rel_centers_3d: dict[str, np.ndarray] = {}
        self.rel_ops_so3: dict[str, np.ndarray] = {}

        # Consolidated artifacts
        self.rules: list[dict[str, Any]] = []
        self.rule_lookup: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.rule_M_3x6: dict[int, np.ndarray] = {}
        self.rule_M_pinv: dict[int, np.ndarray] = {}
        self.rule_T_fast: dict[int, np.ndarray] = {}
        self.question_modes: list[dict[str, Any]] = []
        self.stats: dict[str, Any] = {}

        self._load_graph_and_ops()
        self._load_or_build_artifacts()

    def _load_graph_and_ops(self) -> None:
        conn = sqlite3.connect(str(self.db_path))
        rows = conn.execute("SELECT subj, rel, obj, freq, domains FROM facts WHERE freq >= 1").fetchall()
        conn.close()

        rels: set[str] = set()
        for s, r, o, f, d in rows:
            if s == o:
                continue
            self.out_adj[s].append((r, o, f, d))
            self.pair_edges[(s, o)].append((r, f, d))
            rels.add(r)

        # Assign deterministic unit 3D center vector + SO(3) operator per relation predicate
        for r in sorted(rels):
            c = self.rng.normal(0.0, 1.0, size=3)
            c /= float(np.linalg.norm(c)) + 1e-12
            ax = self.rng.normal(0.0, 1.0, size=3)
            ax /= float(np.linalg.norm(ax)) + 1e-12
            ang = float(self.rng.uniform(0.35, 1.15))
            self.rel_centers_3d[r] = c
            self.rel_ops_so3[r] = rodrigues_so3(ax, ang)

    def _load_or_build_artifacts(self) -> None:
        json_path = self.brain_dir / "dream_rules.json"
        npz_path = self.brain_dir / "dream_rules.npz"
        if json_path.is_file() and npz_path.is_file():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            self.rules = data.get("rules", [])
            self.question_modes = data.get("question_modes", [])
            self.stats = data.get("stats", {})
            npz = np.load(npz_path)
            m_arr = npz["rule_M_3x6"]
            t_arr = npz["rule_T_fast"]
            for i, r in enumerate(self.rules):
                self.rule_lookup[(r["r1"], r["r2"])].append(r)
                self.rule_M_3x6[i] = m_arr[i]
                self.rule_M_pinv[i] = np.linalg.pinv(m_arr[i])
                self.rule_T_fast[i] = t_arr[i]
        else:
            self.consolidate_and_persist()

    def consolidate_and_persist(self) -> dict[str, Any]:
        """Run full closed-loop self-dreaming + Chinese question-mode washing and persist."""
        t0 = time.perf_counter()

        # 1. Closed-loop dreaming across all 18,488 facts
        pair_totals: Counter = Counter()  # total open+closed attempts of (r1, r2)
        tri_closed: Counter = Counter()  # (r1, r2, r3) closed triangle counts
        tri_domains: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
        tri_examples: dict[tuple[str, str, str], list[str]] = defaultdict(list)
        total_cycles = 0

        for a, edges_ab in self.out_adj.items():
            for r1, b, _, d1 in edges_ab:
                for r2, c, _, d2 in self.out_adj.get(b, ()):
                    if c == a or c == b:
                        continue
                    pair_totals[(r1, r2)] += 1
                    if (a, c) in self.pair_edges:
                        for r3, _, d3 in self.pair_edges[(a, c)]:
                            sig = (r1, r2, r3)
                            tri_closed[sig] += 1
                            for dom in (d1.split("·")[0], d2.split("·")[0], d3.split("·")[0]):
                                if dom:
                                    tri_domains[sig][dom] += 1
                            if len(tri_examples[sig]) < 3:
                                tri_examples[sig].append(f"{a}─{r1}→{b}─{r2}→{c} ⇐闭环⇒ {a}─{r3}→{c}")
                    if (c, a) in self.pair_edges:
                        total_cycles += 1

        # 2. Filter into high-confidence consolidated dual-track rules!
        # Prioritize non-trivial cross-relation rules as well as strong transitive rules
        candidates = []
        for (r1, r2, r3), closed_n in tri_closed.items():
            if closed_n < 8:
                continue
            tot_n = max(pair_totals[(r1, r2)], closed_n)
            conf = closed_n / tot_n
            # Bonus for cross-relation discovery (r1 != r2 or r2 != r3) so interesting laws surface cleanly
            diversity_bonus = 1.35 if len({r1, r2, r3}) >= 2 else 1.0
            score = closed_n * math.sqrt(conf) * diversity_bonus
            candidates.append((score, closed_n, conf, r1, r2, r3))

        candidates.sort(reverse=True)
        top_cands = candidates[:120]

        self.rules.clear()
        self.rule_lookup.clear()
        self.rule_M_3x6.clear()
        self.rule_M_pinv.clear()
        self.rule_T_fast.clear()

        m_list = []
        t_list = []
        for idx, (_, closed_n, conf, r1, r2, r3) in enumerate(top_cands):
            c1 = self.rel_centers_3d[r1]
            c2 = self.rel_centers_3d[r2]
            c3 = self.rel_centers_3d[r3]
            z6 = np.concatenate([c1, c2], axis=0)  # (6,)
            # Slow-Track reversible 3x6 rule matrix: M_rule @ z6 = c3 (minimum-norm exact solution!)
            M_rule = np.outer(c3, z6) / (float(np.dot(z6, z6)) + 1e-12)  # (3, 6), 72 bytes in f32!
            # Verify forward & reverse reconstruction
            y_fwd = M_rule @ z6
            fwd_cos = float(np.dot(y_fwd, c3) / (np.linalg.norm(y_fwd) * np.linalg.norm(c3) + 1e-12))
            M_pinv = np.linalg.pinv(M_rule)
            z_rev = M_pinv @ c3
            rev_cos1 = float(np.dot(z_rev[:3], c1) / (np.linalg.norm(z_rev[:3]) * np.linalg.norm(c1) + 1e-12))
            rev_cos2 = float(np.dot(z_rev[3:], c2) / (np.linalg.norm(z_rev[3:]) * np.linalg.norm(c2) + 1e-12))

            # Fast-Track shortcut matrix: T_fast = T_R2 @ T_R1 (one-step f(g(x))!)
            T_fast = self.rel_ops_so3[r2] @ self.rel_ops_so3[r1]

            m_list.append(M_rule.astype(np.float32))
            t_list.append(T_fast.astype(np.float32))
            self.rule_M_3x6[idx] = M_rule
            self.rule_M_pinv[idx] = M_pinv
            self.rule_T_fast[idx] = T_fast

            doms = [d for d, _ in tri_domains[(r1, r2, r3)].most_common(3)]
            rule_obj = {
                "rule_id": idx,
                "r1": r1,
                "r2": r2,
                "r3": r3,
                "formula": f"[{r1}] ∘ [{r2}]  ⇒  [{r3}]",
                "support": int(closed_n),
                "confidence": round(conf, 4),
                "domains": doms,
                "fwd_cos": round(fwd_cos, 4),
                "rev_cos": round(0.5 * (rev_cos1 + rev_cos2), 4),
                "examples": tri_examples[(r1, r2, r3)],
            }
            self.rules.append(rule_obj)
            self.rule_lookup[(r1, r2)].append(rule_obj)

        # 3. Wash ALL 89,000 real Chinese question titles in leaves_memory.sqlite!
        conn = sqlite3.connect(str(self.db_path))
        titles = [r[0] for r in conn.execute("SELECT title FROM qa_leaves").fetchall()]
        conn.close()

        q_counts: Counter = Counter()
        q_samples: dict[str, list[str]] = defaultdict(list)
        matched_total = 0
        for title in titles:
            for name, gap_desc, pat in QUESTION_MODES:
                if pat.search(title):
                    q_counts[name] += 1
                    matched_total += 1
                    if len(q_samples[name]) < 3 and 8 <= len(title) <= 32:
                        q_samples[name].append(title)
                    break

        mode_desc_map = {n: g for n, g, _ in QUESTION_MODES}
        self.question_modes = [
            {
                "mode": name,
                "logical_gap": mode_desc_map[name],
                "count": int(cnt),
                "ratio_pct": round(100.0 * cnt / max(len(titles), 1), 1),
                "samples": q_samples[name],
            }
            for name, cnt in q_counts.most_common()
        ]

        dt_ms = (time.perf_counter() - t0) * 1000.0
        npz_path = self.brain_dir / "dream_rules.npz"
        np.savez_compressed(
            npz_path,
            rule_M_3x6=np.stack(m_list, axis=0) if m_list else np.zeros((0, 3, 6), dtype=np.float32),
            rule_T_fast=np.stack(t_list, axis=0) if t_list else np.zeros((0, 3, 3), dtype=np.float32),
        )
        rules_kb = (len(m_list) * (18 + 9) * 4) / 1024.0
        self.stats = {
            "total_closed_triangles": int(sum(tri_closed.values())),
            "total_feedback_cycles": int(total_cycles),
            "consolidated_rules": len(self.rules),
            "dual_track_kb": round(rules_kb, 2),
            "washed_questions": len(titles),
            "question_coverage_pct": round(100.0 * matched_total / max(len(titles), 1), 1),
            "dream_ms": round(dt_ms, 1),
        }
        json_path = self.brain_dir / "dream_rules.json"
        json_path.write_text(
            json.dumps({"stats": self.stats, "rules": self.rules, "question_modes": self.question_modes}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return self.stats

    def dream_around_entity(self, entity: str, max_closed: int = 8, max_open: int = 6) -> dict[str, Any]:
        """Run interactive closed-loop dreaming AND open-loop curiosity gap detection around `entity`!"""
        seed = CANONICAL_ALIASES.get(entity.strip(), entity.strip())
        closed_dreams: list[dict[str, Any]] = []
        open_curiosities: list[dict[str, Any]] = []
        seen_c: set[tuple] = set()
        seen_o: set[tuple] = set()

        for r1, b, f1, _ in self.out_adj.get(seed, ()):
            # 1) 2-step reciprocal loop back to seed
            for r2, f2, _ in self.pair_edges.get((b, seed), ()):
                if r1 != r2 and len(closed_dreams) < max_closed:
                    k = ("2step", r1, b, r2)
                    if k not in seen_c:
                        seen_c.add(k)
                        closed_dreams.append(
                            {
                                "kind": "2步互逆闭环",
                                "path": f"{seed} ──[{r1}]──▶ {b} ──[{r2}]──▶ {seed}",
                                "rule": f"[{r1}] ∘ [{r2}] = 闭环",
                            }
                        )
            # 2) 3-step triangle closure (or OPEN LOOP curiosity gap!)
            for r2, c, f2, _ in self.out_adj.get(b, ()):
                if c == seed or c == b:
                    continue
                if (seed, c) in self.pair_edges:
                    for r3, _, _ in self.pair_edges[(seed, c)]:
                        if len(closed_dreams) >= max_closed:
                            break
                        k = ("tri", r1, b, r2, c, r3)
                        if k not in seen_c:
                            seen_c.add(k)
                            closed_dreams.append(
                                {
                                    "kind": "三角推理闭环 (逻辑自洽)",
                                    "path": f"{seed} ──[{r1}]──▶ {b} ──[{r2}]──▶ {c}  ⇐闭环⇒  {seed} ──[{r3}]──▶ {c}",
                                    "rule": f"[{r1}] ∘ [{r2}] ⇒ [{r3}]",
                                }
                            )
                else:
                    # OPEN LOOP! Check if (r1, r2) matches a consolidated dream rule -> CURIOSITY GAP!
                    matched_rules = self.rule_lookup.get((r1, r2), [])
                    if matched_rules and len(open_curiosities) < max_open:
                        top_r = matched_rules[0]
                        r3_pred = top_r["r3"]
                        k = (r1, b, r2, c, r3_pred)
                        if k not in seen_o:
                            seen_o.add(k)
                            open_curiosities.append(
                                {
                                    "hypothesis": f"{seed} ──[{r3_pred}?]──▶ {c}",
                                    "question": f"已知「{seed}{r1}{b}」且「{b}{r2}{c}」，按巩固规律 {top_r['formula']}（闭环印证 {top_r['support']} 次），是不是意味着「{seed}{r3_pred}{c}」？",
                                    "via_rule": top_r["formula"],
                                    "confidence": top_r["confidence"],
                                }
                            )

        return {
            "entity": seed,
            "closed_dreams": closed_dreams,
            "open_curiosities": open_curiosities,
        }

    def compare_trajectories(self, seq_a: list[str], seq_b: list[str]) -> dict[str, Any]:
        """Slow-track 3xN state trajectory diff D = S_A - S_B: detects exact prefix match & IF-ELSE fork!"""
        n = min(len(seq_a), len(seq_b))
        if n == 0:
            return {"ok": False, "error": "序列为空"}

        s0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        sa, sb = s0.copy(), s0.copy()
        step_diffs: list[dict[str, Any]] = []
        fork_step = None

        for i in range(n):
            ra, rb = seq_a[i], seq_b[i]
            ta = self.rel_ops_so3.get(ra)
            tb = self.rel_ops_so3.get(rb)
            if ta is None:
                ta = rodrigues_so3(np.array([0.0, 0.0, 1.0]), 0.4 + 0.1 * (abs(hash(ra)) % 7))
            if tb is None:
                tb = rodrigues_so3(np.array([0.0, 0.0, 1.0]), 0.4 + 0.1 * (abs(hash(rb)) % 7))
            sa = ta @ sa
            sb = tb @ sb
            diff_norm = float(np.linalg.norm(sa - sb))
            if fork_step is None and diff_norm > 1e-6:
                fork_step = i + 1
            step_diffs.append(
                {
                    "step": i + 1,
                    "op_a": ra,
                    "op_b": rb,
                    "diff_norm": round(diff_norm, 4),
                    "status": "公共前缀 (差=0)" if diff_norm <= 1e-6 else "分叉点 (IF-ELSE 分流!)" if fork_step == i + 1 else "分叉延续",
                }
            )

        return {
            "ok": True,
            "seq_a": seq_a[:n],
            "seq_b": seq_b[:n],
            "shared_prefix_len": (fork_step - 1) if fork_step else n,
            "fork_step": fork_step,
            "steps": step_diffs,
        }


if __name__ == "__main__":
    dc = DreamConsolidator()
    st = dc.consolidate_and_persist()
    print("=== Dream Consolidation & Chinese Question Washing Done ===")
    print(json.dumps(st, ensure_ascii=False, indent=2))
    print("\nTop 8 Cross-Relation Learned Rules (Dual-Track 3x6):")
    shown = 0
    for r in dc.rules:
        if len({r["r1"], r["r2"], r["r3"]}) >= 2:
            print(f"  {r['formula']:26s} | 印证={r['support']:3d} | conf={r['confidence']:.3f} | fwd={r['fwd_cos']} rev={r['rev_cos']} | 例: {r['examples'][0]}")
            shown += 1
            if shown >= 8:
                break
    print("\nWashed Chinese Question Modes (from 89,000 real questions):")
    for qm in dc.question_modes:
        print(f"  {qm['mode']:32s} | {qm['count']:5d} ({qm['ratio_pct']:4.1f}%) | {qm['logical_gap']}")
    print("\nCuriosity / Dream Check around 【病毒】:")
    dr = dc.dream_around_entity("病毒", max_closed=3, max_open=3)
    for c in dr["closed_dreams"]:
        print("  [闭环]", c["path"])
    for o in dr["open_curiosities"]:
        print("  [疑问感!]", o["question"])
