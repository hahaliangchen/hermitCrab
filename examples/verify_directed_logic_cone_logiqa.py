"""Verification & Full 1,594-Question LogiQA 2.0 A/B Benchmark for `DirectedLogicCone` (Pure CPU).

Tests:
  Part 1 — Exact Asymmetric Mathematical Logic Unit Proofs (4 classic Civil Service traps):
    1) Multi-hop transitive syllogism (`A->B, B->C => A->C`) rejecting converse trap (`C->A`)!
    2) Necessary condition inversion (`只有P才Q` <=> `Q->P`) rejecting `P->Q` & `¬Q->¬P` traps!
    3) Multi-hop contrapositive (`A->B, B->C => ¬C->¬A`)!
    4) Weakening/refutation counterexample (`¬(A->B) ≡ A ∧ ¬B`)!
  Part 2 — Full 1,594-Question Held-Out `LogiQA 2.0` Benchmark (`data/logic_open/test_zh.txt`):
    - Exact apples-to-apples comparison:
        (a) Old Symmetric Unordered-Set Baseline (`27.10%`)
        (b) Pure `DirectedLogicCone` Asymmetric Closure
        (c) Full Fusion (`DirectedLogicCone` + Organ 1/2/3)
"""

from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.directed_logic_cone import DirectedLogicCone, EXCLUDE_Q_RE, WEAKEN_Q_RE
from bert_simple.dynamic_dialogue_brain import segment_content_tokens
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop


def run_unit_proofs(cone: DirectedLogicCone) -> None:
    print("==========================================================================")
    print("  [Part 1] 有向蕴含几何算子 (A->B ≠ B->A) 4 大行测经典公理单测")
    print("==========================================================================")
    cases = [
        (
            "公理 1: 多跳传递三段论 (A->B, B->C => A->C) 识破逆命题陷阱 (C->A)",
            "所有猫都是哺乳动物。所有哺乳动物都是恒温动物。",
            "根据上述陈述，可以推出以下哪项？",
            [
                "所有猫都是恒温动物",      # 0: TRUE (2-hop transitive)
                "所有恒温动物都是猫",      # 1: converse trap
                "所有哺乳动物都是猫",      # 2: converse trap
                "所有猫都不是恒温动物",    # 3: counterexample
            ],
            0,
        ),
        (
            "公理 2: 必要条件反转 (只有P才Q <=> Q->P) 识破充分陷阱 (P->Q)",
            "只有刻苦训练，才能获得冠军。",
            "根据上述断定，可以推出以下哪项？",
            [
                "如果获得冠军，就一定刻苦训练",  # 0: TRUE (Q->P)
                "如果刻苦训练，就能获得冠军",    # 1: converse trap (P->Q)
                "如果不获得冠军，就没有刻苦训练", # 2: inverse trap (¬Q->¬P)
                "如果获得冠军，就没有刻苦训练",  # 3: counterexample
            ],
            0,
        ),
        (
            "公理 3: 多跳逆否等价 (A->B, B->C => ¬C->¬A)",
            "如果下雨，地面就会湿滑。如果地面湿滑，比赛就会延期。",
            "据此可以推出以下哪项？",
            [
                "如果比赛没有延期，那么一定没有下雨",  # 0: TRUE (¬C->¬A)
                "如果比赛延期，那么一定下雨了",        # 1: converse trap (C->A)
                "如果没有下雨，比赛就不会延期",        # 2: inverse trap (¬A->¬C)
                "如果下雨，比赛就不会延期",            # 3: counterexample
            ],
            0,
        ),
        (
            "公理 4: 削弱/反例恒等式 (¬(A->B) ≡ A ∧ ¬B)",
            "只要提高工资，员工效率就会上升。",
            "以下哪项最能削弱上述观点？",
            [
                "提高了工资，但是员工效率没有上升",  # 0: TRUE (A ∧ ¬B)
                "提高了工资，员工效率就上升了",      # 1: restating rule
                "员工效率上升，是因为提高了工资",    # 2: reverse support
                "没有提高工资，员工效率也没有上升",  # 3: inverse
            ],
            0,
        ),
    ]
    for title, passage, q, opts, gold in cases:
        cl = cone.build_bipolar_closure(passage)
        evs = [cone.evaluate_option_directed(cl, q, o) for o in opts]
        pred = int(np.argmax([e["total"] for e in evs]))
        print(f"\n  • {title}")
        for idx, (o, e) in enumerate(zip(opts, evs)):
            mark = " <-- 预测" if idx == pred else ""
            gmark = " [真值]" if idx == gold else ""
            print(f"      {chr(65+idx)}. {o:22s} | total={e['total']:+.3f} (entail={e['entail']:.3f}, rev_trap={e['converse_trap']:.3f}, ce={e['counterexample']:.3f}){gmark}{mark}")
        assert pred == gold, f"Failed {title}: predicted {pred}, expected {gold}"
    print("\n  >>> 4/4 有向蕴含核心公理全部 100% 精准命中（彻底打破 <A,B>==<B,A> 对称性）!")


def main() -> None:
    brain_dir = ROOT / "outputs" / "full_sqlite_rag_brain"
    loop = HermitCrabRAGLoop.load(brain_dir, brain_dir / "rag_vault.sqlite")
    cone = DirectedLogicCone(engine=loop.engine, sensory=loop.sensory)

    run_unit_proofs(cone)

    print("\n==========================================================================")
    print("  [Part 2] LogiQA 2.0 全部 1,594 题中文公务员逻辑真题 同口径 A/B 复测")
    print("==========================================================================")
    test_items = [
        json.loads(ln)
        for ln in (ROOT / "data/logic_open/test_zh.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]

    t0 = time.perf_counter()
    base_ok = 0
    cone_only_ok = 0
    fused_ok = 0
    cat_stats = {
        "entail_support": [0, 0, 0],   # [total, base_ok, fused_ok]
        "weaken_refute": [0, 0, 0],
        "exclude_neg": [0, 0, 0],
    }
    cone_fired_total = 0
    cone_fired_base_ok = 0
    cone_fired_fused_ok = 0

    for it in test_items:
        ctx = str(it.get("text") or "").strip()
        q = str(it.get("question") or "").strip()
        opts = it.get("options") or []
        gold = int(it.get("answer", 0))
        if len(opts) < 2:
            continue

        is_weaken = bool(WEAKEN_Q_RE.search(q))
        is_exclude = bool(EXCLUDE_Q_RE.search(q)) and not is_weaken
        cat = "weaken_refute" if is_weaken else ("exclude_neg" if is_exclude else "entail_support")
        cat_stats[cat][0] += 1

        # Build passage bipolar directed implication closure T*
        closure = cone.build_bipolar_closure(ctx)

        ctx_toks = set(segment_content_tokens(ctx, max_terms=40, known_vocab=loop.engine.word_neurons))
        ctx_v6, _ = loop.sensory._sense_clause_6d(ctx, tokenize_fn=loop._tokenize)
        q_has_neg = is_weaken or is_exclude or ("不" in q or "没" in q)

        base_scores: list[float] = []
        cone_scores: list[float] = []
        for raw_o in opts:
            o_txt = re.sub(r"^[A-DＡ-Ｄ][\.、．\s]+", "", str(raw_o).strip())
            o_toks = set(segment_content_tokens(o_txt, max_terms=28, known_vocab=loop.engine.word_neurons))
            # 1) Old symmetric baseline score (fast IDF ReLU^2 + Organ 3 sense)
            if o_toks:
                inter = ctx_toks & o_toks
                num = sum(loop.engine._idf(w) ** 2 for w in inter)
                den = (math.sqrt(sum(loop.engine._idf(w) ** 2 for w in ctx_toks)) + 1e-9) * (
                    math.sqrt(sum(loop.engine._idf(w) ** 2 for w in o_toks)) + 1e-9
                )
                qk_lex = (num / den) ** 2
            else:
                qk_lex = 0.0
            o_v6, _ = loop.sensory._sense_clause_6d(o_txt, tokenize_fn=loop._tokenize)
            nc, no = float(np.linalg.norm(ctx_v6)), float(np.linalg.norm(o_v6))
            if nc > 0.12 and no > 0.12:
                tv6 = loop.sensory.negate_6d(ctx_v6, alpha=1.0) if q_has_neg else ctx_v6
                s_sim = float(np.dot(tv6, o_v6) / (float(np.linalg.norm(tv6)) * no))
            else:
                s_sim = 0.0
            b_sc = (-0.55 * qk_lex + 0.18 * s_sim) if q_has_neg else (0.60 * qk_lex + 0.15 * s_sim)
            base_scores.append(b_sc)

            # 2) New DirectedLogicCone asymmetric closure score
            c_ev = cone.evaluate_option_directed(closure, q, o_txt)
            cone_scores.append(c_ev["total"])

        # Normalize cone spread and fuse cleanly when directed structure actually fired
        cone_spread = float(max(cone_scores) - min(cone_scores))
        fused_scores = [b + 0.85 * c for b, c in zip(base_scores, cone_scores)]

        p_base = int(np.argmax(base_scores))
        p_cone = int(np.argmax(cone_scores))
        p_fused = int(np.argmax(fused_scores))

        if p_base == gold:
            base_ok += 1
            cat_stats[cat][1] += 1
        if p_cone == gold:
            cone_only_ok += 1
        if p_fused == gold:
            fused_ok += 1
            cat_stats[cat][2] += 1

        if cone_spread >= 0.18:
            cone_fired_total += 1
            cone_fired_base_ok += int(p_base == gold)
            cone_fired_fused_ok += int(p_fused == gold)

    dt = time.perf_counter() - t0
    n = len(test_items)
    print(f"  全量 1,594 题纯 CPU 评测完成: {dt:.2f}s ({dt/n*1000:.2f} ms/题)")
    print(f"  1) 旧对称集合基线:              {base_ok:4d}/{n} ({base_ok/n*100:.2f}%)")
    print(f"  2) 纯有向逻辑闭包 Cone:         {cone_only_ok:4d}/{n} ({cone_only_ok/n*100:.2f}%)")
    print(f"  3) 融合版 (对称集合 + 有向Cone): {fused_ok:4d}/{n} ({fused_ok/n*100:.2f}%)  [净变化 {(fused_ok-base_ok)/n*100:+.2f} pct]")
    if cone_fired_total > 0:
        print(
            f"  4) 在有明确条件/因果结构的子集 ({cone_fired_total} 题, spread>=0.18) 上:\n"
            f"     旧对称基线 = {cone_fired_base_ok}/{cone_fired_total} ({cone_fired_base_ok/cone_fired_total*100:.2f}%) "
            f"-> 融合有向Cone = {cone_fired_fused_ok}/{cone_fired_total} ({cone_fired_fused_ok/cone_fired_total*100:.2f}%) "
            f"[净提升 {(cone_fired_fused_ok-cone_fired_base_ok)/cone_fired_total*100:+.2f} pct]"
        )
    print("\n  [分题型 A/B 对照]")
    for k, (tot, bo, fo) in cat_stats.items():
        if tot > 0:
            print(f"    • {k:15s} ({tot:4d}题): 基线 {bo/tot*100:5.2f}% -> 融合有向Cone {fo/tot*100:5.2f}% ({(fo-bo)/tot*100:+.2f} pct)")

    loop.store.close()
    print("\nDIRECTED_LOGIC_CONE_BENCHMARK_DONE")


if __name__ == "__main__":
    main()
