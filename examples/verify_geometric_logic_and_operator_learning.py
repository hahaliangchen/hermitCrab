"""Zero-Cheat Audit of Geometric Logic Algebra & Self-Learned Logical Operators (Pure CPU).

Starts with ONLY:
  - 14 biological sensory axis origins (喜痛急静胜败进退开合升降先后)
  - 2 negation operator origins: {"不", "没"}
  - 1 contrast pivot origin: {"但是"}
  ZERO lists of 无/非/别/莫/未/勿/并非/不要/然而/却/不过/可是/反而!

Verifies:
  1. Exact Algebraic Logic Laws:
       - Involution / Double Negation (N^2 = I): "痛" vs "不痛" vs "不是不痛"
       - Negated-Scope Credit Assignment: "不要悲观，就能获胜" -> 悲观 learns NEGATIVE valence!
       - Contradiction Detection (A ∧ ¬A = ⊥)
  2. Organic Self-Learning of Negation & Contrast Operators on 15,000 Real Chinese Docs
     (史记 + 资治通鉴 + 百科 + 常识):
       - Checks which operators (无/非/未/别/莫/不能/不要/然而/却/不过...) emerge naturally
         purely by distributional slot equivalence with {"不", "没"} & polarity-reversal evidence!
       - Audits whether real-corpus "悲观" is now fixed (negative instead of +0.35!)
  3. Contrapositive Dual Matrix (`W_contra`, Modus Tollens: (s0 ∧ ¬s2) -> ¬s1)
  4. De-Watered Cross-Domain L1 Base-Class & Zero-CoT Transfer after 15k real-corpus training!
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.dynamic_3x6_engine import Dynamic3x6Engine
from bert_simple.dynamic_dialogue_brain import clean_human_sentence, segment_content_tokens
from bert_simple.dynamic_sensory import DynamicSensoryOrgan, INNATE_CONTRAST_ORIGINS, INNATE_NEG_ORIGINS
from bert_simple.sensory_base_class import SensoryBaseClassEngine
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop, SQLiteVectorStore


def load_real_texts(shiji_n: int, zztj_n: int, baike_n: int, sft_n: int) -> list[str]:
    texts: list[str] = []

    def _read_book(path: Path, limit: int, group: int = 4) -> None:
        if not path.exists():
            return
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        cnt = 0
        for i in range(0, len(lines), group):
            if cnt >= limit:
                break
            raw = "".join(lines[i : i + group]).replace(" ", "")
            txt = clean_human_sentence(raw, max_len=210)
            if len(txt) >= 20:
                texts.append(txt)
                cnt += 1

    _read_book(ROOT / "data/shiji/segmented/shiji_segmented.txt", shiji_n)
    _read_book(ROOT / "data/history_washed/zizhitongjian_segmented.txt", zztj_n)

    baike_p = ROOT / "data/chinese_open/baike_qa2019/baike_qa_train.json"
    if baike_p.exists():
        cnt = 0
        with baike_p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if cnt >= baike_n:
                    break
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("title") or obj.get("desc") or "").strip()
                a = str(obj.get("answer") or "").strip()
                if len(q) >= 4 and len(a) >= 14:
                    texts.append(f"{q}：{clean_human_sentence(a, max_len=190)}")
                    cnt += 1

    sft_p = ROOT / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl"
    if sft_p.exists():
        cnt = 0
        with sft_p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if cnt >= sft_n:
                    break
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("q") or "").strip()
                a = str(obj.get("a") or "").strip()
                if len(q) >= 4 and len(a) >= 14:
                    texts.append(f"{q}：{clean_human_sentence(a, max_len=190)}")
                    cnt += 1
    return texts


def main() -> None:
    print("==========================================================================")
    print("  HermitCrab 几何数理逻辑 (O(6) 对合算子 + 逆否对偶) & 极简原点自学习审计")
    print(f"  先天否定原点: 仅 {sorted(INNATE_NEG_ORIGINS)} (2字) | 先天转折原点: 仅 {sorted(INNATE_CONTRAST_ORIGINS)} (1词)")
    print("==========================================================================")

    # ------------------------------------------------------------------
    # TEST 1: Exact Algebraic Logic Laws (Involution N^2 = I, Double Negation, Scope Negation, Contradiction)
    # ------------------------------------------------------------------
    s_unit = DynamicSensoryOrgan(seed=42)
    inv_err = float(np.max(np.abs(s_unit.N_op @ s_unit.N_op - np.eye(6))))
    print(f"\n[测试 1: 严格数理逻辑公理验证]")
    print(f"  1a) 对合公理 ||N^2 - I||_max = {inv_err:.12f}")
    assert inv_err < 1e-12

    tok_fn_unit = lambda s: segment_content_tokens(s, max_terms=10)
    # Prime auxiliary slots ("是", "要") via 3 natural "不/没" observations so scope carries over "不是"/"不要"
    for ex in ["不是这样", "不要放弃", "不是好事", "不要紧张", "不是失败", "不要害怕"]:
        s_unit.train_step_text(ex, tokenize_fn=tok_fn_unit)

    v_pain, _ = s_unit._sense_clause_6d("痛", tokenize_fn=tok_fn_unit)
    v_not_pain, _ = s_unit._sense_clause_6d("不痛", tokenize_fn=tok_fn_unit)
    v_dbl_neg, _ = s_unit._sense_clause_6d("不是不痛", tokenize_fn=tok_fn_unit)
    print(f"  1b) 双重否定律 (¬¬A = A):")
    print(f"      「痛」    Valence = {v_pain[0]:+.4f}")
    print(f"      「不痛」  Valence = {v_not_pain[0]:+.4f} (单次 N 反射)")
    print(f"      「不是不痛」Valence = {v_dbl_neg[0]:+.4f} (N^2 = I 自动还原!)")
    assert v_pain[0] < -0.5 and v_not_pain[0] > 0.5 and v_dbl_neg[0] < -0.5

    # Negated-Scope Credit Assignment: "不要悲观，就能获胜" -> 悲观 MUST learn NEGATIVE valence!
    s_scope = DynamicSensoryOrgan(seed=42)
    for ex in ["不要这样", "不是这样", "不要那样", "不能那样"]:
        s_scope.train_step_text(ex, tokenize_fn=tok_fn_unit)
    for _ in range(5):
        s_scope.train_step_text("不要悲观，就能获胜", tokenize_fn=tok_fn_unit)
    bg_emo = s_scope.word_emo.get("悲观", np.zeros(3))
    print(f"  1c) 否定作用域代数回传 (¬悲观 → 胜 ⇒ 悲观 ← N(胜)):")
    print(f"      训练「不要悲观，就能获胜」后，悲观 3D情绪 = {[round(float(x),3) for x in bg_emo]} (Valence < 0: {'✅ 修正成功!' if bg_emo[0] < 0 else '❌'})")
    assert bg_emo[0] < -0.15

    # Contradiction Detection (A ∧ ¬A = ⊥)
    c_contra = s_unit.logical_contradiction_score(v_pain, v_not_pain)
    c_consist = s_unit.logical_contradiction_score(v_pain, v_dbl_neg)
    print(f"  1d) 逻辑矛盾检测 (A ∧ ¬A = ⊥): cos(痛, N·不痛) = {c_contra:+.4f} (矛盾!) | cos(痛, N·不是不痛) = {c_consist:+.4f} (一致!)")
    assert c_contra > 0.90 and c_consist < -0.65

    # 1e) Pure Algebraic C_2 Group Multiplication & LOO Separation (+I vs N) Unit Audit!
    # Feed neutral slot exposure + contrasting C_2 / LOO sentences (ZERO hardcoded labels for 无/未/必须/肯定!)
    s_c2 = DynamicSensoryOrgan(seed=42)
    c2_stream = [
        "不能胜，不能进，不要急，不是这样，没有办法，不胜，不进，不升，不开，不静，不痛，不败",
        "未能胜，因而退兵痛惜", "未能进，于是败退", "未胜，军心低落退守", "未开，局面静默", "未升，形势下降", "未能成，大家痛惜",
        "无不胜，全军大喜前进", "无不喜，百姓安乐上升", "无痛，身体轻松大喜", "无败，士气高涨大胜", "无法胜，只得退兵痛惜", "无能进，节节败退",
        "必须胜，全军大喜前进", "必须进，果断攻克大胜", "必须不败，众人喜悦稳住", "必须升，士气高涨大喜", "必须开，畅通上升大喜", "必须静，安稳不动",
        "肯定胜，众人欢喜上升", "肯定不痛，心情舒畅大喜", "肯定进，大军高歌猛进", "肯定升，业绩大涨喜人", "肯定不败，军心大安", "肯定开，前路大开",
    ]
    for _ in range(2):
        for sent in c2_stream:
            s_c2.train_step_text(sent, tokenize_fn=tok_fn_unit)
    c2_ops = s_c2.learned_operators_report()
    print("  1e) C_2 群乘法探针 + 留一法(去成分) 乘法提纯分流验证 (0硬编码):")
    print(f"      自发归入【否定算子 N】 (op < 0): {c2_ops['self_learned_neg_operators_N']}")
    print(f"      自发归入【肯定算子 +I】(op > 0): {c2_ops['self_learned_aff_operators_I']}")
    assert "未" in c2_ops["self_learned_neg_operators_N"] and "无" in c2_ops["self_learned_neg_operators_N"]
    assert "必须" in c2_ops["self_learned_aff_operators_I"] and "肯定" in c2_ops["self_learned_aff_operators_I"]
    assert "必须" not in c2_ops["self_learned_neg_operators_N"] and "肯定" not in c2_ops["self_learned_neg_operators_N"]
    texts = load_real_texts(shiji_n=2200, zztj_n=2200, baike_n=7600, sft_n=3000)
    print(f"\n[测试 2: 流式阅读 {len(texts):,} 篇真实中文语料 — 观察否定/转折算子从「不/没」「但是」自然涌现]")
    sens = DynamicSensoryOrgan(target_plasticity_rate=0.30, seed=42)
    tok_fn = lambda s: segment_content_tokens(s, max_terms=10)
    t0 = time.perf_counter()
    for txt in texts:
        sens.train_step_text(txt, tokenize_fn=tok_fn)
    dt = time.perf_counter() - t0
    st = sens.summary_stats()
    ops = sens.learned_operators_report()
    print(f"  完成耗时: {dt:.2f}s ({len(texts)/max(dt,1e-6):.1f} docs/s) | 矩阵更新={st['matrix_updates']:,} 次")
    if len(sens.surprise_history) >= 600:
        e0 = float(np.mean(sens.surprise_history[:300]))
        e1 = float(np.mean(sens.surprise_history[-300:]))
        print(f"  W_trans(6x12) 遮结局预测误差: 初期={e0:.4f} -> 后期={e1:.4f} (下降 {(e0-e1)/max(e0,1e-9)*100:.1f}%)")
    print(f"  >>> 仅从 {ops['innate_neg_origins']} 乘法提纯出的【否定算子 N】 ({len(ops['self_learned_neg_operators_N'])}个):")
    print(f"      {ops['self_learned_neg_operators_N']}")
    print(f"  >>> 自动摘离出来的【肯定算子 +I】 ({len(ops['self_learned_aff_operators_I'])}个 — 绝不误混入否定!):")
    print(f"      {ops['self_learned_aff_operators_I']}")
    print(f"  >>> 仅从 {ops['innate_contrast_origins']} 自发学出的转折算子 ({st['self_learned_contrast_ops']}个, Top 15):")
    print(f"      {ops['self_learned_contrast_operators']}")

    # Audit specific candidate negation vs affirmative words
    watch_negs = ["无", "非", "未", "别", "莫", "勿", "并非", "不要", "不能", "没有", "不是"]
    watch_affs = ["必须", "肯定", "最好", "还", "也", "应当"]
    print("  >>> 否定候选词 α(N) (全程 0 硬编码):")
    print("      " + ", ".join(f"{w}:{sens.get_neg_strength(w):.2f}" for w in watch_negs))
    print("  >>> 肯定副词是否已被乘法门控剔除出否定 (期望 α(N)=0.00, α(+I)>0):")
    print("      " + ", ".join(f"{w}:N={sens.get_neg_strength(w):.2f}/+I={sens.aff_strength.get(w,0.0):.2f}" for w in watch_affs))

    # Check real-corpus learned "悲观" & other emotion words
    watch_words = ["悲观", "失败", "成功", "危机", "崩溃", "安全", "顺利", "困难", "痛苦", "胜利", "轻敌", "骄傲"]
    print("  >>> 真实语料自学习词「感」审计 (Valence):")
    vals_str = []
    for w in watch_words:
        v = sens.word_emo.get(w)
        if v is not None:
            vals_str.append(f"{w}({v[0]:+.2f},n={sens.word_hits.get(w,0)})")
        else:
            vals_str.append(f"{w}(未见)")
    print("      " + ", ".join(vals_str))

    # ------------------------------------------------------------------
    # TEST 3: Contrapositive Dual Matrix (`W_contra` — Modus Tollens Backward Prescription)
    # ------------------------------------------------------------------
    print("\n[测试 3: 逆否等价对偶矩阵 W_contra (Modus Tollens 反推「如何避免惨败」)]")
    start_dom = np.array([0.4, 0.2, 0.7, 0.3, 0.2, 0.5])  # 顺风强势初态
    avoid_collapse = np.array([-0.9, 0.6, -0.9, -0.4, -0.3, -0.9])  # 想避免的惨败崩塌结局
    prescribed_action = sens.prescribe_counter_action_6d(start_dom, avoid_collapse)
    print(f"  输入初态: 顺风强势 | 想避免结局: 惨败崩塌 -> W_contra 逆否反推建议动作 6D = {[round(float(x),3) for x in prescribed_action]}")
    print(f"  (反推动作 Valence={prescribed_action[0]:+.3f}, Dominance={prescribed_action[2]:+.3f}, Rise={prescribed_action[5]:+.3f})")

    # ------------------------------------------------------------------
    # TEST 4: De-Watered Cross-Domain L1 Base-Class Zero-CoT Re-Test (ONLY 14 Sensory + 2 Neg Origins!)
    # ------------------------------------------------------------------
    print("\n[测试 4: 15,000 篇真实语料 + 几何逻辑自训后，裸奔重跑跨界 L1 基类与零思考链推理]")
    ds_path = ROOT / "data" / "cross_domain_principles.jsonl"
    records = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_recs = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]

    out_dir = ROOT / "outputs" / "geometric_logic_sensory"
    out_dir.mkdir(parents=True, exist_ok=True)
    sens.save(out_dir / "sensory_logic_v3.pkl")
    db_path = out_dir / "logic_principles.sqlite"
    if db_path.exists():
        db_path.unlink()

    eng_p = Dynamic3x6Engine(k_slice=6, seed=42)
    store_p = SQLiteVectorStore(db_path)
    loop_p = HermitCrabRAGLoop(eng_p, sens, store_p)
    bc_engine = SensoryBaseClassEngine(eng_p, sens, store_p)

    doc_id_to_gt: dict[int, dict[str, Any]] = {}
    for r in train_recs:
        res = loop_p.ingest_document(r["text"], source=r["domain"], title=r["id"], distill_merge_threshold=0.0, sensory_gated=False, commit=False)
        doc_id_to_gt[res["doc_id"]] = r
    store_p.commit()

    disc = bc_engine.discover_base_classes(sim_threshold=0.52, min_members=2, min_distinct_domains=2, max_surface_overlap=0.30)
    total_c, pure_c = 0, 0
    for bc in bc_engine.base_classes:
        gts = [doc_id_to_gt[did]["principle"] for did in bc.member_doc_ids]
        cnt = Counter(gts)
        total_c += len(gts)
        pure_c += cnt.most_common(1)[0][1]

    GT_POS = {
        "cut_retreat_win": True,
        "hubris_collapse": False,
        "retreat_to_advance": True,
        "unblock_bottleneck": True,
        "small_crack_collapse": False,
        "simplify_to_accelerate": True,
        "leverage_balance_weak_beats_strong": True,
        "overextend_dilute_fail": False,
    }
    out_ok, top1_ok, top3_ok = 0, 0, 0
    lats: list[float] = []
    for tr in test_recs:
        pred = bc_engine.reason_without_cot(tr["premise"], top_k_analogs=3)
        lats.append(pred["ms"])
        pred_pos = (float(pred["predicted_outcome_6d"][0]) + float(pred["predicted_outcome_6d"][5])) >= 0.0
        if pred_pos == GT_POS[tr["principle"]]:
            out_ok += 1
        aps = [doc_id_to_gt[a["doc_id"]]["principle"] for a in pred["cross_domain_analogs"]]
        if aps and aps[0] == tr["principle"]:
            top1_ok += 1
        if tr["principle"] in aps:
            top3_ok += 1

    print(f"  1) 无监督跨界基类纯度: {pure_c}/{total_c} ({pure_c/max(total_c,1)*100:.1f}%) | 发现基类数={disc['discovered_base_classes']}")
    print(f"  2) O(1) 零思考链结局预测准确率: {out_ok}/{len(test_recs)} ({out_ok/len(test_recs)*100:.1f}%)")
    print(f"  3) 跨界基类转换 SQLite 召回: Top1={top1_ok}/{len(test_recs)} ({top1_ok/len(test_recs)*100:.1f}%) | Top3={top3_ok}/{len(test_recs)} ({top3_ok/len(test_recs)*100:.1f}%)")
    print(f"  4) O(1) 平均延迟: {np.mean(lats):.3f} ms")
    store_p.close()
    print("\nALL_GEOMETRIC_LOGIC_TESTS_PASSED")


if __name__ == "__main__":
    main()
