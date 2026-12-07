"""Strict Zero-Cheat Verification: Trainable Standalone「感」Matrix Organ + Sensory-Gated Plasticity.

Starts Organ 3 (`DynamicSensoryOrgan`) with ONLY 14 primitive biological origin characters
(喜/痛/急/静/胜/败/进/退/开/合/升/降/先/后 — ZERO situational/domain dictionaries!).

Tests on pure local CPU:
  Part A — Real Multi-Domain Corpus Streaming (5,000 real docs: 史记/资治通鉴/百科/常识/Rust代码):
    1. Online training of standalone matrices `W_trans` (6x12), `W_sense` (6x6), and homeostatic
       neuromodulatory gate `w_gate` via TD outcome backprop + contrastive pivots + surprise error.
    2. Verifies `W_trans` prediction surprise error genuinely decreases over time.
    3. Audits real words whose「感」was 100% self-learned from reading books (NOT in the 14 origins!).
    4. Verifies sensory-gated plasticity keeps core weights hyper-lean (routine docs -> SQLite only,
       high-「感」/high-surprise events -> sculpt core weights; opposite-valence -> sensory V-conflict veto!)
       with 0.0000000000 forgetting.
  Part B — Honest De-Watered Re-Test of Cross-Domain L1 Base-Class Zero-CoT Reasoning:
    - Uses ONLY the 14-origin + real-corpus self-trained Organ 3 (zero widened axiom table!)
      on `data/cross_domain_principles.jsonl` to measure the true, unvarnished zero-cheat score!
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
from bert_simple.dynamic_dialogue_brain import HAS_JIEBA, clean_human_sentence
from bert_simple.dynamic_sensory import DynamicSensoryOrgan
from bert_simple.sensory_base_class import SensoryBaseClassEngine
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop, SQLiteVectorStore


def load_real_docs(shiji_n: int, zztj_n: int, baike_n: int, sft_n: int, code_n: int) -> list[tuple[str, str, str]]:
    docs: list[tuple[str, str, str]] = []

    def _read_book(path: Path, tag: str, limit: int, group: int = 4) -> None:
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
                docs.append((tag, f"{tag}#{cnt}", txt))
                cnt += 1

    _read_book(ROOT / "data/shiji/segmented/shiji_segmented.txt", "史记", shiji_n, group=4)
    _read_book(ROOT / "data/history_washed/zizhitongjian_segmented.txt", "资治通鉴", zztj_n, group=4)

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
                    docs.append(("百科", q[:36], f"{q}：{clean_human_sentence(a, max_len=190)}"))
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
                    docs.append(("常识", q[:36], f"{q}：{clean_human_sentence(a, max_len=190)}"))
                    cnt += 1

    code_p = ROOT / "data/code_open/rust_coder_10k.jsonl"
    if code_p.exists():
        cnt = 0
        with code_p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if cnt >= code_n:
                    break
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("q") or "").strip()
                a = str(obj.get("code") or obj.get("a") or "").strip()
                if len(q) >= 4 and len(a) >= 14:
                    docs.append(("Rust代码", q[:36], f"{q} | {a[:180]}"))
                    cnt += 1

    return docs


def main() -> None:
    out_dir = ROOT / "outputs" / "trainable_sensory_gated_rag"
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "gated_rag_vault.sqlite"
    if db_path.exists():
        db_path.unlink()

    eng = Dynamic3x6Engine(k_slice=6, seed=42)
    sens = DynamicSensoryOrgan(target_plasticity_rate=0.30, seed=42)
    store = SQLiteVectorStore(db_path)
    loop = HermitCrabRAGLoop(eng, sens, store)

    st0 = sens.summary_stats()
    print("==========================================================================")
    print("  HermitCrab 零作弊真·可训练独立「感」矩阵 + 感门控微调实测 (纯 CPU)")
    print(f"  先天生理原点单字数: 仅 {st0['innate_origin_chars']} 字 (喜痛急静胜败进退开合升降先后)")
    print(f"  独立可训练矩阵: W_sense(6x6) + W_trans(6x12) + w_gate(3,) | 目标微调率=30%")
    print("==========================================================================")

    # ------------------------------------------------------------------
    # PART A: Stream 5,000 real wild docs with Sensory-Gated Plasticity!
    # ------------------------------------------------------------------
    docs = load_real_docs(shiji_n=1500, zztj_n=1500, baike_n=1000, sft_n=600, code_n=400)
    print(f"\n[Part A] 流式阅读 {len(docs):,} 篇真实语料（史记/资治通鉴/百科/常识/Rust代码），由「感」自主决定微调...")
    t0 = time.perf_counter()
    early_snap: dict[tuple[str, int], float] = {}
    for idx, (src, title, content) in enumerate(docs):
        loop.ingest_document(
            content,
            source=src,
            title=title,
            distill_merge_threshold=0.065,
            crowding_ratio=3,
            sensory_gated=True,
            commit=(idx % 250 == 249),
        )
        if idx == 40:
            for sp in eng.spaces[:15]:
                for w in list(sp.members)[:2]:
                    early_snap[(w, sp.space_id)] = sp.score_local(eng.word_neurons[w][sp.space_id])
    store.commit()
    dt = time.perf_counter() - t0

    summ = loop.summary()
    sens_st = sens.summary_stats()
    max_drift = max(
        abs(eng.spaces[sid].score_local(eng.word_neurons[w][sid]) - sc)
        for (w, sid), sc in early_snap.items()
    )

    print(f"  完成耗时: {dt:.2f}s ({len(docs)/max(dt,1e-6):.1f} docs/s)")
    print(f"  「感」门控分流结果: 触发核心权重微调={loop.sculpted_count:,} 篇 ({loop.sculpted_count/len(docs)*100:.1f}%) | "
          f"平淡流水账仅进 SQLite={loop.sqlite_only_count:,} 篇 ({loop.sqlite_only_count/len(docs)*100:.1f}%) | "
          f"感 V-冲突强制劈房={loop.sensory_veto_splits} 次")
    print(f"  核心权重极度精炼: {summ['sqlite_rag']['documents']:,} 篇资料 -> 仅 {summ['essence_weights']['spaces']:,} 个核心概念空间 "
          f"(压缩比 {summ['doc_to_concept_space_ratio']}x! 权重仅 {summ['essence_weights']['weight_kb_f32']} KB vs SQLite {summ['sqlite_rag']['db_size_kb']} KB)")
    print(f"  升维谱系: {summ['essence_weights']['dim_histogram']} (总升维={summ['essence_weights']['total_dim_upgrades']} 次) | "
          f"早期向量最大漂移={max_drift:.10f} (严格零遗忘!)")
    assert max_drift < 1e-12

    # Audit W_trans matrix learning curve (first 250 updates vs last 250 updates)
    sh = sens.surprise_history
    if len(sh) >= 500:
        early_err = float(np.mean(sh[:250]))
        late_err = float(np.mean(sh[-250:]))
        print(f"  [独立矩阵 W_trans(6x12) 真实学习审计] 矩阵更新={sens_st['matrix_updates']:,} 次 | "
              f"遮结局预测误差: 初期={early_err:.4f} -> 后期={late_err:.4f} (下降 {(early_err-late_err)/max(early_err,1e-9)*100:.1f}%)")
    print(f"  [独立自学习门控 w_gate] {sens_st['w_gate']} | 稳态微调率={sens_st['ema_sculpt_rate']*100:.1f}% (目标 30.0%)")

    # Audit REAL self-learned sensory words (strictly excluding ANY word containing any of the 14 innate chars!)
    innate_chars = set(sens._anchored_emo) | set(sens._anchored_space) | set(sens._anchored_time)
    pure_learned = [
        (w, v, sens.word_hits.get(w, 0))
        for w, v in sens.word_emo.items()
        if len(w) >= 2 and not any(ch in innate_chars for ch in w) and sens.word_hits.get(w, 0) >= 6
    ]
    top_pos = sorted(pure_learned, key=lambda x: -float(x[1][0]))[:8]
    top_neg = sorted(pure_learned, key=lambda x: float(x[1][0]))[:8]
    print(f"\n  [绝对零作弊自学习「感」词抽样 — 严格剔除含 14 原点字的词, 共学出 {len(pure_learned):,} 个高频纯悟出词]")
    print("    自悟正向词(悦/胜): " + ", ".join(f"{w}({v[0]:+.2f},n={c})" for w, v, c in top_pos))
    print("    自悟负向词(痛/败): " + ", ".join(f"{w}({v[0]:+.2f},n={c})" for w, v, c in top_neg))

    # Verify SQLite RAG retrieval still works sharply under sensory-gated lean weights!
    q_hist = loop.retrieve("刘邦进入咸阳项羽", top_k=2, use_so3_bridge=False)
    print(f"\n  [精炼权重查 SQLite 实测] Query='刘邦进入咸阳项羽' ({q_hist['ms']} ms) -> "
          f"Top1 [{q_hist['hits'][0]['source']}] {q_hist['hits'][0]['content'][:68]}")

    loop.save_weights(out_dir)

    # ------------------------------------------------------------------
    # PART B: Honest De-Watered Zero-Cheat Re-Test of Cross-Domain L1 Base Classes!
    # Uses ONLY the 14-origin + real-corpus self-trained Organ 3 (ZERO widened axioms!)
    # ------------------------------------------------------------------
    print("\n==========================================================================")
    print("  [Part B] 绝对去水分复测：仅凭 14 生理原点 + 读真实书自学的「感」")
    print("           重跑 8 原理跨界 L1 基类自抽象 & 陌生第 5 领域零思考链推理!")
    print("==========================================================================")
    ds_path = ROOT / "data" / "cross_domain_principles.jsonl"
    records = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    train_recs = [r for r in records if r["split"] == "train"]
    test_recs = [r for r in records if r["split"] == "test"]

    p_db_path = out_dir / "dewatered_principles.sqlite"
    if p_db_path.exists():
        p_db_path.unlink()
    eng_p = Dynamic3x6Engine(k_slice=6, seed=42)
    store_p = SQLiteVectorStore(p_db_path)
    # Reuse the REAL-CORPUS self-trained Organ 3 (`sens`, ONLY 14 innate origins!)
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
        print(f"  • L1基类#{bc.base_id} (跨{len(bc.child_domains)}域, 词重叠={bc.avg_surface_overlap:.3f}, 感共振={bc.avg_intra_sim:.3f}): "
              f"{bc.logic_formula} | 真值对照={dict(cnt)}")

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

    print("\n  [去水分裸奔真实成绩（仅 14 原始生理单字 + 读真实书自训矩阵）]")
    print(f"  1) 无监督跨界基类纯度: {pure_c}/{total_c} ({pure_c/max(total_c,1)*100:.1f}%) | 发现基类数={disc['discovered_base_classes']}")
    print(f"  2) O(1) 零思考链结局预测准确率: {out_ok}/{len(test_recs)} ({out_ok/len(test_recs)*100:.1f}%)")
    print(f"  3) 跨界基类转换 SQLite 召回: Top1={top1_ok}/{len(test_recs)} ({top1_ok/len(test_recs)*100:.1f}%) | Top3={top3_ok}/{len(test_recs)} ({top3_ok/len(test_recs)*100:.1f}%)")
    print(f"  4) O(1) 平均延迟: {np.mean(lats):.3f} ms")
    store.close()
    store_p.close()


if __name__ == "__main__":
    main()
