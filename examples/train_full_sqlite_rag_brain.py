"""Full-Scale Pure-CPU Streaming Trainer (~69,000 Real Multi-Domain Docs):
   Lean Intelligence-Essence Weights (3x6->3x9->3x12 + Geometric Logic「感」) <-> Self-Encoded SQLite RAG!

Streams ALL locally available real multi-domain corpora (ZERO PyTorch, ZERO GPU, ZERO hardcoded bridges):
  - Full 《史记》 (~2,657 episodes)
  - Full 《资治通鉴》 (~2,551 episodes)
  - Full 中文百科 QA (`baike_qa_train.json`, 35,000 docs)
  - Full 中文常识对话 SFT (`zh_commonsense_sft_15k.jsonl`, 15,000 docs)
  - Full Rust Open-Source Code (`rust_coder_10k.jsonl` + `magicoder_rust_3.9k.jsonl`, ~13,900 docs)

Architecture strictly obeys AGENTS.md:
  - Organ 1: Dynamic `3x6 -> 3x9 -> 3x12` lean concept spaces (ZERO raw doc text in weights!)
  - Organ 2: Zero-Softmax ReLU^2 local QK attention + closed-loop thinking (`daydream_closed_loop`)
  - Organ 3: ONLY 14 biological sensory origins + ONLY {"不", "没"} & {"但是"} operator origins;
             standalone trainable matrices `W_sense(6x6)`, `W_trans(6x12)`, contrapositive `W_contra(6x12)`,
             multiplicative LOO + C_2 operator learning (+I vs N), and homeostatic plasticity gate `w_gate`!
  - External Archive: Self-encoded SQLite Vector DB (`rag_vault.sqlite`) storing ALL ~69,000 real docs
             indexed by sparse 3D concept vectors + 7D「感」vectors!
"""

from __future__ import annotations

import argparse
import json
import random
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
from bert_simple.dynamic_sensory import DynamicSensoryOrgan, INNATE_CONTRAST_ORIGINS, INNATE_NEG_ORIGINS
from bert_simple.sensory_base_class import SensoryBaseClassEngine
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop, SQLiteVectorStore


def load_all_local_corpora() -> list[tuple[str, str, str]]:
    """Load ALL ~69,000 real local multi-domain documents and interleave domains smoothly."""
    buckets: dict[str, list[tuple[str, str, str]]] = {
        "史记": [],
        "资治通鉴": [],
        "百科": [],
        "常识": [],
        "Rust代码": [],
    }

    def _read_book(path: Path, tag: str, group: int = 4) -> None:
        if not path.exists():
            return
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        for i in range(0, len(lines), group):
            raw = "".join(lines[i : i + group]).replace(" ", "")
            txt = clean_human_sentence(raw, max_len=210)
            if len(txt) >= 18:
                buckets[tag].append((tag, f"{tag}#{len(buckets[tag])}", txt))

    _read_book(ROOT / "data/shiji/segmented/shiji_segmented.txt", "史记", group=4)
    _read_book(ROOT / "data/history_washed/zizhitongjian_segmented.txt", "资治通鉴", group=4)

    baike_p = ROOT / "data/chinese_open/baike_qa2019/baike_qa_train.json"
    if baike_p.exists():
        with baike_p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("title") or obj.get("desc") or "").strip()
                a = str(obj.get("answer") or "").strip()
                if len(q) >= 4 and len(a) >= 12:
                    buckets["百科"].append(("百科", q[:38], f"{q}：{clean_human_sentence(a, max_len=190)}"))

    sft_p = ROOT / "data/chinese_open/commonsense/zh_commonsense_sft_15k.jsonl"
    if sft_p.exists():
        with sft_p.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("q") or "").strip()
                a = str(obj.get("a") or "").strip()
                if len(q) >= 4 and len(a) >= 12:
                    buckets["常识"].append(("常识", q[:38], f"{q}：{clean_human_sentence(a, max_len=190)}"))

    for code_name in ("rust_coder_10k.jsonl", "magicoder_rust_3.9k.jsonl"):
        cp = ROOT / "data/code_open" / code_name
        if not cp.exists():
            continue
        with cp.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                try:
                    obj = json.loads(ln)
                except Exception:
                    continue
                q = str(obj.get("q") or obj.get("instruction") or obj.get("problem") or "").strip()
                a = str(obj.get("code") or obj.get("a") or obj.get("solution") or "").strip()
                if len(q) >= 4 and len(a) >= 12:
                    buckets["Rust代码"].append(("Rust代码", q[:38], f"{q[:120]} | {a[:180]}"))

    # Shuffle deterministically inside each bucket & interleave proportionally so cross-domain balance holds throughout!
    rng = random.Random(42)
    all_docs: list[tuple[str, str, str]] = []
    for k, items in buckets.items():
        print(f"  [语料装载] {k:6s}: {len(items):6,d} 篇", flush=True)
        all_docs.extend(items)
    rng.shuffle(all_docs)
    return all_docs


def main() -> None:
    p = argparse.ArgumentParser(description="Full ~69k Real-Corpus Pure-CPU HermitCrab SQLite RAG Brain Trainer")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "outputs" / "full_sqlite_rag_brain"))
    p.add_argument("--target-plasticity", type=float, default=0.22, help="Target fraction of high-sensory/surprise docs sculpting core weights")
    p.add_argument("--merge-threshold", type=float, default=0.065)
    p.add_argument("--crowding-ratio", type=int, default=3)
    p.add_argument("--daydream-hubs", type=int, default=80)
    p.add_argument("--reencode-limit", type=int, default=2000)
    p.add_argument("--limit", type=int, default=0, help="0 = ALL (~69,000 docs)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "rag_vault.sqlite"
    if db_path.exists():
        db_path.unlink()

    print("==========================================================================", flush=True)
    print("  HermitCrab 全量 6.9 万篇纯 CPU 真实语料大考：精炼权重 <-> SQLite RAG 闭环", flush=True)
    print(f"  Tokenizer: {'jieba' if HAS_JIEBA else 'regex'} | 目标感门控微调率: {args.target_plasticity*100:.0f}%", flush=True)
    print(f"  先天原点: 14 生理单字 + {sorted(INNATE_NEG_ORIGINS)} (否定) + {sorted(INNATE_CONTRAST_ORIGINS)} (转折)", flush=True)
    print("==========================================================================", flush=True)

    docs = load_all_local_corpora()
    if args.limit > 0:
        docs = docs[: args.limit]
    total_n = len(docs)
    print(f"  >>> 合计将流式吞吐 {total_n:,} 篇真实多领域文档...\n", flush=True)

    eng = Dynamic3x6Engine(k_slice=6, seed=42)
    sens = DynamicSensoryOrgan(target_plasticity_rate=args.target_plasticity, seed=42)
    store = SQLiteVectorStore(db_path)
    loop = HermitCrabRAGLoop(eng, sens, store)

    # ------------------------------------------------------------------
    # STAGE 1: Full-Scale Real-Time Sensory-Gated Streaming Ingestion
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    early_snap: dict[tuple[str, int], float] = {}
    curve_log: list[dict[str, Any]] = []

    for idx, (src, title, content) in enumerate(docs, 1):
        loop.ingest_document(
            content,
            source=src,
            title=title,
            distill_merge_threshold=args.merge_threshold,
            crowding_ratio=args.crowding_ratio,
            sensory_gated=True,
            commit=(idx % 500 == 0),
        )
        if idx == 120 and not early_snap:
            for sp in eng.spaces[:30]:
                for w in list(sp.members)[:2]:
                    early_snap[(w, sp.space_id)] = sp.score_local(eng.word_neurons[w][sp.space_id])

        if idx % 5000 == 0 or idx == total_n:
            elapsed = time.perf_counter() - t0
            speed = idx / max(elapsed, 1e-6)
            n_sp = len(eng.spaces)
            ratio = idx / max(n_sp, 1)
            drift_now = (
                max(abs(eng.spaces[sid].score_local(eng.word_neurons[w][sid]) - sc) for (w, sid), sc in early_snap.items())
                if early_snap
                else 0.0
            )
            pt = {
                "docs": idx,
                "spaces": n_sp,
                "compression": round(ratio, 2),
                "weight_kb": round(eng.total_weight_bytes_f32 / 1024.0, 1),
                "upgrades": eng.total_dim_upgrades,
                "vocab": eng.vocab_size,
                "ema_surprise": round(sens.ema_surprise, 4),
                "sculpt_pct": round(loop.sculpted_count / idx * 100.0, 1),
                "docs_per_s": round(speed, 1),
                "drift": drift_now,
            }
            curve_log.append(pt)
            print(
                f"  [{idx:6,d}/{total_n:,d}] {speed:5.1f} docs/s | 空间={n_sp:5,d} (压缩 {ratio:4.2f}x, {pt['weight_kb']:6.1f} KB) | "
                f"升维={eng.total_dim_upgrades:4d} | 词表={eng.vocab_size:6,d} | 微调率={pt['sculpt_pct']:4.1f}% | "
                f"W_trans误差={pt['ema_surprise']:.4f} | 漂移={drift_now:.10f}",
                flush=True,
            )

    store.commit()
    dt_s1 = time.perf_counter() - t0

    # Zero-forgetting final check
    max_drift = max(
        abs(eng.spaces[sid].score_local(eng.word_neurons[w][sid]) - sc)
        for (w, sid), sc in early_snap.items()
    )
    print(f"\n[阶段 1 完成] 耗时 {dt_s1:.1f}s ({total_n/max(dt_s1,1e-6):.1f} docs/s) | 物理遗忘最大漂移 = {max_drift:.10f}", flush=True)
    assert max_drift < 1e-12

    # ------------------------------------------------------------------
    # STAGE 2: Flywheel Evolution — Organ-2 Closed-Loop Self-Thinking + Re-Encoding Early SQLite Docs!
    # ------------------------------------------------------------------
    print(f"\n[阶段 2] 正向飞轮：器官 2 闭环思考 ({args.daydream_hubs} 个核心枢纽) + 反哺重编码早期 {args.reencode_limit} 篇 SQLite 文档...", flush=True)
    ev = loop.evolve_and_reencode(hub_limit=args.daydream_hubs, max_steps=7, max_reencode=args.reencode_limit)
    print(
        f"  权重进化 v1 -> v{ev['brain_version']} | 闭环验证={ev['closed_loops_verified']}/{ev['hubs_thought']} | "
        f"新增 SO(3) 捷径桥=+{ev['new_so3_bridges']} (总计 {ev['total_so3_bridges']})\n"
        f"  重编码早期 SQLite 资料={ev['docs_reencoded']} 篇 | 单篇平均坐标数: {ev['avg_coords_before']} -> {ev['avg_coords_after']} ({ev['ms']:.0f} ms)",
        flush=True,
    )

    # Persist lean essence weights alongside SQLite vault!
    loop.save_weights(out_dir)
    summ = loop.summary()
    (out_dir / "train_report.json").write_text(
        json.dumps({"summary": summ, "curve": curve_log, "evolution": ev}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------------------------------------
    # STAGE 3: Full White-Box Audit (Operators, Self-Learned Sensory, SQLite Speed, De-Watered L1 Zero-CoT!)
    # ------------------------------------------------------------------
    print("\n==========================================================================", flush=True)
    print("  [阶段 3: 6.9 万篇全量大脑白盒审计]", flush=True)
    print("==========================================================================", flush=True)
    print(f"  1) 轻重分离体检:")
    print(f"     • SQLite 外部真实资料库: {summ['sqlite_rag']['documents']:,} 篇文档 | {summ['sqlite_rag']['space_vector_rows']:,} 条 3D 向量 | {summ['sqlite_rag']['db_size_kb']/1024.0:.2f} MB")
    print(f"     • 核心智力精华权重(f32): 仅 {summ['essence_weights']['spaces']:,} 个空间 (压缩比 {summ['doc_to_concept_space_ratio']}x!) | 仅 {summ['essence_weights']['weight_kb_f32']/1024.0:.2f} MB | 原文残留=0字节")
    print(f"     • 空间维度谱系: {summ['essence_weights']['dim_histogram']} (总门控升维={summ['essence_weights']['total_dim_upgrades']:,} 次)")
    print(f"     • 动态开放词表: {summ['essence_weights']['vocab_size']:,} 词 | 感 V-冲突劈房={loop.sensory_veto_splits:,} 次")

    sh = sens.surprise_history
    if len(sh) >= 1000:
        print(f"  2) 独立「感」矩阵学习曲线: 矩阵更新={sens.matrix_updates:,} 次 | "
              f"初期误差={float(np.mean(sh[:500])):.4f} -> 后期误差={float(np.mean(sh[-500:])):.4f} "
              f"(下降 {(float(np.mean(sh[:500]))-float(np.mean(sh[-500:])))/max(float(np.mean(sh[:500])),1e-9)*100:.1f}%)")

    ops = sens.learned_operators_report()
    print(f"  3) 仅从 ['不','没'] 乘法提纯算子:")
    print(f"     • 否定算子 N (Top 12): {dict(list(ops['self_learned_neg_operators_N'].items())[:12])}")
    print(f"     • 肯定算子 +I (Top 12): {dict(list(ops['self_learned_aff_operators_I'].items())[:12])}")
    watch_affs = ["必须", "肯定", "最好", "还", "也", "应当"]
    print("     • 肯定副词隔离审计: " + ", ".join(f"{w}:N={sens.get_neg_strength(w):.2f}/+I={sens.aff_strength.get(w,0.0):.2f}" for w in watch_affs))

    innate_chars = set(sens._anchored_emo) | set(sens._anchored_space) | set(sens._anchored_time)
    pure_learned = [
        (w, v, sens.word_hits.get(w, 0))
        for w, v in sens.word_emo.items()
        if len(w) >= 2 and not any(ch in innate_chars for ch in w) and sens.word_hits.get(w, 0) >= 20
    ]
    top_pos = sorted(pure_learned, key=lambda x: -float(x[1][0]))[:10]
    top_neg = sorted(pure_learned, key=lambda x: float(x[1][0]))[:10]
    print(f"  4) 纯自悟高频「感」词 (不含14原点字, 共 {len(pure_learned):,} 个):")
    print("     • 正向: " + ", ".join(f"{w}({v[0]:+.2f},n={c})" for w, v, c in top_pos))
    print("     • 负向: " + ", ".join(f"{w}({v[0]:+.2f},n={c})" for w, v, c in top_neg))

    print("  5) 6.9 万篇 SQLite RAG 实测多领域检索速度与命中质量:")
    for q in ["鸿门宴刘邦项羽", "Rust所有权借用检查内存安全", "发烧感冒应该怎么护理", "司马光资治通鉴唐太宗李世民"]:
        r = loop.retrieve(q, top_k=2, use_so3_bridge=False)
        top1 = r["hits"][0] if r["hits"] else None
        if top1:
            print(f"     • Q=「{q}」 ({r['ms']:5.1f} ms) -> [{top1['source']}] {top1['content'][:66]}...")

    # De-Watered L1 Base-Class Zero-CoT Audit using this 69k-trained Organ 3!
    print("\n  6) 6.9 万篇真实书自训后，裸奔重跑跨界 L1 基类与零思考链推理 (仅 14 生理 + 2 否定原点!):")
    ds_path = ROOT / "data" / "cross_domain_principles.jsonl"
    if ds_path.exists():
        records = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        train_recs = [r for r in records if r["split"] == "train"]
        test_recs = [r for r in records if r["split"] == "test"]
        p_db = out_dir / "eval_principles.sqlite"
        if p_db.exists():
            p_db.unlink()
        eng_p = Dynamic3x6Engine(k_slice=6, seed=42)
        store_p = SQLiteVectorStore(p_db)
        loop_p = HermitCrabRAGLoop(eng_p, sens, store_p)
        bc_eng = SensoryBaseClassEngine(eng_p, sens, store_p)
        doc_gt: dict[int, dict[str, Any]] = {}
        for r in train_recs:
            res = loop_p.ingest_document(r["text"], source=r["domain"], title=r["id"], distill_merge_threshold=0.0, sensory_gated=False, commit=False)
            doc_gt[res["doc_id"]] = r
        store_p.commit()
        disc = bc_eng.discover_base_classes(sim_threshold=0.52, min_members=2, min_distinct_domains=2, max_surface_overlap=0.30)
        tot_c, pur_c = 0, 0
        for bc in bc_eng.base_classes:
            gts = [doc_gt[did]["principle"] for did in bc.member_doc_ids]
            tot_c += len(gts)
            pur_c += Counter(gts).most_common(1)[0][1]
        GT_POS = {
            "cut_retreat_win": True, "hubris_collapse": False, "retreat_to_advance": True, "unblock_bottleneck": True,
            "small_crack_collapse": False, "simplify_to_accelerate": True, "leverage_balance_weak_beats_strong": True, "overextend_dilute_fail": False,
        }
        out_ok, top1_ok, top3_ok = 0, 0, 0
        for tr in test_recs:
            pred = bc_eng.reason_without_cot(tr["premise"], top_k_analogs=3)
            if ((float(pred["predicted_outcome_6d"][0]) + float(pred["predicted_outcome_6d"][5])) >= 0.0) == GT_POS[tr["principle"]]:
                out_ok += 1
            aps = [doc_gt[a["doc_id"]]["principle"] for a in pred["cross_domain_analogs"]]
            if aps and aps[0] == tr["principle"]:
                top1_ok += 1
            if tr["principle"] in aps:
                top3_ok += 1
        print(f"     • 无监督跨界纯度: {pur_c}/{tot_c} ({pur_c/max(tot_c,1)*100:.1f}%) | 发现基类数={disc['discovered_base_classes']}")
        print(f"     • O(1) 零思考链结局预测: {out_ok}/{len(test_recs)} ({out_ok/len(test_recs)*100:.1f}%)")
        print(f"     • 跨界基类 SQLite 召回: Top1={top1_ok}/{len(test_recs)} ({top1_ok/len(test_recs)*100:.1f}%) | Top3={top3_ok}/{len(test_recs)} ({top3_ok/len(test_recs)*100:.1f}%)")
        store_p.close()

    store.close()
    print(f"\nALL_FULL_69K_SQLITE_RAG_BRAIN_DONE | 产物目录: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
