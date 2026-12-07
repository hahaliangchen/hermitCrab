"""Pure-CPU Training, A/B Benchmark & Visual Dashboard for `SphericalBezierReasoner` on LogiQA 2.0!

Tests the user's exact Bézier Reasoning Rod concept:
  - Fixed Principle Control Frame (P0, P1, P2, P3) seeded with self-abstracted L1 Principles
    (learned purely from Organ 3 physical「感」trajectories, ZERO hardcoded principle labels!)
  - De Casteljau Spherical Rotating Rod B(t) + Convex Hull Containment + Counterfactual Rod Perturbation
  - Pure-CPU online fine-tuning of ONLY 48 weights (4 modes x 12 features) on `LogiQA 2.0 train_zh.txt`
    (0 bits touched on Organ-1's 80,100-doc memory!)
  - Strict held-out evaluation on ALL 1,594 `LogiQA 2.0 test_zh.txt` questions
  - Generates interactive SVG/HTML Bézier Rod Dashboard (`bezier_reasoning_viz.html`)!
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.bezier_reasoning_rod import SphericalBezierReasoner
from bert_simple.compiled_logic_function import MODE_NAMES
from bert_simple.dynamic_3x6_engine import Dynamic3x6Engine
from bert_simple.sensory_base_class import SensoryBaseClassEngine
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop, SQLiteVectorStore


def attach_self_abstracted_principles(reasoner: SphericalBezierReasoner, out_dir: Path) -> int:
    """Unsupervised L1 Principle Frame extraction via Organ 3「感」trajectories (ZERO hardcoded labels!)."""
    ds_path = ROOT / "data" / "cross_domain_principles.jsonl"
    if not ds_path.exists():
        return 0
    recs = [json.loads(ln) for ln in ds_path.read_text(encoding="utf-8").splitlines() if ln.strip() and json.loads(ln)["split"] == "train"]
    tmp_db = out_dir / "bezier_l1_frames.sqlite"
    if tmp_db.exists():
        tmp_db.unlink()
    eng_p = Dynamic3x6Engine(k_slice=6, seed=42)
    store_p = SQLiteVectorStore(tmp_db)
    loop_p = HermitCrabRAGLoop(eng_p, reasoner.sensory, store_p)
    bc_eng = SensoryBaseClassEngine(eng_p, reasoner.sensory, store_p)
    for r in recs:
        loop_p.ingest_document(r["text"], source=r["domain"], title=r["id"], distill_merge_threshold=0.0, sensory_gated=False, commit=False)
    store_p.commit()
    bc_eng.discover_base_classes(sim_threshold=0.52, min_members=2, min_distinct_domains=2, max_surface_overlap=0.30)
    for bc in bc_eng.base_classes:
        reasoner.register_principle_frame(
            f"L1基类#{bc.base_id}({bc.logic_formula})",
            bc.proto_start_6d,
            bc.proto_turn_6d,
            bc.proto_end_6d,
        )
    store_p.close()
    return len(bc_eng.base_classes)


def eval_logiqa(reasoner: SphericalBezierReasoner, items: list[dict[str, Any]]) -> dict[str, Any]:
    joint_ok = 0
    bez_ok = 0
    by_mode = {m: [0, 0, 0] for m in MODE_NAMES}  # [total, bez_ok, joint_ok]
    viz_hits: list[dict[str, Any]] = []
    for idx, it in enumerate(items):
        ctx = str(it.get("text") or "").strip()
        q = str(it.get("question") or "").strip()
        opts = it.get("options") or []
        gold = int(it.get("answer", 0))
        if len(opts) < 2:
            continue
        res = reasoner.solve(ctx, q, opts)
        m = res["mode"]
        by_mode[m][0] += 1
        if res["pred_bezier_only"] == gold:
            bez_ok += 1
            by_mode[m][1] += 1
        if res["pred"] == gold:
            joint_ok += 1
            by_mode[m][2] += 1
            if len(viz_hits) < 5:
                seen_m = {x["frame"].mode for x in viz_hits}
                if idx in (0, 12, 250) or m not in seen_m or len(viz_hits) >= 4:
                    viz_hits.append(
                        {
                            "frame": res["frame"],
                            "bezier_evals": res["bezier_evals"],
                            "joint_scores": res["joint_scores"],
                            "gold": gold,
                            "pred": res["pred"],
                        }
                    )
    n = len(items)
    return {
        "n": n,
        "bezier_only_acc": round(bez_ok / max(n, 1) * 100.0, 2),
        "joint_acc": round(joint_ok / max(n, 1) * 100.0, 2),
        "by_mode": {m: (v[1], v[2], v[0]) for m, v in by_mode.items()},
        "viz_hits": viz_hits,
    }


def main() -> None:
    brain_dir = ROOT / "outputs" / "full_sqlite_rag_brain"
    t0 = time.perf_counter()
    loop = HermitCrabRAGLoop.load(brain_dir, brain_dir / "rag_vault.sqlite")
    reasoner = SphericalBezierReasoner(engine=loop.engine, sensory=loop.sensory)
    n_pf = attach_self_abstracted_principles(reasoner, brain_dir)

    print("==========================================================================", flush=True)
    print("  HermitCrab「球面贝塞尔动杆推理 (De Casteljau Rod + 固定原理框架)」实测", flush=True)
    print(f"  加载 8 万篇大脑 {(time.perf_counter()-t0)*1000:.0f} ms | 自动挂载无监督 L1 固定原理框架={n_pf} 个", flush=True)
    print("==========================================================================", flush=True)

    # 1) Classic Principle-Guided Demo: "水满则溢" (as mentioned by the user!)
    demo_p = "连年大胜后君王骄傲自满、疏于防备，军备松懈不再警戒。"
    demo_q = "按事态发展原理，接下来最可能推出以下哪项结局？"
    demo_opts = [
        "敌军突袭之下防线骤然崩塌惨败而逃",
        "继续高歌猛进轻轻松松统一天下",
        "今年北方降雨量比去年略微偏多",
        "工匠发明了更加锋利的青铜农具",
    ]
    d_res = reasoner.solve(demo_p, demo_q, demo_opts)
    print(f"\n[经典原理动杆验证: 「水满则溢」] 命中固定框架={d_res['frame'].principle_note}")
    for i, be in enumerate(d_res["bezier_evals"]):
        tag = " <-- 预测" if i == d_res["pred"] else ""
        print(
            f"  {chr(65+i)}. {be.option_text:22s} | 联合分={d_res['joint_scores'][i]:+.3f} "
            f"(贴线={be.curve_align:.2f}, 凸包={be.hull_adherence:.2f}, 动杆牵引={be.perturb_pull:+.3f}, t*={be.best_t}){tag}"
        )

    train_items = [
        json.loads(ln)
        for ln in (ROOT / "data/logic_open/train_zh.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]
    test_items = [
        json.loads(ln)
        for ln in (ROOT / "data/logic_open/test_zh.txt").read_text(encoding="utf-8", errors="ignore").splitlines()
        if ln.strip()
    ]

    # 2) Pre-tuning evaluation on ALL 1,594 LogiQA 2.0 held-out test questions
    t_pre = time.perf_counter()
    ev_pre = eval_logiqa(reasoner, test_items)
    print(
        f"\n[微调前 — 1,594 题留出测试 ({time.perf_counter()-t_pre:.1f}s)] "
        f"纯贝塞尔动杆={ev_pre['bezier_only_acc']:.2f}% | 贝塞尔+编译逻辑联合={ev_pre['joint_acc']:.2f}%",
        flush=True,
    )

    # 3) Online fine-tuning of ONLY 48 joint weights on LogiQA 2.0 train_zh.txt (12,751 items, pure CPU!)
    print(f"\n[在线微调] 在 train_zh.txt ({len(train_items):,} 题) 上流式微调 48 个白盒权重...", flush=True)
    t_tr = time.perf_counter()
    tr_ok = 0
    losses: list[float] = []
    for idx, it in enumerate(train_items, 1):
        ctx = str(it.get("text") or "").strip()
        q = str(it.get("question") or "").strip()
        opts = it.get("options") or []
        gold = int(it.get("answer", 0))
        if len(opts) < 2:
            continue
        lr = 0.035 / (1.0 + 0.00018 * idx)
        hit, loss = reasoner.train_step(ctx, q, opts, gold, lr=lr, l2=3e-3)
        tr_ok += int(hit)
        losses.append(loss)
        if idx % 4000 == 0 or idx == len(train_items):
            print(f"  [{idx:5,d}/{len(train_items):,d}] 训练累计准确率={tr_ok/idx*100:5.2f}% | 近期平均Loss={float(np.mean(losses[-1000:])):.4f}", flush=True)
    print(f"  微调完成: {time.perf_counter()-t_tr:.1f}s (器官 1 权重 0 比特改动!)", flush=True)
    fb_s = reasoner.frame_bank.summary()
    print("\n  [可变数量贝塞尔框架库 — 结晶定律审计 (「能不动就不动，兜不住才动」)]", flush=True)
    print(
        f"    • 动态生长框架总数: {fb_s['total_frames']} 个 | 已结晶锁死的顶层客观定律: {fb_s['crystallized_laws']} 个\n"
        f"    • 死区稳态统计: 曲线直接兜住(1比特不动)={fb_s['held_untouched']:,} 次 ({fb_s['held_untouched_pct']}%) | "
        f"兜不住微调={fb_s['nudged']:,} 次 | 裂变新框={fb_s['spawned']} 次",
        flush=True,
    )
    if fb_s["top_crystallized"]:
        print("    • 已结晶稳态顶层原理框抽样 (位移 ema_disp -> 0):", flush=True)
        for lc in fb_s["top_crystallized"]:
            print(f"        - Frame#{lc['id']} [{lc['mode']:10s}] mass={lc['mass']:4d}, nudges={lc['nudges']:3d}, ema_disp={lc['ema_disp']:.5f}, words={lc['top_words']}", flush=True)

    # 4) Post-tuning strict evaluation on UNSEEN 1,594 held-out test items!
    t_post = time.perf_counter()
    ev_post = eval_logiqa(reasoner, test_items)
    print(f"\n==========================================================================", flush=True)
    print(f"  [LogiQA 2.0 全部 1,594 题留出真题 — 演进全链路对照 (随机=25.00%)]", flush=True)
    print(f"  • 阶段 1 (旧对称集合基线):                  27.10%", flush=True)
    print(f"  • 阶段 2 (编译逻辑函数 24参数):             28.92% (微调前) / 28.42% (微调后)", flush=True)
    print(f"  • 阶段 3 (纯球面贝塞尔动杆 6特征):          {ev_post['bezier_only_acc']:.2f}%", flush=True)
    print(f"  • 阶段 4 (球面贝塞尔动杆 + 编译逻辑 48参数): {ev_post['joint_acc']:.2f}%  [对比旧基线 {ev_post['joint_acc']-27.10:+.2f} pct]", flush=True)
    print("  [分题型明细 (纯贝塞尔 -> 联合版)]", flush=True)
    for m, (bo, jo, tot) in ev_post["by_mode"].items():
        if tot:
            print(f"    • {m:10s} ({tot:4d}题): 纯贝塞尔={bo/tot*100:5.2f}% | 贝塞尔+逻辑联合={jo/tot*100:5.2f}%", flush=True)
    print("==========================================================================", flush=True)

    # 5) Render gorgeous Bézier Rod + Fixed Control Frame SVG/HTML Visualization!
    d_res_post = reasoner.solve(demo_p, demo_q, demo_opts)
    viz_cases = [
        {
            "frame": d_res_post["frame"],
            "bezier_evals": d_res_post["bezier_evals"],
            "joint_scores": d_res_post["joint_scores"],
            "gold": 0,
            "pred": d_res_post["pred"],
        }
    ] + ev_post["viz_hits"]
    viz_path = brain_dir / "bezier_reasoning_viz.html"
    reasoner.render_bezier_html(viz_cases, viz_path)
    print(f"\n球面贝塞尔动杆可视化看板已生成: {viz_path}", flush=True)
    loop.store.close()
    print("BEZIER_REASONING_BENCHMARK_DONE", flush=True)


if __name__ == "__main__":
    main()
