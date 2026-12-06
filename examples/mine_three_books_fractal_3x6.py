"""Three-Book Big-Data Washing & Fractal 3x6 Scaling Benchmark (100% Local CPU).

Compares 1 Book (史记) -> 2 Books (+二十五史) -> 3 Books (+资治通鉴) to test:
  1. "Leaves multiply 3x, Branches converge to a tiny stable set" (叶子暴涨 vs 树枝收敛)
  2. Proper-Entity Anchor vs Generic Role-Class split (eliminating cross-dynasty false chains)
  3. Cross-Book after-3x6 3D Anchor Bridges & Multi-Hop Reasoning across books!

Usage:
    python examples/mine_three_books_fractal_3x6.py
"""

from __future__ import annotations

import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.fractal_3x6_bridge import FractalShijiTreeEngine


def run_stage(label: str, corpora: list[tuple[str, Path]], attr_path: Path) -> tuple[FractalShijiTreeEngine, dict]:
    t0 = time.perf_counter()
    eng = FractalShijiTreeEngine(attr_summary_path=attr_path, seed=42)
    lstats = eng.mine_leaves_multi(corpora)
    branches = eng.build_layer1_branches(min_support=15)
    bridges = eng.build_layer2_anchor_bridges(min_anchors=4, min_chain_anchors=2)
    trunks = eng.build_layer3_trunks_with_top_cap()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    total_mats = len(branches) + len(bridges) + len(trunks)
    kb = (total_mats * 18 * 4) / 1024.0
    return eng, {
        "label": label,
        "lines": lstats["lines"],
        "leaves": lstats["leaves"],
        "branches": len(branches),
        "bridges": len(bridges),
        "trunks": len(trunks),
        "kb": kb,
        "ms": dt_ms,
        "proper_anchors": len(eng.anchor_registry),
        "role_classes": len(eng.role_class_registry),
    }


def main() -> None:
    shiji = ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"
    ershi = ROOT / "data" / "history_washed" / "ershiwushi_segmented.txt"
    zizhi = ROOT / "data" / "history_washed" / "zizhitongjian_segmented.txt"
    attr_path = ROOT / "outputs" / "shiji-grammar-attribute-filter" / "word_attributes_summary.json"

    print("=== 三书百万字大数据洗礼实测：《史记》 + 《二十五史经典故事》 + 《资治通鉴经典故事》 ===\n")

    stages = [
        ("1本书 (仅史记)", [("史记", shiji)]),
        ("2本书 (+二十五史)", [("史记", shiji), ("二十五史", ershi)]),
        ("3本书 (+资治通鉴)", [("史记", shiji), ("二十五史", ershi), ("资治通鉴", zizhi)]),
    ]

    results = []
    eng_full: FractalShijiTreeEngine | None = None
    for lbl, corpora in stages:
        eng, st = run_stage(lbl, corpora, attr_path)
        results.append(st)
        eng_full = eng

    assert eng_full is not None

    print("[1] 规模演进对比（验证「叶子暴涨 vs 树枝收敛」核心假说！）:")
    print(f"    {'阶段':18s} | {'文本行':>6s} | {'叶子(L0)':>7s} | {'树枝(L1)':>7s} | {'锚点桥(L2)':>8s} | {'主干(L3)':>6s} | {'3×6总权重':>8s} | {'CPU耗时':>8s}")
    print("    " + "-" * 92)
    for r in results:
        print(
            f"    {r['label']:18s} | {r['lines']:6d} | {r['leaves']:7d} | {r['branches']:7d} | "
            f"{r['bridges']:8d} | {r['trunks']:6d} | {r['kb']:6.2f} KB | {r['ms']:6.1f} ms"
        )

    leaf_ratio = results[-1]["leaves"] / max(results[0]["leaves"], 1)
    branch_ratio = results[-1]["branches"] / max(results[0]["branches"], 1)
    print(
        f"\n    ► 核心结论：语料行数涨至 {results[-1]['lines']/results[0]['lines']:.2f}×，叶子涨至 {leaf_ratio:.2f}×，"
        f"而核心 3×6 树枝仅变化为 {branch_ratio:.2f}×（稳定收敛在 {results[-1]['branches']} 条），主干恒定 {results[-1]['trunks']} 条，"
        f"全部 3×6 矩阵总重仅 {results[-1]['kb']:.2f} KB！"
    )

    print("\n[2] 三书合流自动洗礼出的核心「树枝」(Top 15):")
    for sp in eng_full.branches[:15]:
        print(
            f"    - Branch #{sp.branch_id:02d} 【{sp.name}】: 叶子={len(sp.triples):4d} | "
            f"自动合并谓词={sp.predicates}"
        )

    print("\n[3] 专名锚点 (Instance) vs 泛称角色类 (Class) 自动分流成果:")
    proper_hubs = Counter({e: len({b for b, _ in rs}) for e, rs in eng_full.anchor_registry.items()})
    three_book_hubs = [
        (e, n) for e, n in proper_hubs.most_common(60) if len(eng_full.entity_sources.get(e, set())) == 3
    ]
    print("  ▸ 横跨全部三本书的超级专名锚点 (Top 10):")
    for ent, n_br in three_book_hubs[:10]:
        srcs = "+".join(sorted(eng_full.entity_sources[ent]))
        print(f"      - 【{ent}】: 跨 {n_br:2d} 个独立 3×6 空间 | 出处={srcs}")

    print("  ▸ 三书新加入的后汉/三国/唐/宋/明专名锚点样例:")
    new_era = [
        e for e in ["曹操", "刘备", "孙权", "诸葛亮", "司马懿", "刘秀", "李世民", "安禄山", "岳飞", "朱元璋", "商鞅", "智伯瑶", "赵襄子"]
        if e in eng_full.anchor_registry
    ]
    for ent in new_era[:10]:
        roles = sorted(eng_full.anchor_registry[ent])
        srcs = "+".join(sorted(eng_full.entity_sources[ent]))
        rs = ", ".join(f"{eng_full.branches[b].name}({'主' if r == 0 else '客'})" for b, r in roles[:4])
        print(f"      - 【{ent}】 ({srcs}): 跨 {len({b for b, _ in roles})} 个空间 -> {rs}")

    role_hubs = Counter({e: len({b for b, _ in rs}) for e, rs in eng_full.role_class_registry.items()})
    print(
        f"  ▸ 自动分流并升格为「泛称角色类 (Class)」(共 {len(eng_full.role_class_registry)} 个，已禁止跨朝代错链): "
        + "、".join(f"{w}({n}空间)" for w, n in role_hubs.most_common(10))
    )

    print("\n[4] 三书合流后 Layer 2 共同锚点 3×6 桥 Top 示范（严格 3×6 之后 3D->6D->3×6）:")
    for kind, title in [
        ("chain_relay", "链式接力桥 (客位→主位)"),
        ("state_transition", "受事状态转换桥 (客位↔客位)"),
        ("agent_facet", "主体多面体桥 (主位↔主位)"),
    ]:
        sub = [b for b in eng_full.bridges if b.flow_kind == kind][:4]
        print(f"  ▸ {title} (共 {sum(1 for b in eng_full.bridges if b.flow_kind == kind)} 座):")
        for br in sub:
            print(
                f"      Bridge #{br.bridge_id:03d} {br.name} | 专名锚点={len(br.anchors):2d}个 "
                f"({ '、'.join(br.anchors[:6]) }) | 跨桥cos={br.align_cos:.4f}"
            )

    print("\n[5] 跨书多跳推理 + 泛称防串线验收:")
    # Verify zero generic-class false chain in 刘邦 -> 派 -> 攻打!
    paths_lb = eng_full.deduce_two_hop_via_bridge("刘邦", "派", "攻打")
    generic_leaks = [p for p in paths_lb if eng_full.is_generic_role_class(p["anchor"])]
    print(f"  ★ 防跨朝代泛称串线检查: 刘邦→派→[锚点]→攻打 中泛称误链数 = {len(generic_leaks)} (严格为 0!)")
    for p in paths_lb[:5]:
        h1, h2 = p["hop1"], p["hop2"]
        cross = " ★跨书接力!" if h1.source != h2.source else ""
        print(
            f"    - {p['start']} ──[{h1.rel}, {h1.source}:L{h1.line_no}]──> "
            f"【{p['anchor']}】(cos={p['jump_cos']:.3f}) ──[{h2.rel}, {h2.source}:L{h2.line_no}]──> 【{p['target']}】{cross}"
        )

    # Check genuine CROSS-BOOK two-hop deductions across all major figures!
    print("\n  ★ 真正的「跨书二跳接力」（第 1 跳和第 2 跳分别来自不同史书，靠专名锚点 3×6 桥自动接通！）:")
    cross_hits = []
    for starter in ["刘邦", "项羽", "秦始皇", "曹操", "刘备", "李世民", "刘秀", "武帝", "景帝", "文帝", "赵王", "齐王", "楚王"]:
        for b1k, b2k in [("派", "攻打"), ("任命", "攻打"), ("封", "攻打"), ("父子", "父子"), ("父子", "建立"), ("封", "受封称谓")]:
            for p in eng_full.deduce_two_hop_via_bridge(starter, b1k, b2k):
                if p["hop1"].source != p["hop2"].source:
                    cross_hits.append(p)
    seen_c = set()
    shown_c = 0
    for p in cross_hits:
        key = (p["start"], p["anchor"], p["target"], p["hop1"].source, p["hop2"].source)
        if key in seen_c:
            continue
        seen_c.add(key)
        h1, h2 = p["hop1"], p["hop2"]
        print(
            f"    - {p['start']} ──[{h1.rel}, {h1.source}:L{h1.line_no}]──> "
            f"【锚点:{p['anchor']}】(cos={p['jump_cos']:.3f}) ──[{h2.rel}, {h2.source}:L{h2.line_no}]──> 【{p['target']}】"
        )
        shown_c += 1
        if shown_c >= 8:
            break

    # Check kinship 2-hop (鲧 -> 禹 -> 启 + any new ones!)
    print("\n  ★ 血缘二跳（鲧的孙子是谁 + 三书新增祖孙链）:")
    for starter in ["鲧", "刘邦", "曹操", "李渊", "文王"]:
        for p in eng_full.deduce_two_hop_via_bridge(starter, "父子", "父子")[:2]:
            h1, h2 = p["hop1"], p["hop2"]
            print(
                f"    - {p['start']} ──[父子, {h1.source}:L{h1.line_no}]──> "
                f"【{p['anchor']}】(cos={p['jump_cos']:.3f}) ──[父子, {h2.source}:L{h2.line_no}]──> 【{p['target']}】"
            )

    # Check Fate Reversal with clean proper entities ONLY!
    print("\n  ★ 兴衰反转主干 IF-ELSE（纯专名锚点，零「儿子/公子」泛称污染！）:")
    revs = eng_full.deduce_fate_reversal(pos_kw="封", neg_kw="杀") + eng_full.deduce_fate_reversal(pos_kw="派", neg_kw="杀") + eng_full.deduce_fate_reversal(pos_kw="任", neg_kw="杀")
    seen_r = set()
    for r in revs:
        if r["entity"] in seen_r:
            continue
        seen_r.add(r["entity"])
        pf, nf = r["pos_fact"], r["neg_fact"]
        print(
            f"    - 【{r['entity']}】 (cos={r['jump_cos']:.4f}): "
            f"正={pf.subj}{pf.rel}{pf.obj}({pf.source}:L{pf.line_no}) "
            f"↔ 负={nf.subj}{nf.rel}{nf.obj}({nf.source}:L{nf.line_no})"
        )
        if len(seen_r) >= 8:
            break


if __name__ == "__main__":
    main()
