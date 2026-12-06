"""Run Big-Data Washing & Fractal 3x6 Anchor-Bridge Lifting on Full 《史记》 (10,631 lines).

Usage:
    python examples/mine_shiji_fractal_3x6_tree.py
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


def main() -> None:
    corpus_path = ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"
    attr_path = ROOT / "outputs" / "shiji-grammar-attribute-filter" / "word_attributes_summary.json"

    print("=== 《史记》全量大数据洗礼：叶子 -> 树枝(3×6) -> 共同锚点桥(3×6之后) -> 主干(3×6) + 高位封顶 ===\n")
    t0 = time.perf_counter()
    eng = FractalShijiTreeEngine(attr_summary_path=attr_path, seed=42)

    # Layer 0: Leaves
    leaf_stats = eng.mine_leaves(corpus_path)
    t1 = time.perf_counter()

    # Layer 1: Branches (3x6)
    branches = eng.build_layer1_branches(min_support=12)
    t2 = time.perf_counter()

    # Layer 2: Anchor Bridges (3x6 built strictly from after-3x6 3D role vectors!)
    bridges = eng.build_layer2_anchor_bridges(min_anchors=4, min_chain_anchors=2)
    t3 = time.perf_counter()

    # Layer 3: Trunks (3x6 on top of bridges) + High-Level Manual Top-Cap
    trunks = eng.build_layer3_trunks_with_top_cap()
    t4 = time.perf_counter()

    total_3x6_mats = len(branches) + len(bridges) + len(trunks)
    mat_kb = (total_3x6_mats * 18 * 4) / 1024.0

    print(
        f"[1] 漏斗压缩总览（全纯 CPU 耗时 {(t4 - t0)*1000:.1f} ms）:\n"
        f"    - 原文行数: {leaf_stats['lines']:,} 行 | 自动发现别名归一: {leaf_stats['aliases']} 组\n"
        f"    - Layer 0 叶子（具体关系事实）: {leaf_stats['leaves']:,} 条 (原始谓词 {leaf_stats['raw_predicates']} 个)  [{(t1-t0)*1000:.1f} ms]\n"
        f"    - Layer 1 树枝（大数据洗礼后独立 3×6 空间）: {len(branches)} 条  [{(t2-t1)*1000:.1f} ms]\n"
        f"    - Layer 2 共同锚点连接桥（3×6 之后 3D 拼 6D 再造 3×6）: {len(bridges)} 座  [{(t3-t2)*1000:.1f} ms]\n"
        f"    - Layer 3 主干（分形 3×6 合并同构桥）: {len(trunks)} 条  [{(t4-t3)*1000:.1f} ms]\n"
        f"    - 全部树枝+桥梁+主干 3×6 矩阵总权重大小: 仅 {mat_kb:.2f} KB ({total_3x6_mats} 个 × 72 字节)!"
    )

    print("\n[2] Layer 1 大数据洗礼出的核心「树枝」（按叶子数量 Top 15）:")
    for sp in branches[:15]:
        print(
            f"    - Branch #{sp.branch_id:02d} 【{sp.name}】: 叶子={len(sp.triples):4d} | "
            f"合并谓词={sp.predicates} | 主位实体={len(sp.role_entities[0]):3d}, 客位实体={len(sp.role_entities[1]):3d}"
        )

    print("\n[3] 全《史记》自动发现的最强「共同锚点」（史记版“苹果”，横跨最多独立 3×6 树枝）:")
    hub_counts = Counter({e: len({bid for bid, _ in roles}) for e, roles in eng.anchor_registry.items()})
    for ent, n_br in hub_counts.most_common(12):
        roles = sorted(eng.anchor_registry[ent])
        role_summary = ", ".join(f"{eng.branches[b].name}({'主' if r == 0 else '客'})" for b, r in roles[:5])
        print(f"    - 锚点 【{ent}】: 横跨 {n_br:2d} 个独立 3×6 空间 ({len(roles)} 个角色位) -> {role_summary}")

    print("\n[4] Layer 2 共同锚点 3×6 连接桥实测（输入严格为 3×6 之后的 [y1(3D) || y2(3D)] -> 6D -> 3×6）:")
    for kind, title in [
        ("chain_relay", "链式接力桥 (客位 → 主位)"),
        ("state_transition", "受事状态转换桥 (客位 ↔ 客位)"),
        ("agent_facet", "主体多面体桥 (主位 ↔ 主位)"),
    ]:
        sub = [b for b in bridges if b.flow_kind == kind][:6]
        print(f"  ▸ {title} (共 {sum(1 for b in bridges if b.flow_kind == kind)} 座，展示 Top {len(sub)}):")
        for br in sub:
            sample_a = "、".join(br.anchors[:6])
            print(
                f"      Bridge #{br.bridge_id:03d} {br.name} | 共同锚点={len(br.anchors):2d}个 ({sample_a}) "
                f"| 3×6→M⁺ 跨空间跳转余弦={br.align_cos:.4f}"
            )

    print("\n[5] Layer 3 逐级拔高成的「主干」+ 高位人工封顶律:")
    for tr in trunks:
        print(f"    - Trunk #{tr.trunk_id} 【{tr.name}】 (收敛了 {len(tr.bridge_ids)} 座 3×6 锚点桥)")
        print(f"      封顶律「{tr.cap_rule_name}」: {tr.cap_rule_desc}")

    # Verify strict 0.0000 cross-talk between branches when bridge is NOT gated open
    if len(branches) >= 2:
        sp0, sp1 = branches[0], branches[1]
        exclusive_ent = next((e for e in sp0.local_neurons if e not in sp1.local_neurons), None)
        if exclusive_ent:
            leak = sp1.encode_role_3d(exclusive_ent, 0)
            print(f"\n[6] 平时未开桥零串扰检查: 空间#{sp0.branch_id}独有词「{exclusive_ent}」在空间#{sp1.branch_id}的响应 = {0.0 if leak is None else 'LEAK'} (严格为 0.0)")

    # Verify REAL unseen multi-hop deduction & cross-branch reasoning!
    print("\n[7] 试金石 3 实战验收：沿着「叶子 → 树枝(3×6) → 锚点桥(3×6) → 主干封顶律」真多跳推理！")

    # Test A: Check whether "鲧" and "启" EVER appear in the same line of 《史记》!
    raw_lines = corpus_path.read_text(encoding="utf-8").splitlines()
    co_gun_qi = [i + 1 for i, ln in enumerate(raw_lines) if ("鲧" in ln and "启" in ln)]
    print(f"\n  ★ 测试 A（血缘二跳：问「鲧的孙子是谁？」）")
    print(f"    - 诚实核查：《史记》全部 10,631 行里同时出现「鲧」和「启」的行号 = {co_gun_qi or '无（0行！）'}")
    paths_gun = eng.deduce_two_hop_via_bridge("鲧", "父子", "父子")
    if paths_gun:
        for p in paths_gun[:5]:
            print(
                f"    - 3×6 桥推导成功: {p['start']} ──[{p['hop1'].rel}, L{p['hop1'].line_no}]──> "
                f"【锚点:{p['anchor']}】(跨桥cos={p['jump_cos']:.4f}) ──[{p['hop2'].rel}, L{p['hop2'].line_no}]──> 【{p['target']}】"
            )
            print(f"      证据1(L{p['hop1'].line_no}): {p['hop1'].clause}")
            print(f"      证据2(L{p['hop2'].line_no}): {p['hop2'].clause}")
    else:
        print("    - 未推导出路径（请检查父子叶子提取）")

    # Test B: Royal / Feudal 2-hop delegation via anchor "刘邦" or "项羽"
    print(f"\n  ★ 测试 B（权力二跳接力：谁封/立了中间锚点，中间锚点又封/立了谁？）")
    shown_b = 0
    for starter in ["项羽", "刘邦", "秦始皇", "舜"]:
        paths = eng.deduce_two_hop_via_bridge(starter, "封", "封")
        for p in paths[:3]:
            print(
                f"    - {p['start']} ──[{p['hop1'].rel}, L{p['hop1'].line_no}]──> "
                f"【锚点:{p['anchor']}】(跨桥cos={p['jump_cos']:.4f}) ──[{p['hop2'].rel}, L{p['hop2'].line_no}]──> 【{p['target']}】"
            )
            shown_b += 1
        if shown_b >= 6:
            break

    # Test C: Cross-branch chain relay (封/派 -> 攻打/进攻/击败)
    print(f"\n  ★ 测试 C（跨树枝奉命出征二跳：刘邦 派/封/任命 某人 -> 某人 攻打/击败 某地/某人）")
    paths_c = eng.deduce_two_hop_via_bridge("刘邦", "派", "攻打") + eng.deduce_two_hop_via_bridge("刘邦", "封", "攻打")
    for p in paths_c[:6]:
        print(
            f"    - {p['start']} ──[{p['hop1'].rel}, L{p['hop1'].line_no}]──> "
            f"【锚点:{p['anchor']}】(跨桥cos={p['jump_cos']:.4f}) ──[{p['hop2'].rel}, L{p['hop2'].line_no}]──> 【{p['target']}】"
        )

    # Test D: Fate reversal (受封/任/派 <-> 被杀/处死) via TargetTransitionTrunk
    print(f"\n  ★ 测试 D（兴衰反转主干 IF-ELSE：既在「封/任/派」客位受命，又经 3×6 桥进入「杀/处死」客位的人物）")
    revs = eng.deduce_fate_reversal(pos_kw="封", neg_kw="杀")
    if not revs:
        revs = eng.deduce_fate_reversal(pos_kw="任", neg_kw="杀") + eng.deduce_fate_reversal(pos_kw="派", neg_kw="杀")
    for r in revs[:8]:
        print(
            f"    - 【{r['entity']}】 [{r['bridge']}] (跨桥cos={r['jump_cos']:.4f}): "
            f"正={r['pos_fact'].subj}{r['pos_fact'].rel}{r['pos_fact'].obj}(L{r['pos_fact'].line_no}) "
            f"↔ 负={r['neg_fact'].subj}{r['neg_fact'].rel}{r['neg_fact'].obj}(L{r['neg_fact'].line_no})"
        )

    # Test E: Verify explicit Downward Replay from Layer-2 3D Bridge Vector -> BOTH Layer-1 Branches via M_bridge^+!
    if bridges:
        br0 = bridges[0]
        sp_a, sp_b = eng.branches[br0.b1], eng.branches[br0.b2]
        sample_anchor = br0.anchors[0]
        ya = sp_a.role_y3d[(sample_anchor, br0.r1)]
        yb = sp_b.role_y3d[(sample_anchor, br0.r2)]
        y_up = br0.lift_both(ya, yb)
        ya_hat, yb_hat = br0.replay_down(y_up)
        print(
            f"\n  ★ 测试 E（向下回放验证：由上层 3×6 桥梁 3D 向量 y_up 经 M_bridge⁺ 同时回放回两侧分支空间）\n"
            f"    - 桥梁: {br0.name} | 锚点: 【{sample_anchor}】\n"
            f"    - 回放到左侧空间【{sp_a.name}】余弦 = {float(ya_hat @ ya):.4f} | "
            f"回放到右侧空间【{sp_b.name}】余弦 = {float(yb_hat @ yb):.4f}"
        )

    # Test E: Zoom into one real 《史记》 anchor ("禹" and "韩信") just like "苹果"!
    print("\n[8] 放大镜看两个真实《史记》锚点（就像跨空间的“苹果”）:")
    for ent in ["禹", "韩信"]:
        print(f"  ▸ 锚点「{ent}」同时居住的独立 3×6 关系空间:")
        for row in eng.inspect_anchor_cross_spaces(ent)[:6]:
            print(f"      - 空间【{row['branch']}】 ({row['role']}, {row['count']}条) 例: {', '.join(row['samples'][:2])}")


if __name__ == "__main__":
    main()
