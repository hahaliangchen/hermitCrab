"""11-Book (3.6M Chars, 9 Domains) POS-Guarded Big-Data Washing + Multi-Hop & Cross-Domain QA.

Usage:
    python examples/wash_multidomain_tree.py
    python examples/wash_multidomain_tree.py --interactive
"""

from __future__ import annotations

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.multidomain_washer import StreamingMultiDomainWasher


def main() -> None:
    parser = argparse.ArgumentParser(description="11-book multi-domain 3x6 washer & interactive QA.")
    parser.add_argument("--interactive", action="store_true", help="Enter interactive Chinese QA & live teaching mode.")
    args = parser.parse_args()

    attr_path = ROOT / "outputs" / "shiji-grammar-attribute-filter" / "word_attributes_summary.json"
    books: list[tuple[str, str, Path]] = [
        ("史记", "历史", ROOT / "data" / "shiji" / "segmented" / "shiji_segmented.txt"),
        ("二十五史", "历史", ROOT / "data" / "history_washed" / "ershiwushi_segmented.txt"),
        ("资治通鉴", "历史", ROOT / "data" / "history_washed" / "zizhitongjian_segmented.txt"),
        ("十万个为什么", "科普问答", ROOT / "data" / "multidomain_washed" / "shiwan_youth_segmented.txt"),
        ("家庭生活技巧", "生活技巧", ROOT / "data" / "multidomain_washed" / "life_tips_segmented.txt"),
        ("青少年百科", "综合百科", ROOT / "data" / "multidomain_washed" / "youth_encyc_segmented.txt"),
        ("智力开发百科", "智力逻辑", ROOT / "data" / "multidomain_washed" / "logic_iq_segmented.txt"),
        ("中华成语典故", "成语典故", ROOT / "data" / "multidomain_washed" / "idioms_segmented.txt"),
        ("三十六计", "策略谋略", ROOT / "data" / "multidomain_washed" / "stratagems36_segmented.txt"),
        ("孙子兵法", "兵法规律", ROOT / "data" / "multidomain_washed" / "sunzi_segmented.txt"),
        ("周易", "周易哲理", ROOT / "data" / "multidomain_washed" / "zhouyi_segmented.txt"),
    ]

    print("=== 11 本书 · 9 大领域 · 360 万字（已接 System-1 名词 POS 守卫 + 全量稀疏 QA + 3×6 多跳推理）===\n")
    t0 = time.perf_counter()
    washer = StreamingMultiDomainWasher(attr_summary_path=attr_path, seed=42)

    checkpoints: list[tuple[str, int, int, dict]] = []
    for idx, (bkey, domain, path) in enumerate(books, 1):
        st = washer.stream_corpus(bkey, domain, path, index_all_qa=True)
        print(
            f"  [{idx:02d}/11] {domain:4s} | {bkey:8s} | 句={st['lines']:5d} | "
            f"纯净叶子={st['leaves']:4d} | QA神经={st['qa_spaces']:5d} | {st['ms']:5.0f} ms"
        )
        if idx in (3, 6, 11):
            snap = washer.build_fractal_3x6_tree(min_branch_leaves=25, min_bridge_anchors=5)
            checkpoints.append((f"{idx}本书({len({d for _, d, _ in books[:idx]})}领域)", washer.total_lines, len(washer.leaves), snap))

    t_end = time.perf_counter()

    print("\n[1] POS 净化后规模演进曲线（叶子暴涨 vs 树枝收敛）:")
    print(f"    {'阶段':18s} | {'总句数':>7s} | {'纯净叶子':>7s} | {'树枝(L1)':>7s} | {'锚点桥(L2)':>8s} | {'3×6总权重':>8s}")
    print("    " + "-" * 74)
    for lbl, n_lines, n_leaves, snap in checkpoints:
        print(
            f"    {lbl:18s} | {n_lines:7,d} | {n_leaves:7,d} | {snap['branches']:7d} | "
            f"{snap['bridges']:8d} | {snap['kb']:6.2f} KB"
        )
    print(
        f"    ► 全量 11 本书流式洗礼 + 全句 QA 索引总耗时: {(t_end - t0):.2f} 秒 | "
        f"QA 稀疏神经空间 = {len(washer.qa_engine.spaces):,} 个 (虚拟总维 D = {washer.qa_engine.virtual_dim:,})"
    )

    print("\n[2] 接上 System-1 名词 POS 守卫后的纯净「跨领域超级锚点」(零副词/连词污染！):")
    cross_dom = sorted(
        [(e, doms, len(washer.anchor_registry.get(e, set()))) for e, doms in washer.entity_domains.items() if len(doms) >= 4],
        key=lambda x: (len(x[1]), x[2]),
        reverse=True,
    )
    for ent, doms, n_roles in cross_dom[:15]:
        print(f"    - 纯净锚点 【{ent:4s}】: 横跨 {len(doms)} 个领域 ({'·'.join(sorted(doms))}) | {n_roles} 个 3×6 角色位")

    print("\n[3] 跨领域 Layer-2 3×6 锚点桥（严格 3×6 之后 3D->6D->3×6，纯净名词锚点！）:")
    shown_br = 0
    for br in washer.bridges:
        sp1, sp2 = washer.branches[br.b1], washer.branches[br.b2]
        if any(k in sp1.name or k in sp2.name for k in ("导致", "引起", "产生", "防止", "消除", "含有", "用来", "属于", "父子")):
            print(
                f"    - Bridge #{br.bridge_id:03d} ({br.flow_kind:16s}) {br.name} | "
                f"锚点={len(br.anchors):2d}个 ({'、'.join(br.anchors[:6])}) | 跨桥cos={br.align_cos:.4f}"
            )
            shown_br += 1
            if shown_br >= 10:
                break

    print("\n[4] 全量 11 本书跨领域问答 + 3×6 多跳推理实战验收（零问答对训练！）:")
    test_qs = [
        "鲧的孙子是谁？",                    # 3×6 锚点桥二跳正向推理！
        "启的祖父是谁？",                    # 3×6 锚点桥二跳逆向推理！
        "为什么天空是蓝色的？",                # 科普/智力
        "苹果有什么营养？",                   # 生活/百科
        "怎么去除水垢？",                    # 生活技巧
        "空气含有什么气体？",                 # 综合百科
        "三十六计里的釜底抽薪是什么？",          # 策略谋略
        "围魏救赵出自哪里？",                 # 策略/成语
        "孙子兵法讲知彼知己怎么样？",            # 兵法规律
        "汉王立张耳为什么王？",                # 史记直答
        "周易八卦代表什么？",                 # 周易哲理
        "外星人在火星上开了一家奶茶店吗？",       # 诚实拒答！
    ]
    for q in test_qs:
        r = washer.ask_cross_domain(q)
        if r["answered"]:
            print(f"\n  Q: {q}")
            print(f"  A: {r['answer']}")
            print(
                f"     [{r.get('mode','?')} | 领域={r['domain']} | 来源={r['provenance']} "
                f"| score={r['score']:.3f} | 词={r['matched']} | {r['ms']:.2f} ms]"
            )
        else:
            print(f"\n  Q: {q}")
            print(f"  A: {r['answer']}  ({r['ms']:.2f} ms)")

    if args.interactive:
        print("\n=== 进入 11 本书全领域纯 CPU 交互问答模式（输入 q 退出，输入 `教: 句子` 实时记住新事实）===")
        while True:
            try:
                line = input("\n你> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"q", "quit", "exit"}:
                break
            if line.startswith(("教:", "教：")):
                sid, ms = washer.teach_online(line[2:].strip())
                print(f"模型> 已实时写入稀疏 3×6 记忆神经 #{sid} (耗时 {ms:.2f} ms，老记忆零遗忘)")
                continue
            r = washer.ask_cross_domain(line)
            if r["answered"]:
                print(f"模型> {r['answer']}\n      [{r.get('mode','?')} | {r['provenance']} | {r['ms']:.2f} ms]")
            else:
                print(f"模型> {r['answer']}  [{r['ms']:.2f} ms]")


if __name__ == "__main__":
    main()
