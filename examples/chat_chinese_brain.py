"""Instant-Boot (< 20 ms) Chinese Brain CLI wrapping the unified `InvertedCortexBrain` core.

Usage:
    python examples/chat_chinese_brain.py                # run cross-domain benchmark
    python examples/chat_chinese_brain.py --interactive  # interactive Chinese QA + anchor explorer + live teaching
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.inverted_brain_core import DEFAULT_BRAIN_DIR as BRAIN_DIR
from bert_simple.inverted_brain_core import InvertedCortexBrain

# Backwards-compatible alias for downstream scripts & WebChineseBrain
PersistentChineseBrain = InvertedCortexBrain


def main() -> None:
    parser = argparse.ArgumentParser(description="Instant-boot persistent InvertedCortexBrain CLI.")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    brain = InvertedCortexBrain()
    sm = brain.meta["summary"]
    rag_st = brain.self_rag.get_stats()
    print(
        f"=== 持久化反转架构 3×6 中文大脑瞬时启动完成 ({brain.boot_ms:.1f} ms!) ===\n"
        f"    核心 3×6 权重: {sm['raw_3x6_kb']} KB ({sm['branches']} 树枝 + {sm['bridges']} 跨界桥) + 0.32 KB 训后注意力 | "
        f"自控RAG块: {rag_st['rag_chunks']:,} | 高置信事实: {sm['high_conf_unique_facts']:,}\n"
    )

    print("[1] 跨领域问答 + 多跳推理 + 常识推理瞬时验收（零重训、毫秒级响应）:")
    questions = [
        "鲧的孙子是谁？",
        "启的祖父是谁？",
        "鸿门宴的人物有谁？",
        "刘邦杀白马",
        "下雨天出门为什么要带伞？",
        "苹果有什么营养价值？",
        "电脑中病毒了怎么办？",
        "外星人在火星上开了一家奶茶店吗？",
    ]
    for q in questions:
        r = brain.ask(q, use_neural_cache=False)
        print(f"\n  Q: {q}")
        if r["answered"]:
            print(f"  A: {r['answer']}")
            print(f"     [{r['mode']} | 领域={r['domain']} | {r['ms']:.2f} ms]")
        else:
            print(f"  A: {r['answer']}  ({r['ms']:.2f} ms)")

    if args.interactive:
        print("\n=== 进入瞬时启动中文大脑交互模式（已启用神经余辉缓存 & 三器官唠嗑）===")
        print("命令: 直接聊天/提问 | `锚点: 苹果` 查看跨领域分布 | `教: 问题 | 答案` 实时写入持久化记忆 | `q` 退出")
        while True:
            try:
                line = input("\n你> ").strip()
            except EOFError:
                break
            if not line or line.lower() in {"q", "quit", "exit"}:
                break
            if line.startswith(("锚点:", "锚点：")):
                info = brain.inspect_anchor(line[3:].strip())
                print(f"大脑> 锚点【{info['entity']}】横跨 {len(info['domains'])} 个领域: {' · '.join(info['domains'])}")
                for s, rel, o, freq, doms, _ in info["facts"]:
                    print(f"      - {s} --{rel}--> {o}  [{doms}, ×{freq}]")
                continue
            if line.startswith(("教:", "教：")) and ("|" in line or "｜" in line):
                body = line[2:].strip()
                sep = "|" if "|" in body else "｜"
                t, a = [x.strip() for x in body.split(sep, 1)]
                ms = brain.teach(t, a)
                print(f"大脑> 已实时写入持久化叶子库（耗时 {ms:.2f} ms，零遗忘，重启不丢）")
                continue
            r = brain.ask(line)
            if r["answered"]:
                print(f"大脑> {r['answer']}\n      [{r['mode']} | {r['domain']} | {r['ms']:.2f} ms]")
            else:
                print(f"大脑> {r['answer']}  [{r['ms']:.2f} ms]")


if __name__ == "__main__":
    main()
