"""Interactive 4-Organ Pure-CPU Agent CLI over the 67,349-Doc SQLite RAG Brain.

Usage:
    .venv/bin/python examples/chat_sqlite_rag_brain.py [--brain-dir outputs/full_sqlite_rag_brain]

Natural Language Learned ToolCall (ZERO hardcoded keyword tables — routed by Organ 4 3x6 action spaces!):
    直接用人话下指令，例如：
      • 列举刘邦事迹                -> 自动触发 ENUMERATE(刘邦)
      • 对比刘邦和项羽的区别         -> 自动触发 COMPARE(刘邦, 项羽)
      • 梳理韩信的生平时间线         -> 自动触发 TIMELINE(韩信)
      • 如何避免顺风傲慢导致惨败     -> 自动触发 AVOID_PRESCRIBE (W_contra 逆否反推)
      • 围绕刘邦跨界联想            -> 自动触发 CROSS_ANALOGY (闭环+SO(3)桥)
      • 记住：...                   -> 自动触发 WRITE_MEMORY (实时写入 SQLite，0% 遗忘)

Power Commands:
    /teach_tool <TOOL> <例句>  实时在线教给器官 4 新的动作表达（0% 影响事实记忆）
    /tools                     查看器官 4 当前自学习沉淀出的所有 Tool 动作触发词
    /sense <词或短语>           查看 6D「感」向量 + 自学习算子极性 (+I / N)
    /vocab <新词>               临时加入动态开放词表与分词器
    /stats                     查看 4 器官 + SQLite RAG 全景统计
    /quit                      退出
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bert_simple.dynamic_action_organ import DynamicActionOrgan, HermitCrabAgent
from bert_simple.sqlite_rag_loop import HermitCrabRAGLoop


def main() -> None:
    p = argparse.ArgumentParser(description="Interactive 4-Organ Pure-CPU HermitCrab Agent CLI")
    p.add_argument("--brain-dir", type=str, default=str(ROOT / "outputs" / "full_sqlite_rag_brain"))
    p.add_argument("--debug", action="store_true", help="Show white-box ToolCall routing & stripped args")
    args = p.parse_args()

    bdir = Path(args.brain_dir)
    t0 = time.perf_counter()
    loop = HermitCrabRAGLoop.load(bdir, bdir / "rag_vault.sqlite")
    act_p = bdir / "organ4_actions.pkl"
    actions = DynamicActionOrgan.load(act_p) if act_p.exists() else DynamicActionOrgan()
    agent = HermitCrabAgent(loop, actions)

    st = loop.summary()
    print(f"已加载寄居蟹四器官纯 CPU Agent ({(time.perf_counter()-t0)*1000:.0f} ms)")
    print(
        f"  核心权重: {st['essence_weights']['spaces']:,} 概念空间 ({st['essence_weights']['weight_kb_f32']/1024:.2f} MB, 0字节原文) "
        f"| 动态词表: {st['essence_weights']['vocab_size']:,} 词 | SQLite 资料库: {st['sqlite_rag']['documents']:,} 篇 ({st['sqlite_rag']['db_size_kb']/1024:.2f} MB)"
    )
    print(f"  器官 4 已挂载 ToolCall 原语: {list(agent.tool_registry.keys())}")
    print("直接用人话提问或下指令（如「列举刘邦事迹」「对比刘邦和项羽」）；/tools /teach_tool /sense /vocab /stats /quit。\n")

    try:
        while True:
            try:
                q = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break
            if not q:
                continue
            if q in ("/quit", "quit", "exit"):
                break
            if q == "/stats":
                print("寄居蟹:", loop.summary(), "\n")
                continue
            if q == "/tools":
                for tname in agent.tool_registry:
                    print(f"  • {tname:15s}: {actions.get_tool_triggers(tname)}")
                print()
                continue
            if q.startswith("/teach_tool "):
                parts = q.split(None, 2)
                if len(parts) < 3:
                    print("寄居蟹: 用法：/teach_tool ENUMERATE 给我拉个清单看看韩信战绩\n")
                    continue
                tname, utt = parts[1].strip().upper(), parts[2].strip()
                res = actions.learn_action_example(utt, tname, reward=1.0, world_vocab=loop.engine.word_neurons)
                actions.save(act_p)
                print(f"寄居蟹: 已在线强化 TOOL:{tname}（当前自学习触发词: {res['learned_triggers']}）。\n")
                continue
            if q.startswith("/vocab "):
                w = q.split(None, 1)[1].strip()
                loop.register_vocab_word(w)
                print(f"寄居蟹: 新词「{w}」已加入动态词表与分词器。\n")
                continue
            if q.startswith("/sense "):
                w = q.split(None, 1)[1].strip()
                v6, tag = loop.sensory._sense_clause_6d(w, tokenize_fn=loop._tokenize)
                print(
                    f"寄居蟹: 「{w}」-> 6D感={[round(float(x),3) for x in v6]} ({tag}) | "
                    f"算子极性: N={loop.sensory.get_neg_strength(w):.2f}, +I={loop.sensory.aff_strength.get(w,0.0):.2f}\n"
                )
                continue

            res = agent.run(q, auto_reinforce=True)
            print(f"寄居蟹 [{res['tool_called']} | {res['ms']} ms]:\n{res['reply']}")
            if args.debug:
                print(f"  [白盒] conf={res['tool_confidence']} | 剥离动作={res['stripped_action_tokens']} | 纯净参数={res['pure_args']}")
            print()
    finally:
        loop.store.close()


if __name__ == "__main__":
    main()
